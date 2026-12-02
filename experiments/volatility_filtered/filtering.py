"""Asset-level EWMA volatility filtering, FHS and filtered copulas (EXPLORATORY).

The module keeps three steps apart:

1. VOLATILITY (``asset_ewma_volatility``, ``filter_returns``)
   For each ETF i separately (RiskMetrics, zero conditional mean):
       sigma^2_{i,t} = lambda * sigma^2_{i,t-1} + (1 - lambda) * r_{i,t-1}^2
   so sigma_{i,t} uses only returns strictly before day t. Residuals are
       z_{i,t} = r_{i,t} / sigma_{i,t}
   and the volatility for a forecast of day t is sigma_{i,t}, known at the
   close of day t-1. The recursion starts in each ETF's pre-2006 history
   (warm-up only, see ``settings``).

2. DEPENDENCE / RESIDUAL DISTRIBUTION (monthly, same refit days as Milestone 3)
   * FHS: the 1,250 date-aligned residual vectors z_{s-1250..s-1} themselves.
   * Filtered Gaussian / Student-t copula: ``src.copula.CopulaModel`` fitted on
     the residual window (empirical marginals of the residuals, Kendall-tau
     correlation, profile-likelihood nu), 200,000 residual scenarios with the
     Milestone 3 window seed (common random numbers).

3. RISK (daily)
   Scenario portfolio loss for day t:  L = -sum_i w_i * sigma_{i,t} * z_i,
   i.e. -(Z @ (w * sigma_t)); VaR / ES with ``src.risk.historical_var_es``.

Nothing from Milestones 1-6 is modified; the functions of ``src`` are reused.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from src import config
from src.backtest import assert_no_leakage, refit_positions
from src.copula import CopulaFitError, CopulaModel
from src.copula_backtest import CopulaBoundWarning, window_seed
from src.data import DataQualityError, load_prices
from src.returns import simple_returns, weight_vector
from src.risk import historical_var_es

from . import settings


# ----------------------------------------------------------------------------
# 1. Volatility
# ----------------------------------------------------------------------------
def asset_ewma_volatility(returns: pd.Series, lam: float = settings.LAMBDA,
                          init_obs: int = settings.INIT_OBS) -> pd.Series:
    """One-step-ahead EWMA volatility of ONE asset.

    ``returns`` may start with NaN (before the asset existed). With p counting
    the asset's own returns from 0, sigma^2 at p = init_obs is the mean of
    r_0^2 .. r_{init_obs-1}^2, and for p > init_obs
        sigma^2_p = lam * sigma^2_{p-1} + (1 - lam) * r_{p-1}^2.
    The value at p never uses r_p or later returns. Earlier positions are NaN.
    """
    if not 0 < lam < 1:
        raise ValueError("lambda must be in (0, 1).")
    s = returns.astype(float)
    first = s.first_valid_index()
    if first is None:
        raise ValueError("No returns.")
    r = s.loc[first:].to_numpy()
    if not np.isfinite(r).all():
        raise DataQualityError(f"{returns.name}: missing or non-finite returns after the first one.")
    if not 1 <= init_obs < r.size:
        raise ValueError("init_obs must be between 1 and the number of returns - 1.")
    var = np.full(r.size, np.nan)
    var[init_obs] = np.mean(r[:init_obs] ** 2)
    for p in range(init_obs + 1, r.size):
        var[p] = lam * var[p - 1] + (1 - lam) * r[p - 1] ** 2
    out = pd.Series(np.nan, index=s.index, name=returns.name)
    out.loc[first:] = np.sqrt(var)
    return out


def extended_returns(path=config.DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (returns_full, returns_main, audit).

    returns_full: every return in the pinned file up to END_DATE for the four
    ETFs, starting at each ETF's second price (NaN before), INCLUDING the
    pre-2006 warm-up rows. returns_main: exactly the Milestone 1 returns
    (2006-01-04 .. 2025-12-31); checked to be identical to the overlap.
    """
    prices, raw, sha = load_prices(path)
    main = simple_returns(prices)
    full_px = raw.set_index("Date").loc[:config.END_DATE, list(config.TICKERS)]
    rows = {}
    for t in config.TICKERS:
        p = full_px[t]
        first = p.first_valid_index()
        seg = p.loc[first:]
        if seg.isna().any() or (seg <= 0).any() or not np.isfinite(seg.to_numpy()).all():
            raise DataQualityError(f"{t}: missing / non-positive prices after its first price.")
        rows[t] = {"first_price": str(first.date())}
    full = (full_px / full_px.shift(1) - 1.0).iloc[1:]
    overlap = full.loc[main.index]
    if not np.array_equal(overlap.to_numpy(), main.to_numpy()):
        raise DataQualityError("Extended returns differ from the Milestone 1 returns on the overlap.")
    for t in config.TICKERS:
        r = full[t]
        rows[t]["first_return"] = str(r.first_valid_index().date())
        rows[t]["returns_before_first_calibration_return"] = int(
            r.loc[: main.index[0] - pd.Timedelta(days=1)].notna().sum())
    audit = {"sha256": sha, "same_file_as_main_project": sha == config.SOURCE_SHA256,
             "warmup_rows_used_only_for_volatility_initialisation": True,
             "first_calibration_return": str(main.index[0].date()), "tickers": rows}
    return full, main, audit


def filter_returns(full: pd.DataFrame, main_index: pd.DatetimeIndex,
                   lam: float = settings.LAMBDA, init_obs: int = settings.INIT_OBS):
    """(sigma, z) on ``main_index``: sigma_{i,t} from returns before t, z = r / sigma."""
    sigma = pd.DataFrame({t: asset_ewma_volatility(full[t], lam, init_obs) for t in full.columns})
    sigma = sigma.loc[main_index]
    if sigma.isna().any().any() or not (sigma.to_numpy() > 0).all():
        raise AssertionError("EWMA volatility undefined or non-positive on a main-period date.")
    z = full.loc[main_index] / sigma
    return sigma, z


def init_weight_at(full: pd.DataFrame, date, lam=settings.LAMBDA, init_obs=settings.INIT_OBS) -> dict:
    """Weight lam^k of the initial value in sigma^2 at ``date`` for each asset."""
    out = {}
    for t in full.columns:
        r = full[t].loc[full[t].first_valid_index():]
        k = int((r.index < pd.Timestamp(date)).sum()) - init_obs
        out[t] = float(lam ** k)
    return out


# ----------------------------------------------------------------------------
# 3. Risk from scaled residual scenarios
# ----------------------------------------------------------------------------
def scaled_var_es(residual_scenarios: np.ndarray, sigma_t: np.ndarray, weights: np.ndarray,
                  levels=config.VAR_LEVELS) -> dict:
    """VaR / ES of L = -(Z * sigma_t) @ w for residual scenarios Z (n x d)."""
    losses = -(residual_scenarios @ (np.asarray(weights) * np.asarray(sigma_t)))
    return {a: historical_var_es(losses, a) for a in levels}


def _lab(a):
    return f"{round(a * 100):d}"


# ----------------------------------------------------------------------------
# Walk-forwards (same refit days / windows / seeds as Milestone 3)
# ----------------------------------------------------------------------------
def walk_forward_filtered(asset_returns: pd.DataFrame, sigma: pd.DataFrame, weights=config.WEIGHTS,
                          levels=config.VAR_LEVELS, window: int = config.CALIBRATION_WINDOW,
                          frequency: str = config.REFIT_FREQUENCY, n_sim: int = settings.N_SIM,
                          base_seed: int = config.COPULA_SEED, copulas: bool = True,
                          progress: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtered HS (``fhs``) and, if ``copulas``, filtered Gaussian (``fgcop``)
    and Student-t (``ftcop``) copula forecasts. Returns (forecasts, diagnostics).

    ``sigma`` must be the one-step-ahead volatility on ``asset_returns.index``
    (row t uses returns before t). Residual windows use rows s-window..s-1;
    the forecast for day t rescales them by sigma row t.
    """
    if not sigma.index.equals(asset_returns.index) or list(sigma.columns) != list(asset_returns.columns):
        raise AssertionError("sigma must be aligned with the returns (dates and ETFs).")
    w = weight_vector(tuple(asset_returns.columns), weights)
    x, sg, idx = asset_returns.to_numpy(), sigma.to_numpy(), asset_returns.index
    z = x / sg
    refits = refit_positions(idx, window, frequency)
    ends = np.r_[refits[1:], len(idx)]
    rows, diags = [], []
    for k, (s, e) in enumerate(zip(refits, ends)):
        zw = z[s - window: s]                      # residuals strictly before refit day s
        fit = {"fit_date": idx[s], "window_start": idx[s - window], "window_end": idx[s - 1],
               "n_obs": zw.shape[0], "seed": window_seed(base_seed, k)}
        diag = {"window": k, **fit,
                **{f"resid_sd_{t}": float(zw[:, j].std(ddof=1)) for j, t in enumerate(asset_returns.columns)},
                **{f"resid_kurtosis_{t}": float(pd.Series(zw[:, j]).kurt())
                   for j, t in enumerate(asset_returns.columns)}}
        sims = {"fhs": zw}
        if copulas:
            t0 = time.perf_counter()
            model = CopulaModel.fit(zw)
            dff = model.df_fit
            if not dff.usable:
                raise CopulaFitError(f"Filtered t-copula fit failed in window {k} ({idx[s].date()}): "
                                     f"{dff.failure_reason}. Run stopped; no value substituted.")
            if dff.status != "converged":
                warnings.warn(f"Window {k} ({idx[s].date()}): filtered nu = {dff.nu:.4f} is {dff.status}; "
                              "estimate retained.", CopulaBoundWarning, stacklevel=2)
            for kind, key in (("gaussian", "fgcop"), ("t", "ftcop")):
                zs, u = model.simulate_returns(kind, n_sim, fit["seed"])
                sims[key] = zs
                diag[f"{key}_max_clamped_share"] = float(model.marginals.clamped_share(u).max())
            diag.update({"nu": dff.nu, "nu_status": dff.status, "loglik_t": dff.loglik_t,
                         "loglik_gaussian": dff.loglik_gaussian, "pd_corrected": model.corr.corrected,
                         "rho_spy_eem": model.corr.R[0, 1], "fit_and_sim_seconds": time.perf_counter() - t0})
        diags.append(diag)
        for t in range(s, e):
            rec = {"date": idx[t], **fit, "vol_info_end": idx[t - 1],
                   **{f"sigma_{c}": sg[t, j] for j, c in enumerate(asset_returns.columns)}}
            for key, zs in sims.items():
                res = scaled_var_es(zs, sg[t], w, levels)
                for a in levels:
                    rec[f"{key}_var_{_lab(a)}"], rec[f"{key}_es_{_lab(a)}"] = res[a]
            rows.append(rec)
        if progress and (k % 20 == 0 or k == len(refits) - 1):
            print(f"  window {k + 1}/{len(refits)}  refit {idx[s].date()}"
                  + (f"  filtered nu={diags[-1]['nu']:.2f} [{diags[-1]['nu_status']}]" if copulas else ""),
                  flush=True)
    out = pd.DataFrame(rows).set_index("date")
    assert_no_leakage(out, window)
    if not (out["vol_info_end"] < out.index).all():
        raise AssertionError("A volatility used information from the forecast day.")
    return out, pd.DataFrame(diags)
