"""Archimedean R-vine copula (Milestone 5, EXPLORATORY extension).

The vine model replaces only the *dependence structure*. Everything else is
inherited unchanged from the Milestone 2/3 copula models:

* the same calibration window (1,250 returns strictly before the refit day),
* the same pseudo-observations ``u = rank/(n+1)`` (average ranks for ties),
* the same empirical marginals and inverse ECDF with the same clamping rule
  (``copula.EmpiricalMarginals``),
* the same weights, loss definition and VaR/ES estimator
  (``risk.historical_var_es``), the same seeds per window.

Vine specification (``config.VINE_*``, fixed in advance)
---------------------------------------------------------
* Library: ``pyvinecopulib`` (C++ vinecopulib), R-vine, no truncation, no
  threshold.
* Structure selection: Dissmann et al. (2013). Tree by tree, a maximum spanning
  tree on |Kendall's tau| (Prim's algorithm, deterministic) is selected; pair
  copulas of tree k are fitted before tree k+1 is built from their
  h-function transforms (sequential estimation).
* Pair-copula families: Independence, Clayton, Gumbel, Frank. Clayton and
  Gumbel may be rotated by 90/180/270 degrees: 180 deg moves their tail
  dependence to the opposite corner (survival Clayton = upper tail, survival
  Gumbel = *lower* tail), 90/270 deg give negative dependence with tail
  dependence in an off-diagonal corner. Frank is radially symmetric and covers
  negative dependence with a negative parameter, so it is not rotated.
* Family (and rotation) per pair: the lowest BIC among the allowed candidates,
  parameters by maximum likelihood. The library's default symmetry-based
  pre-selection of families is kept; it uses only the window data.

Convergence checks
------------------
pyvinecopulib does not expose an optimiser convergence flag. Every fit is
therefore checked explicitly:

1. the log-likelihood, AIC and BIC must be finite (otherwise ``VineFitError``:
   the run stops, nothing is substituted);
2. every family must be in the allowed set (otherwise ``VineFitError``);
3. no pair-copula parameter may lie on (or within 1 % of) its parameter bound
   (otherwise ``VineBoundWarning``, value kept and reported);
4. the MLE vine must not have a lower log-likelihood than the same vine
   (structure + families) refitted by inversion of Kendall's tau (otherwise
   ``VineBoundWarning`` "mle_below_itau", value kept and reported).

Simulation (common random numbers)
----------------------------------
The vine is sampled by the inverse Rosenblatt transform of independent
uniforms ``W``. ``W = Phi(eps)``, where ``eps`` are *exactly* the standard
normals that drive the Gaussian and Student-t copulas in the same window
(the first ``rng.standard_normal((n, d))`` call from the same seed). Results
are therefore deterministic for a seed and use the same random input as the
Milestone 3 copulas. The library's own random number generator is not used.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyvinecopulib as pv
from scipy import special

from . import config
from .backtest import assert_no_leakage, refit_positions
from .copula import EmpiricalMarginals, pseudo_observations
from .copula_backtest import window_seed
from .returns import weight_vector
from .risk import historical_var_es

ALLOWED_FAMILIES = frozenset(config.VINE_FAMILIES)
FAMILY_LABELS = {"indep": "Independence", "clayton": "Clayton", "gumbel": "Gumbel",
                 "frank": "Frank"}
BOUND_RTOL = 0.01


class VineFitError(RuntimeError):
    """The vine fit cannot be used (non-finite likelihood, disallowed family, ...)."""


class VineFitWarning(UserWarning):
    """A vine fit diagnostic needs attention (bound solution, MLE below itau)."""


# Kept for readability in callers / tests.
VineBoundWarning = VineFitWarning


def family_name(fam) -> str:
    return str(fam).split(".")[-1]


def fit_controls(parametric_method: str = config.VINE_PARAMETRIC_METHOD,
                 families=config.VINE_FAMILIES) -> pv.FitControlsVinecop:
    return pv.FitControlsVinecop(
        family_set=[getattr(pv.BicopFamily, f) for f in families],
        parametric_method=parametric_method,
        selection_criterion=config.VINE_SELECTION_CRITERION,
        tree_criterion=config.VINE_TREE_CRITERION,
        tree_algorithm=config.VINE_TREE_ALGORITHM,
        allow_rotations=config.VINE_ALLOW_ROTATIONS,
        select_trunc_lvl=False, select_threshold=False, num_threads=1,
    )


def driver_uniforms(n: int, d: int, seed: int) -> np.ndarray:
    """Independent uniforms W = Phi(eps); eps = the first ``standard_normal((n, d))``
    draw of ``default_rng(seed)``, i.e. the same normals as the Milestone 3 copulas."""
    eps = np.random.default_rng(seed).standard_normal((n, d))
    w = special.ndtr(eps)
    if not ((w > 0) & (w < 1)).all():
        raise VineFitError("Driving uniforms must lie strictly inside (0, 1).")
    return w


# ----------------------------------------------------------------------------
# Pair-copula bookkeeping
# ----------------------------------------------------------------------------
def pair_copula_table(vine: pv.Vinecop, tickers) -> pd.DataFrame:
    """One row per pair copula: tree, edge, pair (U1, U2 | conditioning), family,
    rotation, parameter, Kendall tau and the four corner tail-dependence
    coefficients (lambda_LL = both low, lambda_UU = both high,
    lambda_LU = U1 low & U2 high, lambda_UL = U1 high & U2 low)."""
    rows = []
    for t, tree in enumerate(vine.get_trees()):
        for e, edge in enumerate(tree):
            bc: pv.Bicop = edge["pair_copula"]
            a, b = edge["conditioned"]
            cond = [tickers[c - 1] for c in edge["conditioning"]]
            fam = family_name(bc.family)
            par = bc.parameters
            p = float(par.ravel()[0]) if par.size else np.nan
            at_bound = False
            if par.size:
                lo = float(bc.parameters_lower_bounds.ravel()[0])
                hi = float(bc.parameters_upper_bounds.ravel()[0])
                at_bound = bool(p - lo <= 1e-6 * max(1.0, abs(lo)) or hi - p <= BOUND_RTOL * abs(hi))
            m = np.asarray(bc.taildep, dtype=float)
            rows.append({
                "tree": t + 1, "edge": e + 1,
                "U1": tickers[a - 1], "U2": tickers[b - 1],
                "conditioning": ",".join(cond),
                "pair": f"{tickers[a - 1]}-{tickers[b - 1]}" + (f" | {','.join(cond)}" if cond else ""),
                "family": fam, "rotation": int(bc.rotation), "parameter": p,
                "kendall_tau": float(bc.tau),
                "lambda_LL": m[0, 0], "lambda_UU": m[1, 1], "lambda_LU": m[0, 1], "lambda_UL": m[1, 0],
                "at_bound": at_bound,
            })
    return pd.DataFrame(rows)


def structure_key(pairs: pd.DataFrame) -> str:
    """Compact text description of the vine structure (all trees, no families)."""
    parts = []
    for t, g in pairs.groupby("tree"):
        edges = sorted(
            ("-".join(sorted((r.U1, r.U2))) + (f"|{','.join(sorted(r.conditioning.split(',')))}"
                                                if r.conditioning else ""))
            for r in g.itertuples())
        parts.append(f"T{t}: " + "; ".join(edges))
    return " / ".join(parts)


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------
@dataclass
class VineModel:
    """Fitted Archimedean vine + identical empirical marginals for one window."""

    marginals: EmpiricalMarginals
    u_obs: np.ndarray
    vine: pv.Vinecop
    tickers: list
    pairs: pd.DataFrame
    loglik: float
    loglik_itau: float
    aic: float
    bic: float
    npars: float
    fit_seconds: float
    warnings: list = field(default_factory=list)

    @classmethod
    def fit(cls, asset_returns, tickers=config.TICKERS) -> "VineModel":
        t0 = time.perf_counter()
        x = np.asarray(asset_returns, dtype=float)
        tickers = list(tickers)
        if x.shape[1] != len(tickers):
            raise ValueError("Number of columns and tickers differ.")
        marg = EmpiricalMarginals.fit(x)
        u = pseudo_observations(x)
        vine = pv.Vinecop.from_data(u, controls=fit_controls())
        ll, aic, bic = float(vine.loglik(u)), float(vine.aic(u)), float(vine.bic(u))
        if not np.isfinite([ll, aic, bic]).all():
            raise VineFitError(f"Non-finite vine fit criteria: loglik={ll}, aic={aic}, bic={bic}.")
        pairs = pair_copula_table(vine, tickers)
        bad = set(pairs["family"]) - ALLOWED_FAMILIES
        if bad:
            raise VineFitError(f"Disallowed pair-copula families selected: {sorted(bad)}.")
        # Same structure and families, parameters by Kendall-tau inversion.
        # (built from a JSON copy so that the selected model is never mutated).
        ref = pv.Vinecop.from_json(vine.to_json())
        ref = ref.fit(u, controls=pv.FitControlsBicop(parametric_method="itau")) or ref
        ll_itau = float(ref.loglik(u))
        if float(vine.loglik(u)) != ll:
            raise VineFitError("Reference itau refit modified the selected vine.")
        warn = []
        if pairs["at_bound"].any():
            warn.append("parameter_at_bound: " + "; ".join(pairs.loc[pairs.at_bound, "pair"]))
        if np.isfinite(ll_itau) and ll < ll_itau - 1e-6:
            warn.append(f"mle_below_itau: loglik {ll:.4f} < {ll_itau:.4f}")
        return cls(marg, u, vine, tickers, pairs, ll, ll_itau, aic, bic,
                   float(vine.npars), time.perf_counter() - t0, warn)

    @property
    def structure(self) -> str:
        return structure_key(self.pairs)

    def simulate_uniforms(self, n: int, seed: int) -> np.ndarray:
        w = driver_uniforms(n, self.u_obs.shape[1], seed)
        u = np.asarray(self.vine.inverse_rosenblatt(w), dtype=float)
        if u.shape != w.shape or not np.isfinite(u).all() or (u <= 0).any() or (u >= 1).any():
            raise VineFitError("Vine simulation produced invalid uniforms.")
        return u

    def simulate_returns(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        u = self.simulate_uniforms(n, seed)
        return self.marginals.ppf(u), u

    def var_es(self, weights, levels=config.VAR_LEVELS, n: int = config.VINE_N_SIM,
               seed: int = config.COPULA_SEED) -> dict:
        x, u = self.simulate_returns(n, seed)
        losses = -(x @ np.asarray(weights, dtype=float))
        out = {"clamped_share": self.marginals.clamped_share(u)}
        for a in levels:
            out[a] = historical_var_es(losses, a)
        return out

    def summary(self) -> dict:
        return {"loglik": self.loglik, "loglik_itau_same_families": self.loglik_itau,
                "aic": self.aic, "bic": self.bic, "npars": self.npars,
                "structure": self.structure, "order": [self.tickers[i - 1] for i in self.vine.order],
                "matrix": np.asarray(self.vine.matrix).tolist(),
                "fit_seconds": self.fit_seconds, "warnings": self.warnings}


# ----------------------------------------------------------------------------
# Walk-forward
# ----------------------------------------------------------------------------
def walk_forward_vine_forecasts(
    asset_returns: pd.DataFrame,
    weights=config.WEIGHTS,
    levels=config.VAR_LEVELS,
    window: int = config.CALIBRATION_WINDOW,
    frequency: str = config.REFIT_FREQUENCY,
    n_sim: int = config.VINE_N_SIM,
    base_seed: int = config.COPULA_SEED,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (forecasts, window diagnostics, pair-copula table).

    Identical protocol to ``copula_backtest.walk_forward_copula_forecasts``:
    same refit days, same 1,250 strictly earlier returns, same window seeds.
    forecasts columns: fit_date, window_start, window_end, n_obs, seed,
    vcop_var_95, vcop_es_95, vcop_var_99, vcop_es_99.
    """
    w = weight_vector(tuple(asset_returns.columns), weights)
    x = asset_returns.to_numpy()
    idx = asset_returns.index
    tickers = list(asset_returns.columns)
    refits = refit_positions(idx, window, frequency)
    ends = np.r_[refits[1:], len(idx)]

    rows, diags, pair_rows = [], [], []
    for k, (s, e) in enumerate(zip(refits, ends)):
        calib = x[s - window: s]  # strictly before refit day s
        model = VineModel.fit(calib, tickers)
        for msg in model.warnings:
            warnings.warn(f"Window {k} ({idx[s].date()}): {msg}; estimate retained.",
                          VineFitWarning, stacklevel=2)
        seed = window_seed(base_seed, k)
        fit = {"fit_date": idx[s], "window_start": idx[s - window], "window_end": idx[s - 1],
               "n_obs": calib.shape[0], "seed": seed}
        t0 = time.perf_counter()
        sim_x, u = model.simulate_returns(n_sim, seed)
        losses = -(sim_x @ w)
        for a in levels:
            v, es = historical_var_es(losses, a)
            lab = f"{round(a * 100):d}"
            fit[f"vcop_var_{lab}"], fit[f"vcop_es_{lab}"] = v, es
        sim_seconds = time.perf_counter() - t0
        p = model.pairs
        diags.append({
            "window": k, **fit, "structure": model.structure,
            "order": "-".join(model.summary()["order"]),
            "loglik": model.loglik, "loglik_itau_same_families": model.loglik_itau,
            "aic": model.aic, "bic": model.bic, "npars": model.npars,
            "n_independence": int((p.family == "indep").sum()),
            "n_clayton": int((p.family == "clayton").sum()),
            "n_gumbel": int((p.family == "gumbel").sum()),
            "n_frank": int((p.family == "frank").sum()),
            "n_at_bound": int(p.at_bound.sum()),
            "warnings": " | ".join(model.warnings),
            "fit_seconds": model.fit_seconds, "sim_seconds": sim_seconds,
            "max_clamped_share": float(model.marginals.clamped_share(u).max()),
        })
        pair_rows.append(p.assign(window=k, fit_date=idx[s]))
        for t in range(s, e):
            rows.append({"date": idx[t], **fit})
        if progress and (k % 20 == 0 or k == len(refits) - 1):
            print(f"  window {k + 1}/{len(refits)}  refit {idx[s].date()}  "
                  f"npars={model.npars:.0f}  fit {model.fit_seconds:.2f}s  sim {sim_seconds:.2f}s",
                  flush=True)

    out = pd.DataFrame(rows).set_index("date")
    assert_no_leakage(out, window)
    pairs = pd.concat(pair_rows, ignore_index=True)
    pairs = pairs[["window", "fit_date", *[c for c in pairs.columns if c not in ("window", "fit_date")]]]
    return out, pd.DataFrame(diags), pairs


def vine_json(model: VineModel) -> dict:
    """The fitted vine in pyvinecopulib's JSON encoding (for archiving)."""
    return json.loads(model.vine.to_json())
