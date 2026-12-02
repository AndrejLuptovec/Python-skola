"""Tests for EXPERIMENT 1 (volatility-filtered risk forecasting).

Run with:  python -m pytest tests experiments/volatility_filtered/tests
"""

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from src import config
from src.backtest import walk_forward_forecasts
from src.copula_backtest import walk_forward_copula_forecasts
from src.risk import historical_var_es

from experiments.volatility_filtered import filtering as F
from experiments.volatility_filtered import settings as S

WINDOW, NSIM = 120, 4000
TICK = list(config.TICKERS)
needs_data = pytest.mark.skipif(not config.DATA_RAW.exists(), reason="run python -m src.fetch_data first")


def garch_like_panel(n, seed):
    """Four assets with volatility clustering (regime switch) and cross-dependence."""
    rng = np.random.default_rng(seed)
    vol = np.where((np.arange(n) // 60) % 2 == 0, 0.006, 0.02)[:, None] * np.array([1.0, 1.4, 0.8, 0.9])
    e = rng.standard_t(5, size=(n, 4))
    e[:, 1] += 0.7 * e[:, 0]
    e[:, 2] -= 0.3 * e[:, 0]
    return e * vol


@pytest.fixture(scope="module")
def panel():
    idx = pd.bdate_range("2012-01-02", periods=230)
    full = pd.DataFrame(garch_like_panel(230, 7), index=idx, columns=TICK)
    full.iloc[:15, 3] = np.nan          # GLD starts later, as in the real file
    return full


# ----------------------------------------------------------------------------
# EWMA recursion
# ----------------------------------------------------------------------------
def test_ewma_recursion_by_hand():
    r = pd.Series([0.01, -0.02, 0.03, 0.0, -0.01, 0.02], name="X")
    s = F.asset_ewma_volatility(r, lam=0.9, init_obs=2)
    assert s.iloc[:2].isna().all()
    v2 = (0.01 ** 2 + 0.02 ** 2) / 2
    v3 = 0.9 * v2 + 0.1 * 0.03 ** 2
    v4 = 0.9 * v3 + 0.1 * 0.0
    v5 = 0.9 * v4 + 0.1 * 0.01 ** 2
    np.testing.assert_allclose(s.iloc[2:].to_numpy() ** 2, [v2, v3, v4, v5], rtol=1e-12)


def test_ewma_handles_late_start_and_rejects_gaps():
    r = pd.Series([np.nan, np.nan, 0.01, 0.02, -0.01, 0.03], name="GLD")
    s = F.asset_ewma_volatility(r, lam=0.94, init_obs=2)
    assert s.iloc[:4].isna().all() and np.isclose(s.iloc[4] ** 2, (0.01 ** 2 + 0.02 ** 2) / 2)
    with pytest.raises(Exception):
        F.asset_ewma_volatility(pd.Series([0.01, np.nan, 0.02, 0.01, 0.0]), init_obs=1)


def test_ewma_uses_no_current_or_future_return(panel):
    """sigma_t must not change when r_t (or anything later) changes."""
    base = F.asset_ewma_volatility(panel["SPY"])
    for pos in (40, 100, 229):
        shocked = panel["SPY"].copy()
        shocked.iloc[pos:] = 0.5
        s2 = F.asset_ewma_volatility(shocked)
        pd.testing.assert_series_equal(base.iloc[: pos + 1], s2.iloc[: pos + 1])
        if pos + 1 < len(base):
            assert s2.iloc[pos + 1] > base.iloc[pos + 1]


# ----------------------------------------------------------------------------
# Standardisation and rescaling
# ----------------------------------------------------------------------------
def test_standardised_residuals_and_alignment(panel):
    idx = panel.index[40:]
    sigma, z = F.filter_returns(panel, idx)
    assert list(z.columns) == TICK and z.index.equals(idx) and sigma.index.equals(idx)
    np.testing.assert_allclose(z.to_numpy() * sigma.to_numpy(), panel.loc[idx].to_numpy(), rtol=1e-12)
    # each column scaled only by its own volatility, rows unchanged (date alignment)
    for t in TICK:
        np.testing.assert_allclose(z[t], panel.loc[idx, t] / F.asset_ewma_volatility(panel[t]).loc[idx])
    # filtering removes the volatility regimes: residual sd similar across regimes, raw sd not
    raw_ratio = panel.loc[idx, "SPY"].iloc[80:140].std() / panel.loc[idx, "SPY"].iloc[20:80].std()
    z_ratio = z["SPY"].iloc[80:140].std() / z["SPY"].iloc[20:80].std()
    assert abs(np.log(z_ratio)) < abs(np.log(raw_ratio))


def test_rescaling_of_scenarios_and_var_es():
    rng = np.random.default_rng(0)
    zs = rng.standard_normal((50_000, 4))
    sig = np.array([0.01, 0.02, 0.005, 0.008])
    w = np.array([0.4, 0.2, 0.2, 0.2])
    out = F.scaled_var_es(zs, sig, w)
    losses = -((zs * sig) @ w)
    for a in config.VAR_LEVELS:
        np.testing.assert_allclose(out[a], historical_var_es(losses, a), rtol=1e-12)
    # independent normals -> portfolio loss ~ N(0, sqrt(sum (w sigma)^2))
    sd = np.sqrt(np.sum((w * sig) ** 2))
    assert abs(out[0.99][0] / (2.3263 * sd) - 1) < 0.02
    # homogeneity: doubling every volatility doubles VaR and ES
    out2 = F.scaled_var_es(zs, 2 * sig, w)
    for a in config.VAR_LEVELS:
        np.testing.assert_allclose(out2[a], 2 * np.array(out[a]), rtol=1e-12)
    assert all(out[a][1] >= out[a][0] for a in config.VAR_LEVELS)


# ----------------------------------------------------------------------------
# Walk-forward: dates, no look-ahead, stability
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(panel):
    idx = panel.index[40:]
    sigma, _ = F.filter_returns(panel, idx)
    rets = panel.loc[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc, diag = F.walk_forward_filtered(rets, sigma, window=WINDOW, n_sim=NSIM)
    return rets, sigma, fc, diag


def test_same_dates_windows_seeds_as_original_models(run):
    rets, _, fc, _ = run
    m1 = walk_forward_forecasts(rets, window=WINDOW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cop, _ = walk_forward_copula_forecasts(rets, window=WINDOW, n_sim=NSIM)
    assert fc.index.equals(m1.index)
    for c in ("fit_date", "window_start", "window_end", "n_obs"):
        assert (fc[c] == m1[c]).all()
    assert (fc["seed"] == cop["seed"]).all()
    assert (fc["vol_info_end"] < fc.index).all() and (fc["window_end"] < fc.index).all()


def test_no_lookahead_perturbation(panel, run):
    """Changing returns from day t on must leave every forecast up to t unchanged."""
    _, _, fc, _ = run
    cols = [c for c in fc.columns if c.startswith(("fhs_", "fgcop_", "ftcop_"))]
    for t in (fc.index[0], fc.index[7], fc["fit_date"].unique()[1]):
        shocked = panel.copy()
        shocked.loc[t:] = shocked.loc[t:] * 6 - 0.2
        idx = panel.index[40:]
        sig2, _ = F.filter_returns(shocked, idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc2, _ = F.walk_forward_filtered(shocked.loc[idx], sig2, window=WINDOW, n_sim=NSIM)
        pd.testing.assert_frame_equal(fc.loc[:t, cols], fc2.loc[:t, cols])
        after = fc.index[fc.index > t]
        if len(after):
            assert not np.allclose(fc.loc[after[0], cols], fc2.loc[after[0], cols])


def test_forecast_reacts_to_volatility_within_month(run):
    _, sigma, fc, _ = run
    g = fc[fc["fit_date"] == fc["fit_date"].iloc[0]]
    # within one refit month the residual set is fixed; VaR moves with sigma only
    corr = np.corrcoef(g["fhs_var_99"], g["sigma_SPY"])[0, 1]
    assert corr > 0.8
    for key in ("fhs", "fgcop", "ftcop"):
        for lab in ("95", "99"):
            assert np.isfinite(fc[f"{key}_var_{lab}"]).all()
            assert (fc[f"{key}_es_{lab}"] >= fc[f"{key}_var_{lab}"]).all()
        assert (fc[f"{key}_var_99"] >= fc[f"{key}_var_95"]).all()


def test_fhs_is_deterministic_and_copulas_stable_across_seeds(run):
    rets, sigma, fc, _ = run
    fc2, _ = F.walk_forward_filtered(rets, sigma, window=WINDOW, n_sim=NSIM, copulas=False)
    pd.testing.assert_series_equal(fc["fhs_var_99"], fc2["fhs_var_99"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alt, _ = F.walk_forward_filtered(rets, sigma, window=WINDOW, n_sim=40_000, base_seed=99)
        ref, _ = F.walk_forward_filtered(rets, sigma, window=WINDOW, n_sim=40_000)
    for key in ("fgcop", "ftcop"):
        rel = (alt[f"{key}_var_99"] / ref[f"{key}_var_99"] - 1).abs()
        assert rel.max() < 0.05


# ----------------------------------------------------------------------------
# Real data and preservation of the main project
# ----------------------------------------------------------------------------
@needs_data
def test_warmup_data_and_alignment_with_main_returns():
    full, main, audit = F.extended_returns()
    assert audit["same_file_as_main_project"]
    assert full.index[0] < pd.Timestamp(config.START_DATE)
    assert len(main) == config.EXPECTED_RETURNS
    assert (full.loc[main.index].to_numpy() == main.to_numpy()).all()
    w = F.init_weight_at(full, main.index[0])
    assert max(w.values()) < 1e-6
    sigma, z = F.filter_returns(full, main.index)
    assert sigma.index.equals(main.index) and not sigma.isna().any().any()
    assert 0.9 < z.std().min() and z.std().max() < 1.2


def _norm_sha(p):
    b = p.read_bytes()
    if p.suffix.lower() in {".csv", ".json", ".md", ".txt"}:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def test_main_project_outputs_unchanged():
    man = json.loads(S.MANIFEST.read_text())
    changed = [f for f, h in man["files"].items() if _norm_sha(config.ROOT / f) != h]
    assert len(man["files"]) >= 100 and not changed, f"main-project outputs changed: {changed}"
