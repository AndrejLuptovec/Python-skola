"""Milestone 6: six-asset portfolio robustness check.

Synthetic six-dimensional panels test the walk-forward logic (no look-ahead,
dates, simulation validity). Data and saved-result tests are skipped until the
pinned data file / the Milestone 6 run are available.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import config
from src import m6
from src import vine as vn
from src.backtest import walk_forward_forecasts
from src.copula import CopulaModel
from src.copula_backtest import CopulaBoundWarning, walk_forward_copula_forecasts, window_seed
from src.returns import weight_vector
from src.run_milestone6 import joint_relative_bootstrap
from src.vine import VineModel, walk_forward_vine_forecasts

T6 = list(config.M6_TICKERS)
WINDOW, NSIM = 120, 4000
RES = config.RESULTS_DIR
needs_data = pytest.mark.skipif(not config.DATA_RAW.exists(), reason="run python -m src.fetch_data first")
needs_m6 = pytest.mark.skipif(not (RES / "m6_all_model_forecasts_oos.csv").exists(),
                              reason="run python -m src.run_milestone6 first")


def six_asset_panel(n, seed):
    """Fat-tailed panel: SPY/EEM/IWM equity block, TLT/LQD bond block, GLD weakly linked."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(4, size=(n, 6)) * 0.01
    z[:, 1] += 0.8 * z[:, 0]          # EEM ~ SPY
    z[:, 4] += 0.9 * z[:, 0]          # IWM ~ SPY
    z[:, 2] -= 0.4 * z[:, 0]          # TLT vs SPY
    z[:, 5] += 0.5 * z[:, 2]          # LQD ~ TLT
    z[:, 3] += 0.2 * z[:, 1]          # GLD ~ EEM, weak
    return z


# ----------------------------------------------------------------------------
# Portfolio weights
# ----------------------------------------------------------------------------
def test_weights_are_the_prespecified_six_asset_weights():
    w = m6.check_weights()
    assert np.isclose(w.sum(), 1.0) and (w > 0).all()
    assert T6[:4] == list(config.TICKERS)
    for t in config.TICKERS:
        assert np.isclose(config.M6_WEIGHTS[t], 0.8 * config.WEIGHTS[t])
    assert np.isclose(config.M6_WEIGHTS["IWM"], 0.10) and np.isclose(config.M6_WEIGHTS["LQD"], 0.10)
    assert np.allclose(w, [0.32, 0.16, 0.16, 0.16, 0.10, 0.10])
    # the main experiment's weights are untouched
    assert config.WEIGHTS == {"SPY": 0.40, "EEM": 0.20, "TLT": 0.20, "GLD": 0.20}


def test_bad_weights_are_rejected():
    bad = dict(config.M6_WEIGHTS, SPY=0.30, IWM=0.12)
    with pytest.raises(ValueError):
        m6.check_weights(bad)


# ----------------------------------------------------------------------------
# Data quality and availability
# ----------------------------------------------------------------------------
@needs_data
def test_six_asset_data_complete_and_aligned():
    rets, prices, raw, sha = m6.load_m6()
    assert sha == config.SOURCE_SHA256
    assert list(rets.columns) == T6
    assert len(prices) == config.EXPECTED_PRICE_DATES and len(rets) == config.EXPECTED_RETURNS
    assert prices.index[0] == pd.Timestamp(config.START_DATE)
    assert prices.index[-1] == pd.Timestamp(config.END_DATE)
    assert not prices.isna().any().any() and (prices > 0).all().all()
    assert np.isfinite(rets.to_numpy()).all()
    audit = m6.data_audit(raw, prices, rets, sha)
    assert audit["all_tickers_available_before_period_start"]
    for t in ("IWM", "LQD"):
        assert pd.Timestamp(audit["tickers"][t]["first_valid_date_in_file"]) <= pd.Timestamp(config.START_DATE)
        assert audit["tickers"][t]["missing_prices_in_period"] == 0
        assert audit["tickers"][t]["abs_returns_above_20pct"] == 0


@needs_data
def test_original_four_return_series_unchanged():
    from src.data import load_prices
    from src.returns import simple_returns
    rets6, *_ = m6.load_m6()
    p4, _, _ = load_prices()
    r4 = simple_returns(p4)
    assert rets6.index.equals(r4.index)
    assert (rets6[list(config.TICKERS)].to_numpy() == r4.to_numpy()).all()


# ----------------------------------------------------------------------------
# Six-dimensional fits and simulations
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fitted():
    x = six_asset_panel(1250, 21)
    return x, VineModel.fit(x, T6), CopulaModel.fit(x)


def test_six_dim_vine_is_valid(fitted):
    x, v, _ = fitted
    assert len(v.pairs) == 15                                   # d(d-1)/2
    assert list(v.pairs.groupby("tree").size()) == [5, 4, 3, 2, 1]
    assert set(v.pairs.family) <= vn.ALLOWED_FAMILIES
    assert np.isfinite([v.loglik, v.aic, v.bic]).all()


def test_six_dim_simulation_uniform_margins_and_dependence(fitted):
    x, v, cop = fitted
    u = v.simulate_uniforms(40_000, 5)
    assert u.shape == (40_000, 6) and ((u > 0) & (u < 1)).all()
    for j in range(6):
        assert stats.kstest(u[:, j], "uniform").pvalue > 0.001
    for r in v.pairs[v.pairs.tree == 1].itertuples():
        i, j = T6.index(r.U1), T6.index(r.U2)
        assert abs(stats.kendalltau(u[:10000, i], u[:10000, j]).statistic - r.kendall_tau) < 0.04
    # every pairwise tau, also the ones implied by higher trees, close to the data
    for i in range(6):
        for j in range(i + 1, 6):
            t_sim = stats.kendalltau(u[:10000, i], u[:10000, j]).statistic
            t_obs = stats.kendalltau(v.u_obs[:, i], v.u_obs[:, j]).statistic
            assert abs(t_sim - t_obs) < 0.07


def test_six_dim_simulation_deterministic_and_finite(fitted):
    x, v, cop = fitted
    a, _ = v.simulate_returns(20_000, 9)
    b, _ = v.simulate_returns(20_000, 9)
    assert np.array_equal(a, b) and np.isfinite(a).all()
    assert (a.min(axis=0) >= x.min(axis=0) - 1e-12).all() and (a.max(axis=0) <= x.max(axis=0) + 1e-12).all()
    for kind in ("gaussian", "t"):
        g, ug = cop.simulate_returns(kind, 20_000, 9)
        assert g.shape == (20_000, 6) and np.isfinite(g).all()


def test_six_dim_var_es_stable_across_seeds(fitted):
    x, v, _ = fitted
    w = weight_vector(tuple(T6), config.M6_WEIGHTS)
    vals = []
    for s in range(5):
        l = -(v.simulate_returns(50_000, 100 + s)[0] @ w)
        vals.append(np.quantile(l, 0.99))
    vals = np.array(vals)
    assert vals.std() / vals.mean() < 0.03


# ----------------------------------------------------------------------------
# Walk-forward: dates and no look-ahead
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def panel6():
    idx = pd.bdate_range("2015-01-01", periods=170)
    return pd.DataFrame(six_asset_panel(170, 4), index=idx, columns=T6)


@pytest.fixture(scope="module")
def runs6(panel6):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = walk_forward_forecasts(panel6, weights=config.M6_WEIGHTS, window=WINDOW)
        cop, _ = walk_forward_copula_forecasts(panel6, weights=config.M6_WEIGHTS, window=WINDOW, n_sim=NSIM)
        vine, diag, pairs = walk_forward_vine_forecasts(panel6, weights=config.M6_WEIGHTS, window=WINDOW,
                                                        n_sim=NSIM)
    return base, cop, vine, diag, pairs


def test_six_asset_forecast_dates_and_seeds_match_across_models(panel6, runs6):
    base, cop, vine, diag, pairs = runs6
    panel4 = panel6[list(config.TICKERS)]
    base4 = walk_forward_forecasts(panel4, window=WINDOW)
    for f in (cop, vine):
        assert f.index.equals(base.index) and f.index.equals(base4.index)
        for c in ("fit_date", "window_start", "window_end", "n_obs"):
            assert (f[c] == base[c]).all()
    assert (vine["seed"] == cop["seed"]).all()
    assert list(diag["seed"]) == [window_seed(config.COPULA_SEED, k) for k in range(len(diag))]
    assert len(pairs) == 15 * len(diag)


def test_six_asset_no_lookahead(panel6, runs6):
    base, cop, vine, _, _ = runs6
    for f in (base, cop, vine):
        assert (f["window_end"] < f.index).all() and (f["fit_date"] <= f.index).all()
    t = vine["fit_date"].unique()[1]
    shocked = panel6.copy()
    shocked.loc[t:] = shocked.loc[t:] * 5 - 0.3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b2 = walk_forward_forecasts(shocked, weights=config.M6_WEIGHTS, window=WINDOW)
        c2, _ = walk_forward_copula_forecasts(shocked, weights=config.M6_WEIGHTS, window=WINDOW, n_sim=NSIM)
        v2, _, _ = walk_forward_vine_forecasts(shocked, weights=config.M6_WEIGHTS, window=WINDOW, n_sim=NSIM)
    for old, new, pre in ((base, b2, ("gauss_", "hs_")), (cop, c2, ("gcop_", "tcop_")), (vine, v2, ("vcop_",))):
        cols = [c for c in old.columns if c.startswith(pre)]
        pd.testing.assert_frame_equal(old.loc[:t, cols], new.loc[:t, cols])
        assert not np.allclose(old.loc[t:, cols].iloc[-1], new.loc[t:, cols].iloc[-1])


def test_joint_relative_bootstrap():
    rng = np.random.default_rng(0)
    b = rng.uniform(1, 2, 600)
    out = joint_relative_bootstrap(b * 1.10, b, b * 1.02, b)
    assert np.isclose(out["relative_diff_4asset"], 0.10) and np.isclose(out["relative_diff_6asset"], 0.02)
    assert np.isclose(out["delta_6_minus_4"], -0.08)
    same = joint_relative_bootstrap(b * 1.05, b, b * 1.05, b)
    assert same["delta_6_minus_4"] == 0 and same["delta_ci95_low"] <= 0 <= same["delta_ci95_high"]


# ----------------------------------------------------------------------------
# Saved results
# ----------------------------------------------------------------------------
def test_milestone1_5_outputs_preserved():
    man = json.loads(m6.MANIFEST.read_text())
    files = man["files"]
    assert len(files) >= 60
    current = {p.relative_to(config.ROOT).as_posix() for p in m6.preserved_files()}
    assert set(files) <= current, "a Milestone 1-5 output file is missing"
    changed = [f for f, h in files.items() if m6.normalised_sha256(config.ROOT / f) != h]
    assert not changed, f"Milestone 1-5 outputs changed: {changed}"


@needs_m6
def test_saved_m6_forecasts_dates_and_validity():
    f6 = pd.read_csv(RES / "m6_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    f5 = pd.read_csv(RES / "m5_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    assert len(f6) == 3780 and f6.index.equals(f5.index)
    for c in ("fit_date", "window_start", "window_end", "n_obs", "seed"):
        assert (f6[c] == f5[c]).all()
    assert (pd.to_datetime(f6["window_end"]) < f6.index).all()
    for m in ("gauss", "hs", "gcop", "tcop", "vcop"):
        for lab in ("95", "99"):
            assert np.isfinite(f6[f"{m}_var_{lab}"]).all()
            assert (f6[f"{m}_es_{lab}"] >= f6[f"{m}_var_{lab}"] - 1e-12).all()
        assert (f6[f"{m}_var_99"] >= f6[f"{m}_var_95"]).all()


@needs_m6
@needs_data
def test_saved_m6_realised_losses_use_six_asset_weights():
    f6 = pd.read_csv(RES / "m6_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    rets, *_ = m6.load_m6()
    w = weight_vector(tuple(T6), config.M6_WEIGHTS)
    expected = -(rets.loc[f6.index].to_numpy() @ w)
    np.testing.assert_allclose(f6["realised_loss"].to_numpy(), expected, rtol=1e-6, atol=1e-12)


@needs_m6
def test_saved_m6_seed_sensitivity_small():
    s = pd.read_csv(RES / "m6_seed_sensitivity_oos.csv")
    for lab_level in (0.95, 0.99):
        g = s[np.isclose(s.level, lab_level)].set_index("run")
        for m in ("gcop", "tcop", "vcop"):
            a, b = g.at["main", f"{m}_mean_pinball_x1e4"], g.at["alternative", f"{m}_mean_pinball_x1e4"]
            assert abs(a - b) / a < 0.01
            assert abs(g.at["main", f"{m}_exceedances"] - g.at["alternative", f"{m}_exceedances"]) <= 5
