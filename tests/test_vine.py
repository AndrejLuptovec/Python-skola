"""Milestone 5: Archimedean vine copula (exploratory extension).

Synthetic data are generated with numpy (Marshall-Olkin construction for the
Clayton copula), not with pyvinecopulib or the code under test. Small random
return panels are fixtures for timing / determinism logic only.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from src import config
from src import vine as vn
from src.backtest import walk_forward_forecasts
from src.copula import CopulaModel, pseudo_observations, simulate_uniforms
from src.copula_backtest import CopulaBoundWarning, walk_forward_copula_forecasts, window_seed
from src.returns import weight_vector
from src.vine import VineFitError, VineModel, driver_uniforms, walk_forward_vine_forecasts

TICKERS = ["SPY", "EEM", "TLT", "GLD"]


def clayton_sample(n, theta, d=2, seed=0):
    """Marshall-Olkin: V ~ Gamma(1/theta), U_i = (1 + E_i / V)^(-1/theta)."""
    rng = np.random.default_rng(seed)
    v = rng.gamma(1.0 / theta, 1.0, size=(n, 1))
    e = rng.exponential(1.0, size=(n, d))
    return (1.0 + e / v) ** (-1.0 / theta)


@pytest.fixture(scope="module")
def returns_panel():
    """Fat-tailed 4-asset panel with SPY/EEM dependence and a negative SPY/TLT link."""
    rng = np.random.default_rng(11)
    z = rng.standard_t(4, size=(1250, 4)) * 0.01
    z[:, 1] += 0.9 * z[:, 0]
    z[:, 2] -= 0.4 * z[:, 0]
    return z


@pytest.fixture(scope="module")
def model(returns_panel):
    return VineModel.fit(returns_panel, TICKERS)


# ----------------------------------------------------------------------------
# Inputs and pseudo-observations
# ----------------------------------------------------------------------------
def test_pseudo_observations_are_uniform_ranks(returns_panel, model):
    u = model.u_obs
    n = returns_panel.shape[0]
    assert np.array_equal(u, pseudo_observations(returns_panel))
    assert ((u > 0) & (u < 1)).all()
    assert np.allclose(np.sort(u[:, 0]), np.arange(1, n + 1) / (n + 1))
    for j in range(4):
        assert stats.kstest(u[:, j], "uniform").pvalue > 0.05


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        VineModel.fit(np.array([[0.01, np.nan], [0.0, 0.01]] * 50), ["A", "B"])
    with pytest.raises(ValueError):
        VineModel.fit(np.zeros((100, 3)) + np.random.default_rng(0).normal(size=(100, 3)), TICKERS)


def test_marginals_identical_to_copula_models(returns_panel, model):
    cop = CopulaModel.fit(returns_panel)
    assert np.array_equal(cop.marginals.sorted_x, model.marginals.sorted_x)
    assert np.array_equal(cop.u_obs, model.u_obs)


# ----------------------------------------------------------------------------
# Family selection, rotations, tail dependence
# ----------------------------------------------------------------------------
def test_only_allowed_families(model):
    assert set(model.pairs["family"]) <= set(config.VINE_FAMILIES)
    assert len(model.pairs) == 6 and list(model.pairs.groupby("tree").size()) == [3, 2, 1]
    assert np.isfinite([model.loglik, model.aic, model.bic]).all()
    assert model.loglik >= model.loglik_itau - 1e-6


def test_recovers_clayton_lower_tail():
    u = clayton_sample(4000, theta=2.0, seed=1)
    m = VineModel.fit(u, ["A", "B"])
    p = m.pairs.iloc[0]
    assert (p.family, p.rotation) == ("clayton", 0)
    assert p.parameter == pytest.approx(2.0, abs=0.25)
    assert p.kendall_tau == pytest.approx(0.5, abs=0.04)
    assert p.lambda_LL == pytest.approx(2 ** (-1 / 2.0), abs=0.05) and p.lambda_UU == 0


def test_survival_rotation_gives_upper_tail():
    u = 1.0 - clayton_sample(4000, theta=2.0, seed=2)
    p = VineModel.fit(u, ["A", "B"]).pairs.iloc[0]
    assert p.lambda_UU > 0.4 and p.lambda_LL == 0


def test_negative_dependence_uses_rotation_or_frank():
    c = clayton_sample(4000, theta=2.0, seed=3)
    u = np.column_stack([c[:, 0], 1.0 - c[:, 1]])  # A low <-> B high
    p = VineModel.fit(u, ["A", "B"]).pairs.iloc[0]
    assert p.kendall_tau == pytest.approx(-0.5, abs=0.05)
    assert p.family in ("clayton", "gumbel", "frank")
    if p.family != "frank":
        assert p.rotation in (90, 270)
        # The tail must sit in the "A low, B high" corner, whichever variable is U1.
        corner = p.lambda_LU if p.U1 == "A" else p.lambda_UL
        assert corner > 0.4 and p.lambda_LL == 0 and p.lambda_UU == 0


def test_independent_data_selects_independence():
    u = np.random.default_rng(4).random((1500, 3))
    p = VineModel.fit(u, ["A", "B", "C"]).pairs
    assert (p.family == "indep").sum() >= 2


def test_disallowed_family_raises(monkeypatch):
    rng = np.random.default_rng(5)
    z = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=2000)
    monkeypatch.setattr(vn, "fit_controls", lambda: vn.pv.FitControlsVinecop(
        family_set=[vn.pv.BicopFamily.gaussian], selection_criterion="bic"))
    with pytest.raises(VineFitError, match="Disallowed"):
        VineModel.fit(z, ["A", "B"])


# ----------------------------------------------------------------------------
# Reproducibility and simulation
# ----------------------------------------------------------------------------
def test_fit_and_simulation_are_deterministic(returns_panel, model):
    again = VineModel.fit(returns_panel, TICKERS)
    assert vn.vine_json(again) == vn.vine_json(model)
    a = model.simulate_uniforms(20_000, seed=7)
    assert np.array_equal(a, again.simulate_uniforms(20_000, seed=7))
    assert not np.array_equal(a, model.simulate_uniforms(20_000, seed=8))


def test_common_random_numbers_with_gaussian_copula():
    seed, n = 123, 5000
    w = driver_uniforms(n, 4, seed)
    # With R = I the Gaussian copula returns Phi(eps) of the same normals.
    assert np.array_equal(w, simulate_uniforms("gaussian", np.eye(4), n, seed))
    eps = np.random.default_rng(seed).standard_normal((n, 4))
    assert np.array_equal(w, special.ndtr(eps))


def test_simulated_uniforms_are_valid_and_match_dependence(model):
    u = model.simulate_uniforms(60_000, seed=1)
    assert u.shape == (60_000, 4) and ((u > 0) & (u < 1)).all()
    for j in range(4):
        assert stats.kstest(u[:, j], "uniform").pvalue > 0.001
    for r in model.pairs[model.pairs.tree == 1].itertuples():
        i, j = TICKERS.index(r.U1), TICKERS.index(r.U2)
        tau = stats.kendalltau(u[:15_000, i], u[:15_000, j]).statistic
        assert tau == pytest.approx(r.kendall_tau, abs=0.03)


def test_inverse_rosenblatt_round_trip(model):
    w = driver_uniforms(2000, 4, 9)
    u = model.vine.inverse_rosenblatt(w)
    assert np.allclose(model.vine.rosenblatt(u), w, atol=1e-6)


def test_simulated_returns_respect_window_marginals(returns_panel, model):
    x, u = model.simulate_returns(50_000, seed=2)
    lo, hi = returns_panel.min(axis=0), returns_panel.max(axis=0)
    assert (x >= lo - 1e-15).all() and (x <= hi + 1e-15).all()
    for j in range(4):
        q = np.quantile(x[:, j], [0.05, 0.5, 0.95])
        assert np.allclose(q, np.quantile(returns_panel[:, j], [0.05, 0.5, 0.95]), atol=2e-3)


def test_var_es_ordering_and_mc_stability(model):
    w = weight_vector(tuple(TICKERS))
    r1 = model.var_es(w, n=60_000, seed=1)
    r2 = model.var_es(w, n=60_000, seed=2)
    for a in config.VAR_LEVELS:
        assert 0 < r1[a][0] < r1[a][1]
        assert r1[a][0] == pytest.approx(r2[a][0], rel=0.05)
    assert r1[0.99][0] > r1[0.95][0]


# ----------------------------------------------------------------------------
# Walk-forward: alignment, seeds, no look-ahead
# ----------------------------------------------------------------------------
WINDOW, NSIM = 60, 4000


@pytest.fixture(scope="module")
def panel():
    idx = pd.bdate_range("2015-01-01", periods=170)
    rng = np.random.default_rng(3)
    z = rng.standard_t(5, size=(170, 4)) * 0.01
    z[:, 1] += 0.8 * z[:, 0]
    return pd.DataFrame(z, index=idx, columns=TICKERS)


@pytest.fixture(scope="module")
def run(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vn.VineFitWarning)
        return walk_forward_vine_forecasts(panel, window=WINDOW, n_sim=NSIM)


def test_forecast_dates_match_older_models(panel, run):
    fc, diag, pairs = run
    m1 = walk_forward_forecasts(panel, window=WINDOW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CopulaBoundWarning)
        cop, _ = walk_forward_copula_forecasts(panel, window=WINDOW, n_sim=NSIM)
    assert fc.index.equals(m1.index) and fc.index.equals(cop.index)
    for c in ("fit_date", "window_start", "window_end", "n_obs"):
        assert (fc[c] == m1[c]).all()
    assert (fc["seed"] == cop["seed"]).all()
    assert list(diag["seed"]) == [window_seed(config.COPULA_SEED, k) for k in range(len(diag))]
    assert len(pairs) == 6 * len(diag)


def test_no_lookahead(panel, run):
    fc, _, _ = run
    assert (fc["window_end"] < fc.index).all()
    assert (fc["fit_date"] <= fc.index).all()
    # Perturb everything from a mid-sample refit day on: forecasts up to and
    # including that day must be bit-identical.
    t = fc["fit_date"].unique()[1]
    shocked = panel.copy()
    shocked.loc[t:] = shocked.loc[t:] * 5 - 0.3  # extreme losses, no artificial ties
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vn.VineFitWarning)
        fc2, _, _ = walk_forward_vine_forecasts(shocked, window=WINDOW, n_sim=NSIM)
    cols = [c for c in fc.columns if c.startswith("vcop_")]
    pd.testing.assert_frame_equal(fc.loc[:t, cols], fc2.loc[:t, cols])


def test_walk_forward_values_valid(run):
    fc, diag, _ = run
    for lab in ("95", "99"):
        assert np.isfinite(fc[f"vcop_var_{lab}"]).all()
        assert (fc[f"vcop_es_{lab}"] >= fc[f"vcop_var_{lab}"]).all()
    assert (fc["vcop_var_99"] >= fc["vcop_var_95"]).all()
    assert (diag["n_independence"] + diag["n_clayton"] + diag["n_gumbel"] + diag["n_frank"] == 6).all()


# ----------------------------------------------------------------------------
# Saved results (skipped until run_milestone5 has been executed)
# ----------------------------------------------------------------------------
def test_saved_m5_forecasts_consistent_with_m3():
    p5 = config.RESULTS_DIR / "m5_all_model_forecasts_oos.csv"
    p3 = config.RESULTS_DIR / "m3_all_model_forecasts_oos.csv"
    if not p5.exists():
        pytest.skip("run python -m src.run_milestone5 first")
    m5 = pd.read_csv(p5, index_col=0, parse_dates=True)
    m3 = pd.read_csv(p3, index_col=0, parse_dates=True)
    assert len(m5) == 3780 and m5.index.equals(m3.index)
    pd.testing.assert_frame_equal(m5[m3.columns], m3)
    assert (pd.to_datetime(m5["window_end"]) < m5.index).all()
    for c in ("vcop_var_95", "vcop_es_95", "vcop_var_99", "vcop_es_99"):
        assert np.isfinite(m5[c]).all()
