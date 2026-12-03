"""Scientific audit (issue #1): INDEPENDENT checks of the formulas in src/.

Each test compares an implementation with an analytic value, a scipy routine
or a brute-force computation written separately here - not with itself.
These tests only read data and saved results; they change nothing.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
from scipy import integrate, stats

from audit.alt_estimators import (bootstrap_intervals, empirical_cvar, format_p,
                                  rockafellar_uryasev)
from src import config
from src.backtest import (christoffersen_independence, kupiec_pof, refit_positions,
                          walk_forward_forecasts)
from src.copula import (CopulaModel, fit_t_df, gaussian_copula_logpdf, latent_correlation,
                        pseudo_observations, simulate_uniforms, t_copula_logpdf,
                        t_tail_dependence)
from src.copula_backtest import window_seed
from src.eda import gaussian_copula_joint_prob
from src.ewma import ewma_volatility
from src.returns import portfolio_returns, simple_returns
from src.risk import gaussian_var_es, historical_var_es
from src.scoring import block_bootstrap_mean, moving_block_indices, pinball_loss
from src.vine import pair_copula_table

needs_results = pytest.mark.skipif(
    not (config.RESULTS_DIR / "m3_all_model_forecasts_oos.csv").exists(), reason="saved results missing")


# ----------------------------------------------------------------------------
# Returns and daily rebalancing
# ----------------------------------------------------------------------------
def test_simple_returns_and_daily_rebalanced_portfolio():
    prices = pd.DataFrame({"SPY": [100.0, 110.0, 99.0, 108.9], "EEM": [50.0, 45.0, 49.5, 49.5],
                           "TLT": [20.0, 20.0, 21.0, 21.0], "GLD": [10.0, 10.5, 10.5, 9.45]})
    r = simple_returns(prices)
    np.testing.assert_allclose(r["SPY"], [0.10, -0.10, 0.10])
    np.testing.assert_allclose(r["GLD"], [0.05, 0.0, -0.10])
    rp = portfolio_returns(r)
    # brute force: a portfolio rebalanced to the target weights every evening
    w = config.WEIGHTS
    nav, navs = 1.0, [1.0]
    for t in range(1, len(prices)):
        hold = {k: nav * w[k] / prices[k].iloc[t - 1] for k in w}      # shares bought at t-1 close
        nav = sum(hold[k] * prices[k].iloc[t] for k in w)
        navs.append(nav)
    np.testing.assert_allclose(rp.to_numpy(), np.diff(navs) / np.array(navs[:-1]), rtol=1e-12)
    # and it is NOT buy-and-hold (weights drift there)
    bh = sum(w[k] * prices[k] / prices[k].iloc[0] for k in w)
    assert not np.allclose(rp.to_numpy(), bh.pct_change().dropna().to_numpy())


# ----------------------------------------------------------------------------
# Risk estimators
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("level", config.VAR_LEVELS)
def test_gaussian_var_es_against_scipy_integration(level):
    mu_p, sd_p = 0.0004, 0.011
    var, es = gaussian_var_es(mu_p, sd_p, level)
    loss = stats.norm(loc=-mu_p, scale=sd_p)          # L = -R_p
    assert var == pytest.approx(loss.ppf(level), rel=1e-12)
    es_int = integrate.quad(loss.ppf, level, 1, limit=200)[0] / (1 - level)
    assert es == pytest.approx(es_int, rel=1e-7)
    assert es == pytest.approx(loss.expect(lambda x: x, lb=var, conditional=True), rel=1e-7)


def test_historical_es_is_upper_tail_average_not_quantile_integral():
    """Issue example: losses [1,2,3], a = 0.5."""
    l = np.array([1.0, 2.0, 3.0])
    var, es = historical_var_es(l, 0.5)
    assert (var, es) == (2.0, 2.5)                          # documented estimator
    assert empirical_cvar(l, 0.5) == pytest.approx(8 / 3)   # quantile-integral CVaR
    assert rockafellar_uryasev(l, 0.5, q=2.0) == pytest.approx(8 / 3)


@pytest.mark.parametrize("n,level", [(1250, 0.95), (1250, 0.99), (200_000, 0.95), (200_000, 0.99)])
def test_es_estimators_agree_when_tail_count_is_integer(n, level):
    """The two ES definitions differ only through the fractional tail point.
    For 200,000 scenarios n(1-a) is an integer and they coincide; for the
    1,250-day window they differ (12.5 vs 13 tail points at 99 %)."""
    rng = np.random.default_rng(1)
    l = rng.standard_t(4, size=n)
    _, es = historical_var_es(l, level)
    cvar = empirical_cvar(l, level)
    k = int((l >= np.quantile(l, level)).sum())
    if np.isclose(n * (1 - level), k):
        assert es == pytest.approx(cvar, rel=1e-6)
    else:
        assert k == int(np.ceil(n * (1 - level)))
        assert es < cvar                                     # upper-tail average uses more points


def test_empirical_cvar_brute_force_and_continuous_limit():
    rng = np.random.default_rng(2)
    l = rng.normal(size=999)
    a = 0.97
    # brute force: quantile function on a fine grid
    u = (np.arange(2_000_000) + 0.5) / 2_000_000 * (1 - a) + a
    qf = np.sort(l)[np.ceil(len(l) * u).astype(int) - 1]
    assert empirical_cvar(l, a) == pytest.approx(qf.mean(), rel=1e-5)
    # Rockafellar-Uryasev with the lower empirical quantile gives the same value
    q_low = np.sort(l)[int(np.ceil(len(l) * a)) - 1]
    assert rockafellar_uryasev(l, a, q_low) == pytest.approx(empirical_cvar(l, a), rel=1e-12)
    # large-sample limit equals the analytic normal ES
    big = rng.normal(size=2_000_000)
    assert empirical_cvar(big, 0.99) == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, rel=5e-3)


# ----------------------------------------------------------------------------
# Copulas
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def corr3():
    return np.array([[1.0, 0.6, -0.3], [0.6, 1.0, -0.1], [-0.3, -0.1, 1.0]])


def test_gaussian_copula_logpdf_against_scipy(corr3):
    u = np.random.default_rng(3).uniform(0.001, 0.999, size=(200, 3))
    z = stats.norm.ppf(u)
    ref = stats.multivariate_normal(np.zeros(3), corr3).logpdf(z) - stats.norm.logpdf(z).sum(axis=1)
    np.testing.assert_allclose(gaussian_copula_logpdf(u, corr3), ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("nu", [2.5, 6.0, 40.0])
def test_t_copula_logpdf_against_scipy(corr3, nu):
    u = np.random.default_rng(4).uniform(0.001, 0.999, size=(200, 3))
    x = stats.t.ppf(u, nu)
    ref = stats.multivariate_t(np.zeros(3), corr3, df=nu).logpdf(x) - stats.t.logpdf(x, nu).sum(axis=1)
    np.testing.assert_allclose(t_copula_logpdf(u, corr3, nu), ref, rtol=1e-9, atol=1e-10)


def test_t_copula_density_integrates_to_one_in_2d():
    R = np.array([[1.0, 0.5], [0.5, 1.0]])
    g = (np.arange(400) + 0.5) / 400
    uu = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    assert np.exp(t_copula_logpdf(uu, R, 5.0)).mean() == pytest.approx(1.0, abs=0.01)
    assert np.exp(gaussian_copula_logpdf(uu, R)).mean() == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("kind,nu", [("gaussian", None), ("t", 4.0)])
def test_sin_tau_relation_and_simulation(corr3, kind, nu):
    """Simulated copula: uniform margins; Kendall tau = 2/pi*arcsin(rho); the
    sin(pi*tau/2) estimator recovers rho."""
    u = simulate_uniforms(kind, corr3, 20_000, seed=5, nu=nu)
    for j in range(3):
        assert stats.kstest(u[:, j], "uniform").pvalue > 0.001
    est = latent_correlation(u)
    np.testing.assert_allclose(est.tau[0, 1], 2 / np.pi * np.arcsin(0.6), atol=0.015)
    np.testing.assert_allclose(est.R, corr3, atol=0.03)


def test_t_simulation_matches_scipy_multivariate_t_tail():
    """Lower-tail co-exceedance of simulated t uniforms vs an independent scipy sampler."""
    R, nu, q = np.array([[1.0, 0.5], [0.5, 1.0]]), 4.0, 0.02
    u = simulate_uniforms("t", R, 400_000, seed=6, nu=nu)
    x = stats.multivariate_t(np.zeros(2), R, df=nu).rvs(400_000, random_state=7)
    v = stats.t.cdf(x, nu)
    ours, ref = ((u < q).all(axis=1)).mean(), ((v < q).all(axis=1)).mean()
    assert ours == pytest.approx(ref, rel=0.08)
    # theoretical limit lambda_L (approached from above as q -> 0)
    assert t_tail_dependence(0.5, nu) == pytest.approx(0.25, abs=0.01)
    assert ours / q > t_tail_dependence(0.5, nu)


def test_nu_profile_fit_recovers_true_value_and_global_max():
    R = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 1.0]])
    u = simulate_uniforms("t", R, 4000, seed=8, nu=5.0)
    u = pseudo_observations(u)
    fit = fit_t_df(u, R)
    assert fit.status == "converged" and 3.5 < fit.nu < 7.5
    fine = np.linspace(2.0, 30.0, 2801)
    ll = np.array([t_copula_logpdf(u, R, v).sum() for v in fine])
    assert fit.loglik_t >= ll.max() - 1e-6
    assert abs(fit.nu - fine[ll.argmax()]) < 0.02
    # Gaussian data -> nu goes to the upper bound
    g = pseudo_observations(simulate_uniforms("gaussian", R, 4000, seed=9))
    assert fit_t_df(g, R).nu > 30


def test_spearman_to_gaussian_rho_and_joint_probability():
    rho = 0.55
    rho_s = 6 / np.pi * np.arcsin(rho / 2)                 # Gaussian: Spearman from Pearson
    assert 2 * np.sin(np.pi * rho_s / 6) == pytest.approx(rho, rel=1e-12)
    # orthant probability, Sheppard: P(Z1<0, Z2<0) = 1/4 + arcsin(rho)/(2 pi)
    assert gaussian_copula_joint_prob(0.5, rho) == pytest.approx(0.25 + np.arcsin(rho) / (2 * np.pi), abs=1e-6)
    assert gaussian_copula_joint_prob(0.05, 0.0) == pytest.approx(0.0025, abs=1e-7)
    z = np.random.default_rng(10).multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=1_000_000)
    q = 0.05
    mc = ((z[:, 0] < stats.norm.ppf(q)) & (z[:, 1] < stats.norm.ppf(q))).mean()
    assert gaussian_copula_joint_prob(q, rho) == pytest.approx(mc, rel=0.03)


def test_vine_taildep_corner_order_by_simulation():
    """pyvinecopulib's taildep matrix is [U1 corner][U2 corner] with 0 = low,
    1 = high. Checked for every rotation against simulated corner frequencies."""
    corners = {"LL": (0, 0), "UU": (1, 1), "LU": (0, 1), "UL": (1, 0)}
    q = 0.005
    for fam, par in (("clayton", 3.0), ("gumbel", 2.5)):
        for rot in (0, 90, 180, 270):
            bc = pv.Bicop(family=getattr(pv.BicopFamily, fam), rotation=rot, parameters=np.array([[par]]))
            u = bc.sample(300_000, seeds=[11, 12, 13])
            emp = {}
            for c, (i, j) in corners.items():
                a = u[:, 0] < q if i == 0 else u[:, 0] > 1 - q
                b = u[:, 1] < q if j == 0 else u[:, 1] > 1 - q
                emp[c] = (a & b).mean() / q
            strong = max(emp, key=emp.get)
            m = np.asarray(bc.taildep)
            assert m[corners[strong]] > 0.6 and m.sum() == pytest.approx(m[corners[strong]])
            # and pair_copula_table copies the same corner into its labelled column
            tab = _one_edge_table(bc)
            assert tab[f"lambda_{strong}"] == pytest.approx(m[corners[strong]])


def _one_edge_table(bc):
    vine = pv.Vinecop.from_structure(structure=pv.DVineStructure(order=[1, 2]), pair_copulas=[[bc]])
    return pair_copula_table(vine, ["A", "B"]).iloc[0]


@pytest.mark.parametrize("swap", [False, True])
def test_fitted_vine_labels_tail_corner_with_correct_tickers(swap):
    """End-to-end: X low & Y high is the dependent corner (rotated Clayton).
    Whatever the column order, the fitted table must put that corner on the
    labels X (low) and Y (high)."""
    from src.vine import VineModel
    bc = pv.Bicop(family=pv.BicopFamily.clayton, rotation=270, parameters=np.array([[4.0]]))
    uv = bc.sample(3000, seeds=[21, 22])                     # column 0 = X, column 1 = Y
    z = np.random.default_rng(23).uniform(size=3000)
    data = np.column_stack([uv[:, 1], uv[:, 0], z]) if swap else np.column_stack([uv[:, 0], uv[:, 1], z])
    names = ["Y", "X", "Z"] if swap else ["X", "Y", "Z"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdl = VineModel.fit(data, names)
    row = mdl.pairs[(mdl.pairs.tree == 1) & mdl.pairs.pair.isin(["X-Y", "Y-X"])].iloc[0]
    x_low_y_high = row.lambda_LU if row.U1 == "X" else row.lambda_UL
    assert row.family == "clayton" and x_low_y_high > 0.7
    assert max(row.lambda_LL, row.lambda_UU) == 0.0


# ----------------------------------------------------------------------------
# Coverage tests and scoring
# ----------------------------------------------------------------------------
def test_kupiec_against_binomial_likelihood_ratio():
    n, x, p = 3780, 27, 0.01
    hits = np.zeros(n, bool)
    hits[:x] = True
    lr, pv_ = kupiec_pof(hits, p)
    ll0 = stats.binom.logpmf(x, n, p)
    ll1 = stats.binom.logpmf(x, n, x / n)
    assert lr == pytest.approx(-2 * (ll0 - ll1), rel=1e-10)
    assert pv_ == pytest.approx(stats.chi2.sf(lr, 1), rel=1e-12)
    assert kupiec_pof(np.zeros(100, bool), 0.01)[0] == pytest.approx(-2 * 100 * np.log(0.99))


def test_christoffersen_by_hand():
    h = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0])
    lr, p, c = christoffersen_independence(h)
    pairs = list(zip(h[:-1], h[1:]))
    n = {k: sum(1 for a, b in pairs if (a, b) == k) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]}
    assert (c["n00"], c["n01"], c["n10"], c["n11"]) == (n[0, 0], n[0, 1], n[1, 0], n[1, 1])
    p01, p11 = n[0, 1] / (n[0, 0] + n[0, 1]), n[1, 1] / (n[1, 0] + n[1, 1])
    pi = (n[0, 1] + n[1, 1]) / len(pairs)
    l1 = stats.binom.logpmf(n[0, 1], n[0, 0] + n[0, 1], p01) + stats.binom.logpmf(n[1, 1], n[1, 0] + n[1, 1], p11)
    l0 = stats.binom.logpmf(n[0, 1], n[0, 0] + n[0, 1], pi) + stats.binom.logpmf(n[1, 1], n[1, 0] + n[1, 1], pi)
    assert lr == pytest.approx(-2 * (l0 - l1), rel=1e-10)      # binomial coefficients cancel
    assert p == pytest.approx(stats.chi2.sf(lr, 1))
    # no consecutive hits: finite statistic, n11 = 0 handled
    lr0, _, c0 = christoffersen_independence(np.array([0, 1, 0, 0, 1, 0, 0, 0]))
    assert c0["n11"] == 0 and np.isfinite(lr0)


def test_pinball_sign_and_strict_consistency():
    rng = np.random.default_rng(12)
    loss = rng.standard_t(5, size=200_000)
    for a in config.VAR_LEVELS:
        grid = np.linspace(np.quantile(loss, a) - 0.5, np.quantile(loss, a) + 0.5, 201)
        score = [pinball_loss(np.full_like(loss, v), loss, a).mean() for v in grid]
        best = grid[int(np.argmin(score))]
        # empirical minimiser = sample quantile (to grid resolution), close to the true quantile
        assert abs(best - np.quantile(loss, a, method="inverted_cdf")) <= grid[1] - grid[0]
        assert abs(best - stats.t.ppf(a, 5)) < 0.06
        s = pinball_loss(np.full(3, 1.0), np.array([0.5, 1.0, 2.0]), a)
        np.testing.assert_allclose(s, [(1 - a) * 0.5, 0.0, a * 1.0])   # >= 0, hit side weighted by a
        assert (s >= 0).all()


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------
def test_moving_block_indices_are_contiguous_blocks_with_uniform_starts():
    n, b = 103, 20
    rng = np.random.default_rng(13)
    idx = moving_block_indices(n, b, rng)
    assert idx.size == n and idx.min() >= 0 and idx.max() <= n - 1
    blocks = idx[: (n // b) * b].reshape(-1, b)
    assert (np.diff(blocks, axis=1) == 1).all()
    starts = np.concatenate([moving_block_indices(n, b, rng)[::b] for _ in range(4000)])
    assert starts.min() == 0 and starts.max() == n - b
    assert stats.chisquare(np.bincount(starts, minlength=n - b + 1)).pvalue > 0.001


def test_alternative_intervals_reuse_the_original_resamples():
    d = np.random.default_rng(14).standard_t(3, size=500) * 1e-4 + 2e-5
    orig = block_bootstrap_mean(d)
    alt = bootstrap_intervals(d)
    assert alt["mean_diff"] == orig["mean_diff"] and alt["p_value"] == orig["p_value"]
    assert alt["ci_percentile"] == (orig["ci_low"], orig["ci_high"])
    assert alt["boot_se"] == orig["boot_se"]
    m = alt["mean_diff"]
    lo_b, hi_b = alt["ci_basic"]
    assert lo_b + orig["ci_high"] == pytest.approx(2 * m) and hi_b + orig["ci_low"] == pytest.approx(2 * m)


def test_symmetric_interval_is_dual_to_centred_p_value_on_skewed_data():
    """On a skewed series the percentile CI and the centred p-value can
    disagree at 5 %; the symmetric interval never does."""
    rng = np.random.default_rng(15)
    disagreements = 0
    for rep in range(40):
        d = -(rng.lognormal(0, 1.5, size=400) - np.exp(1.5 ** 2 / 2)) * 1e-4 - 4e-5 * rng.uniform()
        r = bootstrap_intervals(d, n_resamples=500, seed=rep)
        sym_excl = not (r["ci_symmetric"][0] <= 0 <= r["ci_symmetric"][1])
        perc_excl = not (r["ci_percentile"][0] <= 0 <= r["ci_percentile"][1])
        assert sym_excl == (r["p_value"] < 0.05) or abs(r["p_value"] - 0.05) < 0.005
        disagreements += perc_excl != (r["p_value"] < 0.05)
    assert disagreements > 0          # the reported percentile/p combination can conflict


def test_bootstrap_size_under_null():
    """iid mean-zero data: the centred p-value rejects at roughly the nominal rate."""
    rng = np.random.default_rng(16)
    ps = [block_bootstrap_mean(rng.normal(size=300), block=5, n_resamples=300, seed=s)["p_value"]
          for s in range(150)]
    assert 0.01 <= np.mean(np.array(ps) < 0.05) <= 0.12


def test_p_value_never_displayed_as_exact_zero():
    assert format_p(0, 2000).startswith("< 1/2001")
    d = np.full(200, 1e-4) + np.random.default_rng(17).normal(scale=1e-7, size=200)
    r = bootstrap_intervals(d, n_resamples=200)
    assert r["p_value"] == 0.0 and r["p_plus_one"] == pytest.approx(1 / 201)


# ----------------------------------------------------------------------------
# EWMA
# ----------------------------------------------------------------------------
def test_portfolio_ewma_against_pandas_ewm():
    r = pd.Series(np.random.default_rng(18).normal(scale=0.01, size=600),
                  index=pd.bdate_range("2010-01-01", periods=600))
    lam, p0 = 0.94, 250
    ours = ewma_volatility(r, lam, p0)
    # pandas: s_t = lam s_{t-1} + (1-lam) x_t with s_{p0} seeded; feed x_t = r_{t-1}^2
    x = (r ** 2).shift(1).iloc[p0:].copy()
    x.iloc[0] = np.mean(r.iloc[:p0] ** 2)
    ref = np.sqrt(x.ewm(alpha=1 - lam, adjust=False).mean())
    np.testing.assert_allclose(ours.iloc[p0:].to_numpy(), ref.to_numpy(), rtol=1e-12)
    assert ours.iloc[:p0].isna().all()
    # weight of the initial value at the first OOS forecast (position 1250)
    assert lam ** (1250 - p0) < 1e-26


def test_ewma_no_leakage_perturbation():
    r = pd.Series(np.random.default_rng(19).normal(scale=0.01, size=400))
    base = ewma_volatility(r, 0.94, 50)
    for t in (50, 120, 399):
        s = r.copy()
        s.iloc[t:] = 0.3
        pd.testing.assert_series_equal(base.iloc[: t + 1], ewma_volatility(s, 0.94, 50).iloc[: t + 1])


# ----------------------------------------------------------------------------
# Timing / no leakage on the real protocol and saved results
# ----------------------------------------------------------------------------
def test_gauss_hs_walk_forward_no_lookahead_perturbation():
    rng = np.random.default_rng(20)
    idx = pd.bdate_range("2015-01-01", periods=260)
    rets = pd.DataFrame(rng.normal(scale=0.01, size=(260, 4)), index=idx, columns=config.TICKERS)
    base = walk_forward_forecasts(rets, window=120)
    cols = [c for c in base.columns if c.startswith(("gauss_", "hs_"))]
    for t in (base.index[0], base["fit_date"].unique()[2]):
        shocked = rets.copy()
        shocked.loc[t:] = 0.2
        new = walk_forward_forecasts(shocked, window=120)
        # every forecast whose model was fitted on or before t used only data before t
        unaffected = base.index[base["fit_date"] <= t]
        assert t in unaffected
        pd.testing.assert_frame_equal(base.loc[unaffected, cols], new.loc[unaffected, cols])
        later_fit = base.index[base["fit_date"] > t]
        assert not np.allclose(base.loc[later_fit, cols], new.loc[later_fit, cols])


@needs_results
def test_saved_oos_protocol_dates_windows_seeds():
    fc = pd.read_csv(config.RESULTS_DIR / "m3_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    for c in ("fit_date", "window_start", "window_end"):
        fc[c] = pd.to_datetime(fc[c])
    assert len(fc) == 3780 and str(fc.index[0].date()) == "2010-12-21" and str(fc.index[-1].date()) == "2025-12-31"
    assert fc["fit_date"].nunique() == 181 and (fc["n_obs"] == config.CALIBRATION_WINDOW).all()
    assert (fc["window_end"] < fc.index).all() and (fc["fit_date"] <= fc.index).all()
    fits = list(fc["fit_date"].unique())
    expected = [window_seed(config.COPULA_SEED, k) for k in range(len(fits))]
    assert list(fc.groupby("fit_date", sort=True)["seed"].first()) == expected
    # refit days are the first trading day of each month after the first window
    for later in fits[1:]:
        prev = fc.index[fc.index < later][-1]
        assert prev.month != later.month
    for lab in ("95", "99"):
        for m in ("gauss", "hs", "gcop", "tcop"):
            assert (fc[f"{m}_es_{lab}"] >= fc[f"{m}_var_{lab}"] - 1e-12).all()
        assert (fc["hs_var_99"] >= fc["hs_var_95"]).all()


@needs_results
def test_saved_ewma_scale_matches_independent_recursion():
    fc = pd.read_csv(config.RESULTS_DIR / "m4_ewma_adjusted_forecasts_oos.csv", index_col=0, parse_dates=True)
    orig = pd.read_csv(config.RESULTS_DIR / "m3_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    np.testing.assert_allclose(fc["scale"], fc["ewma_vol"] / fc["window_vol"], rtol=1e-6)
    np.testing.assert_allclose(fc["tcop_var_99"], orig["tcop_var_99"] * fc["scale"], rtol=1e-6)
    assert (fc.index == orig.index).all()
    # realised loss is the next-day outcome, never part of the scale
    assert not np.allclose(fc["ewma_vol"].shift(-1).dropna(), fc["ewma_vol"].iloc[:-1])


def test_refit_positions_monthly_rule():
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    pos = refit_positions(idx, 100, "monthly")
    assert pos[0] == 100
    assert all(idx[p].month != idx[p - 1].month for p in pos[1:])
    assert len(pos) == 1 + sum(1 for p in range(101, len(idx)) if idx[p].month != idx[p - 1].month)


def test_copula_model_var_es_uses_same_estimator_as_hs():
    x = np.random.default_rng(21).standard_t(4, size=(400, 4)) * 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdl = CopulaModel.fit(x)
    w = np.array([0.4, 0.2, 0.2, 0.2])
    out = mdl.var_es("t", w, n=20_000, seed=3)
    sim, _ = mdl.simulate_returns("t", 20_000, 3)
    for a in config.VAR_LEVELS:
        assert out[a] == historical_var_es(-(sim @ w), a)
