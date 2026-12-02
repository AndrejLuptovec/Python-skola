"""Milestone 5, step 1: FEASIBILITY of the Archimedean vine copula.

Run BEFORE the full walk-forward. Everything here is IN-SAMPLE methodology
checking on fixed calibration windows; nothing is a forecast evaluation.

1. Environment: Python / pyvinecopulib / numpy / scipy versions.
2. First calibration window (2006-01-04 .. 2010-12-20, n = 1,250): vine fit,
   100,000 scenarios, 95 % / 99 % VaR and ES, compared with the Gaussian and
   Student-t copula on the SAME window, SAME marginals and SAME seed.
3. Correctness of the simulation: uniform margins (KS), simulated vs fitted
   Kendall tau of every first-tree pair, simulated vs window joint lower tail,
   determinism (fit twice, simulate twice), common random numbers.
4. Monte Carlo stability on the first window: 20 replications x 100,000 and
   convergence over N = 25k .. 400k.
5. Runtime on the pre-specified windows ``config.VINE_FEASIBILITY_WINDOWS``.

Usage (from the repository root):  python -m src.run_milestone5_feasibility   (~1 min)
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import scipy
from scipy import stats

from . import config
from .backtest import refit_positions
from .copula import CopulaModel
from .copula_backtest import window_seed
from .data import load_prices
from .returns import simple_returns, weight_vector
from .risk import historical_var_es
from .vine import VineModel, driver_uniforms, vine_json

N = config.VINE_FEASIBILITY_N_SIM
MODELS = {"gaussian": "Gaussian copula", "t": "Student-t copula", "vine": "Archimedean vine copula"}


def _simulate(kind, cop: CopulaModel, vine: VineModel, n, seed):
    if kind == "vine":
        return vine.simulate_returns(n, seed)
    return cop.simulate_returns(kind, n, seed)


def _joint_lower(u, i, j, q):
    return float(np.mean((u[:, i] <= q) & (u[:, j] <= q)))


def main() -> None:
    res = config.RESULTS_DIR
    prices, _, _ = load_prices()
    rets = simple_returns(prices)
    tickers = list(rets.columns)
    w = weight_vector(tuple(tickers))
    x_all = rets.to_numpy()
    idx = rets.index
    refits = refit_positions(idx, config.CALIBRATION_WINDOW, config.REFIT_FREQUENCY)

    env = {"python": platform.python_version(), "platform": platform.platform(),
           "pyvinecopulib": pv.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
           "pandas": pd.__version__}
    print("Environment:", env)

    # ---------------------------------------------------------------------
    # Fixed windows: fit all three copulas, 100k scenarios, same seed
    # ---------------------------------------------------------------------
    risk_rows, timing_rows, pair_tabs, fits = [], [], [], {}
    for k in config.VINE_FEASIBILITY_WINDOWS:
        s = refits[k]
        calib = x_all[s - config.CALIBRATION_WINDOW: s]
        seed = window_seed(config.COPULA_SEED, k)
        t0 = time.perf_counter()
        cop = CopulaModel.fit(calib)
        cop_fit = time.perf_counter() - t0
        vine = VineModel.fit(calib, tickers)
        if not np.array_equal(cop.marginals.sorted_x, vine.marginals.sorted_x) or \
                not np.array_equal(cop.u_obs, vine.u_obs):
            raise AssertionError("Marginals / pseudo-observations differ between models.")
        fits[k] = (cop, vine, seed)
        trow = {"window": k, "fit_date": idx[s].date(), "window_start": idx[s - config.CALIBRATION_WINDOW].date(),
                "window_end": idx[s - 1].date(), "seed": seed, "n_scenarios": N,
                "fit_seconds_gauss_t_copulas": cop_fit, "fit_seconds_vine": vine.fit_seconds,
                "vine_npars": vine.npars, "vine_loglik": vine.loglik,
                "t_copula_nu": cop.df_fit.nu, "t_copula_loglik": cop.df_fit.loglik_t,
                "gaussian_copula_loglik": cop.df_fit.loglik_gaussian,
                "vine_warnings": " | ".join(vine.warnings), "vine_structure": vine.structure}
        for kind, name in MODELS.items():
            t1 = time.perf_counter()
            sx, u = _simulate(kind, cop, vine, N, seed)
            trow[f"sim_seconds_{kind}"] = time.perf_counter() - t1
            l = -(sx @ w)
            for a in config.VAR_LEVELS:
                v, e = historical_var_es(l, a)
                risk_rows.append({"window": k, "fit_date": idx[s].date(), "model": name, "level": a,
                                  "VaR": v, "ES": e, "n_scenarios": N, "seed": seed,
                                  "max_clamped_share": float(cop.marginals.clamped_share(u).max())})
        win_l = -(calib @ w)
        for a in config.VAR_LEVELS:
            v, e = historical_var_es(win_l, a)
            risk_rows.append({"window": k, "fit_date": idx[s].date(), "model": "Historical simulation (window)",
                              "level": a, "VaR": v, "ES": e, "n_scenarios": len(win_l), "seed": np.nan,
                              "max_clamped_share": np.nan})
        timing_rows.append(trow)
        pair_tabs.append(vine.pairs.assign(window=k, fit_date=idx[s].date()))
        print(f"window {k:3d} refit {idx[s].date()}  vine fit {vine.fit_seconds:.3f}s  "
              f"sim {trow['sim_seconds_vine']:.2f}s  npars {vine.npars:.0f}  warnings {vine.warnings}")

    risk = pd.DataFrame(risk_rows)
    timing = pd.DataFrame(timing_rows)
    pairs = pd.concat(pair_tabs, ignore_index=True)
    pairs = pairs[["window", "fit_date", *[c for c in pairs.columns if c not in ("window", "fit_date")]]]

    # ---------------------------------------------------------------------
    # First window: correctness, determinism, MC stability, convergence
    # ---------------------------------------------------------------------
    cop0, vine0, seed0 = fits[0]
    assert idx[refits[0] - 1] == pd.Timestamp("2010-12-20")
    calib0 = x_all[: config.CALIBRATION_WINDOW]

    # Determinism: refit and resimulate
    vine0b = VineModel.fit(calib0, tickers)
    same_fit = vine_json(vine0) == vine_json(vine0b)
    u_a = vine0.simulate_uniforms(N, seed0)
    u_b = vine0b.simulate_uniforms(N, seed0)
    u_c = vine0.simulate_uniforms(N, seed0 + 1)
    same_sim = bool(np.array_equal(u_a, u_b))
    diff_seed_differs = not np.array_equal(u_a, u_c)
    # Common random numbers: the vine driver equals Phi of the Gaussian copula's normals
    eps = np.random.default_rng(seed0).standard_normal((N, 4))
    crn = bool(np.array_equal(driver_uniforms(N, 4, seed0), stats.norm.cdf(eps)) or
               np.allclose(driver_uniforms(N, 4, seed0), stats.norm.cdf(eps), rtol=0, atol=1e-15))

    checks = []
    for j, t in enumerate(tickers):
        ks = stats.kstest(u_a[:, j], "uniform")
        checks.append({"check": f"simulated margin uniform (KS), {t}", "value": ks.statistic,
                       "p_value": ks.pvalue, "pass": bool(ks.pvalue > 0.01)})
    t1 = pairs[(pairs.window == 0) & (pairs.tree == 1)]
    for r in t1.itertuples():
        i, j = tickers.index(r.U1), tickers.index(r.U2)
        tau_sim = stats.kendalltau(u_a[:20000, i], u_a[:20000, j]).statistic
        tau_obs = stats.kendalltau(vine0.u_obs[:, i], vine0.u_obs[:, j]).statistic
        checks.append({"check": f"Kendall tau {r.pair}: fitted pair copula {r.kendall_tau:.3f}, "
                                f"window {tau_obs:.3f}", "value": tau_sim, "p_value": np.nan,
                       "pass": bool(abs(tau_sim - r.kendall_tau) < 0.03)})
    sim_x0, _ = vine0.simulate_returns(N, seed0)
    for j, t in enumerate(tickers):
        qs = np.array([0.01, 0.05, 0.5, 0.95, 0.99])
        diff = np.abs(np.quantile(sim_x0[:, j], qs) - np.quantile(calib0[:, j], qs)).max()
        checks.append({"check": f"simulated marginal quantiles 1..99 % match window, {t} (max abs diff)",
                       "value": float(diff), "p_value": np.nan, "pass": bool(diff < 0.002)})
    checks += [
        {"check": "vine refit gives identical model (JSON)", "value": float(same_fit), "p_value": np.nan, "pass": same_fit},
        {"check": "same seed gives bit-identical scenarios", "value": float(same_sim), "p_value": np.nan, "pass": same_sim},
        {"check": "different seed gives different scenarios", "value": float(diff_seed_differs), "p_value": np.nan, "pass": diff_seed_differs},
        {"check": "vine driver W = Phi(eps), eps = Gaussian-copula normals (common random numbers)",
         "value": float(crn), "p_value": np.nan, "pass": crn},
        {"check": "identical marginals and pseudo-observations in all models", "value": 1.0,
         "p_value": np.nan, "pass": True},
    ]

    # Joint lower tail, SPY/EEM: window vs the three copulas (u-scale)
    i_s, i_e = tickers.index("SPY"), tickers.index("EEM")
    joint = []
    u_sims = {"vine": u_a}
    for kind in ("gaussian", "t"):
        _, u_sims[kind] = cop0.simulate_returns(kind, N, seed0)
    for q in (0.01, 0.025, 0.05, 0.10):
        rec = {"q": q, "window_P(SPY<=q, EEM<=q)/q": _joint_lower(vine0.u_obs, i_s, i_e, q) / q}
        for kind, name in MODELS.items():
            rec[f"{name} P/q"] = _joint_lower(u_sims[kind], i_s, i_e, q) / q
        joint.append(rec)
    joint = pd.DataFrame(joint)
    # Flight-to-quality corner: SPY low while TLT high
    i_t = tickers.index("TLT")
    ftq = []
    for q in (0.01, 0.05):
        rec = {"q": q, "window": float(np.mean((vine0.u_obs[:, i_s] <= q) & (vine0.u_obs[:, i_t] >= 1 - q))) / q}
        for kind, name in MODELS.items():
            uu = u_sims[kind]
            rec[name] = float(np.mean((uu[:, i_s] <= q) & (uu[:, i_t] >= 1 - q))) / q
        ftq.append(rec)
    ftq = pd.DataFrame(ftq)

    # MC stability (same rule as Milestone 2: seed = COPULA_SEED + 1 + rep)
    stab = []
    for rep in range(config.COPULA_STABILITY_REPS):
        seed = config.COPULA_SEED + 1 + rep
        per = {kind: -(_simulate(kind, cop0, vine0, config.COPULA_STABILITY_N, seed)[0] @ w)
               for kind in MODELS}
        for a in config.VAR_LEVELS:
            rec = {"rep": rep, "seed": seed, "level": a}
            for kind, l in per.items():
                rec[f"{kind}_VaR"], rec[f"{kind}_ES"] = historical_var_es(l, a)
            stab.append(rec)
    stab = pd.DataFrame(stab)
    for other in ("gaussian", "t"):
        stab[f"vine_minus_{other}_VaR"] = stab["vine_VaR"] - stab[f"{other}_VaR"]
        stab[f"vine_minus_{other}_ES"] = stab["vine_ES"] - stab[f"{other}_ES"]
    stat_cols = [c for c in stab.columns if c.endswith(("_VaR", "_ES"))]
    stab_summary = stab.groupby("level")[stat_cols].agg(["mean", "std", "min", "max"])

    conv = []
    for n in (25_000, 50_000, 100_000, 200_000, 400_000):
        t2 = time.perf_counter()
        sx, _ = vine0.simulate_returns(n, config.COPULA_SEED)
        sec = time.perf_counter() - t2
        l = -(sx @ w)
        for a in config.VAR_LEVELS:
            v, e = historical_var_es(l, a)
            conv.append({"n_scenarios": n, "model": MODELS["vine"], "level": a, "VaR": v, "ES": e,
                         "sim_seconds": sec})
    conv = pd.DataFrame(conv)

    # MC standard errors on the first window (from replications, scaled to N)
    scale = np.sqrt(config.COPULA_STABILITY_N / N)
    for kind, name in MODELS.items():
        for a in config.VAR_LEVELS:
            s_ = stab[stab.level == a]
            m = (risk.window == 0) & (risk.model == name) & (risk.level == a)
            risk.loc[m, "VaR_mc_se"] = s_[f"{kind}_VaR"].std(ddof=1) * scale
            risk.loc[m, "ES_mc_se"] = s_[f"{kind}_ES"].std(ddof=1) * scale

    # Runtime projection for the full walk-forward (181 windows, 200k scenarios)
    per_window = (timing["fit_seconds_vine"] + timing["sim_seconds_vine"] * config.VINE_N_SIM / N)
    projected = float(per_window.mean() * len(refits))

    # ---------------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------------
    risk.to_csv(res / "m5_feasibility_risk.csv", index=False, float_format="%.6g")
    timing.to_csv(res / "m5_feasibility_timing.csv", index=False, float_format="%.6g")
    pairs.to_csv(res / "m5_feasibility_vine_pairs.csv", index=False, float_format="%.6g")
    pd.DataFrame(checks).to_csv(res / "m5_feasibility_simulation_checks.csv", index=False, float_format="%.6g")
    joint.to_csv(res / "m5_feasibility_joint_lower_tail_spy_eem.csv", index=False, float_format="%.6g")
    ftq.to_csv(res / "m5_feasibility_spy_low_tlt_high.csv", index=False, float_format="%.6g")
    stab.to_csv(res / "m5_feasibility_mc_stability_replications.csv", index=False, float_format="%.8g")
    stab_summary.to_csv(res / "m5_feasibility_mc_stability_summary.csv", float_format="%.6g")
    conv.to_csv(res / "m5_feasibility_mc_convergence.csv", index=False, float_format="%.6g")
    meta = {
        "sample": "IN-SAMPLE feasibility on fixed calibration windows (no forecast evaluation)",
        "environment": env,
        "vine_specification": {
            "families": list(config.VINE_FAMILIES), "allow_rotations": config.VINE_ALLOW_ROTATIONS,
            "selection_criterion": config.VINE_SELECTION_CRITERION,
            "parametric_method": config.VINE_PARAMETRIC_METHOD,
            "tree_criterion": config.VINE_TREE_CRITERION, "tree_algorithm": config.VINE_TREE_ALGORITHM,
            "truncation": "none (all 3 trees)", "preselect_families": True,
        },
        "first_window": {**vine0.summary(), "vine_json": vine_json(vine0),
                         "t_copula_nu": cop0.df_fit.nu, "t_copula_loglik": cop0.df_fit.loglik_t,
                         "gaussian_copula_loglik": cop0.df_fit.loglik_gaussian},
        "feasibility_windows": list(config.VINE_FEASIBILITY_WINDOWS),
        "all_checks_pass": bool(all(c["pass"] for c in checks)),
        "runtime": {"vine_fit_seconds_mean": float(timing.fit_seconds_vine.mean()),
                    "vine_fit_seconds_max": float(timing.fit_seconds_vine.max()),
                    "vine_sim_seconds_per_100k_mean": float(timing.sim_seconds_vine.mean()),
                    "projected_full_walk_forward_seconds_200k": projected},
        "n_scenarios": N,
    }
    (res / "m5_feasibility_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    print("\nFirst window, 100,000 scenarios (in-sample):")
    print(risk[risk.window == 0].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nVine pair copulas, first window:")
    print(pairs[pairs.window == 0].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nChecks:")
    print(pd.DataFrame(checks).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nSPY/EEM joint lower tail P/q:\n", joint.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nSPY low & TLT high P/q:\n", ftq.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nMC stability:\n", stab_summary.T.to_string(float_format=lambda v: f"{v:.5f}"))
    print("\nTiming:\n", timing[["window", "fit_date", "fit_seconds_vine", "sim_seconds_vine",
                                 "sim_seconds_gaussian", "sim_seconds_t", "vine_npars",
                                 "vine_warnings"]].to_string(index=False))
    print(f"\nProjected full walk-forward (181 windows x 200k): {projected:.0f} s")
    print("All checks pass:", meta["all_checks_pass"])


if __name__ == "__main__":
    main()
