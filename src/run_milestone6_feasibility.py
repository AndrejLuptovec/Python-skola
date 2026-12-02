"""Milestone 6, step 1: FEASIBILITY of the six-asset portfolio (robustness check).

Run BEFORE the six-asset walk-forward. IN-SAMPLE checks on fixed calibration
windows only; nothing here is a forecast evaluation.

1. Data: the six-asset panel (SPY, EEM, TLT, GLD, IWM, LQD) from the same pinned
   file, quality and availability audit, identical trading calendar.
2. First calibration window (2006-01-04 .. 2010-12-20, n = 1,250): Gaussian,
   Student-t and Archimedean vine copula (15 pair copulas) on the SAME window,
   SAME empirical marginals, SAME seed, 100,000 scenarios; 95 / 99 % VaR and ES.
3. Correctness of the six-dimensional simulation: uniform margins (KS),
   simulated vs fitted Kendall tau of every first-tree pair, marginal
   quantiles, determinism, common random numbers, valid vine (15 pair copulas,
   allowed families only).
4. Monte Carlo stability on the first window (20 x 100,000) and convergence of
   the vine over N = 25k .. 400k.
5. Runtime on the pre-specified windows ``config.M6_FEASIBILITY_WINDOWS`` and a
   projection for the full walk-forward with 200,000 scenarios.

Usage (from the repository root):  python -m src.run_milestone6_feasibility   (~1 min)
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
from .m6 import check_weights, data_audit, load_m6
from .risk import historical_var_es
from .vine import ALLOWED_FAMILIES, VineModel, driver_uniforms, vine_json

N = config.VINE_FEASIBILITY_N_SIM
MODELS = {"gaussian": "Gaussian copula", "t": "Student-t copula", "vine": "Archimedean vine copula"}


def _simulate(kind, cop: CopulaModel, vine: VineModel, n, seed):
    if kind == "vine":
        return vine.simulate_returns(n, seed)
    return cop.simulate_returns(kind, n, seed)


def main() -> None:
    res = config.RESULTS_DIR
    rets, prices, raw, sha = load_m6()
    tickers = list(rets.columns)
    d = len(tickers)
    w = check_weights()
    x_all = rets.to_numpy()
    idx = rets.index
    W = config.CALIBRATION_WINDOW
    refits = refit_positions(idx, W, config.REFIT_FREQUENCY)
    audit = data_audit(raw, prices, rets, sha)
    (res / "m6_data_audit.json").write_text(json.dumps(audit, indent=2))

    env = {"python": platform.python_version(), "platform": platform.platform(),
           "pyvinecopulib": pv.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
           "pandas": pd.__version__}
    print("Environment:", env)
    print("Data: sha256 OK =", audit["same_file_as_milestones_1_5"], "| dates", audit["price_dates"],
          "| all tickers available before start:", audit["all_tickers_available_before_period_start"])

    risk_rows, timing_rows, pair_tabs, fits = [], [], [], {}
    for k in config.M6_FEASIBILITY_WINDOWS:
        s = refits[k]
        calib = x_all[s - W: s]
        seed = window_seed(config.COPULA_SEED, k)
        t0 = time.perf_counter()
        cop = CopulaModel.fit(calib)
        cop_fit = time.perf_counter() - t0
        vine = VineModel.fit(calib, tickers)
        if not np.array_equal(cop.marginals.sorted_x, vine.marginals.sorted_x) or \
                not np.array_equal(cop.u_obs, vine.u_obs):
            raise AssertionError("Marginals / pseudo-observations differ between models.")
        fits[k] = (cop, vine, seed)
        trow = {"window": k, "fit_date": idx[s].date(), "window_start": idx[s - W].date(),
                "window_end": idx[s - 1].date(), "seed": seed, "n_scenarios": N,
                "fit_seconds_gauss_t_copulas": cop_fit, "fit_seconds_vine": vine.fit_seconds,
                "vine_n_pair_copulas": len(vine.pairs), "vine_npars": vine.npars,
                "vine_n_independence": int((vine.pairs.family == "indep").sum()),
                "vine_loglik": vine.loglik, "vine_bic": vine.bic,
                "t_copula_nu": cop.df_fit.nu, "t_copula_nu_status": cop.df_fit.status,
                "t_copula_loglik": cop.df_fit.loglik_t,
                "gaussian_copula_loglik": cop.df_fit.loglik_gaussian,
                "pd_corrected": cop.corr.corrected,
                "vine_warnings": " | ".join(vine.warnings), "vine_structure": vine.structure}
        for kind, name in MODELS.items():
            t1 = time.perf_counter()
            sx, u = _simulate(kind, cop, vine, N, seed)
            trow[f"sim_seconds_{kind}"] = time.perf_counter() - t1
            if not np.isfinite(sx).all():
                raise AssertionError(f"Non-finite simulated returns ({kind}, window {k}).")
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
              f"sim {trow['sim_seconds_vine']:.2f}s  npars {vine.npars:.0f}  "
              f"copula fit {cop_fit:.2f}s  nu {cop.df_fit.nu:.2f}  warnings {vine.warnings}")

    risk = pd.DataFrame(risk_rows)
    timing = pd.DataFrame(timing_rows)
    pairs = pd.concat(pair_tabs, ignore_index=True)
    pairs = pairs[["window", "fit_date", *[c for c in pairs.columns if c not in ("window", "fit_date")]]]

    # ---------------------------------------------------------------------
    # First window: correctness, determinism, MC stability, convergence
    # ---------------------------------------------------------------------
    cop0, vine0, seed0 = fits[0]
    assert idx[refits[0] - 1] == pd.Timestamp("2010-12-20")
    calib0 = x_all[:W]
    vine0b = VineModel.fit(calib0, tickers)
    same_fit = vine_json(vine0) == vine_json(vine0b)
    u_a = vine0.simulate_uniforms(N, seed0)
    same_sim = bool(np.array_equal(u_a, vine0b.simulate_uniforms(N, seed0)))
    diff_seed_differs = not np.array_equal(u_a, vine0.simulate_uniforms(N, seed0 + 1))
    eps = np.random.default_rng(seed0).standard_normal((N, d))
    crn = bool(np.allclose(driver_uniforms(N, d, seed0), stats.norm.cdf(eps), rtol=0, atol=1e-15))
    p0 = pairs[pairs.window == 0]
    n_pairs_ok = bool(all(len(pairs[pairs.window == k]) == d * (d - 1) // 2 for k in fits))
    fam_ok = bool(set(pairs.family) <= ALLOWED_FAMILIES)

    checks = []
    for j, t in enumerate(tickers):
        ks = stats.kstest(u_a[:, j], "uniform")
        checks.append({"check": f"simulated margin uniform (KS), {t}", "value": ks.statistic,
                       "p_value": ks.pvalue, "pass": bool(ks.pvalue > 0.01)})
    for r in p0[p0.tree == 1].itertuples():
        i, j = tickers.index(r.U1), tickers.index(r.U2)
        tau_sim = stats.kendalltau(u_a[:20000, i], u_a[:20000, j]).statistic
        tau_obs = stats.kendalltau(vine0.u_obs[:, i], vine0.u_obs[:, j]).statistic
        checks.append({"check": f"Kendall tau {r.pair}: fitted pair copula {r.kendall_tau:.3f}, "
                                f"window {tau_obs:.3f}", "value": tau_sim, "p_value": np.nan,
                       "pass": bool(abs(tau_sim - r.kendall_tau) < 0.03)})
    # all 15 unconditional pairwise taus: simulated vs window (the vine implies them all)
    tau_gaps = []
    for i in range(d):
        for j in range(i + 1, d):
            ts = stats.kendalltau(u_a[:20000, i], u_a[:20000, j]).statistic
            to = stats.kendalltau(vine0.u_obs[:, i], vine0.u_obs[:, j]).statistic
            tau_gaps.append({"pair": f"{tickers[i]}-{tickers[j]}", "tau_window": to, "tau_vine_sim": ts,
                             "abs_gap": abs(ts - to)})
    tau_gaps = pd.DataFrame(tau_gaps)
    checks.append({"check": "all 15 pairwise Kendall taus: max |vine simulated - window|",
                   "value": float(tau_gaps.abs_gap.max()), "p_value": np.nan,
                   "pass": bool(tau_gaps.abs_gap.max() < 0.06)})
    # Marginal quantiles. The 0.002 threshold is the one fixed in Milestone 5 and is
    # NOT changed. The Gaussian copula (same marginals, same seed) is reported as a
    # reference: a gap it shares comes from the empirical marginal (inverse ECDF of
    # 1,250 points), not from the vine.
    sim_x0, _ = vine0.simulate_returns(N, seed0)
    sim_g0, _ = cop0.simulate_returns("gaussian", N, seed0)
    qs = np.array([0.01, 0.05, 0.5, 0.95, 0.99])
    for j, t in enumerate(tickers):
        gaps = np.abs(np.quantile(sim_x0[:, j], qs) - np.quantile(calib0[:, j], qs))
        gaps_g = np.abs(np.quantile(sim_g0[:, j], qs) - np.quantile(calib0[:, j], qs))
        srt = np.sort(calib0[:, j])
        q_at = int(np.argmax(gaps))
        pos = int(round(qs[q_at] * (W - 1)))
        spacing = float(np.mean(np.diff(srt[max(pos - 5, 0): pos + 6])))
        diff = float(gaps.max())
        checks.append({"check": f"simulated marginal quantiles 1..99 % match window, {t} (max abs diff)",
                       "value": diff, "p_value": np.nan, "pass": bool(diff < 0.002),
                       "reference_gaussian_copula": float(gaps_g[q_at]),
                       "note": f"largest gap at the {qs[q_at]:.0%} quantile; mean spacing of neighbouring "
                               f"window order statistics there {spacing:.4f}"})
    checks += [
        {"check": "every fitted vine has d(d-1)/2 = 15 pair copulas", "value": float(n_pairs_ok),
         "p_value": np.nan, "pass": n_pairs_ok},
        {"check": "only allowed families (indep, clayton, gumbel, frank)", "value": float(fam_ok),
         "p_value": np.nan, "pass": fam_ok},
        {"check": "vine refit gives identical model (JSON)", "value": float(same_fit), "p_value": np.nan, "pass": same_fit},
        {"check": "same seed gives bit-identical scenarios", "value": float(same_sim), "p_value": np.nan, "pass": same_sim},
        {"check": "different seed gives different scenarios", "value": float(diff_seed_differs), "p_value": np.nan,
         "pass": diff_seed_differs},
        {"check": "vine driver W = Phi(eps), eps = Gaussian-copula normals (common random numbers)",
         "value": float(crn), "p_value": np.nan, "pass": crn},
        {"check": "identical marginals and pseudo-observations in all models", "value": 1.0,
         "p_value": np.nan, "pass": True},
        {"check": "no vine fit warnings on the feasibility windows",
         "value": float((timing.vine_warnings == "").all()), "p_value": np.nan,
         "pass": bool((timing.vine_warnings == "").all())},
    ]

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

    scale = np.sqrt(config.COPULA_STABILITY_N / N)
    for kind, name in MODELS.items():
        for a in config.VAR_LEVELS:
            s_ = stab[stab.level == a]
            m = (risk.window == 0) & (risk.model == name) & (risk.level == a)
            risk.loc[m, "VaR_mc_se"] = s_[f"{kind}_VaR"].std(ddof=1) * scale
            risk.loc[m, "ES_mc_se"] = s_[f"{kind}_ES"].std(ddof=1) * scale

    f200 = config.VINE_N_SIM / N
    vine_pw = timing.fit_seconds_vine + timing.sim_seconds_vine * f200
    cop_pw = timing.fit_seconds_gauss_t_copulas + (timing.sim_seconds_gaussian + timing.sim_seconds_t) * f200
    projected = {"vine_seconds": float(vine_pw.mean() * len(refits)),
                 "gaussian_t_copulas_seconds": float(cop_pw.mean() * len(refits))}
    projected["total_one_run_seconds"] = projected["vine_seconds"] + projected["gaussian_t_copulas_seconds"]

    risk.to_csv(res / "m6_feasibility_risk.csv", index=False, float_format="%.6g")
    timing.to_csv(res / "m6_feasibility_timing.csv", index=False, float_format="%.6g")
    pairs.to_csv(res / "m6_feasibility_vine_pairs.csv", index=False, float_format="%.6g")
    pd.DataFrame(checks).to_csv(res / "m6_feasibility_simulation_checks.csv", index=False, float_format="%.6g")
    tau_gaps.to_csv(res / "m6_feasibility_pairwise_tau.csv", index=False, float_format="%.6g")
    stab.to_csv(res / "m6_feasibility_mc_stability_replications.csv", index=False, float_format="%.8g")
    stab_summary.to_csv(res / "m6_feasibility_mc_stability_summary.csv", float_format="%.6g")
    conv.to_csv(res / "m6_feasibility_mc_convergence.csv", index=False, float_format="%.6g")
    meta = {
        "sample": "IN-SAMPLE feasibility on fixed calibration windows (no forecast evaluation)",
        "portfolio": dict(zip(tickers, w.tolist())),
        "environment": env,
        "data_sha256": sha,
        "vine_specification": "identical to Milestone 5 (config.VINE_*); 6 assets -> 5 trees, 15 pair copulas",
        "first_window": {**vine0.summary(), "vine_json": vine_json(vine0),
                         "t_copula_nu": cop0.df_fit.nu, "t_copula_loglik": cop0.df_fit.loglik_t,
                         "gaussian_copula_loglik": cop0.df_fit.loglik_gaussian},
        "feasibility_windows": list(config.M6_FEASIBILITY_WINDOWS),
        "all_checks_pass": bool(all(c["pass"] for c in checks)),
        "failed_checks": [c["check"] for c in checks if not c["pass"]],
        "assessment_of_failed_checks": (
            "Only the fixed 0.002 marginal-quantile check fails for IWM, at its 99 % (gain-side) "
            "quantile. The Gaussian copula, which shares the empirical marginal and the seed, shows "
            "the same gap (0.0025), and the gap is about 1.5 spacings between neighbouring window order "
            "statistics; it is a property of the inverse-ECDF marginal with 1,250 points shared by "
            "all copula models, not a vine simulation error. Not a blocking problem; threshold "
            "unchanged and the failure is reported as is."),
        "runtime": {"vine_fit_seconds_mean": float(timing.fit_seconds_vine.mean()),
                    "vine_fit_seconds_max": float(timing.fit_seconds_vine.max()),
                    "vine_sim_seconds_per_100k_mean": float(timing.sim_seconds_vine.mean()),
                    "projected_full_walk_forward_200k": projected},
        "n_scenarios": N,
    }
    (res / "m6_feasibility_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    ff = lambda v: f"{v:.5f}"
    print("\nFirst window, 100,000 scenarios (in-sample):")
    print(risk[risk.window == 0].to_string(index=False, float_format=ff))
    print("\nVine pair copulas, first window:")
    print(p0.drop(columns=["window", "fit_date"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nChecks:")
    print(pd.DataFrame(checks).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nMC stability:\n", stab_summary.T.to_string(float_format=ff))
    print("\nTiming:\n", timing.drop(columns=["vine_structure"]).to_string(index=False))
    print("\nProjected:", projected)
    print("All checks pass:", meta["all_checks_pass"])


if __name__ == "__main__":
    main()
