"""EXPERIMENT 1, stages 1-3: data / warm-up audit and FEASIBILITY (in-sample checks).

1. Warm-up data before 2006 (volatility initialisation only), alignment with
   the Milestone 1 returns, weight of the initial value.
2. Residual diagnostics on the fixed windows (0/36/72/108/144/180): residual
   sd and kurtosis, autocorrelation of squared raw returns vs squared residuals
   (Ljung-Box, 10 lags) - does filtering remove volatility clustering?
3. On the first forecast day of each fixed window: 95/99 % VaR and ES of the
   original HS and Student-t copula vs FHS and the filtered Gaussian /
   Student-t copula (100,000 scenarios, Milestone 3 window seed).
4. Monte Carlo stability of the filtered copulas on window 0 (20 x 100,000)
   and runtime projection for the full walk-forward.

Usage:  python -m experiments.volatility_filtered.run_feasibility   (~30 s)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.backtest import refit_positions
from src.copula import CopulaModel
from src.copula_backtest import window_seed
from src.returns import weight_vector
from src.risk import historical_var_es

from . import filtering as F
from . import settings as S


def ljung_box(x, lags=10):
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    acf = np.array([np.sum(x[k:] * x[:-k]) / np.sum(x * x) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf ** 2 / (n - np.arange(1, lags + 1)))
    return float(q), float(stats.chi2.sf(q, lags)), float(acf[0])


def main() -> None:
    out = S.RESULTS
    full, rets, audit = F.extended_returns()
    sigma, z = F.filter_returns(full, rets.index)
    w = weight_vector(config.TICKERS)
    idx, x, sg, zz = rets.index, rets.to_numpy(), sigma.to_numpy(), z.to_numpy()
    W = config.CALIBRATION_WINDOW
    refits = refit_positions(idx, W, config.REFIT_FREQUENCY)
    audit["initial_value_weight_at_first_calibration_return"] = F.init_weight_at(full, idx[0])
    audit["lambda"], audit["init_obs"] = S.LAMBDA, S.INIT_OBS
    (out / "data_warmup_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=1))

    diag_rows, risk_rows, timing = [], [], []
    fits = {}
    for k in S.FEASIBILITY_WINDOWS:
        s = refits[k]
        xw, zw = x[s - W: s], zz[s - W: s]
        for j, t in enumerate(config.TICKERS):
            q_r, p_r, a_r = ljung_box(xw[:, j] ** 2)
            q_z, p_z, a_z = ljung_box(zw[:, j] ** 2)
            diag_rows.append({"window": k, "fit_date": idx[s].date(), "asset": t,
                              "raw_sd": xw[:, j].std(ddof=1), "resid_sd": zw[:, j].std(ddof=1),
                              "raw_kurtosis": stats.kurtosis(xw[:, j]), "resid_kurtosis": stats.kurtosis(zw[:, j]),
                              "acf1_sq_raw": a_r, "LB10_p_sq_raw": p_r, "acf1_sq_resid": a_z, "LB10_p_sq_resid": p_z})
        seed = window_seed(config.COPULA_SEED, k)
        t0 = time.perf_counter()
        orig = CopulaModel.fit(xw)
        filt = CopulaModel.fit(zw)
        fit_sec = time.perf_counter() - t0
        fits[k] = (filt, seed)
        sig_t = sg[s]
        res = {"Historical simulation (original)": -(xw @ w),
               "Filtered historical simulation": -(zw @ (w * sig_t))}
        t1 = time.perf_counter()
        res["Student-t copula (original)"] = -(orig.simulate_returns("t", S.FEASIBILITY_N_SIM, seed)[0] @ w)
        for kind, name in (("gaussian", "Filtered Gaussian copula"), ("t", "Filtered Student-t copula")):
            res[name] = -(filt.simulate_returns(kind, S.FEASIBILITY_N_SIM, seed)[0] @ (w * sig_t))
        sim_sec = time.perf_counter() - t1
        for name, l in res.items():
            for a in config.VAR_LEVELS:
                v, e = historical_var_es(l, a)
                risk_rows.append({"window": k, "forecast_date": idx[s].date(), "model": name, "level": a,
                                  "VaR": v, "ES": e, "n_scenarios": len(l)})
        timing.append({"window": k, "fit_date": idx[s].date(), "fit_seconds_orig_and_filtered": fit_sec,
                       "sim_seconds_3x100k": sim_sec, "nu_original": orig.df_fit.nu,
                       "nu_original_status": orig.df_fit.status, "nu_filtered": filt.df_fit.nu,
                       "nu_filtered_status": filt.df_fit.status,
                       "loglik_t_filtered": filt.df_fit.loglik_t, "loglik_gauss_filtered": filt.df_fit.loglik_gaussian,
                       "rho_spy_eem_original": orig.corr.R[0, 1], "rho_spy_eem_filtered": filt.corr.R[0, 1],
                       "rho_spy_tlt_original": orig.corr.R[0, 2], "rho_spy_tlt_filtered": filt.corr.R[0, 2],
                       **{f"sigma_{t}_on_forecast_day": sig_t[j] for j, t in enumerate(config.TICKERS)},
                       **{f"window_sd_{t}": xw[:, j].std(ddof=1) for j, t in enumerate(config.TICKERS)}})
        print(f"window {k:3d} {idx[s].date()}  nu orig {orig.df_fit.nu:.2f} filtered {filt.df_fit.nu:.2f} "
              f"[{filt.df_fit.status}]  fit {fit_sec:.2f}s sim {sim_sec:.2f}s")

    # MC stability, window 0 (seed rule of Milestone 2: COPULA_SEED + 1 + rep)
    filt0, _ = fits[0]
    sig0 = sg[refits[0]]
    stab = []
    for rep in range(config.COPULA_STABILITY_REPS):
        seed = config.COPULA_SEED + 1 + rep
        for kind in ("gaussian", "t"):
            l = -(filt0.simulate_returns(kind, config.COPULA_STABILITY_N, seed)[0] @ (w * sig0))
            for a in config.VAR_LEVELS:
                v, e = historical_var_es(l, a)
                stab.append({"rep": rep, "seed": seed, "kind": kind, "level": a, "VaR": v, "ES": e})
    stab = pd.DataFrame(stab)
    stab_sum = stab.groupby(["kind", "level"])[["VaR", "ES"]].agg(["mean", "std"])
    stab_sum.columns = ["_".join(c) for c in stab_sum.columns]
    stab_sum["VaR_cv"] = stab_sum.VaR_std / stab_sum.VaR_mean
    timing = pd.DataFrame(timing)
    per_win = (timing.fit_seconds_orig_and_filtered / 2 + timing.sim_seconds_3x100k * 2 / 3 * S.N_SIM / S.FEASIBILITY_N_SIM)
    projected = float(per_win.mean() * len(refits) + 3780 * 3 * 0.012)

    pd.DataFrame(diag_rows).to_csv(out / "feasibility_residual_diagnostics.csv", index=False, float_format="%.6g")
    risk = pd.DataFrame(risk_rows)
    risk.to_csv(out / "feasibility_risk.csv", index=False, float_format="%.6g")
    timing.to_csv(out / "feasibility_timing.csv", index=False, float_format="%.6g")
    stab_sum.to_csv(out / "feasibility_mc_stability.csv", float_format="%.6g")
    checks = {
        "residual_sd_between_0.85_and_1.25": bool(pd.DataFrame(diag_rows).resid_sd.between(0.85, 1.25).all()),
        "all_filtered_nu_fits_usable": bool(all(f.df_fit.usable for f, _ in fits.values())),
        "mc_cv_var99_below_2pct": bool((stab_sum.xs(0.99, level="level").VaR_cv < 0.02).all()),
    }
    meta = {"sample": "IN-SAMPLE feasibility (no forecast evaluation)", "exploratory_research": True,
            "lambda": S.LAMBDA, "init_obs": S.INIT_OBS, "checks": checks,
            "projected_full_run_seconds": projected}
    (out / "feasibility_metadata.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 220)
    print(pd.DataFrame(diag_rows).groupby("asset")[["raw_kurtosis", "resid_kurtosis", "acf1_sq_raw", "acf1_sq_resid",
                                                   "LB10_p_sq_raw", "LB10_p_sq_resid"]].median().round(3))
    print(risk.pivot_table(index=["window", "model"], columns="level", values="VaR").round(4))
    print(timing[["window", "nu_original", "nu_filtered", "nu_filtered_status", "rho_spy_eem_original",
                  "rho_spy_eem_filtered"]].round(3).to_string(index=False))
    print(stab_sum.round(5))
    print(checks, f"projected {projected:.0f}s")


if __name__ == "__main__":
    main()
