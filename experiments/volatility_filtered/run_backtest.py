"""EXPERIMENT 1, stage 4: full OUT-OF-SAMPLE backtest of the volatility-filtered models.

EXPLORATORY RESEARCH (branch experiment/volatility-filtered-risk). The original
models are READ from the main project's saved results and never recomputed:
  results/m3_all_model_forecasts_oos.csv   Gaussian parametric, HS, Gaussian / t copula
  results/m4_ewma_adjusted_forecasts_oos.csv  the same with the portfolio-level EWMA overlay
  results/m5_all_model_forecasts_oos.csv   Archimedean vine copula (for the dependence-effect row)
New models (same 3,780 dates, windows, refit days, seeds, 200,000 scenarios):
  fhs    Filtered historical simulation (asset-level EWMA, lambda 0.94)
  ftcop  Filtered Student-t copula
  fgcop  Filtered Gaussian copula (supplementary)

Usage:  python -m experiments.volatility_filtered.run_backtest   (~8 min incl. seed re-run)
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from src import config
from src.backtest import evaluate
from src.scoring import block_bootstrap_mean, pinball_loss

from . import filtering as F
from . import plots_vf
from . import settings as S

LABELS = {0.95: "95", 0.99: "99"}
NAMES = {
    "hs": "Historical simulation (original)",
    "tcop": "Student-t copula (original)",
    "tcop_ewma": "Student-t copula + portfolio EWMA overlay (M4)",
    "fhs": "Filtered historical simulation (new)",
    "ftcop": "Filtered Student-t copula (new)",
    # supplementary
    "gauss": "Gaussian parametric (original)",
    "gcop": "Gaussian copula (original)",
    "hs_ewma": "Historical simulation + portfolio EWMA overlay (M4)",
    "gcop_ewma": "Gaussian copula + portfolio EWMA overlay (M4)",
    "fgcop": "Filtered Gaussian copula (new, supplementary)",
    "vcop": "Archimedean vine copula (original, M5)",
}
CORE = ("hs", "tcop", "tcop_ewma", "fhs", "ftcop")
ALL = tuple(NAMES)
COMPARISONS = [  # (A, B, question)
    ("fhs", "hs", "filtering: FHS vs original HS"),
    ("fhs", "hs_ewma", "asset-level vs portfolio-level filtering of HS"),
    ("fhs", "tcop_ewma", "FHS vs t copula + M4 overlay"),
    ("ftcop", "tcop", "filtering: filtered vs original t copula"),
    ("ftcop", "tcop_ewma", "asset-level vs portfolio-level filtering of the t copula"),
    ("ftcop", "fhs", "dependence model after filtering: t copula vs FHS"),
    ("fgcop", "ftcop", "dependence model after filtering: Gaussian vs t copula"),
    ("tcop_ewma", "tcop", "M4 overlay effect (reference)"),
    ("tcop", "gcop", "dependence-model effect, unfiltered: t vs Gaussian copula (reference, M3)"),
    ("vcop", "tcop", "dependence-model effect, unfiltered: vine vs t copula (reference, M5)"),
]


def evaluate_models(fc, realised, keys):
    """``src.backtest.evaluate`` for arbitrary model keys (columns renamed, not recomputed)."""
    out = []
    for m in keys:
        cols = {f"{m}_{k}_{lab}": f"gauss_{k}_{lab}" for k in ("var", "es") for lab in LABELS.values()}
        r = evaluate(fc[list(cols)].rename(columns=cols), realised, models=("gauss",))
        r["model"] = NAMES[m]
        r.insert(0, "key", m)
        out.append(r)
    return pd.concat(out, ignore_index=True)


def clustering(fc, realised, keys):
    rows = []
    for m in keys:
        for a, lab in LABELS.items():
            hits = (realised > fc[f"{m}_var_{lab}"]).astype(int)
            monthly = hits.groupby(hits.index.to_period("M")).sum()
            runs = hits.groupby((hits != hits.shift()).cumsum()).sum()
            rows.append({"key": m, "model": NAMES[m], "level": a, "exceedances": int(hits.sum()),
                         "consecutive_pairs_n11": int((hits & hits.shift(1, fill_value=0)).sum()),
                         "max_in_any_20_trading_days": int(hits.rolling(20).sum().max()),
                         "max_in_one_calendar_month": int(monthly.max()),
                         "months_with_2plus": int((monthly >= 2).sum()),
                         "longest_run": int(runs.max())})
    return pd.DataFrame(rows)


def main() -> None:
    out = S.RESULTS
    res = config.RESULTS_DIR
    full, rets, _ = F.extended_returns()
    sigma, _ = F.filter_returns(full, rets.index)

    # ---- Original forecasts (read only) ----------------------------------------
    m3 = pd.read_csv(res / "m3_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    m4 = pd.read_csv(res / "m4_ewma_adjusted_forecasts_oos.csv", index_col=0, parse_dates=True)
    m5 = pd.read_csv(res / "m5_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    realised = m3["realised_loss"]
    for f in (m4, m5):
        assert f.index.equals(m3.index) and np.allclose(f["realised_loss"], realised)
    fc = m3[[c for c in m3.columns if c.startswith(("gauss_", "hs_", "gcop_", "tcop_"))]].copy()
    for m in ("hs", "gcop", "tcop"):
        for k in ("var", "es"):
            for lab in LABELS.values():
                fc[f"{m}_ewma_{k}_{lab}"] = m4[f"{m}_{k}_{lab}"]
    for k in ("var", "es"):
        for lab in LABELS.values():
            fc[f"vcop_{k}_{lab}"] = m5[f"vcop_{k}_{lab}"]

    # ---- New filtered models --------------------------------------------------------
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        new, diag = F.walk_forward_filtered(rets, sigma, progress=True)
    runtime = time.perf_counter() - t0
    nu_warnings = [str(w.message) for w in caught if "Window" in str(w.message)]
    if not new.index.equals(m3.index):
        raise AssertionError("Filtered forecast dates differ from Milestone 3.")
    for col in ("fit_date", "window_start", "window_end"):
        if not (pd.to_datetime(new[col]).to_numpy() == pd.to_datetime(m3[col]).to_numpy()).all():
            raise AssertionError(f"Filtered forecasts differ from Milestone 3 in {col}.")
    for col in ("n_obs", "seed"):
        if not (new[col].to_numpy() == m3[col].to_numpy()).all():
            raise AssertionError(f"Filtered forecasts differ from Milestone 3 in {col}.")
    new_cols = [c for c in new.columns if c.startswith(("fhs_", "fgcop_", "ftcop_"))]
    fc = fc.join(new[new_cols])
    assert not fc.isna().any().any() and len(fc) == 3780
    fc.join(new[["fit_date", "window_end", "vol_info_end", *[c for c in new.columns if c.startswith("sigma_")]]]) \
      .join(realised).to_csv(out / "all_model_forecasts_oos.csv", float_format="%.8g")
    diag.to_csv(out / "filtered_window_diagnostics.csv", index=False, float_format="%.6g")

    # ---- Coverage, clustering, pinball --------------------------------------------
    summary = evaluate_models(fc, realised, ALL)
    summary.insert(1, "role", ["core" if k in CORE else "supplementary" for k in summary.key])
    summary.to_csv(out / "backtest_summary_oos.csv", index=False, float_format="%.6g")
    m3s = pd.read_csv(res / "m3_backtest_summary_oos.csv")
    for m in ("hs", "tcop", "gcop"):
        for a in LABELS:
            mine = summary[(summary.key == m) & np.isclose(summary.level, a)].observed_exceedances.iloc[0]
            ref = m3s[(m3s.model == NAMES[m].replace(" (original)", "")) & np.isclose(m3s.level, a)].observed_exceedances.iloc[0]
            assert mine == ref, "original results not reproduced"
    clus = clustering(fc, realised, ALL)
    clus.to_csv(out / "exceedance_clustering_oos.csv", index=False)
    scores = pd.DataFrame({f"{m}_{lab}": pinball_loss(fc[f"{m}_var_{lab}"], realised, a)
                           for m in ALL for a, lab in LABELS.items()}, index=fc.index)
    scores.to_csv(out / "pinball_scores_daily_oos.csv", float_format="%.8g")
    mean_sc = pd.DataFrame([{"key": m, "model": NAMES[m], "level": a,
                             "mean_pinball_x1e4": scores[f"{m}_{lab}"].mean() * 1e4}
                            for a, lab in LABELS.items() for m in ALL])
    mean_sc.to_csv(out / "pinball_mean_oos.csv", index=False, float_format="%.6g")
    comps = []
    for a_m, b_m, q in COMPARISONS:
        for a, lab in LABELS.items():
            d = scores[f"{a_m}_{lab}"] - scores[f"{b_m}_{lab}"]
            bs = block_bootstrap_mean(d.to_numpy())
            comps.append({"question": q, "level": a, "model_A": NAMES[a_m], "model_B": NAMES[b_m],
                          "mean_diff_x1e4": bs["mean_diff"] * 1e4,
                          "relative_diff": bs["mean_diff"] / scores[f"{b_m}_{lab}"].mean(),
                          "ci95_low_x1e4": bs["ci_low"] * 1e4, "ci95_high_x1e4": bs["ci_high"] * 1e4,
                          "boot_p_two_sided": bs["p_value"], "share_days_A_better": float((d < 0).mean())})
    comp = pd.DataFrame(comps)
    comp.to_csv(out / "pinball_comparisons_oos.csv", index=False, float_format="%.6g")

    # ---- Stress periods ---------------------------------------------------------------
    segs = []
    in_any = np.zeros(len(fc), bool)
    for name, s, e in config.STRESS_PERIODS:
        m = (fc.index >= s) & (fc.index <= e)
        if m.any():
            in_any |= m
            segs.append((f"{name} ({s}..{e})", m))
    segs += [("All listed stress periods", in_any), ("Outside listed stress periods", ~in_any),
             ("Full out-of-sample period", np.ones(len(fc), bool))]
    srows = []
    for seg, mask in segs:
        for a, lab in LABELS.items():
            for m in ALL:
                srows.append({"segment": seg, "n_days": int(mask.sum()), "level": a, "model": NAMES[m],
                              "expected_exceedances": (1 - a) * mask.sum(),
                              "exceedances": int((realised[mask] > fc.loc[mask, f"{m}_var_{lab}"]).sum()),
                              "mean_pinball_x1e4": scores.loc[mask, f"{m}_{lab}"].mean() * 1e4,
                              "mean_VaR": fc.loc[mask, f"{m}_var_{lab}"].mean()})
    pd.DataFrame(srows).to_csv(out / "stress_period_performance_oos.csv", index=False, float_format="%.6g")

    # ---- March 2020 and largest daily changes --------------------------------------
    mrows = []
    for d in map(pd.Timestamp, S.MARCH_2020_DAYS):
        r = {"date": d.date(), "data_used_up_to": (fc.index[fc.index.get_loc(d) - 1]).date(),
             "realised_loss": realised[d]}
        for m in CORE + ("fgcop",):
            r[f"{m}_VaR99"] = fc.at[d, f"{m}_var_99"]
            r[f"{m}_exceeded"] = bool(realised[d] > fc.at[d, f"{m}_var_99"])
        mrows.append(r)
    march = pd.DataFrame(mrows)
    march.to_csv(out / "march_2020_daily_forecasts.csv", index=False, float_format="%.6g")
    big = []
    for a_m, b_m in (("ftcop", "tcop"), ("fhs", "hs"), ("ftcop", "tcop_ewma")):
        d = scores[f"{a_m}_99"] - scores[f"{b_m}_99"]
        for kind, sel in (("largest improvement", d.nsmallest(5)), ("largest deterioration", d.nlargest(5))):
            for day, v in sel.items():
                big.append({"comparison": f"{NAMES[a_m]} vs {NAMES[b_m]}", "type": kind, "date": day.date(),
                            "score_diff_x1e4": v * 1e4, "realised_loss": realised[day],
                            "VaR99_A": fc.at[day, f"{a_m}_var_99"], "VaR99_B": fc.at[day, f"{b_m}_var_99"]})
    pd.DataFrame(big).to_csv(out / "largest_daily_score_changes.csv", index=False, float_format="%.6g")

    # ---- Monte Carlo seed sensitivity (FHS is deterministic) ---------------------------
    t1 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alt, _ = F.walk_forward_filtered(rets, sigma, base_seed=config.SEED_SENSITIVITY_BASE)
    seed_rows = []
    for run, frame in (("main", fc), ("alternative", alt)):
        for a, lab in LABELS.items():
            rec = {"run": run, "base_seed": config.COPULA_SEED if run == "main" else config.SEED_SENSITIVITY_BASE,
                   "level": a}
            for m in ("fgcop", "ftcop"):
                sc = pinball_loss(frame[f"{m}_var_{lab}"], realised, a)
                rec[f"{m}_exceedances"] = int((realised > frame[f"{m}_var_{lab}"]).sum())
                rec[f"{m}_mean_pinball_x1e4"] = sc.mean() * 1e4
                for b_m in ("tcop", "tcop_ewma", "fhs"):
                    bs = block_bootstrap_mean(sc - scores[f"{b_m}_{lab}"].to_numpy())
                    rec[f"{m}_minus_{b_m}_x1e4"] = bs["mean_diff"] * 1e4
                    rec[f"{m}_minus_{b_m}_p"] = bs["p_value"]
            seed_rows.append(rec)
    seed = pd.DataFrame(seed_rows)
    seed.to_csv(out / "seed_sensitivity_oos.csv", index=False, float_format="%.6g")
    seed_sec = time.perf_counter() - t1

    meta = {"status": "EXPLORATORY RESEARCH, branch experiment/volatility-filtered-risk; not part of the main project",
            "lambda": S.LAMBDA, "init_obs": S.INIT_OBS, "n_sim": S.N_SIM,
            "n_forecasts": len(fc), "first": str(fc.index[0].date()), "last": str(fc.index[-1].date()),
            "dates_windows_seeds_identical_to_milestone3": True,
            "original_results_reproduced_from_saved_files": True,
            "filtered_nu_bound_warnings": nu_warnings,
            "filtered_nu_summary": diag["nu"].describe().to_dict(),
            "max_clamped_share": float(diag[["fgcop_max_clamped_share", "ftcop_max_clamped_share"]].max().max()),
            "runtime_seconds": {"walk_forward": runtime, "seed_rerun": seed_sec},
            "seed_sensitivity_max_abs_var99_change": {m: float((alt[f"{m}_var_99"] - fc[f"{m}_var_99"]).abs().max())
                                                     for m in ("fgcop", "ftcop")}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    plots_vf.fig_var_vs_losses(fc, realised, march, S.FIGURES / "fig_vf_var99_original_vs_filtered.png")

    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    f = lambda v: f"{v:.4g}"
    print(f"walk-forward {runtime:.0f}s, seed re-run {seed_sec:.0f}s, nu warnings {len(nu_warnings)}")
    print(summary[["model", "level", "observed_exceedances", "kupiec_p", "christoffersen_ind_p",
                   "mean_predicted_VaR", "mean_predicted_ES"]].to_string(index=False, float_format=f))
    print(mean_sc.to_string(index=False, float_format=f))
    print(comp.to_string(index=False, float_format=f))
    print(clus.to_string(index=False))
    print(march.T.to_string())
    print(pd.DataFrame(big).to_string(index=False, float_format=f))
    print(seed.T.to_string(float_format=f))


if __name__ == "__main__":
    main()
