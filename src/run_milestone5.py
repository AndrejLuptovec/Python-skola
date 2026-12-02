"""Milestone 5: Archimedean vine copula, full OUT-OF-SAMPLE walk-forward
(EXPLORATORY EXTENSION).

The vine is added as a fifth model next to the four Milestone 3 models, whose
forecasts are read from ``results/m3_all_model_forecasts_oos.csv`` and are not
changed. The vine uses exactly the Milestone 3 protocol: same refit days, same
1,250 strictly earlier returns, same empirical marginals, same window seeds,
200,000 scenarios per refit, same VaR/ES estimator.

The vine-vs-copula pinball comparisons are an EXPLORATORY EXTENSION. They are
not the pre-registered primary hypothesis (which remains the Milestone 3
Student-t vs Gaussian copula comparison).

Requires the Milestone 3 output. Usage (from the repository root):
    python -m src.run_milestone5      (~4 min incl. the seed-sensitivity re-run)
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import pyvinecopulib as pv

from . import config, plots
from .backtest import MODEL_NAMES, evaluate, exceedances_by_year
from .copula import t_tail_dependence
from .data import load_prices
from .returns import losses, portfolio_returns, simple_returns
from .scoring import block_bootstrap_mean, pinball_loss
from .vine import walk_forward_vine_forecasts

MODELS = ("gauss", "hs", "gcop", "tcop", "vcop")
LABELS = {0.95: "95", 0.99: "99"}
TAG = "out-of-sample 2010-12-21..2025-12-31"


def example_dates(index: pd.DatetimeIndex) -> pd.DataFrame:
    rows = [(pd.Timestamp(d), "stress day (named market event)") for d in config.VINE_EXAMPLE_STRESS_DAYS]
    for y in config.VINE_EXAMPLE_CALM_YEARS:
        d = index[index >= pd.Timestamp(f"{y}-07-15")][0]
        rows.append((d, "calm day (first trading day on/after 15 July)"))
    out = pd.DataFrame(rows, columns=["date", "day_type"]).set_index("date").sort_index()
    missing = out.index.difference(index)
    if len(missing):
        raise AssertionError(f"Example dates are not forecast dates: {list(missing)}")
    return out


def main() -> None:
    res, fig = config.RESULTS_DIR, config.FIGURES_DIR
    prices, _, _ = load_prices()
    rets = simple_returns(prices)
    loss = losses(portfolio_returns(rets))

    # ---- Unchanged Milestone 1-3 forecasts ------------------------------------
    m3 = pd.read_csv(res / "m3_all_model_forecasts_oos.csv", index_col=0, parse_dates=True,
                     date_format="%Y-%m-%d")
    for c in ("fit_date", "window_start", "window_end"):
        m3[c] = pd.to_datetime(m3[c])
    m1 = pd.read_csv(res / "var_forecasts_gaussian_hs.csv", index_col=0, parse_dates=True)
    m1_cols = [c for c in m1.columns if c.startswith(("gauss_", "hs_"))]
    np.testing.assert_allclose(m3[m1_cols].to_numpy(), m1[m1_cols].to_numpy(), rtol=1e-7)
    if len(m3) != 3780 or not m3.index.equals(m1.index):
        raise AssertionError("Milestone 3 forecasts do not cover the 3,780 Milestone 1 dates.")
    realised = loss.reindex(m3.index)
    np.testing.assert_allclose(realised.to_numpy(), m3["realised_loss"].to_numpy(), rtol=1e-7)

    # ---- Vine walk-forward ------------------------------------------------------
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vine, diag, pairs = walk_forward_vine_forecasts(rets, progress=True)
    total_seconds = time.perf_counter() - t0
    fit_warnings = [str(w.message) for w in caught if "Window" in str(w.message)]

    if not vine.index.equals(m3.index):
        raise AssertionError("Vine forecast dates differ from Milestone 3.")
    for col in ("fit_date", "window_start", "window_end", "n_obs", "seed"):
        if not (vine[col].to_numpy() == m3[col].to_numpy()).all():
            raise AssertionError(f"Vine and Milestone 3 forecasts differ in {col}.")
    vcols = [c for c in vine.columns if c.startswith("vcop_")]
    fc = m3.drop(columns="realised_loss").join(vine[vcols])
    if fc[vcols].isna().any().any() or len(fc) != 3780:
        raise AssertionError("Missing vine forecasts.")
    out = fc.join(realised.rename("realised_loss"))
    out.to_csv(res / "m5_all_model_forecasts_oos.csv", float_format="%.8g")
    diag.to_csv(res / "m5_vine_window_diagnostics.csv", index=False, float_format="%.8g")
    pairs.to_csv(res / "m5_vine_pair_copulas_all_windows.csv", index=False, float_format="%.6g")

    # ---- Pair-copula / structure summaries -------------------------------------
    fam = (pairs.assign(family_rotation=pairs.family + " " + pairs.rotation.astype(str) + "°")
           .groupby(["tree", "family_rotation"]).size().rename("n_pair_copulas").reset_index())
    fam["share_within_tree"] = fam.n_pair_copulas / fam.groupby("tree").n_pair_copulas.transform("sum")
    fam.to_csv(res / "m5_vine_family_frequencies.csv", index=False, float_format="%.4g")
    struct = diag.groupby("structure").agg(n_windows=("window", "size"),
                                           first_refit=("fit_date", "min"),
                                           last_refit=("fit_date", "max")).reset_index()
    struct.sort_values("n_windows", ascending=False).to_csv(
        res / "m5_vine_structure_frequencies.csv", index=False)
    t1 = pairs[pairs.tree == 1].copy()
    t1["pair_unordered"] = ["-".join(sorted((a, b))) for a, b in zip(t1.U1, t1.U2)]
    t1["family_rotation"] = t1.family + " " + t1.rotation.astype(str) + "°"
    edge_summary = t1.groupby("pair_unordered").agg(
        n_windows_in_tree1=("window", "size"),
        most_common_family=("family_rotation", lambda s: s.value_counts().index[0]),
        share_most_common=("family_rotation", lambda s: s.value_counts(normalize=True).iloc[0]),
        families_seen=("family_rotation", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
        tau_median=("kendall_tau", "median"), tau_min=("kendall_tau", "min"), tau_max=("kendall_tau", "max"),
        lambda_LL_median=("lambda_LL", "median"), lambda_UU_median=("lambda_UU", "median"),
        lambda_LU_median=("lambda_LU", "median"), lambda_UL_median=("lambda_UL", "median"),
    ).reset_index().sort_values("n_windows_in_tree1", ascending=False)
    edge_summary.to_csv(res / "m5_vine_tree1_pair_summary.csv", index=False, float_format="%.4g")

    # ---- Coverage tests, all five models ---------------------------------------
    summary = evaluate(fc, realised, models=MODELS)
    summary.insert(0, "sample", TAG)
    summary.to_csv(res / "m5_backtest_summary_oos.csv", index=False, float_format="%.6g")
    exceedances_by_year(fc, realised, models=MODELS).to_csv(res / "m5_exceedances_by_year_oos.csv")
    m3_summary = pd.read_csv(res / "m3_backtest_summary_oos.csv")
    old = summary[summary.model != MODEL_NAMES["vcop"]].reset_index(drop=True)
    if not (old["observed_exceedances"].to_numpy() == m3_summary["observed_exceedances"].to_numpy()).all():
        raise AssertionError("Milestone 3 exceedance counts were not reproduced.")

    # ---- Risk levels ------------------------------------------------------------
    lvl_rows = []
    for m in MODELS:
        for a, lab in LABELS.items():
            v, e = fc[f"{m}_var_{lab}"], fc[f"{m}_es_{lab}"]
            lvl_rows.append({"model": MODEL_NAMES[m], "level": a, "mean_VaR": v.mean(), "median_VaR": v.median(),
                             "min_VaR": v.min(), "max_VaR": v.max(), "date_max_VaR": v.idxmax().date(),
                             "mean_ES": e.mean(), "max_ES": e.max()})
    levels_tab = pd.DataFrame(lvl_rows)
    levels_tab.insert(0, "sample", TAG)
    levels_tab.to_csv(res / "m5_risk_level_summary.csv", index=False, float_format="%.6g")

    # ---- Pinball scores -----------------------------------------------------------
    scores = pd.DataFrame(index=fc.index)
    for m in MODELS:
        for a, lab in LABELS.items():
            scores[f"{m}_{lab}"] = pinball_loss(fc[f"{m}_var_{lab}"], realised, a)
    scores.to_csv(res / "m5_pinball_scores_daily_oos.csv", float_format="%.8g")
    mean_scores = pd.DataFrame(
        [{"model": MODEL_NAMES[m], "level": a, "mean_pinball": scores[f"{m}_{lab}"].mean(),
          "mean_pinball_x1e4": scores[f"{m}_{lab}"].mean() * 1e4}
         for a, lab in LABELS.items() for m in MODELS])
    mean_scores.to_csv(res / "m5_pinball_mean_oos.csv", index=False, float_format="%.8g")
    m3_mean = pd.read_csv(res / "m3_pinball_mean_oos.csv")
    chk = mean_scores.merge(m3_mean, on=["model", "level"], suffixes=("", "_m3"))
    np.testing.assert_allclose(chk.mean_pinball, chk.mean_pinball_m3, rtol=1e-6)

    pairs_cmp = [("vcop", "gcop", 0.99, "exploratory extension (requested)"),
                 ("vcop", "tcop", 0.99, "exploratory extension (requested)"),
                 ("vcop", "gcop", 0.95, "exploratory extension"),
                 ("vcop", "tcop", 0.95, "exploratory extension"),
                 ("vcop", "hs", 0.99, "exploratory extension"),
                 ("vcop", "gauss", 0.99, "exploratory extension"),
                 ("vcop", "hs", 0.95, "exploratory extension"),
                 ("vcop", "gauss", 0.95, "exploratory extension")]
    comps = []
    for a_m, b_m, a, role in pairs_cmp:
        lab = LABELS[a]
        d = scores[f"{a_m}_{lab}"] - scores[f"{b_m}_{lab}"]
        bs = block_bootstrap_mean(d.to_numpy())
        comps.append({
            "role": role, "level": a, "model_A": MODEL_NAMES[a_m], "model_B": MODEL_NAMES[b_m],
            "mean_score_A": scores[f"{a_m}_{lab}"].mean(), "mean_score_B": scores[f"{b_m}_{lab}"].mean(),
            "mean_diff_A_minus_B": bs["mean_diff"],
            "relative_diff": bs["mean_diff"] / scores[f"{b_m}_{lab}"].mean(),
            "boot_se": bs["boot_se"], "ci95_low": bs["ci_low"], "ci95_high": bs["ci_high"],
            "boot_p_two_sided": bs["p_value"], "share_days_A_better": float((d < 0).mean()),
            "share_days_A_VaR_higher": float((fc[f"{a_m}_var_{lab}"] > fc[f"{b_m}_var_{lab}"]).mean()),
            "block_length": bs["block_length"], "n_resamples": bs["n_resamples"], "n": bs["n"]})
    comp = pd.DataFrame(comps)
    comp.insert(0, "sample", TAG)
    comp.to_csv(res / "m5_pinball_comparisons_oos.csv", index=False, float_format="%.6g")

    # ---- Stress periods -------------------------------------------------------------
    periods = [(n, pd.Timestamp(s), pd.Timestamp(e)) for n, s, e in config.STRESS_PERIODS
               if pd.Timestamp(e) >= fc.index[0]]
    in_any = pd.Series(False, index=fc.index)
    segments = []
    for name, s, e in periods:
        m = (fc.index >= s) & (fc.index <= e)
        in_any |= m
        segments.append((f"{name} ({s.date()}..{e.date()})", m))
    segments += [("All listed stress periods", in_any.to_numpy()),
                 ("Outside listed stress periods", ~in_any.to_numpy()),
                 ("Full out-of-sample period", np.ones(len(fc), bool))]
    stress_rows = []
    for seg, mask in segments:
        for a, lab in LABELS.items():
            for m in MODELS:
                hits = realised[mask] > fc.loc[mask, f"{m}_var_{lab}"]
                stress_rows.append({
                    "segment": seg, "n_days": int(mask.sum()), "level": a, "model": MODEL_NAMES[m],
                    "expected_exceedances": (1 - a) * mask.sum(), "exceedances": int(hits.sum()),
                    "mean_pinball_x1e4": scores.loc[mask, f"{m}_{lab}"].mean() * 1e4,
                    "mean_VaR": fc.loc[mask, f"{m}_var_{lab}"].mean(),
                    "mean_ES": fc.loc[mask, f"{m}_es_{lab}"].mean()})
    pd.DataFrame(stress_rows).to_csv(res / "m5_stress_period_performance_oos.csv", index=False,
                                     float_format="%.6g")

    # ---- Concrete daily forecasts -----------------------------------------------------
    ex = example_dates(fc.index)
    rows = []
    for d, typ in ex["day_type"].items():
        r = {"date": d.date(), "day_type": typ, "model_fitted_on": fc.at[d, "fit_date"].date(),
             "data_used_up_to": fc.at[d, "window_end"].date(),
             "realised_portfolio_return": -realised[d], "realised_loss": realised[d]}
        for m in MODELS:
            v = fc.at[d, f"{m}_var_99"]
            r[f"{m}_VaR99"] = v
            r[f"{m}_exceeded"] = bool(realised[d] > v)
        rows.append(r)
    examples = pd.DataFrame(rows)
    examples.to_csv(res / "m5_daily_forecast_examples.csv", index=False, float_format="%.6g")

    # ---- Monte Carlo seed sensitivity of the vine -------------------------------------
    t2 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alt, alt_diag, _ = walk_forward_vine_forecasts(rets, base_seed=config.SEED_SENSITIVITY_BASE)
    seed_rows = []
    for run, frame, base in (("main", fc, config.COPULA_SEED), ("alternative", alt, config.SEED_SENSITIVITY_BASE)):
        for a, lab in LABELS.items():
            sv = pinball_loss(frame[f"vcop_var_{lab}"], realised, a)
            rec = {"run": run, "base_seed": base, "level": a,
                   "vcop_exceedances": int((realised > frame[f"vcop_var_{lab}"]).sum()),
                   "vcop_mean_pinball_x1e4": sv.mean() * 1e4}
            for other in ("gcop", "tcop"):
                bs = block_bootstrap_mean(sv - scores[f"{other}_{lab}"].to_numpy())
                rec[f"diff_vs_{other}_x1e4"] = bs["mean_diff"] * 1e4
                rec[f"ci95_low_vs_{other}_x1e4"] = bs["ci_low"] * 1e4
                rec[f"ci95_high_vs_{other}_x1e4"] = bs["ci_high"] * 1e4
                rec[f"p_vs_{other}"] = bs["p_value"]
            seed_rows.append(rec)
    seed_tab = pd.DataFrame(seed_rows)
    seed_tab.to_csv(res / "m5_seed_sensitivity_oos.csv", index=False, float_format="%.6g")
    seed_seconds = time.perf_counter() - t2
    structure_identical = bool((alt_diag["structure"] == diag["structure"]).all()
                               and np.allclose(alt_diag["loglik"], diag["loglik"]))

    # ---- Metadata ---------------------------------------------------------------------
    meta = {
        "sample": "OUT-OF-SAMPLE, one-day-ahead; vine comparisons are an EXPLORATORY EXTENSION",
        "first_forecast_date": str(fc.index[0].date()), "last_forecast_date": str(fc.index[-1].date()),
        "n_forecasts": int(len(fc)), "n_windows": int(len(diag)),
        "n_scenarios_per_window": config.VINE_N_SIM,
        "seed_rule": "same as Milestone 3: SeedSequence([COPULA_SEED, window]); vine driver W = Phi(eps) "
                     "with eps the Gaussian/t copulas' normals (common random numbers)",
        "vine_specification": {
            "library": f"pyvinecopulib {pv.__version__}", "families": list(config.VINE_FAMILIES),
            "allow_rotations": config.VINE_ALLOW_ROTATIONS,
            "selection_criterion": config.VINE_SELECTION_CRITERION,
            "parametric_method": config.VINE_PARAMETRIC_METHOD,
            "structure_selection": f"Dissmann MST on |Kendall tau| ({config.VINE_TREE_ALGORITHM})",
            "truncation": "none", "preselect_families": True},
        "fit_warnings": fit_warnings,
        "n_windows_with_warnings": int((diag["warnings"].fillna("") != "").sum()),
        "n_parameters_at_bound": int(diag["n_at_bound"].sum()),
        "n_distinct_structures": int(diag["structure"].nunique()),
        "family_counts_all_trees": {k: int(diag[f"n_{k}"].sum()) for k in ("gumbel", "clayton", "frank", "independence")},
        "npars_summary": diag["npars"].describe().to_dict(),
        "max_clamped_share": float(diag["max_clamped_share"].max()),
        "runtime_seconds": {"total_vine_walk_forward": total_seconds,
                            "fit_mean": float(diag.fit_seconds.mean()), "fit_max": float(diag.fit_seconds.max()),
                            "sim_mean_200k": float(diag.sim_seconds.mean()), "sim_max_200k": float(diag.sim_seconds.max()),
                            "seed_sensitivity_rerun": seed_seconds},
        "milestone1_3_forecasts_reproduced": True,
        "seed_sensitivity": {"alternative_base_seed": config.SEED_SENSITIVITY_BASE,
                             "fits_identical": structure_identical,
                             "max_abs_var99_change": float((alt["vcop_var_99"] - fc["vcop_var_99"]).abs().max())},
        "bootstrap": {"type": "moving block, non-circular", "block_length": config.BOOTSTRAP_BLOCK_LENGTH,
                      "resamples": config.BOOTSTRAP_RESAMPLES, "seed": config.BOOTSTRAP_SEED},
        "example_dates": {str(k.date()): v for k, v in ex["day_type"].items()},
    }
    (res / "m5_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    # ---- Figures ----------------------------------------------------------------------
    tdiag = pd.read_csv(res / "m3_copula_window_diagnostics.csv", parse_dates=["fit_date"])
    tdiag["lambda_spy_eem_t"] = t_tail_dependence(tdiag["rho_spy_eem"], tdiag["nu"])
    plots.fig_m5_var_forecasts(fc, realised, ex, fig / "fig10_m5_var99_forecasts_vs_losses.png")
    plots.fig_m5_vine_diagnostics(diag, pairs, tdiag, fig / "fig11_m5_vine_families_tail_dependence.png")

    # ---- Console ----------------------------------------------------------------------
    pd.set_option("display.width", 220)
    f = lambda v: f"{v:.5f}"
    print(f"\nOUT-OF-SAMPLE {meta['first_forecast_date']}..{meta['last_forecast_date']}, "
          f"{meta['n_forecasts']} forecasts, {meta['n_windows']} windows, vine run {total_seconds:.1f}s")
    print("warnings:", len(fit_warnings), "| at bound:", meta["n_parameters_at_bound"],
          "| structures:", meta["n_distinct_structures"], "| families:", meta["family_counts_all_trees"])
    print(summary[["model", "level", "observed_exceedances", "expected_exceedances", "observed_rate",
                   "kupiec_p", "christoffersen_ind_p", "conditional_coverage_p",
                   "mean_predicted_ES_on_exceedance_days", "mean_loss_on_exceedance_days"]]
          .to_string(index=False, float_format=f))
    print(mean_scores.to_string(index=False, float_format=f))
    print(comp[["role", "level", "model_A", "model_B", "mean_diff_A_minus_B", "relative_diff", "ci95_low",
                "ci95_high", "boot_p_two_sided", "share_days_A_better", "share_days_A_VaR_higher"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(levels_tab.to_string(index=False, float_format=f))
    print(edge_summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(fam.to_string(index=False))
    print(examples.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(seed_tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
