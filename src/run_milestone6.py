"""Milestone 6: portfolio-dimension ROBUSTNESS CHECK, six-asset out-of-sample walk-forward.

The full Milestone 1-5 protocol is re-run, unchanged, on the pre-specified
six-asset portfolio SPY 32 / EEM 16 / TLT 16 / GLD 16 / IWM 10 / LQD 10
(``config.M6_*``): same data file, same 3,780 forecast dates, same refit days,
same 1,250 strictly earlier returns, same empirical marginals, same window
seeds, 200,000 scenarios per refit, same VaR/ES estimator, same vine
specification, same bootstrap.

All five models are re-estimated on the six-asset data (the four-asset
forecasts cannot be reused because the portfolio changes). The four-asset
portfolio remains the MAIN experiment; its files are only read.

Interpretation rules (fixed before running):
* models are compared WITHIN a portfolio; absolute pinball scores are not
  compared across portfolios (different composition and loss scale);
* the across-portfolio comparison uses relative score differences
  (A - B) / B; it changes composition AND dimension at the same time, so it is
  not evidence of a pure "number of assets" effect;
* all vine comparisons remain an EXPLORATORY EXTENSION.

Usage (from the repository root):  python -m src.run_milestone6   (~10 min incl. seed re-run)
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import pyvinecopulib as pv

from . import config, plots
from .backtest import MODEL_NAMES, evaluate, exceedances_by_year, walk_forward_forecasts
from .copula_backtest import walk_forward_copula_forecasts
from .m6 import check_weights, load_m6
from .returns import losses, portfolio_returns
from .run_milestone5 import example_dates
from .scoring import block_bootstrap_mean, moving_block_indices, pinball_loss
from .vine import walk_forward_vine_forecasts

MODELS = ("gauss", "hs", "gcop", "tcop", "vcop")
LABELS = {0.95: "95", 0.99: "99"}
TAG6 = "six-asset portfolio, out-of-sample 2010-12-21..2025-12-31"
PORTFOLIOS = {"4-asset (main)": "SPY 40 / EEM 20 / TLT 20 / GLD 20",
              "6-asset (robustness)": "SPY 32 / EEM 16 / TLT 16 / GLD 16 / IWM 10 / LQD 10"}
COMPARISONS = [("vcop", "gcop", 0.99, "exploratory extension (requested)"),
               ("vcop", "tcop", 0.99, "exploratory extension (requested)"),
               ("tcop", "gcop", 0.99, "context: Milestone 3 primary comparison, repeated"),
               ("vcop", "gcop", 0.95, "exploratory extension"),
               ("vcop", "tcop", 0.95, "exploratory extension"),
               ("tcop", "gcop", 0.95, "context"),
               ("vcop", "hs", 0.99, "exploratory extension"),
               ("vcop", "gauss", 0.99, "exploratory extension")]


def score_table(fc: pd.DataFrame, realised: pd.Series) -> pd.DataFrame:
    scores = pd.DataFrame(index=fc.index)
    for m in MODELS:
        for a, lab in LABELS.items():
            scores[f"{m}_{lab}"] = pinball_loss(fc[f"{m}_var_{lab}"], realised, a)
    return scores


def compare(scores: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a_m, b_m, a, role in COMPARISONS:
        lab = LABELS[a]
        d = scores[f"{a_m}_{lab}"] - scores[f"{b_m}_{lab}"]
        bs = block_bootstrap_mean(d.to_numpy())
        mb = scores[f"{b_m}_{lab}"].mean()
        rows.append({
            "role": role, "level": a, "model_A": MODEL_NAMES[a_m], "model_B": MODEL_NAMES[b_m],
            "mean_score_A": scores[f"{a_m}_{lab}"].mean(), "mean_score_B": mb,
            "mean_diff_A_minus_B": bs["mean_diff"], "relative_diff": bs["mean_diff"] / mb,
            "boot_se": bs["boot_se"], "ci95_low": bs["ci_low"], "ci95_high": bs["ci_high"],
            "boot_p_two_sided": bs["p_value"], "share_days_A_better": float((d < 0).mean()),
            "share_days_A_VaR_higher": float((fc[f"{a_m}_var_{lab}"] > fc[f"{b_m}_var_{lab}"]).mean()),
            "block_length": bs["block_length"], "n_resamples": bs["n_resamples"], "n": bs["n"]})
    return pd.DataFrame(rows)


def joint_relative_bootstrap(sa4, sb4, sa6, sb6, block=config.BOOTSTRAP_BLOCK_LENGTH,
                             n_resamples=config.BOOTSTRAP_RESAMPLES, seed=config.BOOTSTRAP_SEED):
    """Change of the relative score difference between the portfolios.

    rel_P = mean(S_A - S_B) / mean(S_B) on portfolio P. Both portfolios are scored
    on the SAME dates, so the same moving blocks are drawn for both (paired).
    Returns rel_4, rel_6, delta = rel_6 - rel_4, a percentile CI and a centred
    two-sided p-value for delta = 0. Scale-free, but still mixes composition
    and dimension effects.
    """
    sa4, sb4, sa6, sb6 = (np.asarray(v, float) for v in (sa4, sb4, sa6, sb6))
    n = sa4.size
    rel = lambda a, b: (a.mean() - b.mean()) / b.mean()
    r4, r6 = rel(sa4, sb4), rel(sa6, sb6)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples)
    for b in range(n_resamples):
        i = moving_block_indices(n, block, rng)
        deltas[b] = rel(sa6[i], sb6[i]) - rel(sa4[i], sb4[i])
    delta = r6 - r4
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {"relative_diff_4asset": r4, "relative_diff_6asset": r6, "delta_6_minus_4": delta,
            "delta_ci95_low": float(lo), "delta_ci95_high": float(hi),
            "delta_boot_p_two_sided": float(np.mean(np.abs(deltas - delta) >= abs(delta)))}


def stress_table(fc, realised, scores) -> pd.DataFrame:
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
    rows = []
    for seg, mask in segments:
        for a, lab in LABELS.items():
            for m in MODELS:
                hits = realised[mask] > fc.loc[mask, f"{m}_var_{lab}"]
                rows.append({"segment": seg, "n_days": int(mask.sum()), "level": a, "model": MODEL_NAMES[m],
                             "expected_exceedances": (1 - a) * mask.sum(), "exceedances": int(hits.sum()),
                             "mean_pinball_x1e4": scores.loc[mask, f"{m}_{lab}"].mean() * 1e4,
                             "mean_VaR": fc.loc[mask, f"{m}_var_{lab}"].mean(),
                             "mean_ES": fc.loc[mask, f"{m}_es_{lab}"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    res, fig = config.RESULTS_DIR, config.FIGURES_DIR
    rets, _, _, sha = load_m6()
    weights = config.M6_WEIGHTS
    check_weights()
    realised_all = losses(portfolio_returns(rets, weights))

    # ---- Four-asset reference (main experiment; read only) ---------------------
    m5 = pd.read_csv(res / "m5_all_model_forecasts_oos.csv", index_col=0, parse_dates=True,
                     date_format="%Y-%m-%d")
    for c in ("fit_date", "window_start", "window_end"):
        m5[c] = pd.to_datetime(m5[c])

    # ---- Six-asset walk-forward, all five models --------------------------------
    t0 = time.perf_counter()
    base = walk_forward_forecasts(rets, weights=weights)
    t_base = time.perf_counter() - t0
    print("Gaussian parametric / historical simulation done", flush=True)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_c:
        warnings.simplefilter("always")
        cop, cdiag = walk_forward_copula_forecasts(rets, weights=weights, progress=True)
    t_cop = time.perf_counter() - t0
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_v:
        warnings.simplefilter("always")
        vine, vdiag, pairs = walk_forward_vine_forecasts(rets, weights=weights, progress=True)
    t_vine = time.perf_counter() - t0
    cop_warnings = [str(w.message) for w in caught_c if "Window" in str(w.message)]
    vine_warnings = [str(w.message) for w in caught_v if "Window" in str(w.message)]

    # Same forecast dates, fits, windows and seeds as the four-asset Milestone 3/5 run
    for name, frame in (("Gaussian/HS", base), ("copulas", cop), ("vine", vine)):
        if not frame.index.equals(m5.index):
            raise AssertionError(f"{name}: six-asset forecast dates differ from the four-asset run.")
        for col in ("fit_date", "window_start", "window_end", "n_obs"):
            if not (frame[col].to_numpy() == m5[col].to_numpy()).all():
                raise AssertionError(f"{name}: {col} differs from the four-asset run.")
    for frame in (cop, vine):
        if not (frame["seed"].to_numpy() == m5["seed"].to_numpy()).all():
            raise AssertionError("Window seeds differ from the four-asset run.")

    fc = base.join(cop[["seed", *[c for c in cop.columns if c.startswith(("gcop_", "tcop_"))]]])
    fc = fc.join(vine[[c for c in vine.columns if c.startswith("vcop_")]])
    realised = realised_all.reindex(fc.index)
    if fc.isna().any().any() or realised.isna().any() or len(fc) != 3780:
        raise AssertionError("Missing six-asset forecasts or losses.")
    fc.join(realised.rename("realised_loss")).to_csv(res / "m6_all_model_forecasts_oos.csv",
                                                     float_format="%.8g")
    cdiag.to_csv(res / "m6_copula_window_diagnostics.csv", index=False, float_format="%.8g")
    vdiag.to_csv(res / "m6_vine_window_diagnostics.csv", index=False, float_format="%.8g")
    pairs.to_csv(res / "m6_vine_pair_copulas_all_windows.csv", index=False, float_format="%.6g")

    # ---- Vine summaries -----------------------------------------------------------
    fam = (pairs.assign(family_rotation=pairs.family + " " + pairs.rotation.astype(str) + "°")
           .groupby(["tree", "family_rotation"]).size().rename("n_pair_copulas").reset_index())
    fam["share_within_tree"] = fam.n_pair_copulas / fam.groupby("tree").n_pair_copulas.transform("sum")
    fam.to_csv(res / "m6_vine_family_frequencies.csv", index=False, float_format="%.4g")
    t1 = pairs[pairs.tree == 1].copy()
    t1["pair_unordered"] = ["-".join(sorted((a, b))) for a, b in zip(t1.U1, t1.U2)]
    t1["family_rotation"] = t1.family + " " + t1.rotation.astype(str) + "°"
    edge_summary = t1.groupby("pair_unordered").agg(
        n_windows_in_tree1=("window", "size"),
        most_common_family=("family_rotation", lambda s: s.value_counts().index[0]),
        share_most_common=("family_rotation", lambda s: s.value_counts(normalize=True).iloc[0]),
        families_seen=("family_rotation", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
        tau_median=("kendall_tau", "median"),
        lambda_LL_median=("lambda_LL", "median"), lambda_UU_median=("lambda_UU", "median"),
        lambda_LU_median=("lambda_LU", "median"), lambda_UL_median=("lambda_UL", "median"),
    ).reset_index().sort_values("n_windows_in_tree1", ascending=False)
    edge_summary.to_csv(res / "m6_vine_tree1_pair_summary.csv", index=False, float_format="%.4g")
    fit_cmp = vdiag[["window", "fit_date", "loglik", "npars", "bic"]].merge(
        cdiag[["window", "nu", "nu_status", "loglik_t", "loglik_gaussian"]], on="window")
    fit_cmp["vine_minus_t_loglik"] = fit_cmp.loglik - fit_cmp.loglik_t

    # ---- Coverage, risk levels, pinball ------------------------------------------
    summary = evaluate(fc, realised, models=MODELS)
    summary.insert(0, "sample", TAG6)
    summary.to_csv(res / "m6_backtest_summary_oos.csv", index=False, float_format="%.6g")
    exceedances_by_year(fc, realised, models=MODELS).to_csv(res / "m6_exceedances_by_year_oos.csv")
    lvl_rows = []
    for m in MODELS:
        for a, lab in LABELS.items():
            v, e = fc[f"{m}_var_{lab}"], fc[f"{m}_es_{lab}"]
            lvl_rows.append({"model": MODEL_NAMES[m], "level": a, "mean_VaR": v.mean(), "median_VaR": v.median(),
                             "min_VaR": v.min(), "max_VaR": v.max(), "date_max_VaR": v.idxmax().date(),
                             "mean_ES": e.mean(), "max_ES": e.max()})
    levels_tab = pd.DataFrame(lvl_rows)
    levels_tab.insert(0, "sample", TAG6)
    levels_tab.to_csv(res / "m6_risk_level_summary.csv", index=False, float_format="%.6g")

    scores = score_table(fc, realised)
    scores.to_csv(res / "m6_pinball_scores_daily_oos.csv", float_format="%.8g")
    mean_scores = pd.DataFrame(
        [{"model": MODEL_NAMES[m], "level": a, "mean_pinball": scores[f"{m}_{lab}"].mean(),
          "mean_pinball_x1e4": scores[f"{m}_{lab}"].mean() * 1e4}
         for a, lab in LABELS.items() for m in MODELS])
    mean_scores.to_csv(res / "m6_pinball_mean_oos.csv", index=False, float_format="%.8g")
    comp = compare(scores, fc)
    comp.insert(0, "sample", TAG6)
    comp.to_csv(res / "m6_pinball_comparisons_oos.csv", index=False, float_format="%.6g")
    stress = stress_table(fc, realised, scores)
    stress.to_csv(res / "m6_stress_period_performance_oos.csv", index=False, float_format="%.6g")

    # ---- Concrete daily forecasts (same pre-specified dates as Milestone 5) ------
    ex = example_dates(fc.index)
    loss4 = m5["realised_loss"]
    rows = []
    for d, typ in ex["day_type"].items():
        r = {"date": d.date(), "day_type": typ, "model_fitted_on": fc.at[d, "fit_date"].date(),
             "data_used_up_to": fc.at[d, "window_end"].date(), "realised_loss_6asset": realised[d]}
        for m in MODELS:
            r[f"{m}_VaR99"] = fc.at[d, f"{m}_var_99"]
            r[f"{m}_exceeded"] = bool(realised[d] > fc.at[d, f"{m}_var_99"])
        r["realised_loss_4asset"] = loss4[d]
        rows.append(r)
    examples = pd.DataFrame(rows)
    examples.to_csv(res / "m6_daily_forecast_examples.csv", index=False, float_format="%.6g")

    # ---- Seed sensitivity (copulas and vine re-run with the alternative base seed) -
    t2 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alt_cop, _ = walk_forward_copula_forecasts(rets, weights=weights,
                                                   base_seed=config.SEED_SENSITIVITY_BASE)
        alt_vine, alt_vdiag, _ = walk_forward_vine_forecasts(rets, weights=weights,
                                                             base_seed=config.SEED_SENSITIVITY_BASE)
    t_seed = time.perf_counter() - t2
    alt = fc[["gauss_var_95", "gauss_es_95", "gauss_var_99", "gauss_es_99",
              "hs_var_95", "hs_es_95", "hs_var_99", "hs_es_99"]].join(
        alt_cop[[c for c in alt_cop.columns if c.startswith(("gcop_", "tcop_"))]]).join(
        alt_vine[[c for c in alt_vine.columns if c.startswith("vcop_")]])
    alt_scores = score_table(alt, realised)
    seed_rows = []
    for run, frame, sc, base_seed in (("main", fc, scores, config.COPULA_SEED),
                                      ("alternative", alt, alt_scores, config.SEED_SENSITIVITY_BASE)):
        for a, lab in LABELS.items():
            rec = {"run": run, "base_seed": base_seed, "level": a}
            for m in ("gcop", "tcop", "vcop"):
                rec[f"{m}_exceedances"] = int((realised > frame[f"{m}_var_{lab}"]).sum())
                rec[f"{m}_mean_pinball_x1e4"] = sc[f"{m}_{lab}"].mean() * 1e4
            for a_m, b_m in (("vcop", "gcop"), ("vcop", "tcop"), ("tcop", "gcop")):
                bs = block_bootstrap_mean((sc[f"{a_m}_{lab}"] - sc[f"{b_m}_{lab}"]).to_numpy())
                key = f"{a_m}_vs_{b_m}"
                rec[f"{key}_diff_x1e4"] = bs["mean_diff"] * 1e4
                rec[f"{key}_ci95_low_x1e4"] = bs["ci_low"] * 1e4
                rec[f"{key}_ci95_high_x1e4"] = bs["ci_high"] * 1e4
                rec[f"{key}_p"] = bs["p_value"]
            seed_rows.append(rec)
    seed_tab = pd.DataFrame(seed_rows)
    seed_tab.to_csv(res / "m6_seed_sensitivity_oos.csv", index=False, float_format="%.6g")

    # ---- Four-asset vs six-asset comparison ---------------------------------------
    scores4 = pd.read_csv(res / "m5_pinball_scores_daily_oos.csv", index_col=0, parse_dates=True)
    if not scores4.index.equals(scores.index):
        raise AssertionError("Four- and six-asset score dates differ.")
    sum4 = pd.read_csv(res / "m5_backtest_summary_oos.csv")
    comp4 = pd.read_csv(res / "m5_pinball_comparisons_oos.csv")
    perf_rows = []
    for (port, desc), smry, sc in ((list(PORTFOLIOS.items())[0], sum4, scores4),
                                   (list(PORTFOLIOS.items())[1], summary, scores)):
        for a, lab in LABELS.items():
            ref = sc[f"gcop_{lab}"].mean()
            ranks = pd.Series({m: sc[f"{m}_{lab}"].mean() for m in MODELS}).rank().astype(int)
            for m in MODELS:
                row = smry[(smry.model == MODEL_NAMES[m]) & np.isclose(smry.level, a)].iloc[0]
                perf_rows.append({
                    "portfolio": port, "weights": desc, "level": a, "model": MODEL_NAMES[m],
                    "expected_exceedances": row.expected_exceedances,
                    "exceedances": int(row.observed_exceedances), "kupiec_p": row.kupiec_p,
                    "christoffersen_ind_p": row.christoffersen_ind_p,
                    "mean_VaR": row.mean_predicted_VaR, "mean_ES": row.mean_predicted_ES,
                    "mean_pinball_x1e4": sc[f"{m}_{lab}"].mean() * 1e4,
                    "pinball_relative_to_gaussian_copula": sc[f"{m}_{lab}"].mean() / ref - 1,
                    "pinball_rank_within_portfolio": int(ranks[m])})
    perf = pd.DataFrame(perf_rows)
    perf.to_csv(res / "m6_four_vs_six_asset_model_performance.csv", index=False, float_format="%.6g")

    rel_rows = []
    for a_m, b_m, a, role in COMPARISONS[:6]:
        lab = LABELS[a]
        c4 = comp4[(comp4.model_A == MODEL_NAMES[a_m]) & (comp4.model_B == MODEL_NAMES[b_m])
                   & np.isclose(comp4.level, a)]
        if len(c4) == 0:  # t vs Gaussian copula is not in the Milestone 5 table
            c4 = pd.DataFrame([compare(scores4, m5).set_index(["model_A", "model_B", "level"])
                               .loc[(MODEL_NAMES[a_m], MODEL_NAMES[b_m], a)]])
        c4 = c4.iloc[0]
        c6 = comp[(comp.model_A == MODEL_NAMES[a_m]) & (comp.model_B == MODEL_NAMES[b_m])
                  & np.isclose(comp.level, a)].iloc[0]
        jb = joint_relative_bootstrap(scores4[f"{a_m}_{lab}"], scores4[f"{b_m}_{lab}"],
                                      scores[f"{a_m}_{lab}"], scores[f"{b_m}_{lab}"])
        rel_rows.append({
            "comparison": f"{MODEL_NAMES[a_m]} - {MODEL_NAMES[b_m]}", "level": a, "role": role,
            "diff_x1e4_4asset": c4.mean_diff_A_minus_B * 1e4,
            "ci95_x1e4_4asset": f"[{c4.ci95_low * 1e4:+.3f}, {c4.ci95_high * 1e4:+.3f}]",
            "p_4asset": c4.boot_p_two_sided,
            "diff_x1e4_6asset": c6.mean_diff_A_minus_B * 1e4,
            "ci95_x1e4_6asset": f"[{c6.ci95_low * 1e4:+.3f}, {c6.ci95_high * 1e4:+.3f}]",
            "p_6asset": c6.boot_p_two_sided, **jb})
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(res / "m6_four_vs_six_asset_relative_comparisons.csv", index=False, float_format="%.6g")

    # ---- Metadata -------------------------------------------------------------------
    meta = {
        "sample": "OUT-OF-SAMPLE, one-day-ahead; ROBUSTNESS CHECK of the portfolio dimension; "
                  "vine comparisons remain an EXPLORATORY EXTENSION",
        "portfolio": weights, "data_sha256": sha,
        "first_forecast_date": str(fc.index[0].date()), "last_forecast_date": str(fc.index[-1].date()),
        "n_forecasts": int(len(fc)), "n_windows": int(len(vdiag)),
        "forecast_dates_fits_windows_seeds_identical_to_four_asset_run": True,
        "n_scenarios_per_window": {"copulas": config.COPULA_N_SIM, "vine": config.VINE_N_SIM},
        "vine_specification": {"library": f"pyvinecopulib {pv.__version__}",
                               "families": list(config.VINE_FAMILIES), "same_as_milestone5": True,
                               "pair_copulas_per_vine": 15, "trees": 5},
        "t_copula_nu_bound_warnings": cop_warnings,
        "vine_fit_warnings": vine_warnings,
        "vine_n_windows_with_warnings": int((vdiag["warnings"].fillna("") != "").sum()),
        "vine_n_parameters_at_bound": int(vdiag["n_at_bound"].sum()),
        "vine_n_distinct_structures": int(vdiag["structure"].nunique()),
        "vine_family_counts_all_trees": {k: int(vdiag[f"n_{k}"].sum())
                                         for k in ("gumbel", "clayton", "frank", "independence")},
        "vine_minus_t_loglik": fit_cmp.vine_minus_t_loglik.describe().to_dict(),
        "max_clamped_share": {"copulas": float(cdiag[["gcop_max_clamped_share", "tcop_max_clamped_share"]].max().max()),
                              "vine": float(vdiag["max_clamped_share"].max())},
        "runtime_seconds": {"gaussian_hs": t_base, "gaussian_t_copulas": t_cop, "vine": t_vine,
                            "seed_sensitivity_rerun": t_seed,
                            "vine_fit_mean": float(vdiag.fit_seconds.mean()),
                            "vine_sim_mean_200k": float(vdiag.sim_seconds.mean())},
        "seed_sensitivity": {"alternative_base_seed": config.SEED_SENSITIVITY_BASE,
                             "vine_fits_identical": bool((alt_vdiag.structure == vdiag.structure).all()
                                                         and np.allclose(alt_vdiag.loglik, vdiag.loglik)),
                             "max_abs_var99_change": {m: float((alt[f"{m}_var_99"] - fc[f"{m}_var_99"]).abs().max())
                                                      for m in ("gcop", "tcop", "vcop")}},
        "bootstrap": {"type": "moving block, non-circular", "block_length": config.BOOTSTRAP_BLOCK_LENGTH,
                      "resamples": config.BOOTSTRAP_RESAMPLES, "seed": config.BOOTSTRAP_SEED,
                      "across_portfolio": "same block indices for both portfolios (paired), "
                                          "statistic = change in relative score difference"},
        "example_dates": {str(k.date()): v for k, v in ex["day_type"].items()},
    }
    (res / "m6_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    plots.fig_m5_var_forecasts(
        fc, realised, ex, fig / "fig12_m6_var99_forecasts_vs_losses.png",
        suptitle="Milestone 6 robustness check: six-asset portfolio "
                 "(SPY 32 / EEM 16 / TLT 16 / GLD 16 / IWM 10 / LQD 10)")

    pd.set_option("display.width", 240)
    f = lambda v: f"{v:.5f}"
    print(f"\nSIX-ASSET OUT-OF-SAMPLE, {len(fc)} forecasts; runtime copulas {t_cop:.0f}s, vine {t_vine:.0f}s, "
          f"seed re-run {t_seed:.0f}s")
    print("t-copula bound warnings:", len(cop_warnings), "| vine warnings:", len(vine_warnings),
          "| at bound:", meta["vine_n_parameters_at_bound"], "| structures:", meta["vine_n_distinct_structures"],
          "| families:", meta["vine_family_counts_all_trees"])
    print(summary[["model", "level", "observed_exceedances", "expected_exceedances", "kupiec_p",
                   "christoffersen_ind_p", "mean_predicted_VaR", "mean_predicted_ES"]].to_string(index=False, float_format=f))
    print(mean_scores.to_string(index=False, float_format=f))
    print(comp[["role", "level", "model_A", "model_B", "mean_diff_A_minus_B", "relative_diff", "ci95_low",
                "ci95_high", "boot_p_two_sided"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(rel.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(perf.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(examples.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(seed_tab.T.to_string(float_format=lambda v: f"{v:.4g}"))
    print(edge_summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(fit_cmp.vine_minus_t_loglik.describe())
    print(stress[stress.level == 0.99].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
