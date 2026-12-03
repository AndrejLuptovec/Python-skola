"""Quantitative part of the scientific audit (issue #1). READ-ONLY w.r.t. results/ and figures/.

1. Expected Shortfall estimand: the reported estimator (mean of losses >= VaR)
   vs the quantile-integral empirical CVaR, for
   * historical simulation, all 181 refit windows (recomputed from the pinned
     data; the reported series is first reproduced exactly), and
   * Gaussian / Student-t copula and vine, 200,000 scenarios, on the fixed
     feasibility windows 0/90/180 with the Milestone 3 seeds (reported values
     reproduced first).
2. Bootstrap inference: every saved paired pinball comparison (M3, M4, M5, M6
   and - read via ``git show`` without checking it out - the exploratory
   volatility-filtering branch) is recomputed from the saved daily scores with
   the same seed and resamples. The original percentile CI and centred p-value
   are reproduced, and the basic and symmetric intervals plus the
   (1 + #extreme)/(B + 1) p-value are added.

Outputs go to audit/results/ only.
Usage:  python -m audit.run_audit      (~2 min)
"""

from __future__ import annotations

import io
import json
import subprocess
import warnings

import numpy as np
import pandas as pd

from src import config
from src.backtest import MODEL_NAMES, walk_forward_forecasts
from src.copula import CopulaModel
from src.copula_backtest import window_seed
from src.data import load_prices
from src.returns import simple_returns, weight_vector
from src.risk import historical_var_es
from src.scoring import pinball_loss
from src.vine import VineModel

from .alt_estimators import bootstrap_intervals, empirical_cvar

OUT = config.ROOT / "audit" / "results"
RES = config.RESULTS_DIR
EXPERIMENT_REF = "origin/experiment/volatility-filtered-risk"
EXPERIMENT_SCORES = "experiments/volatility_filtered/results/pinball_scores_daily_oos.csv"
EXPERIMENT_TABLE = "experiments/volatility_filtered/results/pinball_comparisons_oos.csv"
CHECK_WINDOWS = (0, 90, 180)
LAB = {0.95: "95", 0.99: "99"}


# ----------------------------------------------------------------------------
# 1. Expected Shortfall
# ----------------------------------------------------------------------------
def es_impact(rets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = weight_vector(config.TICKERS)
    x, idx = rets.to_numpy(), rets.index
    W = config.CALIBRATION_WINDOW
    saved = pd.read_csv(RES / "var_forecasts_gaussian_hs.csv", index_col=0, parse_dates=True)
    fits = saved.drop_duplicates("fit_date")
    rows = []
    for k, (d, r) in enumerate(fits.iterrows()):
        s = idx.get_loc(d)
        l = -(x[s - W: s] @ w)
        for a, lab in LAB.items():
            v, es = historical_var_es(l, a)
            rows.append({"model": "hs", "window": k, "fit_date": d.date(), "level": a, "n": W,
                         "tail_points_ge_VaR": int((l >= v).sum()), "n_times_1_minus_a": W * (1 - a),
                         "VaR": v, "ES_reported_estimator": es, "ES_saved": r[f"hs_es_{lab}"],
                         "ES_quantile_integral": empirical_cvar(l, a)})
    hs = pd.DataFrame(rows)
    np.testing.assert_allclose(hs.ES_reported_estimator, hs.ES_saved, rtol=1e-7)   # reproduction

    m5 = pd.read_csv(RES / "m5_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    m5fits = m5.drop_duplicates("fit_date")
    sim_rows = []
    for k in CHECK_WINDOWS:
        d = m5fits.index[k]
        s = idx.get_loc(d)
        calib = x[s - W: s]
        seed = window_seed(config.COPULA_SEED, k)
        assert int(m5fits.iloc[k]["seed"]) == seed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cop = CopulaModel.fit(calib)
            vine = VineModel.fit(calib, config.TICKERS)
        sims = {"gcop": cop.simulate_returns("gaussian", config.COPULA_N_SIM, seed)[0],
                "tcop": cop.simulate_returns("t", config.COPULA_N_SIM, seed)[0],
                "vcop": vine.simulate_returns(config.VINE_N_SIM, seed)[0]}
        for m, sx in sims.items():
            l = -(sx @ w)
            for a, lab in LAB.items():
                v, es = historical_var_es(l, a)
                sim_rows.append({"model": m, "window": k, "fit_date": d.date(), "level": a, "n": l.size,
                                 "tail_points_ge_VaR": int((l >= v).sum()),
                                 "n_times_1_minus_a": l.size * (1 - a), "VaR": v,
                                 "VaR_saved": m5fits.iloc[k][f"{m}_var_{lab}"],
                                 "ES_reported_estimator": es, "ES_saved": m5fits.iloc[k][f"{m}_es_{lab}"],
                                 "ES_quantile_integral": empirical_cvar(l, a)})
    sim = pd.DataFrame(sim_rows)
    np.testing.assert_allclose(sim.ES_reported_estimator, sim.ES_saved, rtol=1e-7)
    np.testing.assert_allclose(sim.VaR, sim.VaR_saved, rtol=1e-7)
    for t in (hs, sim):
        t["abs_diff"] = t.ES_quantile_integral - t.ES_reported_estimator
        t["rel_diff"] = t.abs_diff / t.ES_reported_estimator
        t["rel_diff_of_excess_over_VaR"] = t.abs_diff / (t.ES_reported_estimator - t.VaR)
    return hs, sim


# ----------------------------------------------------------------------------
# 2. Bootstrap re-analysis
# ----------------------------------------------------------------------------
NAME_TO_KEY = {v: k for k, v in MODEL_NAMES.items()}
EXP_NAMES = {
    "Historical simulation (original)": "hs", "Student-t copula (original)": "tcop",
    "Gaussian copula (original)": "gcop", "Filtered historical simulation (new)": "fhs",
    "Filtered Student-t copula (new)": "ftcop", "Filtered Gaussian copula (new)": "fgcop",
    "Historical simulation + portfolio EWMA overlay (M4)": "hs_ewma",
    "Student-t copula + portfolio EWMA overlay (M4)": "tcop_ewma",
    "Gaussian copula + portfolio EWMA overlay (M4)": "gcop_ewma",
    "Filtered Gaussian copula (new, supplementary)": "fgcop",
    "Archimedean vine copula (original, M5)": "vcop",
}


def _row(source, label, level, d, saved_mean, saved_lo, saved_hi, saved_p):
    """All saved_* values in raw score units (not x1e4)."""
    r = bootstrap_intervals(np.asarray(d, dtype=float))
    fmt = lambda ci: "[%+.4f, %+.4f]" % (ci[0] * 1e4, ci[1] * 1e4)  # noqa: E731
    return {
        "source": source, "comparison": label, "level": level,
        "mean_diff_x1e4": r["mean_diff"] * 1e4, "saved_mean_diff_x1e4": saved_mean * 1e4,
        "ci_percentile_x1e4": fmt(r["ci_percentile"]), "saved_ci_percentile_x1e4": fmt((saved_lo, saved_hi)),
        "ci_basic_x1e4": fmt(r["ci_basic"]), "ci_symmetric_x1e4": fmt(r["ci_symmetric"]),
        "p_centred": r["p_value"], "saved_p": saved_p, "p_plus_one": r["p_plus_one"],
        "p_display": r["p_display"],
        "percentile_excludes_0": not (r["ci_percentile"][0] <= 0 <= r["ci_percentile"][1]),
        "basic_excludes_0": not (r["ci_basic"][0] <= 0 <= r["ci_basic"][1]),
        "symmetric_excludes_0": not (r["ci_symmetric"][0] <= 0 <= r["ci_symmetric"][1]),
        "p_below_0.05": r["p_value"] < 0.05,
        "abs_ci_dev_vs_saved_x1e4": float(np.max(np.abs(np.array(r["ci_percentile"]) - [saved_lo, saved_hi]))) * 1e4,
        "abs_p_dev_vs_saved": abs(r["p_value"] - saved_p),
    }


def bootstrap_reanalysis() -> pd.DataFrame:
    rows = []
    for tag, scores_file, table_file in (
            ("M3", "m3_pinball_scores_daily_oos.csv", "m3_pinball_comparisons_oos.csv"),
            ("M5", "m5_pinball_scores_daily_oos.csv", "m5_pinball_comparisons_oos.csv"),
            ("M6 (six assets)", "m6_pinball_scores_daily_oos.csv", "m6_pinball_comparisons_oos.csv")):
        sc = pd.read_csv(RES / scores_file, index_col=0, parse_dates=True)
        for r in pd.read_csv(RES / table_file).itertuples():
            lab = LAB[r.level]
            d = sc[f"{NAME_TO_KEY[r.model_A]}_{lab}"] - sc[f"{NAME_TO_KEY[r.model_B]}_{lab}"]
            rows.append(_row(tag, f"{r.model_A} - {r.model_B}", r.level, d, r.mean_diff_A_minus_B,
                             r.ci95_low, r.ci95_high, r.boot_p_two_sided))

    # M4: scores recomputed from the saved forecasts (scores were not saved daily)
    m3 = pd.read_csv(RES / "m3_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    m4 = pd.read_csv(RES / "m4_ewma_adjusted_forecasts_oos.csv", index_col=0, parse_dates=True)
    loss = m3["realised_loss"]
    sb = {(m, a): pinball_loss(m3[f"{m}_var_{LAB[a]}"], loss, a) for m in ("gauss", "hs", "gcop", "tcop") for a in LAB}
    sa = {(m, a): pinball_loss(m4[f"{m}_var_{LAB[a]}"], loss, a) for m in ("gauss", "hs", "gcop", "tcop") for a in LAB}
    for r in pd.read_csv(RES / "m4_pinball_comparisons.csv").itertuples():
        if r.comparison == "Student-t copula - Gaussian copula":
            s = sb if r.analysis.startswith("M3") else sa
            d = s[("tcop", r.level)] - s[("gcop", r.level)]
            label = f"{r.comparison} [{r.analysis}]"
        else:
            m = NAME_TO_KEY[r.comparison]
            d = sa[(m, r.level)] - sb[(m, r.level)]
            label = f"{r.comparison}: EWMA overlay - original"
        rows.append(_row("M4", label, r.level, d, r.mean_diff_x1e4 / 1e4,
                         r.ci95_low_x1e4 / 1e4, r.ci95_high_x1e4 / 1e4, r.boot_p_two_sided))

    # Exploratory branch, read without checking it out
    try:
        sc = pd.read_csv(io.StringIO(_git_show(EXPERIMENT_SCORES)), index_col=0, parse_dates=True)
        tab = pd.read_csv(io.StringIO(_git_show(EXPERIMENT_TABLE)))
    except (subprocess.CalledProcessError, FileNotFoundError):
        sc = tab = None
    if tab is not None:
        for r in tab.itertuples():
            lab = LAB[r.level]
            d = sc[f"{EXP_NAMES[r.model_A]}_{lab}"] - sc[f"{EXP_NAMES[r.model_B]}_{lab}"]
            rows.append(_row("Experiment 1 (branch, read-only)", f"{r.model_A} - {r.model_B}", r.level, d,
                             r.mean_diff_x1e4 / 1e4, r.ci95_low_x1e4 / 1e4, r.ci95_high_x1e4 / 1e4,
                             r.boot_p_two_sided))
    out = pd.DataFrame(rows)
    out["decision_conflict_percentile_vs_p"] = out["percentile_excludes_0"] != out["p_below_0.05"]
    return out


def _git_show(path: str) -> str:
    return subprocess.run(["git", "show", f"{EXPERIMENT_REF}:{path}"], cwd=config.ROOT,
                          capture_output=True, text=True, check=True).stdout


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prices, _, _ = load_prices()
    rets = simple_returns(prices)
    m1 = walk_forward_forecasts(rets)
    assert len(m1) == 3780 and m1["fit_date"].nunique() == 181

    hs, sim = es_impact(rets)
    hs.to_csv(OUT / "es_estimand_hs_all_windows.csv", index=False, float_format="%.8g")
    sim.to_csv(OUT / "es_estimand_simulated_check_windows.csv", index=False, float_format="%.8g")
    summ = []
    for name, t in (("Historical simulation, 181 windows x 1,250 losses", hs),
                    ("Copulas + vine, windows 0/90/180 x 200,000 scenarios", sim)):
        for a, g in t.groupby("level"):
            summ.append({"sample": name, "level": a,
                         "tail_points_ge_VaR": "/".join(map(str, sorted(g.tail_points_ge_VaR.unique()))),
                         "n_times_1_minus_a": round(float(g.n_times_1_minus_a.iloc[0]), 6),
                         "mean_rel_diff": g.rel_diff.mean(), "max_abs_rel_diff": g.rel_diff.abs().max(),
                         "mean_abs_diff_bp": g.abs_diff.mean() * 1e4,
                         "mean_rel_diff_of_excess": g.rel_diff_of_excess_over_VaR.mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "es_estimand_summary.csv", index=False, float_format="%.6g")

    boot = bootstrap_reanalysis()
    boot.to_csv(OUT / "bootstrap_reanalysis.csv", index=False, float_format="%.6g")

    meta = {
        "purpose": "scientific audit, issue #1; read-only with respect to results/ and figures/",
        "es_reproduced_exactly": True,
        "bootstrap_rows": int(len(boot)),
        "bootstrap_max_abs_p_dev_vs_saved": float(boot.abs_p_dev_vs_saved.max()),
        "bootstrap_decision_conflicts_percentile_vs_p": boot.loc[
            boot.decision_conflict_percentile_vs_p, ["source", "comparison", "level"]].to_dict("records"),
    }
    (OUT / "audit_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70)
    print(summ.round(5).to_string(index=False))
    print(boot[["source", "comparison", "level", "mean_diff_x1e4", "ci_percentile_x1e4",
                "saved_ci_percentile_x1e4", "ci_basic_x1e4", "ci_symmetric_x1e4", "p_centred",
                "saved_p", "p_display", "decision_conflict_percentile_vs_p"]].to_string(index=False))
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
