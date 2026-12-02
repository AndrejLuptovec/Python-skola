"""Milestone 6, part B: why did the Archimedean vine not forecast better in Milestone 5?

DIAGNOSTIC description of EXISTING results only. No model is re-estimated and
nothing new is implemented (no new copula families, GARCH or EVT). Inputs:
Milestone 3 / 4 / 5 result files for the four-asset portfolio (main
experiment) and, where present, the Milestone 6 six-asset fit diagnostics.

Every output separates OBSERVATIONS (computed numbers) from POSSIBLE
EXPLANATIONS, which are stated in the README as hypotheses that were not
directly tested. No causal claim is made.

Outputs (results/):
  m6_m5diag_insample_fit_by_window.csv   vine vs t vs Gaussian copula log-likelihood / BIC per window
  m6_m5diag_family_summary.csv           selected families, all trees and SPY-EEM edge
  m6_m5diag_exceedance_decomposition.csv where the 99 % pinball difference vine - t / vine - Gaussian comes from
  m6_m5diag_by_year.csv                  99 % score differences and exceedances per calendar year
  m6_m5diag_tail_asymmetry.csv           does a lower-tail SPY-EEM pair copula go with a higher vine VaR?
  m6_m5diag_crash_days.csv               days with losses above all three copula 99 % VaRs
  m6_m5diag_observations.csv             key observations, one row each

Usage:  python -m src.run_milestone6_vine_diagnostics      (a few seconds)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .copula import t_tail_dependence
from .data import load_prices
from .returns import simple_returns, weight_vector

LAB = "99"


def main() -> None:
    res = config.RESULTS_DIR
    fc = pd.read_csv(res / "m5_all_model_forecasts_oos.csv", index_col=0, parse_dates=True)
    fc["fit_date"] = pd.to_datetime(fc["fit_date"])
    sc = pd.read_csv(res / "m5_pinball_scores_daily_oos.csv", index_col=0, parse_dates=True)
    vd = pd.read_csv(res / "m5_vine_window_diagnostics.csv", parse_dates=["fit_date"])
    cd = pd.read_csv(res / "m3_copula_window_diagnostics.csv", parse_dates=["fit_date"])
    pairs = pd.read_csv(res / "m5_vine_pair_copulas_all_windows.csv", parse_dates=["fit_date"])
    m4 = pd.read_csv(res / "m4_ewma_adjusted_forecasts_oos.csv", index_col=0, parse_dates=True)
    loss = fc["realised_loss"]
    n_win = 1250
    obs = []

    def note(key, value, what):
        obs.append({"observation": key, "value": value, "description": what})

    # ---- 1. In-sample fit (same pseudo-observations for all three models) -------
    fit = vd[["window", "fit_date", "loglik", "npars"]].rename(
        columns={"loglik": "loglik_vine", "npars": "npars_vine"}).merge(
        cd[["window", "nu", "loglik_t", "loglik_gaussian"]], on="window")
    d = len(config.TICKERS)
    fit["npars_t"] = d * (d - 1) // 2 + 1
    fit["npars_gaussian"] = d * (d - 1) // 2
    for m in ("vine", "t", "gaussian"):
        fit[f"bic_{m}"] = -2 * fit[f"loglik_{m}"] + fit[f"npars_{m}"] * np.log(n_win)
    fit["vine_minus_t_loglik"] = fit.loglik_vine - fit.loglik_t
    fit["vine_minus_gaussian_loglik"] = fit.loglik_vine - fit.loglik_gaussian
    fit["portfolio"] = "4-asset (main)"
    six = res / "m6_vine_window_diagnostics.csv"
    if six.exists():
        v6 = pd.read_csv(six, parse_dates=["fit_date"])
        c6 = pd.read_csv(res / "m6_copula_window_diagnostics.csv")
        f6 = v6[["window", "fit_date", "loglik", "npars"]].rename(
            columns={"loglik": "loglik_vine", "npars": "npars_vine"}).merge(
            c6[["window", "nu", "loglik_t", "loglik_gaussian"]], on="window")
        f6["npars_t"], f6["npars_gaussian"] = 16, 15
        for m in ("vine", "t", "gaussian"):
            f6[f"bic_{m}"] = -2 * f6[f"loglik_{m}"] + f6[f"npars_{m}"] * np.log(n_win)
        f6["vine_minus_t_loglik"] = f6.loglik_vine - f6.loglik_t
        f6["vine_minus_gaussian_loglik"] = f6.loglik_vine - f6.loglik_gaussian
        f6["portfolio"] = "6-asset (robustness)"
        fit = pd.concat([fit, f6], ignore_index=True)
    fit.to_csv(res / "m6_m5diag_insample_fit_by_window.csv", index=False, float_format="%.6g")
    for port, g in fit.groupby("portfolio", sort=False):
        note(f"[{port}] windows where vine log-lik > t-copula log-lik",
             f"{int((g.vine_minus_t_loglik > 0).sum())} of {len(g)}",
             "same pseudo-observations; t-copula R by Kendall-tau inversion (not full MLE), so its "
             "log-likelihood is if anything understated")
        note(f"[{port}] vine - t log-lik, median [min, max]",
             f"{g.vine_minus_t_loglik.median():.1f} [{g.vine_minus_t_loglik.min():.1f}, "
             f"{g.vine_minus_t_loglik.max():.1f}]", "in-window fit, per refit")
        note(f"[{port}] windows where vine BIC < t-copula BIC",
             f"{int((g.bic_vine < g.bic_t).sum())} of {len(g)}", "lower BIC = better penalised fit")
        note(f"[{port}] windows where vine log-lik > Gaussian copula log-lik",
             f"{int((g.vine_minus_gaussian_loglik > 0).sum())} of {len(g)}", "in-window fit")

    # ---- 2. Families ------------------------------------------------------------
    p = pairs.copy()
    p["family_rotation"] = p.family + " " + p.rotation.astype(str) + "°"
    p["tail_type"] = np.select(
        [p.family == "indep", p.family == "frank",
         (p.family == "gumbel") & (p.rotation == 180) | (p.family == "clayton") & (p.rotation == 0),
         (p.family == "gumbel") & (p.rotation == 0) | (p.family == "clayton") & (p.rotation == 180)],
        ["none (independence)", "none (Frank, symmetric, no tail dependence)",
         "lower-lower (joint crash)", "upper-upper (joint rally)"],
        "off-diagonal (one falls, other rises)")
    p["is_spy_eem"] = (p.tree == 1) & p.pair.isin(["SPY-EEM", "EEM-SPY"])
    fam_rows = []
    for scope, g in (("all trees", p), ("tree 1", p[p.tree == 1]), ("trees 2-3", p[p.tree > 1]),
                     ("SPY-EEM edge (tree 1)", p[p.is_spy_eem])):
        for (fr, tt), n in g.groupby(["family_rotation", "tail_type"]).size().items():
            fam_rows.append({"scope": scope, "family_rotation": fr, "tail_type": tt, "n": int(n),
                             "share": n / len(g)})
    fam = pd.DataFrame(fam_rows).sort_values(["scope", "n"], ascending=[True, False])
    fam.to_csv(res / "m6_m5diag_family_summary.csv", index=False, float_format="%.4g")
    tt_all = p.tail_type.value_counts(normalize=True)
    note("share of pair copulas with tail dependence in some corner (all trees)",
         f"{1 - tt_all.get('none (independence)', 0) - tt_all.get('none (Frank, symmetric, no tail dependence)', 0):.1%}",
         "Gumbel/Clayton (any rotation)")
    note("share of Gumbel (any rotation) among all pair copulas", f"{(p.family == 'gumbel').mean():.1%}", "")

    # ---- 3. Where does the 99 % score difference come from? ----------------------
    dec_rows = []
    for other in ("tcop", "gcop"):
        dv = sc[f"vcop_{LAB}"] - sc[f"{other}_{LAB}"]
        hv = loss > fc[f"vcop_var_{LAB}"]
        ho = loss > fc[f"{other}_var_{LAB}"]
        cats = {"no exceedance by either model": ~hv & ~ho, "both models exceeded": hv & ho,
                "only the vine exceeded": hv & ~ho, "only the other model exceeded": ~hv & ho}
        for name, m in cats.items():
            dec_rows.append({"comparison": f"vine - {'t' if other == 'tcop' else 'Gaussian'} copula",
                             "day_type": name, "n_days": int(m.sum()),
                             "contribution_to_mean_diff_x1e4": dv[m].sum() / len(dv) * 1e4,
                             "mean_VaR_diff_on_these_days": (fc.loc[m, f"vcop_var_{LAB}"]
                                                             - fc.loc[m, f"{other}_var_{LAB}"]).mean()})
        dec_rows.append({"comparison": f"vine - {'t' if other == 'tcop' else 'Gaussian'} copula",
                         "day_type": "TOTAL", "n_days": len(dv),
                         "contribution_to_mean_diff_x1e4": dv.mean() * 1e4,
                         "mean_VaR_diff_on_these_days": (fc[f"vcop_var_{LAB}"] - fc[f"{other}_var_{LAB}"]).mean()})
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(res / "m6_m5diag_exceedance_decomposition.csv", index=False, float_format="%.6g")
    for other, nm in (("tcop", "t"), ("gcop", "Gaussian")):
        note(f"vine 99 % VaR higher than {nm} copula VaR",
             f"{(fc[f'vcop_var_{LAB}'] > fc[f'{other}_var_{LAB}']).mean():.1%} of days; mean diff "
             f"{(fc[f'vcop_var_{LAB}'] - fc[f'{other}_var_{LAB}']).mean() * 100:+.3f} pp",
             "a higher VaR costs pinball loss on the ~99 % of days without an exceedance")

    # ---- 4. By year / crises -------------------------------------------------------
    yr = pd.DataFrame({
        "n_days": loss.groupby(loss.index.year).size(),
        "vine_minus_t_x1e4": (sc[f"vcop_{LAB}"] - sc[f"tcop_{LAB}"]).groupby(loss.index.year).mean() * 1e4,
        "vine_minus_gaussian_x1e4": (sc[f"vcop_{LAB}"] - sc[f"gcop_{LAB}"]).groupby(loss.index.year).mean() * 1e4,
        **{f"{m}_exceedances": (loss > fc[f"{m}_var_{LAB}"]).groupby(loss.index.year).sum()
           for m in ("gcop", "tcop", "vcop")},
        "max_loss": loss.groupby(loss.index.year).max()})
    yr.index.name = "year"
    yr.to_csv(res / "m6_m5diag_by_year.csv", float_format="%.6g")
    note("years in which vine has lower 99 % pinball than t copula",
         f"{int((yr.vine_minus_t_x1e4 < 0).sum())} of {len(yr)}", "")
    note("years in which vine has lower 99 % pinball than Gaussian copula",
         f"{int((yr.vine_minus_gaussian_x1e4 < 0).sum())} of {len(yr)}", "")
    stress = pd.read_csv(res / "m5_stress_period_performance_oos.csv")
    s99 = stress[stress.level == 0.99].pivot(index="segment", columns="model", values="mean_pinball_x1e4")
    for seg in s99.index:
        note(f"99 % pinball x1e4, {seg}: vine - t | vine - Gaussian",
             f"{s99.at[seg, 'Archimedean vine copula'] - s99.at[seg, 'Student-t copula']:+.3f} | "
             f"{s99.at[seg, 'Archimedean vine copula'] - s99.at[seg, 'Gaussian copula']:+.3f}",
             "from m5_stress_period_performance_oos.csv")

    # ---- 5. Tail asymmetry and the vine-vs-t VaR gap per window ---------------------
    se = p[p.is_spy_eem].set_index("window")
    ta = vd[["window", "fit_date", "vcop_var_99"]].merge(
        cd[["window", "rho_spy_eem", "nu"]], on="window")
    ta["spy_eem_family"] = se.reindex(ta.window).family_rotation.to_numpy()
    ta["spy_eem_lambda_L_vine"] = se.reindex(ta.window).lambda_LL.to_numpy()
    ta["spy_eem_lambda_U_vine"] = se.reindex(ta.window).lambda_UU.to_numpy()
    ta["spy_eem_lambda_t"] = t_tail_dependence(ta.rho_spy_eem, ta.nu)
    first = fc.groupby("fit_date").first()
    ta = ta.merge(first[["tcop_var_99", "gcop_var_99"]], left_on="fit_date", right_index=True)
    ta["vine_minus_t_VaR99"] = ta.vcop_var_99 - ta.tcop_var_99
    ta["vine_minus_gaussian_VaR99"] = ta.vcop_var_99 - ta.gcop_var_99
    month_diff = (sc[f"vcop_{LAB}"] - sc[f"tcop_{LAB}"]).groupby(fc["fit_date"]).mean() * 1e4
    ta["month_vine_minus_t_pinball_x1e4"] = month_diff.reindex(ta.fit_date).to_numpy()
    ta.to_csv(res / "m6_m5diag_tail_asymmetry.csv", index=False, float_format="%.6g")
    lower = ta.spy_eem_family == "gumbel 180°"
    note("windows with lower-tail (Gumbel 180) SPY-EEM pair copula",
         f"{int(lower.sum())} of {len(ta)}", "")
    note("mean vine - t VaR99 (pp): SPY-EEM lower-tail windows | other windows",
         f"{ta.loc[lower, 'vine_minus_t_VaR99'].mean() * 100:+.3f} | "
         f"{ta.loc[~lower, 'vine_minus_t_VaR99'].mean() * 100:+.3f}", "descriptive, 4 'other' windows only")
    note("corr(vine lambda_L SPY-EEM - t lambda SPY-EEM, vine - t VaR99) across windows",
         f"{np.corrcoef(ta.spy_eem_lambda_L_vine - ta.spy_eem_lambda_t, ta.vine_minus_t_VaR99)[0, 1]:.2f}",
         "association only")
    note("median SPY-EEM lower-tail dependence: vine lambda_L | t-copula lambda",
         f"{ta.spy_eem_lambda_L_vine.median():.2f} | {ta.spy_eem_lambda_t.median():.2f}", "")

    # ---- 6. Crash days: losses above all three copula VaRs ---------------------------
    prices, _, _ = load_prices()
    rets = simple_returns(prices)
    w = weight_vector(config.TICKERS)
    x, idx = rets.to_numpy(), rets.index
    pos = {d_: i for i, d_ in enumerate(idx)}
    vars_ = fc[[f"{m}_var_{LAB}" for m in ("gcop", "tcop", "vcop")]]
    above_all = loss > vars_.max(axis=1)
    rows = []
    for d_ in fc.index[above_all]:
        s = pos[fc.at[d_, "fit_date"]]
        win = x[s - n_win: s]
        ceiling = float(w @ np.maximum(-win.min(axis=0), 0))  # comonotone worst case, clamped marginals
        rows.append({"date": d_.date(), "realised_loss": loss[d_],
                     **{f"{m}_VaR99": fc.at[d_, f"{m}_var_{LAB}"] for m in ("gcop", "tcop", "vcop")},
                     "max_copula_VaR99": vars_.loc[d_].max(),
                     "spread_across_copulas": vars_.loc[d_].max() - vars_.loc[d_].min(),
                     "shortfall_vs_max_copula_VaR": loss[d_] - vars_.loc[d_].max(),
                     "max_window_portfolio_loss": float((-(win @ w)).max()),
                     "simulation_loss_ceiling": ceiling,
                     "loss_above_ceiling": loss[d_] > ceiling,
                     "ewma_vol_over_window_vol": m4.at[d_, "scale"] if d_ in m4.index else np.nan})
    crash = pd.DataFrame(rows)
    crash.to_csv(res / "m6_m5diag_crash_days.csv", index=False, float_format="%.6g")
    note("days with loss above ALL three copula 99 % VaRs", f"{len(crash)} of {len(fc)}", "")
    note("on those days: mean spread between copula VaRs | mean shortfall below the loss (pp)",
         f"{crash.spread_across_copulas.mean() * 100:.3f} | {crash.shortfall_vs_max_copula_VaR.mean() * 100:.3f}",
         "the dependence model moves VaR far less than the miss")
    note("on those days: mean EWMA vol / window vol (Milestone 4 scaling factor)",
         f"{crash.ewma_vol_over_window_vol.mean():.2f} (median {crash.ewma_vol_over_window_vol.median():.2f})",
         "> 1: recent volatility above the 1,250-day window average")
    note("all days: mean |vine - t| VaR99 vs mean |EWMA scaled - unscaled| t VaR99 (pp)",
         f"{(fc.vcop_var_99 - fc.tcop_var_99).abs().mean() * 100:.3f} vs "
         f"{(m4.tcop_var_99 - fc.tcop_var_99.reindex(m4.index)).abs().mean() * 100:.3f}",
         "size of the dependence-model effect vs the volatility-overlay effect on VaR")
    note("days where the realised loss exceeds the simulation ceiling (comonotone worst case of clamped marginals)",
         f"{int(crash.loss_above_ceiling.sum())}",
         "no copula model could have produced such a loss; any such day is above all VaRs, "
         "so checking the crash days is exhaustive")
    m4sum = pd.read_csv(res / "m4_before_after_summary.csv")
    for mdl in ("Gaussian copula", "Student-t copula"):
        r = m4sum[(m4sum.model == mdl) & (m4sum.level == 0.99)].iloc[0]
        note(f"Milestone 4: {mdl} 99 % pinball x1e4 without | with EWMA overlay",
             f"{r.mean_pinball_x1e4_M3:.3f} | {r.mean_pinball_x1e4_EWMA:.3f}", "change from a volatility overlay")

    out = pd.DataFrame(obs)
    out.to_csv(res / "m6_m5diag_observations.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(out[["observation", "value"]].to_string(index=False))
    print(dec.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(fam[fam.scope.isin(["all trees", "SPY-EEM edge (tree 1)"])].to_string(index=False))
    print(crash.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
