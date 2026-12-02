# Milestone 5 hand-off for the scientific audit

This note is for the analyst who will audit Milestone 5 and then write the
final academic paper (maximum 15 pages). It summarises what was done, where
everything is, and what still needs a decision. Full details, tables and
limitations are in [`README.md`](README.md), section
"Milestone 5: Archimedean vine copula (exploratory extension)".

**State of the repository.**

* Milestone 5 code and results are on `main`, in commits `1c7ac95` (vine
  module, feasibility check, tests) and `4fe9c6a` (out-of-sample backtest,
  results, figures, README).
* **The academic document has not been edited.** That task belongs to the
  audit step.

## 1. Why Milestone 5 exists

The professor approved the topic and suggested considering vine copulas
built from Archimedean pair copulas. The reason given was that a single
Student-t copula may not capture the different kinds of dependence between
the assets. The professor also said the original version would be acceptable
if vines proved too difficult. Vines turned out to be feasible, so they were
implemented and tested.

**Research framing.** The goal was to *test objectively* whether the vine
forecasts extreme losses better, not to show that it does.

* The vine comparison is labelled an **exploratory extension**.
* The pre-registered primary result is still the Milestone 3 comparison
  (Student-t vs Gaussian copula, 99 % VaR pinball loss).

## 2. What was done

1. **Kept everything from Milestones 1–4 unchanged.** That covers the code
   paths, forecasts and result files. The new run reads the saved Milestone 3
   forecasts, checks them against Milestone 1, and reproduces the Milestone 3
   exceedance counts and pinball means exactly. `git diff` shows no change to
   any earlier result file.
2. **Implemented the vine** in `src/vine.py` with `pyvinecopulib` 1.0.1.
   * **Families:** Independence, Clayton, Gumbel and Frank. Clayton and Gumbel
     may be rotated by 0°, 90°, 180° or 270°. Frank handles negative
     dependence with a negative parameter.
   * **Selection and estimation:** Dißmann structure selection (maximum
     spanning trees on |Kendall's τ|), **BIC** to choose each pair's family,
     and MLE for the parameters.
   * **Same inputs as the other copulas:** the same empirical marginals,
     pseudo-observations, windows, weights, VaR/ES estimator and seeds.
   * **Common random numbers:** the vine is driven by Φ of the same normals
     that drive the Gaussian and t copula.
   * **Fixed in advance:** every choice is in `src/config.py` (`VINE_*`).
     Nothing was tuned on out-of-sample results, and no other vine variant
     was tried.
3. **Feasibility first** (`python -m src.run_milestone5_feasibility`,
   in-sample).
   * **Windows:** the first calibration window, plus windows
     0/36/72/108/144/180, which were fixed by rule beforehand.
   * **Scenarios:** 100,000 per window.
   * **Checks:** VaR/ES of the vine vs the Gaussian and t copula, MC stability
     (20 × 100k), convergence over N, uniform margins, Kendall τ match,
     determinism, and runtime.
   * **Outcome:** all checks passed, so the full run went ahead with 200,000
     scenarios. No reduction was needed.
4. **Full out-of-sample walk-forward** (`python -m src.run_milestone5`).
   * **Protocol:** the same as Milestone 3. That means 181 monthly refits,
     1,250 strictly earlier returns per fit, 3,780 one-day-ahead forecasts
     from 2010-12-21 to 2025-12-31, and 95 %/99 % VaR.
   * **Seed check:** the run was repeated with a second base seed.
5. **Evaluated all five models.**
   * **Tests and scores:** exceedances, Kupiec, Christoffersen, pinball loss,
     and mean/max VaR and ES.
   * **Vine comparisons:** a 20-day moving-block bootstrap with 2,000
     resamples for vine vs Gaussian copula and vine vs t copula.
   * **Further breakdowns:** stress periods, and concrete daily forecasts for
     12 and 16 March 2020, three other stress days and four calm days. All
     dates were fixed before the run.
6. **Added 19 automated tests** (`tests/test_vine.py`). The full suite has
   **86 tests, and all pass**.

## 3. Main results (OUT-OF-SAMPLE, 3,780 days)

| model | 99 % exceedances (exp. 37.8) | Kupiec p | Christoffersen p | pinball 99 % ×10⁻⁴ | pinball 95 % ×10⁻⁴ |
|---|---:|---:|---:|---:|---:|
| Gaussian parametric | 52 | 0.028 | <0.001 | 2.912 | 8.564 |
| Historical simulation | 35 | 0.643 | <0.001 | 2.938 | 8.459 |
| Gaussian copula | 29 | 0.134 | <0.001 | 2.962 | 8.487 |
| Student-t copula | 27 | 0.063 | <0.001 | 2.989 | 8.468 |
| **Archimedean vine** | 30 | 0.186 | <0.001 | 2.997 | 8.495 |

**Exploratory extension: 99 % pinball loss, vine minus the other model.**

| comparison | difference ×10⁻⁴ | 95 % CI | relative | p |
|---|---:|---|---:|---:|
| vine − Gaussian copula | +0.035 | [+0.021, +0.049] | +1.2 % | <0.001 |
| vine − Student-t copula | +0.008 | [−0.012, +0.031] | +0.3 % | 0.48 |

**Conclusion.** The vine does **not** forecast extreme losses more accurately.

* It is slightly worse than the Gaussian copula and statistically level with
  the t-copula.
* The result does not change with a different Monte Carlo seed.
* The differences are economically tiny next to the common failure of all
  models in crashes.

**Key illustration.** Each forecast below was made with data up to
2020-02-28.

| date | Gaussian copula 99 % VaR | t copula | vine | realised loss |
|---|---:|---:|---:|---:|
| 12 Mar 2020 | 1.57 % | 1.59 % | 1.56 % | **6.50 %** |
| 16 Mar 2020 | 1.57 % | 1.59 % | 1.56 % | **5.81 %** |

**What the vine selected.**

* Of 1,086 pair copulas: Gumbel 835, Independence 138, Clayton 60, Frank 53.
* **SPY–EEM:** survival Gumbel (180°), i.e. joint crashes, in 177 of 181
  windows. The median λ_L is 0.62.
* **SPY–TLT:** Gumbel 270° in all 154 windows where this pair is in tree 1.
  This is flight to quality: SPY falls while TLT rises.
* **GLD:** weak links, often Independence or Frank.

## 4. Where to find things

| What | File |
|---|---|
| Five-model daily forecasts and realised losses | `results/m5_all_model_forecasts_oos.csv` |
| Coverage tests, all models | `results/m5_backtest_summary_oos.csv` |
| Pinball means / bootstrap comparisons | `results/m5_pinball_mean_oos.csv`, `results/m5_pinball_comparisons_oos.csv` |
| Mean / max VaR and ES | `results/m5_risk_level_summary.csv` |
| Concrete daily forecasts (table for the paper) | `results/m5_daily_forecast_examples.csv` |
| Stress periods | `results/m5_stress_period_performance_oos.csv` |
| Selected families, rotations, parameters per window | `results/m5_vine_pair_copulas_all_windows.csv` |
| Family / structure frequencies, tree-1 pair summary | `results/m5_vine_family_frequencies.csv`, `results/m5_vine_structure_frequencies.csv`, `results/m5_vine_tree1_pair_summary.csv` |
| Fit diagnostics per window (log-lik, BIC, warnings, runtime) | `results/m5_vine_window_diagnostics.csv` |
| Seed sensitivity | `results/m5_seed_sensitivity_oos.csv` |
| Feasibility (first window, MC stability, checks, timing) | `results/m5_feasibility_*.csv`, `results/m5_feasibility_metadata.json` |
| Run metadata (settings, warnings, runtimes) | `results/m5_metadata.json` |
| **Main figure for the paper** | `figures/fig10_m5_var99_forecasts_vs_losses.png` |
| Vine families and SPY/EEM tail dependence over time | `figures/fig11_m5_vine_families_tail_dependence.png` |
| Code | `src/vine.py`, `src/run_milestone5_feasibility.py`, `src/run_milestone5.py`, `tests/test_vine.py` |

## 5. Points the audit should look at

1. **The 11 `mle_below_itau` flags (2015-03 … 2016-05).** The sequential MLE
   vine has a log-likelihood 0.02–0.19 below the same vine fitted by
   Kendall-τ inversion. Our reading is that this is expected from sequential
   estimation and is not a convergence failure. The estimates were kept, as
   fixed in advance. Please confirm.
2. **The SPY/EEM tail flip.** In 4 windows (refits 2018-11, 2019-02, 2019-03
   and 2020-06), BIC chose unrotated Gumbel, so the modelled crash dependence
   is zero for that month. This is a genuine weakness of one-parameter
   Archimedean families and should be mentioned in the paper.
3. **In-window fit.** In every window the vine's log-likelihood is below the
   t-copula's (median −59), even though the vine has more parameters.
   Restricting the pair copulas to Archimedean families costs fit, and this
   is relevant to the professor's suggestion.
4. **Post-hoc status.** The vine was added after the Milestone 3 results were
   known. Its specification was fixed before it was run, but it must be
   reported as exploratory, not as a confirmatory test.
5. **Limitations carried over from Milestones 2–4.** Returns are unfiltered,
   the marginals are clamped to the window extremes, and the bootstrap treats
   forecasts as fixed. The full list is in the README.

## 6. Reproduce

```bash
pip install -r requirements.txt          # now includes pyvinecopulib==1.0.1
python -m src.fetch_data
python -m src.run_milestone5_feasibility # ~20 s
python -m src.run_milestone5             # ~4 min (needs results/m3_all_model_forecasts_oos.csv)
python -m pytest                         # 86 tests
```

Results were produced with Python 3.13.15 on Windows 11. The runs are
deterministic for the fixed seeds. Only the measured runtimes in the JSON
metadata will differ.

## 7. Not done (out of scope, as instructed)

* No new volatility models, EVT or other extensions.
* No edits to the academic document.
* Work stops after Milestone 5 until the audit is complete.
