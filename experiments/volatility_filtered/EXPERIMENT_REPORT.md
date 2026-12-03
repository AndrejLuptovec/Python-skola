# EXPERIMENT 1: Volatility-filtered risk forecasting

> **Exploratory research.**
>
> * **Branch:** `experiment/volatility-filtered-risk`, created from `main` at
>   `cb8cd47` (Milestone 6). `main` is untouched and nothing here is merged.
> * **Scope:** these results are not part of the academic project.
> * **Main project files:** `PROJECT_SPEC.md`, the README, and all Milestone 1–6
>   code, results and figures are unchanged. A SHA-256 manifest checks this
>   (`results/preserved_main_outputs_manifest.json`).

**Question.** Can filtering asset-level volatility improve extreme portfolio
loss forecasts more than changing the dependence model?

**Short answer.**

* **Filtering versus the original models.**
  * Filtering each ETF's volatility with EWMA (λ = 0.94) lowered the 99 %
    pinball loss by about **21–23 %** against the original HS and
    Student-t copula.
  * The dependence-model choices tested in Milestones 3 and 5 changed it by
    less than **1 %**.
  * The improvement comes almost entirely from crisis days. Its bootstrap
    p-values at 99 % are 0.06–0.07, against 0.01 at 95 %.
* **Filtering versus the existing overlay.**
  * Asset-level filtering is only **about 3 % better** than the much simpler
    portfolio-level EWMA overlay from Milestone 4.
  * That difference is not statistically significant (p = 0.18–0.24).
* **Dependence model after filtering.** It no longer matters: FHS, the
  filtered Gaussian copula and the filtered t-copula are within 0.7 % of each
  other.

---

## 1. Models tested

All models use the same setup:

* **Portfolio:** SPY 40 / EEM 20 / TLT 20 / GLD 20.
* **Data:** the same pinned file, SHA-256 `8c671f64…`.
* **Forecasts:** the same 3,780 out-of-sample days (2010-12-21 …
  2025-12-31), one day ahead, at 95 % and 99 %.
* **Fitting:** the same 1,250-return windows and the same monthly refit days.
* **Simulation:** the same window seeds, 200,000 scenarios for the copulas,
  and the same VaR/ES estimator.

The original forecasts are **read from the saved main-project files** and are
not recomputed. Their exceedance counts are checked against Milestone 3.

| key | model | status |
|---|---|---|
| hs | Historical simulation | original (M1/M3) |
| tcop | Student-t copula | original (M3) |
| tcop_ewma | Student-t copula + portfolio-level EWMA overlay | original (M4) |
| **fhs** | **Filtered historical simulation** | **new** |
| **ftcop** | **Filtered Student-t copula** | **new** |
| fgcop | Filtered Gaussian copula | new, supplementary |
| gauss, gcop, hs_ewma, gcop_ewma, vcop | Gaussian param., Gaussian copula, overlays, vine | original, reference |

## 2. How the volatility filtering works

Code: `filtering.py`. Fixed settings: `settings.py`. Every setting was fixed
before any out-of-sample result was computed.

1. **Volatility (daily, per ETF).** RiskMetrics EWMA with zero mean:
   σ²ᵢ,ₜ = 0.94 σ²ᵢ,ₜ₋₁ + 0.06 r²ᵢ,ₜ₋₁.
   * σᵢ,ₜ uses only returns **before** day t. The return of day t never
     enters its own volatility.
   * Tests show that σₜ is unchanged when rₜ or any later return is altered.
2. **Warm-up (initialisation without look-ahead).**
   * The pinned file has prices from **2004-01-02** (GLD from 2004-11-18).
   * These pre-2006 rows (504 returns for SPY/EEM/TLT, 282 for GLD) are used
     **only** to start the recursion. The initial value is the zero-mean
     variance of each ETF's first 25 returns, all strictly earlier.
   * On the first calibration return (2006-01-04) the initial value carries a
     weight of 1.3·10⁻¹³ for SPY/EEM/TLT and 1.2·10⁻⁷ for GLD.
   * All 1,250 calibration returns and all 3,780 forecast dates are therefore
     kept (`results/data_warmup_audit.json`).
3. **Standardisation.** zᵢ,ₜ = rᵢ,ₜ / σᵢ,ₜ. The dates stay aligned across the
   ETFs: a residual vector is one trading day.
4. **Residual distribution or dependence (monthly, same refit days).**
   * **FHS:** the 1,250 date-aligned residual vectors of the window, with no
     resampling, so FHS is deterministic.
   * **Filtered copulas:** `src.copula.CopulaModel` is reused unchanged. It
     fits empirical marginals of the residuals, R from Kendall τ and ν by
     profile likelihood, then simulates 200,000 residual scenarios with the
     Milestone 3 window seed.
5. **Risk (daily).** The scenario loss for day t is
   L = −Σᵢ wᵢ σᵢ,ₜ zᵢ, where σᵢ,ₜ is known at the close of t−1. VaR and ES
   come from `src.risk.historical_var_es`.

**Difference from Milestone 4.** The M4 overlay scales the *portfolio* VaR by
one factor: EWMA volatility of the portfolio divided by the window's sample
standard deviation. The copula is still fitted on raw returns. Here each ETF
is filtered separately, so the *relative* volatilities of the assets change
the portfolio mix of risk, and the marginals and copula are fitted on
residuals.

**Feasibility (in-sample, `run_feasibility.py`).**

* **Residual standard deviation:** between 1.0 and 1.1.
* **Excess kurtosis falls.** Median over the fixed windows:

  | ETF | raw returns | residuals |
  |---|---:|---:|
  | SPY | 6.5 | 3.4 |
  | EEM | 3.3 | 1.1 |
  | GLD | 3.8 | 2.1 |
  | TLT | 1.0 | 0.7 |

* **Volatility clustering is mostly removed.** The lag-1 autocorrelation of
  squared returns falls from 0.12–0.20 to 0.01–0.08. The Ljung–Box test still
  rejects for SPY (p = 0.002) and EEM (p = 0.04).
* **The filtered t-copula has a higher ν:** a median of 7.5, against 5.1 for
  the original. Part of the apparent tail dependence was volatility
  clustering.
* **Fit quality.** All 181 ν fits converged, with no bound warnings.
* **Monte Carlo error:** CV of the 99 % VaR is below 1.1 %.

## 3. Accuracy against the original models (OUT-OF-SAMPLE, 3,780 days)

**Coverage and pinball loss** (`results/backtest_summary_oos.csv`,
`results/pinball_mean_oos.csv`). Expected exceedances: 189 at 95 % and 37.8
at 99 %.

| model | exc. 95 % | Kupiec p | Chr. p | exc. 99 % | Kupiec p | Chr. p | pinball 95 % ×10⁻⁴ | **pinball 99 % ×10⁻⁴** | mean VaR99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HS (original) | 172 | 0.20 | <0.001 | 35 | 0.64 | <0.001 | 8.459 | 2.938 | 2.04 % |
| t copula (original) | 160 | 0.03 | <0.001 | 27 | 0.06 | <0.001 | 8.468 | 2.989 | 2.20 % |
| t copula + M4 overlay | 238 | <0.001 | 0.12 | 39 | 0.85 | <0.001 | **7.698** | 2.375 | 1.80 % |
| **FHS (new)** | 194 | 0.71 | 0.20 | 44 | 0.32 | <0.001 | 7.725 | 2.317 | 1.78 % |
| **Filtered t copula (new)** | 190 | 0.94 | 0.26 | 37 | 0.90 | 0.005 | 7.715 | **2.300** | 1.84 % |
| Filtered Gaussian copula (suppl.) | 186 | 0.82 | 0.21 | 39 | 0.85 | 0.007 | 7.717 | 2.299 | 1.80 % |
| HS + M4 overlay (ref.) | 253 | <0.001 | 0.03 | 56 | 0.005 | 0.001 | 7.744 | 2.403 | 1.67 % |
| Gaussian copula (ref.) | 157 | 0.01 | <0.001 | 29 | 0.13 | <0.001 | 8.487 | 2.962 | 2.15 % |
| Vine copula (ref., M5) | 161 | 0.03 | <0.001 | 30 | 0.19 | <0.001 | 8.495 | 2.997 | 2.18 % |

**Paired pinball differences** (`results/pinball_comparisons_oos.csv`).
Moving-block bootstrap with block 20 and 2,000 resamples, the same as
Milestone 3. The table shows A − B; a negative value favours A.

| question | 99 %: relative, 95 % CI ×10⁻⁴, p | 95 %: relative, p |
|---|---|---|
| **Filtering:** FHS − HS | **−21.1 %**, [−1.51, −0.07], p = 0.074 | −8.7 %, p = 0.010 |
| **Filtering:** filtered t − t copula | **−23.0 %**, [−1.59, −0.15], p = 0.059 | −8.9 %, p = 0.013 |
| M4 overlay: t + overlay − t copula (reference) | −20.5 %, [−1.43, −0.11], p = 0.057 | −9.1 %, p = 0.005 |
| **Asset- vs portfolio-level:** filtered t − (t + overlay) | **−3.2 %**, [−0.23, +0.03], p = 0.24 | +0.2 %, p = 0.81 |
| Asset- vs portfolio-level: FHS − (HS + overlay) | −3.6 %, [−0.23, +0.02], p = 0.18 | −0.3 %, p = 0.78 |
| FHS − (t + overlay) | −2.5 %, [−0.16, +0.03], p = 0.22 | +0.3 %, p = 0.65 |
| **Dependence after filtering:** filtered t − FHS | −0.7 %, p = 0.63 | −0.1 %, p = 0.69 |
| Dependence after filtering: filtered Gaussian − filtered t | −0.07 %, p = 0.82 | +0.03 %, p = 0.51 |
| *Dependence, unfiltered:* t − Gaussian copula (M3) | +0.9 %, p = 0.002 | −0.2 %, p = 0.009 |
| *Dependence, unfiltered:* vine − t copula (M5) | +0.3 %, p = 0.48 | +0.3 %, p < 0.001 |

**Why the CI and the p-value disagree at 99 %.** For the filtering rows the
percentile CI excludes zero, but the centred bootstrap p-value is 0.06–0.07.
The gain is concentrated on a handful of COVID days, so the bootstrap
distribution is very skewed: blocks without those days show almost no gain.
Both numbers are reported, and the evidence at 99 % should be read as
**suggestive but not conclusive**. At 95 % the gain is smaller but more even,
with p of about 0.01.

**Monte Carlo seed** (`results/seed_sensitivity_oos.csv`). The filtered copulas
were re-run with the alternative base seed. FHS has no Monte Carlo error.

* Filtered-t exceedances go from 37 to 36 and its 99 % pinball loss from
  2.300 to 2.304.
* The filtered-t − t difference is −0.689 vs −0.685 (p = 0.059 vs 0.060).
* No conclusion changes.

## 4. Concrete forecasts vs reality, March 2020

Source: `results/march_2020_daily_forecasts.csv`. Every VaR used only data up
to the previous trading day. ✗ marks a loss above the VaR.

| date | data up to | HS | t copula | t + M4 overlay | **FHS** | **filtered t** | filtered Gauss. | **realised loss** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2020-02-28 | 02-27 | 1.40 % | 1.55 % | 2.28 % | 2.62 % | 2.83 % | 2.81 % | 0.52 % |
| 2020-03-09 | 03-06 | 1.50 % ✗ | 1.59 % ✗ | 2.76 % ✗ | 3.18 % ✗ | 3.68 % ✗ | 3.65 % ✗ | **3.91 %** |
| 2020-03-12 | 03-11 | 1.50 % ✗ | 1.59 % ✗ | 4.66 % ✗ | 4.90 % ✗ | 5.53 % ✗ | 5.52 % ✗ | **6.50 %** |
| 2020-03-16 | 03-13 | 1.50 % ✗ | 1.59 % ✗ | 6.88 % | 6.99 % | 7.65 % | 7.66 % | **5.81 %** |
| 2020-03-18 | 03-17 | 1.50 % ✗ | 1.59 % ✗ | 7.84 % | 8.16 % | 9.04 % | 9.03 % | **5.28 %** |

* **The original models do not react within the month.** Their VaR is fixed
  until the next refit, about 1.5–1.6 % for the whole of March, and every
  large loss exceeds it.
* **The filtered models react the next day.**
  * They were already about 1 pp higher than the original models on
    28 February.
  * They still missed 9 and 12 March: the first big shocks, when volatility
    had not caught up yet.
  * From 16 March they covered the losses.
* **The filtered t reacts slightly faster than the M4 overlay.** It was
  higher on every date shown, for example 5.5 % vs 4.7 % on 12 March. It
  still missed that day.
* **COVID crash period** (2020-02-19 … 2020-03-23, 24 days):

  | | HS | t | t + overlay | FHS | filtered t |
  |---|---:|---:|---:|---:|---:|
  | 99 % exceedances | 8 | 8 | 5 | 4 | 3 |
  | 99 % pinball ×10⁻⁴ | 79.0 | 75.2 | 19.4 | 14.0 | **9.2** |

**Largest daily improvements and deteriorations**
(`results/largest_daily_score_changes.csv`).

* **Filtered t vs t copula, largest improvements:** 16, 12 and 18 March 2020.
  The pinball loss improves by 360–420 ×10⁻⁴ on each of these single days.
* **Filtered t vs t copula, largest deteriorations:**
  * 2013-04-15, the gold crash: GLD fell 8.8 % and the loss was 3.0 %. The
    filtered VaR was 1.35 %, because volatility had been calm, while the
    original VaR was 3.4 %, still carrying 2008–2011 data.
  * 2013-06-20 (taper tantrum): loss 3.3 %, filtered VaR 1.8 % against an
    original VaR of 3.4 %.
* **The trade-off.** Filtering is faster after volatility rises but more
  exposed to a sudden shock out of a calm period. The filtered VaR is below
  the original t-copula VaR on 74 % of days.
* **Filtered t vs t + overlay.** The largest gains are 9 and 12 March 2020
  and 24 February 2020. The largest losses are 2013-06-20, 2018-02-05 and
  2022-09-13. No single day moves the score by more than about 90 ×10⁻⁴,
  far less than in the comparison with the original models.

## 5. Did risk modelling during crises improve?

**Mostly yes, in the sense of faster reaction.** In most of the listed stress
periods the filtered models' 99 % pinball loss is clearly below the original
models', and the same holds for all listed stress periods pooled. The
exception is the 2011 US-downgrade period, where the filtered models were
worse (see below).

| period | t copula | filtered t |
|---|---:|---:|
| all listed stress periods | 9.54 | 3.86 |
| COVID crash | 75.2 | 9.2 |
| 2022 rate shock | 3.13 | 2.83 |

**But not for the first day of a shock.**

* In the 2011 US-downgrade period the filtered models were *worse*: 5.30
  against 3.28 for the t-copula, with 2 exceedances against 0. The original
  window still contained the 2008 crisis, so its VaR was high anyway.
* The first large shocks of a new regime (9 and 12 March 2020, April 2013)
  are still missed.

**Outside the listed stress periods** the filtered t-copula has a slightly
lower pinball loss (2.18 vs 2.48) but more exceedances (30 vs 16). It holds
less capital in calm periods.

## 6. Clustering of exceedances

Source: `results/exceedance_clustering_oos.csv`. The table is for the 99 %
VaR.

| model | exceedances | Christoffersen p | max in any 20 days | max in one month | months with ≥ 2 |
|---|---:|---:|---:|---:|---:|
| HS | 35 | <0.001 | 8 | 6 | 6 |
| t copula | 27 | <0.001 | 8 | 6 | 5 |
| t + M4 overlay | 39 | <0.001 | 5 | 3 | 8 |
| FHS | 44 | <0.001 | 4 | 3 | 9 |
| **filtered t** | 37 | **0.005** | **3** | **2** | 6 |

**At 99 % clustering is clearly mitigated but not removed.**

* The largest burst falls from 8 exceedances in 20 days to 3.
* Christoffersen's test still rejects independence for the filtered t-copula
  (p = 0.005), although far less strongly.

**At 95 %** independence is no longer rejected for the filtered models
(p = 0.20–0.26), against p < 0.001 for the original models. Coverage is also
correct: 190 exceedances against 189 expected, Kupiec p = 0.94.

## 7. What can and cannot be concluded

**Supported by the results.**

1. **Volatility dynamics matter much more than the dependence model.**
   * Filtering changes the 99 % score by about 20 %. Dependence choices
     change it by less than 1 %, before and after filtering.
   * This holds for unfiltered dependence models (Gaussian vs t vs vine) and
     for filtered ones (FHS vs Gaussian vs t copula).
2. **Asset-level filtering is not clearly better than the existing
   portfolio-level overlay from Milestone 4.**
   * It is better by about 3 % at 99 % (p ≈ 0.2) and equal at 95 %.
   * It gives better coverage at 95 %: 190 exceedances against 238.
   * It shows less clustering at 99 %.
3. **The filtered models fix the most visible failure of the original
   models**, the flat VaR during March 2020, but not the first day of a
   sudden shock.

**Not supported.**

* That filtering is "significantly better" at 99 % at the 5 % level: p is
  0.06–0.07.
* That it is better in every crisis: 2011 was worse.
* That the result carries over to other λ values, portfolios or horizons.
  None of these were tested.

## 8. Limitations and open questions

* **This is exploratory and post hoc.** The experiment was motivated by the
  known Milestone 4 result. The settings were fixed in advance, but this is
  not a confirmatory test. Many comparisons were run and the p-values are not
  adjusted for multiplicity.
* **λ = 0.94 was fixed and not optimised.** Sensitivity to λ (for example
  0.97, or a value estimated in-window) is an open question and must not be
  tuned on the test period.
* **Model limitations.**
  * Zero-mean EWMA is a crude volatility model and leaves some residual
    clustering in SPY and EEM. GARCH, EVT and DCC were deliberately not used.
  * FHS has only 1,250 scenarios, so its 99 % quantile rests on about 12
    tail residuals.
  * The residual marginals are still clamped to the window extremes.
* **Timing.** The residual distribution and copula are refitted monthly, while
  the volatility is updated daily. A daily refit was not tested.
* **Data.** The warm-up uses pre-2006 rows from the same pinned file. GLD has
  a shorter warm-up (282 returns), but its initial-value weight is still
  negligible (10⁻⁷).
* **Scope.** These results are not part of the academic project, and
  `PROJECT_SPEC.md` is unchanged.

## 9. Files and reproduction

```bash
python -m experiments.volatility_filtered.run_feasibility   # ~30 s, in-sample checks
python -m experiments.volatility_filtered.run_backtest      # ~4 min incl. seed re-run
python -m pytest tests experiments/volatility_filtered/tests   # 112 tests (101 main + 11 experiment)
```

| file | content |
|---|---|
| `settings.py`, `filtering.py`, `run_*.py`, `plots_vf.py` | code (reuses `src/` without modifying it) |
| `results/data_warmup_audit.json` | pre-2006 warm-up data, initial-value weights |
| `results/feasibility_*.csv/json` | residual diagnostics, first-window VaR/ES, MC stability |
| `results/all_model_forecasts_oos.csv` | all 11 models' daily VaR/ES, EWMA σ per ETF, realised loss |
| `results/backtest_summary_oos.csv`, `exceedance_clustering_oos.csv` | coverage tests, clustering |
| `results/pinball_*_oos.csv` | daily scores, means, paired bootstrap comparisons |
| `results/stress_period_performance_oos.csv` | stress periods |
| `results/march_2020_daily_forecasts.csv`, `largest_daily_score_changes.csv` | concrete days |
| `results/seed_sensitivity_oos.csv`, `metadata.json` | seed check, run metadata |
| `results/preserved_main_outputs_manifest.json` | SHA-256 of all main-project outputs (tested) |
| `figures/fig_vf_var99_original_vs_filtered.png` | Realised losses vs original and filtered 99 % VaR |
