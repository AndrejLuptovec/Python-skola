# When Diversification Fails

*Do tail-dependent models forecast extreme portfolio losses more reliably?*
Course project for **Applied Quantitative Finance in Python**. The research
specification is in [`PROJECT_SPEC.md`](PROJECT_SPEC.md) (v1.0, unchanged).

**Status.**

* Milestone 1 (data audit, exploratory analysis, Gaussian and HS baselines)
  passed scientific review.
* Milestone 2 (controlled Gaussian vs Student-t copula implementation) passed
  scientific review.
* Milestone 3 (full out-of-sample comparison of four models) passed scientific
  review. **Its result is the primary finding.**
* Milestone 4 adds a common EWMA volatility overlay as a secondary robustness
  check.
* **Milestone 5 is complete.** Following the professor's suggestion, it adds
  an Archimedean vine copula (Clayton, Gumbel, Frank and Independence pair
  copulas, selected by BIC with `pyvinecopulib`) as an **exploratory
  extension**. It is waiting for scientific review. The final report has not
  been drafted yet. A summary for the auditor is in
  [`MILESTONE5_HANDOFF.md`](MILESTONE5_HANDOFF.md).
* **Milestone 6 is complete.** It is a robustness check that repeats the
  five-model comparison on a pre-specified six-asset portfolio (adding IWM and
  LQD), plus a descriptive diagnosis of why the vine did not win. The
  four-asset portfolio stays the main experiment. See the section
  "Milestone 6" below. It is waiting for scientific review.

---

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.fetch_data        # downloads the pinned CSV and verifies its SHA-256
python -m src.run_milestone1    # Milestone 1 tables/figures (deterministic)
python -m src.run_milestone2    # Milestone 2 copula fit on the first window (~10 s)
python -m src.run_milestone3    # Milestone 3 out-of-sample backtest, 4 models (~4 min)
python -m src.run_milestone4    # Milestone 4 EWMA overlay robustness check (~10 s)
python -m src.run_milestone5_feasibility  # Milestone 5 vine feasibility on fixed windows (~20 s)
python -m src.run_milestone5    # Milestone 5 vine out-of-sample backtest + seed re-run (~4 min)
python -m src.run_milestone6_feasibility  # Milestone 6 six-asset feasibility on fixed windows (~30 s)
python -m src.run_milestone6    # Milestone 6 six-asset out-of-sample backtest + seed re-run (~10 min)
python -m src.run_milestone6_vine_diagnostics  # Milestone 6 diagnosis of the Milestone 5 vine (~5 s)
python -m pytest                # 101 tests: data, formulas, no-leakage, copulas, scoring, EWMA, vine, six assets
```

Run all commands from the repository root. `run_milestone1` has no random
component. `run_milestone2`, `run_milestone3` and both Milestone 5 scripts use the fixed seeds in
`src/config.py`, so their outputs are bit-for-bit reproducible. The only
exception is the measured runtimes stored in the JSON metadata.
The analysis notebook `notebooks/01_milestone1_eda_baselines.py` uses the
"percent" cell format. It opens as a notebook in VS Code or PyCharm, and it
also runs as a plain script.

## Data

| Item | Value |
|---|---|
| Source | third-party mirror of adjusted Yahoo Finance closes, [`manisahni/marketdata`](https://github.com/manisahni/marketdata) |
| Pinned version | commit `4621dfc553a5fa52a2e7d6093072f292f0ec47fa` (2026-11-17) |
| File SHA-256 | `8c671f6422042beee1bb4f2dd1aa380cb7f96b7529b482275fc37e53d826f67d` |
| Retrieved | 2026-11-21 |
| Used | SPY, EEM, TLT, GLD adjusted closes, 2006-01-03 to 2025-12-31 |

* **Why the commit is pinned.** The upstream file is refreshed weekly. Adjusted
  closes are back-adjusted after every dividend, so the moving `main` URL from
  the spec will change historical prices over time. `src/config.py` therefore
  fixes one commit and its checksum. A different file fails loudly.
* **Not committed.** The CSV is vendor-derived, and the source repository has
  no licence file. Following spec §3, the raw data is git-ignored and
  downloaded by `src.fetch_data`. If `raw.githubusercontent.com` is blocked,
  use the `git clone` route documented in `src/fetch_data.py`.
* **Validation** (`src/data.py`). The loader checks for required columns,
  unique and sorted dates, the exact period, numeric finite positive prices,
  no missing values, no weekend dates and finite returns. Any violation raises
  `DataQualityError`. Nothing is filled or interpolated.

### Audit result (`results/data_audit.json`)

* 5,031 price dates and 5,030 daily returns (2006-01-04 to 2025-12-31). Both
  counts **match the spec exactly**.
* 0 missing prices, 0 non-positive prices, 0 duplicate dates, 0 non-finite
  returns. The longest calendar gap is 5 days (the market closures on 2007-01-02 for the Ford national day of mourning and in October 2012 for Hurricane Sandy).
* Independent spot checks (`tests/test_data.py`):
  * The SPY worst day is 2020-03-16 at −10.94 %.
  * Labor Day 2011 is absent from the calendar.
  * The GLD close on 2025-12-31 is 396.31. Its 2025 return is +63.68 %, which
    matches the SSGA fact sheet's market-value YTD figure. GLD pays no
    dividends, so here the adjusted close equals the traded close.
* No discrepancy against the spec was found.

## Methods implemented (Milestone 1)

* **Returns.** Simple returns `r_t = P_t/P_{t-1} − 1`. The portfolio return is
  `r_p = Σ w_i r_i` with weights 40/20/20/20, which means daily rebalancing.
  Transaction costs are ignored. The loss is `L = −r_p`, so positive means a
  loss.
* **Gaussian parametric VaR/ES.** The model uses the sample mean vector and
  sample covariance (ddof = 1) over the calibration window.
  `VaR_α = −μ_p + σ_p z_α` and `ES_α = −μ_p + σ_p φ(z_α)/(1−α)`.
* **Historical simulation.** VaR is the α-quantile of the portfolio losses in
  the window, using numpy's linear interpolation (type 7), fixed in advance.
  ES is the mean of the window losses that are at or above VaR.
* **Walk-forward protocol (spec §5).**
  * Each fit uses 1,250 returns strictly before the refit day.
  * Refits happen on the first evaluation day (2010-12-21) and then on the
    first trading day of each month, 181 fits in total. Parameters stay frozen
    between refits.
  * There are 3,780 one-day-ahead forecasts, from 2010-12-21 to 2025-12-31.
* **Evaluation.**
  * An exceedance is `L_t > VaR_t`.
  * Coverage is tested with Kupiec POF (unconditional coverage), Christoffersen
    first-order independence and their sum (conditional coverage, χ²(2)).
  * ES is compared with the realised loss on exceedance days. This comparison
    is **descriptive only**, not a formal ES backtest.
* **No-leakage safeguards.**
  * Every forecast row stores `window_end`. `assert_no_leakage` runs on every
    call and requires `window_end < forecast date`.
  * A perturbation test sets all returns from day *t* onward to −50 %. The
    forecast for day *t* must stay bit-for-bit identical.
  * A further test checks that forecasts and realised losses are aligned on the
    same date.

## Results (Milestone 1)

**All of these numbers are reproduced by `python -m src.run_milestone1`.**
Sections A and B are *in-sample descriptions* of 2006–2025. Only section C is
out-of-sample.

### A. Fat tails, in-sample (`results/descriptive_stats.csv`, `fig1`)

| | mean | std | skew | excess kurt. | 1 % quantile | 5 % quantile |
|---|---:|---:|---:|---:|---:|---:|
| SPY | 0.048 % | 1.22 % | −0.00 | 15.0 | −3.57 % | −1.80 % |
| EEM | 0.035 % | 1.76 % | 0.55 | 18.3 | −4.87 % | −2.45 % |
| TLT | 0.016 % | 0.94 % | 0.08 | 3.4 | −2.33 % | −1.50 % |
| GLD | 0.046 % | 1.13 % | −0.21 | 5.9 | −3.07 % | −1.78 % |
| Portfolio | 0.039 % | 0.83 % | 0.28 | 14.3 | −2.28 % | −1.21 % |

Here, positive skewness of *returns* means a fatter upside tail of returns.

Portfolio loss quantiles, fitted normal vs empirical:

| level | normal | empirical | empirical / normal |
|---|---:|---:|---:|
| 95 % | 1.33 % | 1.21 % | 0.91 |
| 99 % | **1.90 %** | **2.28 %** | 1.20 |
| 99.5 % | 2.10 % | 3.03 % | 1.44 |
| 99.9 % | 2.53 % | 5.01 % | 1.98 |

* This reproduces the spec's motivating numbers, 1.90 % vs 2.28 %.
* The normal model *overstates* the loss at 95 % and *understates* it further
  out in the tail. This is the typical pattern of a peaked, heavy-tailed
  distribution.

### B. SPY/EEM joint downside, in-sample (`results/spy_eem_joint_lower_tail.csv`, `fig2`)

Each series is thresholded at its own empirical quantile, which removes the
marginal fat tails. The benchmark is a Gaussian copula with the same rank
correlation (Spearman 0.75 → ρ = 0.76).

| q | joint tail days | expected under Gaussian copula | ratio | P(SPY tail \| EEM tail) |
|---|---:|---:|---:|---:|
| 1 % | 35 | 16.7 | 2.10 | 0.69 vs 0.33 |
| 2.5 % | 75 | 49.7 | 1.51 | 0.60 vs 0.40 |
| 5 % | 151 | 114.2 | 1.32 | 0.60 vs 0.45 |
| 10 % | 310 | 264.2 | 1.17 | 0.62 vs 0.53 |

The excess over the Gaussian benchmark grows further into the tail. This is
descriptive evidence **consistent with** lower-tail dependence. It is not a
test: there are no confidence intervals yet, and the observations are serially
dependent (crash days cluster).

### C. Walk-forward baselines, out-of-sample (`results/backtest_summary.csv`, `fig4`)

There are 3,780 forecasts. Expected exceedances are 189 at 95 % and 37.8 at
99 %.

| model | level | exceedances | rate | Kupiec p | Christoffersen ind. p | mean ES on exc. days | mean realised loss on exc. days |
|---|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 95 % | 146 | 3.86 % | 0.001 | <0.001 | 1.39 % | 1.68 % |
| Gaussian | 99 % | 52 | 1.38 % | 0.028 | <0.001 | 1.73 % | 2.32 % |
| Hist. sim. | 95 % | 172 | 4.55 % | 0.198 | <0.001 | 1.63 % | 1.59 % |
| Hist. sim. | 99 % | 35 | 0.93 % | 0.643 | <0.001 | 2.46 % | 2.61 % |

* **Gaussian VaR.** Too conservative at 95 % and too aggressive at 99 %. Both
  rejections are at 5 %, which is consistent with section A.
* **Historical simulation.** Its exceedance *rate* is not rejected at either
  level.
* **All four forecasts fail the independence test.** Exceedances cluster in
  2018, 2020 and 2022 (`results/exceedances_by_year.csv`). In 2020 the 99 %
  Gaussian VaR was exceeded 17 times against an expected 2.5. A static
  five-year window cannot react to changing volatility. This is the spec's
  anticipated weakness, and it will affect the copula models in the same way.

## Milestone 2: controlled copula comparison (`src/copula.py`)

The two models share **everything except the dependence structure**: the same
calibration window, the same marginals, the same latent correlation matrix R,
the same weights, the same random numbers and the same VaR/ES estimator.

| Component | Specification |
|---|---|
| Pseudo-observations | `u = rank/(n+1)` per asset; ties get the average rank (the first window has 1–8 tied values per asset, almost all zero returns) |
| Inverse empirical CDF | linear interpolation through `(k/(n+1), x_(k))`, `k = 1..n`. It is exact at every observed return. **Boundary rule:** values are clamped to `[x_(1), x_(n)]` outside `[1/(n+1), n/(n+1)]`, with no extrapolation. The share of clamped draws is reported (expected 2/(n+1) = 0.16 % per asset). |
| Latent correlation | `R_ij = sin(π/2 · τ_ij)` from Kendall's τ-b. This holds for every elliptical copula, so the **same R** is used for both models. If the smallest eigenvalue is below 1e-8, R is replaced by the Higham (2002) nearest correlation matrix with an eigenvalue floor, and the correction is reported. |
| Student-t ν | Maximum pseudo-likelihood of the t-copula density over ν with R fixed (two-step estimator; Mashal & Zeevi 2002, Demarta & McNeil 2005). Bounded Brent search on ν ∈ [2, 100] with `xatol` = 1e-6. The result is cross-checked against a 60-point log-spaced profile grid. Status is `converged`, `at_lower_bound`, `at_upper_bound` or `failed`. **A failed fit gives ν = NaN, and simulation from it is refused.** |
| Simulation | `Z = ε·chol(R)ᵀ`, where ε are standard normals from the seed. Gaussian: `U = Φ(Z)`. Student-t: `U = t_ν(Z/√(W/ν))` with `W ~ χ²_ν` drawn after Z, so both models use **common random numbers**. Then `X = F̂⁻¹(U)`, `L = −Xw`, and VaR/ES use the same estimator as historical simulation. |
| Monte Carlo | 200,000 scenarios per model, seed 20261121. Stability is checked with 20 independent replications × 100,000 scenarios and with convergence over N = 25k…400k. |

### First calibration window (2006-01-04 … 2010-12-20, n = 1,250), in-sample methodology check

This window is exactly the one behind the first Milestone 1 forecast. **These
are not out-of-sample results**, and they do not show that either model
forecasts better.

**Parameters** (`results/m2_initial_window_parameters.json`)

* **Latent R.** SPY–EEM 0.866, SPY–TLT −0.364, SPY–GLD 0.137, EEM–TLT −0.340,
  EEM–GLD 0.270, TLT–GLD 0.042. The smallest eigenvalue is 0.124, so **no PD
  correction was needed**.
* **Student-t ν = 4.29.**
  * Status `converged`, 18 function evaluations.
  * The best grid point is 4.43, which agrees with the optimum.
  * The value is well inside the bounds [2, 100].
* **Pseudo-log-likelihood** (same R): Gaussian 1047.3, Student-t 1183.9
  (Δ = 136.5). This is in-sample only. Gaussian is the ν → ∞ boundary, so no
  χ² p-value is claimed.
* **Implied tail dependence λ** (t-copula): SPY–EEM 0.56, EEM–GLD 0.14,
  SPY–GLD 0.10, TLT–GLD 0.08, SPY–TLT 0.02. The Gaussian copula has λ = 0 for
  every pair.

**One-day portfolio VaR/ES** (`results/m2_initial_window_risk.csv`).
Copula values are from 200,000 scenarios. The MC standard error comes from the
replications, scaled to N = 200,000.

| model | VaR 95 % | ES 95 % | VaR 99 % | ES 99 % |
|---|---:|---:|---:|---:|
| Gaussian copula | 1.739 % (±0.006) | 2.721 % (±0.014) | 3.328 % (±0.024) | 4.477 % (±0.038) |
| Student-t copula | 1.725 % (±0.008) | 2.775 % (±0.017) | 3.423 % (±0.024) | 4.661 % (±0.044) |
| *Gaussian parametric (M1)* | 1.854 % | 2.336 % | 2.640 % | 3.031 % |
| *Historical simulation (M1)* | 1.657 % | 2.614 % | 3.257 % | 4.360 % |

* **Student-t minus Gaussian, 20 replications with common random numbers.**
  * At 99 %, VaR is higher by +0.073 pp (SD 0.034, range +0.025 to +0.131) and
    ES by +0.175 pp (SD 0.070). The difference is positive in all 20
    replications.
  * At 95 %, the VaR difference is −0.013 pp (SD 0.014), which is not
    distinguishable from zero.
* **Interpretation in this window.** Holding the marginals fixed, the stronger
  tail dependence of the t-copula raises the 99 % risk only modestly, by about
  2–4 %. The far larger gap is between the Gaussian *marginals* (M1 parametric,
  2.64 %) and the empirical marginals (≈ 3.3 %). Whether the t-copula's extra
  tail risk improves *forecasts* is the question for Milestone 3.
* **Monte Carlo accuracy.** The relative MC error of the 99 % VaR is about
  0.7 % at N = 200,000. Point estimates move by less than 0.1 pp between
  N = 100k and N = 400k (`results/m2_mc_convergence.csv`).
* **Runtime.**
  * Fitting the marginals, τ, R and ν takes 0.22 s (the ν optimisation
    including the grid check takes 0.22 s).
  * Simulating 200,000 scenarios takes 0.11 s (Gaussian) and 0.33 s (t).
  * The estimated total for 181 monthly refits is about 2 minutes.

Figure `fig5_copula_initial_window_joint_tail.png` has three panels:

* **A.** SPY/EEM conditional co-crash probability: window vs both copulas.
* **B.** Simulated portfolio-loss tails.
* **C.** The ν profile likelihood.

### Validation (`tests/test_copula.py`, 20 tests)

The synthetic data is generated with scipy's own samplers, not with the code
under test. The tests cover:

* **Pseudo-observations.** They equal `k/(n+1)` exactly, they are uniform (KS
  test), and ties get average ranks.
* **Inverse ECDF.** It returns every data point exactly, interpolates between
  order statistics, clamps at the boundaries and is monotone.
* **Kendall → R.** It recovers a known R for Gaussian and t data and is
  invariant to monotone transforms of the marginals.
* **PD correction.**
  * It reproduces Higham's (2002) published example.
  * It repairs a non-PD matrix and leaves a PD matrix unchanged.
  * The correction is reported.
* **Copula log-densities.** They match scipy's multivariate normal and t
  densities, and the t density tends to the Gaussian as ν grows.
* **ν estimation.**
  * It recovers ν ≈ 4 from t data.
  * On Gaussian data it returns a large ν or the upper bound.
  * A forced optimiser failure is reported as `failed` with ν = NaN, and t
    simulation is refused.
* **Tail dependence.** λ(ρ = 0.5, ν = 4) = 0.25, as in McNeil, Frey &
  Embrechts (2015), Table 7.1.
* **Simulation.**
  * It is deterministic for a given seed, and the common random numbers keep
    the Gaussian and t signs aligned.
  * Margins are uniform and Kendall's τ matches its target.
  * Joint-tail frequency decreases monotonically in ν and converges to the
    Gaussian copula.
  * A finite-ν t-copula has a clearly heavier joint tail.
  * Simulated marginals of both models reproduce the window's marginals.
  * Portfolio VaR with ν = 10⁵ equals the Gaussian copula value.

### Open methodological issues for review (Milestone 2)

1. **Unfiltered returns.** The copula is fitted to raw, volatility-clustered
   returns. Common volatility regimes alone produce apparent tail dependence
   in the unconditional copula, so ν = 4.3 measures "tail dependence +
   volatility mixing". This matters for interpreting H2. The spec's EWMA/GARCH
   extension is still excluded.
2. **One ν for all pairs, and symmetric tails.** The t-copula implies positive
   tail dependence even for negatively correlated pairs (SPY–TLT λ = 0.02).
   Its upper and lower tails are equally dependent, so lower-tail asymmetry
   cannot be captured.
3. **Boundary policy for Milestone 3.** If ν reaches the upper bound in a later
   window, it is currently kept at 100 with status `at_upper_bound`, which
   makes the model practically Gaussian. This rule should be agreed before the
   rolling run. Failed fits will be listed, not filled in.
4. **Clamped marginals.** Simulated asset returns cannot exceed the worst or
   best day in the window. Both models share this cap, so the comparison stays
   fair, but absolute ES is bounded by the window's extremes, as in historical
   simulation.
5. **Two-step estimation.** R comes from Kendall's τ and ν from a profile
   likelihood with R fixed. This is not a joint maximum-likelihood fit, and
   there are no standard errors for ν yet.

## Milestone 3: out-of-sample comparison of four models

> **Every number in this section is OUT-OF-SAMPLE.** These are one-day-ahead
> forecasts from 2010-12-21 to 2025-12-31 (3,780 days, 181 monthly refits).
> Each forecast uses only the 1,250 returns strictly before its refit day.

### Protocol (fixed before the run)

* **Same inputs for every model.** All four models use the same forecast
  dates, refit days, calibration windows, weights and realised-loss series.
  The run checks this mechanically. The Milestone 1 forecasts are recomputed
  and must match `results/var_forecasts_gaussian_hs.csv`.
* **Copula refits.** Both copulas are refitted with the Milestone 2 method
  (identical empirical marginals and identical Kendall-τ correlation matrix R)
  and simulate 200,000 scenarios per model. VaR/ES stays fixed until the next
  refit.
* **Seeds.** Window k uses seed `SeedSequence([20261121, k])`, which is
  deterministic and distinct across windows. Within a window, the Gaussian and
  t copulas share the seed (common random numbers).
* **Fit policy.**
  * A failed ν fit stops the run (`CopulaFitError`).
  * A bound solution is kept and triggers a warning.
  * No values are substituted and no dates are dropped.
* **Primary comparison.**
  * The score is the 99 % VaR **pinball (quantile) loss**
    `S = (1{L ≤ VaR} − α)(VaR − L)`. Lower is better.
  * The test statistic is the paired mean difference, Student-t copula minus
    Gaussian copula.
  * Uncertainty comes from a moving-block bootstrap (non-circular, block
    length 20, 2,000 resamples, seed 20261122).
  * 95 % VaR is the secondary comparison. All other comparisons are
    exploratory and are not corrected for multiplicity.
* **Coverage tests.** Kupiec, Christoffersen independence and conditional
  coverage for all four models. ES is compared descriptively only.

### Copula fits across the 181 windows (`results/m3_copula_window_diagnostics.csv`, `fig8`)

* **Student-t ν.** All 181 fits have status `converged`. There are 0 bound
  solutions, 0 failures and 0 warnings.
  * ν ranges from 3.23 to 9.60, with a median of 5.07.
* **Correlation matrix.** No positive-definiteness correction was needed. The
  smallest raw eigenvalue across all windows is 0.106.
* **Clamped draws.** The share of simulated values clamped to the window
  extremes is at most 0.19 % per asset (expected 0.16 %).
* **Runtime.**
  * Fitting takes 0.19 s per window on average (0.27 s at most).
  * Simulating 200,000 scenarios takes about 0.11 s (Gaussian) and 0.33 s (t).
  * The full 181-window run takes about 2 minutes.
* **ν follows volatile episodes.** ν drops when the COVID-19 crash enters the
  window (2020) and jumps when it leaves (2025, ν ≈ 9.6). The estimated tail
  dependence is therefore driven largely by which crises the window contains.

### Coverage (`results/m3_backtest_summary_oos.csv`)

There are 3,780 forecasts. Expected exceedances are 189.0 at 95 % and 37.8 at
99 %.

| model | level | exceedances | rate | Kupiec p | Christoffersen ind. p | cond. coverage p | mean ES on exc. days | mean loss on exc. days |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian parametric | 95 % | 146 | 3.86 % | 0.001 | <0.001 | <0.001 | 1.39 % | 1.68 % |
| Historical simulation | 95 % | 172 | 4.55 % | 0.198 | <0.001 | <0.001 | 1.63 % | 1.59 % |
| Gaussian copula | 95 % | 157 | 4.15 % | 0.014 | <0.001 | <0.001 | 1.65 % | 1.65 % |
| Student-t copula | 95 % | 160 | 4.23 % | 0.026 | <0.001 | <0.001 | 1.67 % | 1.64 % |
| Gaussian parametric | 99 % | 52 | 1.38 % | 0.028 | <0.001 | <0.001 | 1.73 % | 2.32 % |
| Historical simulation | 99 % | 35 | 0.93 % | 0.643 | <0.001 | <0.001 | 2.46 % | 2.61 % |
| Gaussian copula | 99 % | 29 | 0.77 % | 0.134 | <0.001 | <0.001 | 2.33 % | 2.73 % |
| Student-t copula | 99 % | 27 | 0.71 % | 0.063 | <0.001 | <0.001 | 2.38 % | 2.78 % |

* **All eight model-level combinations fail the independence test.**
  Exceedances cluster in 2018, 2020 and 2022
  (`results/m3_exceedances_by_year_oos.csv`).
* **Both copulas are conservative at 99 %.** They have fewer exceedances than
  nominal, but Kupiec does not reject at 5 %.
* **On 99 % exceedance days, realised losses exceed the predicted ES for both
  copulas,** by a ratio of about 1.17.

### Pinball loss: primary and secondary comparisons (`results/m3_pinball_comparisons_oos.csv`)

Mean pinball loss ×10⁻⁴ (`results/m3_pinball_mean_oos.csv`):

| level | Gaussian parametric | Historical simulation | Gaussian copula | Student-t copula |
|---|---:|---:|---:|---:|
| 99 % | 2.912 | 2.938 | 2.962 | 2.989 |
| 95 % | 8.564 | 8.459 | 8.487 | 8.468 |

| role | level | comparison | mean diff ×10⁻⁴ | 95 % block-bootstrap CI | relative | p |
|---|---|---|---:|---|---:|---:|
| **primary** | 99 % | Student-t − Gaussian copula | **+0.027** | [+0.011, +0.040] | +0.92 % | 0.002 |
| secondary | 95 % | Student-t − Gaussian copula | −0.018 | [−0.031, −0.004] | −0.22 % | 0.009 |
| exploratory | 99 % | Student-t copula − historical simulation | +0.051 | [−0.017, +0.109] | +1.75 % | 0.105 |
| exploratory | 99 % | Student-t copula − Gaussian parametric | +0.077 | [−0.125, +0.233] | +2.66 % | 0.413 |
| exploratory | 95 % | Student-t copula − Gaussian parametric | −0.096 | [−0.162, −0.019] | −1.12 % | 0.011 |

* **Primary result.** The 99 % VaR pinball loss of the Student-t copula is
  *higher*, i.e. worse, than that of the Gaussian copula. The difference is
  small (+0.9 %), and its bootstrap interval excludes zero. The out-of-sample
  evidence therefore does **not** support the claim that the Student-t copula
  forecasts 99 % VaR better.
* **Why.** The t-copula's 99 % VaR is higher on 98.9 % of days, by 0.05 pp on
  average. This removes only 2 exceedances (27 vs 29). The extra buffer is
  therefore paid for on almost every calm day. The cumulative score difference
  in `fig7` rises steadily on calm days and drops only on large-loss days
  (February 2018, March 2020, April 2025).
* **Secondary result.** At 95 % the ranking reverses: the t-copula VaR is
  *lower* on 99.4 % of days, and its score is slightly better (−0.2 %).
* **Practical size.** Both effects are far smaller than the differences
  between periods.

### Stress periods (`results/m3_stress_period_performance_oos.csv`)

* **Coverage of stress periods.** The Global Financial Crisis lies entirely in
  the first calibration window, so it is not part of the out-of-sample
  evaluation. The 2011, COVID-19 and 2022 periods are covered.
* **COVID-19 (24 days).** All four models have 8 exceedances of 99 % VaR,
  against an expected 0.24.
* **All listed stress periods together.** The Student-t copula scores slightly
  better than the Gaussian copula (9.54 vs 9.61 ×10⁻⁴).
* **Outside the stress periods.** It scores slightly worse (2.48 vs 2.45).

### Monte Carlo seed sensitivity (`results/m3_seed_sensitivity_oos.csv`)

The full copula walk-forward was re-run with base seed 21261121. ν is
identical, because the fit does not depend on the seed.

* The primary difference is +0.026 ×10⁻⁴ (CI [+0.006, +0.042]).
* The secondary difference is −0.020 ×10⁻⁴.

Both conclusions are unchanged. The bootstrap treats forecasts as fixed and
does not include Monte Carlo error. This check shows that the Monte Carlo
error does not drive the result.

### Open points for scientific review (Milestone 3)

1. **Volatility clustering dominates.** Every model fails the independence
   test, and all models fail together in COVID-19. The dependence structure
   cannot fix a static, unconditional volatility level. An EWMA/GARCH filter
   is the natural robustness extension but has not been started.
2. **The effect size is tiny relative to the score variance between periods.**
   The primary difference is statistically clear (the comparison is paired
   with common random numbers) but economically small. The interpretation
   should weigh both.
3. **Pinball loss evaluates only the VaR quantile.** ES is compared
   descriptively. A joint VaR/ES score (e.g. FZ0, Fissler & Ziegel 2016) would
   be the formal extension.
4. **Exploratory comparisons** are not corrected for multiple testing.

## Milestone 4: common EWMA volatility overlay (robustness check, secondary)

> **This is a secondary, OUT-OF-SAMPLE sensitivity analysis.** It does not
> replace the Milestone 3 result, which remains the primary finding. Milestones
> 1–3 (code, forecasts and results) are unchanged. `run_milestone4` reads the
> saved Milestone 3 forecasts and verifies them against Milestone 1.

### Method (`src/ewma.py`, all choices fixed in advance)

**What this is.** A simple, **zero-conditional-mean, portfolio-level
volatility-scaling approximation**. It is not an asset-level GARCH filter, and
the copulas are not refitted. Calibration windows, marginals, R and ν are
exactly those of Milestone 3.

* **EWMA volatility.**
  `σ²_t = 0.94·σ²_{t−1} + 0.06·r²_{p,t−1}`, where r_p is the fixed-weight
  portfolio return.
  * σ_t uses only returns before day t.
  * λ = 0.94 was fixed by the review request and was **not tuned**.
* **Initialisation.** σ² at 2007-01-03 (return position 250) is the zero-mean
  variance of the first 250 returns (2006-01-04 … 2007-01-02). The first
  forecast follows 1,000 recursions later, where the initial value carries
  weight 0.94¹⁰⁰⁰ ≈ 10⁻²⁷.
* **Scaling.** `k_t = σ_EWMA,t / sd(1,250 calibration portfolio returns)`,
  using the sample sd with ddof = 1.
  * Then `VaR*_t = k_t·VaR_t` and `ES*_t = k_t·ES_t`.
  * The **same** k_t is applied to all four models.
* **Distribution of k_t.** The median is 0.76 and the range is 0.27
  (2013-03-26) to 5.39 (2020-03-25). k_t < 1 on 77 % of days, because the
  calibration windows contain past crises.
* **Evaluation.** All four models are evaluated on the same 3,780 dates and
  losses with the same tests, pinball loss and block bootstrap (20-day blocks,
  2,000 resamples) as Milestone 3.

### Before/after (`results/m4_before_after_summary.csv`)

Columns show the original forecast → the EWMA-adjusted forecast.

| model | level | exceedances (exp.) | Kupiec p | Christoffersen ind. p | mean pinball ×10⁻⁴ |
|---|---|---|---|---|---|
| Gaussian parametric | 95 % | 146 → 201 (189) | 0.001 → 0.375 | <0.001 → 0.058 | 8.56 → 7.68 |
| Historical simulation | 95 % | 172 → 253 (189) | 0.198 → <0.001 | <0.001 → 0.027 | 8.46 → 7.74 |
| Gaussian copula | 95 % | 157 → 229 (189) | 0.014 → 0.004 | <0.001 → 0.098 | 8.49 → 7.69 |
| Student-t copula | 95 % | 160 → 238 (189) | 0.026 → <0.001 | <0.001 → 0.115 | 8.47 → 7.70 |
| Gaussian parametric | 99 % | 52 → 83 (37.8) | 0.028 → <0.001 | <0.001 → 0.002 | 2.91 → 2.55 |
| Historical simulation | 99 % | 35 → 56 (37.8) | 0.643 → 0.005 | <0.001 → 0.001 | 2.94 → 2.40 |
| Gaussian copula | 99 % | 29 → 43 (37.8) | 0.134 → 0.406 | <0.001 → <0.001 | 2.96 → 2.37 |
| Student-t copula | 99 % | 27 → 39 (37.8) | 0.063 → 0.845 | <0.001 → <0.001 | 2.99 → 2.38 |

* **Pinball loss improves for every model at both levels.** The gain is about
  8–10 % at 95 % and 12–21 % at 99 %. At 95 % the bootstrap intervals of the
  improvement exclude zero for all models (`results/m4_pinball_comparisons.csv`).
* **The forecasts react faster** (`fig9`). In the COVID-19 crash (24 days),
  99 % exceedances fall from 8 to 5 for historical simulation and both copulas.
* **Clustering is reduced but not removed.** At 95 % the independence test is
  no longer rejected at 5 % for three models. At 99 % it is still rejected for
  all four.
* **Unconditional coverage moves in both directions.** Because k_t < 1 on most
  calm days, exceedance counts rise. HS and Gaussian parametric become too
  aggressive (Kupiec rejects at 99 %). The two copulas move close to nominal at
  99 % (43 and 39 vs 37.8).

### Student-t vs Gaussian copula with the overlay (secondary)

| analysis | level | t − Gaussian, mean ×10⁻⁴ | 95 % CI | p |
|---|---|---:|---|---:|
| **Milestone 3, no overlay (primary)** | 99 % | +0.027 | [+0.011, +0.040] | 0.002 |
| EWMA overlay | 99 % | +0.002 | [−0.014, +0.015] | 0.80 |
| Milestone 3, no overlay | 95 % | −0.018 | [−0.031, −0.004] | 0.009 |
| EWMA overlay | 95 % | +0.009 | [−0.001, +0.020] | 0.11 |

* **With the overlay, the two copulas are statistically indistinguishable at
  both levels.** The small Milestone 3 disadvantage of the t-copula at 99 %
  does not persist.
* **No advantage for the t-copula appears either.** The primary result stays
  as it is: the out-of-sample evidence does not support H2.

### Limitations of this check

1. **The copulas are still fitted to unfiltered returns.** The common overlay
   rescales the *output* forecasts only. Volatility clustering is still present
   in the calibration data, so marginals, R and ν are unchanged.
2. **It cannot identify structural tail dependence.** It does not separate
   genuine joint tail dependence from volatility mixing. Only refitting the
   copulas to devolatilised (e.g. asset-level GARCH) residuals could do that,
   and that was not done.
3. **It is a zero-conditional-mean approximation.** The whole VaR, including
   any mean component, is multiplied by k_t. One portfolio-level scale is
   imposed on all assets.
4. **There is a level mismatch.** EWMA is zero-mean, while the window sd is
   mean-adjusted (ddof = 1), as specified. The effect is negligible but
   present.
5. **This was one predetermined λ and one filter**, with no search over
   alternatives. The results should not be read as an optimised volatility
   model.

**Anomalies noted.**

* In the 2011 period, 99 % exceedances *rise* from 0 to 2 for the copulas and
  HS. k_t was about 0.5 just before the shock and lagged behind it.
* For a few per-model 99 % improvements, the percentile CI excludes zero while
  the centred-bootstrap p-value is 0.06–0.10. The two statistics are built
  differently, and the score differences are strongly skewed (a few crash days
  dominate). Both are reported, and neither is used as a primary test.

## Milestone 5: Archimedean vine copula (exploratory extension)

> **Why this exists.** The professor approved the topic and suggested looking
> at vine copulas built from Archimedean pair copulas, because a single
> Student-t copula may not capture the different kinds of dependence between
> the assets. **Every comparison in this section is an EXPLORATORY EXTENSION.**
> The pre-registered primary result is still the Milestone 3 comparison
> (Student-t vs Gaussian copula). Milestones 1–4 (code, forecasts, results) are
> unchanged. `run_milestone5` reads the saved Milestone 3 forecasts and checks
> them against Milestone 1 before adding the vine.

### Model (`src/vine.py`, all choices fixed in `src/config.py` before the run)

The vine changes **only the dependence structure**. The calibration windows,
pseudo-observations `u = rank/(n+1)`, empirical marginals with the same
clamping rule, weights, VaR/ES estimator, refit days and window seeds are the
ones from Milestones 2–3. A test checks that the vine and the Gaussian/t
copulas use bit-identical marginals and pseudo-observations.

| Component | Specification |
|---|---|
| Library | `pyvinecopulib` 1.0.1 (C++ vinecopulib), R-vine, 3 trees, no truncation |
| Pair-copula families | Independence, Clayton, Gumbel, Frank |
| Rotations | Clayton and Gumbel at 0°, 90°, 180°, 270°. Frank is radially symmetric and handles negative dependence with a negative parameter. |
| Structure selection | Dißmann et al. (2013): tree by tree, a maximum spanning tree on \|Kendall's τ\| (Prim, deterministic) |
| Family selection | lowest **BIC** per pair (the library's symmetry-based pre-selection is kept and uses window data only) |
| Parameters | maximum likelihood per pair, sequential (tree 1 first, then trees 2–3 on h-function transforms) |
| Simulation | inverse Rosenblatt transform of independent uniforms `W = Φ(ε)`, where `ε` are **exactly the normals that drive the Gaussian and t copula** in the same window (common random numbers). The library's own RNG is not used. |
| Scenarios | 200,000 per refit (same as Milestone 3) |
| Fit checks | A non-finite log-likelihood/AIC/BIC or a family outside the allowed set stops the run. Parameters on a bound and "MLE below Kendall-τ inversion" are flagged and reported. |

**How rotations express joint crashes.** A pair copula's tail dependence sits
in one corner of the unit square:

* **Gumbel 180° (survival Gumbel)**: lower-tail dependence. Both assets crash
  together, while joint booms are not linked. λ_L = 2 − 2^(1/θ).
* **Clayton 0°**: also lower-tail dependence, λ_L = 2^(−1/θ).
* **Gumbel 0° / Clayton 180°**: upper-tail dependence only (joint booms).
* **Gumbel or Clayton 90°/270°**: negative dependence with tail dependence in
  an off-diagonal corner, e.g. "SPY very low **while** TLT very high"
  (flight to quality).
* **Frank**: no tail dependence at all.

The t-copula forces the same λ in both tails and ties every pair to one ν.
The vine is not restricted in this way. It can give SPY/EEM a strong crash
link, SPY/TLT a flight-to-quality corner and GLD a weak or independent link.

### Step 1: feasibility (`python -m src.run_milestone5_feasibility`, IN-SAMPLE)

Environment: Python 3.13.15, Windows 11, pyvinecopulib 1.0.1 installed from a
binary wheel next to numpy 2.5.3, scipy 1.18.1 and pandas 3.0.5. There were no
conflicts, and all 67 earlier tests still pass.

**First calibration window (2006-01-04 … 2010-12-20, n = 1,250).** 100,000
scenarios, with the same seed and marginals for all three copulas
(`results/m5_feasibility_risk.csv`). MC standard errors come from 20 × 100,000
replications.

| model | VaR 95 % | ES 95 % | VaR 99 % | ES 99 % |
|---|---:|---:|---:|---:|
| Gaussian copula | 1.740 % (±0.009) | 2.738 % (±0.019) | 3.335 % (±0.034) | 4.505 % (±0.054) |
| Student-t copula | 1.739 % (±0.012) | 2.794 % (±0.024) | 3.427 % (±0.033) | 4.714 % (±0.063) |
| **Archimedean vine** | 1.751 % (±0.008) | 2.841 % (±0.020) | **3.508 %** (±0.036) | **4.817 %** (±0.052) |
| *Historical simulation (window)* | 1.657 % | 2.614 % | 3.257 % | 4.360 % |

In this window the vine gives the highest 99 % VaR and ES. Across the 20
paired replications, the 99 % VaR of the vine is higher than the Gaussian
copula's by +0.17 pp (SD 0.02) and higher than the t-copula's by +0.10 pp
(SD 0.04, positive in all 20).

**Selected vine, first window** (`results/m5_feasibility_vine_pairs.csv`):

| tree | pair | family | rotation | θ | τ | tail dependence |
|---|---|---|---:|---:|---:|---|
| 1 | EEM–SPY | Gumbel | 180° | 3.00 | 0.67 | λ_L = 0.74 (joint crash) |
| 1 | TLT–SPY | Gumbel | 270° | 1.35 | −0.26 | 0.33 in the corner TLT high / SPY low |
| 1 | GLD–EEM | Gumbel | 180° | 1.21 | 0.18 | λ_L = 0.23 |
| 2 | GLD–SPY \| EEM | Gumbel | 90° | 1.14 | −0.12 | 0.16 in the corner GLD low / SPY high |
| 2 | TLT–EEM \| SPY | Clayton | 270° | 0.11 | −0.05 | ≈ 0 |
| 3 | GLD–TLT \| SPY, EEM | Frank | 0° | 0.70 | 0.08 | none |

The model has 6 parameters. Its log-likelihood is 1119.0, against 1047.3 for
the Gaussian copula and 1183.9 for the t-copula.

**Checks** (`results/m5_feasibility_simulation_checks.csv`). All pass:

* Simulated margins are uniform (KS p ≥ 0.31).
* The simulated Kendall τ of every first-tree pair matches the fitted value
  within 0.01.
* Simulated marginal quantiles match the window quantiles.
* A refit gives an identical model (JSON).
* The same seed gives bit-identical scenarios, and a different seed gives
  different ones.
* The driver is exactly Φ of the Gaussian copula's normals.

**Joint tails on the u-scale, first window (in-sample):**

| | window | Gaussian cop. | t cop. | vine |
|---|---:|---:|---:|---:|
| P(SPY ≤ 1 %, EEM ≤ 1 %) / 1 % | 0.56 | 0.48 | 0.62 | 0.73 |
| P(SPY ≤ 5 %, EEM ≤ 5 %) / 5 % | 0.70 | 0.58 | 0.64 | 0.74 |
| P(SPY ≤ 1 %, TLT ≥ 99 %) / 1 % | 0.24 | 0.08 | 0.22 | 0.33 |

The vine matches the window better at 5 %, but it overstates the most extreme
1 % co-crash frequency.

**Runtime on the pre-specified windows 0, 36, 72, 108, 144 and 180**
(`results/m5_feasibility_timing.csv`):

* A vine fit takes 0.04–0.05 s.
* 100,000 scenarios take 0.12–0.46 s.
* The projected full walk-forward takes about 90 s, so 200,000 scenarios per
  refit are feasible and **no reduction was needed**.
* No fit had a parameter on a bound, and none raised an error.

### Step 2: out-of-sample walk-forward (`python -m src.run_milestone5`)

The protocol is identical to Milestone 3:

* the same 181 monthly refits and the same 1,250 strictly earlier returns,
* the same 3,780 one-day-ahead forecasts (2010-12-21 … 2025-12-31),
* 200,000 scenarios per refit and the same window seeds.

The run checks that the forecast dates, fit dates, windows and seeds equal
those of Milestone 3. It also checks that the Milestone 3 exceedance counts and
pinball means are reproduced exactly from the saved file.

**Vine fits across the 181 windows** (`results/m5_vine_window_diagnostics.csv`,
`results/m5_vine_pair_copulas_all_windows.csv`, `fig11`):

* **No failures and 0 parameters on a bound.** Each window has 4–6
  parameters (median 5).
* **11 windows (2015-03 … 2016-05) are flagged `mle_below_itau`.** In these
  windows the sequential MLE vine has a total log-likelihood 0.02–0.19 below
  the same vine refitted by Kendall-τ inversion. This is expected from
  *sequential* estimation, because each pair is maximised on its own rather
  than on the joint likelihood. It is not an optimiser failure, and the
  estimates were kept as fixed in advance.
* **Three structures occur.** They differ only in how GLD and TLT are
  attached:
  * 2010-12 … 2016-09 (67 windows),
  * 2016-06 … 2023-09 (87 windows),
  * 2023-10 … 2025-12 (27 windows).
* **Families over all 1,086 pair copulas:** Gumbel 835, Independence 138,
  Clayton 60, Frank 53.
* **In-window fit.** The vine's log-likelihood is *below* the t-copula's in
  every window (median −59). The Archimedean family set fits the windows worse
  than a single t-copula, even though it has more parameters.

First-tree pairs (`results/m5_vine_tree1_pair_summary.csv`):

| pair | windows in tree 1 | selected family (count) | median τ | median tail dependence |
|---|---:|---|---:|---|
| EEM–SPY | 181 | Gumbel 180° (177), Gumbel 0° (4) | 0.53 | λ_L = 0.62 |
| SPY–TLT | 154 | Gumbel 270° (154) | −0.27 | 0.34 when SPY is low **and** TLT is high |
| GLD–TLT | 114 | Gumbel 0° (64), Gumbel 180° (28), Frank (22) | 0.21 | mostly upper tail |
| EEM–GLD | 94 | Gumbel 180° (66), Gumbel 0° (15), Frank (13) | 0.17 | λ_L = 0.20 |

**SPY/EEM tail flip.** In 4 windows (refits 2018-11, 2019-02, 2019-03 and
2020-06), BIC chose the *unrotated* Gumbel for SPY/EEM. This copula has strong
upper-tail and zero lower-tail dependence, so the modelled crash link
disappears for that month (`fig11` B). A one-parameter Archimedean family has
its tail in only one corner, so a small likelihood difference can switch the
whole tail. Outside these windows, the vine's SPY/EEM λ_L (0.54–0.76) is well
above the t-copula's symmetric λ (0.18–0.63).

### Results: all five models (`results/m5_backtest_summary_oos.csv`)

> **OUT-OF-SAMPLE.** 3,780 forecasts. Expected exceedances are 189.0 at 95 %
> and 37.8 at 99 %.

| model | level | exc. | rate | Kupiec p | Christoffersen ind. p | mean pinball ×10⁻⁴ | mean VaR | max VaR | mean ES on exc. days | mean loss on exc. days |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian parametric | 99 % | 52 | 1.38 % | 0.028 | <0.001 | **2.912** | 1.76 % | 2.69 % | 1.73 % | 2.32 % |
| Historical simulation | 99 % | 35 | 0.93 % | 0.643 | <0.001 | 2.938 | 2.04 % | 3.26 % | 2.46 % | 2.61 % |
| Gaussian copula | 99 % | 29 | 0.77 % | 0.134 | <0.001 | 2.962 | 2.15 % | 3.41 % | 2.33 % | 2.73 % |
| Student-t copula | 99 % | 27 | 0.71 % | 0.063 | <0.001 | 2.989 | 2.20 % | 3.50 % | 2.38 % | 2.78 % |
| **Archimedean vine** | 99 % | 30 | 0.79 % | 0.186 | <0.001 | 2.997 | 2.18 % | 3.59 % | 2.39 % | 2.73 % |
| Gaussian parametric | 95 % | 146 | 3.86 % | 0.001 | <0.001 | 8.564 | 1.23 % | 1.89 % | 1.39 % | 1.68 % |
| Historical simulation | 95 % | 172 | 4.55 % | 0.198 | <0.001 | **8.459** | 1.14 % | 1.69 % | 1.63 % | 1.59 % |
| Gaussian copula | 95 % | 157 | 4.15 % | 0.014 | <0.001 | 8.487 | 1.18 % | 1.81 % | 1.65 % | 1.65 % |
| Student-t copula | 95 % | 160 | 4.23 % | 0.026 | <0.001 | 8.468 | 1.17 % | 1.79 % | 1.68 % | 1.64 % |
| **Archimedean vine** | 95 % | 161 | 4.26 % | 0.032 | <0.001 | 8.495 | 1.17 % | 1.82 % | 1.65 % | 1.63 % |

Mean and maximum VaR and ES per model are in
`results/m5_risk_level_summary.csv`. The rows of the first four models are
identical to Milestone 3.

**Pinball comparisons for the vine** (`results/m5_pinball_comparisons_oos.csv`).
The bootstrap is a 20-day moving-block bootstrap with 2,000 resamples and
seed 20261122. Differences are vine minus the other model, ×10⁻⁴. A negative
value favours the vine.

| role | level | vine − … | mean diff | 95 % CI | relative | p |
|---|---|---|---:|---|---:|---:|
| **exploratory extension (requested)** | 99 % | Gaussian copula | +0.035 | [+0.021, +0.049] | +1.19 % | <0.001 |
| **exploratory extension (requested)** | 99 % | Student-t copula | +0.008 | [−0.012, +0.031] | +0.27 % | 0.48 |
| exploratory | 95 % | Gaussian copula | +0.008 | [−0.006, +0.023] | +0.09 % | 0.28 |
| exploratory | 95 % | Student-t copula | +0.026 | [+0.015, +0.038] | +0.31 % | <0.001 |
| exploratory | 99 % | Historical simulation | +0.059 | [+0.006, +0.103] | +2.02 % | 0.018 |
| exploratory | 99 % | Gaussian parametric | +0.085 | [−0.103, +0.229] | +2.93 % | 0.33 |

"<0.001" means that none of the 2,000 bootstrap resamples was as extreme.

* **The vine does not forecast 99 % VaR more accurately than either copula.**
  * Against the Gaussian copula it is significantly *worse* (+1.2 %).
  * Against the Student-t copula the difference is not distinguishable from
    zero (+0.3 %, p = 0.48).
  * At 95 % it is significantly worse than the t-copula and level with the
    Gaussian copula.
  * All differences are small in absolute terms.
* **Coverage.** The vine has 30 exceedances of 99 % VaR (37.8 expected).
  Kupiec does not reject this (p = 0.19). Like every other model, it fails the
  independence test.
* **Why the extra tail flexibility does not pay off.**
  * The vine's 99 % VaR is above the Gaussian copula's on 52 % of days and
    below the t-copula's on 66 % of days.
  * Its extra crash dependence is paid for on calm days, as with the t-copula
    in Milestone 3.
  * On the days that matter (COVID-19, 2018-02, 2025-04), all three copulas
    sit at 1.4–2.2 % while the losses are 2–6.5 %.
  * The error is dominated by the static volatility level of the 1,250-day
    window, not by the dependence structure.
* **Stress periods** (`results/m5_stress_period_performance_oos.csv`). In the
  COVID-19 crash, all three copulas exceed their 99 % VaR on 8 of 24 days.
  Over all listed stress periods, the vine's mean pinball loss is 9.67, against
  9.54 for the t-copula and 9.61 for the Gaussian copula.
* **Monte Carlo seed sensitivity** (`results/m5_seed_sensitivity_oos.csv`).
  The vine was re-run with base seed 21261121.
  * The fits are identical, and the 99 % VaR changes by at most 0.087 pp.
  * At 99 %, vine minus Gaussian copula is +0.038 [+0.024, +0.052], and vine
    minus t-copula is +0.011 [−0.010, +0.035].
  * The conclusions are unchanged.

### Concrete daily forecasts (`results/m5_daily_forecast_examples.csv`, `fig10`)

The dates were fixed in `config.py` before the run:

* **Stress days** are named market events.
* **Calm days** are the first trading day on or after 15 July of 2014, 2017,
  2019 and 2023.

Each forecast uses only data up to the "data until" date. A model's threshold
is exceeded when the realised loss is greater than its 99 % VaR.

| date | type | data until | Gauss. param. | Hist. sim. | Gaussian cop. | Student-t cop. | **vine** | realised loss | exceeded by |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2014-07-15 | calm | 2014-06-30 | 1.57 % | 1.82 % | 1.95 % | 2.01 % | 2.03 % | 0.32 % | none |
| 2017-07-17 | calm | 2017-06-30 | 1.23 % | 1.35 % | 1.42 % | 1.46 % | 1.42 % | −0.05 % (gain) | none |
| 2018-02-05 | stress | 2018-01-31 | 1.20 % | 1.35 % | 1.39 % | 1.43 % | 1.39 % | **2.13 %** | all five |
| 2019-07-15 | calm | 2019-06-28 | 1.24 % | 1.43 % | 1.49 % | 1.52 % | 1.48 % | −0.20 % (gain) | none |
| 2020-03-12 | stress | 2020-02-28 | 1.23 % | 1.50 % | 1.57 % | 1.59 % | 1.56 % | **6.50 %** | all five |
| 2020-03-16 | stress | 2020-02-28 | 1.23 % | 1.50 % | 1.57 % | 1.59 % | 1.56 % | **5.81 %** | all five |
| 2022-09-13 | stress | 2022-08-31 | 1.79 % | 2.09 % | 2.19 % | 2.21 % | 2.13 % | **2.57 %** | all five |
| 2023-07-17 | calm | 2023-06-30 | 1.89 % | 2.01 % | 2.20 % | 2.27 % | 2.20 % | −0.19 % (gain) | none |
| 2025-04-04 | stress | 2025-03-31 | 1.65 % | 1.76 % | 1.88 % | 1.92 % | 1.89 % | **3.70 %** | all five |

Before 12 March 2020, every model put the 1-in-100 daily loss at about
1.2–1.6 %. The portfolio lost 6.5 %, about four times the vine's threshold.
Next to that gap, the ranking of the dependence models barely matters.

`fig10_m5_var99_forecasts_vs_losses.png` shows the Gaussian, Student-t and
vine 99 % VaR against realised losses: panel A covers the full period, and
panel B shows the COVID-19 crash day by day.

### Limitations of Milestone 5

1. **The returns are unfiltered, as in Milestones 2–3.** The vine is fitted to
   raw, volatility-clustered returns, so its tail dependence partly reflects
   volatility mixing. As instructed, no EWMA/GARCH filtering or EVT was added.
2. **The families have one parameter each.** Each pair has tail dependence in
   at most one corner. The tail can flip between corners from one window to
   the next (SPY/EEM in 4 windows). BB and other two-parameter families were
   not allowed.
3. **Estimation and model selection are sequential.** Dißmann's tree-by-tree
   selection with per-pair MLE is not a joint MLE, which explains the 11
   `mle_below_itau` flags. There are no standard errors for the pair
   parameters, and selection uncertainty is not carried into the forecasts.
4. **The library reports no convergence flag.** Convergence is checked
   indirectly: finite likelihood, parameter bounds and the comparison with
   itau. There were 0 failures and 0 bound solutions.
5. **The marginals are shared and clamped.** As in Milestone 3, simulated
   returns cannot go beyond the worst day of the window. This caps ES equally
   for every copula.
6. **The bootstrap treats forecasts as fixed.** Monte Carlo error is checked
   separately with the seed re-run. The vine comparisons are exploratory and
   are not corrected for multiple testing.
7. **The vine is not a pre-registered hypothesis.** It was added after the
   Milestone 3 results were known. Its specification was fixed before the vine
   was run, and no vine variant was tried or chosen based on out-of-sample
   results.

## Milestone 6: portfolio-dimension robustness check (six assets)

> **Status: robustness check, not a new main result.** The four-asset
> portfolio stays the main experiment. Every Milestone 1–5 file is unchanged:
> `results/m6_preserved_outputs_manifest.json` stores their SHA-256 and
> `tests/test_m6.py` checks it. All vine comparisons remain an **exploratory
> extension**.

**Question.** Do the relative results of the Gaussian, Student-t and
Archimedean vine copulas change when the portfolio grows from four to six
assets? A second, diagnostic part asks why the vine did not win in
Milestone 5.

### Portfolio and data (fixed before running, `config.M6_*`)

| ETF | asset class | weight |
|---|---|---:|
| SPY | US large caps | 32 % |
| EEM | emerging markets | 16 % |
| TLT | long US Treasuries | 16 % |
| GLD | gold | 16 % |
| IWM | US small caps | 10 % |
| LQD | investment-grade corporate bonds | 10 % |

**How the weights were set.** The original four weights were scaled to 80 %
of the portfolio, and the two new ETFs take 10 % each. The weights were
neither optimised nor changed after any result was seen.

**Data (`results/m6_data_audit.json`).**

* **Source.** IWM and LQD are columns of the *same* pinned source file as
  Milestones 1–5: the same upstream commit `4621dfc`, the same SHA-256
  `8c671f64…`, and the same retrieval date. No new data source was needed.
* **Availability.** Both ETFs have prices in the file from 2004-01-02, before
  the period starts.
* **Validation.** The same rules as before (`data.validate_prices`): no
  missing, non-positive or non-finite prices in 2006-01-03 … 2025-12-31, and
  nothing filled.
* **Calendar.** The trading calendar is identical to the four-asset panel
  (5,031 price dates, 5,030 returns).
* **Original series.** The four original return series are bit-identical to
  Milestone 1.
* **Other checks.** There are no runs of identical prices. No daily move of
  IWM or LQD exceeds 20 %.

### Protocol

The protocol is identical to Milestones 3 and 5. All five models were
re-estimated on the six-asset returns, because the forecasts of the
four-asset portfolio cannot be reused.

* **Calendar and windows:** the same 3,780 forecast dates
  (2010-12-21 … 2025-12-31), 181 monthly refits, and 1,250 strictly earlier
  returns per fit.
* **Simulation inputs:** the same empirical marginals, window seeds and
  common random numbers.
* **Copula models:** 200,000 scenarios per refit for the Gaussian, t and vine
  copulas.
* **Vine specification:** unchanged from Milestone 5. With six assets the vine
  has 5 trees and 15 pair copulas.

`run_milestone6` asserts that the dates, fit days, windows and seeds equal
those of the four-asset run.

### Step 1: feasibility (`python -m src.run_milestone6_feasibility`, IN-SAMPLE, ~30 s)

**Windows:** the first window (2006-01-04 … 2010-12-20) and windows
0/36/72/108/144/180, each with 100,000 scenarios.

**Results.**

* **The vine is reliably estimable from 1,250 observations.**
  * Every vine has 15 pair copulas from the allowed families.
  * There are no warnings and no parameter at a bound.
  * A fit takes under 0.1 s.
* **Simulation checks.**
  * Uniform margins (KS test).
  * Simulated vs fitted Kendall τ for the tree-1 pairs.
  * All 15 pairwise τ within 0.047 of the window.
  * Determinism and common random numbers.
* **One fixed check fails.** It is the marginal-quantile check (|Δ| < 0.002)
  for IWM at its 99 % gain-side quantile, with |Δ| = 0.0023.
  * The Gaussian copula, which uses the same marginal and the same seed, has
    the same gap (0.0025).
  * The gap is about 1.5 spacings between neighbouring order statistics.
  * It is therefore a property of the inverse-ECDF marginal that all copulas
    share, not a vine error.
  * The threshold was not changed. The failure is recorded in
    `m6_feasibility_simulation_checks.csv` and `m6_feasibility_metadata.json`.
* **First window (in-sample) at 99 %.**

  | model | VaR | ES | MC s.e. of VaR |
  |---|---:|---:|---:|
  | Gaussian copula | 3.15 % | 4.21 % | 0.03 pp |
  | Student-t copula | 3.24 % | 4.39 % | 0.03 pp |
  | Archimedean vine | 3.32 % | 4.50 % | 0.04 pp |

* **Projected runtime:** about 5 min per walk-forward, so the full run kept
  200,000 scenarios.

### Step 2: out-of-sample results (`python -m src.run_milestone6`, ~10 min)

**Fit diagnostics.**

* **t-copula:** 0 bound warnings.
* **Vine:** 0 warnings, 0 parameters at a bound, and 18 distinct structures.
* **Pair copulas selected** (2,715 in total):

  | family | count |
  |---|---:|
  | Gumbel | 1,662 |
  | Independence | 614 |
  | Frank | 242 |
  | Clayton | 197 |

* **Tree-1 edges:**

  | edge | family selected | windows | median λ_L |
  |---|---|---:|---:|
  | SPY–IWM | Gumbel 180° | 181 of 181 | 0.74 |
  | SPY–EEM | Gumbel 180° | 177 of 181 | 0.62 |
  | TLT–LQD | Gumbel 180° | 147 of 181 | — |
  | SPY–TLT | Gumbel 270° | 104 of 104 windows in tree 1 | — |

  TLT–LQD is Frank in the other 34 windows.

**Coverage and pinball loss, six-asset portfolio** (`m6_backtest_summary_oos.csv`,
`m6_pinball_mean_oos.csv`). Expected 99 % exceedances: 37.8.

| model | 99 % exc. | Kupiec p | Christoffersen p | pinball 99 % ×10⁻⁴ | pinball 95 % ×10⁻⁴ | mean VaR99 | mean ES99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian parametric | 53 | 0.019 | <0.001 | 2.943 | 8.534 | 1.73 % | 1.98 % |
| Historical simulation | 33 | 0.423 | <0.001 | 2.992 | 8.462 | 2.02 % | 2.99 % |
| Gaussian copula | 30 | 0.186 | <0.001 | 2.987 | 8.453 | 2.10 % | 2.86 % |
| Student-t copula | 30 | 0.186 | <0.001 | 3.007 | 8.441 | 2.14 % | 3.03 % |
| Archimedean vine | 30 | 0.186 | <0.001 | **3.041** | 8.489 | 2.15 % | 3.05 % |

**Paired 99 % pinball comparisons, six-asset portfolio**
(`m6_pinball_comparisons_oos.csv`). Moving-block bootstrap, block 20, 2,000
resamples.

| comparison | diff ×10⁻⁴ | 95 % CI | relative | p |
|---|---:|---|---:|---:|
| vine − Gaussian copula | +0.054 | [+0.028, +0.076] | +1.8 % | <0.001 |
| vine − Student-t copula | +0.034 | [+0.010, +0.061] | +1.1 % | 0.009 |
| Student-t − Gaussian copula (context) | +0.019 | [−0.000, +0.035] | +0.6 % | 0.031 |

At 95 % the vine is also worse than both copulas (+0.4 % and +0.6 %,
p ≤ 0.002).

### Four-asset vs six-asset comparison

Sources: `m6_four_vs_six_asset_model_performance.csv` and
`m6_four_vs_six_asset_relative_comparisons.csv`.

**How to read it.** The portfolios differ in composition *and* loss scale, so
absolute pinball scores are **not** compared across them. Models are compared
within each portfolio, and then the *relative* differences are compared. The
change of a relative difference is bootstrapped with the same blocks for both
portfolios, since the dates are the same.

| 99 % VaR | 4-asset (main) | 6-asset (robustness) | change, 95 % CI |
|---|---|---|---|
| exceedances: Gauss / t / vine copula | 29 / 27 / 30 | 30 / 30 / 30 | — |
| pinball rank of the vine among 5 models | 5th | 5th | — |
| vine − Gaussian copula, relative | +1.2 % (p < 0.001) | +1.8 % (p < 0.001) | +0.6 pp [−0.1, +1.4], p = 0.12 |
| vine − Student-t copula, relative | +0.3 % (p = 0.48) | +1.1 % (p = 0.009) | +0.9 pp [+0.2, +1.7], p = 0.02 |
| Student-t − Gaussian copula, relative | +0.9 % (p = 0.002) | +0.6 % (p = 0.031) | −0.3 pp [−0.6, +0.04], p = 0.09 |

**What this shows.**

* **The ranking does not reverse.**
  * In both portfolios the vine has the highest (worst) 99 % pinball loss of
    the three copulas.
  * The Gaussian copula scores better than the t-copula in both.
  * Coverage of the three copulas is almost identical (29–30 exceedances,
    all Kupiec p > 0.05).
* **With six assets the vine's disadvantage is larger, not smaller.**
  * Against the t-copula it moves from "statistically level" to
    "significantly worse".
  * The change against the t-copula is itself borderline significant
    (p = 0.02).
  * The change against the Gaussian copula is not (p = 0.12).
* **Where the six-asset gap comes from.**
  * It arises mostly *outside* the listed stress periods: vine 2.477 vs t
    2.448 vs Gaussian 2.418 (99 % pinball ×10⁻⁴,
    `m6_stress_period_performance_oos.csv`).
  * In 2023–2025 the vine VaR is the highest of the three (fig12, panel A).
  * In the COVID crash all three copulas had 8 exceedances in 24 days.
* **Caveats.**
  * The experiment changes composition and dimension together. It is **not**
    evidence of a pure "number of assets" effect.
  * Many comparisons were run and the p-values are not adjusted for
    multiplicity.
  * The economic size of all differences is small: 1–2 % of the score.

**Monte Carlo seed** (`m6_seed_sensitivity_oos.csv`). The vine and both
copulas were re-run with the alternative base seed.

* Exceedances change by at most 1, and mean pinball scores by less than 0.3 %.
* All three paired conclusions are unchanged. For example, vine − t at 99 %
  has p = 0.0025 with the alternative seed, against 0.0085 with the main seed.
* The vine fits are identical, because fitting uses no random numbers.

### Concrete daily forecasts (`m6_daily_forecast_examples.csv`, `fig12`)

The dates are the same pre-specified ones as in Milestone 5. Every forecast
used only data up to the day before its refit.

| date | type | data up to | Gauss. param. | HS | Gauss. cop. | t cop. | vine | realised loss (6-asset) | realised loss (4-asset) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2014-07-15 | calm | 2014-06-30 | 1.53 % | 1.83 % | 1.88 % | 1.94 % | 1.93 % | 0.36 % | 0.32 % |
| 2017-07-17 | calm | 2017-06-30 | 1.17 % | 1.28 % | 1.33 % | 1.40 % | 1.33 % | −0.07 % | −0.05 % |
| 2018-02-05 | stress | 2018-01-31 | 1.14 % | 1.28 % | 1.32 % | 1.35 % | 1.30 % | **2.09 %** | 2.13 % |
| 2019-07-15 | calm | 2019-06-28 | 1.18 % | 1.39 % | 1.42 % | 1.45 % | 1.40 % | −0.13 % | −0.20 % |
| 2020-03-12 | stress | 2020-02-28 | 1.18 % | 1.43 % | 1.51 % | 1.54 % | 1.51 % | **6.78 %** | 6.50 % |
| 2020-03-16 | stress | 2020-02-28 | 1.18 % | 1.43 % | 1.51 % | 1.54 % | 1.51 % | **6.11 %** | 5.81 % |
| 2022-09-13 | stress | 2022-08-31 | 1.81 % | 2.07 % | 2.19 % | 2.24 % | 2.13 % | **2.52 %** | 2.57 % |
| 2023-07-17 | calm | 2023-06-30 | 1.92 % | 2.01 % | 2.26 % | 2.29 % | 2.51 % | −0.27 % | −0.19 % |
| 2025-04-04 | stress | 2025-03-31 | 1.66 % | 1.79 % | 1.87 % | 1.91 % | 1.97 % | **3.42 %** | 3.70 % |

Bold losses are exceeded by **every** model. Adding IWM and LQD did not change
what matters most: on 12 and 16 March 2020 every model forecast a 99 % VaR of
about 1.2–1.5 %, and the portfolio lost 6–7 %.

### Why did the vine not win in Milestone 5? (`python -m src.run_milestone6_vine_diagnostics`)

This part only describes the **existing** Milestone 3–5 results, plus the
six-asset fits above. Nothing was re-estimated. All files are
`results/m6_m5diag_*.csv`, and the key numbers are in
`m6_m5diag_observations.csv`.

**Observations (computed).**

1. **In-window fit.**
   * The vine's log-likelihood is below the t-copula's in **181 of 181**
     windows for the four-asset portfolio, with a median of −59 and a range
     of −135 to −17.
   * Its BIC is worse in all 181 windows.
   * With six assets the gap widens: median −136 and 0 of 181 windows better.
   * Every likelihood is computed on the same pseudo-observations.
   * The t-copula's R comes from Kendall-τ inversion, not full MLE, so its
     likelihood is if anything understated.
   * The vine fits better than the Gaussian copula in every window.
2. **Families** (four-asset portfolio, 1,086 pair copulas).
   * Gumbel (any rotation) makes up 77 %, and 82 % of pair copulas have tail
     dependence in some corner.
   * SPY–EEM is survival Gumbel (joint-crash tail) in 177 of 181 windows. Its
     median λ_L is 0.62, against 0.38 for the t-copula's symmetric λ.
3. **Did asymmetry help in extreme losses?** Mostly not.
   * Despite the stronger SPY–EEM crash tail, the vine's portfolio 99 % VaR
     is *below* the t-copula's on 66 % of days, by −0.026 pp on average.
   * Across windows, the vine's extra SPY–EEM lower-tail dependence over the
     t-copula is unrelated to its VaR difference against the t-copula
     (correlation −0.06).
   * Decomposing the vine − t pinball difference
     (`m6_m5diag_exceedance_decomposition.csv`):

     | days | number | contribution ×10⁻⁴ |
     |---|---:|---:|
     | neither model exceeded | 3,750 | −0.025 (vine better) |
     | both models exceeded | 27 | +0.032 (vine worse) |

     The whole t-copula advantage comes from those 27 crash days, where the
     vine VaR was slightly lower.
4. **Sudden crises.** The vine's deficit against the t-copula is concentrated
   in the COVID crash.

   | period | vine − t, 99 % pinball ×10⁻⁴ |
   |---|---:|
   | COVID crash | +0.91 |
   | outside the listed stress periods | −0.002 |

   By calendar year the vine beats the t-copula in 7 of 16 years and the
   Gaussian copula in 6 of 16.
5. **Size of the dependence effect vs the miss.**
   * On the 27 days where the loss exceeded all three copula VaRs, the three
     VaRs differed by only 0.055 pp on average.
   * On those days the loss exceeded the highest VaR by 1.04 pp on average.
   * Over all days the mean |vine − t| VaR difference is 0.06 pp. The
     Milestone 4 EWMA overlay moved the t-copula VaR by 0.75 pp on average.
6. **Losses the simulation could not produce.**
   * On 2020-03-12, 2020-03-16 and 2020-03-18 the realised loss was above
     the *largest loss any copula could simulate*. That limit is the
     comonotone worst case of the clamped marginals, 4.6 % for that window.
   * On those days recent volatility was 2.9–4.9 times the 1,250-day window
     average (Milestone 4 scaling factor).

**Possible explanations (hypotheses, not tested here; no causal claim).**

* **One-parameter Archimedean families may fit worse than the t-copula's
  joint elliptical structure** (observation 1).
  * A one-parameter Archimedean pair copula has its tail in one corner and
    ties tail strength to τ.
  * Higher trees often fall back to Independence or Frank, so the vine may
    give up tail dependence the t-copula keeps in every pair.
  * This fits observation 3, but no alternative family set was estimated.
* **Time-varying volatility and the clamped empirical marginals affect all
  copulas alike and are much larger** than the dependence effect
  (observations 5 and 6).
  * With 1,250 unfiltered returns, all copula VaRs react slowly.
  * The choice of copula moves VaR by hundredths of a percentage point,
    while the misses are about one percentage point.
  * This is consistent with Milestone 4, where a common EWMA overlay improved
    the 99 % pinball of all four models by 12–21 %.
* **Sequential BIC selection** chooses pair copulas one at a time by
  in-window fit. Better in-window tail asymmetry need not translate into
  better one-day-ahead VaR in out-of-window crashes.

### Limitations of Milestone 6

* **It is a robustness check of a design choice, not a new hypothesis test.**
  Composition and dimension change together, and there is one alternative
  portfolio. Conclusions cannot be generalised to "more assets".
* **The inherited limitations stay.** Returns are unfiltered, the 1,250-day
  window adapts slowly, and the marginals are clamped to the window extremes.
  The Christoffersen test rejects independence for every model.
* **The p-values are not adjusted for multiplicity.** Many comparisons were
  run (2 portfolios × 2 levels × several model pairs). The vine results are
  exploratory.
* **The diagnostic part is descriptive.** Any explanation would need its own
  pre-registered test.
* **The one failed feasibility check** (the IWM marginal-quantile threshold)
  is a property of the shared empirical marginal and is reported as is.
* **What was not done.** As instructed, there are no new copula families,
  GARCH, EVT or other models, and the academic document was not edited.

**Suggested use in the paper (15-page limit).** One small table: the 4- vs
6-asset table above. One short paragraph in the discussion. fig12 is optional.

---

## Repository layout

```
PROJECT_SPEC.md            research specification (unchanged)
requirements.txt           pinned dependencies
src/config.py              all fixed choices: tickers, weights, dates, window, source pin
src/data.py                download, checksum, validation, audit
src/returns.py             simple / portfolio returns, losses
src/risk.py                Gaussian and historical-simulation VaR/ES
src/backtest.py            walk-forward forecasts, leakage checks, Kupiec/Christoffersen
src/copula.py              empirical marginals, Kendall→R, Gaussian/t copulas, ν fit, simulation
src/copula_backtest.py     walk-forward copula forecasts, per-window seeds, fit diagnostics
src/scoring.py             pinball loss, moving-block bootstrap
src/ewma.py                Milestone 4 EWMA volatility overlay (portfolio level)
src/vine.py                Milestone 5 Archimedean vine copula: fit, checks, simulation, walk-forward
src/eda.py                 descriptive statistics, tail quantiles, joint-tail diagnostic
src/plots.py               figures
src/run_milestone1.py      Milestone 1 reproduction script
src/run_milestone2.py      Milestone 2: copula fit + VaR/ES on the first window
src/run_milestone3.py      Milestone 3: out-of-sample comparison of all four models
src/run_milestone4.py      Milestone 4: EWMA overlay robustness check
src/run_milestone5_feasibility.py  Milestone 5: vine feasibility on fixed windows (in-sample)
src/run_milestone5.py      Milestone 5: vine out-of-sample walk-forward, five-model comparison
src/m6.py                  Milestone 6: six-asset data loading/audit, weight check, preservation manifest
src/run_milestone6_feasibility.py  Milestone 6: six-asset feasibility on fixed windows (in-sample)
src/run_milestone6.py      Milestone 6: six-asset out-of-sample walk-forward, 4- vs 6-asset comparison
src/run_milestone6_vine_diagnostics.py  Milestone 6: why the Milestone 5 vine did not win (descriptive)
notebooks/                 analysis notebook (percent format)
tests/                     pytest suite
results/                   generated tables (CSV/JSON)
figures/                   generated figures (PNG)
```

## Open points from Milestone 1 review

These were listed in the Milestone 1 hand-off:

1. Volatility clustering makes every baseline fail independence. The spec
   allows a common EWMA/GARCH adjustment as a documented extension, but it
   needs a decision before the copulas are built.
2. "Fixed-window" was implemented as a rolling 1,250-day window with a monthly
   refit. This needs confirmation.
3. Uncertainty for the joint-tail diagnostic (e.g. a block bootstrap) is not
   yet quantified.
4. `results/var_forecasts_gaussian_hs.csv` contains derived daily portfolio
   losses, but no raw prices. Confirm that publishing it is acceptable.
