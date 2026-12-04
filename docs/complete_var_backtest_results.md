# Complete out-of-sample VaR backtesting statistics (95% and 99%)

**Supplement to:** *When Diversification Fails: Forecasting Extreme Portfolio Losses Using Copula Models* — Applied Quantitative Finance in Python, VSB-TUO.

This is a **read-only consolidation of existing, saved results**. It does not recompute or modify forecasts, Python functions, statistical tests, data or scientific specifications. All rows are transcribed programmatically from the exact four source CSV files linked in their sections. The companion [machine-readable CSV](statistical_backtest_results_2026.csv) preserves the source values and links each row to its original file/commit. The four source sets contain **50 model × VaR-level rows** (some of the original models are repeated in the separate experimental comparison; they must not be treated as independent experiments).

## Reading the results

Each set uses **3,780 one-day-ahead out-of-sample forecasts, 2010-12-21 to 2025-12-31**, with **1,250 strictly previous returns** in each model-calibration window, **monthly refits** (181 fits) and **expected exception counts of 189 at 95% and 37.8 at 99%**. The forecast exception is `realised portfolio loss > forecast VaR`. 

- **LR UC / p UC:** Kupiec unconditional-coverage likelihood-ratio statistic and chi-squared(1) p-value; checks the exception **frequency**.
- **LR IND / p IND:** Christoffersen first-order independence statistic and chi-squared(1) p-value; checks whether exceptions **cluster**.
- **LR CC / p CC:** combined conditional-coverage LR statistic (UC + IND) and chi-squared(2) p-value; jointly tests frequency and first-order independence.
- **Consecutive hits:** number of consecutive exception pairs (the `n11` transition count); **Mean VaR / Mean ES:** forecasts averaged across all 3,780 days. A p-value below 0.05 indicates rejection of that test's null, not that the model is generally “wrong”. 
- **Asterisk:** `<0.0005*` represents a stored p-value of **0 out of 2,000 bootstrap replications only when bootstrap is reported**; it is not used for the analytical chi-squared test values in these LR tables. (None of these LR tables requires the asterisk.)

The LR tests assess calibration and clustering; **pinball/quantile score assesses the whole distribution of VaR forecast errors**. They need not rank models identically, because coverage ignores distance beyond the VaR cutoff while pinball penalises the magnitude of forecast errors. **ES values are descriptive; no formal ES-specific backtest was conducted.** The historical-simulation ES convention is the mean of simulated/sample losses at or above the computed VaR; see [scientific audit](https://github.com/AndrejLuptovec/Python-skola/blob/ea67f12de06aedb46755d19ac202d40956773059/audit/AUDIT_REPORT.md) for differences from fractional-tail quantile-integral CVaR.

## 1. Main portfolio: five baseline/copula models

Core four-ETF portfolio (SPY 40%, EEM/TLT/GLD 20% each): Gaussian parametric, historical simulation, Gaussian copula, Student-t copula and exploratory Archimedean vine copula.

**Source:** [results/m5_backtest_summary_oos.csv](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m5_backtest_summary_oos.csv).

| Model | Level | Hits | Hit rate | LR UC | p UC | LR IND | p IND | LR CC | p CC | Consecutive hits | Mean VaR | Mean ES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gaussian parametric | 95% | 146 | 3.86% | 11.136 | 0.0008 | 19.342 | 1.09e-5 | 30.478 | 2.41e-7 | 18 | 1.232% | 1.554% |
| Gaussian parametric | 99% | 52 | 1.38% | 4.823 | 0.0281 | 20.978 | 4.65e-6 | 25.801 | 2.50e-6 | 7 | 1.757% | 2.018% |
| Historical simulation | 95% | 172 | 4.55% | 1.657 | 0.1979 | 24.802 | 6.35e-7 | 26.460 | 1.80e-6 | 24 | 1.143% | 1.776% |
| Historical simulation | 99% | 35 | 0.93% | 0.215 | 0.643 | 19.336 | 1.10e-5 | 19.550 | 5.68e-5 | 5 | 2.042% | 2.990% |
| Gaussian copula | 95% | 157 | 4.15% | 6.037 | 0.014 | 17.847 | 2.39e-5 | 23.884 | 6.51e-6 | 19 | 1.184% | 1.815% |
| Gaussian copula | 99% | 29 | 0.77% | 2.250 | 0.1336 | 16.598 | 4.62e-5 | 18.848 | 8.07e-5 | 4 | 2.154% | 2.972% |
| Student-t copula | 95% | 160 | 4.23% | 4.930 | 0.0264 | 21.852 | 2.94e-6 | 26.783 | 1.53e-6 | 21 | 1.169% | 1.847% |
| Student-t copula | 99% | 27 | 0.71% | 3.462 | 0.0628 | 17.781 | 2.48e-5 | 21.242 | 2.44e-5 | 4 | 2.204% | 3.112% |
| Archimedean vine copula | 95% | 161 | 4.26% | 4.587 | 0.0322 | 24.141 | 8.95e-7 | 28.729 | 5.78e-7 | 22 | 1.174% | 1.838% |
| Archimedean vine copula | 99% | 30 | 0.79% | 1.750 | 0.1859 | 16.043 | 6.19e-5 | 17.792 | 0.0001 | 4 | 2.179% | 3.078% |

## 2. Four-ETF portfolio: secondary EWMA overlay

Secondary, post-primary-result robustness check: the four initial risk models after portfolio-level EWMA volatility rescaling; not part of the preregistered primary comparison.

**Source:** [results/m4_backtest_summary_ewma_oos.csv](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m4_backtest_summary_ewma_oos.csv).

| Model | Level | Hits | Hit rate | LR UC | p UC | LR IND | p IND | LR CC | p CC | Consecutive hits | Mean VaR | Mean ES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gaussian parametric | 95% | 201 | 5.32% | 0.786 | 0.3752 | 3.586 | 0.0583 | 4.373 | 0.1123 | 17 | 1.009% | 1.272% |
| Gaussian parametric | 99% | 83 | 2.20% | 40.712 | 1.76e-10 | 9.164 | 0.0025 | 49.877 | 1.48e-11 | 7 | 1.439% | 1.653% |
| Historical simulation | 95% | 253 | 6.69% | 20.719 | 5.32e-6 | 4.890 | 0.027 | 25.608 | 2.75e-6 | 26 | 0.938% | 1.458% |
| Historical simulation | 99% | 56 | 1.48% | 7.709 | 0.0055 | 10.271 | 0.0014 | 17.980 | 0.0001 | 5 | 1.667% | 2.474% |
| Gaussian copula | 95% | 229 | 6.06% | 8.372 | 0.0038 | 2.737 | 0.098 | 11.109 | 0.0039 | 20 | 0.971% | 1.488% |
| Gaussian copula | 99% | 43 | 1.14% | 0.692 | 0.4055 | 15.220 | 9.57e-5 | 15.912 | 0.0004 | 5 | 1.759% | 2.444% |
| Student-t copula | 95% | 238 | 6.30% | 12.401 | 0.0004 | 2.478 | 0.1154 | 14.879 | 0.0006 | 21 | 0.959% | 1.513% |
| Student-t copula | 99% | 39 | 1.03% | 0.038 | 0.8453 | 17.148 | 3.46e-5 | 17.186 | 0.0002 | 5 | 1.798% | 2.557% |

## 3. Six-ETF portfolio: exploratory dimension check

Exploratory six-ETF portfolio SPY/EEM/TLT/GLD/IWM/LQD. Different portfolio composition and weights; do not directly rank raw pinball scores against the four-ETF portfolio.

**Source:** [results/m6_backtest_summary_oos.csv](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m6_backtest_summary_oos.csv).

| Model | Level | Hits | Hit rate | LR UC | p UC | LR IND | p IND | LR CC | p CC | Consecutive hits | Mean VaR | Mean ES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gaussian parametric | 95% | 146 | 3.86% | 11.136 | 0.0008 | 19.342 | 1.09e-5 | 30.478 | 2.41e-7 | 18 | 1.211% | 1.527% |
| Gaussian parametric | 99% | 53 | 1.40% | 5.488 | 0.0191 | 20.455 | 6.11e-6 | 25.943 | 2.33e-6 | 7 | 1.727% | 1.983% |
| Historical simulation | 95% | 172 | 4.55% | 1.657 | 0.1979 | 15.069 | 0.0001 | 16.727 | 0.0002 | 20 | 1.124% | 1.753% |
| Historical simulation | 99% | 33 | 0.87% | 0.643 | 0.4225 | 14.500 | 0.0001 | 15.143 | 0.0005 | 4 | 2.023% | 2.988% |
| Gaussian copula | 95% | 158 | 4.18% | 5.655 | 0.0174 | 17.489 | 2.89e-5 | 23.144 | 9.43e-6 | 19 | 1.156% | 1.762% |
| Gaussian copula | 99% | 30 | 0.79% | 1.750 | 0.1859 | 16.043 | 6.19e-5 | 17.792 | 0.0001 | 4 | 2.095% | 2.862% |
| Student-t copula | 95% | 164 | 4.34% | 3.637 | 0.0565 | 17.787 | 2.47e-5 | 21.424 | 2.23e-5 | 20 | 1.140% | 1.797% |
| Student-t copula | 99% | 30 | 0.79% | 1.750 | 0.1859 | 16.043 | 6.19e-5 | 17.792 | 0.0001 | 4 | 2.143% | 3.026% |
| Archimedean vine copula | 95% | 159 | 4.21% | 5.286 | 0.0215 | 19.634 | 9.38e-6 | 24.919 | 3.88e-6 | 20 | 1.154% | 1.813% |
| Archimedean vine copula | 99% | 30 | 0.79% | 1.750 | 0.1859 | 16.043 | 6.19e-5 | 17.792 | 0.0001 | 4 | 2.147% | 3.048% |

## 4. Exploratory experiment: asset-level EWMA filtering

Eleven models (including repeated original comparisons) from the separate asset-level volatility-filtering branch; the experiment was exploratory and not merged into main.

**Source:** [experiments/volatility_filtered/results/backtest_summary_oos.csv](https://github.com/AndrejLuptovec/Python-skola/blob/af8b08c944a0d55e41e554f5833abe3b493feb48/experiments/volatility_filtered/results/backtest_summary_oos.csv).

| Model | Level | Hits | Hit rate | LR UC | p UC | LR IND | p IND | LR CC | p CC | Consecutive hits | Mean VaR | Mean ES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Historical simulation (original) | 95% | 172 | 4.55% | 1.657 | 0.1979 | 24.802 | 6.35e-7 | 26.460 | 1.80e-6 | 24 | 1.143% | 1.776% |
| Historical simulation (original) | 99% | 35 | 0.93% | 0.215 | 0.643 | 19.336 | 1.10e-5 | 19.550 | 5.68e-5 | 5 | 2.042% | 2.990% |
| Student-t copula (original) | 95% | 160 | 4.23% | 4.930 | 0.0264 | 21.852 | 2.94e-6 | 26.783 | 1.53e-6 | 21 | 1.169% | 1.847% |
| Student-t copula (original) | 99% | 27 | 0.71% | 3.462 | 0.0628 | 17.781 | 2.48e-5 | 21.242 | 2.44e-5 | 4 | 2.204% | 3.112% |
| Student-t copula + portfolio EWMA overlay (M4) | 95% | 238 | 6.30% | 12.401 | 0.0004 | 2.478 | 0.1154 | 14.879 | 0.0006 | 21 | 0.959% | 1.513% |
| Student-t copula + portfolio EWMA overlay (M4) | 99% | 39 | 1.03% | 0.038 | 0.8453 | 17.148 | 3.46e-5 | 17.186 | 0.0002 | 5 | 1.798% | 2.557% |
| Filtered historical simulation (new) | 95% | 194 | 5.13% | 0.138 | 0.7102 | 1.638 | 0.2007 | 1.776 | 0.4115 | 14 | 1.048% | 1.522% |
| Filtered historical simulation (new) | 99% | 44 | 1.16% | 0.976 | 0.3232 | 14.773 | 0.0001 | 15.748 | 0.0004 | 5 | 1.778% | 2.300% |
| Filtered Student-t copula (new) | 95% | 190 | 5.03% | 0.006 | 0.9406 | 1.253 | 0.263 | 1.258 | 0.5331 | 13 | 1.067% | 1.553% |
| Filtered Student-t copula (new) | 99% | 37 | 0.98% | 0.017 | 0.8956 | 7.800 | 0.0052 | 7.817 | 0.0201 | 3 | 1.838% | 2.389% |
| Gaussian parametric (original) | 95% | 146 | 3.86% | 11.136 | 0.0008 | 19.342 | 1.09e-5 | 30.478 | 2.41e-7 | 18 | 1.232% | 1.554% |
| Gaussian parametric (original) | 99% | 52 | 1.38% | 4.823 | 0.0281 | 20.978 | 4.65e-6 | 25.801 | 2.50e-6 | 7 | 1.757% | 2.018% |
| Gaussian copula (original) | 95% | 157 | 4.15% | 6.037 | 0.014 | 17.847 | 2.39e-5 | 23.884 | 6.51e-6 | 19 | 1.184% | 1.815% |
| Gaussian copula (original) | 99% | 29 | 0.77% | 2.250 | 0.1336 | 16.598 | 4.62e-5 | 18.848 | 8.07e-5 | 4 | 2.154% | 2.972% |
| Historical simulation + portfolio EWMA overlay (M4) | 95% | 253 | 6.69% | 20.719 | 5.32e-6 | 4.890 | 0.027 | 25.608 | 2.75e-6 | 26 | 0.938% | 1.458% |
| Historical simulation + portfolio EWMA overlay (M4) | 99% | 56 | 1.48% | 7.709 | 0.0055 | 10.271 | 0.0014 | 17.980 | 0.0001 | 5 | 1.667% | 2.474% |
| Gaussian copula + portfolio EWMA overlay (M4) | 95% | 229 | 6.06% | 8.372 | 0.0038 | 2.737 | 0.098 | 11.109 | 0.0039 | 20 | 0.971% | 1.488% |
| Gaussian copula + portfolio EWMA overlay (M4) | 99% | 43 | 1.14% | 0.692 | 0.4055 | 15.220 | 9.57e-5 | 15.912 | 0.0004 | 5 | 1.759% | 2.444% |
| Filtered Gaussian copula (new, supplementary) | 95% | 186 | 4.92% | 0.050 | 0.8224 | 1.600 | 0.2059 | 1.650 | 0.4382 | 13 | 1.073% | 1.529% |
| Filtered Gaussian copula (new, supplementary) | 99% | 39 | 1.03% | 0.038 | 0.8453 | 7.217 | 0.0072 | 7.255 | 0.0266 | 3 | 1.798% | 2.293% |
| Archimedean vine copula (original, M5) | 95% | 161 | 4.26% | 4.587 | 0.0322 | 24.141 | 8.95e-7 | 28.729 | 5.78e-7 | 22 | 1.174% | 1.838% |
| Archimedean vine copula (original, M5) | 99% | 30 | 0.79% | 1.750 | 0.1859 | 16.043 | 6.19e-5 | 17.792 | 0.0001 | 4 | 2.179% | 3.078% |

## VaR pinball scores and paired-bootstrap comparisons

The tables above include **all saved UC, IND and CC LR statistics and p-values** for each of the listed portfolio/model variants. Full pinball scores and paired moving-block bootstrap statistics (mean score differences, 95% percentile intervals, p-values, block length, resamples, and seed sensitivity where applicable) remain in these original CSVs:

| Analysis | Original score and comparison outputs |
|---|---|
| Main four-ETF, registered Gaussian vs Student-t comparison (M3) | [pinball mean](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m3_pinball_mean_oos.csv), [paired bootstrap comparisons](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m3_pinball_comparisons_oos.csv) |
| Portfolio-level EWMA overlay (M4) | [paired bootstrap comparisons](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m4_pinball_comparisons.csv) |
| Archimedean vine extension (M5) | [pinball mean](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m5_pinball_mean_oos.csv), [paired bootstrap comparisons](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m5_pinball_comparisons_oos.csv) |
| Six-ETF dimension extension (M6) | [pinball mean](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m6_pinball_mean_oos.csv), [paired bootstrap comparisons](https://github.com/AndrejLuptovec/Python-skola/blob/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56/results/m6_pinball_comparisons_oos.csv) |
| Asset-level volatility filtering (exploratory branch) | [pinball mean](https://github.com/AndrejLuptovec/Python-skola/blob/af8b08c944a0d55e41e554f5833abe3b493feb48/experiments/volatility_filtered/results/pinball_mean_oos.csv), [paired bootstrap comparisons](https://github.com/AndrejLuptovec/Python-skola/blob/af8b08c944a0d55e41e554f5833abe3b493feb48/experiments/volatility_filtered/results/pinball_comparisons_oos.csv) |
| Audit of **all 56 saved paired-bootstrap comparisons** | [full bootstrap reanalysis and alternative intervals](https://github.com/AndrejLuptovec/Python-skola/blob/ea67f12de06aedb46755d19ac202d40956773059/audit/results/bootstrap_reanalysis.csv), [audit explanations](https://github.com/AndrejLuptovec/Python-skola/blob/ea67f12de06aedb46755d19ac202d40956773059/audit/AUDIT_REPORT.md) |

**Key pre-specified result (M3, 99%):** Student-t copula minus Gaussian copula mean pinball score = **+0.0273514 × 10⁻⁴** (higher is worse for Student-t), paired moving-block-bootstrap **p = 0.0015**, 95% percentile interval **[+0.0109935, +0.0403544] × 10⁻⁴**. This inference is unchanged by the subsequently reported methodological audit. **Other model and EWMA comparisons are secondary/exploratory; they are not confirmation of the original hypothesis.**

**Data provenance:** four-ETF main [immutable M6 baseline](https://github.com/AndrejLuptovec/Python-skola/tree/cb8cd47c23d8acb3566b12b07f8b30a45acc8e56); experimental model [immutable exploratory commit](https://github.com/AndrejLuptovec/Python-skola/tree/af8b08c944a0d55e41e554f5833abe3b493feb48). The 50 rows in the companion CSV are organised by source, not a pooled cross-portfolio performance ranking. This supplement is academic supporting material; the frozen source CSVs remain authoritative.
