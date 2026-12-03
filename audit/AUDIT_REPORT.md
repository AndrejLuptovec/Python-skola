# Scientific audit of formulas and unused-code cleanup (issue #1)

* **Branch:** `audit/formulas-dead-code`, created from `main` at `cb8cd47`.
  Not merged anywhere. The experimental branch was only read (`git show`,
  separate worktree), never changed.
* **Not changed:** everything in `results/`, `figures/`, `data/`,
  `PROJECT_SPEC.md`, the README and the academic document. No estimator in
  `src/` was changed. Alternative estimators exist only in `audit/` as
  **proposals awaiting reviewer approval**.
* **Reproduce the audit:** `python -m pytest` (main suite incl. the audit
  tests) and `python -m audit.run_audit` (~2 min; writes only `audit/results/`).

## A. Mathematical audit

Independent check = analytic value, scipy routine or brute-force computation
written separately in `tests/test_audit_formulas.py`, not a self-consistency
check. Severity: **OK** (verified), **caveat** (estimand / convention /
assumption, not a bug), **doc** (documentation inconsistency), **defect**.

| # | formula (file) | expected definition | independent test | result | severity |
|---|---|---|---|---|---|
| 1 | simple returns, portfolio return (`returns.py`) | r = P_t/P_{t-1} − 1; r_p = w'r with constant weights = daily rebalancing | brute-force NAV of a portfolio rebalanced every evening; differs from buy-and-hold | exact (1e-12) | OK |
| 2 | Gaussian loss VaR/ES (`risk.py`) | L ~ N(−μ_p, σ_p²); VaR = −μ+σz_α; ES = −μ+σφ(z_α)/(1−α) | `scipy.stats.norm.ppf`, quantile integral (`quad`), `norm.expect(conditional)` | 1e-7 | OK |
| 3 | empirical VaR (`risk.py`) | numpy linear quantile (Hyndman–Fan type 7), fixed in config | hand example; minimiser of empirical pinball loss = sample quantile | OK | OK |
| 4 | empirical ES (`risk.historical_var_es`) | reported: mean of losses ≥ VaR (upper-tail average, README §M1). Conventional CVaR: (1/(1−α))∫_α^1 F_n⁻¹ | issue example [1,2,3], α=0.5 → 2.5 vs 8/3; brute-force quantile integral; RU form | see §A.1 | **caveat** |
| 5 | Gaussian copula log-density (`copula.py`) | log c = −½log\|R\| − ½z'(R⁻¹−I)z | `multivariate_normal.logpdf − Σ norm.logpdf`; density integrates to 1 | 1e-9 | OK |
| 6 | t-copula log-density (`copula.py`) | Demarta–McNeil t-copula density | `multivariate_t.logpdf − Σ t.logpdf` for ν = 2.5, 6, 40; integrates to 1 | 1e-9 | OK |
| 7 | ρ = sin(πτ/2) (`copula.py`) | valid for every elliptical copula | simulated Gaussian and t copulas: τ = (2/π)arcsin ρ, R recovered (±0.03) | OK | OK |
| 8 | ν profile fit (`copula.fit_t_df`) | max pseudo-likelihood in ν with R fixed, bounds [2,100] | true ν=5 recovered (3.5–7.5); optimum ≥ best of a 2,801-point grid; Gaussian data → ν > 30 | OK | OK |
| 9 | t simulation (`copula.simulate_uniforms`) | Z·chol(R)', T = Z/√(W/ν), U = t_ν(T) | KS uniform margins; joint 2 % tail frequency vs independent `scipy.multivariate_t` sampler; λ_L = 2t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ))) | OK (≤ 8 % MC) | OK |
| 10 | Spearman → Gaussian ρ, joint lower tail (`eda.py`) | ρ = 2 sin(πρ_S/6); P(U<q,V<q) | inverse of ρ_S = (6/π)arcsin(ρ/2); Sheppard orthant formula; 10⁶ MC draws | OK | OK |
| 11 | vine: BIC family/rotation, tail-dependence corners (`vine.py`) | `taildep[i][j]`, i = U1 corner, j = U2 corner (0 low, 1 high) | every rotation 0/90/180/270 of Clayton and Gumbel vs simulated corner frequencies; end-to-end fit of a rotated Clayton with columns swapped → corner attached to the right tickers | OK | OK |
| 12 | Kupiec POF (`backtest.py`) | LR = −2 ln[L(p)/L(x/n)], χ²(1) | binomial log-pmf; x = 0 case | 1e-10 | OK |
| 13 | Christoffersen independence (`backtest.py`) | first-order Markov LR, χ²(1) | hand transition counts + binomial likelihoods; n11 = 0 | 1e-10 | OK |
| 14 | pinball loss (`scoring.py`) | S = (1{L≤v} − α)(v − L) ≥ 0, strictly consistent for the α-quantile | sign/weight on 3 hand points; minimiser over a grid = sample quantile ≈ t₅ quantile | OK | OK |
| 15 | moving-block bootstrap (`scoring.py`) | non-circular, starts uniform on 0..n−b, b = 20, B = 2,000 | contiguous blocks; χ² test of start positions; rejection rate under H0 | OK | OK |
| 16 | bootstrap CI and p-value (`scoring.block_bootstrap_mean`) | percentile CI + centred two-sided p | all 56 saved comparisons recomputed; skewed synthetic data | see §A.2 | **caveat** |
| 17 | portfolio EWMA overlay (`ewma.py`) | σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}, init = mean r²_0..249 | `pandas.ewm(adjust=False)` on lagged r²; perturbation; saved scale = ewma/window_sd and VaR* = k·VaR | 1e-12 / 1e-6 | OK (+ caveat 17a) |
| 18 | asset-level EWMA + warm-up (experiment branch) | same recursion per ETF from its first pre-2006 return, INIT_OBS = 25 | `pandas.ewm` on the real data: max rel. dev 6.7e-16; z·σ = r; initial-value weight 1.3e-13 (SPY/EEM/TLT), 1.2e-7 (GLD) | OK | OK |
| 19 | timing / no leakage (`backtest.py`, saved results) | forecast for t uses returns < fit day ≤ t | perturbation tests (Gaussian, HS, EWMA); saved M3 file: 3,780 days 2010-12-21..2025-12-31, 181 refits on the first trading day of a month, n_obs = 1,250, window_end < date, seeds = SeedSequence([20261121, k]), ES ≥ VaR | OK | OK |
| 20 | 95 / 99 % levels and units | levels from config; losses positive; pinball ×10⁻⁴ only in tables | config + saved files | OK | OK |
| 21 | vine bound flag (`vine.pair_copula_table`) | docstring: "on (or within 1 % of) its parameter bound" | code: 1 % relative at the upper bound, but 1e-6 at the lower bound | not identical | **doc** |
| 22 | M6 feasibility (`results/m6_feasibility_metadata.json`) | `all_checks_pass` | file still says `false`; failed check: IWM 99 % marginal quantile, 0.002295 vs 0.002 tolerance, also with the Gaussian copula | preserved, threshold unchanged | known limitation |

### A.1 Expected Shortfall estimand (item 4)

The README documents the reported estimator ("ES is the mean of the window
losses that are at or above VaR"), so this is an estimand choice, not a
coding error. It differs from the quantile-integral CVaR only through the
fractional tail point: it averages k = #{L ≥ VaR} losses where CVaR uses
n(1−α) "points".

| sample | level | k (points ≥ VaR) | n(1−α) | CVaR − reported ES, mean (max) |
|---|---|---:|---:|---|
| historical simulation, 181 windows × 1,250 losses | 95 % | 63 | 62.5 | +0.28 % (+0.36 %) = +0.5 bp |
| historical simulation, 181 windows × 1,250 losses | 99 % | 13 | 12.5 | **+1.20 % (+1.73 %)** = +3.7 bp |
| Gaussian / t copula, vine, 200,000 scenarios (windows 0/90/180) | 95 % | 10,000 | 10,000 | < 1e-15 (identical) |
| Gaussian / t copula, vine, 200,000 scenarios (windows 0/90/180) | 99 % | 2,000 | 2,000 | < 1e-15 (identical) |

* The reported HS ES series and the simulated ES on the check windows were
  first reproduced exactly from the pinned data (`audit/run_audit.py`).
* For the 200,000-scenario models n(1−α) is an integer, so both definitions
  give the same number: **copula and vine ES are unaffected.**
* For historical simulation (and FHS in the exploratory branch, also 1,250
  points) the reported 99 % ES is about 1.2 % (≈ 3.9 % of the excess over
  VaR) below the conventional CVaR. So HS ES is slightly lower than CVaR
  while the copula ES equals it; descriptive HS-vs-copula ES comparisons at
  99 % are tilted by about this amount.
* **No VaR, exceedance, coverage test, pinball loss or bootstrap result uses
  ES.** ES enters only descriptive columns (mean ES, ES on exceedance days,
  realised/predicted ES ratio) and the M4 overlay (scaled identically).
* **Proposal (not applied):** either keep the estimator and state it as the
  "upper-tail sample average (k = #{L ≥ VaR̂})" in the report, or add the
  quantile-integral CVaR (`audit.alt_estimators.empirical_cvar`, tested) as a
  separately labelled column. The saved ES series were not replaced.

### A.2 Bootstrap interval vs p-value (item 16)

`block_bootstrap_mean` reports the **percentile** interval of the bootstrap
means, but the p-value from the **centred** distribution
P*(|m* − m| ≥ |m|). These are two different conventions. Both formulas are
implemented correctly, and every saved number was reproduced exactly from the
saved daily scores (56 comparisons: M3, M4, M5, M6 and the exploratory
branch; max p deviation 0, max CI deviation 5e-6 ×10⁻⁴ from CSV rounding).

* The interval that is exactly dual to the reported p-value is the
  **symmetric** interval m ± q_{0.95}(|m* − m|). The **basic** interval
  [2m − q_{0.975}, 2m − q_{0.025}] uses the same pivot m* − m. Both agree with
  the p-value's 5 % decision in all 56 comparisons. The percentile interval
  disagrees in **8 of 56**:

| comparison | level | mean ×10⁻⁴ | percentile CI (reported) | basic CI | symmetric CI | p |
|---|---|---:|---|---|---|---:|
| M5: vine − Gaussian parametric | 95 % | −0.070 | [−0.1315, +0.0056] | [−0.1451, −0.0079] | [−0.1384, −0.0010] | 0.0485 |
| M6 (6 assets): t − Gaussian copula | 99 % | +0.019 | [−0.0000, +0.0350] | [+0.0038, +0.0388] | [+0.0019, +0.0369] | 0.031 |
| M4: HS, EWMA overlay − original | 99 % | −0.534 | [−1.3630, −0.0214] | [−1.0473, +0.2944] | [−1.1913, +0.1227] | 0.099 |
| M4: Gaussian copula, overlay − original | 99 % | −0.588 | [−1.4075, −0.0826] | [−1.0940, +0.2309] | [−1.2291, +0.0525] | 0.068 |
| M4: t copula, overlay − original | 99 % | −0.614 | [−1.4278, −0.1129] | [−1.1146, +0.2003] | [−1.2474, +0.0200] | 0.0565 |
| Exp. 1: FHS − HS | 99 % | −0.621 | [−1.5063, −0.0746] | [−1.1679, +0.2638] | [−1.3518, +0.1093] | 0.074 |
| Exp. 1: filtered t − t copula | 99 % | −0.689 | [−1.5927, −0.1520] | [−1.2257, +0.2150] | [−1.4304, +0.0527] | 0.059 |
| Exp. 1: t + M4 overlay − t copula | 99 % | −0.614 | (same as M4 row) | | | 0.0565 |

* **The preregistered M3 primary result is unaffected:** t − Gaussian copula,
  99 %: +0.027 ×10⁻⁴, p = 0.0015; percentile [+0.0110, +0.0404], basic
  [+0.0143, +0.0437], symmetric [+0.0127, +0.0420] - all exclude zero. The M3
  secondary (95 %) result is also consistent under all three intervals.
* All discrepant rows are exploratory or descriptive. The README already
  states for M4 that the percentile CI and the centred p-value can disagree
  (§ M4, "the two statistics are built differently"), and the M6 row is
  reported as "[−0.000, +0.035], p = 0.031". The direction is consistent:
  for the 99 % overlay / filtering improvements the p-value is the more
  cautious statistic, so the existing text ("not significant at 5 % at 99 %")
  stands.
* **p = 0:** 4 saved comparisons have no resample as extreme as the observed
  mean. The CSVs store `0`; the README prints "<0.001". The honest bound is
  p < 1/2001 ≈ 0.0005 (`(1 + #extreme)/(B + 1)` = 0.0005). Nothing was
  rewritten; `audit.alt_estimators.format_p` gives the proposed wording.
* **Proposal (not applied, needs approval):** keep the preregistered test,
  and in the report add the symmetric (or basic) interval next to the
  percentile interval, labelled, so that the interval and the p-value use the
  same pivot. Full table: `audit/results/bootstrap_reanalysis.csv`.

### A.3 Other caveats (assumptions, not bugs)

* **17a EWMA overlay.** σ_EWMA is zero-mean, the window volatility is the
  demeaned sample sd (ddof = 1), and the scale multiplies the whole VaR
  including its −μ term. With a daily mean of ~0.04 % this is a negligible,
  documented approximation of volatility scaling.
* **Conditional coverage.** LR_cc = LR_uc (n days) + LR_ind (n − 1
  transitions) - the usual textbook combination; the first day is counted
  only in LR_uc.
* **Kendall's τ-b** is used with tied (e.g. zero) returns; with daily ETF
  returns ties are rare and the effect is negligible.
* **Bootstrap treats forecasts as fixed** (Monte Carlo error handled
  separately by the seed-sensitivity runs) - already listed in the README.

## B. Confirmed defects vs caveats

**Confirmed defects in formulas or statistical tests: none.** Every formula
in §A matches an independent analytic/scipy/brute-force reference, and every
saved number that was recomputed (HS and simulated ES, 56 bootstrap rows,
EWMA scale, protocol dates/seeds) was reproduced.

Estimand / interpretation caveats (no automatic change, reviewer decides):

1. HS ES is the upper-tail sample average, about 1.2 % below the
   quantile-integral CVaR at 99 % (0.28 % at 95 %); copula/vine ES identical
   (§A.1).
2. Percentile CI and centred p-value use different conventions; 8 of 56
   exploratory/descriptive comparisons give different 5 % decisions;
   primary result unaffected (§A.2).
3. p-values stored as 0 mean p < 1/2001 (§A.2).
4. Documentation: the vine bound flag uses 1 % at the upper bound but 1e-6 at
   the lower bound, while the docstring says "within 1 %" (item 21). Code not
   changed.
5. Known limitation kept visible: M6 feasibility `all_checks_pass = false`
   (IWM 0.002295 vs 0.002), threshold not relaxed (item 22).

## C. Unused-code removal

Tools: `ruff` (F401/F841/F811/F821, then all F rules), `vulture`
(confidence 0, every hit reviewed), `coverage` of the full test suite, and a
name-reference scan over `src/`, `tests/`, `notebooks/` on this branch **and**
`experiments/` on the exploratory branch.

**Removed** (all verified unused on main and on the exploratory branch):

| item | file | evidence |
|---|---|---|
| `FAMILY_LABELS` dict | `src/vine.py` | vulture; 0 references in main or experiment |
| `VineBoundWarning = VineFitWarning` alias | `src/vine.py` | 0 code references in main or experiment; only named in the module docstring, which now names the real class `VineFitWarning`. **The only removed public name** - easy to restore if the reviewer prefers. |
| `PCT1` formatter | `src/plots.py` | vulture; 0 references (experiment imports only `C, PCT, _shade_stress, plt`) |
| `import numpy as np` | `src/run_milestone1.py` | ruff F401 |
| `config` in `from src import config, eda` | `notebooks/01_milestone1_eda_baselines.py` | ruff F401 (notebook kept, only the import name removed) |
| `CopulaBoundWarning` in a test import | `tests/test_m6.py` | ruff F401 (the class itself is kept: used by `copula_backtest.py` and the exploratory branch) |

**Checked and kept:**

| item | why kept |
|---|---|
| `SOURCE_REPO`, `SOURCE_URL_UNPINNED` (`config.py`) | data-provenance record (which mirror, which moving URL was *not* used) |
| `PRIMARY_LEVEL` (`config.py`) | preregistration record of the primary comparison; runners hard-code 0.99 consistently |
| `is_valid_correlation` (`copula.py`) | used by tests |
| `DataAudit` fields (`data.py`) | vulture false positives; serialised via `asdict` |
| `slope, icpt` (`plots.py`) | tuple unpacking of `stats.probplot`, not dead code |
| `eda.*`, `exceedances_by_year`, error branches | uncovered by tests but called by the milestone runners / notebook |
| all `run_milestone*` scripts, notebook, figure/result generators, tests | reproduction entry points |

Vulture reported **no** unused function, method or class.

## D. Tests

Pinned environment: Python 3.13.15, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
matplotlib 3.11.2, pytest 9.1.1, pyvinecopulib 1.0.1; pinned data file
SHA-256 `8c671f64...6f67d` (verified).

| suite | passed | failed | skipped |
|---|---:|---:|---:|
| main suite on this branch (`python -m pytest`) = 101 original + 37 new audit tests | **138** | 0 | 0 |
| original 101 tests on `main` before any change (baseline) | 101 | 0 | 0 |
| exploratory branch `experiment/volatility-filtered-risk` at `af8b08c`, its own 112-test suite, run in a separate detached worktree (branch not modified) | **112** | 0 | 0 |

New tests: `tests/test_audit_formulas.py` (37) - independent checks of items
1-20 of §A and of the proposed estimators in `audit/alt_estimators.py`.
`ruff check --select F` is clean on `src/`, `tests/`, `notebooks/`, `audit/`.


## E. Checksums and reproducibility

* **108 tracked output/data/spec files** (`results/`, `figures/`,
  `data/`, `PROJECT_SPEC.md`, `README.md`, `MILESTONE5_HANDOFF.md`): SHA-256
  before the audit = after the audit, all identical. The M6 preservation
  manifest (`results/m6_preserved_outputs_manifest.json`, 68 files) also
  verifies with 0 changes.
* **Re-run from scratch** (separate worktree of this branch, same pinned
  environment and data; the committed files were not touched):
  * Milestone 1 (`run_milestone1`) and the Milestone 1 notebook: every result
    CSV/JSON byte-identical to the committed files.
  * Milestone 3 (`run_milestone3`, ~5 min): 3,780 forecast days, 181 refits,
    the same dates, windows and seeds. The comparison table
    (`m3_pinball_comparisons_oos.csv`) and the backtest summary are identical
    at the saved precision. Gaussian, HS and Gaussian-copula forecasts are
    identical; Student-t copula VaR/ES differ by at most 2.1e-7 relative,
    because the bounded Brent search for ν ends at a slightly different point
    within its own tolerance (|Δν| ≤ 2.5e-6, xatol = 1e-6; log-likelihood
    identical; exceedances 27/160 unchanged). The code on this path
    (`copula.py`, `copula_backtest.py`, `risk.py`, `scoring.py`,
    `backtest.py`, `run_milestone3.py`) is byte-identical to `main`, so this
    is floating-point/optimizer-level variation of the environment, not an
    effect of the audit. Regenerated PNGs differ byte-wise (renderer
    metadata); none were committed.
  * M2, M4, M5, M6 were not re-run (long runtimes); their saved numbers were
    checked by reproduction of the bootstrap rows (§A.2), the HS / simulated
    ES on fixed windows (§A.1) and the saved-file tests (items 17, 19).
* Nothing in `results/` or `figures/` is written by `audit/run_audit.py`; its
  outputs are in `audit/results/`.

