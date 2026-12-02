"""Fixed settings of EXPERIMENT 1 (volatility-filtered risk forecasting).

EXPLORATORY RESEARCH on branch ``experiment/volatility-filtered-risk``.
Everything here was fixed BEFORE any out-of-sample result of the experiment
was computed. Nothing may be tuned on the test period. Everything not listed
here (data file and checksum, portfolio, weights, 3,780 forecast dates,
1,250-return windows, monthly refits, levels, seeds, scenario counts, VaR/ES
estimator, bootstrap, stress periods) is inherited unchanged from
``src/config.py``.
"""

from pathlib import Path

from src import config

# --- Asset-level EWMA volatility (RiskMetrics form, zero conditional mean) ----
#   sigma^2_{i,t} = LAMBDA * sigma^2_{i,t-1} + (1 - LAMBDA) * r_{i,t-1}^2
# sigma_{i,t} uses returns strictly before day t. Same lambda as Milestone 4.
LAMBDA = config.EWMA_LAMBDA          # 0.94, fixed, not optimised

# Warm-up: the recursion runs over each ETF's full history in the pinned file,
# including the pre-2006 rows (SPY/EEM/TLT from 2004-01-02, GLD from
# 2004-11-18), which are used ONLY to initialise the volatility. Initial value
# at the asset's return position INIT_OBS: the zero-mean variance of its first
# INIT_OBS returns (all strictly earlier). INIT_OBS is short so that even GLD
# (281 pre-2006 returns) has > 250 recursions before 2006-01-04: the initial
# value then carries weight 0.94^256 ~ 1e-7 on the first calibration return.
INIT_OBS = 25
WARMUP_START = "2004-01-02"          # first row of the pinned file

# --- Models (exploratory) -----------------------------------------------------
# FHS: the 1,250 date-aligned residual vectors of the window, no resampling,
#   rescaled by the next-day EWMA volatility of each ETF (deterministic).
# Filtered copulas: empirical marginals + Gaussian / Student-t copula fitted on
#   the residual window, 200,000 residual scenarios per refit with the SAME
#   window seed as Milestone 3 (common random numbers), rescaled daily.
# The residual distribution / copula is refitted monthly (same refit days as
# Milestone 3); the volatility is updated daily, as in the Milestone 4 overlay.
N_SIM = config.COPULA_N_SIM          # 200,000
FEASIBILITY_N_SIM = 100_000
FEASIBILITY_WINDOWS = (0, 36, 72, 108, 144, 180)   # same rule as Milestone 5

# Days shown in the March-2020 table (requested; illustration only).
MARCH_2020_DAYS = ("2020-02-28", "2020-03-09", "2020-03-12", "2020-03-16", "2020-03-18")
FIGURE_ZOOM = ("2020-02-03", "2020-05-29")

# --- Paths --------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MANIFEST = RESULTS / "preserved_main_outputs_manifest.json"
