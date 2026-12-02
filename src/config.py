"""Single source of truth for the experiment configuration (PROJECT_SPEC.md v1.0).

Nothing in this file may be changed to improve results. Any change to tickers,
weights, dates, window length, refit schedule or confidence levels is a change
of scientific scope and must be agreed first (PROJECT_SPEC.md, section 8).
"""

from pathlib import Path

# --- Portfolio (spec section 3) -------------------------------------------
TICKERS: tuple[str, ...] = ("SPY", "EEM", "TLT", "GLD")
WEIGHTS: dict[str, float] = {"SPY": 0.40, "EEM": 0.20, "TLT": 0.20, "GLD": 0.20}

# Price dates, inclusive. The first *return* is therefore on the second date.
START_DATE = "2006-01-03"
END_DATE = "2025-12-31"

# Expected counts from the audit recorded in the spec (section 3).
EXPECTED_PRICE_DATES = 5031
EXPECTED_RETURNS = 5030

# --- Data source -------------------------------------------------------------
# The upstream mirror is refreshed weekly and adjusted closes are back-adjusted
# after every new dividend, so the file behind the moving "main" URL changes
# over time. We therefore pin an exact upstream commit and verify a checksum.
SOURCE_REPO = "https://github.com/manisahni/marketdata"
SOURCE_COMMIT = "4621dfc553a5fa52a2e7d6093072f292f0ec47fa"  # committed 2026-11-17
SOURCE_FILE = "daily_adjclose.csv"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/manisahni/marketdata/{SOURCE_COMMIT}/{SOURCE_FILE}"
)
SOURCE_URL_UNPINNED = (
    "https://raw.githubusercontent.com/manisahni/marketdata/main/daily_adjclose.csv"
)
SOURCE_SHA256 = "8c671f6422042beee1bb4f2dd1aa380cb7f96b7529b482275fc37e53d826f67d"
RETRIEVAL_DATE = "2026-11-21"

# --- Backtest protocol (spec section 5) --------------------------------------
CALIBRATION_WINDOW = 1250          # past daily returns used in every fit
REFIT_FREQUENCY = "monthly"        # identical for all models
VAR_LEVELS: tuple[float, ...] = (0.95, 0.99)

# Quantile rule for historical simulation and empirical quantiles: numpy's
# default linear interpolation (Hyndman & Fan type 7). Fixed in advance.
QUANTILE_METHOD = "linear"

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / SOURCE_FILE
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Approximate stress periods used only as *descriptive* shading on figures.
# They are not used by any model and are not evidence of forecasting skill.
STRESS_PERIODS: tuple[tuple[str, str, str], ...] = (
    ("Global Financial Crisis", "2007-10-09", "2009-03-09"),
    ("US downgrade / euro crisis", "2011-07-22", "2011-10-03"),
    ("COVID-19 crash", "2020-02-19", "2020-03-23"),
    ("2022 rate shock", "2022-01-03", "2022-10-12"),
)

# --- Milestone 2: copula simulation (fixed before looking at any results) ----
COPULA_SEED = 20261121             # main simulation seed
COPULA_N_SIM = 200_000             # scenarios per model for reported VaR/ES
COPULA_STABILITY_REPS = 20         # independent replications for MC error
COPULA_STABILITY_N = 100_000       # scenarios per replication
COPULA_NU_BOUNDS = (2.0, 100.0)    # constrained pseudo-likelihood range for nu

# --- Milestone 3: out-of-sample copula backtest (fixed before running it) ----
# Window k (0-based refit index) uses seed SeedSequence([COPULA_SEED, k]) for
# BOTH copulas (common random numbers within a window, distinct across windows).
BOOTSTRAP_BLOCK_LENGTH = 20        # moving-block bootstrap, trading days
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261122
PRIMARY_LEVEL = 0.99               # primary comparison: 99 % VaR pinball loss, t vs Gaussian copula
# Monte Carlo seed-sensitivity check: the full copula walk-forward is re-run
# with this alternative base seed; the primary result is NOT taken from it.
SEED_SENSITIVITY_BASE = 20261121 + 1_000_000

# --- Milestone 4: common EWMA volatility overlay (robustness check) ---------
# Fixed by the review request; NOT tuned. sigma^2_t = L*sigma^2_{t-1} + (1-L)*r_{t-1}^2
EWMA_LAMBDA = 0.94
EWMA_INIT_OBS = 250   # sigma^2 at return position 250 = mean of r_0^2..r_249^2 (zero-mean)

# --- Milestone 5: Archimedean vine copula extension (EXPLORATORY) -----------
# Fixed before any vine forecast was evaluated. Nothing here may be tuned on
# out-of-sample results. Marginals, windows, refits, weights, levels, seeds and
# the bootstrap are inherited unchanged from Milestones 1-3.
VINE_FAMILIES: tuple[str, ...] = ("indep", "clayton", "gumbel", "frank")  # pyvinecopulib names
VINE_ALLOW_ROTATIONS = True        # Clayton/Gumbel at 0/90/180/270 deg; Frank covers tau<0 itself
VINE_SELECTION_CRITERION = "bic"   # pair-copula family selection
VINE_PARAMETRIC_METHOD = "mle"     # pair-copula parameter estimation
VINE_TREE_CRITERION = "tau"        # Dissmann et al. (2013): maximum spanning trees on |Kendall tau|
VINE_TREE_ALGORITHM = "mst_prim"   # deterministic
VINE_N_SIM = 200_000               # scenarios per refit in the walk-forward (same as Milestone 3)
VINE_FEASIBILITY_N_SIM = 100_000   # scenarios in the feasibility check on fixed windows
# Feasibility windows: every 36th refit window (0-based), fixed by rule, not by outcome.
VINE_FEASIBILITY_WINDOWS: tuple[int, ...] = (0, 36, 72, 108, 144, 180)
# Daily forecast illustration (fixed before the vine run). Stress days are named
# market events; calm days are the first trading day on/after 15 July of years
# that contain no listed stress period. Illustration only, not evidence.
VINE_EXAMPLE_STRESS_DAYS: tuple[str, ...] = (
    "2018-02-05", "2020-03-12", "2020-03-16", "2022-09-13", "2025-04-04")
VINE_EXAMPLE_CALM_YEARS: tuple[int, ...] = (2014, 2017, 2019, 2023)

# --- Milestone 6: portfolio-dimension robustness check (fixed before running it) --
# Six-asset portfolio, pre-specified by the research team: the original four
# weights are scaled proportionally to 80 % and IWM / LQD take 10 % each.
# NOT optimised on any result. Everything else (data file and checksum, period,
# window, refits, levels, marginals, seeds, scenario counts, vine specification,
# bootstrap, example dates) is inherited unchanged from Milestones 1-5.
# The four-asset portfolio above remains the main experiment.
M6_TICKERS: tuple[str, ...] = ("SPY", "EEM", "TLT", "GLD", "IWM", "LQD")
M6_WEIGHTS: dict[str, float] = {"SPY": 0.32, "EEM": 0.16, "TLT": 0.16, "GLD": 0.16,
                                "IWM": 0.10, "LQD": 0.10}
M6_ORIGINAL_SHARE = 0.80           # share of the portfolio kept by the original four ETFs
M6_FEASIBILITY_WINDOWS: tuple[int, ...] = VINE_FEASIBILITY_WINDOWS
