"""Milestone 6 helpers: six-asset data, data audit and the preservation manifest.

Milestone 6 is a ROBUSTNESS CHECK of the portfolio dimension. It re-runs the
Milestone 1-5 protocol unchanged on a pre-specified six-asset portfolio
(``config.M6_TICKERS`` / ``config.M6_WEIGHTS``). The four-asset portfolio
remains the main experiment; no Milestone 1-5 code path, configuration value
or result file is changed.

Data: IWM and LQD are columns of the SAME pinned source file that Milestones
1-5 use (same upstream commit, same SHA-256), so no new data source is needed.
They are validated with the same rules (``data.validate_prices``): no missing,
non-positive or non-finite prices, no fills, exact period 2006-01-03..2025-12-31.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import DataQualityError, load_prices, validate_prices
from .returns import simple_returns, weight_vector

MANIFEST = config.RESULTS_DIR / "m6_preserved_outputs_manifest.json"


def check_weights(weights=config.M6_WEIGHTS, tickers=config.M6_TICKERS) -> np.ndarray:
    """The six-asset weights: original four scaled to 80 %, IWM and LQD 10 % each."""
    w = weight_vector(tickers, weights)
    for t in config.TICKERS:
        if not np.isclose(weights[t], config.M6_ORIGINAL_SHARE * config.WEIGHTS[t]):
            raise ValueError(f"{t}: weight is not the proportionally scaled original weight.")
    if (w <= 0).any():
        raise ValueError("All weights must be positive (long-only, fixed).")
    return w


def load_m6(path=config.DATA_RAW):
    """Return (six-asset returns, six-asset prices, raw file, sha256)."""
    prices4, raw, sha = load_prices(path)
    prices6 = validate_prices(raw, config.M6_TICKERS)
    if not prices6.index.equals(prices4.index):
        raise DataQualityError("Six-asset trading calendar differs from the four-asset one.")
    if not (prices6[list(config.TICKERS)].to_numpy() == prices4.to_numpy()).all():
        raise DataQualityError("Original four price series differ between the panels.")
    rets6 = simple_returns(prices6)
    if len(prices6) != config.EXPECTED_PRICE_DATES or len(rets6) != config.EXPECTED_RETURNS:
        raise DataQualityError("Six-asset panel does not have the audited number of dates.")
    return rets6, prices6, raw, sha


def data_audit(raw: pd.DataFrame, prices: pd.DataFrame, rets: pd.DataFrame, sha: str) -> dict:
    """Quality and availability facts for every ticker of the six-asset panel."""
    per = {}
    for t in config.M6_TICKERS:
        col = raw.set_index("Date")[t]
        r = rets[t]
        per[t] = {
            "first_valid_date_in_file": str(col.first_valid_index().date()),
            "last_valid_date_in_file": str(col.last_valid_index().date()),
            "missing_prices_in_period": int(prices[t].isna().sum()),
            "nonpositive_prices_in_period": int((prices[t] <= 0).sum()),
            "zero_returns": int((r == 0).sum()),
            "longest_run_of_identical_prices": int(
                (prices[t].diff() == 0).astype(int).groupby((prices[t].diff() != 0).cumsum()).sum().max()),
            "min_return": float(r.min()), "date_min_return": str(r.idxmin().date()),
            "max_return": float(r.max()), "date_max_return": str(r.idxmax().date()),
            "abs_returns_above_20pct": int((r.abs() > 0.20).sum()),
            "annualised_volatility": float(r.std() * np.sqrt(252)),
        }
    return {
        "source_url": config.SOURCE_URL, "source_commit": config.SOURCE_COMMIT,
        "retrieval_date": config.RETRIEVAL_DATE, "sha256": sha,
        "same_file_as_milestones_1_5": sha == config.SOURCE_SHA256,
        "period": [str(prices.index[0].date()), str(prices.index[-1].date())],
        "price_dates": int(len(prices)), "returns": int(len(rets)),
        "calendar_identical_to_four_asset_panel": True,
        "all_tickers_available_before_period_start": all(
            pd.Timestamp(v["first_valid_date_in_file"]) <= pd.Timestamp(config.START_DATE)
            for v in per.values()),
        "tickers": per,
    }


# ----------------------------------------------------------------------------
# Preservation of Milestone 1-5 outputs
# ----------------------------------------------------------------------------
def normalised_sha256(path: Path) -> str:
    """SHA-256 of a file; text files are hashed with CRLF -> LF so that the
    check does not depend on git's line-ending conversion."""
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in {".csv", ".json", ".md", ".txt"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def preserved_files(root: Path = config.ROOT) -> list[Path]:
    """Every result/figure file that existed before Milestone 6 (not m6_*/fig12+)."""
    out = []
    for d in ("results", "figures"):
        for p in sorted((root / d).iterdir()):
            if p.is_file() and not p.name.startswith(("m6_", "fig12_", "fig13_")):
                out.append(p)
    return out
