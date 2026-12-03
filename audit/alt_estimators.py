"""PROPOSED alternative estimators for the scientific audit (issue #1).

Nothing in ``src/`` imports this module and no saved result in ``results/`` or
``figures/`` is produced by it. The functions exist only so that the audit can
quantify how much the reported numbers would change under the conventional
alternative definitions. Adopting any of them in the main pipeline needs the
reviewer's approval and a separate correction change.

1. ``empirical_cvar`` - the quantile-integral Expected Shortfall (CVaR) of the
   empirical loss distribution,

       CVaR_a = 1/(1-a) * integral_a^1 F_n^{-1}(u) du,

   which for a sample of size n gives order statistic x_(k) the weight
   |((k-1)/n, k/n] intersect (a, 1]| / (1-a). It equals the Rockafellar-Uryasev
   form  q + mean(max(L - q, 0)) / (1-a)  with q = x_(ceil(n a)), the lower
   empirical a-quantile.

2. ``bootstrap_intervals`` - re-uses *exactly* the resampling of
   ``src.scoring.block_bootstrap_mean`` (same generator, same block draws, so
   the same bootstrap means) and reports, next to the original percentile
   interval and centred p-value, the basic (reverse-percentile) interval and the
   symmetric interval that is the exact inversion of the reported p-value.
"""

from __future__ import annotations

import numpy as np

from src import config
from src.scoring import moving_block_indices


def empirical_cvar(losses, level: float) -> float:
    """Quantile-integral CVaR of the empirical distribution of ``losses``."""
    x = np.sort(np.asarray(losses, dtype=float))
    if x.ndim != 1 or not np.isfinite(x).all() or x.size == 0:
        raise ValueError("Losses must be a finite, non-empty 1-D array.")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1).")
    n = x.size
    k = np.arange(1, n + 1)
    w = np.clip(k / n - np.maximum((k - 1) / n, level), 0.0, None)
    return float(w @ x / (1.0 - level))


def rockafellar_uryasev(losses, level: float, q: float) -> float:
    """q + mean(max(L - q, 0)) / (1 - a). Equals CVaR when q is an a-quantile,
    and is >= CVaR for any other q (it is the RU minimisation objective)."""
    l = np.asarray(losses, dtype=float)
    return float(q + np.mean(np.maximum(l - q, 0.0)) / (1.0 - level))


def bootstrap_intervals(
    d,
    block: int = config.BOOTSTRAP_BLOCK_LENGTH,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict:
    """Original and alternative bootstrap summaries from one set of resamples.

    * ``ci_percentile``: [q_{a/2}(m*), q_{1-a/2}(m*)] (as reported so far).
    * ``ci_basic``: [2m - q_{1-a/2}(m*), 2m - q_{a/2}(m*)] (pivot m* - m).
    * ``ci_symmetric``: m -/+ q_{1-a}(|m* - m|); zero lies outside it exactly
      when the reported centred p-value is below alpha (up to resampling ties).
    * ``p_value``: P*(|m* - m| >= |m|), identical to the original routine.
    * ``p_plus_one``: (1 + #extreme) / (B + 1), never zero.
    """
    d = np.asarray(d, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("Score differences must be finite.")
    n = d.size
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for b in range(n_resamples):
        means[b] = d[moving_block_indices(n, block, rng)].mean()
    m = float(d.mean())
    dev = means - m
    n_extreme = int(np.sum(np.abs(dev) >= abs(m)))
    lo_p, hi_p = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    c = float(np.quantile(np.abs(dev), 1 - alpha))
    p = n_extreme / n_resamples
    return {
        "n": n, "mean_diff": m, "boot_se": float(means.std(ddof=1)),
        "ci_percentile": (float(lo_p), float(hi_p)),
        "ci_basic": (float(2 * m - hi_p), float(2 * m - lo_p)),
        "ci_symmetric": (m - c, m + c),
        "p_value": p, "n_extreme": n_extreme,
        "p_plus_one": (1 + n_extreme) / (n_resamples + 1),
        "p_display": format_p(n_extreme, n_resamples),
        "block_length": block, "n_resamples": n_resamples, "seed": seed,
    }


def format_p(n_extreme: int, n_resamples: int) -> str:
    """Honest text for a bootstrap p-value: never claims an exact zero."""
    if n_extreme == 0:
        return f"< 1/{n_resamples + 1} (~{1 / (n_resamples + 1):.4f})"
    return f"{n_extreme / n_resamples:.4f}"
