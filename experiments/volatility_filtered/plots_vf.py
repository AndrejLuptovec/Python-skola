"""Figure for EXPERIMENT 1 (uses the main project's figure style, read-only)."""

from __future__ import annotations

import matplotlib.ticker
import numpy as np
import pandas as pd

from src.plots import C, PCT, _shade_stress, plt

from . import settings as S

STYLE = {  # key: (label, colour, linestyle, width)
    "tcop": ("Student-t copula (original)", C["aqua"], (0, (4, 2)), 1.4),
    "tcop_ewma": ("t copula + portfolio EWMA overlay (M4)", C["orange"], "-", 1.2),
    "fhs": ("Filtered historical simulation (new)", C["yellow"], "-", 1.2),
    "ftcop": ("Filtered Student-t copula (new)", C["blue"], "-", 1.6),
}


def fig_var_vs_losses(fc: pd.DataFrame, loss: pd.Series, march: pd.DataFrame, path):
    """Realised portfolio losses vs original and volatility-filtered 99 % VaR forecasts."""
    loss = loss.reindex(fc.index)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.8), gridspec_kw={"height_ratios": [1, 1.35]})
    ax = axes[0]
    _shade_stress(ax, fc.index[0], fc.index[-1])
    ax.plot(loss.index, loss, color=C["muted"], lw=0.45, label="Realised portfolio loss")
    for m in ("tcop", "ftcop"):
        name, c, ls, lw = STYLE[m]
        v = fc[f"{m}_var_99"]
        ax.plot(v.index, v, color=c, ls=ls, lw=lw * 0.8,
                drawstyle="steps-post" if m == "tcop" else "default",
                label=f"{name} 99 % VaR ({int((loss > v).sum())} exceedances)")
    ax.set_ylim(-0.02, 0.10)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Daily portfolio loss")
    ax.set_title("A. 99 % one-day VaR, 2010-12-21 … 2025-12-31  [OUT-OF-SAMPLE; exploratory research]")
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    ax = axes[1]
    lo, hi = map(pd.Timestamp, S.FIGURE_ZOOM)
    sl = slice(lo, hi)
    _shade_stress(ax, lo, hi)
    l = loss.loc[sl]
    ax.bar(l.index, l, width=0.8, color=np.where(l > fc.loc[sl, "tcop_var_99"], C["ink2"], C["axis"]),
           label="Realised loss (dark = above the original t-copula VaR)")
    for m, (name, c, ls, lw) in STYLE.items():
        v = fc.loc[sl, f"{m}_var_99"]
        ax.plot(v.index, v, color=c, ls=ls, lw=lw + 0.4,
                drawstyle="steps-post" if m == "tcop" else "default",
                label=f"{name} ({int((l > v).sum())} exceedances in panel)")
    lines = ["99 % VaR made the day before  |  loss",
             "date     t cop.  +M4   FHS   filt. t |  loss"]
    for r in march.itertuples():
        d = pd.Timestamp(r.date)
        lines.append(f"{d:%d %b}  {r.tcop_VaR99:5.1%} {r.tcop_ewma_VaR99:5.1%} {r.fhs_VaR99:5.1%} "
                     f"{r.ftcop_VaR99:6.1%}  | {r.realised_loss:5.1%}")
    ax.text(0.01, 0.03, "\n".join(lines), transform=ax.transAxes, fontsize=7.2, family="monospace",
            va="bottom", ha="left", color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.4", fc=C["surface"], ec=C["axis"], lw=0.6))
    ax.axhline(0, color=C["axis"], lw=0.8)
    ax.set_ylim(-0.065, 0.11)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Daily portfolio loss")
    ax.set_title("B. Zoom Feb-May 2020: each VaR was made before the day (illustration only)")
    ax.legend(loc="upper right", fontsize=7.5)
    fig.suptitle("Realised Portfolio Losses vs Original and Volatility-Filtered 99% VaR Forecasts",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
