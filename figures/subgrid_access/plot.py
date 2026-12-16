#!/usr/bin/env python3
"""One-dimensional example of the subgrid access pattern during spreading.

Top: one subproblem of eight points from two bins of b = 8 cells. The bin sort
orders the points by bin but keeps the input order inside a bin, so the labels
(position in the sorted array) jump back and forth along x. The subgrid is the
union of the two bins, padded by w/2 = 2 cells on each side.

Bottom: which subgrid cells each point reads and writes, in processing order,
for a kernel of w = 4 cells. A cell is touched again after irregular numbers of
points, and some cells are touched by points far apart in the order.

No CSV: the points come from a fixed seed, so the figure is reproducible.

Usage:
    python3 plot.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
B, NBINS, W, NPTS, SEED = 8, 2, 4, 8, 26
PAD = W // 2
BIN_COLORS = ["#2a78d6", "#eb6834"]
GRID = "#52514e"


def main():
    rng = np.random.default_rng(SEED)
    x = rng.uniform(0, B * NBINS, NPTS)
    binidx = (x // B).astype(int)
    order = np.argsort(binidx, kind="stable")     # FINUFFT: by bin, input order inside
    xs, bs = x[order], binidx[order]
    ncell = B * NBINS + 2 * PAD                   # subgrid cells, padding included

    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2.4], "hspace": 0.08})

    # --- top: points on the subgrid ---------------------------------------------
    for c in range(ncell):
        pad = c < PAD or c >= ncell - PAD
        top.add_patch(Rectangle((c, 0), 1, 1, fc="#e9e9e6" if pad else "white",
                                ec=GRID, lw=0.5))
    for k in range(NBINS + 1):
        top.plot([PAD + k * B] * 2, [0, 1], color="black", lw=1.6)
    for k in range(NBINS):
        top.text(PAD + (k + 0.5) * B, 1.55, f"bin {k + 1}", ha="center", va="center",
                 fontsize=9)
    for c0 in (PAD / 2, ncell - PAD / 2):
        top.text(c0, 1.55, "padding", ha="center", va="center", fontsize=8, color=GRID)
    for i, (xi, bi) in enumerate(zip(xs, bs)):
        top.plot(PAD + xi, 0.5, "o", ms=13, mfc=BIN_COLORS[bi], mec="white", mew=1.2,
                 zorder=4)
        top.text(PAD + xi, 0.5, str(i + 1), ha="center", va="center", color="white",
                 fontsize=8, fontweight="bold", zorder=5)
    top.set_ylim(0, 1.9)
    top.axis("off")

    # --- bottom: cells touched per point in processing order ---------------------
    touches = np.zeros((NPTS, ncell), bool)
    for i, xi in enumerate(xs):
        first = int(np.ceil(PAD + xi - W / 2))     # w cells around the point
        touches[i, first:first + W] = True
    for i in range(NPTS):
        for c in range(ncell):
            bot.add_patch(Rectangle((c, i), 1, 1, ec="#d6d6d2", lw=0.5,
                                    fc=BIN_COLORS[bs[i]] if touches[i, c] else "white"))
    # one cell whose reuse is easy to follow
    # the cell whose touches lie furthest apart in the processing order
    span = [np.ptp(np.flatnonzero(touches[:, c])) if touches[:, c].sum() > 1 else -1
            for c in range(ncell)]
    col = int(np.argmax(span))
    hits = np.flatnonzero(touches[:, col])
    bot.add_patch(Rectangle((col, 0), 1, NPTS, fill=False, ec="black", lw=1.6, zorder=3))
    bot.set_xlim(0, ncell)
    bot.set_ylim(NPTS, 0)
    bot.set_yticks(np.arange(NPTS) + 0.5, [str(i + 1) for i in range(NPTS)])
    bot.set_ylabel("point, in processing order")
    bot.set_xticks(np.arange(0, ncell + 1, 4))
    bot.set_xlabel("subgrid cell")
    for s in ("top", "right"):
        bot.spines[s].set_visible(False)
    print("highlighted cell", col, "touched by points", (hits + 1).tolist())

    fig.savefig(HERE / "subgrid_access.pdf", bbox_inches="tight")
    fig.savefig(HERE / "subgrid_access.png", dpi=200, bbox_inches="tight")
    print("wrote", HERE / "subgrid_access.pdf", "and .png")


if __name__ == "__main__":
    main()
