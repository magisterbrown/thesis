#!/usr/bin/env python3
"""Subgrid of an unsorted subproblem: the first five points of the array.

Uniform points on a fine grid of N x N cells, in grey. Without sorting the array is in input order, so the first five
points (red, numbered by position) lie far apart; for legibility they are pulled
towards their mean by the factor SHRINK. Their subgrid is built as in
FINUFFT: the bounding box of the points, extended by half the kernel width w/2 on
every side and rounded to whole cells exactly as get_subgrid does. The padding is not
periodic, so the subgrid may reach past the edge of the fine grid; add_wrapped_subgrid
wraps those cells around to the opposite side when the subgrid is added.

The subgrid is drawn cropped to the fine grid: the cells it has beyond the edge
wrap around to the opposite side when it is added (add_wrapped_subgrid).

Usage:
    python3 subgrid_cuboid_unsorted.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
N, W = 32, 4                     # fine-grid cells per axis, kernel width in cells
M, SUB, SEED = 2000, 5, 0        # points, subproblem size (first SUB points)
SHRINK = 0.85                    # how far the first SUB points are pulled together


def main():
    rng = np.random.default_rng(SEED)
    pts = rng.uniform(0, N, size=(M, 2))       # unsorted: array order = input order
    # pull the first SUB points towards their mean, so the subgrid does not fill the
    # whole panel; they stay random and unsorted, only somewhat closer together
    c = pts[:SUB].mean(0)
    pts[:SUB] = c + SHRINK * (pts[:SUB] - c)
    # put the outermost coordinates on cell boundaries, so the rounding in get_subgrid
    # adds exactly w/2 on every side and the padding looks the same all round
    for d in range(2):
        for k in (np.argmin(pts[:SUB, d]), np.argmax(pts[:SUB, d])):
            pts[k, d] = np.round(pts[k, d])
    sub = pts[:SUB]

    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    for k in range(N + 1):                      # fine-grid cells
        ax.plot([k, k], [0, N], color="#d6d6d2", lw=0.4, zorder=0)
        ax.plot([0, N], [k, k], color="#d6d6d2", lw=0.4, zorder=0)
    ax.scatter(pts[SUB:, 0], pts[SUB:, 1], s=7, color="#9a9a96", linewidths=0, zorder=1)
    ax.add_patch(Rectangle((0, 0), N, N, fill=False, ec="black", lw=1.0, zorder=2))

    # FINUFFT get_subgrid: offset = ceil(min - w/2), last cell = ceil(max - w/2) + w - 1
    lo = np.ceil(sub.min(0) - W / 2)
    hi = np.ceil(sub.max(0) - W / 2) + W
    lo, hi = np.maximum(lo, 0), np.minimum(hi, N)      # drawn cropped to the grid
    ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec="red", lw=2.0, zorder=4))
    bmin, bmax = sub.min(0), sub.max(0)        # bounding box of the points alone
    ax.add_patch(Rectangle(bmin, *(bmax - bmin), fill=False, ec="red", lw=1.0,
                           ls="--", zorder=4))

    ax.scatter(sub[:, 0], sub[:, 1], s=110, color="red", ec="white", linewidths=1,
               zorder=6)
    for i, (x, y) in enumerate(sub):
        ax.text(x, y, str(i + 1), ha="center", va="center", color="white",
                fontsize=7, fontweight="bold", zorder=7)

    m = 0.5
    ax.set_xlim(-m, N + m)
    ax.set_ylim(-m, N + m)
    ax.set_aspect("equal")
    ax.set_xticks([0, N // 2, N])
    ax.set_yticks([0, N // 2, N])
    ax.set_xlabel("$x$ [grid cells]")
    ax.set_ylabel("$y$ [grid cells]")
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.savefig(HERE / "subgrid_cuboid_unsorted.pdf", bbox_inches="tight")
    fig.savefig(HERE / "subgrid_cuboid_unsorted.png", dpi=150, bbox_inches="tight")
    print("wrote", HERE / "subgrid_cuboid_unsorted.pdf", "and .png", "subgrid", lo, hi)


if __name__ == "__main__":
    main()
