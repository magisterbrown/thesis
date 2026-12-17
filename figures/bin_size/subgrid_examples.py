#!/usr/bin/env python3
"""The first three subproblems of bin-sorted points; one of them wraps across a
bin-row boundary. Vector replacement for the raster panels
subgrid_cuboid_{regular,wrapping}.pdf.

Uniform points on a fine grid of N x N cells, sorted into bins of BX x BY cells as
FINUFFT does (bins indexed x fastest, input order kept inside a bin), coloured by
their position in the sorted array. A subproblem is a contiguous run of S points
of that array (red). Dashed: bounding box of its points. Solid: its subgrid, padded
by w/2 and rounded to whole cells as in get_subgrid.

The subgrid is drawn in full, including the padding that reaches beyond the edge of the
fine grid (when it is added, add_wrapped_subgrid wraps those cells to the opposite side).

Usage:
    python3 subgrid_examples.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
N, W = 32, 4                 # fine-grid cells per axis, kernel width in cells
BX, BY = 8, 8                # bin dimensions in cells
M, S, SEED = 2000, 200, 0    # points, points per subproblem


def bin_sort(pts):
    nbx = N // BX
    b = (pts[:, 0] // BX).astype(int) + nbx * (pts[:, 1] // BY).astype(int)
    return np.argsort(b, kind="stable")


def subgrid(sub):
    lo = np.ceil(sub.min(0) - W / 2)
    return lo, np.ceil(sub.max(0) - W / 2) + W


def main():
    rng = np.random.default_rng(SEED)
    raw = rng.uniform(0, N, size=(M, 2))
    pts = raw[bin_sort(raw)]                 # array order = sorted order
    # put the outermost coordinates of the shown subproblems on cell boundaries,
    # rounding inwards so no point leaves its bin; get_subgrid then adds exactly
    # w/2 on every side and the padding looks the same all round
    for k in range(3):
        sub = pts[k * S:(k + 1) * S]             # a view: edits go into pts
        for d in range(2):
            sub[np.argmin(sub[:, d]), d] = np.ceil(sub[:, d].min())
            sub[np.argmax(sub[:, d]), d] = np.floor(sub[:, d].max())
    rows = (pts[:, 1] // BY).astype(int)
    nsub = M // S

    def row_span(k):
        r = rows[k * S:(k + 1) * S]
        return r.min(), r.max()

    compact = [k for k in range(1, nsub) if row_span(k)[0] == row_span(k)[1]]
    wrapping = [k for k in range(nsub) if row_span(k)[0] != row_span(k)[1]]
    picks = []
    for k in range(3):                       # the first three subproblems
        title = f"subproblem {k + 1}"
        if row_span(k)[0] != row_span(k)[1]:
            title += ", wrapping"
        picks.append((k, title))

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    for ax, (k, title) in zip(axes, picks):
        for c in range(N + 1):
            ax.plot([c, c], [0, N], color="#e4e4e0", lw=0.3, zorder=0)
            ax.plot([0, N], [c, c], color="#e4e4e0", lw=0.3, zorder=0)
        for x in range(0, N + 1, BX):                       # bin boundaries
            ax.plot([x, x], [0, N], color="#52514e", lw=0.8, zorder=1)
        for y in range(0, N + 1, BY):
            ax.plot([0, N], [y, y], color="#52514e", lw=0.8, zorder=1)
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(M), s=6, cmap="viridis",
                        linewidths=0, zorder=2)
        sub = pts[k * S:(k + 1) * S]
        ax.scatter(sub[:, 0], sub[:, 1], s=8, color="red", linewidths=0, zorder=3)
        bmin, bmax = sub.min(0), sub.max(0)
        ax.add_patch(Rectangle(bmin, *(bmax - bmin), fill=False, ec="red", lw=1.0,
                               ls="--", zorder=4))
        lo, hi = subgrid(sub)                    # drawn in full, also beyond the grid edge
        ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec="red", lw=2.0,
                               clip_on=False, zorder=5))
        m = W / 2 + 0.5                          # room for the padding beyond the edge
        ax.set_xlim(-m, N + m)
        ax.set_ylim(-m, N + m)
        ax.set_aspect("equal")
        ax.set_xticks([0, N // 2, N])
        ax.set_yticks([0, N // 2, N])
        ax.set_xlabel("$x$ [grid cells]")
        ax.set_title(title, fontsize=11)
        ax.text(0.5, -0.24, f"({'abc'[k]})", transform=ax.transAxes,
                ha="center", va="top", fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
        print(title, "points", k * S, "to", (k + 1) * S - 1, "subgrid", lo, hi)
    axes[0].set_ylabel("$y$ [grid cells]")
    cb = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("position in the sorted point array")

    fig.savefig(HERE / "subgrid_examples.pdf", bbox_inches="tight")
    fig.savefig(HERE / "subgrid_examples.png", dpi=150, bbox_inches="tight")
    print("wrote", HERE / "subgrid_examples.pdf", "and .png")


if __name__ == "__main__":
    main()
