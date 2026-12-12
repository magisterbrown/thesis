#!/usr/bin/env python3
"""Spreading of one nonuniform point onto the nearby cells of a 2D grid.

Centre: the fine grid, one marker per cell. The point (star) is spread onto the
w x w block of cells starting at i1 = ceil(x - w/2), i2 = ceil(y - w/2), the
same indices spread_subproblem_2d_kernel computes. Each cell receives
phi(x-direction) * phi(y-direction) * strength; the colour shows that weight.
Top and right: the two 1D kernels, sampled at the w cells of each direction.
The 2D weight is their product, which is why the kernel is evaluated only 2w
times per point while w^2 cells are updated.

Kernel: the ES kernel phi(z) = exp(beta (sqrt(1 - z^2) - 1)), as in
figures/spreading_illustration/plot.py. Schematic, nothing measured.

Writes spreading_point.{pdf,png} next to this script.
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).parent

W = 7            # kernel width in cells
SIGMA = 2.0
GRID = 13        # cells shown per axis
PX, PY = 5.35, 6.6   # the point, in grid units
INK, RULE, MUTED = "#0b0b0b", "#52514e", "#b8b6b0"
POINT = "#d95f02"
CMAP = plt.cm.Blues


def es(z, beta):
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    m = np.abs(z) <= 1
    out[m] = np.exp(beta * (np.sqrt(1 - z[m] ** 2) - 1))
    return out


def main():
    beta = math.pi * W * (1 - 1 / (2 * SIGMA))
    half = W / 2
    i1, i2 = math.ceil(PX - half), math.ceil(PY - half)
    cx = np.arange(i1, i1 + W)
    cy = np.arange(i2, i2 + W)
    kx = es((cx - PX) / half, beta)
    ky = es((cy - PY) / half, beta)

    fig = plt.figure(figsize=(5.0, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4),
                          wspace=0.06, hspace=0.06,
                          left=0.11, right=0.97, bottom=0.10, top=0.97)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)

    # --- grid and the w x w block ------------------------------------------
    gx, gy = np.meshgrid(np.arange(GRID), np.arange(GRID))
    ax.plot(gx.ravel(), gy.ravel(), "o", ms=2.5, color=MUTED, zorder=1)
    for j, yv in enumerate(cy):
        for i, xv in enumerate(cx):
            wgt = kx[i] * ky[j]
            ax.add_patch(Rectangle((xv - 0.46, yv - 0.46), 0.92, 0.92,
                                   facecolor=CMAP(0.08 + 0.92 * wgt),
                                   edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((i1 - 0.5, i2 - 0.5), W, W, fill=False,
                           edgecolor=RULE, lw=1.2, zorder=3))
    ax.plot(PX, PY, marker="*", ms=14, color=POINT, mec="white", mew=1.0,
            zorder=5)
    ax.annotate("$(i_1, i_2)$", (i1, i2), xytext=(i1 - 0.4, i2 - 1.6),
                fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=RULE, lw=0.8))
    ax.set_xlim(-0.5, GRID - 0.5)
    ax.set_ylim(-0.5, GRID - 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("fine-grid cell, $x$ direction", fontsize=9)
    ax.set_ylabel("fine-grid cell, $y$ direction", fontsize=9)
    ax.tick_params(labelsize=8)

    # --- the two 1D kernels -----------------------------------------------
    t = np.linspace(PX - half, PX + half, 300)
    axt.plot(t, es((t - PX) / half, beta), color=RULE, lw=1.2)
    axt.vlines(cx, 0, kx, color=CMAP(0.75), lw=2)
    axt.plot(cx, kx, "o", ms=4, color=CMAP(0.85))
    axt.vlines(PX, 0, 1.08, color=POINT, lw=1, ls="--")
    axt.set_ylim(0, 1.35)
    axt.set_ylabel("$\\phi$", fontsize=9)
    axt.set_yticks([0, 0.5, 1])
    axt.tick_params(labelbottom=False, labelsize=8)

    t = np.linspace(PY - half, PY + half, 300)
    axr.plot(es((t - PY) / half, beta), t, color=RULE, lw=1.2)
    axr.hlines(cy, 0, ky, color=CMAP(0.75), lw=2)
    axr.plot(ky, cy, "o", ms=4, color=CMAP(0.85))
    axr.axhline(PY, color=POINT, lw=1, ls="--")
    axr.set_xlim(0, 1.12)
    axr.set_xlabel("$\\phi$", fontsize=9)
    axr.tick_params(labelleft=False, labelsize=8)

    for a in (axt, axr):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    # w brace-like label under the top panel's support
    axt.annotate("", (i1 - 0.5, 1.16), (i1 + W - 0.5, 1.16),
                 arrowprops=dict(arrowstyle="<->", color=RULE, lw=0.8))
    axt.text(i1 + W / 2 - 0.5, 1.19, f"$w = {W}$ cells", ha="center",
             va="bottom", fontsize=8, color=INK)

    fig.savefig(HERE / "spreading_point.pdf")
    fig.savefig(HERE / "spreading_point.png", dpi=200)
    print("wrote", HERE / "spreading_point.pdf")


if __name__ == "__main__":
    main()
