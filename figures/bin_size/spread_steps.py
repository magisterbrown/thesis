#!/usr/bin/env python3
"""Spreading one subproblem: load its points, spread them into the subgrid, add it.

Two rectangles: the subgrid buffer of one subproblem (red) and the fine grid
(black). The points of the subproblem are first loaded from the point vector
(1), then every point is spread into the subgrid with fused multiply-adds over
the w x w cells under its kernel (2), and finally the subgrid is added to the
fine grid at its offset (3). The subgrid is the bounding box of the points
extended by w/2 on every side, rounded to whole cells as in FINUFFT get_subgrid.
Every shape is a rectangle: the points are drawn as small numbered squares.

Usage:
    python3 spread_steps.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
N, W, VW = 32, 8, 4              # fine-grid cells per axis, kernel width, SIMD lanes
BETA = 0.5                       # kernel exp(BETA w (sqrt(1 - z^2) - 1)); wider than
                                 # FINUFFT's 2.3 so that the outer weights stay visible
SUB = 5                          # points in the subproblem
Z = None                         # enlargement of the subgrid drawing, set so that
                                 # the subgrid is drawn as large as the fine grid
RED, GREY = "red", "#9a9a96"


def squares(ax, xy, size, z=6, label=True):
    """Numbered red squares centred on xy."""
    for i, (x, y) in enumerate(xy):
        ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, fc=RED,
                               ec="white", lw=1.0, zorder=z))
        if label:
            ax.text(x, y, str(i + 1), ha="center", va="center", color="white",
                    fontsize=7, fontweight="bold", zorder=z + 1)


def arrow(ax, a, b, text, dx=0.0, dy=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2,
                                 color="black", zorder=8))
    mx, my = (a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy
    ax.text(mx, my, text, ha="center", va="center", fontsize=9, zorder=9,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))


def main():
    # a sorted subproblem: its points lie close together on the fine grid
    # integer coordinates: each point sits at the center of its w x w kernel footprint,
    # and the subgrid adds exactly w/2 cells on every side of the points
    pts = np.array([[17.0, 17.0], [23.0, 19.0], [19.0, 21.0], [22.0, 16.0], [20.0, 15.0]])
    lo = np.ceil(pts.min(0) - W / 2)
    hi = np.ceil(pts.max(0) - W / 2) + W
    size = (hi - lo).astype(int)
    m = 1                                      # fine-grid cells shown around the subgrid
    T = size.max() + 2 * m                     # cells across the drawn neighborhood
    Z = N / T                                  # subgrid zoomed in, neighborhood as large as the fine grid
    left = (T - size) // 2                     # margin cells left of and below the subgrid
    gx0 = N + 10.0                             # where the fine grid is drawn

    fig, ax = plt.subplots(figsize=(6.2, 6.2))

    # point vector: the subproblem is a run of SUB entries
    vy, n_vec, first, c = N + 34.5, 12, 3, 3.0
    for k in range(n_vec):
        own = first <= k < first + SUB
        ax.add_patch(Rectangle((k * c, vy), c, c, fc="#fbe3e3" if own else "white",
                               ec="black", lw=0.6, zorder=2))
        if not own:
            ax.add_patch(Rectangle((k * c + 1.2, vy + 1.2), 0.6, 0.6, fc=GREY,
                                   ec="none", zorder=3))
    squares(ax, np.array([[(first + i) * c + c / 2, vy + c / 2] for i in range(SUB)]), 2.2)
    ax.text(n_vec * c + 0.6, vy + c / 2, "point vector", va="center", fontsize=9)

    # subgrid buffer, drawn enlarged by Z inside an N x N neighborhood, twice: after
    # the first two points are spread (intermediate step) and after all of them
    sx0, sy0 = Z * left
    local = pts - lo
    zc = (np.arange(W) + 0.5 - W / 2) / (W / 2)
    ph = np.exp(BETA * W * (np.sqrt(1 - zc ** 2) - 1))

    def weights(idx):
        """Sum of the kernel weights phi(x) phi(y) of the points idx, cell by cell."""
        acc = np.zeros(size)
        for x, y in local[idx]:
            c0 = int(np.ceil(x - W / 2)), int(np.ceil(y - W / 2))
            acc[c0[0]:c0[0] + W, c0[1]:c0[1] + W] += np.outer(ph, ph)
        return acc

    full = weights(list(range(SUB)))
    scale = 0.85 / full.max()

    def draw_subgrid(x0, idx, label):
        for k in range(T + 1):
            ax.plot([x0 + Z * k] * 2, [0, N], color="#e4e4e0", lw=0.5, zorder=0)
            ax.plot([x0, x0 + N], [Z * k] * 2, color="#e4e4e0", lw=0.5, zorder=0)
        for k in range(size[0] + 1):
            ax.plot([x0 + sx0 + Z * k] * 2, [sy0, sy0 + Z * size[1]], color="#c8c8c4",
                    lw=0.5, zorder=0)
        for k in range(size[1] + 1):
            ax.plot([x0 + sx0, x0 + sx0 + Z * size[0]], [sy0 + Z * k] * 2,
                    color="#c8c8c4", lw=0.5, zorder=0)
        shade = scale * weights(idx)
        for i in range(size[0]):
            for j in range(size[1]):
                if shade[i, j] > 0:
                    ax.add_patch(Rectangle((x0 + sx0 + Z * i, sy0 + Z * j), Z, Z, fc=RED,
                                           alpha=shade[i, j], ec="none", zorder=1))
        ax.add_patch(Rectangle((x0 + sx0, sy0), *(size * Z), fill=False, ec=RED, lw=2.0,
                               zorder=4))
        for x, y in local[idx]:                # w x w spreading area of each point
            c0 = np.ceil(np.array([x, y]) - W / 2)
            ax.add_patch(Rectangle((x0 + sx0 + Z * c0[0], sy0 + Z * c0[1]), Z * W, Z * W,
                                   fill=False, ec="0.4", lw=1.0, ls=(0, (4, 2)), zorder=3))
        squares(ax, local[idx] * Z + [x0 + sx0, sy0], 2.4)
        for t, i in zip(ax.texts[-len(idx):], idx):
            t.set_text(str(i + 1))
        ax.text(x0 + N / 2, -1.4, label, ha="center", va="top", fontsize=9)

    draw_subgrid(0.0, list(range(SUB)), "subgrid")
    shade = scale * full

    # fine grid on the right, with the subgrid at its offset
    for k in range(N + 1):
        ax.plot([gx0 + k] * 2, [0, N], color="#ececea", lw=0.3, zorder=0)
        ax.plot([gx0, gx0 + N], [k, k], color="#ececea", lw=0.3, zorder=0)
    ax.add_patch(Rectangle((gx0, 0), N, N, fill=False, ec="black", lw=1.0, zorder=2))
    # a copy of the subgrid at its offset, at the scale of the fine grid
    for i in range(size[0]):
        for j in range(size[1]):
            if shade[i, j] > 0:
                ax.add_patch(Rectangle((gx0 + lo[0] + i, lo[1] + j), 1, 1, fc=RED,
                                       alpha=shade[i, j], ec="none", zorder=1))
    ax.add_patch(Rectangle((gx0 + lo[0], lo[1]), *(hi - lo), fill=False,
                           ec=RED, lw=1.5, zorder=4))
    ax.text(gx0 + N / 2, -1.4, "fine grid", ha="center", va="top", fontsize=9)

    # one point spread: its w x w kernel weights, phi(x) phi(y), shown above the subgrid
    D, k = 1.8, 1                               # cell size of the zoom, point shown
    ox, oy = N / 2 - W * D / 2, N + 5.0         # lower-left corner of its w x w cells
    z = (np.arange(W) + 0.5 - W / 2) / (W / 2)  # cell centers relative to the point
    phi = np.exp(BETA * W * (np.sqrt(1 - z ** 2) - 1))
    for i in range(W):
        for j in range(W):
            ax.add_patch(Rectangle((ox + i * D, oy + j * D), D, D, fc=RED,
                                   alpha=0.1 + 0.75 * phi[i] * phi[j], ec="#c8c8c4", lw=0.5,
                                   zorder=1))
    ax.add_patch(Rectangle((ox, oy), W * D, W * D, fill=False, ec="0.35", lw=0.8, zorder=2))
    u = np.linspace(-1, 1, 101)
    f = np.exp(BETA * W * (np.sqrt(1 - u ** 2) - 1))
    H = 3.2                                     # height of the kernel profiles
    ax.plot(ox + (u + 1) * W * D / 2, oy + W * D + 0.6 + H * f, color=RED, lw=1.2)
    ax.plot(ox - 0.6 - H * f, oy + (u + 1) * W * D / 2, color=RED, lw=1.2)
    ax.text(ox + W * D / 2, oy + W * D + H + 1.2, r"$\varphi(x)$", ha="center",
            va="bottom", fontsize=9)
    ax.text(ox - H - 1.0, oy + W * D / 2, r"$\varphi(y)$", ha="right", va="center",
            fontsize=9)
    # the point being spread runs over the points 1 to 5 of the subproblem
    pw = 2.4
    ax.add_patch(Rectangle((ox + W * D / 2 - pw / 2, oy + W * D / 2 - 1.2), pw, 2.4,
                           fc=RED, ec="white", lw=1.0, zorder=6))
    ax.text(ox + W * D / 2, oy + W * D / 2, r"$\mathbf{n}$", ha="center", va="center",
            color="white", fontsize=8, zorder=7)
    ax.text(ox + W * D / 2 + 5.0, oy + W * D + H + 4.6, r"$n \in \{1, \dots, 5\}$", ha="left",
            va="center", fontsize=9)
    # SIMD inner loop: one row of w cells is one vector register; it is loaded,
    # updated with one FMA by the broadcast c phi(y_j) times the vector phi(x), and stored
    jr = W - 2                                  # row shown, clear of the point
    # rows are processed from the top: those above the current register are hatched
    for j in range(jr + 1, W):
        ax.add_patch(Rectangle((ox, oy + j * D), W * D, D, fill=False, ec="0.35",
                               hatch="////", lw=0, zorder=2))
    ax.add_patch(Rectangle((ox, oy + jr * D), VW * D, D, fill=False, ec="0.35",
                           hatch="////", lw=0, zorder=2))   # the register being processed
    ax.add_patch(Rectangle((ox, oy + jr * D), VW * D, D, fill=False, ec="black", lw=1.6,
                           zorder=5))
    L, sx, top = 3.0, ox + W * D + 10.0, oy + W * D + 1.0
    rows = (("load", [f"$g_{i}$" for i in range(VW)], "white"),
            ("FMA", [rf"$\varphi_{i}$" for i in range(VW)], None),
            ("store", [f"$g_{i}'$" for i in range(VW)], "white"))
    for r, (name, lanes, fc) in enumerate(rows):
        y = top - r * (L + 1.6) - L
        for i, t in enumerate(lanes):
            a = 0.1 + 0.75 * phi[i] * phi[jr] if fc is None else 1.0
            ax.add_patch(Rectangle((sx + i * L, y), L, L, fc=RED if fc is None else fc,
                                   alpha=a, ec="black", lw=0.6, zorder=3))
            ax.add_patch(Rectangle((sx + i * L, y), L, L, fill=False, ec="black",
                                   lw=0.6, zorder=4))
            ax.text(sx + (i + 0.5) * L, y + L / 2, t, ha="center", va="center",
                    fontsize=7, zorder=5)
        ax.text(sx - 0.8, y + L / 2, name, ha="right", va="center", fontsize=8)
    ax.plot([ox + VW * D, sx - 6.2], [oy + (jr + 0.5) * D, top - L / 2],
            color="black", lw=0.8, ls="--", zorder=6)
    ax.text(sx + VW * L / 2, top + 0.6, "one SIMD register", ha="center", va="bottom",
            fontsize=8)

    # steps
    # one arrow per point from the vector, converging on the point n: a triangle
    apex = (ox + W * D / 2, oy + W * D + H + 3.6)
    join = (apex[0], apex[1] + 2.0)             # the lines meet here, one arrowhead
    for i in range(SUB):
        ax.plot([(first + i) * c + c / 2, join[0]], [vy - 0.2, join[1]], color="0.6",
                lw=0.9, zorder=5)
    ax.fill([first * c + c / 2, (first + SUB - 1) * c + c / 2, join[0]],
            [vy - 0.2, vy - 0.2, join[1]], color="0.6", alpha=0.25, lw=0, zorder=4)
    ax.add_patch(FancyArrowPatch(join, apex, arrowstyle="-|>", mutation_scale=10, lw=0.9,
                                 color="0.6", zorder=5))
    ax.text(apex[0] - 9.0, (vy + apex[1]) / 2, "1. load points", ha="center",
            va="center", fontsize=9, zorder=9)
    # one arrow per point n into the subgrid
    for i in range(SUB):
        t = local[i] * Z + [sx0, sy0]
        ax.add_patch(FancyArrowPatch((ox + W * D / 2, oy - 0.3), (t[0], t[1] + 1.3),
                                     arrowstyle="-|>", mutation_scale=10, lw=0.9,
                                     color="0.6", zorder=5))
    ax.text(ox + W * D / 2 + 3.0, N + 2.6, "2. FMA into subgrid", ha="left", va="center",
            fontsize=9, zorder=9, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
    arrow(ax, (N + 0.4, N / 2),
          (gx0 + lo[0] - 0.2, lo[1] + (hi - lo)[1] / 2), "")
    ax.text((N + gx0) / 2 + 0.2, N / 2 + 1.0, "3. add\nto grid", ha="center", va="bottom",
            fontsize=9, zorder=9)

    ax.set_xlim(-0.5, gx0 + N + 0.5)
    ax.set_ylim(-4, vy + c + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.savefig(HERE / "spread_steps.pdf", bbox_inches="tight")
    fig.savefig(HERE / "spread_steps.png", dpi=150, bbox_inches="tight")
    print("wrote", HERE / "spread_steps.pdf", "subgrid", lo, hi)


if __name__ == "__main__":
    main()
