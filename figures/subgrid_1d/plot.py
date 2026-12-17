#!/usr/bin/env python3
"""1D sketch for the subgrid estimate (Section 4.2, Figure fig:subgrid_1d): the fine grid as a
line with a tick at every bin boundary, the first two subproblems of S_max points below it,
and braces above it over the bins each subproblem touches (3 and 4), each padded by w/2."""
import math
import pathlib
import numpy as np
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
N, B = 64, 8              # grid cells, bin size
SPAN = 22                 # S_max/rho: cells covered by one subproblem
W = 6                     # kernel width; the subgrid pads the bins by W/2 on each side
COLORS = ("tab:red", "tab:blue")


def brace(ax, x0, x1, y, color, h=0.22):
    """Curly brace from x0 to x1 opening downwards, tip at y + h."""
    s = np.linspace(0, 1, 400)
    half = 1 / (1 + np.exp(-80 * (s - 0.06))) + 1 / (1 + np.exp(-80 * (s - 0.94)))
    x = np.concatenate([x0 + s * (x1 - x0) / 2, x0 + (x1 - x0) / 2 + s * (x1 - x0) / 2])
    yy = np.concatenate([y + h / 2 * half, y + h / 2 * half[::-1]])
    ax.plot(x, yy, color=color, lw=1.2)


def main():
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    # grid line with periodic bin ticks
    ax.plot([0, N], [1, 1], color="0.2", lw=1.5)
    for x in range(N + 1):                          # one small gray tick per cell
        if x % B:
            ax.plot([x, x], [0.95, 1.05], color="0.65", lw=0.6)
    for x in range(0, N + 1, B):
        ax.plot([x, x], [0.85, 1.15], color="0.2", lw=1.2)
    ax.annotate("", xy=(N - B, 1.3), xytext=(N, 1.3),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.3"))
    ax.text(N - B / 2, 1.38, r"$b$", ha="center", va="bottom", fontsize=10)
    ax.text(N + 1, 1, "fine grid", va="center", fontsize=9, color="0.3")
    # first two subproblems and the bins they touch
    for k, c in enumerate(COLORS):
        x0, x1 = k * SPAN, (k + 1) * SPAN
        ax.plot([x0 + 0.3, x1 - 0.3], [0.4, 0.4], color=c, lw=3, solid_capstyle="butt")
        ax.text((x0 + x1) / 2, 0.22, rf"subproblem {k + 1}" "\n" r"($S_{\max}/\rho$)",
                ha="center", va="top", fontsize=9, linespacing=1.3)
        b0, b1 = math.floor(x0 / B) * B, math.ceil(x1 / B) * B
        y = 1.22 + 0.55 * k
        brace(ax, b0, b1, y, c)
        ax.text((b0 + b1) / 2, y + 0.26, f"{(b1 - b0) // B} bins", ha="center", va="bottom",
                fontsize=9.5)
        for p0 in (b0 - W / 2, b1):                 # w/2 padding at both ends
            ls = "-"
            ax.annotate("", xy=(p0, y + 0.06), xytext=(p0 + W / 2, y + 0.06),
                        arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", lw=0.9,
                                        ls=ls, color="0.3", shrinkA=0, shrinkB=0))
            ax.text(p0 + W / 4, y + 0.14, r"$w/2$", ha="center", va="bottom", fontsize=7.5)
    ax.text(N + 8, 0.5, "\n".join([r"$S_{\max}$: points per subproblem",
                                   r"$\rho$: points per cell",
                                   r"$b$: bin width in cells"]),
            ha="right", va="top", multialignment="left", fontsize=8.5, linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.75", lw=0.6))
    ax.set_xlim(-4, N + 9)
    ax.set_ylim(-0.55, 2.3)
    ax.axis("off")
    fig.savefig(HERE / "subgrid_1d.pdf", bbox_inches="tight")
    fig.savefig(HERE / "subgrid_1d.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
