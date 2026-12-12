#!/usr/bin/env python3
"""How one row of a point's kernel maps onto AVX2 registers (double precision).

A point is spread onto w cells per row. Each cell is complex, so a row is 2w
doubles; the spreader pads it to a multiple of the SIMD width (get_padding in
simd.hpp) and updates it with (2w + padding)/4 load-FMA-store triples, one per
AVX2 register of 4 doubles.

Shown for the 1D, eps = 1e-6 step of Figure sigma_sweep_1e6_1d: at sigma = 1.40
the kernel width is w = 9 (18 doubles + 2 padding = 5 registers), at
sigma = 1.45 it is w = 8 (16 doubles, no padding = 4 registers). The widths
follow theoretical_kernel_ns in src/common/kernel.cpp.

Writes simd_row.{pdf,png} next to this script.
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).parent
SIMD = 4                     # doubles per AVX2 register
EPS, TOLFAC = 1e-6, 0.18     # 1D type 1
INK, RULE = "#0b0b0b", "#52514e"
CELL_A, CELL_B = "#cfe0f3", "#9cc0e6"   # alternate cells, light blue steps
PAD = "#e4e2dd"


def width(sigma):
    return math.ceil(math.log(TOLFAC / EPS) / (math.pi * math.sqrt(1 - 1 / sigma)) + 1)


def draw_row(ax, y, sigma):
    w = width(sigma)
    lanes = 2 * w
    padded = -(-lanes // SIMD) * SIMD
    nreg = padded // SIMD
    for k in range(padded):
        if k < lanes:
            cell = k // 2
            fc = CELL_A if cell % 2 == 0 else CELL_B
            ax.add_patch(Rectangle((k, y), 1, 1, facecolor=fc, edgecolor="white", lw=1))
            ax.text(k + 0.5, y + 0.5, "re" if k % 2 == 0 else "im",
                    ha="center", va="center", fontsize=6.5, color=INK)
        else:
            ax.add_patch(Rectangle((k, y), 1, 1, facecolor=PAD, edgecolor="white",
                                   lw=1, hatch="///"))
    for c in range(w):
        ax.text(2 * c + 1, y + 1.12, f"{c}", ha="center", va="bottom",
                fontsize=6.5, color=RULE)
    for r in range(nreg):
        ax.add_patch(Rectangle((r * SIMD + 0.06, y - 0.06), SIMD - 0.12, 1.12,
                               fill=False, edgecolor=INK, lw=1.3))
    ax.text(-0.6, y + 0.45, f"$\\sigma = {sigma:.2f}$, $w = {w}$", ha="right",
            va="center", fontsize=8, color=INK)
    ax.text(padded + 0.6, y + 0.5, f"{nreg} registers\n= {nreg} load, FMA, store",
            ha="left", va="center", fontsize=8, color=INK)


def main():
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    draw_row(ax, 2.2, 1.40)
    draw_row(ax, 0.0, 1.45)
    ax.text(-0.6, 3.32, "cell", ha="right", va="bottom", fontsize=7, color=RULE)
    ax.text(-0.6, 1.12, "cell", ha="right", va="bottom", fontsize=7, color=RULE)
    ax.add_patch(Rectangle((0, -0.95), 0.9, 0.5, facecolor=PAD, edgecolor="white",
                           hatch="///"))
    ax.text(1.1, -0.7, "padding", va="center", fontsize=7, color=RULE)
    ax.add_patch(Rectangle((5.0, -0.98), 1.6, 0.56, fill=False, edgecolor=INK, lw=1.3))
    ax.text(6.8, -0.7, "one AVX2 register (4 doubles)", va="center", fontsize=7,
            color=RULE)
    ax.set_xlim(-4.2, 28.5)
    ax.set_ylim(-1.1, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    fig.savefig(HERE / "simd_row.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "simd_row.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("wrote", HERE / "simd_row.pdf")


if __name__ == "__main__":
    main()
