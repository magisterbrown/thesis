#!/usr/bin/env python3
"""SIMD Horner evaluation with the even/odd split, for 5 coefficients.

Four polynomials p0..p3 (one per lane of an AVX2 register of doubles) are
evaluated at the same z = 2. Coefficients are stored transposed, one row per
power, so one load fetches the same coefficient of all four polynomials.
The even chain (rows 0, 2, 4) and the odd chain (rows 1, 3) advance in z^2
independently; the last step gives p(z) = E + zO and, for free, p(-z) = E - zO.
This is the scheme of evaluate_kernel_vector in FINUFFT's simd.hpp for nc = 5.

Writes simd_horner.{pdf,png} next to this script.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = pathlib.Path(__file__).parent
INK, RULE = "#0b0b0b", "#52514e"
EVEN, ODD, OUT, ZC = "#cfe0f3", "#fbe0c8", "#d4ecd5", "#ecebe7"
CW, CH = 0.62, 0.55   # lane box size

ROWS = np.array([[1, 2, 0, 1],    # z^4
                 [0, 1, 1, 0],    # z^3
                 [1, 0, 2, 1],    # z^2
                 [2, 1, 0, 0],    # z^1
                 [1, 1, 1, 3]])   # z^0
Z = 2.0


def reg(ax, x, y, vals, fc, label=None, lw=1.2):
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x + i * CW, y), CW, CH, facecolor=fc,
                               edgecolor="white", lw=1))
        ax.text(x + (i + 0.5) * CW, y + CH / 2, f"{v:g}", ha="center",
                va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((x, y), 4 * CW, CH, fill=False, edgecolor=INK, lw=lw))
    if label:
        ax.text(x - 0.12, y + CH / 2, label, ha="right", va="center",
                fontsize=7.5, color=INK)


def arrow(ax, p, q, text=None, off=(0, 0), ls="-", color=RULE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8,
                                 lw=0.9, color=color, ls=ls,
                                 shrinkA=2, shrinkB=2))
    if text:
        mx, my = (p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1]
        ax.text(mx, my, text, fontsize=7, color=RULE, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def main():
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    W = 4 * CW

    # --- coefficient table -------------------------------------------------
    tx = 0.9
    ax.text(tx + W / 2, 6.35, "coefficients (transposed)", ha="center",
            fontsize=8, color=INK)
    for i in range(4):
        ax.text(tx + (i + 0.5) * CW, 5.85, f"$p_{i}$", ha="center", fontsize=7.5,
                color=RULE)
    row_y = {}
    for k in range(5):
        y = 5.0 - k * 0.8
        row_y[k] = y
        reg(ax, tx, y, ROWS[k], EVEN if k % 2 == 0 else ODD,
            label=f"row {k}  $z^{4 - k}$")

    # --- chains ------------------------------------------------------------
    ex, ox = 5.2, 9.0
    ax.text(ex + W / 2, 6.35, "even chain $E(z^2)$", ha="center", fontsize=8,
            color=INK)
    ax.text(ox + W / 2, 6.35, "odd chain $O(z^2)$", ha="center", fontsize=8,
            color=INK)

    z2 = Z * Z
    e0, o0 = ROWS[0], ROWS[1]
    e1, o1 = e0 * z2 + ROWS[2], o0 * z2 + ROWS[3]
    e2 = e1 * z2 + ROWS[4]
    p_plus = o1 * Z + e2
    p_minus = e2 - o1 * Z

    ys = [5.0, 3.6, 2.2]
    reg(ax, ex, ys[0], e0, EVEN)
    reg(ax, ox, ys[0], o0, ODD)
    reg(ax, ex, ys[1], e1, EVEN)
    reg(ax, ox, ys[1], o1, ODD)
    reg(ax, ex, ys[2], e2, EVEN)

    # loads: the first register of each chain is a plain load of its row
    ax.text(ex + W / 2, ys[0] + CH + 0.12, "load row 0", ha="center", fontsize=7,
            color=RULE)
    ax.text(ox + W / 2, ys[0] + CH + 0.12, "load row 1", ha="center", fontsize=7,
            color=RULE)

    # chain steps
    arrow(ax, (ex + W / 2, ys[0]), (ex + W / 2, ys[1] + CH),
          "fma(E, $z^2$, row 2)", off=(0, 0))
    arrow(ax, (ox + W / 2, ys[0]), (ox + W / 2, ys[1] + CH),
          "fma(O, $z^2$, row 3)", off=(0, 0))
    arrow(ax, (ex + W / 2, ys[1]), (ex + W / 2, ys[2] + CH),
          "fma(E, $z^2$, row 4)", off=(0, 0))

    # parallel marker
    ax.annotate("", (ox - 0.15, 4.3), (ex + W + 0.15, 4.3),
                arrowprops=dict(arrowstyle="<->", color="#2a78d6", lw=0.9))
    ax.text((ex + W + ox) / 2, 4.42, "in parallel", ha="center", fontsize=7,
            color="#2a78d6")

    # --- outputs -----------------------------------------------------------
    py = 0.55
    px1, px2 = 5.2, 9.0
    reg(ax, px1, py, p_plus, OUT, lw=1.6)
    reg(ax, px2, py, p_minus, OUT, lw=1.6)
    ax.text(px1 + W / 2, py - 0.32, "$p(z) = E + z\\,O$   fma", ha="center",
            fontsize=7.5, color=INK)
    ax.text(px2 + W / 2, py - 0.32, "$p(-z) = E - z\\,O$   fnma", ha="center",
            fontsize=7.5, color=INK)
    arrow(ax, (ex + W / 2, ys[2]), (px1 + W / 2, py + CH))
    arrow(ax, (ex + W / 2, ys[2]), (px2 + W / 2 - 0.3, py + CH))
    arrow(ax, (ox + W / 2, ys[1]), (px2 + W / 2, py + CH))
    arrow(ax, (ox + W / 2, ys[1]), (px1 + W / 2 + 0.3, py + CH))

    # z box
    reg_z = [Z] * 4
    reg(ax, tx, 0.95, reg_z, ZC, label="$z$")
    reg(ax, tx, 0.15, [z2] * 4, ZC, label="$z^2$")

    ax.set_xlim(-0.6, 12.0)
    ax.set_ylim(-0.1, 6.7)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(HERE / "simd_horner.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "simd_horner.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("wrote", HERE / "simd_horner.pdf", p_plus, p_minus)


if __name__ == "__main__":
    main()
