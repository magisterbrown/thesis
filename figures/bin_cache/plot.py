#!/usr/bin/env python3
"""Spreading cost against the bin dimensions: L1d and L2 miss rates (left axis)
and spreading cycles (right axis, log scale).

Data: the former Table tab:spread_l2 of Chapter 5 -- 2D, 1 GiB, unit density,
bin b_x x b_y from 4x1 to 1024x256. "/L1d" and "/L2" are the padded bin of
Equation padded_bin divided by the cache size; the dotted lines mark where the
padded bin outgrows L1d and L2.

Writes bin_cache.{pdf,png} next to this script.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
MISS1, MISS2, CYC = "#2a78d6", "#7b3fb5", "#f0a202"

# bin, padded bin / L1d, padded bin / L2, Gcycles, L1 miss rate, L2 miss rate
ROWS = [
    ("4×1", 0.04, 0.01, 3.70, 0.086, 0.083),
    ("8×2", 0.07, 0.01, 3.83, 0.058, 0.055),
    ("16×4", 0.12, 0.02, 3.97, 0.031, 0.041),
    ("32×8", 0.29, 0.04, 4.03, 0.037, 0.033),
    ("48×12", 0.51, 0.06, 4.05, 0.062, 0.031),
    ("64×16", 0.80, 0.10, 4.04, 0.057, 0.030),
    ("96×24", 1.56, 0.19, 4.25, 0.260, 0.033),
    ("128×32", 2.57, 0.32, 4.51, 0.404, 0.036),
    ("192×48", 5.34, 0.67, 5.80, 0.551, 0.078),
    ("256×64", 9.12, 1.14, 8.18, 0.613, 0.157),
    ("384×96", 19.7, 2.46, 9.38, 0.631, 0.400),
    ("512×128", 34.2, 4.28, 9.82, 0.659, 0.505),
    ("768×192", 75.3, 9.41, 16.07, 0.668, 0.590),
    ("1024×256", 132.4, 16.5, 55.55, 0.686, 0.634),
]


def boundary(col):
    """x position between the last bin that fits the cache and the first that does not."""
    i = next(k for k, r in enumerate(ROWS) if r[col] > 1)
    return i - 0.5


def main():
    xs = range(len(ROWS))
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    l1, = ax.plot(xs, [r[4] for r in ROWS], "-o", color=MISS1, lw=2, ms=4, label="L1 miss rate", zorder=4)
    l2, = ax.plot(xs, [r[5] for r in ROWS], "-^", color=MISS2, lw=2, ms=4, label="L2 miss rate", zorder=4)
    ax.set_ylabel("miss rate", fontsize=9)
    ax.set_ylim(0, 0.75)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in ROWS], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("bin $b_x \\times b_y$", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)

    rax = ax.twinx()
    l3, = rax.plot(xs, [r[3] for r in ROWS], "--s", color=CYC, lw=2, ms=4, label="spreading cycles", zorder=3)
    rax.set_yscale("log")
    rax.set_ylabel("spreading [Gcycles]", color=CYC, fontsize=9)
    rax.tick_params(axis="y", colors=CYC, labelsize=8, which="both")
    rax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    rax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    rax.set_yticks([4, 6, 10, 20, 50])

    for col, name in ((1, "L1d"), (2, "L2")):
        x = boundary(col)
        ax.axvline(x, color="0.35", ls=":", lw=1.1, zorder=1)
        ax.text(x + 0.12, 0.72, f"padded bin > {name}", fontsize=7.5, color="0.3", va="top")

    ax.grid(True, ls=":", lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(handles=[l1, l2, l3], fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.62), framealpha=0.95)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"bin_cache.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
