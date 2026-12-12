#!/usr/bin/env python3
"""Schematic roofline model: P <= min(P_peak, I * B). Illustrative only, no measured data.

Writes roofline.{pdf,png} next to this script.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
MEM, CPU, INK = "#2a78d6", "#f0a202", "0.35"

# log2 coordinates: slope 1 up to the ridge, flat after it
X0, RIDGE, X1 = 0.0, 4.0, 8.0
Y0, PEAK, TOP = 0.0, 4.6, 5.6
START = PEAK - (RIDGE - X0)


def main():
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, ax = plt.subplots(figsize=(5.6, 3.5))

    ax.fill_between([X0, RIDGE], [START, PEAK], Y0, color=MEM, alpha=0.10, lw=0)
    ax.fill_between([RIDGE, X1], [PEAK, PEAK], Y0, color=CPU, alpha=0.12, lw=0)
    ax.plot([X0, RIDGE], [START, PEAK], color=MEM, lw=2.2, solid_capstyle="round")
    ax.plot([RIDGE, X1], [PEAK, PEAK], color=CPU, lw=2.2, solid_capstyle="round")
    ax.plot([RIDGE, RIDGE], [Y0, PEAK], color=INK, ls="--", lw=1.1)

    ax.text(1.75, START + 1.75 + 0.22, r"$P = I \cdot B$", rotation=45, rotation_mode="anchor",
            transform_rotates_text=True, ha="center", va="bottom", fontsize=12)
    ax.text((RIDGE + X1) / 2, PEAK + 0.14, r"$P = P_{\mathrm{peak}}$",
            ha="center", va="bottom", fontsize=12)
    ax.text(2.75, 1.1, "memory-bound", ha="center", fontsize=10, color=INK)
    ax.text((RIDGE + X1) / 2, 1.1, "compute-bound", ha="center", fontsize=10, color=INK)

    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, TOP)
    ax.set_xticks([RIDGE], [r"$P_{\mathrm{peak}}/B$"], fontsize=12)
    ax.set_yticks([PEAK], [r"$P_{\mathrm{peak}}$"], fontsize=12)
    ax.set_xlabel(r"arithmetic intensity $I$ [flop/byte]")
    ax.set_ylabel(r"performance $P$ [flop/s]")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "roofline.pdf", bbox_inches="tight")
    fig.savefig(HERE / "roofline.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
