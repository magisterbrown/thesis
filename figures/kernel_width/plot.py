#!/usr/bin/env python3
"""Kernel width of Equation eq:kernel_width (Chapter 4) in one dimension, w(sigma) for several eps.

Solid steps: w after rounding up; thin dashed: the expression before rounding.
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
D = 1
EPS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)


def width(sigma, eps, d=D):
    return np.log(0.18 * 1.4 ** (d - 1) / eps) / (np.pi * np.sqrt(1 - 1 / sigma)) + 1


def main():
    sigma = np.linspace(1.05, 2.5, 2000)
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(EPS)))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ys = []
    for eps, c in zip(EPS, colors):
        raw = width(sigma, eps)
        ax.plot(sigma, raw, color=c, lw=1, ls="--", alpha=0.6)
        ax.plot(sigma, np.ceil(raw), color=c, lw=2)
        ys.append(np.ceil(raw[-1]))
    lab = []
    for y in ys:                                    # keep end labels at least 1.6 apart
        lab.append(max(y, lab[-1] + 1.6) if lab else y)
    for eps, y in zip(EPS, lab):
        ax.text(2.53, y, rf"$\varepsilon = 10^{{{int(np.log10(eps))}}}$",
                va="center", fontsize=9, color="0.2")
    for s in (1.25, 2.0):
        ax.axvline(s, color="0.6", lw=0.8, zorder=0)
        ax.text(s, 31.5, rf"$\sigma = {s:g}$", ha="center", va="bottom", fontsize=9, color="0.3")
    ax.set_xlim(1.05, 2.5)
    ax.set_ylim(0, 31)
    ax.set_xlabel(r"upsampling factor $\sigma$")
    ax.set_ylabel(r"kernel width $w$ [grid cells]")
    ax.grid(axis="y", color="0.92", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(HERE / "kernel_width.pdf", bbox_inches="tight")
    fig.savefig(HERE / "kernel_width.png", dpi=150, bbox_inches="tight")
    for eps in EPS:
        print(eps, [int(np.ceil(width(s, eps))) for s in (1.25, 1.5, 2.0)])


if __name__ == "__main__":
    main()
