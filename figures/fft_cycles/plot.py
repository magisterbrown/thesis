#!/usr/bin/env python3
"""CPU cycles of the FFT per nonuniform point against the upsampling factor.

2D type 1 transform in double precision, 5,793^2 modes, M = 33,554,432 points, 20 threads,
DUCC backend. fft_cycles.csv: perf record -e cycles:u around perftest on the Xeon, samples
in ducc0 symbols only, summed over all threads, mean of three runs. One panel
per tolerance. The dotted line is
C n log n for the n fine-grid cells, C fitted by least squares. fft_sigma.csv holds the
FFT times reported by perftest for the same transforms.
"""
import csv
import math
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader(open(HERE / "fft_cycles.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    for ax, tol in zip(axes, ("1e-6", "1e-9")):
        pts = sorted((float(r["sigma"]), int(r["nf1"]) * int(r["nf2"]),
                      float(r["ducc_cycles_per_run"]) / float(r["M"]))
                     for r in rows if r["tol"] == tol)
        sig = [p[0] for p in pts]
        y = [p[2] for p in pts]
        ideal = [p[1] * math.log(p[1]) for p in pts]
        C = sum(a * b for a, b in zip(y, ideal)) / sum(v * v for v in ideal)
        for s, a, v in zip(sig, y, ideal):
            print(f"{tol} {s:.2f} {a:6.0f} cycles/point  measured/model {a / (C * v):.2f}")
        ax.plot(sig, y, color="tab:green", lw=2, marker="o", ms=3, label="measured FFT")
        ax.plot(sig, [C * v for v in ideal], color="0.6", lw=1.5, ls=":",
                label=r"scaled $\tilde{N} \log \tilde{N}$")
        ax.set_title(rf"2D, $\varepsilon = 10^{{{round(math.log10(float(tol)))}}}$", fontsize=11)
        ax.set_xlabel(r"upsampling factor $\sigma$")
        ax.set_xlim(2.02, 1.23)                       # from sigma = 2 down, as in Figure 4.1
        ax.grid(axis="y", color="0.93", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylim(0, 650)
    axes[0].set_ylabel("FFT cycles per point")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               handlelength=3.5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(HERE / "fft_cycles.pdf", bbox_inches="tight")
    fig.savefig(HERE / "fft_cycles.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
