#!/usr/bin/env python3
"""DRAM bandwidth of the spreading stage vs thread count.

Data: scaling.csv -- the reference transform (2D type-1 double precision, M = 33,554,432,
5793^2 modes, tol = 1e-6, library defaults of the instrumented build: sigma = 1.15, ns = 12,
bins 16x4, S_max = 1e5), median of three runs per thread count. Bandwidth is the DRAM read +
write traffic counted by the memory controllers (uncore IMC CAS counts, 64 B each) over the
wall time of the spreading loop. The IPC columns of scaling.csv are not plotted.
model.csv -- bandwidth spreading would demand at the peak FMA rate of the cores, from the models of
Chapters 4 and 5 alone (make_model_csv.py).

Writes scaling.{pdf,png} next to this script.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
BW, PEAK, MODEL = "#2a78d6", "#c1121f", "#7b3fb5"
PEAK_GBS = 2 * 8 * 2.4      # two populated DDR4-2400 channels, 8 bytes per transfer


def main():
    rows = list(csv.DictReader(open(HERE / "scaling.csv")))
    t = [int(r["threads"]) for r in rows]
    bw = [float(r["bandwidth_GBs"]) for r in rows]

    fig, a1 = plt.subplots(figsize=(7.2, 3.4))
    a1.plot(t, bw, "-o", color=BW, lw=2, ms=6, zorder=4, label="measured")
    est = [float(r["bandwidth_GBs"]) for r in csv.DictReader(open(HERE / "model.csv"))]
    # a roofline in the thread count: the model's demand up to the point where it meets the
    # theoretical bandwidth, and the theoretical bandwidth from there on
    k = next(i for i, b in enumerate(est) if b > PEAK_GBS)
    cross = t[k - 1] + (t[k] - t[k - 1]) * (PEAK_GBS - est[k - 1]) / (est[k] - est[k - 1])
    print(f"model meets the theoretical bandwidth at {cross:.2f} threads")
    a1.plot(t[:k] + [cross], est[:k] + [PEAK_GBS], "-", color=MODEL, lw=1.6, zorder=3)
    a1.plot(t[:k], est[:k], "s", color=MODEL, ms=5, mfc="white", zorder=3)
    a1.plot([], [], "-s", color=MODEL, lw=1.6, ms=5, mfc="white",
            label="modeled")
    a1.set_ylabel("DRAM bandwidth [GB/s]")
    a1.plot([cross, 41], [PEAK_GBS] * 2, color=PEAK, ls="--", lw=1.6, zorder=2,
            label="theoretical max")
    a1.legend(loc="lower right", fontsize=8.5, framealpha=1, edgecolor="none")
    a1.plot(cross, PEAK_GBS, "o", color="black", ms=7, zorder=5)
    a1.set_ylim(0, 45)

    a1.axvspan(20, 41, color="0.92", zorder=0)
    a1.grid(True, ls=":", lw=0.6, alpha=0.7)
    a1.set_axisbelow(True)
    a1.set_xlim(0, 41)
    a1.set_xlabel("threads")
    a1.annotate("2 threads per core", (30.5, 20), ha="center", fontsize=8.5, color="0.35")
    a1.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 40])
    fig.tight_layout()
    fig.savefig(HERE / "scaling.pdf", bbox_inches="tight")
    fig.savefig(HERE / "scaling.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
