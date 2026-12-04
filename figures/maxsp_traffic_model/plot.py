#!/usr/bin/env python3
"""CPU time of spreading against S_max (left axis) next to the traffic model (right axis).

Data: traffic.csv -- the reference transform (2D type-1 double precision, M = 33,554,432,
5793^2 modes, tol = 1e-6, library defaults except S_max, bins 16x4) on 1, 10 and 20 threads
(one per core); built by perf/binsweep/make_traffic_csv.py. "time" is the measured wall time of
the spreading loop; "model" is the sum of Equations spread_reads and spread_writes (fitted ramp ends:
h_sub from C3/2 to 2 C3, h_buf from C2 to 2 C3) at the run's own fine grid and kernel width.
"work_s" is the CPU time summed over the threads, plotted on the left axis; the model is in
DRAM lines per point on the right axis. Dotted line: the default S_max = min(1e5, M/n_thr).

Writes traffic_{1,10,20}t.{pdf,png} (subfigures) and traffic_legend.{pdf,png} next to this script.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
TIME, MODEL = "#2a78d6", "#f0a202"
THREADS = (1, 10, 20)
AX_W, AX_H = 1.75, 1.6   # axes box of every panel, inches


def main():
    """One figure per thread count, all with the same axes box so they line up
    as LaTeX subfigures; the shared legend is its own figure placed above them."""
    R = list(csv.DictReader(open(HERE / "traffic.csv")))
    for i, t in enumerate(THREADS):
        # same axes box (in inches) in every panel, with margins only as wide
        # as that panel's labels need; LaTeX sizes the subfigures in
        # proportion to the file widths so that all three share one scale
        left = 0.66 if i == 0 else 0.42
        right = 0.70 if i == len(THREADS) - 1 else 0.40
        bottom, top = 0.45, 0.08
        W, H = left + AX_W + right, bottom + AX_H + top
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([left / W, bottom / H, AX_W / W, AX_H / H])
        rs = [r for r in R if int(r["threads"]) == t]
        sp = [int(r["s_max"]) for r in rs]
        dflt = sp.index(min(100000, 33554432 // t))
        cpu = [float(r["work_s"]) for r in rs]
        model = [float(r["model_reads"]) + float(r["model_writes"]) for r in rs]
        l1, = ax.plot(sp, cpu, "-o", color=TIME, lw=2, ms=4, label="CPU time", zorder=4)
        ax.tick_params(axis="y", colors=TIME)
        rax = ax.twinx()
        l2, = rax.plot(sp, model, "--s", color=MODEL, lw=2, ms=4, label="model traffic estimate", zorder=3)
        rax.tick_params(axis="y", colors=MODEL)
        if i == 0:
            ax.set_ylabel("CPU time [s]", color=TIME, fontsize=9)
        if i == len(THREADS) - 1:
            rax.set_ylabel("Modelled traffic [lines/point]", color=MODEL, fontsize=9)
        ax.axvline(sp[dflt], color="0.35", ls=":", lw=1.1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlabel(r"$S_{\max}$")
        ax.grid(True, ls=":", lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for ext in ("pdf", "png"):
            fig.savefig(HERE / f"traffic_{t}t.{ext}", dpi=200)
        plt.close(fig)

    fig = plt.figure(figsize=(3.0, 0.3))
    fig.legend(handles=[l1, l2], fontsize=8.5, loc="center", ncol=2, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"traffic_legend.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
