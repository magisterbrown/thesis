#!/usr/bin/env python3
"""Change in instructions per point of the inner loop and of all other steps of spreading
as the upsampling factor varies from 2 down to 1.25 (Figure fig:inner_vs_others, the sweep
behind Table tab:inner_vs_others).

Counts follow Table tab:spread_steps (FP64, AVX2: W = 4 doubles per vector):
  inner loop   arithmetic (V + 5) w^(d-1),  loads/stores (2V + 1) w^(d-1),  V = ceil(2w/W)
  other steps  arithmetic 8d + 1 + 2d/W + d(N_C + 2) + 2V + c/W
               loads/stores (2d + 5) + (d + 2) + d/W + d N_C + 2d + V/2 + 4c/W
with c the subgrid cells per point, A_d(S)/S from the formulas of Section 4.2.
w and N_C are FINUFFT's own choices, read from perftest --debug 1 (kernel_params.csv).
Workload: M = 33,554,432 points, 20 threads, S_max = 1e5, default bins; 2D with
5,793^2 modes (the reference workload), 3D with 322^3 modes (about the same number).
"""
import csv
import math
import pathlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
W = 4
M, NTHR, SMAX = 33_554_432, 20, 1e5
MODES = {2: (5793, 5793), 3: (322, 322, 322)}
BINS = {2: (16, 4), 3: (16, 4, 4)}
CASES = [(2, "1e-6"), (2, "1e-9")]


def next235(n):
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def fine(n, s):
    v = next235(math.ceil(s * n))
    return v + v % 2


def cells_per_point(d, sigma, w):
    N = [fine(n, sigma) for n in MODES[d]]
    rho = M / math.prod(N)
    S = M / max(NTHR, math.ceil(M / SMAX))
    if d == 2:
        bx, by = BINS[2]
        r = S / (rho * N[0] * by)
        f = min(1, r)
        reg = (S / (rho * by) + bx + w) * (by + w)
        wrap = (N[0] + w) * ((max(1, r) + 1) * by + w)
        A = (1 - f) * reg + f * wrap
    else:
        bx, by, bz = BINS[3]
        r = S / (rho * N[0] * by * bz)
        q = S / (rho * N[0] * N[1] * bz)
        f, g = min(1, r), min(1, q)
        reg = (S / (rho * by * bz) + bx + w) * (by + w) * (bz + w)
        row = (N[0] + w) * ((max(1, r) + 1) * by + w) * (bz + w)
        slab = (N[0] + w) * (N[1] + w) * ((max(1, q) + 1) * bz + w)
        A = (1 - f) * reg + (f - g) * row + g * slab
    return A / S


def counts(d, sigma, w, nc):
    V = math.ceil(2 * w / W)
    c = cells_per_point(d, sigma, w)
    inner = ((V + 5) * w ** (d - 1), (2 * V + 1) * w ** (d - 1))
    other = (8 * d + 1 + 2 * d / W + d * (nc + 2) + 2 * V + c / W,
             (2 * d + 5) + (d + 2) + d / W + d * nc + 2 * d + V / 2 + 4 * c / W)
    return inner, other


def main():
    rows = list(csv.DictReader(open(HERE / "kernel_params.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (d, tol) in zip(axes, CASES):
        pts = sorted((float(r["sigma"]), int(r["w"]), int(r["nc"])) for r in rows
                     if int(r["d"]) == d and r["tol"] == tol)
        base = counts(d, *[p for p in pts if p[0] == 2.0][0])
        sig = [p[0] for p in pts]
        series = {k: [] for k in ("ia", "im", "oa", "om")}
        for s, w, nc in pts:
            (ia, im), (oa, om) = counts(d, s, w, nc)
            series["ia"].append(ia)
            series["im"].append(im)
            series["oa"].append(oa)
            series["om"].append(om)
        # reference for the FFT: C n log n for the n fine-grid cells, starting 50% above the
        # inner loop at sigma = 2 (sig ascends: sig[-1] = 2)
        cells = [math.prod(fine(n, x) for n in MODES[d]) for x in sig]
        ideal = [n * math.log(n) for n in cells]
        C = 1.5 * max(series["ia"][-1], series["im"][-1]) / ideal[-1]
        ax.plot(sig, [C * v for v in ideal], color="0.6", lw=1.5, ls=":", zorder=0)
        ax.plot(sig, series["ia"], color="tab:blue", lw=2, marker="o", ms=3,
                label="inner loop, arithmetic")
        ax.plot(sig, series["im"], color="tab:blue", lw=2, ls="--", marker="o", ms=3,
                label="inner loop, loads/stores")
        ax.plot(sig, series["oa"], color="tab:orange", lw=2, marker="o", ms=3,
                label="all other steps, arithmetic")
        ax.plot(sig, series["om"], color="tab:orange", lw=2, ls="--", marker="o", ms=3,
                label="all other steps, loads/stores")
        ax.set_title(rf"2D, $\varepsilon = 10^{{{int(math.log10(float(tol)))}}}$", fontsize=11)
        ax.set_xlim(2.02, 1.23)                       # read from sigma = 2 towards 1.25
        ax.set_ylim(bottom=0)                         # absolute counts start at zero
        ax.grid(axis="y", color="0.93", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        print(f"{d}D {tol}: inner {series['ia'][-1]:.1f}->{series['ia'][0]:.1f}  "
              f"other {series['oa'][-1]:.1f}->{series['oa'][0]:.1f}")
    for ax in axes:
        ax.set_xlabel(r"upsampling factor $\sigma$")
    for ax in axes[:1]:
        ax.set_ylabel("instructions per point")
    # color = which steps, line style = which instructions; long handles so dashes show
    h = [Line2D([], [], color="tab:blue", lw=2.5), Line2D([], [], color="tab:orange", lw=2.5),
         Line2D([], [], color="0.25", lw=2), Line2D([], [], color="0.25", lw=2, ls="--"),
         Line2D([], [], color="0.6", lw=1.5, ls=":")]
    l = ["inner loop", "other steps", "arithmetic", "loads/stores",
         r"scaled $\tilde{N} \log \tilde{N}$"]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9.5,
               handlelength=3.5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(HERE / "inner_vs_others.pdf", bbox_inches="tight")
    fig.savefig(HERE / "inner_vs_others.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
