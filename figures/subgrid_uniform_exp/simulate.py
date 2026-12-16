#!/usr/bin/env python3
"""Total subgrid size of the reference workload for uniform and exponential points.

Source of Table tab:subgrid_uniform_exp (Chapter 4). Applies FINUFFT's bin sort (bins x
fastest, input order kept inside a bin), the division into nsub = max(nthr, ceil(M/S_max))
equal subproblems and get_subgrid (ceil(min - w/2) .. ceil(max - w/2) + w - 1) to the
generated points; no transform is run. Exponential points as in perftest.cpp
--distribution=exp, folded onto the grid with fold_rescale. Each value is the mean over
SEEDS point sets. Writes results.csv.
"""
import csv
import math
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
M, NMODES, EPS, D, SIGMA, BINS, NTHR = 33_554_432, 5793, 1e-6, 2, 1.25, (16, 4), 20
SMAX = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
SEEDS = range(10)


def next235(n):
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


NF = next235(math.ceil(SIGMA * NMODES))
NF += NF % 2
W = math.ceil(math.log(0.18 * 1.4 ** (D - 1) / EPS) / (math.pi * math.sqrt(1 - 1 / SIGMA)) + 1)


def sorted_points(dist, seed):
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        v = rng.uniform(-np.pi, np.pi, (M, 2))
    else:
        v = rng.choice([-1.0, 1.0], (M, 2)) * rng.exponential(1.0, (M, 2))
        v = np.mod(v + np.pi, 2 * np.pi) - np.pi
    x = np.mod(v / (2 * np.pi) + 0.5, 1.0) * NF                     # fold_rescale
    nbx = NF // BINS[0] + 1
    b = (x[:, 0] // BINS[0]).astype(np.int64) + nbx * (x[:, 1] // BINS[1]).astype(np.int64)
    return x[np.argsort(b, kind="stable")]


def total_cells(x, smax):
    nsub = max(NTHR, math.ceil(M / smax))
    starts = (np.arange(nsub) * M) // nsub
    lo = np.ceil(np.minimum.reduceat(x, starts, axis=0) - W / 2)
    hi = np.ceil(np.maximum.reduceat(x, starts, axis=0) - W / 2) + W
    return nsub, np.prod(hi - lo, axis=1).sum()


def main():
    tot = {(d, s): [] for d in ("uniform", "exponential") for s in SMAX}
    nsubs = {}
    for dist in ("uniform", "exponential"):
        for seed in SEEDS:
            x = sorted_points(dist, seed)
            for s in SMAX:
                nsubs[s], c = total_cells(x, s)
                tot[(dist, s)].append(c)
            print(dist, seed, flush=True)
    with open(HERE / "results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["smax", "nsub", "uniform_cells", "uniform_sd", "exp_cells", "exp_sd",
                      "uniform_per_point", "exp_per_point", "diff_pct"])
        for s in SMAX:
            u, e = np.array(tot[("uniform", s)]), np.array(tot[("exponential", s)])
            row = [s, nsubs[s], f"{u.mean():.4e}", f"{u.std(ddof=1):.2e}", f"{e.mean():.4e}",
                   f"{e.std(ddof=1):.2e}", f"{u.mean() / M:.2f}", f"{e.mean() / M:.2f}",
                   f"{(e.mean() / u.mean() - 1) * 100:.1f}"]
            out.writerow(row)
            print(row)
    print("nf", NF, "w", W)


if __name__ == "__main__":
    main()
