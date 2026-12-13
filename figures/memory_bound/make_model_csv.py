#!/usr/bin/env python3
"""DRAM bandwidth spreading would demand if only the cores limited it -> model.csv.

No measured time enters. For the reference workload (2D, double, M = 33,554,432, fine grid
6750^2, sigma = 1.15, w = 12, N_C = 10, bins 16x4, S_max = 1e5):
  instructions  Table 5.2 (spread_steps), counted per type and point
  cycles        the slowest limit of a Broadwell core: 4 instructions per cycle over all types, and
                the per-type limits in LIMITS. Above 10 threads the adding step updates the grid with
                atomics: two per cell (real, imaginary), ATOMIC cycles each, which nothing overlaps
  time          cycles * M / (clock * cores), at the base clock; two threads of one core share its
                limits, so cores = min(threads, 20)
  traffic       lines per point of the Chapter 4 model, as implemented in
                ../selection_results/traffic_model_thesis.py (gathering term d+1 lines)
  bandwidth     traffic * 64 B * M / time
The per-cycle limits and ATOMIC are nominal Broadwell values, not measurements.
"""
import csv
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection_results"))
import traffic_model_thesis as T  # noqa: E402

M, GRID, BINS, SMAX = 33_554_432, (6750, 6750), (16, 4), 1e5
D, W, NS, NC = 2, 4, 12, 10          # dimensions, doubles per AVX2 register, kernel width, coefficients
CLOCK, CORES = 2.2e9, 20
LIMITS = {"fma_mul": 2, "load": 2, "store": 1, "fp_add_round_imul": 1, "shuffle": 1, "int": 4}
WIDTH = 4                            # instructions per cycle over all types
ATOMIC, ATOMIC_ABOVE = 20, 10        # cycles per atomic update; threads above which they are used

CELLS = T.old.A(D, GRID, M / math.prod(GRID), T.old.halo(NS), SMAX, BINS) / SMAX  # per point


def counts(atomic):
    """Instructions per point and type, summed over the steps of Table 5.2."""
    v, rows = math.ceil(2 * NS / W), NS ** (D - 1)
    c = {
        "fma_mul": 2 * D + (D * (NC - 1) + 2 * D) + v + v * rows,          # steps 1, 5, 6, 7
        "fp_add_round_imul": 2 * D + 2 * D / W + 4 * D + rows,             # steps 1, 3, 4, 7
        "shuffle": 1 + D + v,                                              # steps 2, 5, 6
        "int": 4 * rows,                                                   # step 7
        "load": (D + 3) + (D + 2) + D / W + D * NC + v / 2 + (v + 1) * rows,
        "store": (D + 2) + 2 * CELLS / W + 2 * D + v * rows,
    }
    if not atomic:                                                         # step 8 under the lock
        c["load"] += 2 * CELLS / W
        c["fp_add_round_imul"] += CELLS / W
    return c


def cycles(n):
    atomic = n > ATOMIC_ABOVE
    c = counts(atomic)
    core = max(sum(c.values()) / WIDTH, *(c[k] / LIMITS[k] for k in c))
    return core + (2 * CELLS * ATOMIC if atomic else 0)


c = counts(False)
print(f"{sum(c.values()):.1f} instructions per point ->", f"{sum(c.values()) / WIDTH:.1f} cycles;",
      ", ".join(f"{k} {c[k]:.1f} -> {c[k] / LIMITS[k]:.1f}" for k in c))
with open(HERE / "model.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["threads", "cycles_per_pt", "time_ms", "lines_per_pt", "bandwidth_GBs"])
    for r in csv.DictReader(open(HERE / "scaling.csv")):
        n = int(r["threads"])
        t = cycles(n) * M / (CLOCK * min(n, CORES))
        lines = sum(T.spread_rw(D, 8, GRID, M, SMAX, BINS, n, ns=NS))
        out.writerow([n, f"{cycles(n):.1f}", f"{t * 1e3:.1f}", f"{lines:.3f}", f"{lines * 64 * M / t / 1e9:.2f}"])
