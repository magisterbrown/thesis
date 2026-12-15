#!/usr/bin/env python3
"""DRAM bandwidth spreading would demand at the peak FMA rate of the cores -> model.csv.

No measured time enters. For the reference workload (2D, double, M = 33,554,432, fine grid
6750^2, sigma = 1.15, w = 12, N_C = 10, bins 16x4, S_max = 1e5):
  instructions  FMAs per point of Table 4.2 (spread_steps), steps 1, 5 and 7; nothing else counted
  cycles        FMAs / 2, the Broadwell throughput (Agner Fog, instruction tables: 0.5 cycles)
  time          cycles * M / (clock * cores), at the base clock; two threads of one core share its
                FMA units, so cores = min(threads, 20)
  traffic       lines per point of the Chapter 4 model, as implemented in
                ../selection_results/traffic_model_thesis.py (gathering term d+1 lines)
  bandwidth     traffic * 64 B * M / time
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
FMA_PER_CYCLE = 2

V = math.ceil(2 * NS / W)            # vectors per row of the kernel
FMAS = D + D * (NC - 1) + D + V * NS ** (D - 1)      # step 1; step 5 (FMA, fnma); step 7
CYCLES = FMAS / FMA_PER_CYCLE
print(f"{FMAS} FMAs per point -> {CYCLES:.1f} cycles")

with open(HERE / "model.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["threads", "cycles_per_pt", "time_ms", "lines_per_pt", "bandwidth_GBs"])
    for r in csv.DictReader(open(HERE / "scaling.csv")):
        n = int(r["threads"])
        t = CYCLES * M / (CLOCK * min(n, CORES))
        lines = sum(T.spread_rw(D, 8, GRID, M, SMAX, BINS, n, ns=NS))
        out.writerow([n, f"{CYCLES:.1f}", f"{t * 1e3:.1f}", f"{lines:.3f}", f"{lines * 64 * M / t / 1e9:.2f}"])
