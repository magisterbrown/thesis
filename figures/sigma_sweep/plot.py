#!/usr/bin/env python3
"""Plot the sigma sweep: measured cpu time against the modelled spreading cost.

Data: sigma_sweep_xeon_1thread.csv, produced by perftest/sigma_sweep on the Xeon
E5-2698 v4 of Section 3.1 (built there with -march=native, AVX2), SINGLE-THREADED
(--nthreads 1, OMP_NUM_THREADS=1, pinned to one core), 8 iterations per point,
re-run 2026-11-06. Five configurations (1D 16000 and 2D 400x400 in single and
double, 3D 96x96x64 in double) x that precision's tolerances x 16 upsampling
factors from 1.25 to 2.00. json_to_csv.py converts the benchmark's JSON output.
Tolerance 1e-12 is left out of the figures: the 3D configuration was not run at
it, and the appendix grid keeps four tolerances per row.

The earlier sweep, sigma_sweep_1thread.csv, was taken on an Ice Lake node and,
despite its name, ran the 3D and one 2D configuration on all threads; it is
kept for reference only.

The `complexity` column is finufft's own modelled spreading cost,
nj * (2*nspread + padding) * (2*nspread)^(dim-1), taken from the benchmark's
counters (see FINUFFT_PLAN_T::get_complexity). It counts spreading only and has
no FFT term, so it is plotted on its own axis against measured time rather than
converted into one: the two are in different units, and what the comparison is
good for is whether the model STEPS at the same sigma the measurement does, not
whether the two sit at the same height.

Writes two figures:

  sigma_sweep_1e6_{1,2,3}d.pdf
                        one figure per dimension at tol 1e-6, double precision,
                        placed as subfigures (a)-(c) in the main text.
  all/<dim>d_<prec>_<tol>.pdf
                        every (configuration, tolerance) pair as its own figure,
                        placed as subfigures of the appendix figure; the LaTeX
                        for them is written to all/subfigures.tex.
"""
import csv
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).parent
CSV = HERE / "sigma_sweep_xeon_1thread.csv"

PREC_NAME = {"f": "single", "d": "double"}
TIME_COLOR, CPLX_COLOR = "#1f77b4", "#ff7f0e"

MAIN_TOL = 1e-6      # the tolerance the main-text figure shows
DROP_TOLS = {1e-12}  # excluded: not run for 3D; keeps four tolerances per row
MAIN_PREC = "d"      # ... and at which precision


def load_rows(path=CSV) -> list:
    with open(path, newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            r["dim"] = int(r["dim"])
            r["size"] = int(r["size"])
            r["density"] = float(r["density"])
            r["tol"] = float(r["tol"])
            if r["tol"] in DROP_TOLS:
                continue
            r["upsampfac"] = float(r["upsampfac"])
            r["complexity"] = float(r["complexity"])
            r["cpu_time_ns"] = float(r["cpu_time_ns"])
            rows.append(r)
        return rows


def grid_label(config: str, dim: int) -> str:
    """N1xN2xN3 from the configuration string, trimmed to the active axes;
    `size` alone would mislabel the anisotropic 96x96x64 grid."""
    return r"$\times$".join(config.split("-", 1)[0].split("x")[:dim])


def twin_panel(ax, pts: list, title: str, legend: bool = False, fs: float = 1.0):
    """Measured cpu time on the left axis, modelled complexity on a twin axis
    at the right, each axis labelled in its series' colour."""
    xs = [p["upsampfac"] for p in pts]

    l1, = ax.plot(xs, [p["cpu_time_ns"] / 1e6 for p in pts], "-o", lw=1.6*fs,
                  ms=3.5*fs, color=TIME_COLOR, label="CPU time", zorder=3)
    ax.set_ylabel("CPU time [ms]", color=TIME_COLOR, fontsize=9*fs)
    ax.tick_params(axis="y", colors=TIME_COLOR, labelsize=8*fs)
    ax.tick_params(axis="x", labelsize=8*fs)

    rax = ax.twinx()
    l2, = rax.plot(xs, [p["complexity"] for p in pts], "-s", lw=1.6*fs, ms=3.5*fs,
                   color=CPLX_COLOR, label="Complexity", zorder=2)
    rax.set_ylabel("Modelled complexity [ops]", color=CPLX_COLOR, fontsize=9*fs)
    rax.tick_params(axis="y", colors=CPLX_COLOR, labelsize=8*fs)

    ax.set_title(title, fontsize=9*fs)
    ax.set_xlabel(r"upsampling factor $\sigma$", fontsize=9*fs)
    # one legend serves the figure: every panel draws the same two series
    if legend:
        ax.legend(handles=[l1, l2], fontsize=8*fs, loc="upper right",
                  framealpha=0.95)
    ax.grid(True, ls=":", lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    return rax


def by_config_and_tol(rows: list):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["configuration"], r["tol"])].append(r)
    for k in groups:
        groups[k].sort(key=lambda r: r["upsampfac"])
    return groups


def main_figures(rows: list) -> dict:
    """One figure per dimension at a single tolerance and precision; LaTeX
    places them as subfigures (a)-(c)."""
    sel = [r for r in rows if r["tol"] == MAIN_TOL and r["prec"] == MAIN_PREC]
    by_dim = defaultdict(list)
    for r in sel:
        by_dim[r["dim"]].append(r)
    figs = {}
    for i, dim in enumerate(sorted(by_dim)):
        pts = sorted(by_dim[dim], key=lambda r: r["upsampfac"])
        fig, ax = plt.subplots(figsize=(3.0, 2.8))
        twin_panel(ax, pts, "", legend=(i == 0))
        fig.tight_layout()
        figs[f"sigma_sweep_1e6_{dim}d"] = fig
    return figs


def appendix_figures(rows: list) -> list:
    """Every (configuration, tolerance) pair as its own figure, ordered by
    dimension, precision and descending tolerance; LaTeX lays them out as
    subfigures. Returns [(stem, fig, caption)]."""
    groups = by_config_and_tol(rows)
    out = []
    for (cfg, tol) in sorted(groups, key=lambda k: (groups[k][0]["dim"],
                                                   groups[k][0]["prec"], -k[1])):
        pts = groups[(cfg, tol)]
        r = pts[0]
        fig, ax = plt.subplots(figsize=(2.4, 2.25))
        twin_panel(ax, pts, "", legend=not out, fs=0.8)
        fig.tight_layout()
        stem = f"{r['dim']}d_{PREC_NAME[r['prec']]}_{tol:.0e}"
        cap = f"{r['dim']}D, {PREC_NAME[r['prec']]}, tol={tol:.0e}"
        out.append((stem, fig, cap))
    return out


def main():
    rows = load_rows()
    if not rows:
        raise SystemExit(f"no rows read from {CSV}")

    figs = main_figures(rows)
    (HERE / "all").mkdir(exist_ok=True)
    tex = []
    for stem, fig, cap in appendix_figures(rows):
        figs[f"all/{stem}"] = fig
        tex.append((stem, cap))
    with open(HERE / "all" / "subfigures.tex", "w") as f:
        for i, (stem, cap) in enumerate(tex):
            f.write("    \\begin{subfigure}[b]{0.24\\textwidth}\n"
                    "        \\centering\n"
                    f"        \\includegraphics[width=\\textwidth]{{figures/sigma_sweep/all/{stem}.pdf}}\n"
                    f"        \\caption{{{cap}}}\n"
                    f"        \\label{{fig:sigma_sweep_all_{stem}}}\n"
                    "    \\end{subfigure}\n")
            f.write("    \\hfill\n" if i % 4 != 3 else "\n")
    for name, fig in figs.items():
        fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight")
        print("wrote", HERE / f"{name}.pdf", "and .png")


if __name__ == "__main__":
    main()
