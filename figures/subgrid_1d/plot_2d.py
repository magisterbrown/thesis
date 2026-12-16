#!/usr/bin/env python3
"""2D version of Figure fig:subgrid_1d (Section 4.2, Figure fig:subgrid_2d).

A grid of NX x NY cells with bins of BX x BY cells, visited x fastest. The first three
subproblems each cover XEXT = S_max/(rho*BY) cells along a bin-row; only the first and the
third are drawn: the first gives a compact subgrid, the third crosses the row boundary and its subgrid spans the full width
and two rows. Subgrids (solid outlines) are the bins touched plus w/2 padding,
drawn in full, also beyond the grid edge.
"""
import math
import pathlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).resolve().parent
NX, NY = 48, 18           # grid cells
BX, BY = 8, 6             # bin size in cells
XEXT = 18                 # S_max/(rho*BY): cells along x covered by one subproblem
W = 2                     # kernel width
COLORS = ("tab:red", None, "tab:blue")       # subproblem 2 is not drawn


def arrow(ax, p0, p1, label, off, **kw):
    ax.annotate("", xy=p0, xytext=p1,
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.3", shrinkA=0, shrinkB=0))
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], label,
            ha="center", va="center", fontsize=10, **kw)


def main():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for x in range(NX + 1):
        ax.plot([x, x], [0, NY], color="0.88" if x % BX else "0.25", lw=0.5 if x % BX else 1.1,
                zorder=1)
    for y in range(NY + 1):
        ax.plot([0, NX], [y, y], color="0.88" if y % BY else "0.25", lw=0.5 if y % BY else 1.1,
                zorder=1)
    for k, c in enumerate(COLORS):
        if k == 1:                                    # show only subproblems 1 and 3
            continue
        s, e = k * XEXT, (k + 1) * XEXT              # position along the row-major bin order
        r0, r1 = s // NX, (e - 1) // NX
        pieces = [(s - r0 * NX, min(e, (r0 + 1) * NX) - r0 * NX, r0)]
        if r1 > r0:
            pieces.append((0, e - r1 * NX, r1))
        for x0, x1, r in pieces:                     # the run of points, as a filled strip
            ax.add_patch(Rectangle((x0, r * BY), x1 - x0, BY, fc=c, alpha=0.22, lw=0, zorder=2))
        if r1 == r0:                                  # compact: bins touched along x
            gx0 = math.floor(pieces[0][0] / BX) * BX
            gx1 = math.ceil(pieces[0][1] / BX) * BX
            gy0, gy1 = r0 * BY, (r0 + 1) * BY
        else:                                         # wrapping: full width, two rows
            gx0, gx1, gy0, gy1 = 0, NX, r0 * BY, (r1 + 1) * BY
        gx0, gx1, gy0, gy1 = gx0 - W / 2, gx1 + W / 2, gy0 - W / 2, gy1 + W / 2  # not cropped
        inset = 0.25 * (k > 0)                             # keep overlapping outlines apart
        ax.add_patch(Rectangle((gx0 + inset, gy0 + inset), gx1 - gx0 - 2 * inset,
                               gy1 - gy0 - 2 * inset, fill=False, ec=c, lw=2, zorder=4))
        tx = (pieces[0][0] + pieces[0][1]) / 2
        if k == 2:                                    # keep the label inside the outline
            tx -= 3
        ax.text(tx, r0 * BY + BY / 2, f"subproblem {k + 1}", ha="center", va="center", fontsize=9,
                color="0.15", zorder=5)
    arrow(ax, (0, -2.2), (XEXT, -2.2), r"$x_{\mathrm{ext}} = S_{\max}/(\rho\, b_y)$", (0, -1.7))
    arrow(ax, (NX - BX, NY + 1.2), (NX, NY + 1.2), r"$b_x$", (0, 1.0))
    arrow(ax, (0, NY + 4.2), (NX, NY + 4.2), r"$N_x$", (0, 1.0))
    arrow(ax, (-2.2, 0), (-2.2, BY), r"$b_y$", (-1.3, 0))
    ax.text(NX + 3.5, 2, "\n".join([r"$S_{\max}$: points per subproblem",
                                    r"$\rho$: points per cell",
                                    r"$b_x, b_y$: bin size in cells",
                                    r"$N_x$: grid width in cells"]),
            ha="left", va="bottom", fontsize=8.5, linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.75", lw=0.6))
    ax.set_xlim(-5, NX + 22)
    ax.set_ylim(-5.2, NY + 6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(HERE / "subgrid_2d.pdf", bbox_inches="tight")
    fig.savefig(HERE / "subgrid_2d.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
