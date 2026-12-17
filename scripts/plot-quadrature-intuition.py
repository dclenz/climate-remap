#!/usr/bin/env python3
"""Generate two qualitative figures for Finding 4 of paper/cell_average_supplement.tex
illustrating WHY the 1-pt-per-triangle x z-midpoint rule is ~1,000x worse than
6-pt Dunavant x knot-split GL-z (and exact Green's theorem):

  1. supp_quad_why_horiz.{pdf,png}:
     (a) 2D curved tracer bowl f(r) = 1 - r^2 on a Voronoi hexagon showing that
         the 6 triangle centroids sit on a single inner ring (r = 0.58 R), blind
         to outer-rim drop-off, whereas 6-pt Dunavant brackets both interior & rim.
     (b) Radial profile f(r) vs. area-weighted radial density p(r) showing exact
         r^2 mean = (5/12)R^2 vs. 1-pt centroid (4/12)R^2 -> 20% systematic bias
         on every horizontal quadratic curvature term (0% for Dunavant deg-4).

  2. supp_quad_why_vert_and_knots.{pdf,png}:
     (a) Curved vertical thermocline profile across one extruded MPAS layer
         [z_bot, z_top]: single z-midpoint misses 100% of vertical curvature shift
         (f_zz * dz^2 / 24), whereas knot-split 3-pt GL-z integrates it exactly.
     (b) Why 6-pt Dunavant is ~10^-6 (not 0): across an unclipped horizontal
         C^1 quadratic knot line, value and slope are continuous and only the
         small C^2 curvature jump contributes an O(h^4) ~10^-6 residual.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#8553A6"
AMBER = "#E69F00"
SKY = "#56B4E9"
DARK = "#223038"
MUTED = "#5C6F7A"
KNOT_GRAY = "#8C9BA5"


def setup_style():
    plt.rcParams.update({
        "font.size": 8.8,
        "font.family": "sans-serif",
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.4,
        "legend.fontsize": 7.5,
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "axes.edgecolor": DARK,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.7,
    })


def save(fig, name: str):
    stem = FIG_DIR / name
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def make_horizontal_mechanism():
    """Figure A: Why 1-pt-per-triangle misses 20% of horizontal quadratic curvature."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.6, 3.65),
                                   gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.patch.set_facecolor("white")

    # Regular unit hexagon (R = 1)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6.0
    verts = np.column_stack([np.cos(angles), np.sin(angles)])
    centroid = np.array([0.0, 0.0])

    # ---- Panel (a): 2D quadratic bowl f(x,y) = 1 - (x^2 + y^2) inside hexagon ----
    grid = np.linspace(-1.05, 1.05, 320)
    XX, YY = np.meshgrid(grid, grid)
    RR2 = XX**2 + YY**2
    FF = 1.0 - RR2

    hex_path = MplPath(verts)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    inside = hex_path.contains_points(pts).reshape(XX.shape)
    FF_masked = np.ma.masked_where(~inside, FF)

    cf = ax0.contourf(XX, YY, FF_masked, levels=np.linspace(0.0, 1.0, 21),
                      cmap="YlGnBu_r", alpha=0.82, zorder=1)
    ax0.contour(XX, YY, FF_masked, levels=[0.2, 0.4, 0.6, 0.8],
                colors="white", linewidths=0.7, alpha=0.65, zorder=2)

    # Hexagon boundary & fan triangles
    ax0.add_patch(MplPolygon(verts, closed=True, facecolor="none",
                             edgecolor=DARK, lw=1.4, zorder=3))
    for m in range(6):
        ax0.plot([0.0, verts[m, 0]], [0.0, verts[m, 1]], color=DARK, lw=0.75, alpha=0.55, zorder=3)

    # Ring showing where all 6 1-pt triangle centroids lie (r = 1/sqrt(3) ~ 0.577)
    th = np.linspace(0, 2 * np.pi, 200)
    r_tri1 = 1.0 / np.sqrt(3.0)
    ax0.plot(r_tri1 * np.cos(th), r_tri1 * np.sin(th), color=VERMILION, ls="--", lw=1.1, alpha=0.9, zorder=4)

    # Dunavant deg-4 6-pt nodes & 1-pt triangle centroids
    a1 = 0.81684757298045851
    b1 = 0.5 * (1.0 - a1)
    a2 = 0.10810301816807023
    b2 = 0.5 * (1.0 - a2)
    dun_bary = [(a1, b1), (b1, a1), (b1, b1), (a2, b2), (b2, a2), (b2, b2)]

    dun_pts = []
    tri1_pts = []
    for m in range(6):
        va, vb = verts[m], verts[(m + 1) % 6]
        tri1_pts.append((centroid + va + vb) / 3.0)
        for l1, l2 in dun_bary:
            l3 = 1.0 - l1 - l2
            dun_pts.append(l1 * centroid + l2 * va + l3 * vb)
    dun_pts = np.array(dun_pts)
    tri1_pts = np.array(tri1_pts)

    ax0.scatter(dun_pts[:, 0], dun_pts[:, 1], color=BLUE, edgecolor="white", s=22, lw=0.6,
                zorder=5, label="6-pt Dunavant (36 nodes)")
    ax0.scatter(tri1_pts[:, 0], tri1_pts[:, 1], color=VERMILION, edgecolor="white",
                marker="D", s=40, lw=0.9, zorder=6, label="1-pt/triangle centroids (6 nodes)")

    ax0.set_xlim(-1.08, 1.08)
    ax0.set_ylim(-1.08, 1.08)
    ax0.set_aspect("equal")
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_xlabel(r"1-pt ring ($r = 0.58\,R$) misses outer rim", fontsize=7.6, color=VERMILION, fontweight="bold", labelpad=4)
    ax0.set_title(r"(a) Curved Field $f(r) = 1 - r^2$ on a Hexagon", fontweight="bold", color=DARK, pad=6)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=1, frameon=False, fontsize=7.5)

    cbar = fig.colorbar(cf, ax=ax0, fraction=0.045, pad=0.025)
    cbar.set_label(r"$f(x,y) = 1 - r^2$", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)

    # ---- Panel (b): Radial curve f(r) = 1 - r^2 & area-weight r showing exact vs tri1 mean ----
    r = np.linspace(0.0, 1.0, 300)
    f_r = 1.0 - r**2
    # Exact average on unit hexagon: 1 - 5/12 = 7/12 = 0.58333...
    f_exact = 7.0 / 12.0
    # 1-pt/triangle average: 1 - 1/3 = 2/3 = 0.66667...
    f_tri1 = 2.0 / 3.0

    # Shaded area weight indicator along bottom (conceptual triangle width ~ r)
    ax1.fill_between(r, 0.0, 0.28 * r, color=AMBER, alpha=0.18, zorder=1,
                     label=r"Sub-triangle width $\propto r$ (more area near rim)")
    ax1.plot(r, f_r, color=DARK, lw=2.1, zorder=3, label=r"Radial curvature $f(r) = 1 - r^2$")

    # Horizontal mean lines
    ax1.axhline(f_exact, color=TEAL, ls="-", lw=1.7, zorder=4,
                label=r"Exact & 6-pt Dunavant mean: $1 - \frac{5}{12} = 0.583$")
    ax1.axhline(f_tri1, color=VERMILION, ls="--", lw=1.7, zorder=4,
                label=r"1-pt/triangle mean: $1 - \frac{4}{12} = 0.667$")

    # Show radial positions of 1-pt centroid vs Dunavant nodes (projected radii)
    r_dun_unique = sorted(set(np.round(np.linalg.norm(dun_pts, axis=1), 3)))
    ax1.scatter(r_dun_unique, [1.0 - rv**2 for rv in r_dun_unique],
                color=BLUE, edgecolor="white", s=34, lw=0.8, zorder=6, label="Dunavant node radii")
    ax1.scatter([r_tri1], [f_tri1], color=VERMILION, edgecolor="white",
                marker="D", s=54, lw=1.0, zorder=7)

    # Vertical double arrow for the 20% curvature bias (cleanly placed with label above)
    ax1.annotate("", xy=(0.86, f_exact), xytext=(0.86, f_tri1),
                 arrowprops=dict(arrowstyle="<->", color=VERMILION, lw=1.6), zorder=7)
    ax1.annotate("Misses 20% of\nhoriz. curvature!",
                 xy=(0.86, f_tri1 + 0.01), xytext=(0.80, 0.84),
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=VERMILION,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0),
                 bbox=dict(facecolor="white", alpha=0.92, edgecolor="0.88", pad=2.0), zorder=8)

    # Vertical dashed guide at r_tri1
    ax1.plot([r_tri1, r_tri1], [0.0, f_tri1], color=VERMILION, ls=":", lw=1.0, alpha=0.7, zorder=2)
    ax1.text(r_tri1 + 0.018, 0.05, r"$r_c = 0.58\,R$", color=VERMILION, fontsize=7.5, fontweight="bold")

    ax1.set_xlim(0.0, 1.03)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xlabel(r"Normalized radius $r / R$ from hexagon center to rim")
    ax1.set_ylabel(r"Field value $f(r)$")
    ax1.set_title("(b) Why Triangle Centroids Under-Sample Curvature", fontweight="bold", color=DARK, pad=6)
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.93, edgecolor="0.85")

    fig.tight_layout()
    save(fig, "supp_quad_why_horiz")


def make_vertical_and_knot_mechanism():
    """Figure B: (a) Vertical z-midpoint misses 100% of vertical curvature;
                 (b) Why unclipped 6-pt Dunavant has only ~10^-6 error across a C^1 knot."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.6, 3.55))
    fig.patch.set_facecolor("white")

    # ---- Panel (a): Vertical profile across one extruded MPAS layer [z_bot, z_top] ----
    # Coordinate s in [-1, 1] mapping z_bot -> z_top, with a curved thermocline knee
    s = np.linspace(-1.0, 1.0, 300)
    # Quadratic-like thermocline knee inside one layer (e.g., 100m-250m)
    # T(s) = 18.0 + 1.8*s - 1.5*s^2 -> midpoint T(0)=18.0, exact mean = 18.0 - 0.5 = 17.5
    T_z = 18.0 + 1.6 * s - 1.5 * (s**2)
    T_mid = 18.0
    T_exact = 17.5

    # Vertical knot line at s = 0.25
    s_knot = 0.25
    ax0.axhspan(-1.0, 1.0, color=AMBER, alpha=0.09, zorder=0)
    ax0.axhline(s_knot, color=KNOT_GRAY, ls="--", lw=1.0, zorder=1)
    ax0.text(14.98, s_knot + 0.05, r"Vertical knot $\zeta_t$", color=MUTED, fontsize=7.2, va="bottom")

    # Plot T(z) profile (x = T, y = s with top=+1 at top of plot)
    ax0.plot(T_z, s, color=DARK, lw=2.1, zorder=3, label=r"Continuous spline $\widehat{f}(z)$")

    # Single z-midpoint sample (1-pt/tri rule)
    ax0.axvline(T_mid, color=VERMILION, ls="--", lw=1.5, zorder=4,
                label=r"1-pt/tri ($z$-midpoint only): $\widehat{f}(z_{\mathrm{mid}})$")
    ax0.scatter([T_mid], [0.0], color=VERMILION, edgecolor="white", marker="D", s=58, lw=1.0, zorder=7)
    ax0.axhline(0.0, color=VERMILION, ls=":", lw=0.9, alpha=0.65, zorder=2)

    # Exact & knot-split 3-pt GL-z nodes
    ax0.axvline(T_exact, color=TEAL, ls="-", lw=1.6, zorder=4,
                label=r"Exact / knot-split GL-$z$ mean: $\overline{\widehat{f}}$")
    gl3 = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    z_nodes = []
    for a, b in [(-1.0, s_knot), (s_knot, 1.0)]:
        for xi in gl3:
            z_nodes.append(0.5 * (a + b) + 0.5 * (b - a) * xi)
    z_nodes = np.array(z_nodes)
    T_nodes = 18.0 + 1.6 * z_nodes - 1.5 * (z_nodes**2)
    ax0.scatter(T_nodes, z_nodes, color=BLUE, edgecolor="white", s=34, lw=0.8, zorder=6,
                label="Knot-split 3-pt GL-$z$ planes")

    # Shaded gap between exact mean and z-midpoint
    ax0.axvspan(T_exact, T_mid, color=VERMILION, alpha=0.14, zorder=1)
    ax0.annotate("", xy=(T_exact, -0.52), xytext=(T_mid, -0.52),
                 arrowprops=dict(arrowstyle="<->", color=VERMILION, lw=1.5), zorder=7)
    ax0.text(0.5 * (T_exact + T_mid), -0.60, "Misses 100% of\nvertical curvature\n" + r"($\frac{1}{24} f_{zz}\Delta z^2$)",
             ha="center", va="top", fontsize=7.0, fontweight="bold", color=VERMILION,
             bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=1.5), zorder=8)

    ax0.set_xlim(14.8, 18.85)
    ax0.set_ylim(-1.12, 1.12)
    ax0.set_yticks([-1.0, 0.0, 1.0])
    ax0.set_yticklabels([r"$z_{\mathrm{bot}}$", r"$z_{\mathrm{mid}}$", r"$z_{\mathrm{top}}$"])
    ax0.set_xlabel("Temperature ($^\\circ$C)")
    ax0.set_ylabel("Vertical position inside layer")
    ax0.set_title("(a) Vertical Blindness of Single $z$-Midpoint", fontweight="bold", color=DARK, pad=6)
    ax0.grid(True, axis="x", alpha=0.22)
    ax0.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.93, edgecolor="0.85")

    # ---- Panel (b): Why unclipped 6-pt Dunavant has only ~10^-6 error (smooth C^1 knot) ----
    # Compare across a knot at u = 0: two quadratic pieces matching C^0 and C^1, slight C^2 jump
    u = np.linspace(-1.0, 1.0, 400)
    # Smooth C^1 spline: f(u) = 0.55 + 0.25*u - 0.14*u^2 for u<=0; 0.55 + 0.25*u - 0.34*u^2 for u>0
    f_spline = np.where(u <= 0.0, 0.55 + 0.25 * u - 0.14 * (u**2),
                        0.55 + 0.25 * u - 0.34 * (u**2))
    # Best quartic polynomial approximation on [-1, 1] (what degree-4 Dunavant integrates exactly)
    poly4 = np.poly1d(np.polyfit(u, f_spline, 4))
    f_poly4 = poly4(u)
    # Best linear approximation on [-1, 1] (what degree-1 1-pt/tri integrates exactly)
    poly1 = np.poly1d(np.polyfit(u, f_spline, 1))
    f_poly1 = poly1(u)

    ax1.axvline(0.0, color=KNOT_GRAY, ls="--", lw=1.1, zorder=1)
    ax1.annotate(r"Horizontal knot $\xi_r$" "\n" r"($C^1$ smooth; $f''$ jumps)",
                 xy=(0.01, 0.86), xytext=(0.30, 0.86),
                 color=MUTED, fontsize=7.1, va="center", ha="left",
                 arrowprops=dict(arrowstyle="->", color=KNOT_GRAY, lw=1.0), zorder=6)

    ax1.fill_between(u, f_spline, f_poly1, color=VERMILION, alpha=0.16, zorder=1,
                     label="Curvature missed by deg-1 (1-pt/tri)")
    ax1.plot(u, f_poly1, color=VERMILION, ls=":", lw=1.5, zorder=3, label="Degree-1 fit (1-pt/tri exact space)")
    ax1.plot(u, f_spline, color=DARK, lw=2.3, zorder=4, label=r"$C^1$ quadratic B-spline $\widehat{f}(u)$")
    ax1.plot(u, f_poly4, color=BLUE, ls="--", lw=1.6, zorder=5,
             label="Degree-4 polynomial (Dunavant exact space)")

    ax1.text(0.0, 0.09,
             "Degree-4 Dunavant hugs the $C^1$ spline to $10^{-6}$;\n"
             "only the tiny $C^2$ kink across $\\xi_r$ causes $O(h^4)$ error.",
             ha="center", va="center", fontsize=7.2, color=DARK,
             bbox=dict(facecolor="white", alpha=0.92, edgecolor="0.82", pad=3.0), zorder=6)

    ax1.set_xlim(-1.05, 1.05)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xticks([-1, 0, 1])
    ax1.set_xticklabels(["Triangle\nvertex", r"Knot $\xi_r$", "Triangle\nedge"])
    ax1.set_ylabel("Tracer value")
    ax1.set_title("(b) Why Unclipped 6-pt Dunavant Reaches $10^{-6}$", fontweight="bold", color=DARK, pad=6)
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.93, edgecolor="0.85")

    fig.tight_layout()
    save(fig, "supp_quad_why_vert_and_knots")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_horizontal_mechanism()
    make_vertical_and_knot_mechanism()


if __name__ == "__main__":
    main()
