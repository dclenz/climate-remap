#!/usr/bin/env python3
"""Generate clean explanatory and story-comparison figures for paper/cell_average_supplement.tex."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon as MplPolygon
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CA_CSV = ROOT / "paper" / "experiments" / "cell_average_summary.csv"
FIG_DIR = ROOT / "paper" / "figures"

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#8553A6"
ORANGE_FILL = "#E9A35A"
DARK = "#223038"
MUTED = "#5C6F7A"
KNOT_GRAY = "#90A0AA"


def setup_style():
    plt.rcParams.update({
        "font.size": 9,
        "font.family": "sans-serif",
        "axes.labelsize": 9,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.8,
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


def make_metric_intuition():
    """Figure 1: Visual intuition for f_hat(x_c), f_bar, delta^FV (curvature shift),
       sigma_Omega (intra-cell std dev), e^pt, and e^avg."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.2, 3.65), sharey=True)
    fig.patch.set_facecolor("white")

    x = np.linspace(-1.0, 1.0, 300)

    # ---- Panel (a): Pure linear gradient inside cell [-1, 1] ----
    f_lin = 0.55 + 0.35 * x
    f_c_lin = 0.55
    f_bar_lin = 0.55
    sig_lin = 0.35 / np.sqrt(3.0)

    ax0.axvspan(-1.0, 1.0, color=ORANGE_FILL, alpha=0.12, zorder=0)
    ax0.axhspan(f_bar_lin - sig_lin, f_bar_lin + sig_lin, color=PURPLE, alpha=0.14, zorder=1,
                label=r"Intra-cell spread $\overline{\widehat{f}} \pm \sigma_\Omega$")
    ax0.plot(x, f_lin, color=BLUE, lw=2.2, zorder=3, label=r"Continuous MFA spline $\widehat{f}(x)$")
    ax0.axhline(f_bar_lin, color=VERMILION, ls="--", lw=1.6, zorder=3, label=r"Cell average $\overline{\widehat{f}}$")
    ax0.axvline(0.0, color=KNOT_GRAY, ls=":", lw=1.0, zorder=1)
    ax0.scatter([0.0], [f_c_lin], color=BLUE, edgecolor="white", s=65, lw=1.2, zorder=5,
                label=r"Centroid value $\widehat{f}(\mathbf{x}_c)$")

    # Vertical double-arrow showing sigma_Omega
    ax0.annotate("", xy=(0.72, f_bar_lin + sig_lin), xytext=(0.72, f_bar_lin),
                 arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.5), zorder=5)
    ax0.text(0.76, f_bar_lin + 0.5 * sig_lin, r"$\sigma_\Omega > 0$", color=PURPLE, fontsize=8.8,
             va="center", fontweight="bold")

    ax0.text(0.0, 0.14,
             r"Linear gradient integrates to $0$ about $\mathbf{x}_c$:" "\n"
             r"$\overline{\widehat{f}} = \widehat{f}(\mathbf{x}_c) \;\Longrightarrow\; \delta^{\mathrm{FV}} = 0$",
             ha="center", va="center", fontsize=8.2, color=DARK,
             bbox=dict(facecolor="white", alpha=0.92, edgecolor="0.82", pad=3.5))

    ax0.set_xlim(-1.12, 1.12)
    ax0.set_ylim(0.02, 1.08)
    ax0.set_xticks([-1, 0, 1])
    ax0.set_xticklabels(["Cell edge", r"Centroid $\mathbf{x}_c$", "Cell edge"])
    ax0.set_ylabel("Tracer value")
    ax0.set_title(r"(a) Linear Gradient: Large $\sigma_\Omega$, Zero Shift $\delta^{\mathrm{FV}}$",
                  fontsize=9.6, fontweight="bold", color=DARK, pad=7)

    # ---- Panel (b): Curved field inside cell [-1, 1] (thermocline / front knee) ----
    # Concave-down quadratic + slope: f(x) = 0.72 + 0.18*x - 0.36*x^2
    # Mean on [-1, 1] = 0.72 - 0.36*(1/3) = 0.60
    f_curv = 0.72 + 0.18 * x - 0.36 * (x ** 2)
    f_c = 0.72
    f_bar = 0.60
    y_mpas = 0.52  # discrete MPAS cell average reference
    sig_c = np.sqrt(np.mean((f_curv - f_bar) ** 2))

    ax1.axvspan(-1.0, 1.0, color=ORANGE_FILL, alpha=0.12, zorder=0)
    ax1.axhspan(f_bar - sig_c, f_bar + sig_c, color=PURPLE, alpha=0.14, zorder=1)
    ax1.plot(x, f_curv, color=BLUE, lw=2.2, zorder=3)
    ax1.axhline(f_bar, color=VERMILION, ls="--", lw=1.6, zorder=3)
    ax1.axhline(y_mpas, color=DARK, ls="-.", lw=1.4, zorder=3, label=r"MPAS cell average $\bar{y}$")
    ax1.axvline(0.0, color=KNOT_GRAY, ls=":", lw=1.0, zorder=1)
    ax1.scatter([0.0], [f_c], color=BLUE, edgecolor="white", s=65, lw=1.2, zorder=5)

    # Annotate curvature shift delta^FV = f_bar - f_hat(x_c) in open space just right of x_c
    ax1.annotate("", xy=(0.10, f_bar), xytext=(0.10, f_c),
                 arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.7), zorder=6)
    ax1.text(0.15, 0.5 * (f_bar + f_c), r"$\delta^{\mathrm{FV}}$", color=TEAL,
             fontsize=9.5, ha="left", va="center", fontweight="bold")

    # Annotate e^pt and e^avg on the right
    ax1.annotate("", xy=(0.56, y_mpas), xytext=(0.56, f_c),
                 arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.3), zorder=6)
    ax1.text(0.60, 0.64, r"$e^{\mathrm{pt}}$", color=BLUE, fontsize=8.8, va="center", fontweight="bold")

    ax1.annotate("", xy=(0.82, y_mpas), xytext=(0.82, f_bar),
                 arrowprops=dict(arrowstyle="<->", color=VERMILION, lw=1.3), zorder=6)
    ax1.text(0.86, 0.56, r"$e^{\mathrm{avg}}$", color=VERMILION, fontsize=8.8, va="center", fontweight="bold")

    ax1.text(0.0, 0.14,
             r"Curvature ($H_f \neq 0$) separates $\overline{\widehat{f}}$ from $\widehat{f}(\mathbf{x}_c)$:" "\n"
             r"$e^{\mathrm{avg}} = e^{\mathrm{pt}} + \delta^{\mathrm{FV}}$",
             ha="center", va="center", fontsize=8.2, color=DARK,
             bbox=dict(facecolor="white", alpha=0.92, edgecolor="0.82", pad=3.5))

    ax1.set_xlim(-1.12, 1.12)
    ax1.set_xticks([-1, 0, 1])
    ax1.set_xticklabels(["Cell edge", r"Centroid $\mathbf{x}_c$", "Cell edge"])
    ax1.set_title(r"(b) Curved Profile: Curvature Shift $\delta^{\mathrm{FV}} = \overline{\widehat{f}} - \widehat{f}(\mathbf{x}_c)$",
                  fontsize=9.6, fontweight="bold", color=DARK, pad=7)

    # Combined clean top legend
    h0, l0 = ax0.get_legend_handles_labels()
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=3, frameon=False,
               fontsize=8.0, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    save(fig, "supp_metric_intuition")


def make_quadrature_methods():
    """Figure 2: Side-by-side comparison of the three cell-averaging methods studied:
       (a) Green's theorem on 1D knot-split edges; (b) 6-pt Dunavant triangle fan; (c) 1-pt-per-triangle."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    # Realistic CCW Voronoi hexagon in [0, 1]^2
    verts = np.array([
        [0.24, 0.18],
        [0.64, 0.14],
        [0.86, 0.46],
        [0.68, 0.84],
        [0.30, 0.86],
        [0.14, 0.52],
    ])
    centroid = verts.mean(axis=0)
    xi_r, eta_s = 0.50, 0.52
    nv = len(verts)

    # Dunavant deg-4 6-pt constants
    a1 = 0.81684757298045851
    b1 = 0.5 * (1.0 - a1)
    a2 = 0.10810301816807023
    b2 = 0.5 * (1.0 - a2)
    dun_bary = [(a1, b1), (b1, a1), (b1, b1), (a2, b2), (b2, a2), (b2, b2)]
    gl3 = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])

    for ax in axes:
        ax.axvline(xi_r, color=KNOT_GRAY, ls="--", lw=0.9, zorder=1)
        ax.axhline(eta_s, color=KNOT_GRAY, ls="--", lw=0.9, zorder=1)
        ax.add_patch(MplPolygon(verts, closed=True, facecolor=ORANGE_FILL, alpha=0.18,
                                edgecolor=DARK, lw=1.1, zorder=2))
        ax.set_xlim(0.03, 0.97)
        ax.set_ylim(0.03, 0.97)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # ---- Panel (a): Green's Theorem on 1D knot-split edges ----
    ax = axes[0]
    u1_min = verts[:, 0].min()
    ax.axvline(u1_min, color=PURPLE, ls=":", lw=1.2, zorder=2)
    ax.text(u1_min + 0.015, 0.94, r"$u_{1,\min}$", color=PURPLE, fontsize=8.0, va="top", fontweight="bold")
    ax.text(xi_r + 0.015, 0.94, r"$\xi_r$", color=MUTED, fontsize=8.0, va="top")
    ax.text(0.95, eta_s + 0.015, r"$\eta_s$", color=MUTED, fontsize=8.0, ha="right", va="bottom")

    for m in range(nv):
        va, vb = verts[m], verts[(m + 1) % nv]
        du1, du2 = vb[0] - va[0], vb[1] - va[1]
        col = BLUE if du2 > 0 else VERMILION
        arrow = FancyArrowPatch(tuple(va), tuple(vb), arrowstyle="-|>", mutation_scale=10,
                                color=col, lw=1.8, shrinkA=1, shrinkB=1, zorder=4)
        ax.add_patch(arrow)
        if abs(du2) > 1e-9:
            ts = [0.0, 1.0]
            if abs(du1) > 1e-9 and min(va[0], vb[0]) < xi_r < max(va[0], vb[0]):
                ts.append((xi_r - va[0]) / du1)
            if min(va[1], vb[1]) < eta_s < max(va[1], vb[1]):
                ts.append((eta_s - va[1]) / du2)
            ts.sort()
            for k in range(len(ts) - 1):
                ta, tb = ts[k], ts[k + 1]
                for xi in gl3:
                    t = 0.5 * (ta + tb) + 0.5 * (tb - ta) * xi
                    pt = va + t * (vb - va)
                    ax.scatter([pt[0]], [pt[1]], color="white", edgecolor=col, s=22, lw=1.2, zorder=5)
            for tc in ts[1:-1]:
                pc = va + tc * (vb - va)
                ax.scatter([pc[0]], [pc[1]], color=TEAL, marker="D", s=26, zorder=6)

    ax.set_title("(a) Green's Theorem (Exact)\n1D knot-split edges + IntBasisFun", fontsize=9.0, fontweight="bold", pad=6)
    ax.set_xlabel("Exact to $10^{-12}$ (no 2D triangulation)", fontsize=8.2, color=MUTED)

    # ---- Panel (b): Unclipped Triangle-Fan 6-pt Dunavant ----
    ax = axes[1]
    for m in range(nv):
        va, vb = verts[m], verts[(m + 1) % nv]
        ax.plot([centroid[0], va[0]], [centroid[1], va[1]], color=DARK, lw=0.8, alpha=0.55, zorder=3)
        for l1, l2 in dun_bary:
            l3 = 1.0 - l1 - l2
            pt = l1 * centroid + l2 * va + l3 * vb
            ax.scatter([pt[0]], [pt[1]], color=BLUE, s=16, alpha=0.9, zorder=5)
    ax.scatter([centroid[0]], [centroid[1]], color=DARK, s=24, zorder=6)
    ax.set_title("(b) Triangle-Fan 6-pt Dunavant\n36 2D nodes × 3-pt Gauss-Legendre in z", fontsize=9.0, fontweight="bold", pad=6)
    ax.set_xlabel("Agrees with Green to $10^{-6}$; gives $\\sigma_\\Omega$", fontsize=8.2, color=MUTED)

    # ---- Panel (c): 1-Point-per-Triangle Centroid Rule ----
    ax = axes[2]
    for m in range(nv):
        va, vb = verts[m], verts[(m + 1) % nv]
        ax.plot([centroid[0], va[0]], [centroid[1], va[1]], color=DARK, lw=0.8, alpha=0.55, zorder=3)
        tc = (centroid + va + vb) / 3.0
        ax.scatter([tc[0]], [tc[1]], color=VERMILION, edgecolor="white", s=45, lw=1.0, zorder=5)
    ax.scatter([centroid[0]], [centroid[1]], color=DARK, s=24, zorder=6)
    ax.set_title("(c) 1-pt-per-Triangle Baseline\n6 sub-triangle centroids × z midpoint", fontsize=9.0, fontweight="bold", pad=6)
    ax.set_xlabel("Differs from exact by up to $0.146\\,^\\circ$C", fontsize=8.2, color=MUTED)

    fig.tight_layout()
    save(fig, "supp_quadrature_methods")


def make_story_comparisons():
    """Figure 3: Two-panel visual synthesis of the key stories:
       (a) Pointwise vs Cell-Avg vs Vol-Wtd Avg RMSE vs Intra-Cell Std across domains;
       (b) Quadrature method discrepancy vs exact Green's theorem (6-pt Dunavant vs 1-pt/tri)."""
    with CA_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))

    def get(dom, nctrl, h, w, scope, var):
        for r in rows:
            if (r["domain"] == dom and r["nctrl"] == nctrl
                    and abs(float(r["holdout_fraction"]) - h) < 1e-6
                    and abs(float(r["cons_weight"]) - w) < 1e-6
                    and r["scope"] == scope and r["variable"] == var):
                return r
        raise KeyError((dom, nctrl, h, w, scope, var))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    fig.patch.set_facecolor("white")

    # ---- Panel (a): Temperature scale hierarchy across 4 key cases ----
    cases = [
        ("Niskine\n(core)", get("niskine", "25x25x31", 0.0, 0.0, "core", "temp")),
        ("Niskine\n(10% holdout)", get("niskine", "25x25x31", 0.1, 0.0, "holdout_core", "temp")),
        ("BoB $35^3$\n(core)", get("bob", "35x35x35", 0.0, 0.0, "core", "temp")),
        ("Gulf Str. $40^3$\n(core)", get("gulfstream", "40x40x40", 0.0, 0.0, "core", "temp")),
    ]
    x = np.arange(len(cases))
    bw = 0.155
    vals_pt = [float(c[1]["pt_rmse"]) for c in cases]
    vals_avg = [float(c[1]["avg_rmse"]) for c in cases]
    vals_vol = [float(c[1]["avg_vol_rmse"]) for c in cases]
    vals_fv = [float(c[1]["fv_shift_rms"]) for c in cases]
    vals_std = [float(c[1]["intracell_std_rms"]) for c in cases]

    ax0.bar(x - 2.0 * bw, vals_pt, bw, color=BLUE, label="Pointwise RMSE")
    ax0.bar(x - 1.0 * bw, vals_avg, bw, color=VERMILION, label="Cell-avg RMSE (exact)")
    ax0.bar(x + 0.0 * bw, vals_vol, bw, color=TEAL, label="Vol-wtd cell-avg RMSE")
    ax0.bar(x + 1.0 * bw, vals_fv, bw, color="#E69F00", label=r"Curvature shift ($\delta^{\mathrm{FV}}$)")
    ax0.bar(x + 2.0 * bw, vals_std, bw, color=PURPLE, alpha=0.82, label=r"Intra-cell std ($\sigma_\Omega$)")

    ax0.set_yscale("log")
    ax0.set_ylim(4.5e-3, 0.72)
    ax0.set_xticks(x)
    ax0.set_xticklabels([c[0] for c in cases], fontsize=8.2)
    ax0.set_ylabel("Temperature ($^\\circ$C)")
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.set_axisbelow(True)
    ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="0.85", fontsize=6.8, ncol=2)
    ax0.set_title("(a) Error Metrics vs. Within-Cell Variation", fontsize=9.6, fontweight="bold", pad=6)

    # Annotate -24% holdout drop on Niskine
    ax0.annotate("-24%", xy=(1 - 1.0 * bw, vals_avg[1]), xytext=(1 - 1.0 * bw, vals_avg[1] * 2.15),
                 ha="center", fontsize=7.6, fontweight="bold", color=VERMILION,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0))

    # ---- Panel (b): Quadrature discrepancy vs exact Green's theorem (RMS & Max, Temperature) ----
    q_cases = [
        ("Niskine\n$25{\\times}25{\\times}31$", get("niskine", "25x25x31", 0.0, 0.0, "core", "temp")),
        ("BoB\n$35^3$", get("bob", "35x35x35", 0.0, 0.0, "core", "temp")),
        ("Gulf Str.\n$40^3$", get("gulfstream", "40x40x40", 0.0, 0.0, "core", "temp")),
    ]
    xq = np.arange(len(q_cases))
    bw2 = 0.20
    dun_rms = [float(c[1]["quad_diff_dunavant_rms"]) for c in q_cases]
    dun_max = [float(c[1]["quad_diff_dunavant_max"]) for c in q_cases]
    tri_rms = [float(c[1]["quad_diff_tri1_rms"]) for c in q_cases]
    tri_max = [float(c[1]["quad_diff_tri1_max"]) for c in q_cases]

    ax1.bar(xq - 1.5 * bw2, dun_rms, bw2, color=BLUE, label="6-pt Dunavant RMS")
    ax1.bar(xq - 0.5 * bw2, dun_max, bw2, color="#56B4E9", label="6-pt Dunavant Max")
    ax1.bar(xq + 0.5 * bw2, tri_rms, bw2, color=VERMILION, label="1-pt/triangle RMS")
    ax1.bar(xq + 1.5 * bw2, tri_max, bw2, color="#E69F00", label="1-pt/triangle Max")

    ax1.set_yscale("log")
    ax1.set_ylim(3e-7, 0.6)
    ax1.set_xticks(xq)
    ax1.set_xticklabels([c[0] for c in q_cases], fontsize=8.3)
    ax1.set_ylabel("Discrepancy vs. Exact Green ($^\\circ$C)")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="0.85", fontsize=7.2, ncol=2)
    ax1.set_title("(b) Quadrature Error Relative to Exact Green", fontsize=9.6, fontweight="bold", pad=6)

    fig.tight_layout()
    save(fig, "supp_story_comparisons")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_metric_intuition()
    make_quadrature_methods()
    make_story_comparisons()


if __name__ == "__main__":
    main()
