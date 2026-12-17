#!/usr/bin/env python3
"""Generate Paper-numbered companion figures (Figs. 5, 6, 9, 10, 12, 15) comparing
pointwise vs. exact Green's-theorem cell-average metrics for paper/cell_average_supplement.tex.
Does NOT touch any figures referenced by paper/paper_v2.tex.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "paper" / "experiments"
VK_DIR = ROOT / "runs" / "vertical-knots-study"
FLD_DIR = ROOT / "runs" / "field-vertical-knots-study" / "cases"
FIG_DIR = ROOT / "paper" / "figures"

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#8553A6"
AMBER = "#E69F00"
SKY = "#56B4E9"
DARK = "#223038"


def setup_style():
    plt.rcParams.update({
        "font.size": 8.8,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.4,
        "legend.fontsize": 7.4,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.65,
        "lines.markersize": 4.8,
        "axes.edgecolor": DARK,
    })


def read_csv(name: str) -> list[dict]:
    with (EXP_DIR / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name: str):
    stem = FIG_DIR / name
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def plot_fig5_bob_conv():
    """Paper Figure 5: BoB isotropic forward-lattice convergence (NRMSE, p99, max)."""
    rows = read_csv("cell_avg_repro_bob_convergence.csv")
    iso = ["7x7x7", "11x11x11", "17x17x17", "25x25x25", "35x35x35", "45x45x45"]
    by_key = {(r["nctrl"], r["variable"]): r for r in rows}
    sites = [int(by_key[(nc, "temp")]["ctrl_sites"]) for nc in iso]
    labels = ["$7^3$", "$11^3$", "$17^3$", "$25^3$", "$35^3$", "$45^3$"]
    x = np.arange(len(iso))

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    panels = [
        ("Range-Normalized RMSE (%)", "core_pt_nrmse", "core_avg_nrmse", 100.0, True),
        ("99th-Percentile Error", "core_pt_p99", "core_avg_p99", 1.0, False),
        ("Maximum Absolute Error", "core_pt_max", "core_avg_max", 1.0, False),
    ]
    for ax, (title, pt_col, avg_col, scale, add_vol) in zip(axes, panels):
        for var, col, marker, vlab in [("temp", BLUE, "o", "Temp"), ("sal", VERMILION, "s", "Sal")]:
            pt_vals = [float(by_key[(nc, var)][pt_col]) * scale for nc in iso]
            avg_vals = [float(by_key[(nc, var)][avg_col]) * scale for nc in iso]
            ax.plot(x, pt_vals, color=col, marker=marker, ls="-", label=f"{vlab} pointwise")
            ax.plot(x, avg_vals, color=col, marker=marker, ls="--", mfc="white",
                    lw=1.35, label=f"{vlab} cell-avg")
            if add_vol:
                # Compute vol-weighted NRMSE using range = rmse / nrmse
                vol_nrmse = []
                for nc in iso:
                    r = by_key[(nc, var)]
                    rng = float(r["core_pt_rmse"]) / float(r["core_pt_nrmse"])
                    vol_nrmse.append(100.0 * float(r["core_avg_vol_rmse"]) / rng)
                ax.plot(x, vol_nrmse, color=col, marker="^", ls=":", ms=4.2, lw=1.3,
                        alpha=0.85, label=f"{vlab} vol-wtd avg")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Isotropic Control Lattice")
        ax.set_title(title, fontweight="bold")
        if not add_vol:
            ax.set_ylabel("Error ($^\\circ$C / PSU)")
        else:
            ax.set_ylabel("NRMSE (% of range)")

    handles, labels_l = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", ncol=6, frameon=False,
               fontsize=7.3, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save(fig, "supp_paper_fig5_bob_conv")


def plot_fig6_holdout():
    """Paper Figure 6: Train & 10% column holdout NRMSE (pointwise vs exact cell-avg)."""
    rows = read_csv("cell_avg_repro_holdout.csv")
    cases = [
        ("niskine", "17x17x25", "Nisk.\n$17^2{\\times}25$"),
        ("niskine", "25x25x31", "Nisk.\n$25^2{\\times}31$"),
        ("bob", "17x17x17", "BoB\n$17^3$"),
        ("bob", "25x25x25", "BoB\n$25^3$"),
        ("bob", "35x35x35", "BoB\n$35^3$"),
        ("gulfstream", "20x20x40", "GS\n$20^2{\\times}40$"),
        ("gulfstream", "40x40x40", "GS\n$40^3$"),
        ("gulfstream", "60x40x40", "GS\n$60{\\times}40^2$"),
    ]
    grp = defaultdict(list)
    for r in rows:
        grp[(r["domain"], r["nctrl"], r["variable"])].append(r)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.6))
    x = np.arange(len(cases))
    bw = 0.20

    for ax, var, title in [(ax0, "temp", "Temperature NRMSE (%)"), (ax1, "sal", "Salinity NRMSE (%)")]:
        tr_pt, ho_pt, ho_pt_lo, ho_pt_hi = [], [], [], []
        tr_avg, ho_avg, ho_avg_lo, ho_avg_hi = [], [], [], []
        for dom, nc, _ in cases:
            rs = grp[(dom, nc, var)]
            tp = [100.0 * float(r["train_pt_nrmse"]) for r in rs]
            ta = [100.0 * float(r["train_avg_nrmse"]) for r in rs]
            hp = [100.0 * float(r["holdout_pt_nrmse"]) for r in rs]
            ha = [100.0 * float(r["holdout_avg_nrmse"]) for r in rs]
            tr_pt.append(np.mean(tp))
            tr_avg.append(np.mean(ta))
            ho_pt.append(np.mean(hp))
            ho_pt_lo.append(np.mean(hp) - np.min(hp))
            ho_pt_hi.append(np.max(hp) - np.mean(hp))
            ho_avg.append(np.mean(ha))
            ho_avg_lo.append(np.mean(ha) - np.min(ha))
            ho_avg_hi.append(np.max(ha) - np.mean(ha))

        ax.bar(x - 1.5 * bw, tr_pt, bw, color=SKY, label="Train (pointwise)")
        ax.bar(x - 0.5 * bw, tr_avg, bw, color=TEAL, label="Train (cell-avg)")
        ax.bar(x + 0.5 * bw, ho_pt, bw, color=BLUE, yerr=[ho_pt_lo, ho_pt_hi],
               capsize=2.2, error_kw={"lw": 0.9}, label="Holdout (pointwise)")
        ax.bar(x + 1.5 * bw, ho_avg, bw, color=VERMILION, yerr=[ho_avg_lo, ho_avg_hi],
               capsize=2.2, error_kw={"lw": 0.9}, label="Holdout (cell-avg)")

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in cases], fontsize=7.5)
        ax.set_ylabel("NRMSE (% of core range)")
        ax.set_title(title, fontweight="bold")
        ax.set_axisbelow(True)

    # Annotate the -24% / -22% Niskine 25x25x31 holdout drop
    ax0.annotate("-24%", xy=(1 + 1.5 * bw, 0.271), xytext=(1 + 1.5 * bw, 0.72),
                 ha="center", fontsize=7.3, fontweight="bold", color=VERMILION,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0))
    ax1.annotate("-22%", xy=(1 + 1.5 * bw, 0.567), xytext=(1 + 1.5 * bw, 1.30),
                 ha="center", fontsize=7.3, fontweight="bold", color=VERMILION,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0))

    ax0.set_ylim(0.05, 3.5)
    ax1.set_ylim(0.18, 2.8)
    ax0.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.93)
    fig.tight_layout()
    save(fig, "supp_paper_fig6_holdout")


def plot_fig9_degree():
    """Paper Figure 9: Spline degree comparison (holdout pointwise vs cell-avg NRMSE)."""
    rows = read_csv("cell_avg_repro_degree.csv")
    by_key = {}
    for r in rows:
        if abs(float(r["holdout_fraction"]) - 0.1) < 1e-6:
            by_key[(r["domain"], r["nctrl"], int(r["degree"]), float(r["regularization"]), r["variable"])] = r

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    panel_specs = [
        ("bob", "25x25x25", [(1, 0.0, "$1^*$"), (2, 1.0, "2"), (3, 1.0, "3"), (4, 1.0, "4")],
         "Bay of Bengal $25^3$ (10% Holdout)"),
        ("bob", "35x35x35", [(1, 0.0, "$1^*$"), (2, 1.0, "2"), (3, 1.0, "3")],
         "Bay of Bengal $35^3$ (10% Holdout)"),
        ("gulfstream", "40x40x40", [(1, 0.0, "$1^*$"), (2, 1.0, "2"), (3, 1.0, "3")],
         "Gulf Stream $40^3$ (10% Holdout)"),
    ]

    for idx, (dom, nc, degs, title) in enumerate(panel_specs):
        ax = axes[idx]
        x = np.arange(len(degs))
        bw = 0.20
        t_pt = [100.0 * float(by_key[(dom, nc, d, reg, "temp")]["holdout_pt_nrmse"]) for d, reg, _ in degs]
        t_avg = [100.0 * float(by_key[(dom, nc, d, reg, "temp")]["holdout_avg_nrmse"]) for d, reg, _ in degs]
        s_pt = [100.0 * float(by_key[(dom, nc, d, reg, "sal")]["holdout_pt_nrmse"]) for d, reg, _ in degs]
        s_avg = [100.0 * float(by_key[(dom, nc, d, reg, "sal")]["holdout_avg_nrmse"]) for d, reg, _ in degs]

        ax.bar(x - 1.5 * bw, t_pt, bw, color=BLUE, label="Temp pointwise")
        ax.bar(x - 0.5 * bw, t_avg, bw, color=SKY, label="Temp cell-avg")
        ax.bar(x + 0.5 * bw, s_pt, bw, color=VERMILION, label="Sal pointwise")
        ax.bar(x + 1.5 * bw, s_avg, bw, color=AMBER, label="Sal cell-avg")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in degs])
        ax.set_xlabel("Spline Degree $p$")
        if idx == 0:
            ax.set_ylabel("Holdout NRMSE (% of range)")
        ax.set_title(title, fontweight="bold")
        ax.set_axisbelow(True)

    # Highlight BoB 35^3 p=1* cell-avg jump (+40% T, +13% S)
    axes[1].annotate("+40%", xy=(0 - 0.5 * 0.20, 0.185), xytext=(0 - 0.5 * 0.20, 0.34),
                     ha="center", fontsize=7.4, fontweight="bold", color=BLUE,
                     arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    axes[0].set_ylim(0, 0.72)
    axes[1].set_ylim(0, 0.72)
    axes[2].set_ylim(0, 1.32)
    axes[0].legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.93)
    fig.tight_layout()
    save(fig, "supp_paper_fig9_degree")


def plot_fig10_reg():
    """Paper Figure 10: Regularization ablation highlighting cell-avg blowup detection."""
    rows = read_csv("cell_avg_repro_reg.csv")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.65))

    # Left panel: Bay of Bengal 25^3 & 35^3 (10% holdout Temperature RMSE vs c_target)
    for nc, col, marker, lbl in [("25x25x25", BLUE, "o", "BoB $25^3$"), ("35x35x35", VERMILION, "s", "BoB $35^3$")]:
        sub = [r for r in rows if r["domain"] == "bob" and r["nctrl"] == nc
               and abs(float(r["holdout_fraction"]) - 0.1) < 1e-6 and r["variable"] == "temp"]
        sub.sort(key=lambda r: float(r["regularization"]))
        # Plot c_target = 0 at a dedicated left position (x=0.002) with clear tick label "0 (off)"
        xs = [0.002 if float(r["regularization"]) == 0.0 else float(r["regularization"]) for r in sub]
        pt = [float(r["holdout_pt_rmse"]) for r in sub]
        avg = [float(r["holdout_avg_rmse"]) for r in sub]
        ax0.plot(xs, pt, color=col, marker=marker, ls="-", label=f"{lbl} pointwise")
        ax0.plot(xs, avg, color=col, marker=marker, ls="--", mfc="white", label=f"{lbl} cell-avg")

    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xticks([0.002, 0.01, 0.1, 1.0, 10.0])
    ax0.set_xticklabels(["0\n(off)", "0.01", "0.1", "1", "10"])
    ax0.set_xlabel(r"Yeh Regularization Threshold $c_{\mathrm{target}}$")
    ax0.set_ylabel("Holdout Temperature RMSE ($^\\circ$C)")
    ax0.set_title("(a) Bay of Bengal (10% Holdout): Unregularized Blowup", fontweight="bold")
    ax0.annotate("46,442 °C\n(vs. 1.18 °C pt)", xy=(0.002, 46442), xytext=(0.014, 9000),
                 fontsize=7.3, fontweight="bold", color=VERMILION,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0))
    ax0.annotate("10.4 °C\n(vs. 0.041 °C pt)", xy=(0.002, 10.41), xytext=(0.014, 2.2),
                 fontsize=7.3, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax0.set_ylim(0.012, 1.5e5)
    ax0.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.93)

    # Right panel: Niskine 35^3 (core fit, under-sampled) Temp & Sal RMSE vs c_target
    sub_t = [r for r in rows if r["domain"] == "niskine" and r["nctrl"] == "35x35x35" and r["variable"] == "temp"]
    sub_s = [r for r in rows if r["domain"] == "niskine" and r["nctrl"] == "35x35x35" and r["variable"] == "sal"]
    sub_t.sort(key=lambda r: float(r["regularization"]))
    sub_s.sort(key=lambda r: float(r["regularization"]))
    cs = [float(r["regularization"]) for r in sub_t]

    ax1.plot(cs, [float(r["core_pt_rmse"]) for r in sub_t], color=BLUE, marker="o", ls="-", label="Temp pointwise")
    ax1.plot(cs, [float(r["core_avg_rmse"]) for r in sub_t], color=BLUE, marker="o", ls="--", mfc="white", label="Temp cell-avg")
    ax1.plot(cs, [float(r["core_pt_rmse"]) for r in sub_s], color=VERMILION, marker="s", ls="-", label="Sal pointwise")
    ax1.plot(cs, [float(r["core_avg_rmse"]) for r in sub_s], color=VERMILION, marker="s", ls="--", mfc="white", label="Sal cell-avg")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 5, 10, 20])
    ax1.set_xticklabels(["1", "2", "5", "10", "20"])
    ax1.set_xlabel(r"Yeh Regularization Threshold $c_{\mathrm{target}}$")
    ax1.set_ylabel("Core RMSE ($^\\circ$C / PSU)")
    ax1.set_title("(b) Niskine $35^3$ (Under-Sampled): Hidden Ringing", fontweight="bold")
    ax1.annotate("45× higher\nthan pt RMSE", xy=(1.0, 0.3405), xytext=(2.1, 0.28),
                 fontsize=7.3, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax1.annotate("Still +147%\nat $c_{\\mathrm{tgt}}=2$", xy=(2.0, 0.0190), xytext=(3.8, 0.011),
                 fontsize=7.1, fontweight="bold", color=DARK,
                 arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9))
    ax1.set_ylim(8e-4, 0.8)
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.93)

    fig.tight_layout()
    save(fig, "supp_paper_fig10_reg")


def get_level_depths(domain: str, nctrl: str, roms_path: Path) -> np.ndarray:
    log_path = VK_DIR / f"{domain}-{nctrl}-adaptive-h0" / "run.log"
    text = log_path.read_text()
    m = re.search(r"MPAS mean vertical level parameters:\s*\{([^}]+)\}", text)
    lvl_u = np.array([float(x) for x in m.group(1).strip().split()], dtype=np.float64)
    with h5py.File(roms_path, "r") as h5:
        g = h5["tstt/elements/Quad4/tags"]
        mask = np.asarray(g["ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
        bname = "bathymetry" if "bathymetry" in g else "Bathymetry"
        bathy = np.asarray(g[bname][:], dtype=np.float64).reshape(-1)[mask]
        ssh = np.asarray(g["SSH"][:], dtype=np.float64).reshape(-1)[mask]
    min_h = -float(bathy.max())
    max_h = float(ssh.max())
    return -(min_h + lvl_u[::-1] * (max_h - min_h))


def load_field_adapt_by_level(case_key: str, var: str) -> list[tuple[int, float]]:
    """Return sorted (level, avg_rmse) pairs for core cells from a field-adaptive run."""
    vsub = "temperature" if var == "temp" else "salinity"
    path = FLD_DIR / case_key / "cell_average_metrics.csv"
    out = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["scope"] == "core" and vsub in r["variable"] and r["level"] != "overall":
                out.append((int(r["level"]), max(float(r["avg_rmse"]), 1e-6)))
    out.sort(key=lambda t: t[0])
    return out


def plot_fig12_vknots_depth():
    """Paper Figure 12: Depth-resolved exact cell-average RMSE comparing uniform,
    level-adaptive, and field-adaptive vertical knots (full depth + upper-ocean zoom)."""
    lvl_rows = read_csv("cell_avg_repro_vertical_knots_by_level.csv")
    specs = [
        ("bob", "35x35x35", "temp", ROOT / "data" / "roms_3d_projected_BoB.h5m",
         "bob-35x35x35-p2-reg1-field-g0p65-f0p1-c0p95-h0-s42",
         "BoB $35^3$ Temperature ($^\\circ$C)", 3600.0, 150.0),
        ("bob", "35x35x35", "sal", ROOT / "data" / "roms_3d_projected_BoB.h5m",
         "bob-35x35x35-p2-reg1-field-g0p65-f0p1-c0p95-h0-s42",
         "BoB $35^3$ Salinity (PSU)", 3600.0, 150.0),
        ("gulfstream", "40x40x40", "temp", ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
         "gulfstream-40x40x40-p2-reg1-field-g0p65-f0p1-c0p95-h0-s42",
         "Gulf Stream $40^3$ Temperature ($^\\circ$C)", 5250.0, 150.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.25), gridspec_kw={"height_ratios": [1.12, 1.0]})
    row_tags = [("a", "d"), ("b", "e"), ("c", "f")]

    for idx, (dom, nc, var, rpath, fkey, xlabel, zmax, zzoom) in enumerate(specs):
        ax_full = axes[0, idx]
        ax_zoom = axes[1, idx]
        depths = get_level_depths(dom, nc, rpath)

        # Gather series: (label, color, ls, lw, marker, depths_list, vals_list)
        series = []
        for mode, col, ls, lw, mk, mlab in [
            ("uniform", VERMILION, "--", 1.45, "s", "Uniform knots"),
            ("adaptive", BLUE, "-", 1.75, "o", "Level-adaptive knots"),
        ]:
            sub = [r for r in lvl_rows if r["domain"] == dom and r["nctrl"] == nc
                   and r["knot_mode"] == mode and r["variable"] == var]
            sub.sort(key=lambda r: int(r["level"]))
            sub = [r for r in sub if int(r["level"]) < len(depths)]
            ds = [depths[int(r["level"])] for r in sub]
            avg = [max(float(r["avg_rmse"]), 1e-6) for r in sub]
            series.append((mlab, col, ls, lw, mk, ds, avg))

        f_pairs = [(lv, v) for lv, v in load_field_adapt_by_level(fkey, var) if lv < len(depths)]
        f_ds = [depths[lv] for lv, _ in f_pairs]
        f_avg = [v for _, v in f_pairs]
        series.append(("Field-adaptive knots ($\\gamma{=}0.65$)", TEAL, "-", 1.9, "^", f_ds, f_avg))

        # Top row: full water column
        ax_full.axhspan(0.0, zzoom, color="#DCE6EC", alpha=0.45, zorder=0)
        for mlab, col, ls, lw, mk, ds, avg in series:
            ax_full.plot(avg, ds, color=col, ls=ls, lw=lw, label=mlab)
        ax_full.set_xscale("log")
        ax_full.set_ylim(zmax, -60)
        if idx == 0:
            ax_full.set_ylabel("Full Depth (m)")
        short_title = xlabel.split("(")[0].strip()
        ax_full.set_title(f"({row_tags[idx][0]}) {short_title}", fontweight="bold")

        # Bottom row: upper-ocean zoom (0..150 m)
        for mlab, col, ls, lw, mk, ds, avg in series:
            z_pts = [(v, d) for v, d in zip(avg, ds) if d <= zzoom + 20.0]
            ax_zoom.plot([p[0] for p in z_pts], [p[1] for p in z_pts],
                         color=col, ls=ls, lw=lw, marker=mk, markersize=3.2, alpha=0.95)
        ax_zoom.set_xscale("log")
        ax_zoom.set_ylim(zzoom, -4)
        ax_zoom.xaxis.set_minor_formatter(plt.NullFormatter())
        unit = xlabel.split("(")[-1].rstrip(")")
        ax_zoom.set_xlabel(f"Exact Cell-Avg RMSE ({unit})")
        if idx == 0:
            ax_zoom.set_ylabel("Upper-Ocean Zoom (m)")
        ax_zoom.set_title(f"({row_tags[idx][1]}) {short_title} (0–{int(zzoom)} m)", fontsize=8.8)

    # Clean non-overlapping x-axis limits & ticks on zoom row
    axes[1, 0].set_xlim(0.010, 0.50)
    axes[1, 0].set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    axes[1, 0].set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    axes[1, 1].set_xlim(0.0007, 0.38)
    axes[1, 1].set_xticks([1e-3, 1e-2, 1e-1])
    axes[1, 2].set_xlim(0.11, 0.92)
    axes[1, 2].set_xticks([0.15, 0.2, 0.3, 0.5, 0.8])
    axes[1, 2].set_xticklabels(["0.15", "0.2", "0.3", "0.5", "0.8"])

    # Annotations: full depth (uniform abyssal ringing eliminated by both adaptive methods)
    axes[0, 0].annotate("Uniform abyssal\nringing (13× spike)", xy=(0.0338, 2720), xytext=(0.022, 1650),
                        fontsize=6.8, fontweight="bold", color=VERMILION,
                        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95))
    axes[0, 1].annotate("Uniform abyssal\nringing (315× spike)", xy=(0.0252, 2720), xytext=(0.006, 1650),
                        fontsize=6.8, fontweight="bold", color=VERMILION,
                        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95))

    # Annotations: upper-ocean zoom (placed strictly in open whitespace)
    axes[1, 0].annotate("−18% at lv 1–2", xy=(0.01335, 3.0), xytext=(0.042, 48.0),
                        fontsize=6.9, fontweight="bold", color=TEAL,
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95))
    axes[1, 1].annotate("−27% at lv 1,\n−21% at lv 2", xy=(0.02169, 3.0), xytext=(0.0010, 16.0),
                        fontsize=6.9, fontweight="bold", color=TEAL,
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95))
    axes[1, 1].annotate("Horiz. floor\n(lv 5–9: ~1%)", xy=(0.0340, 15.0), xytext=(0.0010, 56.0),
                        fontsize=6.6, color=DARK,
                        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.85))
    axes[1, 2].annotate("−1% (horiz. front\ndominated)", xy=(0.378, 8.0), xytext=(0.125, 34.0),
                        fontsize=6.8, fontweight="bold", color=DARK,
                        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=8.3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    save(fig, "supp_paper_fig12_vknots_depth")


def plot_fig15_cons_tradeoff():
    """Paper Figure 15: Soft conservation weight sweep comparing delta-RMSE (pt, avg, vol-avg)."""
    rows = read_csv("cell_avg_repro_conservation.csv")
    base = {}
    for r in rows:
        if float(r["weight"]) == 0.0 and int(r["tiles_per_axis"]) == 4 and float(r["holdout_fraction"]) == 0.0:
            base[(r["domain"], r["nctrl"], r["variable"])] = r

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.65))
    dom_specs = [
        ("niskine", "25x25x31", TEAL, "o", "Niskine $25{\\times}25{\\times}31$"),
        ("bob", "25x25x25", SKY, "s", "BoB $25^3$"),
        ("bob", "35x35x35", BLUE, "^", "BoB $35^3$"),
        ("gulfstream", "40x40x40", VERMILION, "D", "Gulf Str. $40^3$"),
    ]

    for ax, var, title in [
        (ax0, "temp", "(a) Temperature $\\Delta$RMSE vs. $w$ ($4{\\times}4$ tiles)"),
        (ax1, "sal", "(b) Salinity $\\Delta$RMSE vs. $w$ ($4{\\times}4$ tiles)"),
    ]:
        for dom, nc, col, mk, lbl in dom_specs:
            sub = [r for r in rows if r["domain"] == dom and r["nctrl"] == nc
                   and int(r["tiles_per_axis"]) == 4 and float(r["holdout_fraction"]) == 0.0
                   and r["variable"] == var and float(r["weight"]) > 0.0]
            sub.sort(key=lambda r: float(r["weight"]))
            b = base[(dom, nc, var)]
            bpt = float(b["core_pt_rmse"])
            bavg = float(b["core_avg_rmse"])
            ws = [float(r["weight"]) for r in sub]
            dpt = [100.0 * (float(r["core_pt_rmse"]) - bpt) / bpt for r in sub]
            davg = [100.0 * (float(r["core_avg_rmse"]) - bavg) / bavg for r in sub]
            ax.plot(ws, dpt, color=col, marker=mk, ls="-", label=f"{lbl} (pt)")
            ax.plot(ws, davg, color=col, marker=mk, ls="--", mfc="white", lw=1.35, label=f"{lbl} (avg)")
        ax.set_xscale("log")
        ax.axhline(0.0, color=DARK, lw=0.7, ls=":")
        ax.set_xlabel("Conservation Penalty Weight $w$")
        ax.set_ylabel("Core RMSE Change vs. $w=0$ (%)")
        ax.set_title(title, fontweight="bold")

    ax0.set_ylim(-0.2, 2.3)
    ax0.annotate("BoB $35^3$: +0.93% avg\nvs. +1.84% pt", xy=(100, 0.93), xytext=(12.0, 1.30),
                 fontsize=7.1, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    ax1.set_ylim(-2.0, 62.0)
    ax1.annotate("Niskine $w=1000$:\n+56.1% avg vs. +45.7% pt", xy=(1000, 56.1), xytext=(12, 42),
                 fontsize=7.2, fontweight="bold", color=TEAL,
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7.4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    save(fig, "supp_paper_fig15_cons_tradeoff")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_fig5_bob_conv()
    plot_fig6_holdout()
    plot_fig9_degree()
    plot_fig10_reg()
    plot_fig12_vknots_depth()
    plot_fig15_cons_tradeoff()


if __name__ == "__main__":
    main()
