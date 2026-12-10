#!/usr/bin/env python3
"""Generate publication-quality figures for Priority 1 scalar remapping studies.

Produces standalone, title-free PDF + 300-DPI PNG figures under paper/figures/
(matching scripts/plot-forward-convergence.py styling) covering:
  1. Spline degree comparison (holdout NRMSE, encode time)
  2. Bay of Bengal regularization ablation (holdout NRMSE, target bounds) + Niskine 35^3 stabilization
  3. Direct out-of-sample (10% column holdout) vs. in-sample vs. round-trip validation
  4. Spatial visualizations:
     - Bay of Bengal 35^3 regularization OFF vs. ON (surface & bottom/mid-depth)
     - Coarse MPAS Voronoi cells vs. smooth MFA-remapped ROMS field (Bay of Bengal & Gulf Stream)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"

COLORS = {"temp": "#0072B2", "sal": "#D55E00"}
LABELS = {"temp": "Temperature", "sal": "Salinity"}
MARKERS = {"temp": "o", "sal": "s"}


def setup_style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
    })


def save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.name}.pdf/.png")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot_degree_study():
    path = ROOT / "runs" / "p1-degree-study" / "degree_study_summary.csv"
    if not path.is_file():
        print("Skipping degree study plots (CSV missing)")
        return
    rows = read_csv(path)

    # BoB 25^3 (10% holdout): p=1 (reg=0), p=2,3,4 (reg=1)
    bob25 = [
        r for r in rows
        if r["domain"] == "bob" and r["nctrl"] == "25x25x25"
        and float(r["holdout_fraction"]) == 0.1
        and ((int(r["degree"]) == 1 and float(r["regularization"]) == 0.0)
             or (int(r["degree"]) >= 2 and float(r["regularization"]) == 1.0))
    ]
    # Also BoB 35^3 and Gulf Stream 40^3 (p=1,2,3)
    gs40 = [
        r for r in rows
        if r["domain"] == "gulfstream" and r["nctrl"] == "40x40x40"
        and float(r["holdout_fraction"]) == 0.1
    ]

    # Fig 1a: Holdout NRMSE vs degree on BoB 25^3 & Gulf Stream 40^3
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for ax, subset, xticks in [
        (axes[0], bob25, [1, 2, 3, 4]),
        (axes[1], gs40, [1, 2, 3]),
    ]:
        for var in ("temp", "sal"):
            vrows = sorted([r for r in subset if r["variable"] == var], key=lambda r: int(r["degree"]))
            degs = [int(r["degree"]) for r in vrows]
            ho = [100.0 * float(r["holdout_nrmse"]) for r in vrows]
            tr = [100.0 * float(r["core_nrmse"]) for r in vrows]
            ax.plot(degs, ho, marker=MARKERS[var], color=COLORS[var], label=f"{LABELS[var]} (holdout)")
            ax.plot(degs, tr, marker=MARKERS[var], color=COLORS[var], ls="--", alpha=0.55,
                    label=f"{LABELS[var]} (in-sample)")
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{d}*" if d == 1 else str(d) for d in xticks])
        ax.set_xlabel("Spline degree ($p$)")
        ax.set_ylabel("Range-normalized RMSE (%)")
    axes[0].legend(frameon=False, ncol=1, loc="center left")
    axes[0].text(0.97, 0.95, "Bay of Bengal ($25^3$)", transform=axes[0].transAxes, va="top", ha="right", fontsize=8.5)
    axes[1].text(0.97, 0.95, "Gulf Stream ($40^3$)", transform=axes[1].transAxes, va="top", ha="right", fontsize=8.5)
    fig.tight_layout()
    save(fig, FIG_DIR / "p1_degree_accuracy")

    # Fig 1b: Encode time vs degree
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    configs = [
        ("Bay of Bengal ($25^3$)", bob25, "#0072B2", "o"),
        ("Bay of Bengal ($35^3$)",
         [r for r in rows if r["domain"] == "bob" and r["nctrl"] == "35x35x35" and float(r["holdout_fraction"]) == 0.1],
         "#009E73", "^"),
        ("Gulf Stream ($40^3$)", gs40, "#D55E00", "s"),
    ]
    for label, sub, color, marker in configs:
        vrows = sorted([r for r in sub if r["variable"] == "temp"], key=lambda r: int(r["degree"]))
        ax.plot([int(r["degree"]) for r in vrows], [float(r["encode_s"]) for r in vrows],
                marker=marker, color=color, label=label)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1*", "2", "3", "4"])
    ax.set_yscale("log")
    ax.set_xlabel("Spline degree ($p$)")
    ax.set_ylabel("Forward encode time (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, FIG_DIR / "p1_degree_encode_time")


def plot_reg_study():
    path = ROOT / "runs" / "p1-reg-study" / "reg_study_summary.csv"
    if not path.is_file():
        print("Skipping regularization study plots (CSV missing)")
        return
    rows = read_csv(path)

    # BoB 25^3 and 35^3 (holdout=0.1) across c_target (with reg=0 plotted at an explicit categorical/symlog slot)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    # Left panel: BoB 25^3 and 35^3 holdout RMSE (temperature & salinity) vs c_target
    bob35 = [r for r in rows if r["domain"] == "bob" and r["nctrl"] == "35x35x35" and float(r["holdout_fraction"]) == 0.1]
    bob25 = [r for r in rows if r["domain"] == "bob" and r["nctrl"] == "25x25x25" and float(r["holdout_fraction"]) == 0.1]

    ax = axes[0]
    for sub, ls, tag in [(bob35, "-", "$35^3$"), (bob25, "--", "$25^3$")]:
        for var in ("temp", "sal"):
            vrows = sorted([r for r in sub if r["variable"] == var], key=lambda r: float(r["regularization"]))
            xs = [float(r["regularization"]) for r in vrows]
            # Plot positive values cleanly on log scale, place 0 at 1e-3 with broken-axis label "0 (off)"
            xplot = [1e-3 if x == 0.0 else x for x in xs]
            ys = [100.0 * float(r["holdout_nrmse"]) for r in vrows]
            ax.plot(xplot, ys, marker=MARKERS[var], color=COLORS[var], ls=ls,
                    label=f"{LABELS[var]} ({tag})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_xticklabels(["0\n(off)", "0.01", "0.1", "1", "10"])
    ax.set_xlabel("Regularization threshold ($c_{\\mathrm{target}}$)")
    ax.set_ylabel("10% Holdout NRMSE (%)")
    ax.set_ylim(0.06, 9.0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.text(0.04, 0.05, "Bay of Bengal ($p=2$)", transform=ax.transAxes, va="bottom", fontsize=8.5)

    # Right panel: Max target temperature excursion (max(undershoot, overshoot)) for BoB 35^3 and Niskine 35^3
    ax2 = axes[1]
    bob35_all = [r for r in rows if r["domain"] == "bob" and r["nctrl"] == "35x35x35"
                 and float(r["holdout_fraction"]) == 0.1 and r["variable"] == "temp"]
    nisk35 = [r for r in rows if r["domain"] == "niskine" and r["nctrl"] == "35x35x35"
              and r["variable"] == "temp"]

    for sub, color, marker, label in [
        (bob35_all, "#0072B2", "o", "Bay of Bengal ($35^3$)"),
        (nisk35, "#CC79A7", "^", "Niskine ($35^3$)"),
    ]:
        sub = sorted(sub, key=lambda r: float(r["regularization"]))
        xs = [1e-3 if float(r["regularization"]) == 0.0 else float(r["regularization"]) for r in sub]
        exc = [max(float(r["target_max_undershoot"]), float(r["target_max_overshoot"])) for r in sub]
        # Floor 0 at 1e-4 for log visualization and mark explicitly
        yplot = [max(v, 1e-4) for v in exc]
        ax2.plot(xs, yplot, marker=marker, color=color, label=label)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([1e-3, 1e-1, 1.0, 5.0, 20.0])
    ax2.set_xticklabels(["0\n(off)", "0.1", "1", "5", "20"])
    ax2.set_ylim(3e-5, 1e7)
    ax2.axhline(1e-4, color="0.5", ls=":", lw=0.9)
    ax2.text(0.97, 0.08, "zero excursion (exact envelope)", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=7, color="0.35")
    ax2.set_xlabel("Regularization threshold ($c_{\\mathrm{target}}$)")
    ax2.set_ylabel("Max target temp. excursion ($^\\circ$C)")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, FIG_DIR / "p1_regularization_ablation")


def plot_holdout_comparison():
    ho_path = ROOT / "runs" / "p1-holdout-study" / "holdout_summary.csv"
    rt_path = ROOT / "runs" / "p1-holdout-study" / "roundtrip_crosscheck_summary.csv"
    if not ho_path.is_file():
        print("Skipping holdout plots (CSV missing)")
        return
    ho_rows = read_csv(ho_path)
    rt_rows = read_csv(rt_path) if rt_path.is_file() else []

    # Group holdout by (domain, nctrl, variable)
    grouped = defaultdict(list)
    for r in ho_rows:
        grouped[(r["domain"], r["nctrl"], r["variable"])].append(r)

    rt_map = {(r["domain"], r["fwd_nctrl"], r["variable"]): float(r["roundtrip_nrmse"]) * 100.0 for r in rt_rows}

    configs = [
        ("niskine", "17x17x25", "Niskine\n17×17×25"),
        ("niskine", "25x25x31", "Niskine\n25×25×31"),
        ("bob", "25x25x25", "BoB\n$25^3$"),
        ("bob", "35x35x35", "BoB\n$35^3$"),
        ("gulfstream", "40x40x40", "Gulf Str.\n$40^3$"),
        ("gulfstream", "60x40x40", "Gulf Str.\n60×40×40"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=False)
    x = np.arange(len(configs))
    width = 0.27

    for ax, var in zip(axes, ("temp", "sal")):
        tr_vals, ho_vals, ho_lo, ho_hi, rt_vals = [], [], [], [], []
        for dom, nc, _ in configs:
            sub = grouped[(dom, nc, var)]
            t_list = [float(r["train_nrmse"]) * 100.0 for r in sub]
            h_list = [float(r["holdout_nrmse"]) * 100.0 for r in sub]
            tr_vals.append(np.mean(t_list))
            h_mean = np.mean(h_list)
            ho_vals.append(h_mean)
            ho_lo.append(h_mean - min(h_list))
            ho_hi.append(max(h_list) - h_mean)
            rt_vals.append(rt_map.get((dom, nc, var), np.nan))

        ax.bar(x - width, tr_vals, width, label="In-sample (train)", color="#56B4E9", edgecolor="black", lw=0.5)
        ax.bar(x, ho_vals, width, yerr=[ho_lo, ho_hi], capsize=2.5,
               label="10% Column holdout", color=COLORS[var], edgecolor="black", lw=0.5)
        rt_mask = [i for i, v in enumerate(rt_vals) if np.isfinite(v)]
        if rt_mask:
            ax.bar([x[i] + width for i in rt_mask], [rt_vals[i] for i in rt_mask], width,
                   label="Round-trip", color="#009E73", edgecolor="black", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in configs], fontsize=7.5)
        ax.set_ylabel(f"{LABELS[var]} NRMSE (%)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, FIG_DIR / "p1_holdout_vs_roundtrip")


def lon_lat_from_xyz(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.linalg.norm(xyz, axis=-1)
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2] / r, -1.0, 1.0)))
    return lon, lat


def read_roms_surface_grid(h5_path: Path, tag_name: str, level: int = 0):
    with h5py.File(h5_path, "r") as h5:
        root = h5["tstt"]
        nodes_ds = root["nodes/coordinates"]
        nodes = np.asarray(nodes_ds, dtype=np.float64)
        node_start = int(nodes_ds.attrs["start_id"])
        qgrp = root["elements/Quad4"]
        conn = np.asarray(qgrp["connectivity"], dtype=np.int64) - node_start
        mask_tag = "ROMS_Mask" if "ROMS_Mask" in qgrp["tags"] else "GRID_IMASK"
        mask = np.asarray(qgrp["tags"][mask_tag][:], dtype=np.int32).reshape(-1) == 1
        vals_raw = np.asarray(qgrp["tags"][tag_name][:], dtype=np.float64)
        vals = vals_raw[:, level]
    nx = abs(int(conn[0, 2] - conn[0, 1]))
    ny = len(nodes) // nx
    lon_n, lat_n = lon_lat_from_xyz(nodes)
    lon2d = lon_n.reshape(ny, nx)
    lat2d = lat_n.reshape(ny, nx)
    ny_c, nx_c = ny - 1, nx - 1
    if len(vals) != ny_c * nx_c:
        # Fallback: return cell-level polygons instead of structured grid
        return lon_n, lat_n, (conn, mask, vals)
    grid = np.where(mask, vals, np.nan).reshape(ny_c, nx_c)
    return lon2d, lat2d, grid


def plot_bob_reg_spatial():
    reg0_h5 = ROOT / "runs" / "p1-reg-study" / "bob-35x35x35-p2-reg0p0-h0" / "forward_remap.h5m"
    reg1_h5 = ROOT / "runs" / "p1-reg-study" / "bob-35x35x35-p2-reg1p0-h0" / "forward_remap.h5m"
    if not (reg0_h5.is_file() and reg1_h5.is_file()):
        print("Skipping BoB reg on/off spatial plot (H5M missing)")
        return
    tag = "timeDaily_avg_activeTracers_temperature_3d_forward_remap"
    # Plot both surface (level 0) and a deep level (level 95, near bathymetry where unregularized splines blow up!)
    lon0, lat0, g0_surf = read_roms_surface_grid(reg0_h5, tag, level=0)
    _, _, g1_surf = read_roms_surface_grid(reg1_h5, tag, level=0)
    _, _, g0_deep = read_roms_surface_grid(reg0_h5, tag, level=95)
    _, _, g1_deep = read_roms_surface_grid(reg1_h5, tag, level=95)

    # Check which level has the worst blow-up in reg0
    with h5py.File(reg0_h5, "r") as h5:
        qgrp = h5["tstt/elements/Quad4"]
        mask = np.asarray(qgrp["tags/ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
        arr0 = np.asarray(qgrp["tags"][tag][:], dtype=np.float64)[mask]
    with h5py.File(reg1_h5, "r") as h5:
        arr1 = np.asarray(h5["tstt/elements/Quad4/tags"][tag][:], dtype=np.float64)[mask]
    diff_max_per_level = np.max(np.abs(arr0 - arr1), axis=0)
    worst_level = int(np.argmax(diff_max_per_level))
    print(f"BoB 35^3 reg0 vs reg1 max abs diff = {diff_max_per_level[worst_level]:.2f} C at ROMS level {worst_level}")
    _, _, g0_worst = read_roms_surface_grid(reg0_h5, tag, level=worst_level)
    _, _, g1_worst = read_roms_surface_grid(reg1_h5, tag, level=worst_level)

    vmin, vmax = np.nanpercentile(g1_worst, [1, 99])
    diff_map = np.abs(g0_worst - g1_worst)

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3), sharex=True, sharey=True, layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#EAEAEA")
    cmap.set_over("#D55E00")
    cmap.set_under("#CC79A7")

    im0 = axes[0].pcolormesh(lon0, lat0, g0_worst, vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
    axes[0].text(0.03, 0.96, f"Unregularized ($c_{{\\mathrm{{target}}}}=0$)\nROMS level {worst_level}",
                 transform=axes[0].transAxes, va="top", fontsize=7.5,
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
    im1 = axes[1].pcolormesh(lon0, lat0, g1_worst, vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
    axes[1].text(0.03, 0.96, f"Regularized ($c_{{\\mathrm{{target}}}}=1$)\nROMS level {worst_level}",
                 transform=axes[1].transAxes, va="top", fontsize=7.5,
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

    # Log10 absolute difference showing exact locations of coastal/bathymetric instability
    diff_cmap = plt.get_cmap("magma").copy()
    diff_cmap.set_bad("#EAEAEA")
    im2 = axes[2].pcolormesh(lon0, lat0, np.log10(np.maximum(diff_map, 1e-4)),
                             vmin=-3, vmax=3, cmap=diff_cmap, shading="flat")
    axes[2].text(0.03, 0.96, "$\\log_{10}|T_{\\mathrm{unreg}} - T_{\\mathrm{reg}}|$",
                 transform=axes[2].transAxes, va="top", fontsize=7.5,
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

    for ax in axes:
        ax.set_xlabel("Longitude ($^\\circ$E)")
        ax.grid(False)
    axes[0].set_ylabel("Latitude ($^\\circ$N)")
    cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.9, pad=0.03, extend="both")
    cbar1.set_label("Temperature ($^\\circ$C)")
    cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.9, pad=0.03)
    cbar2.set_label("$\\log_{10}|\\Delta T|$ ($^\\circ$C)")
    save(fig, FIG_DIR / "p1_bob_reg_on_vs_off_spatial")


def plot_mpas_vs_roms_smoothness():
    """Compare coarse MPAS Voronoi surface temperature against smooth MFA-remapped ROMS field
    on Bay of Bengal (full + zoomed coastal/front inset) and Gulf Stream."""
    bob_mpas_h5 = ROOT / "runs" / "p1-holdout-study" / "roundtrip-bob-fwd35x35x35-rev35x35x55" / "roundtrip_mpas.h5m"
    bob_roms_h5 = ROOT / "runs" / "p1-runtime-bench" / "bob-35x35x35" / "rep3" / "forward_remap.h5m"
    if bob_mpas_h5.is_file() and bob_roms_h5.is_file():
        lon_r, lat_r, g_roms = read_roms_surface_grid(
            bob_roms_h5, "timeDaily_avg_activeTracers_temperature_3d_forward_remap", level=0
        )
        # Load selected MPAS polygons and original surface temperature from roundtrip_mpas.h5m
        with h5py.File(bob_mpas_h5, "r") as h5:
            root = h5["tstt"]
            nodes_ds = root["nodes/coordinates"]
            nodes = np.asarray(nodes_ds, dtype=np.float64)
            node_start = int(nodes_ds.attrs["start_id"])
            pgrp = root["elements/Polygon7"]
            conn = np.asarray(pgrp["connectivity"][:], dtype=np.int64) - node_start
            temp_mpas = np.asarray(pgrp["tags/timeDaily_avg_activeTracers_temperature_3d"][:], dtype=np.float64)[:, 0]
        lon_m, lat_m = lon_lat_from_xyz(nodes)
        polys = []
        for row in conn:
            # compact duplicate trailing vertices in Polygon7
            uniq = []
            for idx in row:
                if not uniq or idx != uniq[-1]:
                    uniq.append(idx)
            if len(uniq) > 1 and uniq[-1] == uniq[0]:
                uniq.pop()
            polys.append(np.column_stack([lon_m[uniq], lat_m[uniq]]))

        # Zoom box in northern/central Bay of Bengal with strong temperature gradient + coastline
        z_lon = (85.0, 92.5)
        z_lat = (14.5, 20.5)
        vmin, vmax = 24.0, 27.9

        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharex=True, sharey=True, layout="constrained")
        cmap = plt.get_cmap("turbo").copy()
        cmap.set_bad("#EAEAEA")

        pc = PolyCollection(polys, array=temp_mpas, cmap=cmap, edgecolors="#333333", linewidths=0.25)
        pc.set_clim(vmin, vmax)
        axes[0].add_collection(pc)
        axes[0].set_xlim(z_lon)
        axes[0].set_ylim(z_lat)
        axes[0].text(0.03, 0.96, "Source MPAS-Ocean\n(Voronoi cells, level 0)",
                     transform=axes[0].transAxes, va="top", fontsize=8,
                     bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2))

        im = axes[1].pcolormesh(lon_r, lat_r, g_roms, vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
        axes[1].set_xlim(z_lon)
        axes[1].set_ylim(z_lat)
        axes[1].text(0.03, 0.96, "MFA-Remapped ROMS\n($35^3$, $p=2$, $c_{\\mathrm{target}}=1$)",
                     transform=axes[1].transAxes, va="top", fontsize=8,
                     bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2))

        for ax in axes:
            ax.set_xlabel("Longitude ($^\\circ$E)")
            ax.set_facecolor("#EAEAEA")
            ax.grid(False)
        axes[0].set_ylabel("Latitude ($^\\circ$N)")
        cbar = fig.colorbar(im, ax=axes[1], shrink=0.92, pad=0.03)
        cbar.set_label("Surface temperature ($^\\circ$C)")
        save(fig, FIG_DIR / "p1_bob_mpas_vs_roms_smoothness")
    else:
        print("Skipping BoB smoothness plot (missing H5M)")

    # Gulf Stream 40^3 surface temperature & salinity on fine ROMS grid (341k wet quads!)
    gs_roms_h5 = ROOT / "runs" / "p1-runtime-bench" / "gulfstream-40x40x40" / "rep3" / "forward_remap.h5m"
    if gs_roms_h5.is_file():
        lon_g, lat_g, t_g = read_roms_surface_grid(
            gs_roms_h5, "timeDaily_avg_activeTracers_temperature_3d_forward_remap", level=0
        )
        _, _, s_g = read_roms_surface_grid(
            gs_roms_h5, "timeDaily_avg_activeTracers_salinity_3d_forward_remap", level=0
        )
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharex=True, sharey=True)
        # Subsample every 2nd cell for crisp, lightweight vector/raster rendering of 341k quads
        sl = (slice(None, None, 2), slice(None, None, 2))
        sl_c = (slice(None, -1, 2), slice(None, -1, 2))
        im0 = axes[0].pcolormesh(lon_g[sl], lat_g[sl], t_g[:-1:2, :-1:2], cmap="turbo", shading="auto")
        im1 = axes[1].pcolormesh(lon_g[sl], lat_g[sl], s_g[:-1:2, :-1:2], cmap="viridis", shading="auto")
        axes[0].text(0.03, 0.96, "Gulf Stream ROMS surface T\n($40^3$, $p=2$, $c_{\\mathrm{target}}=1$)",
                     transform=axes[0].transAxes, va="top", fontsize=8,
                     bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2))
        axes[1].text(0.03, 0.96, "Gulf Stream ROMS surface S\n($40^3$, $p=2$, $c_{\\mathrm{target}}=1$)",
                     transform=axes[1].transAxes, va="top", fontsize=8,
                     bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2))
        for ax in axes:
            ax.set_xlabel("Longitude ($^\\circ$E)")
            ax.grid(False)
        axes[0].set_ylabel("Latitude ($^\\circ$N)")
        c0 = fig.colorbar(im0, ax=axes[0], shrink=0.9, pad=0.02)
        c0.set_label("Temperature ($^\\circ$C)")
        c1 = fig.colorbar(im1, ax=axes[1], shrink=0.9, pad=0.02)
        c1.set_label("Salinity (PSU)")
        fig.tight_layout()
        save(fig, FIG_DIR / "p1_gulfstream_surface_fields")
    else:
        print("Skipping Gulf Stream spatial plot (missing H5M)")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_degree_study()
    plot_reg_study()
    plot_holdout_comparison()
    plot_bob_reg_spatial()
    plot_mpas_vs_roms_smoothness()


if __name__ == "__main__":
    main()
