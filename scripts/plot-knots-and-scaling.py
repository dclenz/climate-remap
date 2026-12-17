#!/usr/bin/env python3
"""Analyze and plot adaptive vs. uniform vertical knots and TBB thread strong-scaling results."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VK_DIR = ROOT / "runs" / "vertical-knots-study"
TS_DIR = ROOT / "runs" / "thread-scaling"
FIG_DIR = ROOT / "paper" / "figures"

EARTH_RADIUS = 6_371_220.0

COLORS = {
    "adaptive": "#0072B2",
    "uniform": "#D55E00",
    "niskine": "#009E73",
    "bob": "#0072B2",
    "gulfstream": "#D55E00",
}


def setup_style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.8,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.8,
    })


def save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.name}.pdf/.png")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def parse_vec(text: str, pattern: str) -> np.ndarray:
    m = re.search(pattern, text)
    if not m:
        return np.array([], dtype=np.float64)
    vals = [float(x) for x in m.group(1).strip().split()]
    return np.array(vals, dtype=np.float64)


def get_domain_depth_bounds(roms_path: Path, mpas_log: str) -> tuple[float, float, np.ndarray]:
    """Extract min_z, max_z (negative downward) and mean level depths (positive downward) from log & ROMS."""
    level_params = parse_vec(mpas_log, r"MPAS mean vertical level parameters:\s*\{([^}]+)\}")
    # Infer minHeight / maxHeight from ROMS bathymetry & SSH or MPAS: actually level_params = (h - minH)/(maxH - minH)
    # Use ROMS bathy max and SSH max as very close physical bounds, or compute exact MPAS core min/max height.
    with h5py.File(roms_path, "r") as h5:
        g = h5["tstt/elements/Quad4/tags"]
        mask = np.asarray(g["ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
        bname = "bathymetry" if "bathymetry" in g else "Bathymetry"
        bathy = np.asarray(g[bname][:], dtype=np.float64).reshape(-1)[mask]
        ssh = np.asarray(g["SSH"][:], dtype=np.float64).reshape(-1)[mask]
    min_h = -float(bathy.max())
    max_h = float(ssh.max())
    # Note: MPAS level_params are sorted ascending from deepest (0) to shallowest (1)
    # Map param u in [0,1] -> depth positive downward: depth = -(min_h + u * (max_h - min_h))
    return min_h, max_h, level_params


def compute_mpas_level_depths_and_profile(
    mpas_path: Path,
    roms_adaptive_h5: Path,
    roms_uniform_h5: Path,
    target_lon_lat: tuple[float, float],
):
    """Find the MPAS core column nearest target_lon_lat and its nearest wet ROMS column."""
    with h5py.File(roms_adaptive_h5, "r") as h5:
        root = h5["tstt"]
        nds = root["nodes/coordinates"]
        rnodes = np.asarray(nds[:], dtype=np.float64) * EARTH_RADIUS
        rstart = int(nds.attrs["start_id"])
        qgrp = root["elements/Quad4"]
        rconn = np.asarray(qgrp["connectivity"][:], dtype=np.int64) - rstart
        rmask = np.asarray(qgrp["tags/ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
        rcenters = rnodes[rconn[rmask]].mean(axis=1)
        rlocs = np.asarray(qgrp["tags/ROMS3DLocations"][:], dtype=np.float64)[rmask]
        rt_adapt = np.asarray(
            qgrp["tags/timeDaily_avg_activeTracers_temperature_3d_forward_remap"][:],
            dtype=np.float64,
        )[rmask]
        rs_adapt = np.asarray(
            qgrp["tags/timeDaily_avg_activeTracers_salinity_3d_forward_remap"][:],
            dtype=np.float64,
        )[rmask]

    with h5py.File(roms_uniform_h5, "r") as h5:
        qgrp = h5["tstt/elements/Quad4"]
        rt_unif = np.asarray(
            qgrp["tags/timeDaily_avg_activeTracers_temperature_3d_forward_remap"][:],
            dtype=np.float64,
        )[rmask]
        rs_unif = np.asarray(
            qgrp["tags/timeDaily_avg_activeTracers_salinity_3d_forward_remap"][:],
            dtype=np.float64,
        )[rmask]

    # Convert target lon/lat to 3D point on sphere
    lon_r, lat_r = math.radians(target_lon_lat[0]), math.radians(target_lon_lat[1])
    target_xyz = EARTH_RADIUS * np.array([
        math.cos(lat_r) * math.cos(lon_r),
        math.cos(lat_r) * math.sin(lon_r),
        math.sin(lat_r),
    ])

    # Find nearest MPAS cell to target_xyz
    with h5py.File(mpas_path, "r") as h5:
        root = h5["tstt"]
        nds = root["nodes/coordinates"]
        mnodes = np.asarray(nds[:], dtype=np.float64)
        mstart = int(nds.attrs["start_id"])
        pgrp = root["elements/Polygon7"]
        mconn_ds = pgrp["connectivity"]
        # Scan in chunks to find closest polygon centroid
        best_idx = -1
        best_d2 = 1e30
        best_xyz = None
        chunk = 100_000
        for b in range(0, len(mconn_ds), chunk):
            rows = np.asarray(mconn_ds[b : b + chunk], dtype=np.int64) - mstart
            c = mnodes[rows].mean(axis=1)
            d2 = np.sum((c - target_xyz[None, :]) ** 2, axis=1)
            j = int(np.argmin(d2))
            if d2[j] < best_d2:
                best_d2 = float(d2[j])
                best_idx = b + j
                best_xyz = c[j]

        max_lvl = int(pgrp["tags/maxLevelCell"][best_idx])
        ssh = float(pgrp["tags/timeDaily_avg_ssh"][best_idx])
        thick = np.asarray(pgrp["tags/timeDaily_avg_layerThickness_3d"][best_idx], dtype=np.float64)[:max_lvl]
        mtemp = np.asarray(pgrp["tags/timeDaily_avg_activeTracers_temperature_3d"][best_idx], dtype=np.float64)[:max_lvl]
        msal = np.asarray(pgrp["tags/timeDaily_avg_activeTracers_salinity_3d"][best_idx], dtype=np.float64)[:max_lvl]

    # Compute exact MPAS layer center depths (positive downward)
    cum = np.cumsum(thick)
    tops = np.concatenate(([ssh], -cum[:-1]))
    bots = -cum
    mdepth = -0.5 * (tops + bots)

    # Find ROMS wet column nearest to this exact MPAS cell centroid
    rd2 = np.sum((rcenters - best_xyz[None, :]) ** 2, axis=1)
    ridx = int(np.argmin(rd2))
    dist_km = math.sqrt(float(rd2[ridx])) / 1000.0

    # Sort ROMS levels ascending in depth
    order = np.argsort(rlocs[ridx])
    rdepth = rlocs[ridx][order]
    return {
        "dist_km": dist_km,
        "mpas_depth": mdepth,
        "mpas_temp": mtemp,
        "mpas_sal": msal,
        "roms_depth": rdepth,
        "roms_temp_adapt": rt_adapt[ridx][order],
        "roms_temp_unif": rt_unif[ridx][order],
        "roms_sal_adapt": rs_adapt[ridx][order],
        "roms_sal_unif": rs_unif[ridx][order],
    }


def plot_vertical_knots_error_vs_depth():
    level_rows = read_csv(VK_DIR / "vertical_knots_by_level.csv")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.65))

    # Helper to get depth-ordered MPAS level depths for each domain from its adaptive run.log
    def domain_depths_and_knots(domain: str, nctrl: str, roms_path: Path):
        alog = (VK_DIR / f"{domain}-{nctrl}-adaptive-h0" / "run.log").read_text()
        ulog = (VK_DIR / f"{domain}-{nctrl}-uniform-h0" / "run.log").read_text()
        min_h, max_h, lvl_u = get_domain_depth_bounds(roms_path, alog)
        # Note: lvl_u is sorted ascending (deepest=0 -> shallowest=1), whereas MPAS level 0 is surface (shallowest)!
        # So reverse lvl_u to index by MPAS level 0 (surface) -> maxLevel-1 (deepest)
        lvl_depths = -(min_h + lvl_u[::-1] * (max_h - min_h))
        ak = parse_vec(alog, r"Adaptive vertical interior knots:\s*\{([^}]+)\}")
        uk_all = parse_vec(ulog, r"Using uniform vertical knots \(\d+ entries\):\s*\{([^}]+)\}")
        # Strip clamped end knots (p+1 = 3 at each end)
        uk = uk_all[3:-3]
        ak_depths = -(min_h + ak * (max_h - min_h))
        uk_depths = -(min_h + uk * (max_h - min_h))
        return lvl_depths, ak_depths, uk_depths

    specs = [
        ("bob", "35x35x35", ROOT / "data" / "roms_3d_projected_BoB.h5m", "temp", "Bay of Bengal ($35^3$)\nTemperature RMSE ($^\\circ$C)"),
        ("bob", "35x35x35", ROOT / "data" / "roms_3d_projected_BoB.h5m", "sal", "Bay of Bengal ($35^3$)\nSalinity RMSE (PSU)"),
        ("gulfstream", "40x40x40", ROOT / "data" / "roms_3d_projected_GulfStream.h5m", "temp", "Gulf Stream ($40^3$)\nTemperature RMSE ($^\\circ$C)"),
    ]

    for idx, (dom, nctrl, rpath, var, xlabel) in enumerate(specs):
        ax = axes[idx]
        lvl_depths, ak_depths, uk_depths = domain_depths_and_knots(dom, nctrl, rpath)

        for mode, ls, lbl in (("adaptive", "-", "Adaptive vertical knots"), ("uniform", "--", "Uniform vertical knots")):
            sub = [
                r for r in level_rows
                if r["domain"] == dom and r["nctrl"] == nctrl
                and r["knot_mode"] == mode and float(r["holdout_fraction"]) == 0.0
                and r["variable"] == var
            ]
            sub.sort(key=lambda r: int(r["level"]))
            lvls = [int(r["level"]) for r in sub if int(r["level"]) < len(lvl_depths)]
            ds = [lvl_depths[l] for l in lvls]
            errs = [max(float(r["rmse"]), 1e-6) for r in sub if int(r["level"]) < len(lvl_depths)]
            ax.plot(errs, ds, color=COLORS[mode], ls=ls, label=lbl)

        ax.set_xscale("log")
        ax.set_ylim(min(lvl_depths[-1] * 1.03, 3800.0 if dom == "bob" else 5300.0), -80.0)
        ax.set_xlabel(xlabel)
        if idx == 0:
            ax.set_ylabel("Depth (m)")

        # Draw subtle interior knot depth rug ticks on left (adaptive) and right (uniform) inside axes
        xlim = ax.get_xlim()
        ax.scatter(
            np.full_like(ak_depths, xlim[0] * 1.12),
            ak_depths,
            marker="_",
            s=30,
            linewidths=1.1,
            color=COLORS["adaptive"],
            alpha=0.85,
            clip_on=False,
        )
        ax.scatter(
            np.full_like(uk_depths, xlim[1] * 0.89),
            uk_depths,
            marker="_",
            s=30,
            linewidths=1.1,
            color=COLORS["uniform"],
            alpha=0.85,
            clip_on=False,
        )
        if idx == 0:
            ax.text(0.38, 0.05, "Left ticks: adaptive knots\nRight ticks: uniform knots",
                    transform=ax.transAxes, fontsize=7.0, color="0.3",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.85", pad=2.0))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.52, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save(fig, FIG_DIR / "p1_vertical_knots_error_vs_depth")


def plot_vertical_profile_illustration():
    """Illustrate upper-ocean vertical fidelity on a representative Bay of Bengal column (0-300 m)."""
    mpas_path = ROOT / "data" / "mpas_grid_tstep0.h5m"
    bob_a = VK_DIR / "bob-35x35x35-adaptive-h0" / "forward_remap.h5m"
    bob_u = VK_DIR / "bob-35x35x35-uniform-h0" / "forward_remap.h5m"
    if not (bob_a.is_file() and bob_u.is_file()):
        print("Skipping vertical profile illustration (missing BoB H5M)")
        return

    # Northern open-basin Bay of Bengal column (strong mixed layer, thermocline, and freshwater halocline)
    prof = compute_mpas_level_depths_and_profile(mpas_path, bob_a, bob_u, target_lon_lat=(89.5, 19.5))
    print(f"Selected BoB column (MPAS-ROMS centroid separation = {prof['dist_km']:.2f} km, "
          f"max_depth={prof['mpas_depth'][-1]:.0f} m)")

    alog = (VK_DIR / "bob-35x35x35-adaptive-h0" / "run.log").read_text()
    ulog = (VK_DIR / "bob-35x35x35-uniform-h0" / "run.log").read_text()
    min_h, max_h, _ = get_domain_depth_bounds(ROOT / "data" / "roms_3d_projected_BoB.h5m", alog)
    ak = parse_vec(alog, r"Adaptive vertical interior knots:\s*\{([^}]+)\}")
    uk = parse_vec(ulog, r"Using uniform vertical knots \(\d+ entries\):\s*\{([^}]+)\}")[3:-3]
    ak_depths = -(min_h + ak * (max_h - min_h))
    uk_depths = -(min_h + uk * (max_h - min_h))

    zmax = 320.0
    m_sel = prof["mpas_depth"] <= zmax
    r_sel = prof["roms_depth"] <= zmax
    ak_sel = ak_depths[ak_depths <= zmax]
    uk_sel = uk_depths[uk_depths <= zmax]
    print(f"Interior knots in top {zmax:.0f} m: adaptive={len(ak_sel)} vs uniform={len(uk_sel)}")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.65), sharey=True)

    # Panel 0: Temperature
    ax = axes[0]
    ax.plot(prof["roms_temp_adapt"][r_sel], prof["roms_depth"][r_sel],
            color=COLORS["adaptive"], lw=1.9, label="Adaptive knots (ROMS decoded)", zorder=3)
    ax.plot(prof["roms_temp_unif"][r_sel], prof["roms_depth"][r_sel],
            color=COLORS["uniform"], ls="--", lw=1.7, label="Uniform knots (ROMS decoded)", zorder=3)
    ax.scatter(prof["mpas_temp"][m_sel], prof["mpas_depth"][m_sel],
               color="0.15", s=16, zorder=4, label="MPAS-Ocean layer centers")
    ax.set_xlabel("Temperature ($^\\circ$C)")
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(zmax, -10.0)

    # Panel 1: Salinity
    ax1 = axes[1]
    ax1.plot(prof["roms_sal_adapt"][r_sel], prof["roms_depth"][r_sel],
             color=COLORS["adaptive"], lw=1.9, zorder=3)
    ax1.plot(prof["roms_sal_unif"][r_sel], prof["roms_depth"][r_sel],
             color=COLORS["uniform"], ls="--", lw=1.7, zorder=3)
    ax1.scatter(prof["mpas_sal"][m_sel], prof["mpas_depth"][m_sel],
                color="0.15", s=16, zorder=4)
    ax1.set_xlabel("Salinity (PSU)")

    # Show knot depths inside the upper 320 m as tick marks on left (adaptive) and right (uniform)
    for a in axes:
        xl = a.get_xlim()
        span = xl[1] - xl[0]
        a.set_xlim(xl[0] - 0.04 * span, xl[1] + 0.04 * span)
        xl = a.get_xlim()
        span = xl[1] - xl[0]
        a.scatter(np.full_like(ak_sel, xl[0] + 0.022 * span), ak_sel,
                  marker="_", s=50, linewidths=1.3, color=COLORS["adaptive"], alpha=0.9)
        a.scatter(np.full_like(uk_sel, xl[1] - 0.022 * span), uk_sel,
                  marker="_", s=60, linewidths=1.7, color=COLORS["uniform"], alpha=0.95)

    axes[0].text(
        0.46, 0.06,
        f"Top {zmax:.0f} m interior knots:\nAdaptive: {len(ak_sel)} (left ticks)\nUniform: {len(uk_sel)} (right ticks)",
        transform=axes[0].transAxes, fontsize=7.3, color="0.25",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="0.85", pad=2.5),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.51, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save(fig, FIG_DIR / "p1_vertical_knots_profile_illustration")


def plot_thread_scaling():
    summary_csv = TS_DIR / "thread_scaling_summary.csv"
    if not summary_csv.is_file():
        print(f"Skipping thread scaling plot ({summary_csv} missing)")
        return
    rows = read_csv(summary_csv)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), sharex=True, sharey=True)
    dom_meta = [
        ("niskine", "Niskine ($25{\\times}25{\\times}31$, 2.19M pts)", "^", COLORS["niskine"]),
        ("bob", "Bay of Bengal ($35^3$, 6.89M pts)", "o", COLORS["bob"]),
        ("gulfstream", "Gulf Stream ($40^3$, 34.13M pts)", "s", COLORS["gulfstream"]),
    ]

    threads_all = sorted({int(r["threads"]) for r in rows})
    for ax in axes:
        ax.plot([1, 8.5], [1, 8.5], color="0.65", ls=":", lw=1.2, label="Ideal linear")

    for dom, label, marker, color in dom_meta:
        sub = sorted([r for r in rows if r["domain"] == dom], key=lambda r: int(r["threads"]))
        ts = [int(r["threads"]) for r in sub]
        enc_sp = [float(r["encode_speedup"]) for r in sub]
        dec_sp = [float(r["decode_speedup"]) for r in sub]
        axes[0].plot(ts, enc_sp, marker=marker, color=color, label=label)
        axes[1].plot(ts, dec_sp, marker=marker, color=color, label=label)

    axes[0].set_xlabel("TBB threads ($N_{\\mathrm{threads}}$)")
    axes[0].set_ylabel("Strong-scaling speedup ($T_1 / T_N$)")
    axes[0].set_xticks(threads_all)
    axes[0].set_ylim(0.5, 8.5)
    axes[0].set_title("Forward encode", fontsize=9.5, pad=4)
    axes[0].text(0.32, 0.16, "1.02–1.06× across 1–18 threads\n(Eigen CG solve runs serially under TBB)",
                 transform=axes[0].transAxes, fontsize=7.3, color="0.3",
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.85", pad=2.5))

    axes[1].set_xlabel("TBB threads ($N_{\\mathrm{threads}}$)")
    axes[1].set_xticks(threads_all)
    axes[1].set_title("Fast target decode", fontsize=9.5, pad=4)
    axes[1].text(0.54, 0.04, "18-thread peak:\nNiskine 208 M vals/s\nBoB 166 M vals/s\nGulf Str. 154 M vals/s",
                 transform=axes[1].transAxes, fontsize=7.2, color="0.3",
                 bbox=dict(facecolor="white", alpha=0.88, edgecolor="0.85", pad=2.5))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=7.8, bbox_to_anchor=(0.52, 1.08))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    save(fig, FIG_DIR / "p1_thread_scaling")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_vertical_knots_error_vs_depth()
    plot_vertical_profile_illustration()
    plot_thread_scaling()


if __name__ == "__main__":
    main()
