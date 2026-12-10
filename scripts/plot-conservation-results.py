#!/usr/bin/env python3
"""Analyze and plot soft-conservation sweep results, plus ROMS-side discrete inventory check."""

from __future__ import annotations

import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "conservation-study"
FIG_DIR = ROOT / "paper" / "figures"

DOM_COLORS = {
    "niskine": "#009E73",
    "bob25": "#0072B2",
    "bob35": "#56B4E9",
    "gulfstream": "#D55E00",
}
DOM_LABELS = {
    "niskine": "Niskine ($25{\\times}25{\\times}31$)",
    "bob25": "Bay of Bengal ($25^3$)",
    "bob35": "Bay of Bengal ($35^3$)",
    "gulfstream": "Gulf Stream ($40^3$)",
}
DOM_MARKERS = {"niskine": "^", "bob25": "o", "bob35": "D", "gulfstream": "s"}


def setup_style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.5,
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


def dom_key(row: dict) -> str:
    if row["domain"] == "bob":
        return "bob35" if row["nctrl"] == "35x35x35" else "bob25"
    return row["domain"]


def plot_weight_pareto(rows: list[dict]):
    # Filter full-fit, tiles=4 weight sweep
    sweep = [
        r for r in rows
        if int(r["tiles_per_axis"]) == 4 and float(r["holdout_fraction"]) == 0.0
    ]

    # Figure 1: Temperature & Salinity global + 4x4 tile conservation error vs weight
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True)
    for col_idx, var in enumerate(("temp", "sal")):
        var_label = "Temperature" if var == "temp" else "Salinity"
        unit = "$^\\circ$C" if var == "temp" else "PSU"
        ax_glob = axes[0, col_idx]
        ax_rmse = axes[1, col_idx]

        for dk in ("niskine", "bob25", "bob35", "gulfstream"):
            sub = sorted(
                [r for r in sweep if dom_key(r) == dk and r["variable"] == var],
                key=lambda r: float(r["weight"]),
            )
            if not sub:
                continue
            w0_rows = [r for r in sub if float(r["weight"]) == 0.0]
            if not w0_rows:
                continue
            base_rmse = float(w0_rows[0]["core_rmse"])
            xs = [1e-2 if float(r["weight"]) == 0.0 else float(r["weight"]) for r in sub]
            g_err = [max(float(r["global_abs_mean_err"]), 1e-12) for r in sub]
            t_err = [max(float(r["tile_vol_rms_mean_err"]), 1e-12) for r in sub]
            d_rmse_pct = [100.0 * (float(r["core_rmse"]) - base_rmse) / base_rmse for r in sub]

            ax_glob.plot(xs, g_err, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk],
                         label=f"{DOM_LABELS[dk]} (global)")
            ax_glob.plot(xs, t_err, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk],
                         ls="--", alpha=0.65)
            ax_rmse.plot(xs, d_rmse_pct, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk],
                         label=DOM_LABELS[dk])

        ax_glob.set_xscale("log")
        ax_glob.set_yscale("log")
        ax_glob.set_ylabel(f"{var_label} |mean error| ({unit})")
        ax_glob.text(0.03, 0.05, "Solid: global  |  Dashed: $4{\\times}4$ tile RMS",
                     transform=ax_glob.transAxes, fontsize=7.2, color="0.3")

        ax_rmse.set_xscale("log")
        ax_rmse.set_xticks([1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0])
        ax_rmse.set_xticklabels(["0\n(off)", "0.1", "1", "10", "100", "1000"])
        ax_rmse.set_xlabel("Conservation penalty weight ($w$)")
        ax_rmse.set_ylabel(f"{var_label} core RMSE change (%)")
        ax_rmse.axhline(0.0, color="0.5", ls=":", lw=0.9)

    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=7)
    axes[1, 1].legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, FIG_DIR / "cons_weight_tradeoff")


def plot_tiling_and_cost(rows: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.55))

    # Left: Encode time vs weight (tiles=4, full fit, temp row)
    ax0 = axes[0]
    sweep = [
        r for r in rows
        if int(r["tiles_per_axis"]) == 4 and float(r["holdout_fraction"]) == 0.0 and r["variable"] == "temp"
    ]
    for dk in ("niskine", "bob25", "bob35", "gulfstream"):
        sub = sorted([r for r in sweep if dom_key(r) == dk], key=lambda r: float(r["weight"]))
        if not sub:
            continue
        xs = [1e-2 if float(r["weight"]) == 0.0 else float(r["weight"]) for r in sub]
        ys = [float(r["encode_s"]) for r in sub]
        ax0.plot(xs, ys, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk], label=DOM_LABELS[dk])
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_ylim(1.05, 60.0)
    ax0.set_xticks([1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0])
    ax0.set_xticklabels(["0\n(off)", "0.1", "1", "10", "100", "1000"])
    ax0.set_xlabel("Conservation penalty weight ($w$, $4{\\times}4$ tiles)")
    ax0.set_ylabel("Forward encode time (s)")

    # Right: Tiling granularity at w=10 (tiles = 1, 2, 4, 8): global vs tile RMS temperature mean error
    ax1 = axes[1]
    tiling = [
        r for r in rows
        if float(r["weight"]) == 10.0 and float(r["holdout_fraction"]) == 0.0 and r["variable"] == "temp"
    ]
    for dk in ("niskine", "bob25", "gulfstream"):
        sub = sorted([r for r in tiling if dom_key(r) == dk], key=lambda r: int(r["tiles_per_axis"]))
        if not sub:
            continue
        ts = [int(r["tiles_per_axis"]) for r in sub]
        ge = [max(float(r["global_abs_mean_err"]), 1e-12) for r in sub]
        te = [max(float(r["tile_vol_rms_mean_err"]), 1e-12) for r in sub]
        ax1.plot(ts, ge, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk])
        ax1.plot(ts, te, marker=DOM_MARKERS[dk], color=DOM_COLORS[dk], ls="--", alpha=0.65)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(1.6e-5, 2.7e-4)
    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_xticklabels(["1×1\n(global)", "2×2", "4×4", "8×8"])
    ax1.set_xlabel("Conservation tile grid ($K{\\times}K$, $w=10$)")
    ax1.set_ylabel("Temperature |mean error| ($^\\circ$C)")
    ax1.text(0.03, 0.04, "Solid: global  |  Dashed: tile RMS",
             transform=ax1.transAxes, fontsize=7.5, color="0.3")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7.8, bbox_to_anchor=(0.51, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save(fig, FIG_DIR / "cons_tiling_and_cost")


def check_roms_discrete_inventory():
    """Verify discrete ROMS volume-weighted tracer mean change on BoB 35^3 (w=0 vs w=100)."""
    h5_w0 = RUN_DIR / "bob-35x35x35-w0p0-t4-h0" / "forward_remap.h5m"
    h5_w100 = RUN_DIR / "bob-35x35x35-w100p0-t4-h0" / "forward_remap.h5m"
    cons_w0 = RUN_DIR / "bob-35x35x35-w0p0-t4-h0" / "conservation_metrics.csv"
    cons_w100 = RUN_DIR / "bob-35x35x35-w100p0-t4-h0" / "conservation_metrics.csv"
    if not (h5_w0.is_file() and h5_w100.is_file()):
        print("Skipping ROMS discrete inventory check (H5M files missing)")
        return

    EARTH_RADIUS = 6_371_220.0

    def compute_roms_means(h5_path: Path):
        with h5py.File(h5_path, "r") as h5:
            root = h5["tstt"]
            nodes_ds = root["nodes/coordinates"]
            nodes = np.asarray(nodes_ds[:], dtype=np.float64) * EARTH_RADIUS
            node_start = int(nodes_ds.attrs["start_id"])
            qgrp = root["elements/Quad4"]
            conn = np.asarray(qgrp["connectivity"][:], dtype=np.int64) - node_start
            mask = np.asarray(qgrp["tags/ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
            locs = np.asarray(qgrp["tags/ROMS3DLocations"][:], dtype=np.float64)[mask]  # (Nwet, 100) depth positive downward
            ssh = np.asarray(qgrp["tags/SSH"][:], dtype=np.float64).reshape(-1)[mask]
            bathy = np.asarray(qgrp["tags/bathymetry"][:], dtype=np.float64).reshape(-1)[mask]
            temp = np.asarray(qgrp["tags/timeDaily_avg_activeTracers_temperature_3d_forward_remap"][:], dtype=np.float64)[mask]
            sal = np.asarray(qgrp["tags/timeDaily_avg_activeTracers_salinity_3d_forward_remap"][:], dtype=np.float64)[mask]

        # Quad areas on sphere via two triangles (0,1,2) + (0,2,3)
        qverts = nodes[conn[mask]]  # (Nwet, 4, 3)
        a1 = 0.5 * np.linalg.norm(np.cross(qverts[:, 1] - qverts[:, 0], qverts[:, 2] - qverts[:, 0]), axis=1)
        a2 = 0.5 * np.linalg.norm(np.cross(qverts[:, 2] - qverts[:, 0], qverts[:, 3] - qverts[:, 0]), axis=1)
        areas = a1 + a2  # m^2

        # Vertical layer thicknesses from midpoints between sorted depths bounded by -ssh (top) and bathy (bottom)
        z = np.sort(locs, axis=1)  # ascending depth
        # Check orientation of locs (surface first -> ascending)
        edges = np.empty((z.shape[0], z.shape[1] + 1), dtype=np.float64)
        edges[:, 0] = np.minimum(-ssh, z[:, 0])
        edges[:, -1] = np.maximum(bathy, z[:, -1])
        edges[:, 1:-1] = 0.5 * (z[:, :-1] + z[:, 1:])
        dz = np.maximum(edges[:, 1:] - edges[:, :-1], 0.0)
        # Reorder temp/sal if locs wasn't ascending
        order = np.argsort(locs, axis=1)
        t_sorted = np.take_along_axis(temp, order, axis=1)
        s_sorted = np.take_along_axis(sal, order, axis=1)

        vols = areas[:, None] * dz
        tot_vol = vols.sum()
        return {
            "roms_wet_volume": tot_vol,
            "temp_mean": (vols * t_sorted).sum() / tot_vol,
            "sal_mean": (vols * s_sorted).sum() / tot_vol,
        }

    r0 = compute_roms_means(h5_w0)
    r100 = compute_roms_means(h5_w100)

    def read_global_cons(path: Path):
        out = {}
        for r in read_csv(path):
            if r["patch"] == "global":
                v = "temp" if "temperature" in r["field"] else "sal"
                out[v] = {
                    "mesh_mean": float(r["mesh_integral"]) / float(r["wet_volume"]),
                    "mfa_mean": float(r["mfa_integral"]) / float(r["wet_volume"]),
                    "mean_error": float(r["mean_error"]),
                    "wet_volume": float(r["wet_volume"]),
                }
        return out

    c0 = read_global_cons(cons_w0)
    c100 = read_global_cons(cons_w100)

    print("\n=== BoB 35^3 ROMS-Side Discrete Volume-Weighted Mean Check ===")
    print(f"MPAS core wet volume: {c0['temp']['wet_volume']:.4e} m^3 | ROMS wet volume: {r0['roms_wet_volume']:.4e} m^3")
    out_rows = []
    for var in ("temp", "sal"):
        d_mfa = c100[var]["mfa_mean"] - c0[var]["mfa_mean"]
        d_roms = r100[f"{var}_mean"] - r0[f"{var}_mean"]
        print(
            f"{var:4s}: MPAS_mean={c0[var]['mesh_mean']:.6f} | "
            f"MFA_err(w=0)={c0[var]['mean_error']:+.6e} -> MFA_err(w=100)={c100[var]['mean_error']:+.6e} | "
            f"dMFA={d_mfa:+.6e} vs dROMS={d_roms:+.6e} (ROMS w=0: {r0[f'{var}_mean']:.6f}, w=100: {r100[f'{var}_mean']:.6f})"
        )
        out_rows.append({
            "variable": var,
            "mpas_wet_volume": c0[var]["wet_volume"],
            "roms_wet_volume": r0["roms_wet_volume"],
            "mpas_mean": c0[var]["mesh_mean"],
            "mfa_mean_w0": c0[var]["mfa_mean"],
            "mfa_mean_w100": c100[var]["mfa_mean"],
            "mfa_err_w0": c0[var]["mean_error"],
            "mfa_err_w100": c100[var]["mean_error"],
            "roms_mean_w0": r0[f"{var}_mean"],
            "roms_mean_w100": r100[f"{var}_mean"],
            "delta_mfa_w100_minus_w0": d_mfa,
            "delta_roms_w100_minus_w0": d_roms,
        })
    out_csv = RUN_DIR / "roms_inventory_check.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {out_csv}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    summary_csv = RUN_DIR / "conservation_study_summary.csv"
    if not summary_csv.is_file():
        raise SystemExit(f"Missing {summary_csv}")
    rows = read_csv(summary_csv)
    plot_weight_pareto(rows)
    plot_tiling_and_cost(rows)
    check_roms_discrete_inventory()


if __name__ == "__main__":
    main()
