#!/usr/bin/env python3
"""Visualize the sharp horizontal ocean structures in Bay of Bengal (salinity)
and Gulf Stream (temperature) that limit uniform-horizontal-knot MFA accuracy.

Produces paper/figures/supp_horizontal_structures.{pdf,png}:
  Row 1: Bay of Bengal 35^3 (Level 5, ~13.5 m) Salinity
  Row 2: Gulf Stream 40^3 (Level 5, ~13.4 m) Temperature
  Cols:  (Left) MPAS-Ocean true field on exact Voronoi cells
         (Mid)  MFA residual (MFA - MPAS) with horizontal knot grid overlaid
         (Right) 1D transect across sharpest front with knot boundaries marked
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MPAS_H5M = ROOT / "data" / "mpas_grid_tstep0.h5m"
VIZ_DIR = ROOT / "runs" / "horizontal-structure-viz"
FIG_DIR = ROOT / "paper" / "figures"

DARK = "#223038"
TEAL = "#009E73"
BLUE = "#0072B2"
VERMILION = "#D55E00"


def setup_style():
    plt.rcParams.update({
        "font.size": 8.6,
        "axes.labelsize": 8.6,
        "axes.titlesize": 9.2,
        "legend.fontsize": 7.6,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.edgecolor": DARK,
        "grid.alpha": 0.28,
    })


def compact_polygon(row: np.ndarray) -> np.ndarray:
    out = []
    for v in row:
        iv = int(v)
        if not out or iv != out[-1]:
            out.append(iv)
    if len(out) > 1 and out[-1] == out[0]:
        out.pop()
    return np.asarray(out, dtype=np.int64)


def load_slice_csv(path: Path, var_idx: int) -> dict[str, np.ndarray]:
    cols = {k: [] for k in ("lon", "lat", "u1", "u2", "depth_m", "true", "mfa", "err")}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            cols["lon"].append(float(r["lon"]))
            cols["lat"].append(float(r["lat"]))
            cols["u1"].append(float(r["u1"]))
            cols["u2"].append(float(r["u2"]))
            cols["depth_m"].append(float(r["depth_m"]))
            cols["true"].append(float(r[f"true_{var_idx}"]))
            cols["mfa"].append(float(r[f"mfa_{var_idx}"]))
            cols["err"].append(float(r[f"err_{var_idx}"]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def load_mpas_polygons_for_slice(
    lon: np.ndarray, lat: np.ndarray
) -> list[np.ndarray]:
    """Match each slice cell (lon, lat) to its exact MPAS Voronoi polygon in lon/lat."""
    lon_min, lon_max = float(lon.min()) - 0.5, float(lon.max()) + 0.5
    lat_min, lat_max = float(lat.min()) - 0.5, float(lat.max()) + 0.5

    with h5py.File(MPAS_H5M, "r") as h5:
        root = h5["tstt"]
        nodes_ds = root["nodes/coordinates"]
        nodes = np.asarray(nodes_ds[:], dtype=np.float64)
        node_start = int(nodes_ds.attrs["start_id"])
        radii = np.linalg.norm(nodes, axis=1)
        node_lon = np.degrees(np.arctan2(nodes[:, 1], nodes[:, 0]))
        node_lat = np.degrees(np.arcsin(np.clip(nodes[:, 2] / radii, -1.0, 1.0)))

        conn_ds = root["elements/Polygon7/connectivity"]
        total = len(conn_ds)
        cand_rows = []
        cand_clon = []
        cand_clat = []
        chunk = 100_000
        for begin in range(0, total, chunk):
            rows = np.asarray(conn_ds[begin : begin + chunk], dtype=np.int64) - node_start
            # Quick bbox test using first vertex
            v0_lon = node_lon[rows[:, 0]]
            v0_lat = node_lat[rows[:, 0]]
            keep = (
                (v0_lon >= lon_min) & (v0_lon <= lon_max)
                & (v0_lat >= lat_min) & (v0_lat <= lat_max)
            )
            if not np.any(keep):
                continue
            sub = rows[keep]
            # Exact centroid matching MOAB get_coords (average of 7 connectivity slots)
            cxyz = nodes[sub].mean(axis=1)
            cr = np.linalg.norm(cxyz, axis=1)
            clon = np.degrees(np.arctan2(cxyz[:, 1], cxyz[:, 0]))
            clat = np.degrees(np.arcsin(np.clip(cxyz[:, 2] / cr, -1.0, 1.0)))
            cand_rows.append(sub)
            cand_clon.append(clon)
            cand_clat.append(clat)

    all_rows = np.vstack(cand_rows)
    all_clon = np.concatenate(cand_clon)
    all_clat = np.concatenate(cand_clat)

    # Fast grid-binned nearest neighbor match (exact to ~1e-6 deg)
    # Build simple 2D spatial hash at 0.25 deg resolution
    cell_deg = 0.25
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(all_clon)):
        bx = int(math.floor(all_clon[idx] / cell_deg))
        by = int(math.floor(all_clat[idx] / cell_deg))
        buckets.setdefault((bx, by), []).append(idx)

    polys = []
    max_dist = 0.0
    for i in range(len(lon)):
        bx = int(math.floor(lon[i] / cell_deg))
        by = int(math.floor(lat[i] / cell_deg))
        best_j = -1
        best_d2 = 1e30
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((bx + dx, by + dy), ()):
                    d2 = (all_clon[j] - lon[i]) ** 2 + (all_clat[j] - lat[i]) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_j = j
        max_dist = max(max_dist, math.sqrt(best_d2))
        vid = compact_polygon(all_rows[best_j])
        polys.append(np.column_stack((node_lon[vid], node_lat[vid])))

    print(f"Matched {len(polys)} polygons (max centroid diff = {max_dist:.2e} deg)")
    return polys


def fit_u_to_lonlat(u1: np.ndarray, u2: np.ndarray, lon: np.ndarray, lat: np.ndarray):
    """Fit smooth quadratic map (u1, u2) -> (lon, lat) for plotting MFA knot lines."""
    X = np.column_stack([np.ones_like(u1), u1, u2, u1 * u1, u1 * u2, u2 * u2])
    c_lon, *_ = np.linalg.lstsq(X, lon, rcond=None)
    c_lat, *_ = np.linalg.lstsq(X, lat, rcond=None)

    def eval_map(uu1: np.ndarray, uu2: np.ndarray):
        XX = np.column_stack([np.ones_like(uu1), uu1, uu2, uu1 * uu1, uu1 * uu2, uu2 * uu2])
        return XX @ c_lon, XX @ c_lat

    return eval_map


def draw_knot_grid(ax, eval_map, nctrl: int, degree: int = 2):
    """Overlay uniform interior horizontal knot lines of the MFA spline."""
    n_int = nctrl - degree - 1
    knots = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    ts = np.linspace(0.0, 1.0, 80)
    for k in knots:
        lo1, la1 = eval_map(np.full_like(ts, k), ts)
        ax.plot(lo1, la1, color="#2C3E50", lw=0.35, alpha=0.22, zorder=3)
        lo2, la2 = eval_map(ts, np.full_like(ts, k))
        ax.plot(lo2, la2, color="#2C3E50", lw=0.35, alpha=0.22, zorder=3)


def extract_line_transect(
    data: dict[str, np.ndarray],
    lon0: float,
    lat_min: float,
    lat_max: float,
    nctrl: int,
    degree: int = 2,
    n_samples: int = 160,
):
    """Walk monotonically along the meridional line lon=lon0 from lat_min to lat_max,
    selecting the single nearest MPAS cell at each sample point (no cross-track zig-zag)."""
    lat_grid = np.linspace(lat_min, lat_max, n_samples)
    cos_lat = math.cos(math.radians(0.5 * (lat_min + lat_max)))
    chosen = []
    seen = set()
    for lt in lat_grid:
        d2 = ((data["lon"] - lon0) * cos_lat) ** 2 + (data["lat"] - lt) ** 2
        idx = int(np.argmin(d2))
        if idx not in seen and d2[idx] <= 0.20 ** 2:
            seen.add(idx)
            chosen.append(idx)
    chosen = np.asarray(chosen, dtype=np.int64)
    # Sort monotonically by latitude
    order = np.argsort(data["lat"][chosen])
    idx_sorted = chosen[order]
    sub = {k: v[idx_sorted] for k, v in data.items()}

    # Compute horizontal knot crossings along the transect (using both u1 and u2, picking the axis
    # that spans more range along this N-S transect)
    n_int = nctrl - degree - 1
    knots = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    u_axis = sub["u1"] if np.ptp(sub["u1"]) >= np.ptp(sub["u2"]) else sub["u2"]
    u_ord = np.argsort(u_axis)
    k_in = knots[(knots >= u_axis.min()) & (knots <= u_axis.max())]
    k_lats = np.interp(k_in, u_axis[u_ord], sub["lat"][u_ord])
    return sub, k_lats


def main():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "name": "Bay of Bengal $35^3$",
            "csv": VIZ_DIR / "bob-35x35x35-lv5" / "source_level_5_slice.csv",
            "var_idx": 1,
            "var_name": "Salinity",
            "unit": "PSU",
            "nctrl": 35,
            "cmap_field": "YlGnBu_r",
            "vmin_field": 30.0,
            "vmax_field": 34.2,
            "vlim_err": 0.14,
            "transect_lon": 86.25,
            "transect_lat": (16.5, 20.5),
            "strip_hw": 0.13,
            "tlabel": ("A", "A'"),
            "tags": ("a", "b", "c"),
            "knot_km": "~46 km / knot span (~4 MPAS cells)",
        },
        {
            "name": "Gulf Stream $40^3$",
            "csv": VIZ_DIR / "gulfstream-40x40x40-lv5" / "source_level_5_slice.csv",
            "var_idx": 0,
            "var_name": "Temperature",
            "unit": "$^\\circ$C",
            "nctrl": 40,
            "cmap_field": "turbo",
            "vmin_field": 6.0,
            "vmax_field": 24.5,
            "vlim_err": 1.8,
            "transect_lon": -69.05,
            "transect_lat": (35.5, 41.2),
            "strip_hw": 0.11,
            "tlabel": ("B", "B'"),
            "tags": ("d", "e", "f"),
            "knot_km": "~38 km / knot span (~3.5 MPAS cells)",
        },
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(11.5, 7.1),
        gridspec_kw={"width_ratios": [1.08, 1.08, 1.0]},
    )

    for row_idx, cfg in enumerate(configs):
        data = load_slice_csv(cfg["csv"], cfg["var_idx"])
        polys = load_mpas_polygons_for_slice(data["lon"], data["lat"])
        eval_map = fit_u_to_lonlat(data["u1"], data["u2"], data["lon"], data["lat"])

        lon_pad = 0.25
        lat_pad = 0.25
        xlim = (data["lon"].min() - lon_pad, data["lon"].max() + lon_pad)
        ylim = (data["lat"].min() - lat_pad, data["lat"].max() + lat_pad)
        aspect = 1.0 / math.cos(math.radians(0.5 * (ylim[0] + ylim[1])))

        rmse = float(np.sqrt(np.mean(data["err"] ** 2)))
        max_e = float(np.max(np.abs(data["err"])))
        mean_z = float(data["depth_m"].mean())
        tag_a, tag_b, tag_c = cfg["tags"]
        tlon = cfg["transect_lon"]
        tlat0, tlat1 = cfg["transect_lat"]
        la_lbl, lb_lbl = cfg["tlabel"]

        # --- Col 0: True MPAS field ---
        ax0 = axes[row_idx, 0]
        ax0.set_facecolor("#EAECEE")
        pc0 = PolyCollection(
            polys, array=data["true"], cmap=cfg["cmap_field"],
            edgecolors="none", antialiased=False,
        )
        pc0.set_clim(cfg["vmin_field"], cfg["vmax_field"])
        ax0.add_collection(pc0)
        ax0.plot([tlon, tlon], [tlat0, tlat1], color="#111111", ls="--", lw=1.6, zorder=5)
        ax0.plot([tlon, tlon], [tlat0, tlat1], color="white", ls="--", lw=0.75, zorder=6)
        ax0.text(tlon + 0.25, tlat0 - 0.15, la_lbl, fontsize=8.2, fontweight="bold",
                 color="#111111", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=7)
        ax0.text(tlon + 0.25, tlat1 + 0.05, lb_lbl, fontsize=8.2, fontweight="bold",
                 color="#111111", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=7)
        ax0.set_xlim(*xlim)
        ax0.set_ylim(*ylim)
        ax0.set_aspect(aspect)
        ax0.set_xlabel("Longitude ($^\\circ$E)")
        ax0.set_ylabel("Latitude ($^\\circ$N)")
        ax0.set_title(
            f"({tag_a}) {cfg['name']}: MPAS {cfg['var_name']} (lv 5, {mean_z:.1f} m)",
            fontweight="bold", fontsize=8.6, pad=7,
        )
        cb_shrink = 0.92 if row_idx == 0 else 0.78
        cb0 = fig.colorbar(pc0, ax=ax0, fraction=0.044, pad=0.025, shrink=cb_shrink)
        cb0.set_label(f"{cfg['var_name']} ({cfg['unit']})", fontsize=7.8)
        cb0.ax.tick_params(labelsize=7.5)

        # --- Col 1: MFA Residual (MFA - MPAS) + horizontal knot grid ---
        ax1 = axes[row_idx, 1]
        ax1.set_facecolor("#EAECEE")
        pc1 = PolyCollection(
            polys, array=data["err"], cmap="RdBu_r",
            edgecolors="none", antialiased=False,
        )
        pc1.set_clim(-cfg["vlim_err"], cfg["vlim_err"])
        ax1.add_collection(pc1)
        draw_knot_grid(ax1, eval_map, cfg["nctrl"], degree=2)
        ax1.plot([tlon, tlon], [tlat0, tlat1], color="#111111", ls="--", lw=1.4, zorder=5)
        ax1.set_xlim(*xlim)
        ax1.set_ylim(*ylim)
        ax1.set_aspect(aspect)
        ax1.set_xlabel("Longitude ($^\\circ$E)")
        ax1.set_title(
            f"({tag_b}) MFA Residual (RMSE={rmse:.3f}, max={max_e:.2f})",
            fontweight="bold", fontsize=8.6, pad=7,
        )
        cb1 = fig.colorbar(pc1, ax=ax1, fraction=0.044, pad=0.025, shrink=cb_shrink, extend="both")
        cb1.set_label(f"MFA − MPAS ({cfg['unit']})", fontsize=7.8)
        cb1.ax.tick_params(labelsize=7.5)

        # --- Col 2: 1D Transect across sharpest horizontal front ---
        ax2 = axes[row_idx, 2]
        sub, k_lats = extract_line_transect(
            data, tlon, tlat0, tlat1, cfg["nctrl"], degree=2
        )
        for kl in k_lats:
            ax2.axvline(kl, color="#7F8C8D", ls=":", lw=0.8, alpha=0.65, zorder=1)
        ax2.plot(sub["lat"], sub["true"], color=DARK, lw=1.55, marker="o",
                 markersize=3.0, label="MPAS true (cells)", zorder=3)
        ax2.plot(sub["lat"], sub["mfa"], color=VERMILION, lw=1.9, ls="-",
                 label="MFA $p{=}2$ spline", zorder=4)
        ax2.plot([], [], color="#7F8C8D", ls=":", lw=0.9, label="Horiz. knot planes")
        ax2.set_xlim(tlat0, tlat1)
        ax2.set_xlabel(f"Latitude along {la_lbl}–{lb_lbl} ($^\\circ$N, lon={tlon:.2f}$^\\circ$)")
        ax2.set_ylabel(f"{cfg['var_name']} ({cfg['unit']})")
        ax2.set_title(f"({tag_c}) Transect {la_lbl}–{lb_lbl} Across Sharp Front", fontweight="bold", fontsize=8.8)
        ax2.grid(True, axis="y", alpha=0.25)

        # Annotate the largest error point along the transect
        peak_i = int(np.argmax(np.abs(sub["err"])))
        p_lat = float(sub["lat"][peak_i])
        p_true = float(sub["true"][peak_i])
        p_mfa = float(sub["mfa"][peak_i])
        p_err = float(sub["err"][peak_i])
        ax2.plot([p_lat, p_lat], [p_true, p_mfa], color=BLUE, lw=2.2, zorder=5)
        ax2.scatter([p_lat], [p_true], color=BLUE, s=28, zorder=6)
        if row_idx == 0:
            ax2.set_ylim(31.82, 33.24)
            ax2.annotate(
                f"Peak ridge/front\nerr = {p_err:+.2f} PSU",
                xy=(p_lat, 0.5 * (p_true + p_mfa)),
                xytext=(16.70, 32.86),
                fontsize=7.3, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
            )
            ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
        else:
            ax2.set_ylim(6.0, 25.5)
            ax2.annotate(
                f"North-wall lag:\nerr = {p_err:+.2f} °C",
                xy=(p_lat, 0.5 * (p_true + p_mfa)),
                xytext=(35.85, 11.5),
                fontsize=7.3, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
            )
            ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.4, h_pad=1.5)
    stem = FIG_DIR / "supp_horizontal_structures"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


if __name__ == "__main__":
    main()
