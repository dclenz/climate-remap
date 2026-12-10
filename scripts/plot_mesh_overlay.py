#!/usr/bin/env python3
"""Plot the MPAS-Ocean fitting subset (core + 1-ring halo) with the ROMS target mesh overlaid.

Matches the visual style of paper/figures/bay-of-bengal-mesh-overlay.png without
right-edge cropping, and supports Niskine, Bay of Bengal, and Gulf Stream.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

EARTH_RADIUS = 6_371_220.0

# Exact palette from bay-of-bengal-mesh-overlay
CORE_FILL = "#E9A35A"
CORE_STROKE = "#B8641C"
HALO_FILL = "#8553A6"
HALO_STROKE = "#62357D"
ROMS_STROKE = "#007E91"
FRAME = "#495A63"
GRID = "#D9E0E3"
TEXT = "#26343B"
MUTED = "#52656F"

DOMAINS = {
    "niskine": {
        "title": "Niskine fitting domain",
        "roms": Path("data/roms_3d_projected_niskine.h5m"),
        "expected": (987, 128),
        "lon_step": 1,
        "lat_step": 1,
        "core_lw": 0.50,
        "halo_lw": 0.65,
        "roms_lw": 0.35,
        "roms_alpha": 0.50,
    },
    "bob": {
        "title": "Bay of Bengal fitting domain",
        "roms": Path("data/roms_3d_projected_BoB.h5m"),
        "expected": (6396, 142),
        "lon_step": 2,
        "lat_step": 2,
        "core_lw": 0.35,
        "halo_lw": 0.50,
        "roms_lw": 0.30,
        "roms_alpha": 0.45,
    },
    "gulfstream": {
        "title": "Gulf Stream fitting domain",
        "roms": Path("data/roms_3d_projected_GulfStream.h5m"),
        "expected": (18410, 481),
        "lon_step": 5,
        "lat_step": 2,
        "core_lw": 0.25,
        "halo_lw": 0.40,
        "roms_lw": 0.18,
        "roms_alpha": 0.42,
    },
}


def lon_lat(points: np.ndarray) -> np.ndarray:
    radii = np.linalg.norm(points, axis=1)
    return np.column_stack(
        (
            np.degrees(np.arctan2(points[:, 1], points[:, 0])),
            np.degrees(np.arcsin(np.clip(points[:, 2] / radii, -1.0, 1.0))),
        )
    )


def compact_polygon(row: np.ndarray) -> tuple[int, ...]:
    result = []
    for value in row:
        value = int(value)
        if not result or value != result[-1]:
            result.append(value)
    if len(result) > 1 and result[-1] == result[0]:
        result.pop()
    return tuple(result)


def read_roms(path: Path):
    with h5py.File(path, "r") as h5:
        root = h5["tstt"]
        nodes_dataset = root["nodes/coordinates"]
        nodes = np.asarray(nodes_dataset[:], dtype=np.float64)
        node_start = int(nodes_dataset.attrs["start_id"])
        group = root["elements/Quad4"]
        connectivity = np.asarray(group["connectivity"][:], dtype=np.int64) - node_start
        mask_tag = "tags/ROMS_Mask" if "tags/ROMS_Mask" in group else "tags/GRID_IMASK"
        mask = np.asarray(group[mask_tag][:], dtype=np.int32).reshape(-1) == 1

    # Match MOAB get_coords(&elem, 1, coord) which averages the quad's vertex coords * EarthRadius
    wet_centers = nodes[connectivity[mask]].mean(axis=1) * EARTH_RADIUS

    nx = int(connectivity[0, 2] - connectivity[0, 1])
    if len(nodes) % nx:
        raise RuntimeError(f"Could not infer structured ROMS dimensions (nodes={len(nodes)}, nx={nx})")
    ny = len(nodes) // nx
    return nodes, connectivity, mask, wet_centers, nx, ny


def select_mpas(path: Path, wet_centers: np.ndarray):
    center = wet_centers.mean(axis=0)
    normal = center / np.linalg.norm(center)
    # Matches mfa::getPlaneVectors(normal): orthonormal tangent basis in plane normal to `normal`
    axis_b = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    axis_b /= np.linalg.norm(axis_b)
    axis_a = np.cross(axis_b, normal)
    axis_a /= np.linalg.norm(axis_a)

    refs = np.column_stack(
        (
            np.einsum("ij,j->i", wet_centers - center, axis_a),
            np.einsum("ij,j->i", wet_centers - center, axis_b),
        )
    )
    ref_min = refs.min(axis=0)
    ref_max = refs.max(axis=0)

    with h5py.File(path, "r") as h5:
        root = h5["tstt"]
        nodes_dataset = root["nodes/coordinates"]
        nodes = np.asarray(nodes_dataset[:], dtype=np.float64)
        node_start = int(nodes_dataset.attrs["start_id"])
        connectivity_dataset = root["elements/Polygon7/connectivity"]
        count = len(connectivity_dataset)
        core = np.zeros(count, dtype=bool)
        chunk = 100_000
        for begin in range(0, count, chunk):
            rows = np.asarray(connectivity_dataset[begin : begin + chunk], dtype=np.int64) - node_start
            xyz = nodes[rows]
            proj_a = np.einsum("...j,j->...", xyz - center, axis_a)
            proj_b = np.einsum("...j,j->...", xyz - center, axis_b)
            # Distance of last vertex to the target plane (matches remap_domain.hpp)
            plane_dist = np.abs(np.einsum("ij,j->i", xyz[:, -1, :] - center, normal))
            core[begin : begin + len(rows)] = (
                (proj_a.max(axis=1) >= ref_min[0])
                & (proj_a.min(axis=1) <= ref_max[0])
                & (proj_b.max(axis=1) >= ref_min[1])
                & (proj_b.min(axis=1) <= ref_max[1])
                & (plane_dist <= EARTH_RADIUS / 2.0)
            )

        core_indices = np.flatnonzero(core)
        core_rows = np.asarray(connectivity_dataset[core_indices], dtype=np.int64) - node_start
        core_node_mask = np.zeros(len(nodes), dtype=bool)
        core_node_mask[core_rows.ravel()] = True

        core_edges: set[tuple[int, int]] = set()
        for row in core_rows:
            poly = compact_polygon(row)
            for u, v in zip(poly, poly[1:] + poly[:1]):
                core_edges.add((min(u, v), max(u, v)))

        # Fast vectorized prefilter: candidate halo cells share >= 2 vertices with core cells
        halo_indices = []
        for begin in range(0, count, chunk):
            rows = np.asarray(connectivity_dataset[begin : begin + chunk], dtype=np.int64) - node_start
            not_core = ~core[begin : begin + len(rows)]
            cand_local = np.flatnonzero(not_core & (core_node_mask[rows].sum(axis=1) >= 2))
            for offset in cand_local:
                poly = compact_polygon(rows[offset])
                if any((min(u, v), max(u, v)) in core_edges for u, v in zip(poly, poly[1:] + poly[:1])):
                    halo_indices.append(begin + int(offset))

        halo_indices = np.asarray(halo_indices, dtype=np.int64)
        halo_rows = np.asarray(connectivity_dataset[halo_indices], dtype=np.int64) - node_start

    return lon_lat(nodes), core_rows, halo_rows, len(core_indices), len(halo_indices)


def fmt_lon(val: float) -> str:
    if abs(val) < 1e-9:
        return "0°"
    return f"{abs(val):.0f}°W" if val < 0 else f"{val:.0f}°E"


def fmt_lat(val: float) -> str:
    if abs(val) < 1e-9:
        return "0°"
    return f"{abs(val):.0f}°S" if val < 0 else f"{val:.0f}°N"


def plot_overlay(
    domain_key: str,
    mpas_ll: np.ndarray,
    core_rows: np.ndarray,
    halo_rows: np.ndarray,
    roms_nodes: np.ndarray,
    nx: int,
    ny: int,
    core_count: int,
    halo_count: int,
    wet_count: int,
    out_png: Path,
    out_svg: Path | None,
):
    cfg = DOMAINS[domain_key]
    roms_ll = lon_lat(roms_nodes).reshape(ny, nx, 2)

    used_mpas_nodes = np.unique(np.concatenate((core_rows.ravel(), halo_rows.ravel())))
    all_pts = np.vstack((mpas_ll[used_mpas_nodes], roms_ll.reshape(-1, 2)))
    lon_min, lat_min = all_pts.min(axis=0)
    lon_max, lat_max = all_pts.max(axis=0)
    lon_pad = 0.025 * (lon_max - lon_min)
    lat_pad = 0.030 * (lat_max - lat_min)
    lon_min, lon_max = lon_min - lon_pad, lon_max + lon_pad
    lat_min, lat_max = lat_min - lat_pad, lat_max + lat_pad

    lat_mid = 0.5 * (lat_min + lat_max)
    cos_lat = math.cos(math.radians(lat_mid))
    data_aspect = 1.0 / cos_lat
    phys_ratio = ((lon_max - lon_min) * cos_lat) / (lat_max - lat_min)

    # Choose balanced figure size matching domain aspect ratio
    plot_h = 6.2
    plot_w = min(max(plot_h * phys_ratio, 5.4), 9.6)
    fig_w = plot_w + 1.35
    fig_h = plot_h + 1.85

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": TEXT,
        "axes.edgecolor": FRAME,
        "axes.linewidth": 1.0,
    })

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Background lat/lon gridlines
    lon_step = cfg["lon_step"]
    lat_step = cfg["lat_step"]
    lon_ticks = np.arange(math.ceil(lon_min / lon_step) * lon_step, lon_max + 1e-9, lon_step)
    lat_ticks = np.arange(math.ceil(lat_min / lat_step) * lat_step, lat_max + 1e-9, lat_step)
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.set_xticklabels([fmt_lon(v) for v in lon_ticks], fontsize=10.5, color=MUTED)
    ax.set_yticklabels([fmt_lat(v) for v in lat_ticks], fontsize=10.5, color=MUTED)
    ax.tick_params(length=0, pad=8)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)

    # Core and halo MPAS Voronoi polygons
    core_polys = [mpas_ll[list(compact_polygon(row))] for row in core_rows]
    halo_polys = [mpas_ll[list(compact_polygon(row))] for row in halo_rows]

    ax.add_collection(
        PolyCollection(
            core_polys,
            facecolors=CORE_FILL,
            edgecolors=CORE_STROKE,
            linewidths=cfg["core_lw"],
            alpha=0.62,
            zorder=2,
        )
    )
    ax.add_collection(
        PolyCollection(
            halo_polys,
            facecolors=HALO_FILL,
            edgecolors=HALO_STROKE,
            linewidths=cfg["halo_lw"],
            alpha=0.72,
            zorder=3,
        )
    )

    # Structured ROMS mesh lines
    roms_lines = [roms_ll[r, :, :] for r in range(ny)] + [roms_ll[:, c, :] for c in range(nx)]
    ax.add_collection(
        LineCollection(
            roms_lines,
            colors=ROMS_STROKE,
            linewidths=cfg["roms_lw"],
            alpha=cfg["roms_alpha"],
            zorder=4,
        )
    )

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(data_aspect, adjustable="box")

    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.12)
    fig.canvas.draw()
    # Center title, subtitle, and legend over the plot frame itself
    pos = ax.get_position()
    ax_mid = 0.5 * (pos.x0 + pos.x1)

    fig.text(ax_mid, 0.965, cfg["title"], ha="center", va="top",
             fontsize=20, fontweight="bold", color=TEXT)
    fig.text(
        ax_mid,
        0.915,
        "MPAS-Ocean source subset with ROMS target mesh overlay",
        ha="center",
        va="top",
        fontsize=12,
        color=MUTED,
    )

    # Bottom legend
    handles = [
        Patch(facecolor=CORE_FILL, edgecolor=CORE_STROKE, alpha=0.62, linewidth=0.9,
              label=f"{core_count:,} core MPAS cells"),
        Patch(facecolor=HALO_FILL, edgecolor=HALO_STROKE, alpha=0.72, linewidth=0.9,
              label=f"{halo_count:,} fitting-halo cells"),
        Line2D([0], [0], color=ROMS_STROKE, linewidth=2.0,
               label=f"ROMS mesh ({wet_count:,} wet cells)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(ax_mid, 0.015),
        ncol=3,
        frameon=False,
        fontsize=11,
        handlelength=1.8,
        columnspacing=1.8,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    print(f"Saved {out_png}")
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, facecolor="#FFFFFF")
        print(f"Saved {out_svg}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        choices=list(DOMAINS.keys()),
        required=True,
        help="Target regional domain",
    )
    parser.add_argument("--mpas", type=Path, default=Path("data/mpas_grid_tstep0.h5m"))
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--svg", type=Path, default=None)
    args = parser.parse_args()

    cfg = DOMAINS[args.domain]
    roms_nodes, _, wet_mask, wet_centers, nx, ny = read_roms(cfg["roms"])
    mpas_ll, core_rows, halo_rows, core_count, halo_count = select_mpas(args.mpas, wet_centers)
    exp_core, exp_halo = cfg["expected"]
    print(f"[{args.domain}] core={core_count} (expected {exp_core}), halo={halo_count} (expected {exp_halo}), wet_roms={int(wet_mask.sum())}")
    if (core_count, halo_count) != (exp_core, exp_halo):
        raise RuntimeError(
            f"Selection mismatch for {args.domain}: got core={core_count}, halo={halo_count}; "
            f"expected core={exp_core}, halo={exp_halo}"
        )
    plot_overlay(
        args.domain,
        mpas_ll,
        core_rows,
        halo_rows,
        roms_nodes,
        nx,
        ny,
        core_count,
        halo_count,
        int(wet_mask.sum()),
        args.png,
        args.svg,
    )


if __name__ == "__main__":
    main()
