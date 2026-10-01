#!/usr/bin/env python3
"""Plot the MPAS fitting subset with the Bay of Bengal ROMS mesh overlaid.

Run with ParaView's Python, which supplies h5py, NumPy, and VTK:

  /Applications/ParaView-5.10.1.app/Contents/bin/pvpython \
      scripts/plot_bob_mesh_overlay.py \
      --svg paper/figures/bay-of-bengal-mesh-overlay.svg \
      --png paper/figures/bay-of-bengal-mesh-overlay.png
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np


EARTH_RADIUS = 6_371_220.0
CORE_FILL = "#E9A35A"
CORE_STROKE = "#B8641C"
HALO_FILL = "#8553A6"
HALO_STROKE = "#62357D"
ROMS_STROKE = "#007E91"
FRAME = "#495A63"
GRID = "#D9E0E3"
TEXT = "#26343B"
MUTED = "#52656F"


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
        nodes = np.asarray(nodes_dataset, dtype=np.float64)
        node_start = int(nodes_dataset.attrs["start_id"])
        group = root["elements/Quad4"]
        connectivity = np.asarray(group["connectivity"], dtype=np.int64) - node_start
        mask = np.asarray(group["tags/ROMS_Mask"], dtype=np.int32) == 1

    wet_centers = nodes[connectivity[mask]].mean(axis=1)
    wet_centers /= np.linalg.norm(wet_centers, axis=1)[:, None]
    wet_centers *= EARTH_RADIUS

    # The structured row width is encoded by the first quad.
    nx = int(connectivity[0, 2] - connectivity[0, 1])
    if len(nodes) % nx:
        raise RuntimeError("Could not infer the structured ROMS node dimensions")
    ny = len(nodes) // nx
    return nodes, connectivity, mask, wet_centers, nx, ny


def select_mpas(path: Path, wet_centers: np.ndarray):
    center = wet_centers.mean(axis=0)
    # These axes are recorded by the canonical Bay of Bengal run and are the
    # output of MFA's target-plane estimation. Keeping them explicit makes the
    # plot reproducible across NumPy/LAPACK versions.
    axis_a = np.array([-0.0117863, -0.282891, 0.95908])
    axis_b = np.array([0.999133, -0.0416278, 2.02199e-19])
    normal = np.cross(axis_a, axis_b)
    normal /= np.linalg.norm(normal)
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
        nodes = np.asarray(nodes_dataset, dtype=np.float64)
        node_start = int(nodes_dataset.attrs["start_id"])
        connectivity_dataset = root["elements/Polygon7/connectivity"]
        count = len(connectivity_dataset)
        core = np.zeros(count, dtype=bool)
        chunk = 100_000
        for begin in range(0, count, chunk):
            rows = np.asarray(
                connectivity_dataset[begin : begin + chunk], dtype=np.int64
            ) - node_start
            xyz = nodes[rows]
            projected_a = np.einsum("...j,j->...", xyz - center, axis_a)
            projected_b = np.einsum("...j,j->...", xyz - center, axis_b)
            # The application rejects the antipodal patch that has the same
            # coordinates in the two-dimensional target plane.
            plane_distance = np.abs(
                np.einsum("ij,j->i", xyz[:, -1, :] - center, normal)
            )
            core[begin : begin + len(rows)] = (
                (projected_a.max(axis=1) >= ref_min[0])
                & (projected_a.min(axis=1) <= ref_max[0])
                & (projected_b.max(axis=1) >= ref_min[1])
                & (projected_b.min(axis=1) <= ref_max[1])
                & (plane_distance <= EARTH_RADIUS / 2)
            )

        core_indices = np.flatnonzero(core)
        core_rows = np.asarray(connectivity_dataset[core_indices], dtype=np.int64)
        core_edges: set[tuple[int, int]] = set()
        for row in core_rows:
            polygon = compact_polygon(row)
            for first, second in zip(polygon, polygon[1:] + polygon[:1]):
                core_edges.add((min(first, second), max(first, second)))

        halo_indices = []
        for begin in range(0, count, chunk):
            rows = np.asarray(connectivity_dataset[begin : begin + chunk], dtype=np.int64)
            for offset, row in enumerate(rows):
                index = begin + offset
                if core[index]:
                    continue
                polygon = compact_polygon(row)
                if any(
                    (min(first, second), max(first, second)) in core_edges
                    for first, second in zip(polygon, polygon[1:] + polygon[:1])
                ):
                    halo_indices.append(index)
        halo_indices = np.asarray(halo_indices, dtype=np.int64)
        halo_rows = np.asarray(connectivity_dataset[halo_indices], dtype=np.int64)

    return (
        lon_lat(nodes),
        core_rows - node_start,
        halo_rows - node_start,
        len(core_indices),
        len(halo_indices),
    )


def svg_path(points, project, close=True):
    commands = []
    for index, point in enumerate(points):
        x, y = project(point)
        commands.append(f"{'M' if index == 0 else 'L'}{x:.2f},{y:.2f}")
    if close:
        commands.append("Z")
    return " ".join(commands)


def write_svg(
    path: Path,
    mpas_nodes,
    core_rows,
    halo_rows,
    roms_nodes,
    nx,
    ny,
    core_count,
    halo_count,
    wet_count,
):
    width, height = 1200, 920
    left, right, top, bottom = 98, 42, 128, 100
    all_points = np.vstack(
        (
            mpas_nodes[np.unique(np.concatenate((core_rows.ravel(), halo_rows.ravel())))],
            lon_lat(roms_nodes),
        )
    )
    lon_min, lat_min = all_points.min(axis=0)
    lon_max, lat_max = all_points.max(axis=0)
    lon_pad = 0.018 * (lon_max - lon_min)
    lat_pad = 0.025 * (lat_max - lat_min)
    lon_min, lon_max = lon_min - lon_pad, lon_max + lon_pad
    lat_min, lat_max = lat_min - lat_pad, lat_max + lat_pad
    cosine = math.cos(math.radians((lat_min + lat_max) / 2))
    plot_width, plot_height = width - left - right, height - top - bottom
    scale = min(
        plot_width / ((lon_max - lon_min) * cosine),
        plot_height / (lat_max - lat_min),
    )
    used_width = (lon_max - lon_min) * cosine * scale
    used_height = (lat_max - lat_min) * scale
    x0 = left + (plot_width - used_width) / 2
    y0 = top + (plot_height - used_height) / 2

    def project(point):
        lon, lat = point
        return (
            x0 + (lon - lon_min) * cosine * scale,
            y0 + (lat_max - lat) * scale,
        )

    roms_ll = lon_lat(roms_nodes).reshape(ny, nx, 2)
    roms_lines = [
        svg_path(row, project, False) for row in roms_ll
    ] + [
        svg_path(roms_ll[:, column, :], project, False) for column in range(nx)
    ]
    core_paths = [svg_path(mpas_nodes[row], project) for row in core_rows]
    halo_paths = [svg_path(mpas_nodes[row], project) for row in halo_rows]

    tick_step = 2
    lon_ticks = np.arange(math.ceil(lon_min / tick_step) * tick_step, lon_max, tick_step)
    lat_ticks = np.arange(math.ceil(lat_min / tick_step) * tick_step, lat_max, tick_step)
    grid_paths = []
    labels = []
    for lon in lon_ticks:
        x, _ = project((lon, lat_min))
        grid_paths.append(f"M{x:.2f},{y0:.2f} L{x:.2f},{y0 + used_height:.2f}")
        labels.append(
            f'<text x="{x:.2f}" y="{y0 + used_height + 30:.2f}" text-anchor="middle">{lon:.0f}°E</text>'
        )
    for lat in lat_ticks:
        _, y = project((lon_min, lat))
        grid_paths.append(f"M{x0:.2f},{y:.2f} L{x0 + used_width:.2f},{y:.2f}")
        labels.append(
            f'<text x="{x0 - 14:.2f}" y="{y + 5:.2f}" text-anchor="end">{lat:.0f}°N</text>'
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <title>Bay of Bengal fitting subset and ROMS mesh</title>
  <desc>The 6,396 core MPAS-Ocean cells and 142-cell fitting halo selected from the ROMS target footprint, with the structured ROMS mesh overlaid.</desc>
  <rect width="{width}" height="{height}" fill="#FFFFFF"/>
  <text class="title" x="{width / 2}" y="45" text-anchor="middle">Bay of Bengal fitting domain</text>
  <text class="subtitle" x="{width / 2}" y="76" text-anchor="middle">MPAS-Ocean source subset with ROMS target mesh overlay</text>
  <defs><clipPath id="plot-clip"><rect x="{x0:.2f}" y="{y0:.2f}" width="{used_width:.2f}" height="{used_height:.2f}"/></clipPath></defs>
  <g clip-path="url(#plot-clip)">
    <path d="{' '.join(grid_paths)}" fill="none" stroke="{GRID}" stroke-width="1"/>
    <g fill="{CORE_FILL}" fill-opacity=".62" stroke="{CORE_STROKE}" stroke-width=".42" stroke-linejoin="round">
      {''.join(f'<path d="{d}"/>' for d in core_paths)}
    </g>
    <g fill="{HALO_FILL}" fill-opacity=".72" stroke="{HALO_STROKE}" stroke-width=".60" stroke-linejoin="round">
      {''.join(f'<path d="{d}"/>' for d in halo_paths)}
    </g>
    <path d="{' '.join(roms_lines)}" fill="none" stroke="{ROMS_STROKE}" stroke-opacity=".48" stroke-width=".38"/>
  </g>
  <rect x="{x0:.2f}" y="{y0:.2f}" width="{used_width:.2f}" height="{used_height:.2f}" fill="none" stroke="{FRAME}" stroke-width="1.2"/>
  <g class="tick">{''.join(labels)}</g>
  <g class="legend" transform="translate({left}, {height - 48})">
    <rect x="0" y="-13" width="23" height="15" fill="{CORE_FILL}" fill-opacity=".62" stroke="{CORE_STROKE}"/>
    <text x="31" y="0">{core_count:,} core MPAS cells</text>
    <rect x="250" y="-13" width="23" height="15" fill="{HALO_FILL}" fill-opacity=".72" stroke="{HALO_STROKE}"/>
    <text x="281" y="0">{halo_count:,} fitting-halo cells</text>
    <path d="M500,-6 L526,-6" stroke="{ROMS_STROKE}" stroke-width="2"/>
    <text x="536" y="0">ROMS mesh ({wet_count:,} wet cells)</text>
  </g>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: {TEXT}; }}
    .title {{ font-size: 32px; font-weight: 600; }}
    .subtitle {{ font-size: 18px; fill: {MUTED}; }}
    .tick {{ font-size: 14px; fill: {MUTED}; }}
    .legend {{ font-size: 16px; }}
  </style>
</svg>
"""
    )


def write_png(svg_path: Path, png_path: Path):
    qlmanage = shutil.which("qlmanage")
    if not qlmanage:
        raise RuntimeError("PNG output requires macOS qlmanage")
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            [qlmanage, "-t", "-s", "1400", "-o", directory, str(svg_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        rendered = Path(directory) / f"{svg_path.name}.png"
        shutil.copyfile(rendered, png_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpas", type=Path, default=Path("data/mpas_grid_tstep0.h5m"))
    parser.add_argument("--roms", type=Path, default=Path("data/roms_3d_projected_BoB.h5m"))
    parser.add_argument("--svg", type=Path, required=True)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()

    roms_nodes, _, wet_mask, wet_centers, nx, ny = read_roms(args.roms)
    mpas_nodes, core_rows, halo_rows, core_count, halo_count = select_mpas(
        args.mpas, wet_centers
    )
    if (core_count, halo_count) != (6396, 142):
        raise RuntimeError(
            f"Selection mismatch: got core={core_count}, halo={halo_count}; "
            "expected core=6396, halo=142"
        )
    write_svg(
        args.svg,
        mpas_nodes,
        core_rows,
        halo_rows,
        roms_nodes,
        nx,
        ny,
        core_count,
        halo_count,
        int(wet_mask.sum()),
    )
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        write_png(args.svg, args.png)
    print(f"core={core_count} halo={halo_count} wet_roms={int(wet_mask.sum())}")
    print(args.svg)
    if args.png:
        print(args.png)


if __name__ == "__main__":
    main()
