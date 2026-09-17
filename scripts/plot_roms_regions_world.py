#!/usr/bin/env python3
"""Plot the geographic footprints of the project's three ROMS test regions.

The region outlines are read from the outer node rows/columns of the H5M
meshes.  The background is Natural Earth 1:110m data distributed by
world-atlas (https://github.com/topojson/world-atlas).

Run inside the project environment:

    source load-env.sh
    python3 scripts/plot_roms_regions_world.py \
        --basemap countries-110m.json \
        --output paper/figures/roms-test-regions-world.svg
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path


WIDTH = 1400
HEIGHT = 760
MAP_MARGIN = (42, 56, 42, 56)  # left, top, right, bottom

REGIONS = (
    ("Niskine", "data/roms_3d_projected_niskine.h5m", "#8C5DCE", "NE", 42, -28),
    ("Bay of Bengal", "data/roms_3d_projected_BoB.h5m", "#D97824", "SW", -34, 32),
    ("Gulf Stream", "data/GulfStream_grid3.h5m", "#168D9C", "SE", 28, 34),
)


def command_output(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def mesh_shape(h5m: Path) -> tuple[int, int]:
    header = command_output("h5dump", "-H", "-d", "/tstt/nodes/coordinates", str(h5m))
    match = re.search(r"DATASPACE\s+SIMPLE\s+\{\s+\(\s*(\d+)\s*,\s*3\s*\)", header)
    if not match:
        raise RuntimeError(f"Could not read node count from {h5m}")
    node_count = int(match.group(1))

    first_quad = command_output(
        "h5dump",
        "-d",
        "/tstt/elements/Quad4/connectivity",
        "-s",
        "0,0",
        "-c",
        "1,4",
        str(h5m),
    )
    match = re.search(r"\(0,0\):\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", first_quad)
    if not match:
        raise RuntimeError(f"Could not infer structured-grid dimensions from {h5m}")
    _, second, third, _ = map(int, match.groups())
    nx = third - second
    if node_count % nx:
        raise RuntimeError(f"Inconsistent structured-grid dimensions in {h5m}")
    return nx, node_count // nx


def xyz_to_lonlat(x: float, y: float, z: float) -> tuple[float, float]:
    lon = math.degrees(math.atan2(y, x))
    lat = math.degrees(math.atan2(z, math.hypot(x, y)))
    return lon, lat


def mesh_boundary(h5m: Path) -> tuple[list[tuple[float, float]], tuple[int, int]]:
    nx, ny = mesh_shape(h5m)
    with tempfile.NamedTemporaryFile(suffix=".bin") as raw:
        subprocess.run(
            [
                "h5dump",
                "-d",
                "/tstt/nodes/coordinates",
                "-o",
                raw.name,
                "-b",
                "LE",
                str(h5m),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        indices = (
            list(range(nx))
            + [row * nx + nx - 1 for row in range(1, ny)]
            + list(range((ny - 1) * nx + nx - 2, (ny - 1) * nx - 1, -1))
            + [row * nx for row in range(ny - 2, 0, -1)]
        )
        points = []
        for index in indices:
            raw.seek(index * 24)
            points.append(xyz_to_lonlat(*struct.unpack("<ddd", raw.read(24))))
    return points, (nx, ny)


def decoded_arcs(topology: dict) -> list[list[tuple[float, float]]]:
    transform = topology["transform"]
    sx, sy = transform["scale"]
    tx, ty = transform["translate"]
    result = []
    for encoded in topology["arcs"]:
        x = y = 0
        arc = []
        for dx, dy in encoded:
            x += dx
            y += dy
            arc.append((x * sx + tx, y * sy + ty))
        result.append(arc)
    return result


def arc_points(arcs: list[list[tuple[float, float]]], index: int):
    return arcs[index] if index >= 0 else list(reversed(arcs[~index]))


def polygons(geometry: dict):
    if geometry["type"] == "Polygon":
        yield geometry["arcs"]
    elif geometry["type"] == "MultiPolygon":
        yield from geometry["arcs"]


def equal_earth(lon: float, lat: float) -> tuple[float, float]:
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    m = math.sqrt(3.0) / 2.0
    lam, phi = math.radians(lon), math.radians(lat)
    theta = math.asin(m * math.sin(phi))
    theta2 = theta * theta
    theta6 = theta2 * theta2 * theta2
    x = lam * math.cos(theta) / (m * (a1 + 3 * a2 * theta2 + theta6 * (7 * a3 + 9 * a4 * theta2)))
    y = theta * (a1 + a2 * theta2 + theta6 * (a3 + a4 * theta2))
    return x, -y


def projection():
    sample = [equal_earth(lon, lat) for lon in range(-180, 181, 2) for lat in (-90, 90)]
    sample += [equal_earth(lon, lat) for lon in (-180, 180) for lat in range(-90, 91, 2)]
    min_x = min(p[0] for p in sample)
    max_x = max(p[0] for p in sample)
    min_y = min(p[1] for p in sample)
    max_y = max(p[1] for p in sample)
    left, top, right, bottom = MAP_MARGIN
    scale = min((WIDTH - left - right) / (max_x - min_x), (HEIGHT - top - bottom) / (max_y - min_y))
    dx = left + (WIDTH - left - right - scale * (max_x - min_x)) / 2 - scale * min_x
    dy = top + (HEIGHT - top - bottom - scale * (max_y - min_y)) / 2 - scale * min_y

    def project(point):
        x, y = equal_earth(*point)
        return dx + scale * x, dy + scale * y

    return project


def fmt(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def path_from_points(points, project, close=True) -> str:
    xy = [project(point) for point in points]
    command = "M" + " L".join(f"{fmt(x)},{fmt(y)}" for x, y in xy)
    return command + (" Z" if close else "")


def clip_vertical(points, boundary, keep_greater):
    """Clip a closed lon/lat ring against one vertical meridian."""
    if not points:
        return []
    output = []
    previous = points[-1]
    previous_inside = previous[0] >= boundary if keep_greater else previous[0] <= boundary
    for current in points:
        current_inside = current[0] >= boundary if keep_greater else current[0] <= boundary
        if current_inside != previous_inside:
            fraction = (boundary - previous[0]) / (current[0] - previous[0])
            latitude = previous[1] + fraction * (current[1] - previous[1])
            output.append((boundary, latitude))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return output


def antimeridian_parts(points):
    """Split a ring at ±180° so no closing edge crosses the whole map."""
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    unwrapped = [points[0]]
    for lon, lat in points[1:]:
        previous_lon = unwrapped[-1][0]
        while lon - previous_lon > 180:
            lon -= 360
        while lon - previous_lon < -180:
            lon += 360
        unwrapped.append((lon, lat))

    minimum = min(lon for lon, _ in unwrapped)
    maximum = max(lon for lon, _ in unwrapped)
    first_shift = math.floor((-180 - maximum) / 360)
    last_shift = math.ceil((180 - minimum) / 360)
    parts = []
    for shift_index in range(first_shift, last_shift + 1):
        shifted = [(lon + 360 * shift_index, lat) for lon, lat in unwrapped]
        clipped = clip_vertical(shifted, -180, True)
        clipped = clip_vertical(clipped, 180, False)
        if len(clipped) >= 3:
            parts.append(clipped)
    return parts


def html_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_svg(basemap: Path, root: Path) -> tuple[str, list[dict]]:
    topology = json.loads(basemap.read_text())
    arcs = decoded_arcs(topology)
    countries = topology["objects"]["countries"]["geometries"]
    project = projection()

    land_paths = []
    for country in countries:
        for polygon in polygons(country):
            compound_path = []
            for ring in polygon:
                points = []
                for position, index in enumerate(ring):
                    part = arc_points(arcs, index)
                    points.extend(part if position == 0 else part[1:])
                compound_path.extend(
                    path_from_points(part, project)
                    for part in antimeridian_parts(points)
                )
            land_paths.append(" ".join(compound_path))

    graticule_paths = []
    for lat in range(-60, 61, 30):
        graticule_paths.append(path_from_points([(lon, lat) for lon in range(-180, 181, 2)], project, False))
    for lon in range(-150, 151, 30):
        graticule_paths.append(path_from_points([(lon, lat) for lat in range(-89, 90, 2)], project, False))

    records = []
    region_svg = []
    for name, relative, color, anchor, label_dx, label_dy in REGIONS:
        boundary, shape = mesh_boundary(root / relative)
        lons = [p[0] for p in boundary]
        lats = [p[1] for p in boundary]
        center = ((min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2)
        cx, cy = project(center)
        lx, ly = cx + label_dx, cy + label_dy
        text_anchor = "start" if label_dx >= 0 else "end"
        line_end_x = lx - 7 if label_dx >= 0 else lx + 7
        region_svg.append(
            f'<path class="region" d="{path_from_points(boundary, project)}" '
            f'fill="{color}" stroke="{color}"/>\n'
            f'<line class="leader" x1="{fmt(cx)}" y1="{fmt(cy)}" '
            f'x2="{fmt(line_end_x)}" y2="{fmt(ly - 4)}" stroke="{color}"/>\n'
            f'<text class="region-label" x="{fmt(lx)}" y="{fmt(ly)}" text-anchor="{text_anchor}">'
            f'{html_escape(name)}</text>'
        )
        records.append(
            {
                "name": name,
                "file": relative,
                "shape": shape,
                "nodes": shape[0] * shape[1],
                "lon": (min(lons), max(lons)),
                "lat": (min(lats), max(lats)),
            }
        )

    metadata = "; ".join(
        f"{r['name']}: {r['file']}, {r['nodes']:,} nodes, "
        f"{r['lon'][0]:.4f}–{r['lon'][1]:.4f}° lon, {r['lat'][0]:.4f}–{r['lat'][1]:.4f}° lat"
        for r in records
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
  <title>ROMS test regions</title>
  <desc>World map highlighting Niskine, Bay of Bengal, and the Gulf Stream mesh regions. {html_escape(metadata)}</desc>
  <rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>
  <g aria-hidden="true">
    <path d="{' '.join(graticule_paths)}" fill="none" stroke="#c8d3da" stroke-width="0.75"/>
    <g fill="#e7ecef" fill-rule="evenodd" stroke="#aab8c0" stroke-width="0.55" stroke-linejoin="round">
      {''.join(f'<path d="{path}"/>' for path in land_paths)}
    </g>
    {''.join(region_svg)}
  </g>
  <style>
    .region {{ fill-opacity: .38; stroke-width: 2.5; stroke-linejoin: round; }}
    .leader {{ stroke-width: 1.6; }}
    .region-label {{
      font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
      font-size: 21px; font-weight: 600; fill: #26343b;
      paint-order: stroke; stroke: #fff; stroke-width: 5px; stroke-linejoin: round;
    }}
  </style>
</svg>
""", records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basemap", type=Path, required=True, help="world-atlas countries-110m.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    if shutil.which("h5dump") is None:
        raise SystemExit("h5dump is not on PATH; run `source load-env.sh` first")
    svg, records = make_svg(args.basemap, args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg)
    for record in records:
        print(
            f"{record['name']}: {record['shape'][0]}×{record['shape'][1]} nodes; "
            f"lon {record['lon'][0]:.6f} to {record['lon'][1]:.6f}; "
            f"lat {record['lat'][0]:.6f} to {record['lat'][1]:.6f}"
        )
    print(args.output)


if __name__ == "__main__":
    main()
