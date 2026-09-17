#!/usr/bin/env python3
"""Convert a profile-bearing ROMS MOAB H5M mesh to VTK StructuredGrid.

The H5M stores one 100-level profile on each horizontal Quad4 cell. This
converter turns cell centers into structured-grid columns, preserving each
column's physical ROMS depths. Output scalars are point data suitable for
ParaView slices, contours, clips, and volume rendering.

Run with ParaView's Python because it provides h5py, NumPy, and VTK:

  /Applications/ParaView-5.10.1.app/Contents/bin/pvpython \
    scripts/convert_h5m_profiles_to_vts.py INPUT.h5m OUTPUT.vts
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk


def numeric_matrix(dataset):
    """Read MOAB fixed-width HDF5 values as an entity-by-component matrix."""
    values = np.asarray(dataset[()])
    if values.ndim == 0:
        return values.reshape(1, 1)
    return values.reshape(values.shape[0], -1)


def infer_structured_shape(connectivity):
    """Infer and validate the row-major ROMS topology from shared quad edges."""
    horizontal_neighbors = (
        (connectivity[:-1, 1] == connectivity[1:, 0])
        & (connectivity[:-1, 2] == connectivity[1:, 3])
    )
    row_starts = np.flatnonzero(~horizontal_neighbors) + 1
    if not len(row_starts):
        raise ValueError("Could not infer the structured ROMS row width")
    nx = int(row_starts[0])
    if len(connectivity) % nx:
        raise ValueError("Cell count is not divisible by inferred row width")
    ny = len(connectivity) // nx
    quads = connectivity.reshape(ny, nx, 4)
    if not (
        np.all(quads[:, :-1, 1] == quads[:, 1:, 0])
        and np.all(quads[:, :-1, 2] == quads[:, 1:, 3])
        and np.all(quads[:-1, :, 3] == quads[1:, :, 0])
        and np.all(quads[:-1, :, 2] == quads[1:, :, 1])
    ):
        raise ValueError("H5M quad ordering is not a consistent structured grid")
    return nx, ny


def local_east_north_km(unit_vectors):
    """Project unit-sphere positions onto a local east/north tangent plane."""
    center = unit_vectors.mean(axis=0)
    center /= np.linalg.norm(center)
    longitude0 = np.arctan2(center[1], center[0])
    latitude0 = np.arcsin(np.clip(center[2], -1.0, 1.0))
    east = np.array([-np.sin(longitude0), np.cos(longitude0), 0.0])
    north = np.array(
        [
            -np.sin(latitude0) * np.cos(longitude0),
            -np.sin(latitude0) * np.sin(longitude0),
            np.cos(latitude0),
        ]
    )
    earth_radius_km = 6371.220
    # Spell out the dot products rather than using BLAS-backed matmul. This
    # avoids spurious floating-point warnings from the older NumPy bundled with
    # ParaView 5.10 on Apple Silicon.
    east_coordinate = (
        unit_vectors[:, 0] * east[0]
        + unit_vectors[:, 1] * east[1]
        + unit_vectors[:, 2] * east[2]
    )
    north_coordinate = (
        unit_vectors[:, 0] * north[0]
        + unit_vectors[:, 1] * north[1]
        + unit_vectors[:, 2] * north[2]
    )
    return (
        earth_radius_km * east_coordinate,
        earth_radius_km * north_coordinate,
        np.degrees(longitude0),
        np.degrees(latitude0),
    )


def read_profiles(filename):
    with h5py.File(filename, "r") as h5file:
        root = h5file["tstt"]
        node_dataset = root["nodes/coordinates"]
        nodes = np.asarray(node_dataset, dtype=np.float64)
        node_start = int(node_dataset.attrs["start_id"])

        groups = [
            group
            for group in root["elements"].values()
            if "connectivity" in group
        ]
        if len(groups) != 1:
            raise ValueError("Expected exactly one H5M element group")
        group = groups[0]
        tags = group["tags"]
        required = (
            "ROMS3DLocations",
            "ROMS_Temperature",
            "ROMS_Salinity",
            "ROMS_VelZonal",
            "ROMS_VelMeridional",
        )
        missing = [name for name in required if name not in tags]
        if missing:
            raise ValueError(
                "Input has no 3D ROMS profiles; missing " + ", ".join(missing)
            )

        connectivity = np.asarray(group["connectivity"], dtype=np.int64)
        centers = nodes[connectivity - node_start].mean(axis=1)
        centers /= np.linalg.norm(centers, axis=1)[:, None]

        profiles = {name: numeric_matrix(tags[name]) for name in required}
        if "ROMS_Mask" in tags:
            mask = numeric_matrix(tags["ROMS_Mask"])[:, 0] == 1
        else:
            mask = np.ones(len(connectivity), dtype=bool)
    return centers, connectivity, profiles, mask


def vtk_order(values, nx, ny, nz):
    """Return flattened values in VTK's x-fastest structured-grid order."""
    return np.ascontiguousarray(
        np.transpose(values.reshape(ny, nx, nz), (2, 0, 1))
    ).ravel()


def add_array(point_data, name, values):
    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    point_data.AddArray(array)


def build_grid(centers, connectivity, profiles, mask, vertical_exaggeration):
    east_km, north_km, center_longitude, center_latitude = local_east_north_km(
        centers
    )
    nx, ny = infer_structured_shape(connectivity)
    depths = profiles["ROMS3DLocations"]
    temperature = profiles["ROMS_Temperature"]
    salinity = profiles["ROMS_Salinity"]
    velocity_zonal = profiles["ROMS_VelZonal"]
    velocity_meridional = profiles["ROMS_VelMeridional"]
    nz = depths.shape[1]

    # X/Y and Z are all kilometres. The option is therefore a literal vertical
    # exaggeration rather than a dataset-dependent visual scaling.
    depth_scale = vertical_exaggeration / 1000.0
    east3 = np.broadcast_to(east_km[:, None], (len(east_km), nz))
    north3 = np.broadcast_to(north_km[:, None], (len(north_km), nz))
    z3 = -depths * depth_scale
    points_xyz = np.column_stack(
        (
            vtk_order(east3, nx, ny, nz),
            vtk_order(north3, nx, ny, nz),
            vtk_order(z3, nx, ny, nz),
        )
    )
    # Guard against the most damaging export failure: shifting one vertical
    # plane relative to another through an incorrect flattening permutation.
    points_check = points_xyz.reshape(nz, ny, nx, 3)
    xy_tolerance = 1.0e-10
    if not (
        np.allclose(points_check[:, :, :, 0], points_check[0, :, :, 0], atol=xy_tolerance)
        and np.allclose(points_check[:, :, :, 1], points_check[0, :, :, 1], atol=xy_tolerance)
    ):
        raise RuntimeError("Horizontal vertex positions shift between VTS levels")

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(points_xyz, deep=True))
    grid = vtk.vtkStructuredGrid()
    grid.SetDimensions(nx, ny, nz)
    grid.SetPoints(points)

    valid = np.broadcast_to(mask[:, None], (len(mask), nz)).copy()
    valid &= (
        np.isfinite(depths)
        & np.isfinite(temperature)
        & np.isfinite(salinity)
        & np.isfinite(velocity_zonal)
        & np.isfinite(velocity_meridional)
    )
    valid &= depths >= 0.0
    valid_flat = vtk_order(valid, nx, ny, nz).astype(np.uint8)

    # vtkGhostType=HIDDENPOINT prevents land columns from contributing to
    # slices, contours, and volume rendering.
    ghost = np.where(
        valid_flat, 0, vtk.vtkDataSetAttributes.HIDDENPOINT
    ).astype(np.uint8)
    ghost_array = numpy_to_vtk(ghost, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    ghost_array.SetName(vtk.vtkDataSetAttributes.GhostArrayName())
    grid.GetPointData().AddArray(ghost_array)

    temperature_flat = vtk_order(temperature, nx, ny, nz)
    salinity_flat = vtk_order(salinity, nx, ny, nz)
    velocity_zonal_flat = vtk_order(velocity_zonal, nx, ny, nz)
    velocity_meridional_flat = vtk_order(velocity_meridional, nx, ny, nz)
    active_salinity = salinity[valid]
    salinity_reference = float(np.median(active_salinity))

    add_array(grid.GetPointData(), "Temperature_C", temperature_flat)
    add_array(grid.GetPointData(), "Salinity_PSU", salinity_flat)
    add_array(
        grid.GetPointData(),
        "Salinity_anomaly_PSU",
        salinity_flat - salinity_reference,
    )
    add_array(
        grid.GetPointData(),
        "Depth_m",
        vtk_order(depths, nx, ny, nz),
    )
    add_array(
        grid.GetPointData(),
        "Source_cell_index",
        vtk_order(
            np.broadcast_to(
                np.arange(len(centers), dtype=np.int64)[:, None],
                (len(centers), nz),
            ),
            nx,
            ny,
            nz,
        ),
    )
    add_array(
        grid.GetPointData(),
        "Vertical_level",
        vtk_order(
            np.broadcast_to(
                np.arange(nz, dtype=np.int32)[None, :],
                (len(centers), nz),
            ),
            nx,
            ny,
            nz,
        ),
    )
    add_array(
        grid.GetPointData(),
        "Velocity_zonal_m_s",
        velocity_zonal_flat,
    )
    add_array(
        grid.GetPointData(),
        "Velocity_meridional_m_s",
        velocity_meridional_flat,
    )
    add_array(
        grid.GetPointData(),
        "Horizontal_speed_m_s",
        np.hypot(velocity_zonal_flat, velocity_meridional_flat),
    )
    horizontal_velocity = np.column_stack(
        (
            velocity_zonal_flat,
            velocity_meridional_flat,
            np.zeros_like(velocity_zonal_flat),
        )
    )
    add_array(
        grid.GetPointData(),
        "Horizontal_velocity_m_s",
        horizontal_velocity,
    )
    grid.GetPointData().SetActiveVectors("Horizontal_velocity_m_s")
    grid.GetPointData().SetActiveScalars("Temperature_C")

    field_data = grid.GetFieldData()
    add_array(field_data, "Vertical_exaggeration", [vertical_exaggeration])
    add_array(field_data, "Depth_coordinate_scale_km_per_m", [depth_scale])
    add_array(field_data, "Salinity_reference_PSU", [salinity_reference])
    add_array(field_data, "Projection_center_longitude_deg", [center_longitude])
    add_array(field_data, "Projection_center_latitude_deg", [center_latitude])
    return grid, (nx, ny, nz), salinity_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--vertical-exaggeration",
        type=float,
        default=6.0,
        help="Visual vertical exaggeration relative to the default map scale",
    )
    args = parser.parse_args()
    if args.vertical_exaggeration <= 0:
        parser.error("--vertical-exaggeration must be positive")

    centers, connectivity, profiles, mask = read_profiles(args.input)
    grid, dimensions, salinity_reference = build_grid(
        centers, connectivity, profiles, mask, args.vertical_exaggeration
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLStructuredGridWriter()
    writer.SetFileName(str(args.output))
    writer.SetInputData(grid)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    if not writer.Write():
        raise RuntimeError("VTK failed to write {}".format(args.output))
    print(
        "{}: dimensions={} salinity_reference={:.6f} PSU".format(
            args.output, dimensions, salinity_reference
        )
    )


if __name__ == "__main__":
    main()
