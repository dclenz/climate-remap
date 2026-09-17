#!/usr/bin/env python3
"""Render ROMS profile fields or a ROMS grid's bathymetry from MOAB H5M.

Run this script with ParaView's Python, for example:

  pvpython scripts/visualize_h5m_ocean_fields.py \
      data/roms_3d_projected_BoB.h5m bob-fields.png

Profile files produce side-by-side ray-cast temperature and salinity volumes.
Grid-only files produce a bathymetry view.
"""

import argparse
import math
from pathlib import Path

import h5py
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk


def numeric_matrix(dataset):
    values = np.asarray(dataset[()])
    if values.ndim == 0:
        return values.reshape(1, 1)
    return values.reshape(values.shape[0], -1)


def read_mesh(filename):
    with h5py.File(filename, "r") as h5file:
        root = h5file["tstt"]
        nodes_dataset = root["nodes/coordinates"]
        nodes = np.asarray(nodes_dataset, dtype=np.float64)
        node_start = int(nodes_dataset.attrs["start_id"])

        groups = [
            group
            for group in root["elements"].values()
            if "connectivity" in group
        ]
        if len(groups) != 1:
            raise ValueError("Expected exactly one element group")
        group = groups[0]
        connectivity = np.asarray(group["connectivity"], dtype=np.int64)
        node_indices = connectivity - node_start
        centers = nodes[node_indices].mean(axis=1)
        centers /= np.linalg.norm(centers, axis=1)[:, None]
        tags = {
            name: numeric_matrix(dataset)
            for name, dataset in group["tags"].items()
        }
    return centers, tags


def lon_lat(unit_vectors):
    lon = np.degrees(np.arctan2(unit_vectors[:, 1], unit_vectors[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(unit_vectors[:, 2], -1.0, 1.0)))
    return lon, lat


def sampled_rows(count, maximum):
    if count <= maximum:
        return np.arange(count)
    stride = int(math.ceil(count / maximum))
    return np.arange(0, count, stride)


def infer_structured_shape(centers):
    """Infer ROMS cell dimensions from the row-major longitude discontinuity."""
    lon, _ = lon_lat(centers)
    differences = np.abs(np.diff(lon))
    typical = np.median(differences[differences > 0])
    row_starts = np.flatnonzero(differences > 10.0 * typical) + 1
    if not len(row_starts):
        raise ValueError("Could not infer the structured ROMS row width")
    nx = int(row_starts[0])
    if len(centers) % nx:
        raise ValueError("ROMS cell count is not divisible by inferred row width")
    return nx, len(centers) // nx


def robust_percentiles(values, mask):
    wet = values[mask]
    return np.percentile(wet[np.isfinite(wet)], [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])


def volume_image(centers, depths, values, mask):
    """Resample terrain-following profiles onto physical-depth volume voxels."""
    nx, ny = infer_structured_shape(centers)
    nz = values.shape[1]
    lon, lat = lon_lat(centers)
    lon_span = np.ptp(lon)
    lat_span = np.ptp(lat)
    horizontal_span = max(lon_span, lat_span)
    vertical_span = 0.62 * horizontal_span

    # A sentinel outside the displayed scalar range makes masked land completely
    # transparent while preserving the native wet-cell values.
    percentiles = robust_percentiles(values, mask)
    sentinel = percentiles[0] - max(percentiles[-1] - percentiles[0], 1.0)
    max_depth = float(np.percentile(depths[mask, -1], 99.5))
    target_depths = np.linspace(0.0, max_depth, nz)
    field = np.full(values.shape, sentinel, dtype=np.float64)
    for row in np.flatnonzero(mask):
        valid = (
            np.isfinite(depths[row])
            & np.isfinite(values[row])
            & (depths[row] >= 0.0)
        )
        profile_depth = depths[row, valid]
        profile_value = values[row, valid]
        if len(profile_depth) < 2:
            continue
        supported = target_depths <= profile_depth[-1]
        field[row, supported] = np.interp(
            target_depths[supported], profile_depth, profile_value
        )
    # VTK image z increases upward, so deepest samples occupy z-index zero.
    vtk_order = np.transpose(field[:, ::-1].reshape(ny, nx, nz), (2, 0, 1))

    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetOrigin(float(lon.min()), float(lat.min()), -vertical_span)
    image.SetSpacing(
        lon_span / max(nx - 1, 1),
        lat_span / max(ny - 1, 1),
        vertical_span / max(nz - 1, 1),
    )
    array = numpy_to_vtk(np.ascontiguousarray(vtk_order).ravel(), deep=True)
    array.SetName("field")
    image.GetPointData().SetScalars(array)
    return image, percentiles, sentinel


def make_color_transfer(percentiles, palette):
    p0, p1, p5, p10, p25, p50, p75, p90, p95, p99, p100 = percentiles
    color = vtk.vtkColorTransferFunction()
    color.SetColorSpaceToRGB()
    if palette == "thermal":
        # Deep navy -> cyan -> warm cream -> orange-red. More control points
        # preserve thermocline contrast in strongly surface-skewed temperature.
        stops = [
            (p0, (0.035, 0.055, 0.18)),
            (p10, (0.05, 0.25, 0.55)),
            (p25, (0.02, 0.58, 0.72)),
            (p50, (0.45, 0.82, 0.66)),
            (p75, (0.98, 0.88, 0.42)),
            (p95, (0.94, 0.35, 0.12)),
            (p100, (0.48, 0.015, 0.055)),
        ]
    else:
        # Fresh anomalies are purple/blue; the dominant saline water mass is
        # quiet cyan; unusually saline water becomes yellow/orange.
        stops = [
            (p0, (0.18, 0.03, 0.36)),
            (p5, (0.16, 0.18, 0.62)),
            (p25, (0.04, 0.48, 0.70)),
            (p50, (0.12, 0.76, 0.72)),
            (p75, (0.63, 0.85, 0.43)),
            (p95, (0.98, 0.74, 0.18)),
            (p100, (0.72, 0.16, 0.06)),
        ]
    for value, rgb in stops:
        color.AddRGBPoint(float(value), *rgb)
    return color


def make_opacity_transfer(percentiles, sentinel, palette):
    p0, p1, p5, p10, p25, p50, p75, p90, p95, p99, p100 = percentiles
    opacity = vtk.vtkPiecewiseFunction()
    opacity.AddPoint(float(sentinel), 0.0)
    opacity.AddPoint(float(np.nextafter(p0, -np.inf)), 0.0)
    if palette == "thermal":
        # Cold/deep and extreme warm water remain visible; the broad central
        # water mass is translucent so internal gradients can be seen.
        stops = [
            (p0, 0.28), (p5, 0.18), (p10, 0.10), (p25, 0.035),
            (p50, 0.012), (p75, 0.018), (p90, 0.045),
            (p99, 0.12), (p100, 0.22),
        ]
    else:
        # Salinity occupies a narrow range, so opacity is deliberately
        # anomaly-focused around both tails rather than proportional to value.
        stops = [
            (p0, 0.30), (p5, 0.17), (p10, 0.09), (p25, 0.03),
            (p50, 0.006), (p75, 0.025), (p90, 0.055),
            (p99, 0.14), (p100, 0.24),
        ]
    for value, alpha in stops:
        opacity.AddPoint(float(value), alpha)
    return opacity


def add_volume(renderer, image, percentiles, sentinel, title, units, palette):
    color = make_color_transfer(percentiles, palette)
    opacity = make_opacity_transfer(percentiles, sentinel, palette)

    mapper = vtk.vtkGPUVolumeRayCastMapper()
    mapper.SetInputData(image)
    mapper.SetBlendModeToComposite()
    mapper.SetAutoAdjustSampleDistances(False)
    mapper.SetSampleDistance(min(image.GetSpacing()) * 0.65)

    bounds = image.GetBounds()
    # Remove a front-right corner. The exposed orthogonal faces make vertical
    # stratification readable without discarding the plan-view context.
    clip_x = vtk.vtkPlane()
    clip_x.SetOrigin(bounds[0] + 0.72 * (bounds[1] - bounds[0]), 0.0, 0.0)
    clip_x.SetNormal(-1.0, 0.0, 0.0)
    clip_y = vtk.vtkPlane()
    clip_y.SetOrigin(0.0, bounds[2] + 0.26 * (bounds[3] - bounds[2]), 0.0)
    clip_y.SetNormal(0.0, 1.0, 0.0)
    mapper.AddClippingPlane(clip_x)
    mapper.AddClippingPlane(clip_y)

    prop = vtk.vtkVolumeProperty()
    prop.SetColor(color)
    prop.SetScalarOpacity(opacity)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOn()
    prop.SetAmbient(0.30)
    prop.SetDiffuse(0.72)
    prop.SetSpecular(0.12)
    prop.SetSpecularPower(12.0)

    volume = vtk.vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)
    renderer.AddVolume(volume)

    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(color)
    scalar_bar.SetTitle(units)
    scalar_bar.SetNumberOfLabels(6)
    scalar_bar.SetWidth(0.075)
    scalar_bar.SetHeight(0.52)
    scalar_bar.SetPosition(0.89, 0.20)
    scalar_bar.GetTitleTextProperty().SetColor(0.90, 0.93, 0.98)
    scalar_bar.GetLabelTextProperty().SetColor(0.90, 0.93, 0.98)
    renderer.AddActor2D(scalar_bar)

    label = vtk.vtkTextActor()
    label.SetInput(title)
    label.SetPosition(28, 820)
    label.GetTextProperty().SetFontSize(28)
    label.GetTextProperty().SetBold(True)
    label.GetTextProperty().SetColor(0.93, 0.95, 0.99)
    renderer.AddActor2D(label)

    note = vtk.vtkTextActor()
    note.SetInput("Vertically exaggerated | clipped corner exposes interior")
    note.SetPosition(29, 790)
    note.GetTextProperty().SetFontSize(15)
    note.GetTextProperty().SetColor(0.68, 0.73, 0.82)
    renderer.AddActor2D(note)

    outline = vtk.vtkOutlineFilter()
    outline.SetInputData(image)
    outline_mapper = vtk.vtkPolyDataMapper()
    outline_mapper.SetInputConnection(outline.GetOutputPort())
    outline_actor = vtk.vtkActor()
    outline_actor.SetMapper(outline_mapper)
    outline_actor.GetProperty().SetColor(0.42, 0.48, 0.58)
    outline_actor.GetProperty().SetOpacity(0.45)
    renderer.AddActor(outline_actor)

    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    camera.Azimuth(-32)
    camera.Elevation(24)
    camera.Zoom(1.15)


def point_cloud(centers, depths, values, mask, max_columns, level_stride):
    rows = np.flatnonzero(mask)
    rows = rows[sampled_rows(len(rows), max_columns)]
    levels = np.arange(0, depths.shape[1], level_stride)

    lon, lat = lon_lat(centers[rows])
    horizontal_span = max(np.ptp(lon), np.ptp(lat))
    max_depth = np.nanpercentile(depths[rows], 99.5)
    vertical_scale = 0.65 * horizontal_span / max(max_depth, 1.0)

    x = np.repeat(lon, len(levels))
    y = np.repeat(lat, len(levels))
    z = -(depths[np.ix_(rows, levels)] * vertical_scale).reshape(-1)
    scalar = values[np.ix_(rows, levels)].reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(scalar)

    points_array = np.column_stack((x[finite], y[finite], z[finite]))
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(points_array, deep=True))

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    scalar_array = numpy_to_vtk(scalar[finite], deep=True)
    scalar_array.SetName("field")
    polydata.GetPointData().SetScalars(scalar_array)

    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(polydata)
    glyph.Update()
    return glyph.GetOutput(), vertical_scale


def surface_mesh(centers, values, mask):
    lon, lat = lon_lat(centers)
    horizontal_span = max(np.ptp(lon), np.ptp(lat))
    max_depth = np.nanpercentile(values[mask], 99.5)
    vertical_scale = 0.45 * horizontal_span / max(max_depth, 1.0)
    xyz = np.column_stack((lon[mask], lat[mask], -values[mask] * vertical_scale))

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(xyz, deep=True))
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    scalar_array = numpy_to_vtk(values[mask], deep=True)
    scalar_array.SetName("field")
    polydata.GetPointData().SetScalars(scalar_array)
    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(polydata)
    glyph.Update()
    return glyph.GetOutput(), vertical_scale


def color_points(renderer, data, title, units, palette):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    value_range = data.GetPointData().GetScalars().GetRange()
    mapper.SetScalarRange(*value_range)

    lookup = vtk.vtkColorTransferFunction()
    lookup.SetColorSpaceToDiverging()
    if palette == "thermal":
        lookup.AddRGBPoint(value_range[0], 0.12, 0.20, 0.65)
        lookup.AddRGBPoint((value_range[0] + value_range[1]) / 2, 0.95, 0.92, 0.55)
        lookup.AddRGBPoint(value_range[1], 0.70, 0.05, 0.08)
    else:
        lookup.AddRGBPoint(value_range[0], 0.12, 0.25, 0.55)
        lookup.AddRGBPoint((value_range[0] + value_range[1]) / 2, 0.20, 0.80, 0.75)
        lookup.AddRGBPoint(value_range[1], 0.95, 0.90, 0.25)
    mapper.SetLookupTable(lookup)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetPointSize(3)
    renderer.AddActor(actor)

    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(lookup)
    scalar_bar.SetTitle(units)
    scalar_bar.SetNumberOfLabels(5)
    scalar_bar.SetWidth(0.08)
    scalar_bar.SetHeight(0.55)
    scalar_bar.SetPosition(0.88, 0.18)
    scalar_bar.GetTitleTextProperty().SetColor(0.12, 0.14, 0.18)
    scalar_bar.GetLabelTextProperty().SetColor(0.12, 0.14, 0.18)
    renderer.AddActor2D(scalar_bar)

    label = vtk.vtkTextActor()
    label.SetInput(title)
    label.SetPosition(24, 740)
    label.GetTextProperty().SetFontSize(26)
    label.GetTextProperty().SetBold(True)
    label.GetTextProperty().SetColor(0.08, 0.10, 0.14)
    renderer.AddActor2D(label)
    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    camera.Azimuth(-24)
    camera.Elevation(24)
    camera.Zoom(1.2)


def render(filename, output, max_columns, level_stride):
    centers, tags = read_mesh(filename)
    window = vtk.vtkRenderWindow()
    window.SetSize(2000, 1000)
    window.SetMultiSamples(0)
    window.SetOffScreenRendering(True)

    profile_fields = "ROMS_Temperature" in tags and "ROMS_Salinity" in tags
    fields = []
    if profile_fields:
        depths = tags["ROMS3DLocations"]
        mask = tags.get("ROMS_Mask", np.ones((len(centers), 1)))[:, 0] == 1
        fields = [
            ("ROMS_Temperature", "Temperature", "degrees C", "thermal"),
            ("ROMS_Salinity", "Salinity", "PSU", "salinity"),
        ]
    elif "Bathymetry" in tags:
        mask = tags.get("GRID_IMASK", np.ones((len(centers), 1)))[:, 0] == 1
        fields = [("Bathymetry", "Bathymetry (no tracer fields in file)", "m", "salinity")]
    else:
        raise ValueError("No ROMS profile fields or Bathymetry tag found")

    for index, (tag, label, units, palette) in enumerate(fields):
        renderer = vtk.vtkRenderer()
        renderer.SetBackground(0.025, 0.035, 0.065)
        renderer.SetBackground2(0.09, 0.12, 0.19)
        renderer.GradientBackgroundOn()
        if len(fields) == 2:
            renderer.SetViewport(index * 0.5, 0.0, (index + 1) * 0.5, 1.0)
        window.AddRenderer(renderer)
        if profile_fields:
            image, percentiles, sentinel = volume_image(
                centers, depths, tags[tag], mask
            )
            add_volume(renderer, image, percentiles, sentinel, label, units, palette)
        else:
            data, _ = surface_mesh(centers, tags[tag][:, 0], mask)
            color_points(renderer, data, label, units, palette)

    window.Render()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetScale(1)
    capture.ReadFrontBufferOff()
    capture.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(output))
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-columns", type=int, default=5000)
    parser.add_argument("--level-stride", type=int, default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(args.input, args.output, args.max_columns, args.level_stride)
    print(args.output)


if __name__ == "__main__":
    main()
