#!/usr/bin/env python3

import csv
import pathlib
import re
import sys


def overall_rows(path):
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["level"] == "overall"]


def read_decomposition(path):
    with path.open(newline="") as stream:
        return {
            (row["component"], row["variable"]): row
            for row in csv.DictReader(stream)
        }


def controls_from_path(path):
    match = re.search(r"nctrl-(\d+)x(\d+)x(\d+)", str(path))
    if not match:
        raise ValueError(f"Cannot parse controls from {path}")
    return tuple(int(match.group(index)) for index in range(1, 4))


def log_timings(path):
    patterns = {
        "forward_encode_seconds": r"Forward MFA encode time: ([0-9.]+) s",
        "reverse_encode_seconds": r"Reverse MFA encode time: ([0-9.]+) s",
        "reverse_decode_seconds": r"Reverse MFA science decode time: ([0-9.]+) s",
        "reverse_stage_seconds": r"Reverse remap and output time: ([0-9.]+) s",
    }
    text = path.read_text(errors="replace")
    values = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        values[key] = match.group(1) if match else ""
    return values


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: summarize-reverse-convergence.py STUDY_DIRECTORY")
    root = pathlib.Path(sys.argv[1]).resolve()
    output = root / "reverse_convergence_summary.csv"
    fields = [
        "controls", "control_x", "control_y", "control_z", "control_sites",
        "variable", "count", "bias", "rmse", "nrmse_range",
        "median_absolute_error", "p95_absolute_error", "p99_absolute_error",
        "max_absolute_error", "original_min", "original_max",
        "roundtrip_min", "roundtrip_max", "out_of_range_count",
        "out_of_range_fraction", "forward_encode_seconds",
        "reverse_encode_seconds", "reverse_decode_seconds",
        "reverse_stage_seconds", "roundtrip_h5m_bytes",
        "forward_component_rmse", "forward_component_nrmse_range",
        "reverse_proxy_rmse", "reverse_proxy_nrmse_range",
    ]
    rows = []
    for metrics_path in sorted(root.glob("nctrl-*x*x*/roundtrip_metrics.csv"),
                               key=controls_from_path):
        nx, ny, nz = controls_from_path(metrics_path)
        run_dir = metrics_path.parent
        timings = log_timings(run_dir / "run.log")
        size = (run_dir / "roundtrip_mpas.h5m").stat().st_size
        decomposition = read_decomposition(
            run_dir / "error_decomposition_metrics.csv")
        for row in overall_rows(metrics_path):
            forward = decomposition[("forward", row["variable"])]
            reverse = decomposition[("reverse_proxy", row["variable"])]
            rows.append({
                "controls": f"{nx}x{ny}x{nz}",
                "control_x": nx,
                "control_y": ny,
                "control_z": nz,
                "control_sites": nx * ny * nz,
                **{key: row[key] for key in fields[5:20]},
                **timings,
                "roundtrip_h5m_bytes": size,
                "forward_component_rmse": forward["rmse"],
                "forward_component_nrmse_range": forward["nrmse_range"],
                "reverse_proxy_rmse": reverse["rmse"],
                "reverse_proxy_nrmse_range": reverse["nrmse_range"],
            })
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    comparison_output = root / "reverse_comparison_summary.csv"
    comparison_fields = [
        "comparison", "variable", "count", "bias", "rmse", "nrmse_range",
        "median_absolute_difference", "p95_absolute_difference",
        "p99_absolute_difference", "max_absolute_difference",
    ]
    comparisons = []
    for path in sorted(root.glob("compare-*.csv")):
        for row in overall_rows(path):
            comparisons.append({
                "comparison": path.stem.removeprefix("compare-"),
                **{key: row[key] for key in comparison_fields[1:]},
            })
    with comparison_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison_fields)
        writer.writeheader()
        writer.writerows(comparisons)

    print(output)
    print(comparison_output)


if __name__ == "__main__":
    main()
