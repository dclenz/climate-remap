#!/usr/bin/env python3

import csv
import pathlib
import re
import sys


def overall_rows(path):
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["level"] == "overall"]


def controls_from_path(path):
    match = re.search(r"nctrl-(\d+)x(\d+)x(\d+)", str(path))
    if not match:
        raise ValueError(f"Cannot parse controls from {path}")
    return tuple(int(match.group(index)) for index in range(1, 4))


def log_timings(path):
    patterns = {
        "encode_seconds": r"Forward MFA encode time: ([0-9.]+) s",
        "source_decode_seconds": r"Forward MFA source reconstruction decode time: ([0-9.]+) s",
        "target_stage_seconds": r"Forward remap and H5M time: ([0-9.]+) s",
    }
    text = path.read_text(errors="replace")
    values = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        values[key] = match.group(1) if match else ""
    return values


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: summarize-forward-convergence.py STUDY_DIRECTORY")
    root = pathlib.Path(sys.argv[1]).resolve()
    output = root / "forward_convergence_summary.csv"
    fields = [
        "controls",
        "control_x",
        "control_y",
        "control_z",
        "control_sites",
        "variable",
        "source_core_count",
        "source_core_bias",
        "source_core_rmse",
        "source_core_nrmse_range",
        "source_core_p99_abs",
        "source_core_max_abs",
        "source_core_out_of_range_fraction",
        "encode_seconds",
        "source_decode_seconds",
        "target_stage_seconds",
        "forward_h5m_bytes",
    ]
    rows = []
    for metrics_path in sorted(root.glob("nctrl-*x*x*/source_reconstruction_metrics.csv"),
                               key=controls_from_path):
        nx, ny, nz = controls_from_path(metrics_path)
        run_dir = metrics_path.parent
        timings = log_timings(run_dir / "run.log")
        forward_path = run_dir / "forward_remap.h5m"
        size = forward_path.stat().st_size if forward_path.exists() else ""
        for row in overall_rows(metrics_path):
            if row["scope"] != "core":
                continue
            rows.append({
                "controls": f"{nx}x{ny}x{nz}",
                "control_x": nx,
                "control_y": ny,
                "control_z": nz,
                "control_sites": nx * ny * nz,
                "variable": row["variable"],
                "source_core_count": row["count"],
                "source_core_bias": row["bias"],
                "source_core_rmse": row["rmse"],
                "source_core_nrmse_range": row["nrmse_range"],
                "source_core_p99_abs": row["p99_absolute_error"],
                "source_core_max_abs": row["max_absolute_error"],
                "source_core_out_of_range_fraction": row["out_of_range_fraction"],
                "encode_seconds": timings["encode_seconds"],
                "source_decode_seconds": timings["source_decode_seconds"],
                "target_stage_seconds": timings["target_stage_seconds"],
                "forward_h5m_bytes": size,
            })
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    comparison_output = root / "forward_comparison_summary.csv"
    comparison_fields = [
        "comparison",
        "variable",
        "count",
        "bias",
        "rmse",
        "nrmse_range",
        "p99_absolute_difference",
        "max_absolute_difference",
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
