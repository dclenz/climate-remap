#!/usr/bin/env python3

import csv
import pathlib
import sys


def control_key(label):
    return tuple(int(value) for value in label.split("x"))


def family(label):
    x, y, z = control_key(label)
    if x == y == z:
        return "isotropic"
    if x == y == 25:
        return "vertical"
    return "directional"


def main():
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: compile-reverse-convergence.py OUTPUT_DIRECTORY STUDY_DIRECTORY ..."
        )
    output_dir = pathlib.Path(sys.argv[1]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    roots = [pathlib.Path(value).resolve() for value in sys.argv[2:]]

    summaries = {}
    levels = {}
    for root in roots:
        with (root / "reverse_convergence_summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                summaries[(row["controls"], row["variable"])] = row
        for path in root.glob("nctrl-*x*x*/roundtrip_metrics.csv"):
            controls = path.parent.name.removeprefix("nctrl-")
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["level"] != "overall":
                        levels[(controls, row["variable"], int(row["level"]))] = row

    summary_fields = [
        "family", "controls", "control_x", "control_y", "control_z",
        "control_sites", "variable", "count", "bias", "rmse", "nrmse_range",
        "median_absolute_error", "p95_absolute_error", "p99_absolute_error",
        "max_absolute_error", "out_of_range_count", "out_of_range_fraction",
        "reverse_encode_seconds", "reverse_decode_seconds",
        "forward_component_rmse", "forward_component_nrmse_range",
        "reverse_proxy_rmse", "reverse_proxy_nrmse_range",
    ]
    summary_path = output_dir / "niskine_reverse_fidelity_results.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        for key in sorted(summaries, key=lambda item: (control_key(item[0]), item[1])):
            row = summaries[key]
            writer.writerow({
                "family": family(row["controls"]),
                **{field: row[field] for field in summary_fields[1:]},
            })

    level_fields = ["controls", "variable", "level", "count", "rmse", "nrmse_range"]
    level_path = output_dir / "niskine_reverse_fidelity_levels.csv"
    with level_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=level_fields)
        writer.writeheader()
        for key in sorted(levels, key=lambda item: (control_key(item[0]), item[1], item[2])):
            row = levels[key]
            writer.writerow({
                "controls": key[0],
                **{field: row[field] for field in level_fields[1:]},
            })

    print(summary_path)
    print(level_path)


if __name__ == "__main__":
    main()
