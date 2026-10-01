#!/usr/bin/env python3

import csv
import pathlib
import sys

import matplotlib.pyplot as plt


COLORS = {"Temperature": "#0072B2", "Salinity": "#D55E00"}
MARKERS = {"Temperature": "o", "Salinity": "s"}


def read_grouped(path):
    grouped = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            grouped.setdefault(row["variable"], []).append(row)
    return grouped


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(
            "Usage: plot-forward-convergence.py RESULTS_CSV [OUTPUT_DIRECTORY]"
        )

    results_path = pathlib.Path(sys.argv[1]).resolve()
    output = (
        pathlib.Path(sys.argv[2]).resolve()
        if len(sys.argv) == 3
        else results_path.parent / "figures"
    )
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
        }
    )

    grouped = read_grouped(results_path)
    metrics = [
        (
            "source_nrmse_range",
            "Range-normalized RMSE",
            "bob_forward_normalized_rmse",
            True,
        ),
        (
            "source_p99_absolute_error",
            "99th-percentile absolute error",
            "bob_forward_p99_error",
            True,
        ),
        (
            "source_max_absolute_error",
            "Maximum absolute error",
            "bob_forward_max_error",
            True,
        ),
        (
            "encode_seconds",
            "Forward encode time (s)",
            "bob_forward_encode_time",
            False,
        ),
    ]

    for metric, label, filename, plot_both_fields in metrics:
        fig, axis = plt.subplots(figsize=(4.8, 3.4))
        fields = ("Temperature", "Salinity") if plot_both_fields else ("Temperature",)
        for field in fields:
            rows = sorted(grouped[field], key=lambda row: int(row["control_sites"]))
            axis.plot(
                [int(row["control_sites"]) for row in rows],
                [float(row[metric]) for row in rows],
                marker=MARKERS[field],
                color=COLORS[field],
                label=field,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("# Forward Control Points")
        axis.set_ylabel(label)
        if plot_both_fields:
            axis.legend(frameon=False)
        fig.tight_layout()
        save(fig, output / filename)

    print(output)


if __name__ == "__main__":
    main()
