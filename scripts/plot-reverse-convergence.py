#!/usr/bin/env python3

import csv
import pathlib
import sys

import matplotlib.pyplot as plt


SHORT_NAMES = {
    "timeDaily_avg_activeTracers_temperature_3d": "Temperature",
    "timeDaily_avg_activeTracers_salinity_3d": "Salinity",
}
COLORS = {"Temperature": "#0072B2", "Salinity": "#D55E00"}
MARKERS = {"Temperature": "o", "Salinity": "s"}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def grouped(rows):
    result = {}
    for row in rows:
        result.setdefault(SHORT_NAMES.get(row["variable"], row["variable"]), []).append(row)
    return result


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: plot-reverse-convergence.py RESULTS_DIRECTORY [OUTPUT_DIRECTORY]")
    root = pathlib.Path(sys.argv[1]).resolve()
    output = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else root / "figures"
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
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
    })

    summary_rows = read_csv(root / "niskine_reverse_fidelity_results.csv")
    summary = grouped(summary_rows)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
    metrics = [
        ("nrmse_range", "Range-normalized RMSE"),
        ("p99_absolute_error", "99th-percentile absolute error"),
        ("max_absolute_error", "Maximum absolute error"),
        ("reverse_encode_seconds", "Reverse encode time (s)"),
    ]
    selected_sites = None
    for axis, (metric, label) in zip(axes.flat, metrics):
        for field, rows in summary.items():
            rows = [row for row in rows if row["family"] == "isotropic"]
            rows.sort(key=lambda row: int(row["control_sites"]))
            axis.plot(
                [int(row["control_sites"]) for row in rows],
                [float(row[metric]) for row in rows],
                marker=MARKERS[field], color=COLORS[field], label=field,
            )
        vertical = [
            row for row in summary["Temperature"]
            if row["controls"] == "25x25x55"
        ]
        if vertical:
            selected_sites = int(vertical[0]["control_sites"])
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylabel(label)
        if selected_sites:
            axis.axvline(selected_sites, color="0.45", ls="--", lw=1)
    for axis in axes[-1]:
        axis.set_xlabel("Reverse control sites")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Niskine reverse-fidelity convergence")
    fig.tight_layout()
    save(fig, output / "niskine_reverse_convergence")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for axis, field in zip(axes, ("Temperature", "Salinity")):
        rows = summary[field]
        forward_level = float(rows[0]["forward_component_nrmse_range"])
        axis.axhline(
            forward_level, color="#009E73", lw=1.6, label="Forward component"
        )
        for family_name, style, marker in (
            ("isotropic", "-", "o"),
            ("vertical", "--", "s"),
        ):
            family_rows = [row for row in rows if row["family"] == family_name]
            family_rows.sort(key=lambda row: int(row["control_sites"]))
            axis.plot(
                [int(row["control_sites"]) for row in family_rows],
                [float(row["reverse_proxy_nrmse_range"]) for row in family_rows],
                ls=style, marker=marker, color="#CC79A7",
                label=f"Reverse component ({family_name})",
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(field)
        axis.set_xlabel("Reverse control sites")
        axis.set_ylabel("Range-normalized RMSE")
        if selected_sites:
            axis.axvline(selected_sites, color="0.45", ls=":", lw=1)
    axes[0].legend(frameon=False)
    fig.suptitle("Round-trip error decomposition on eligible source points")
    fig.tight_layout()
    save(fig, output / "niskine_reverse_error_decomposition")

    per_level = {}
    for row in read_csv(root / "niskine_reverse_fidelity_levels.csv"):
        per_level.setdefault(row["controls"], {}).setdefault(
            SHORT_NAMES.get(row["variable"], row["variable"]), []).append(row)
    selected = ["25x25x25", "35x35x35", "25x25x55"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for axis, field in zip(axes, ("Temperature", "Salinity")):
        for controls in selected:
            rows = per_level[controls][field]
            rows.sort(key=lambda row: int(row["level"]))
            axis.plot(
                [int(row["level"]) for row in rows],
                [float(row["rmse"]) for row in rows],
                label=controls,
            )
        axis.set_title(field)
        axis.set_xlabel("MPAS-Ocean vertical level")
        axis.set_ylabel("Round-trip RMSE")
        axis.set_yscale("log")
    axes[0].legend(title="Reverse controls", frameon=False)
    fig.suptitle("Vertical distribution of Niskine round-trip error")
    fig.tight_layout()
    save(fig, output / "niskine_reverse_error_by_level")

    print(output)


if __name__ == "__main__":
    main()
