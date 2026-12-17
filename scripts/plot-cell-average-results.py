#!/usr/bin/env python3
"""Plot Phase 1 comparison of pointwise RMSE vs. exact Green's-theorem cell-average RMSE and intra-cell variation."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CA_DIR = ROOT / "runs" / "cell-average-study"
VK_DIR = ROOT / "runs" / "vertical-knots-study"
FIG_DIR = ROOT / "paper" / "figures"

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#8553A6"


def setup_style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.6,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.8,
    })


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def get_level_depths(domain: str, nctrl: str, roms_path: Path) -> np.ndarray:
    log_path = VK_DIR / f"{domain}-{nctrl}-adaptive-h0" / "run.log"
    text = log_path.read_text()
    m = re.search(r"MPAS mean vertical level parameters:\s*\{([^}]+)\}", text)
    lvl_u = np.array([float(x) for x in m.group(1).strip().split()], dtype=np.float64)
    with h5py.File(roms_path, "r") as h5:
        g = h5["tstt/elements/Quad4/tags"]
        mask = np.asarray(g["ROMS_Mask"][:], dtype=np.int32).reshape(-1) == 1
        bname = "bathymetry" if "bathymetry" in g else "Bathymetry"
        bathy = np.asarray(g[bname][:], dtype=np.float64).reshape(-1)[mask]
        ssh = np.asarray(g["SSH"][:], dtype=np.float64).reshape(-1)[mask]
    min_h = -float(bathy.max())
    max_h = float(ssh.max())
    return -(min_h + lvl_u[::-1] * (max_h - min_h))


def plot_cell_avg_vs_pointwise():
    lvl_rows = read_csv(CA_DIR / "cell_average_by_level.csv")

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.7))
    specs = [
        ("niskine", "25x25x31", ROOT / "data" / "roms_3d_projected_niskine.h5m",
         "Niskine ($25{\\times}25{\\times}31$)\nTemperature ($^\\circ$C)", 3200.0),
        ("bob", "35x35x35", ROOT / "data" / "roms_3d_projected_BoB.h5m",
         "Bay of Bengal ($35^3$)\nTemperature ($^\\circ$C)", 3600.0),
        ("gulfstream", "40x40x40", ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
         "Gulf Stream ($40^3$)\nTemperature ($^\\circ$C)", 5250.0),
    ]

    for idx, (dom, nctrl, rpath, xlabel, zmax) in enumerate(specs):
        ax = axes[idx]
        depths = get_level_depths(dom, nctrl, rpath)
        sub = [
            r for r in lvl_rows
            if r["domain"] == dom and r["nctrl"] == nctrl
            and float(r["holdout_fraction"]) == 0.0 and float(r["cons_weight"]) == 0.0
            and r["variable"] == "temp"
        ]
        sub.sort(key=lambda r: int(r["level"]))
        sub = [r for r in sub if int(r["level"]) < len(depths)]
        ds = [depths[int(r["level"])] for r in sub]
        pt = [max(float(r["pt_rmse"]), 1e-6) for r in sub]
        avg = [max(float(r["avg_rmse"]), 1e-6) for r in sub]
        shift = [max(float(r["fv_shift_rms"]), 1e-6) for r in sub]
        istd = [max(float(r["intracell_std_rms"]), 1e-6) for r in sub]

        ax.plot(pt, ds, color=BLUE, ls="-", lw=1.8, label="Pointwise RMSE ($|\\widehat{f}(\\mathbf{x}_c) - \\bar{y}|$)")
        ax.plot(avg, ds, color=VERMILION, ls="--", lw=1.7, label="Cell-average RMSE ($|\\overline{\\widehat{f}} - \\bar{y}|$)")
        ax.plot(shift, ds, color=TEAL, ls="-.", lw=1.3, label="Curvature shift ($|\\overline{\\widehat{f}} - \\widehat{f}(\\mathbf{x}_c)|$)")
        ax.plot(istd, ds, color=PURPLE, ls=":", lw=1.5, label="Intra-cell std dev ($\\sigma_{\\Omega}$)")

        ax.set_xscale("log")
        ax.set_ylim(zmax, -80.0)
        ax.set_xlabel(xlabel)
        if idx == 0:
            ax.set_ylabel("Depth (m)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=7.8, bbox_to_anchor=(0.51, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    stem = FIG_DIR / "p1_cell_avg_vs_pointwise_depth"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.name}.pdf/.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_cell_avg_vs_pointwise()


if __name__ == "__main__":
    main()
