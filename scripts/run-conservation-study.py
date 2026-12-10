#!/usr/bin/env python3
"""Soft-conservation weight and tiling sweep across Niskine, Bay of Bengal, and Gulf Stream.

Measures global and tiled wet-volume integral conservation against pointwise
accuracy (in-sample & 10% column holdout), target-space bounds, CG iterations,
and encode runtime.
"""

import csv
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "conservation-study"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "niskine": ROOT / "data" / "roms_3d_projected_niskine.h5m",
    "bob": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    "gulfstream": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
}

# (domain, nctrl, weight, tiles, holdout, write_h5m)
CASES = [
    # --- Niskine 25x25x31 ---
    # Weight sweep at 4x4 tiles (full fit)
    ("niskine", (25, 25, 31), 0.0, 4, 0.0, 0),
    ("niskine", (25, 25, 31), 0.1, 4, 0.0, 0),
    ("niskine", (25, 25, 31), 1.0, 4, 0.0, 0),
    ("niskine", (25, 25, 31), 10.0, 4, 0.0, 0),
    ("niskine", (25, 25, 31), 100.0, 4, 0.0, 0),
    ("niskine", (25, 25, 31), 1000.0, 4, 0.0, 0),
    # Tiling sweep at weight=10
    ("niskine", (25, 25, 31), 10.0, 1, 0.0, 0),
    ("niskine", (25, 25, 31), 10.0, 2, 0.0, 0),
    ("niskine", (25, 25, 31), 10.0, 8, 0.0, 0),
    # 10% column holdout check on Niskine
    ("niskine", (25, 25, 31), 0.0, 4, 0.1, 0),
    ("niskine", (25, 25, 31), 1.0, 4, 0.1, 0),
    ("niskine", (25, 25, 31), 10.0, 4, 0.1, 0),
    ("niskine", (25, 25, 31), 100.0, 4, 0.1, 0),

    # --- Bay of Bengal 25x25x25 ---
    # Weight sweep at 4x4 tiles (full fit)
    ("bob", (25, 25, 25), 0.0, 4, 0.0, 0),
    ("bob", (25, 25, 25), 0.1, 4, 0.0, 0),
    ("bob", (25, 25, 25), 1.0, 4, 0.0, 0),
    ("bob", (25, 25, 25), 10.0, 4, 0.0, 0),
    ("bob", (25, 25, 25), 100.0, 4, 0.0, 0),
    ("bob", (25, 25, 25), 1000.0, 4, 0.0, 0),
    # Tiling sweep at weight=10 (plus w=0 baseline at tiles=8 to compare tile-level error)
    ("bob", (25, 25, 25), 0.0, 8, 0.0, 0),
    ("bob", (25, 25, 25), 10.0, 1, 0.0, 0),
    ("bob", (25, 25, 25), 10.0, 2, 0.0, 0),
    ("bob", (25, 25, 25), 10.0, 8, 0.0, 0),
    # 10% column holdout check on BoB 25^3
    ("bob", (25, 25, 25), 0.0, 4, 0.1, 0),
    ("bob", (25, 25, 25), 1.0, 4, 0.1, 0),
    ("bob", (25, 25, 25), 10.0, 4, 0.1, 0),
    ("bob", (25, 25, 25), 100.0, 4, 0.1, 0),

    # --- Bay of Bengal 35x35x35 (save H5M at w=0 and w=100 for ROMS-side inventory check) ---
    ("bob", (35, 35, 35), 0.0, 4, 0.0, 1),
    ("bob", (35, 35, 35), 1.0, 4, 0.0, 0),
    ("bob", (35, 35, 35), 10.0, 4, 0.0, 0),
    ("bob", (35, 35, 35), 100.0, 4, 0.0, 1),

    # --- Gulf Stream 40x40x40 ---
    ("gulfstream", (40, 40, 40), 0.0, 4, 0.0, 0),
    ("gulfstream", (40, 40, 40), 1.0, 4, 0.0, 0),
    ("gulfstream", (40, 40, 40), 10.0, 4, 0.0, 0),
    ("gulfstream", (40, 40, 40), 100.0, 4, 0.0, 0),
    ("gulfstream", (40, 40, 40), 10.0, 1, 0.0, 0),
    ("gulfstream", (40, 40, 40), 10.0, 8, 0.0, 0),
    ("gulfstream", (40, 40, 40), 0.0, 8, 0.0, 0),
]


def parse_log(log_text: str) -> dict:
    pats = {
        "init_s": r"Initialization time:\s*([0-9.]+)\s*s",
        "encode_s": r"Forward MFA encode time:\s*([0-9.]+)\s*s",
        "target_decode_s": r"Forward MFA science decode time:\s*([0-9.]+)\s*s",
        "cg_iters_temp": r"Conservation CG field 0:\s*iterations=(\d+)",
        "cg_iters_sal": r"Conservation CG field 1:\s*iterations=(\d+)",
    }
    res = {}
    for k, p in pats.items():
        m = re.search(p, log_text)
        if m:
            res[k] = int(m.group(1)) if k.startswith("cg_") else float(m.group(1))
        else:
            res[k] = "" if k.startswith("cg_") else float("nan")
    return res


def read_overall_metrics(csv_path: Path) -> dict:
    rows = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["level"] == "overall":
                var = "temp" if "temperature" in row["variable"] else "sal"
                rows[(var, row["scope"])] = row
    return rows


def read_target_metrics(csv_path: Path) -> dict:
    rows = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            var = "temp" if "temperature" in row["variable"] else "sal"
            rows[var] = row
    return rows


def read_conservation_metrics(csv_path: Path) -> dict:
    """Aggregate global and tile-level conservation metrics per variable."""
    by_var = {"temp": {"global": None, "tiles": []}, "sal": {"global": None, "tiles": []}}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            var = "temp" if "temperature" in row["field"] else "sal"
            if row["patch"] == "global":
                by_var[var]["global"] = row
            else:
                by_var[var]["tiles"].append(row)

    summary = {}
    for var, data in by_var.items():
        g = data["global"]
        tiles = data["tiles"]
        g_mesh = float(g["mesh_integral"])
        g_int_err = float(g["integral_error"])
        g_mean_err = float(g["mean_error"])
        g_rel_err = abs(g_int_err) / abs(g_mesh) if g_mesh != 0 else float("nan")

        if tiles:
            vols = [float(t["wet_volume"]) for t in tiles]
            merrs = [float(t["mean_error"]) for t in tiles]
            tot_vol = sum(vols)
            tile_rms_vol = math.sqrt(sum(v * e * e for v, e in zip(vols, merrs)) / tot_vol)
            tile_rms_unw = math.sqrt(sum(e * e for e in merrs) / len(merrs))
            tile_max_abs = max(abs(e) for e in merrs)
        else:
            tile_rms_vol = abs(g_mean_err)
            tile_rms_unw = abs(g_mean_err)
            tile_max_abs = abs(g_mean_err)

        summary[var] = {
            "n_wet_tiles": len(tiles) if tiles else 1,
            "global_wet_volume": float(g["wet_volume"]),
            "global_mean_err": g_mean_err,
            "global_abs_mean_err": abs(g_mean_err),
            "global_rel_integral_err": g_rel_err,
            "tile_vol_rms_mean_err": tile_rms_vol,
            "tile_unw_rms_mean_err": tile_rms_unw,
            "tile_max_abs_mean_err": tile_max_abs,
        }
    return summary


def main():
    mfa_remap_path = os.environ.get("MFA_REMAP_PATH")
    if not mfa_remap_path:
        sys.exit("ERROR: Activate environment first (source load-env.sh).")
    exe = Path(mfa_remap_path) / "bin" / "remap_loop"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    summary_rows = []
    for domain, nctrl, weight, tiles, holdout, write_h5m in CASES:
        nctrl_str = "x".join(str(x) for x in nctrl)
        w_str = str(weight).replace(".", "p")
        h_str = f"h{int(round(holdout * 100))}"
        case_dir = OUT_ROOT / f"{domain}-{nctrl_str}-w{w_str}-t{tiles}-{h_str}"
        case_dir.mkdir(parents=True, exist_ok=True)

        log_path = case_dir / "run.log"
        src_csv = case_dir / "source_reconstruction_metrics.csv"
        tgt_csv = case_dir / "target_field_metrics.csv"
        cons_csv = case_dir / "conservation_metrics.csv"

        if not (src_csv.is_file() and tgt_csv.is_file() and cons_csv.is_file() and log_path.is_file()):
            cmd = [
                str(exe),
                "--dom_dim", "3",
                "--vars_degree", "2",
                "--vars_nctrl", str(nctrl[0]),
                "--vars_nctrl", str(nctrl[1]),
                "--vars_nctrl", str(nctrl[2]),
                "--regularization", "1",
                "--conservation_weight", str(weight),
                "--conservation_tiles", str(tiles),
                "--forward_only", "1",
                "--serialize_forward", "0",
                "--write_forward_h5m", str(write_h5m),
                "--holdout_fraction", str(holdout),
                "--holdout_seed", "42",
                "--mpasfile", str(MPAS_FILE),
                "--romsfile", str(DOMAINS[domain]),
            ]
            print(f"=== Running {case_dir.name} ===", flush=True)
            proc = subprocess.run(
                cmd, cwd=case_dir, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            log_path.write_text(proc.stdout)
            if proc.returncode != 0:
                print(f"FAILED ({proc.returncode}): {case_dir.name}", file=sys.stderr)
                print(proc.stdout[-1500:], file=sys.stderr)
                continue
        else:
            print(f"=== Reusing {case_dir.name} ===", flush=True)

        log_info = parse_log(log_path.read_text())
        src = read_overall_metrics(src_csv)
        tgt = read_target_metrics(tgt_csv)
        cons = read_conservation_metrics(cons_csv)

        for var in ("temp", "sal"):
            core = src[(var, "core")]
            train = src.get((var, "train_core"))
            ho = src.get((var, "holdout_core"))
            tm = tgt[var]
            cm = cons[var]
            core_range = float(core["original_max"]) - float(core["original_min"])
            summary_rows.append({
                "domain": domain,
                "nctrl": nctrl_str,
                "weight": weight,
                "tiles_per_axis": tiles,
                "n_wet_tiles": cm["n_wet_tiles"],
                "holdout_fraction": holdout,
                "variable": var,
                "global_mean_err": cm["global_mean_err"],
                "global_abs_mean_err": cm["global_abs_mean_err"],
                "global_mean_err_pct_range": 100.0 * cm["global_abs_mean_err"] / core_range,
                "global_rel_integral_err": cm["global_rel_integral_err"],
                "tile_vol_rms_mean_err": cm["tile_vol_rms_mean_err"],
                "tile_max_abs_mean_err": cm["tile_max_abs_mean_err"],
                "core_rmse": core["rmse"],
                "core_nrmse": core["nrmse_range"],
                "core_p99": core["p99_absolute_error"],
                "core_max": core["max_absolute_error"],
                "train_rmse": train["rmse"] if train else "",
                "holdout_rmse": ho["rmse"] if ho else "",
                "holdout_nrmse": ho["nrmse_range"] if ho else "",
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": log_info["encode_s"],
                "target_decode_s": log_info["target_decode_s"],
                "cg_iters": log_info["cg_iters_temp"] if var == "temp" else log_info["cg_iters_sal"],
            })

    summary_path = OUT_ROOT / "conservation_study_summary.csv"
    if summary_rows:
        with summary_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Wrote {summary_path} ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
