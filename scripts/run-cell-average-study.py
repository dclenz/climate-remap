#!/usr/bin/env python3
"""Run Phase 1 cell-average vs. pointwise RMSE study across Niskine, Bay of Bengal, and Gulf Stream."""

from __future__ import annotations

import csv
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "cell-average-study"

DOMAINS = {
    "niskine": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_niskine.h5m",
    },
    "bob": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    },
    "gulfstream": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
    },
}

# (domain, nctrl, holdout, cons_weight, cons_tiles)
CASES = [
    ("niskine", (25, 25, 31), 0.0, 0.0, 0),
    ("niskine", (25, 25, 31), 0.1, 0.0, 0),
    ("bob", (25, 25, 25), 0.0, 0.0, 0),
    ("bob", (25, 25, 25), 0.1, 0.0, 0),
    ("bob", (35, 35, 35), 0.0, 0.0, 0),
    ("bob", (35, 35, 35), 0.1, 0.0, 0),
    ("bob", (35, 35, 35), 0.0, 100.0, 4),
    ("gulfstream", (40, 40, 40), 0.0, 0.0, 0),
    ("gulfstream", (40, 40, 40), 0.1, 0.0, 0),
    ("gulfstream", (40, 40, 40), 0.0, 100.0, 4),
]


def find_exe() -> Path:
    prefix = os.environ.get("MFA_REMAP_PATH")
    if not prefix:
        raise RuntimeError("MFA_REMAP_PATH not set; run under `source load-env.sh`.")
    exe = Path(prefix) / "bin" / "remap_loop"
    if not exe.is_file():
        raise RuntimeError(f"Missing executable: {exe}")
    return exe


def parse_log(text: str) -> dict[str, str]:
    out = {}
    m = re.search(r"Cell-average integration.*:\s*([0-9.]+)\s*s\s*\(max partition-of-unity err=([^)]+)\)", text)
    if m:
        out["cell_avg_time_s"] = m.group(1)
        out["max_pou_err"] = m.group(2)
    m = re.search(r"Forward MFA encode time:\s*([0-9.]+)\s*s", text)
    if m:
        out["encode_s"] = m.group(1)
    return out


def run_case(
    exe: Path,
    domain: str,
    nctrl: tuple[int, int, int],
    holdout: float,
    cons_w: float,
    cons_tiles: int,
):
    nctrl_str = f"{nctrl[0]}x{nctrl[1]}x{nctrl[2]}"
    tag = f"{domain}-{nctrl_str}-h{int(round(holdout * 100))}-w{int(round(cons_w))}"
    run_dir = OUT_ROOT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    ca_csv = run_dir / "cell_average_metrics.csv"

    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    cmd = [
        str(exe),
        "--dom_dim", "3",
        "--vars_degree", "2",
        "--vars_nctrl", str(nctrl[0]),
        "--vars_nctrl", str(nctrl[1]),
        "--vars_nctrl", str(nctrl[2]),
        "--regularization", "1",
        "--holdout_fraction", str(holdout),
        "--holdout_seed", "42",
        "--conservation_weight", str(cons_w),
        "--conservation_tiles", str(cons_tiles),
        "--cell_average_metrics", "1",
        "--forward_only", "1",
        "--write_forward_h5m", "0",
        "--serialize_forward", "0",
        "--serialize_reverse", "0",
        "--verbose", "0",
        "--mpasfile", str(DOMAINS[domain]["mpas"]),
        "--romsfile", str(DOMAINS[domain]["roms"]),
    ]

    if not (ca_csv.is_file() and log_path.is_file()):
        print(f"=== Running {tag} ===", flush=True)
        proc = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True)
        log_text = proc.stdout + "\n" + proc.stderr
        log_path.write_text(log_text)
        if proc.returncode != 0:
            raise RuntimeError(f"Run {tag} failed (rc={proc.returncode}); see {log_path}")
    else:
        print(f"=== Reusing {tag} ===", flush=True)
        log_text = log_path.read_text()

    log_info = parse_log(log_text)
    with ca_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    summary_rows = []
    level_rows = []
    eval_scope = "holdout_core" if holdout > 0 else "core"

    for r in rows:
        var_key = "temp" if "temperature" in r["variable"] else "sal"
        if r["level"] == "overall":
            summary_rows.append({
                "domain": domain,
                "nctrl": nctrl_str,
                "holdout_fraction": holdout,
                "cons_weight": cons_w,
                "scope": r["scope"],
                "variable": var_key,
                "count": r["count"],
                "pt_rmse": r["pt_rmse"],
                "pt_vol_rmse": r["pt_vol_rmse"],
                "pt_nrmse": r["pt_nrmse"],
                "pt_p99": r["pt_p99"],
                "pt_max": r["pt_max"],
                "pt_bias": r["pt_bias"],
                "avg_rmse": r["avg_rmse"],
                "avg_vol_rmse": r["avg_vol_rmse"],
                "avg_nrmse": r["avg_nrmse"],
                "avg_p99": r["avg_p99"],
                "avg_max": r["avg_max"],
                "avg_bias": r["avg_bias"],
                "fv_shift_rms": r["fv_shift_rms"],
                "fv_shift_vol_rms": r["fv_shift_vol_rms"],
                "fv_shift_p99": r["fv_shift_p99"],
                "fv_shift_max": r["fv_shift_max"],
                "intracell_std_rms": r["intracell_std_rms"],
                "intracell_std_vol_rms": r["intracell_std_vol_rms"],
                "intracell_std_p99": r["intracell_std_p99"],
                "intracell_std_max": r["intracell_std_max"],
                "quad_diff_dunavant_rms": r["quad_diff_dunavant_rms"],
                "quad_diff_dunavant_max": r["quad_diff_dunavant_max"],
                "quad_diff_tri1_rms": r["quad_diff_tri1_rms"],
                "quad_diff_tri1_max": r["quad_diff_tri1_max"],
                "cell_avg_time_s": log_info.get("cell_avg_time_s", ""),
                "max_pou_err": log_info.get("max_pou_err", ""),
                "encode_s": log_info.get("encode_s", ""),
            })
        elif r["scope"] == eval_scope:
            level_rows.append({
                "domain": domain,
                "nctrl": nctrl_str,
                "holdout_fraction": holdout,
                "cons_weight": cons_w,
                "scope": r["scope"],
                "variable": var_key,
                "level": int(r["level"]),
                "count": int(r["count"]),
                "pt_rmse": r["pt_rmse"],
                "avg_rmse": r["avg_rmse"],
                "fv_shift_rms": r["fv_shift_rms"],
                "intracell_std_rms": r["intracell_std_rms"],
                "quad_diff_dunavant_rms": r["quad_diff_dunavant_rms"],
                "quad_diff_tri1_rms": r["quad_diff_tri1_rms"],
            })

    return summary_rows, level_rows


def main():
    exe = find_exe()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_summary = []
    all_levels = []
    for domain, nctrl, holdout, cons_w, cons_tiles in CASES:
        s_rows, l_rows = run_case(exe, domain, nctrl, holdout, cons_w, cons_tiles)
        all_summary.extend(s_rows)
        all_levels.extend(l_rows)

    summary_csv = OUT_ROOT / "cell_average_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
        w.writeheader()
        w.writerows(all_summary)

    level_csv = OUT_ROOT / "cell_average_by_level.csv"
    with level_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_levels[0].keys()))
        w.writeheader()
        w.writerows(all_levels)

    print(f"\nWrote {len(all_summary)} summary rows -> {summary_csv}")
    print(f"Wrote {len(all_levels)} per-level rows -> {level_csv}")


if __name__ == "__main__":
    main()
