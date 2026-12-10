#!/usr/bin/env python3
"""Priority 1: Direct out-of-sample (10% MPAS column holdout) validation across
all three domains + Bay of Bengal round-trip cross-check.
"""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "p1-holdout-study"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "niskine": ROOT / "data" / "roms_3d_projected_niskine.h5m",
    "bob": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    "gulfstream": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
}

# (domain, nctrl, seeds)
HOLDOUT_CASES = [
    ("niskine", (17, 17, 25), [42, 43, 44]),
    ("niskine", (25, 25, 31), [42, 43, 44]),
    ("bob", (17, 17, 17), [42, 43, 44]),
    ("bob", (25, 25, 25), [42, 43, 44]),
    ("bob", (35, 35, 35), [42, 43, 44]),
    ("gulfstream", (20, 20, 40), [42, 43, 44]),
    ("gulfstream", (40, 40, 40), [42, 43, 44]),
    ("gulfstream", (60, 40, 40), [42]),
]

# Full round-trip cross-checks: (domain, fwd_nctrl, rev_nctrl)
ROUNDTRIP_CASES = [
    ("niskine", (25, 25, 31), (25, 25, 55)),
    ("bob", (25, 25, 25), (35, 35, 45)),
    ("bob", (35, 35, 35), (35, 35, 55)),
]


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


def main():
    mfa_remap_path = os.environ.get("MFA_REMAP_PATH")
    if not mfa_remap_path:
        sys.exit("ERROR: Activate environment first (source load-env.sh).")
    exe = Path(mfa_remap_path) / "bin" / "remap_loop"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    ho_rows = []
    for domain, nctrl, seeds in HOLDOUT_CASES:
        nctrl_str = "x".join(str(x) for x in nctrl)
        for seed in seeds:
            case_dir = OUT_ROOT / f"holdout-{domain}-{nctrl_str}-s{seed}"
            case_dir.mkdir(parents=True, exist_ok=True)
            log_path = case_dir / "run.log"
            src_csv = case_dir / "source_reconstruction_metrics.csv"
            tgt_csv = case_dir / "target_field_metrics.csv"
            if not (src_csv.is_file() and tgt_csv.is_file()):
                cmd = [
                    str(exe),
                    "--dom_dim", "3",
                    "--vars_degree", "2",
                    "--vars_nctrl", str(nctrl[0]),
                    "--vars_nctrl", str(nctrl[1]),
                    "--vars_nctrl", str(nctrl[2]),
                    "--regularization", "1",
                    "--forward_only", "1",
                    "--serialize_forward", "0",
                    "--write_forward_h5m", "0",
                    "--holdout_fraction", "0.1",
                    "--holdout_seed", str(seed),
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
                    continue
            else:
                print(f"=== Reusing {case_dir.name} ===", flush=True)

            src = read_overall_metrics(src_csv)
            tgt = read_target_metrics(tgt_csv)
            for var in ("temp", "sal"):
                tr = src[(var, "train_core")]
                ho = src[(var, "holdout_core")]
                co = src[(var, "core")]
                tm = tgt[var]
                ho_rows.append({
                    "domain": domain,
                    "nctrl": nctrl_str,
                    "seed": seed,
                    "variable": var,
                    "train_count": tr["count"],
                    "train_rmse": tr["rmse"],
                    "train_nrmse": tr["nrmse_range"],
                    "holdout_count": ho["count"],
                    "holdout_rmse": ho["rmse"],
                    "holdout_nrmse": ho["nrmse_range"],
                    "holdout_p99": ho["p99_absolute_error"],
                    "holdout_max": ho["max_absolute_error"],
                    "core_rmse": co["rmse"],
                    "target_oor_frac": tm["out_of_range_fraction"],
                    "target_max_undershoot": tm["max_undershoot"],
                    "target_max_overshoot": tm["max_overshoot"],
                })

    ho_csv = OUT_ROOT / "holdout_summary.csv"
    if ho_rows:
        with ho_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ho_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ho_rows)
        print(f"Wrote {ho_csv} ({len(ho_rows)} rows)")

    rt_rows = []
    for domain, fwd, rev in ROUNDTRIP_CASES:
        fwd_str = "x".join(str(x) for x in fwd)
        rev_str = "x".join(str(x) for x in rev)
        case_dir = OUT_ROOT / f"roundtrip-{domain}-fwd{fwd_str}-rev{rev_str}"
        case_dir.mkdir(parents=True, exist_ok=True)
        log_path = case_dir / "run.log"
        rt_csv = case_dir / "roundtrip_metrics.csv"
        dec_csv = case_dir / "error_decomposition_metrics.csv"
        if not (rt_csv.is_file() and dec_csv.is_file()):
            cmd = [
                str(exe),
                "--dom_dim", "3",
                "--vars_degree", "2",
                "--vars_nctrl", str(fwd[0]),
                "--vars_nctrl", str(fwd[1]),
                "--vars_nctrl", str(fwd[2]),
                "--reverse_vars_degree", "2",
                "--reverse_vars_nctrl", str(rev[0]),
                "--reverse_vars_nctrl", str(rev[1]),
                "--reverse_vars_nctrl", str(rev[2]),
                "--regularization", "1",
                "--reverse_regularization", "1",
                "--forward_only", "0",
                "--serialize_forward", "0",
                "--serialize_reverse", "0",
                "--write_forward_h5m", "0",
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
                continue
        else:
            print(f"=== Reusing {case_dir.name} ===", flush=True)

        rt_overall = {}
        with rt_csv.open() as f:
            for row in csv.DictReader(f):
                if row["level"] == "overall":
                    var = "temp" if "temperature" in row["variable"] else "sal"
                    rt_overall[var] = row
        dec_map = {}
        with dec_csv.open() as f:
            for row in csv.DictReader(f):
                var = "temp" if "temperature" in row["variable"] else "sal"
                dec_map[(var, row["component"])] = row
        for var in ("temp", "sal"):
            rt = rt_overall[var]
            fw = dec_map[(var, "forward")]
            rp = dec_map[(var, "reverse_proxy")]
            rt_rows.append({
                "domain": domain,
                "fwd_nctrl": fwd_str,
                "rev_nctrl": rev_str,
                "variable": var,
                "eligible_count": rt["count"],
                "roundtrip_rmse": rt["rmse"],
                "roundtrip_nrmse": rt["nrmse_range"],
                "roundtrip_p99": rt["p99_absolute_error"],
                "roundtrip_max": rt["max_absolute_error"],
                "forward_eligible_rmse": fw["rmse"],
                "reverse_proxy_rmse": rp["rmse"],
                "reverse_to_forward_ratio": float(rp["rmse"]) / float(fw["rmse"]),
            })

    rt_out = OUT_ROOT / "roundtrip_crosscheck_summary.csv"
    if rt_rows:
        with rt_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rt_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rt_rows)
        print(f"Wrote {rt_out} ({len(rt_rows)} rows)")


if __name__ == "__main__":
    main()
