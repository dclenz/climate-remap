#!/usr/bin/env python3
"""Priority 1: Spline degree comparison study (p = 1, 2, 3, 4).

Evaluates accuracy (in-sample core & 10% column holdout), target-space bounds/overshoot,
and fit/decode runtime across spline degrees on Bay of Bengal and Gulf Stream.

Note: MFA's C2 Yeh regularizer (`ConsMatrix` with deriv=2) requires p >= 2,
so p = 1 is evaluated with regularization = 0 (alongside a p = 2, reg = 0 check
for direct unregularized comparison) while p = 2, 3, 4 use regularization = 1.
"""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "p1-degree-study"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "bob": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    "gulfstream": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
}

# (domain, nctrl_tuple, degree, reg, allow_unreg, holdout_frac)
CASES = [
    # Bay of Bengal 25x25x25: full p=1..4 comparison (both full fit and 10% holdout)
    ("bob", (25, 25, 25), 1, 0.0, 1, 0.0),
    ("bob", (25, 25, 25), 2, 0.0, 1, 0.0),
    ("bob", (25, 25, 25), 2, 1.0, 0, 0.0),
    ("bob", (25, 25, 25), 3, 1.0, 0, 0.0),
    ("bob", (25, 25, 25), 4, 1.0, 0, 0.0),
    ("bob", (25, 25, 25), 1, 0.0, 1, 0.1),
    ("bob", (25, 25, 25), 2, 0.0, 1, 0.1),
    ("bob", (25, 25, 25), 2, 1.0, 0, 0.1),
    ("bob", (25, 25, 25), 3, 1.0, 0, 0.1),
    ("bob", (25, 25, 25), 4, 1.0, 0, 0.1),
    # Bay of Bengal 35x35x35: p=1..3 at high-accuracy baseline
    ("bob", (35, 35, 35), 1, 0.0, 1, 0.1),
    ("bob", (35, 35, 35), 2, 1.0, 0, 0.1),
    ("bob", (35, 35, 35), 3, 1.0, 0, 0.1),
    # Gulf Stream 40x40x40: p=1..3 at practical baseline (with 10% holdout)
    ("gulfstream", (40, 40, 40), 1, 0.0, 1, 0.1),
    ("gulfstream", (40, 40, 40), 2, 1.0, 0, 0.1),
    ("gulfstream", (40, 40, 40), 3, 1.0, 0, 0.1),
]


def parse_log_times(log_text: str) -> dict:
    patterns = {
        "init_s": r"Initialization time:\s*([0-9.]+)\s*s",
        "encode_s": r"Forward MFA encode time:\s*([0-9.]+)\s*s",
        "source_decode_s": r"Forward MFA source reconstruction decode time:\s*([0-9.]+)\s*s",
        "target_decode_s": r"Forward MFA science decode time:\s*([0-9.]+)\s*s",
        "forward_total_s": r"Forward remap and H5M time:\s*([0-9.]+)\s*s",
    }
    out = {}
    for key, pat in patterns.items():
        m = re.search(pat, log_text)
        out[key] = float(m.group(1)) if m else float("nan")
    out["solver_warning"] = "WARNING: Least-squares solve failed" in log_text
    return out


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
    if not exe.is_file():
        sys.exit(f"ERROR: Executable not found: {exe}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for domain, nctrl, deg, reg, allow_unreg, holdout in CASES:
        nctrl_str = "x".join(str(x) for x in nctrl)
        reg_str = str(reg).replace(".", "p")
        h_str = f"h{int(round(holdout * 100))}"
        case_dir = OUT_ROOT / f"{domain}-{nctrl_str}-p{deg}-reg{reg_str}-{h_str}"
        case_dir.mkdir(parents=True, exist_ok=True)

        log_path = case_dir / "run.log"
        src_csv = case_dir / "source_reconstruction_metrics.csv"
        tgt_csv = case_dir / "target_field_metrics.csv"

        if not (src_csv.is_file() and tgt_csv.is_file() and log_path.is_file()):
            cmd = [
                str(exe),
                "--dom_dim", "3",
                "--vars_degree", str(deg),
                "--vars_nctrl", str(nctrl[0]),
                "--vars_nctrl", str(nctrl[1]),
                "--vars_nctrl", str(nctrl[2]),
                "--regularization", str(reg),
                "--reverse_regularization", str(reg if reg > 0 else 0),
                "--allow_unregularized", str(allow_unreg),
                "--forward_only", "1",
                "--serialize_forward", "0",
                "--write_forward_h5m", "0",
                "--holdout_fraction", str(holdout),
                "--holdout_seed", "42",
                "--mpasfile", str(MPAS_FILE),
                "--romsfile", str(DOMAINS[domain]),
            ]
            print(f"=== Running {case_dir.name} ===", flush=True)
            env = os.environ.copy()
            env.setdefault("MFA_NUM_THREADS", "18")
            proc = subprocess.run(
                cmd, cwd=case_dir, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            log_path.write_text(proc.stdout)
            if proc.returncode != 0:
                print(f"FAILED ({proc.returncode}): {case_dir.name}", file=sys.stderr)
                print(proc.stdout[-2000:], file=sys.stderr)
                continue
        else:
            print(f"=== Reusing completed {case_dir.name} ===", flush=True)

        times = parse_log_times(log_path.read_text())
        src = read_overall_metrics(src_csv)
        tgt = read_target_metrics(tgt_csv)

        for var in ("temp", "sal"):
            core = src[(var, "core")]
            train = src.get((var, "train_core"))
            ho = src.get((var, "holdout_core"))
            tm = tgt[var]
            summary_rows.append({
                "domain": domain,
                "nctrl": nctrl_str,
                "ctrl_sites": nctrl[0] * nctrl[1] * nctrl[2],
                "degree": deg,
                "regularization": reg,
                "holdout_fraction": holdout,
                "variable": var,
                "core_rmse": core["rmse"],
                "core_nrmse": core["nrmse_range"],
                "core_p99": core["p99_absolute_error"],
                "core_max": core["max_absolute_error"],
                "train_rmse": train["rmse"] if train else "",
                "holdout_rmse": ho["rmse"] if ho else "",
                "holdout_nrmse": ho["nrmse_range"] if ho else "",
                "holdout_p99": ho["p99_absolute_error"] if ho else "",
                "holdout_max": ho["max_absolute_error"] if ho else "",
                "target_min": tm["target_min"],
                "target_max": tm["target_max"],
                "source_min": tm["core_source_min"],
                "source_max": tm["core_source_max"],
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": times["encode_s"],
                "source_decode_s": times["source_decode_s"],
                "target_decode_s": times["target_decode_s"],
                "init_s": times["init_s"],
                "solver_warning": times["solver_warning"],
            })

    summary_path = OUT_ROOT / "degree_study_summary.csv"
    if summary_rows:
        with summary_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Wrote {summary_path} ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
