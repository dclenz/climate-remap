#!/usr/bin/env python3
"""Priority 1: Clean fast-decoder runtime benchmarks (1 warm-up + 3 timed replicates)
across Niskine, Bay of Bengal, and Gulf Stream.

Retains one forward_remap.h5m per headline configuration for spatial visualizations.
"""

import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "p1-runtime-bench"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "niskine": (ROOT / "data" / "roms_3d_projected_niskine.h5m", 2_186_800),
    "bob": (ROOT / "data" / "roms_3d_projected_BoB.h5m", 6_892_100),
    "gulfstream": (ROOT / "data" / "roms_3d_projected_GulfStream.h5m", 34_134_100),
}

# (domain, nctrl, keep_h5m)
CASES = [
    ("niskine", (25, 25, 31), True),
    ("bob", (25, 25, 25), False),
    ("bob", (35, 35, 35), True),
    ("gulfstream", (20, 20, 40), False),
    ("gulfstream", (40, 40, 40), True),
    ("gulfstream", (60, 40, 40), False),
]

REPEATS = 4  # rep 0 = warm-up, reps 1..3 = timed


def parse_times(log_text: str) -> dict:
    pats = {
        "init_s": r"Initialization time:\s*([0-9.]+)\s*s",
        "encode_s": r"Forward MFA encode time:\s*([0-9.]+)\s*s",
        "source_decode_s": r"Forward MFA source reconstruction decode time:\s*([0-9.]+)\s*s",
        "target_decode_s": r"Forward MFA science decode time:\s*([0-9.]+)\s*s",
        "h5m_write_s": r"Forward H5M write time:\s*([0-9.]+)\s*s",
        "forward_total_s": r"Forward remap and H5M time:\s*([0-9.]+)\s*s",
    }
    res = {}
    for k, p in pats.items():
        m = re.search(p, log_text)
        res[k] = float(m.group(1)) if m else float("nan")
    res["app_total_s"] = res["init_s"] + res["forward_total_s"]
    res["compute_total_s"] = res["encode_s"] + res["target_decode_s"]
    return res


def main():
    mfa_remap_path = os.environ.get("MFA_REMAP_PATH")
    if not mfa_remap_path:
        sys.exit("ERROR: Activate environment first (source load-env.sh).")
    exe = Path(mfa_remap_path) / "bin" / "remap_loop"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    raw_rows = []
    agg_rows = []

    for domain, nctrl, keep_h5m in CASES:
        roms_file, n_target_pts = DOMAINS[domain]
        nctrl_str = "x".join(str(x) for x in nctrl)
        timed = []

        for rep in range(REPEATS):
            rep_dir = OUT_ROOT / f"{domain}-{nctrl_str}" / f"rep{rep}"
            rep_dir.mkdir(parents=True, exist_ok=True)
            log_path = rep_dir / "run.log"
            # Write H5M on every rep to measure realistic H5M I/O, then delete on non-kept reps to save disk
            if not log_path.is_file():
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
                    "--write_forward_h5m", "1",
                    "--mpasfile", str(MPAS_FILE),
                    "--romsfile", str(roms_file),
                ]
                print(f"=== Running {domain}-{nctrl_str} rep {rep} ===", flush=True)
                proc = subprocess.run(
                    cmd, cwd=rep_dir, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                log_path.write_text(proc.stdout)
                if proc.returncode != 0:
                    print(f"FAILED ({proc.returncode}): {domain}-{nctrl_str} rep {rep}", file=sys.stderr)
                    continue
                h5m_file = rep_dir / "forward_remap.h5m"
                if h5m_file.is_file() and not (keep_h5m and rep == REPEATS - 1):
                    h5m_file.unlink()
            else:
                print(f"=== Reusing {domain}-{nctrl_str} rep {rep} ===", flush=True)

            t = parse_times(log_path.read_text())
            t_row = {
                "domain": domain,
                "nctrl": nctrl_str,
                "ctrl_sites": nctrl[0] * nctrl[1] * nctrl[2],
                "target_pts_per_var": n_target_pts,
                "rep": rep,
                "is_warmup": rep == 0,
                **t,
            }
            raw_rows.append(t_row)
            if rep > 0:
                timed.append(t)

        if timed:
            row = {
                "domain": domain,
                "nctrl": nctrl_str,
                "ctrl_sites": nctrl[0] * nctrl[1] * nctrl[2],
                "target_pts_per_var": n_target_pts,
                "n_reps": len(timed),
            }
            for k in ("init_s", "encode_s", "source_decode_s", "target_decode_s", "h5m_write_s", "compute_total_s", "app_total_s"):
                vals = [x[k] for x in timed]
                row[f"{k}_median"] = statistics.median(vals)
                row[f"{k}_min"] = min(vals)
                row[f"{k}_max"] = max(vals)
            # Throughput counts 2 variables decoded at n_target_pts each (or report per-var and total)
            med_dec = row["target_decode_s_median"]
            row["target_decode_Mpts_per_s_total2vars"] = (2 * n_target_pts / 1e6) / med_dec if med_dec > 0 else float("nan")
            agg_rows.append(row)

    with (OUT_ROOT / "runtime_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    with (OUT_ROOT / "runtime_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    print(f"Wrote {OUT_ROOT / 'runtime_summary.csv'} ({len(agg_rows)} rows)")


if __name__ == "__main__":
    main()
