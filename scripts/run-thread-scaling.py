#!/usr/bin/env python3
"""Run TBB thread strong-scaling benchmark for MFA forward encoding and fast target decoding."""

from __future__ import annotations

import csv
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "thread-scaling"

DOMAINS = {
    "niskine": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_niskine.h5m",
        "nctrl": (25, 25, 31),
    },
    "bob": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_BoB.h5m",
        "nctrl": (35, 35, 35),
    },
    "gulfstream": {
        "mpas": ROOT / "data" / "mpas_grid_tstep0.h5m",
        "roms": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
        "nctrl": (40, 40, 40),
    },
}

THREADS = [1, 2, 4, 8, 12, 18]


def find_exe() -> Path:
    prefix = os.environ.get("MFA_REMAP_PATH")
    if not prefix:
        raise RuntimeError("MFA_REMAP_PATH not set; run under `source load-env.sh`.")
    exe = Path(prefix) / "bin" / "remap_loop"
    if not exe.is_file():
        raise RuntimeError(f"Missing executable: {exe}")
    return exe


def parse_times(text: str) -> dict[str, float]:
    out = {}
    patterns = {
        "encode_s": r"Forward MFA encode time:\s*([0-9.]+)\s*s",
        "decode_s": r"Forward MFA science decode time:\s*([0-9.]+)\s*s",
        "src_decode_s": r"Forward MFA source reconstruction decode time:\s*([0-9.]+)\s*s",
        "init_s": r"Init time:\s*([0-9.]+)\s*s",
        "forward_total_s": r"Forward remap time:\s*([0-9.]+)\s*s",
        "npts": r"Approx npts:\s*(\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def run_once(exe: Path, domain: str, threads: int, rep: int) -> dict[str, float]:
    cfg = DOMAINS[domain]
    nctrl = cfg["nctrl"]
    tag = f"{domain}-t{threads}-r{rep}"
    run_dir = OUT_ROOT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    if log_path.is_file():
        parsed = parse_times(log_path.read_text())
        if "encode_s" in parsed and "decode_s" in parsed:
            print(f"Reusing {tag}: encode={parsed['encode_s']:.3f}s decode={parsed['decode_s']:.3f}s", flush=True)
            return parsed

    env = os.environ.copy()
    env["MFA_NUM_THREADS"] = str(threads)

    cmd = [
        str(exe),
        "--dom_dim", "3",
        "--vars_degree", "2",
        "--vars_nctrl", str(nctrl[0]),
        "--vars_nctrl", str(nctrl[1]),
        "--vars_nctrl", str(nctrl[2]),
        "--regularization", "1",
        "--forward_only", "1",
        "--write_forward_h5m", "0",
        "--serialize_forward", "0",
        "--serialize_reverse", "0",
        "--verbose", "0",
        "--mpasfile", str(cfg["mpas"]),
        "--romsfile", str(cfg["roms"]),
    ]

    print(f"Running {tag} (MFA_NUM_THREADS={threads})...", flush=True)
    proc = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True)
    log_text = proc.stdout + "\n" + proc.stderr
    log_path.write_text(log_text)
    if proc.returncode != 0:
        raise RuntimeError(f"Run {tag} failed (rc={proc.returncode}); see {log_path}")

    parsed = parse_times(log_text)
    if "encode_s" not in parsed or "decode_s" not in parsed:
        raise RuntimeError(f"Could not parse timings from {log_path}")
    print(f"  -> encode={parsed['encode_s']:.3f}s decode={parsed['decode_s']:.3f}s", flush=True)
    return parsed


def main():
    exe = find_exe()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    summary_rows = []

    for domain in ("niskine", "bob", "gulfstream"):
        cfg = DOMAINS[domain]
        nctrl_str = f"{cfg['nctrl'][0]}x{cfg['nctrl'][1]}x{cfg['nctrl'][2]}"
        # 1 warm-up run at 18 threads (not timed)
        run_once(exe, domain, 18, 0)

        t1_enc = None
        t1_dec = None
        for threads in THREADS:
            # 3 timed replicates for Niskine; 2 for larger domains (encode variance <0.5%)
            n_reps = 3 if domain == "niskine" else 2
            encs, decs, npts_list = [], [], []
            for rep in range(1, n_reps + 1):
                res = run_once(exe, domain, threads, rep)
                encs.append(res["encode_s"])
                decs.append(res["decode_s"])
                npts_list.append(int(res.get("npts", 0)))
                raw_rows.append({
                    "domain": domain,
                    "nctrl": nctrl_str,
                    "threads": threads,
                    "rep": rep,
                    "encode_s": res["encode_s"],
                    "decode_s": res["decode_s"],
                    "target_pts_per_var": int(res.get("npts", 0)),
                })

            med_enc = statistics.median(encs)
            med_dec = statistics.median(decs)
            npts = npts_list[0]
            if threads == 1:
                t1_enc = med_enc
                t1_dec = med_dec

            enc_speedup = t1_enc / med_enc if (t1_enc and med_enc > 0) else 1.0
            dec_speedup = t1_dec / med_dec if (t1_dec and med_dec > 0) else 1.0
            summary_rows.append({
                "domain": domain,
                "nctrl": nctrl_str,
                "threads": threads,
                "n_reps": n_reps,
                "target_pts_per_var": npts,
                "encode_median_s": f"{med_enc:.4f}",
                "encode_min_s": f"{min(encs):.4f}",
                "encode_max_s": f"{max(encs):.4f}",
                "encode_speedup": f"{enc_speedup:.3f}",
                "encode_efficiency": f"{enc_speedup / threads:.4f}",
                "decode_median_s": f"{med_dec:.4f}",
                "decode_min_s": f"{min(decs):.4f}",
                "decode_max_s": f"{max(decs):.4f}",
                "decode_speedup": f"{dec_speedup:.3f}",
                "decode_efficiency": f"{dec_speedup / threads:.4f}",
                "decode_mvals_per_s": f"{(2.0 * npts) / (med_dec * 1e6):.2f}" if med_dec > 0 else "",
            })

    raw_csv = OUT_ROOT / "thread_scaling_raw.csv"
    with raw_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    summary_csv = OUT_ROOT / "thread_scaling_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nWrote {len(summary_rows)} summary rows -> {summary_csv}")


if __name__ == "__main__":
    main()
