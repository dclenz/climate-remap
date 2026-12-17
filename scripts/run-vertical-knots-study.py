#!/usr/bin/env python3
"""Run adaptive vs. uniform vertical knots ablation across Niskine, Bay of Bengal, and Gulf Stream."""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "vertical-knots-study"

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

# (domain, nctrl, holdout_frac, write_h5m)
CASES = [
    ("niskine", (25, 25, 17), 0.0, False),
    ("niskine", (25, 25, 31), 0.0, True),
    ("niskine", (25, 25, 31), 0.1, False),
    ("bob", (25, 25, 25), 0.0, False),
    ("bob", (25, 25, 25), 0.1, False),
    ("bob", (35, 35, 35), 0.0, True),
    ("bob", (35, 35, 35), 0.1, False),
    ("gulfstream", (40, 40, 40), 0.0, True),
    ("gulfstream", (40, 40, 40), 0.1, False),
]


def find_exe() -> Path:
    prefix = os.environ.get("MFA_REMAP_PATH")
    if not prefix:
        raise RuntimeError("MFA_REMAP_PATH not set; run under `source load-env.sh`.")
    exe = Path(prefix) / "bin" / "remap_loop"
    if not exe.is_file():
        raise RuntimeError(f"Missing executable: {exe}")
    return exe


def parse_log(text: str) -> dict[str, object]:
    out: dict[str, object] = {}
    m = re.search(r"Forward MFA encode time:\s*([0-9.]+)\s*s", text)
    out["encode_s"] = float(m.group(1)) if m else None
    m = re.search(r"Forward MFA science decode time:\s*([0-9.]+)\s*s", text)
    out["decode_s"] = float(m.group(1)) if m else None
    # Parse knot vector and level params for plotting
    m = re.search(r"Vertical knot vector:\s*\[([^\]]+)\]", text)
    if not m:
        m = re.search(r"Using uniform vertical knots \(\d+ entries\):\s*\[([^\]]+)\]", text)
    out["z_knots"] = m.group(1).strip() if m else ""
    m = re.search(r"MPAS mean vertical level parameters:\s*\[([^\]]+)\]", text)
    out["level_params"] = m.group(1).strip() if m else ""
    return out


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run_case(
    exe: Path,
    domain: str,
    nctrl: tuple[int, int, int],
    holdout: float,
    uniform: bool,
    write_h5m: bool,
) -> tuple[list[dict], list[dict]]:
    knot_mode = "uniform" if uniform else "adaptive"
    nctrl_str = f"{nctrl[0]}x{nctrl[1]}x{nctrl[2]}"
    tag = f"{domain}-{nctrl_str}-{knot_mode}-h{int(round(holdout * 100))}"
    run_dir = OUT_ROOT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    src_csv = run_dir / "source_reconstruction_metrics.csv"
    tgt_csv = run_dir / "target_field_metrics.csv"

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
        "--uniform_vertical_knots", "1" if uniform else "0",
        "--holdout_fraction", str(holdout),
        "--holdout_seed", "42",
        "--forward_only", "1",
        "--write_forward_h5m", "1" if write_h5m else "0",
        "--serialize_forward", "0",
        "--serialize_reverse", "0",
        "--verbose", "1",
        "--mpasfile", str(DOMAINS[domain]["mpas"]),
        "--romsfile", str(DOMAINS[domain]["roms"]),
    ]

    need_run = not (src_csv.is_file() and tgt_csv.is_file() and log_path.is_file())
    if write_h5m and not (run_dir / "forward_remap.h5m").is_file():
        need_run = True

    if need_run:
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
    src_rows = read_csv_rows(src_csv)
    tgt_rows = read_csv_rows(tgt_csv)

    tgt_by_var = {}
    for r in tgt_rows:
        v = "temp" if "temperature" in r["variable"] else "sal"
        tgt_by_var[v] = r

    summary_rows = []
    level_rows = []

    for var_key, var_substr in (("temp", "temperature"), ("sal", "salinity")):
        var_src = [r for r in src_rows if var_substr in r["variable"]]

        def get_row(scope: str, level: str):
            for r in var_src:
                if r["scope"] == scope and r["level"] == level:
                    return r
            return None

        core_all = get_row("core", "overall")
        train_all = get_row("train_core", "overall")
        hold_all = get_row("holdout_core", "overall")

        # Compute upper-ocean (levels 0..24) and deep-ocean (levels >= 25) count-weighted RMSE
        def band_rmse(scope: str, lo: int, hi: int):
            se_sum = 0.0
            n_sum = 0
            for r in var_src:
                if r["scope"] == scope and r["level"] != "overall":
                    lvl = int(r["level"])
                    if lo <= lvl <= hi:
                        cnt = int(r["count"])
                        rmse = float(r["rmse"])
                        se_sum += cnt * rmse * rmse
                        n_sum += cnt
            return (se_sum / n_sum) ** 0.5 if n_sum > 0 else ""

        eval_scope = "holdout_core" if holdout > 0 else "core"
        upper_rmse = band_rmse(eval_scope, 0, 24)
        deep_rmse = band_rmse(eval_scope, 25, 999)

        trow = tgt_by_var.get(var_key, {})
        summary_rows.append({
            "domain": domain,
            "nctrl": nctrl_str,
            "knot_mode": knot_mode,
            "holdout_fraction": holdout,
            "variable": var_key,
            "core_rmse": core_all["rmse"] if core_all else "",
            "core_nrmse": core_all["nrmse_range"] if core_all else "",
            "core_p99": core_all["p99_absolute_error"] if core_all else "",
            "core_max": core_all["max_absolute_error"] if core_all else "",
            "train_rmse": train_all["rmse"] if train_all else "",
            "holdout_rmse": hold_all["rmse"] if hold_all else "",
            "holdout_nrmse": hold_all["nrmse_range"] if hold_all else "",
            "upper_0_24_rmse": upper_rmse,
            "deep_25p_rmse": deep_rmse,
            "target_oor_frac": trow.get("out_of_core_range_fraction", ""),
            "target_max_undershoot": trow.get("max_undershoot", ""),
            "target_max_overshoot": trow.get("max_overshoot", ""),
            "encode_s": log_info["encode_s"],
            "decode_s": log_info["decode_s"],
            "z_knots": log_info["z_knots"],
        })

        for r in var_src:
            if r["scope"] == eval_scope and r["level"] != "overall":
                level_rows.append({
                    "domain": domain,
                    "nctrl": nctrl_str,
                    "knot_mode": knot_mode,
                    "holdout_fraction": holdout,
                    "scope": eval_scope,
                    "variable": var_key,
                    "level": int(r["level"]),
                    "count": int(r["count"]),
                    "rmse": float(r["rmse"]),
                    "p99_abs_error": float(r["p99_absolute_error"]),
                    "max_abs_error": float(r["max_absolute_error"]),
                })

    return summary_rows, level_rows


def main():
    exe = find_exe()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_summary = []
    all_levels = []

    for domain, nctrl, holdout, write_h5m in CASES:
        for uniform in (False, True):
            s_rows, l_rows = run_case(exe, domain, nctrl, holdout, uniform, write_h5m)
            all_summary.extend(s_rows)
            all_levels.extend(l_rows)

    summary_csv = OUT_ROOT / "vertical_knots_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
        w.writeheader()
        w.writerows(all_summary)

    level_csv = OUT_ROOT / "vertical_knots_by_level.csv"
    with level_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_levels[0].keys()))
        w.writeheader()
        w.writerows(all_levels)

    print(f"\nWrote {len(all_summary)} summary rows -> {summary_csv}")
    print(f"Wrote {len(all_levels)} per-level rows -> {level_csv}")


if __name__ == "__main__":
    main()
