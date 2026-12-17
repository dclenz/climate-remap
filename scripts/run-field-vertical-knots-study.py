#!/usr/bin/env python3
"""Benchmark field-adaptive (curvature/gradient-weighted) vertical knots against
the level-index adaptive baseline across Niskine, Bay of Bengal, and Gulf Stream.

Runs into runs/field-vertical-knots-study/cases/<key>/ (resumable), reuses the
exact level-adaptive baselines from runs/paper-forward-cell-avg/cases/, and
writes summary CSVs to paper/experiments/field_vertical_knots_summary.csv.
"""

from __future__ import annotations

import csv
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "field-vertical-knots-study"
CASES_DIR = OUT_ROOT / "cases"
BASE_CASES_DIR = ROOT / "runs" / "paper-forward-cell-avg" / "cases"
EXP_DIR = ROOT / "paper" / "experiments"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "niskine": ROOT / "data" / "roms_3d_projected_niskine.h5m",
    "bob": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    "gulfstream": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
}

BANDS = [
    ("top_0_9", 0, 9),
    ("upper_10_24", 10, 24),
    ("mid_25_44", 25, 44),
    ("deep_45p", 45, 999),
]


@dataclass(frozen=True)
class FieldKnotCase:
    group: str
    domain: str
    nctrl: tuple[int, int, int]
    holdout: float = 0.0
    field_knots: bool = True
    gamma: float = 0.65
    floor: float = 0.10
    cap: float = 0.95
    seed: int = 42

    @property
    def nctrl_str(self) -> str:
        return f"{self.nctrl[0]}x{self.nctrl[1]}x{self.nctrl[2]}"

    @property
    def base_key(self) -> str:
        h_s = f"h{int(round(self.holdout * 100))}"
        return f"{self.domain}-{self.nctrl_str}-p2-reg1-adapt-{h_s}-s{self.seed}-w0-t0"

    @property
    def key(self) -> str:
        h_s = f"h{int(round(self.holdout * 100))}"
        if not self.field_knots:
            return f"{self.domain}-{self.nctrl_str}-p2-reg1-leveladapt-compat-{h_s}-s{self.seed}"
        g_s = f"{self.gamma:g}".replace(".", "p")
        f_s = f"{self.floor:g}".replace(".", "p")
        c_s = f"{self.cap:g}".replace(".", "p")
        return f"{self.domain}-{self.nctrl_str}-p2-reg1-field-g{g_s}-f{f_s}-c{c_s}-{h_s}-s{self.seed}"


def build_cases() -> list[FieldKnotCase]:
    cases: list[FieldKnotCase] = []

    # 1. Backward compatibility sanity check (field_knots=False)
    cases.append(FieldKnotCase("compat", "bob", (25, 25, 25), holdout=0.0, field_knots=False))

    # 2. Hyperparameter sensitivity on BoB 35^3 (h0 and h10)
    for gamma, floor, cap in [
        (0.50, 0.15, 0.90),
        (0.65, 0.10, 0.95),
        (1.00, 0.05, 0.95),
        (1.00, 0.02, 0.98),
    ]:
        for h in (0.0, 0.1):
            cases.append(FieldKnotCase("bob35_sweep", "bob", (35, 35, 35), holdout=h,
                                       gamma=gamma, floor=floor, cap=cap))

    # 3. Cross-domain core + 10% holdout (default + stronger)
    for dom, nctrl in [
        ("niskine", (25, 25, 31)),
        ("bob", (25, 25, 25)),
        ("bob", (35, 35, 35)),
        ("gulfstream", (40, 40, 40)),
    ]:
        for gamma, floor, cap in [(0.65, 0.10, 0.95), (1.00, 0.05, 0.95)]:
            for h in (0.0, 0.1):
                cases.append(FieldKnotCase("cross_domain", dom, nctrl, holdout=h,
                                           gamma=gamma, floor=floor, cap=cap))

    # 4. BoB isotropic convergence sweep (7^3 .. 45^3)
    for n in (7, 11, 17, 25, 35, 45):
        for gamma, floor, cap in [(0.65, 0.10, 0.95), (1.00, 0.05, 0.95)]:
            cases.append(FieldKnotCase("bob_conv", "bob", (n, n, n), holdout=0.0,
                                       gamma=gamma, floor=floor, cap=cap))

    # Deduplicate by key while preserving group list
    return cases


def find_exe() -> Path:
    prefix = os.environ.get("MFA_REMAP_PATH")
    if not prefix:
        sys.exit("ERROR: MFA_REMAP_PATH not set; run under `source load-env.sh`.")
    exe = Path(prefix) / "bin" / "remap_loop"
    if not exe.is_file():
        sys.exit(f"ERROR: Missing executable: {exe}")
    return exe


def case_complete(case_dir: Path) -> bool:
    needed = [
        case_dir / "run.log",
        case_dir / "source_reconstruction_metrics.csv",
        case_dir / "target_field_metrics.csv",
        case_dir / "cell_average_metrics.csv",
    ]
    return all(p.is_file() and p.stat().st_size > 0 for p in needed)


def run_case(exe: Path, spec: FieldKnotCase, idx: int, total: int) -> Path:
    case_dir = CASES_DIR / spec.key
    case_dir.mkdir(parents=True, exist_ok=True)
    if case_complete(case_dir):
        print(f"[{idx:2d}/{total}] Reusing {spec.key}", flush=True)
        return case_dir

    cmd = [
        str(exe),
        "--dom_dim", "3",
        "--vars_degree", "2",
        "--vars_nctrl", str(spec.nctrl[0]),
        "--vars_nctrl", str(spec.nctrl[1]),
        "--vars_nctrl", str(spec.nctrl[2]),
        "--regularization", "1",
        "--reverse_regularization", "1",
        "--allow_unregularized", "0",
        "--uniform_vertical_knots", "0",
        "--field_vertical_knots", "1" if spec.field_knots else "0",
        "--field_knot_gamma", str(spec.gamma),
        "--field_knot_floor", str(spec.floor),
        "--field_knot_cap", str(spec.cap),
        "--holdout_fraction", str(spec.holdout),
        "--holdout_seed", str(spec.seed),
        "--forward_only", "1",
        "--serialize_forward", "0",
        "--serialize_reverse", "0",
        "--write_forward_h5m", "0",
        "--cell_average_metrics", "1",
        "--mpasfile", str(MPAS_FILE),
        "--romsfile", str(DOMAINS[spec.domain]),
    ]

    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    t0 = time.monotonic()
    print(f"[{idx:2d}/{total}] Running {spec.key} ...", flush=True)
    proc = subprocess.run(
        cmd, cwd=case_dir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (case_dir / "run.log").write_text(proc.stdout)
    dt = time.monotonic() - t0
    if proc.returncode != 0 or not case_complete(case_dir):
        print(f"ERROR: {spec.key} failed (rc={proc.returncode}, {dt:.1f}s)", file=sys.stderr)
        print(proc.stdout[-2000:], file=sys.stderr)
        sys.exit(1)
    print(f"[{idx:2d}/{total}] Done {spec.key} in {dt:.1f}s", flush=True)
    return case_dir


def parse_metrics(case_dir: Path, scope: str) -> dict[str, dict]:
    """Parse overall and depth-band metrics for temperature and salinity."""
    cam_path = case_dir / "cell_average_metrics.csv"
    tfm_path = case_dir / "target_field_metrics.csv"
    log_text = (case_dir / "run.log").read_text()

    m_enc = re.search(r"Forward MFA encode time:\s*([0-9.eE+-]+)\s*s", log_text)
    encode_s = float(m_enc.group(1)) if m_enc else float("nan")

    # Parse target OOR
    oor = {}
    with tfm_path.open() as f:
        for row in csv.DictReader(f):
            v = "temp" if "temperature" in row["variable"] else "sal"
            oor[v] = {
                "oor_frac": float(row["out_of_range_fraction"]),
                "max_under": float(row["max_undershoot"]),
                "max_over": float(row["max_overshoot"]),
            }

    res = {}
    per_var_levels: dict[str, list[dict]] = {"temp": [], "sal": []}
    with cam_path.open() as f:
        for row in csv.DictReader(f):
            if row["scope"] != scope:
                continue
            v = "temp" if "temperature" in row["variable"] else "sal"
            if row["level"] == "overall":
                res[v] = {
                    "pt_rmse": float(row["pt_rmse"]),
                    "avg_rmse": float(row["avg_rmse"]),
                    "avg_vol_rmse": float(row["avg_vol_rmse"]),
                    "pt_p99": float(row["pt_p99"]),
                    "avg_p99": float(row["avg_p99"]),
                    "encode_s": encode_s,
                    **oor.get(v, {"oor_frac": float("nan"), "max_under": float("nan"), "max_over": float("nan")}),
                }
            else:
                per_var_levels[v].append(row)

    # Aggregate depth bands (cell-count weighted MSE -> RMSE)
    for v in ("temp", "sal"):
        if v not in res:
            continue
        for bname, lo, hi in BANDS:
            cnt = 0
            pt_sse = 0.0
            avg_sse = 0.0
            for r in per_var_levels[v]:
                lv = int(r["level"])
                if lo <= lv <= hi:
                    c = int(r["count"])
                    cnt += c
                    pt_sse += c * (float(r["pt_rmse"]) ** 2)
                    avg_sse += c * (float(r["avg_rmse"]) ** 2)
            res[v][f"{bname}_pt"] = math.sqrt(pt_sse / cnt) if cnt > 0 else float("nan")
            res[v][f"{bname}_avg"] = math.sqrt(avg_sse / cnt) if cnt > 0 else float("nan")

    return res


def pct(new: float, old: float) -> str:
    if not (math.isfinite(new) and math.isfinite(old) and old > 0):
        return "n/a"
    return f"{100.0 * (new - old) / old:+6.1f}%"


def main() -> None:
    cases = build_cases()
    unique: list[FieldKnotCase] = []
    seen: set[str] = set()
    for c in cases:
        if c.key not in seen:
            seen.add(c.key)
            unique.append(c)

    print(f"Total unique field-vertical-knot runs: {len(unique)}", flush=True)
    exe = None
    for idx, spec in enumerate(unique, 1):
        case_dir = CASES_DIR / spec.key
        if not case_complete(case_dir):
            if exe is None:
                exe = find_exe()
            run_case(exe, spec, idx, len(unique))
        else:
            print(f"[{idx:2d}/{len(unique)}] Reusing {spec.key}", flush=True)

    # Write combined CSV
    out_csv = EXP_DIR / "field_vertical_knots_summary.csv"
    fieldnames = [
        "key", "domain", "nctrl", "holdout", "method", "gamma", "floor", "cap",
        "scope", "var", "pt_rmse", "avg_rmse", "avg_vol_rmse", "pt_p99", "avg_p99",
        "top_0_9_pt", "top_0_9_avg", "upper_10_24_pt", "upper_10_24_avg",
        "mid_25_44_pt", "mid_25_44_avg", "deep_45p_pt", "deep_45p_avg",
        "oor_frac", "max_under", "max_over", "encode_s",
    ]
    rows_out: list[dict] = []

    # Include baselines + new runs
    base_seen: set[str] = set()
    for spec in unique:
        scope = "holdout_core" if spec.holdout > 0 else "core"
        base_dir = BASE_CASES_DIR / spec.base_key
        if base_dir.is_dir() and spec.base_key not in base_seen:
            base_seen.add(spec.base_key)
            bm = parse_metrics(base_dir, scope)
            for v in ("temp", "sal"):
                if v in bm:
                    rows_out.append({
                        "key": spec.base_key, "domain": spec.domain, "nctrl": spec.nctrl_str,
                        "holdout": spec.holdout, "method": "level_adaptive",
                        "gamma": 0.0, "floor": 0.0, "cap": 0.0,
                        "scope": scope, "var": v, **bm[v],
                    })
        m = parse_metrics(CASES_DIR / spec.key, scope)
        for v in ("temp", "sal"):
            if v in m:
                rows_out.append({
                    "key": spec.key, "domain": spec.domain, "nctrl": spec.nctrl_str,
                    "holdout": spec.holdout,
                    "method": "field_adaptive" if spec.field_knots else "level_adaptive_compat",
                    "gamma": spec.gamma if spec.field_knots else 0.0,
                    "floor": spec.floor if spec.field_knots else 0.0,
                    "cap": spec.cap if spec.field_knots else 0.0,
                    "scope": scope, "var": v, **m[v],
                })

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nWrote {len(rows_out)} rows to {out_csv}", flush=True)

    # 1. Backward compatibility audit
    compat = FieldKnotCase("compat", "bob", (25, 25, 25), holdout=0.0, field_knots=False)
    bm = parse_metrics(BASE_CASES_DIR / compat.base_key, "core")
    cm = parse_metrics(CASES_DIR / compat.key, "core")
    print("\n=== 1. BACKWARD COMPATIBILITY CHECK (BoB 25^3, --field_vertical_knots 0) ===")
    for v in ("temp", "sal"):
        d_pt = abs(cm[v]["pt_rmse"] - bm[v]["pt_rmse"])
        d_avg = abs(cm[v]["avg_rmse"] - bm[v]["avg_rmse"])
        print(f"  {v:4s}: |d_pt_rmse| = {d_pt:.3e}, |d_avg_rmse| = {d_avg:.3e}")

    # 2. Hyperparameter sweep on BoB 35^3
    print("\n=== 2. BoB 35^3 PARAMETER SENSITIVITY (core & 10% holdout) ===")
    for h, scope in [(0.0, "core"), (0.1, "holdout_core")]:
        b_spec = FieldKnotCase("bob35_sweep", "bob", (35, 35, 35), holdout=h)
        bm = parse_metrics(BASE_CASES_DIR / b_spec.base_key, scope)
        print(f"\n  [{scope.upper()}]")
        for v in ("temp", "sal"):
            b = bm[v]
            print(f"    {v.upper()} baseline : avg={b['avg_rmse']:.5f}  top0-9={b['top_0_9_avg']:.5f}  "
                  f"up10-24={b['upper_10_24_avg']:.5f}  mid25-44={b['mid_25_44_avg']:.5f}  "
                  f"deep45+={b['deep_45p_avg']:.5f}  oor={b['oor_frac']*100:.4f}%")
            for gamma, floor, cap in [
                (0.50, 0.15, 0.90),
                (0.65, 0.10, 0.95),
                (1.00, 0.05, 0.95),
                (1.00, 0.02, 0.98),
            ]:
                s = FieldKnotCase("bob35_sweep", "bob", (35, 35, 35), holdout=h,
                                  gamma=gamma, floor=floor, cap=cap)
                m = parse_metrics(CASES_DIR / s.key, scope)[v]
                print(f"    g={gamma:.2f},f={floor:.2f},c={cap:.2f}: "
                      f"avg={m['avg_rmse']:.5f} ({pct(m['avg_rmse'], b['avg_rmse'])})  "
                      f"top0-9={m['top_0_9_avg']:.5f} ({pct(m['top_0_9_avg'], b['top_0_9_avg'])})  "
                      f"up10-24={m['upper_10_24_avg']:.5f} ({pct(m['upper_10_24_avg'], b['upper_10_24_avg'])})  "
                      f"mid={m['mid_25_44_avg']:.5f} ({pct(m['mid_25_44_avg'], b['mid_25_44_avg'])})  "
                      f"deep={m['deep_45p_avg']:.5f} ({pct(m['deep_45p_avg'], b['deep_45p_avg'])})  "
                      f"oor={m['oor_frac']*100:.4f}%")

    # 3. Cross-domain summary
    print("\n=== 3. CROSS-DOMAIN COMPARISON (avg_rmse & depth bands) ===")
    for dom, nctrl in [
        ("niskine", (25, 25, 31)),
        ("bob", (25, 25, 25)),
        ("bob", (35, 35, 35)),
        ("gulfstream", (40, 40, 40)),
    ]:
        for h, scope in [(0.0, "core"), (0.1, "holdout_core")]:
            b_spec = FieldKnotCase("cross_domain", dom, nctrl, holdout=h)
            bm = parse_metrics(BASE_CASES_DIR / b_spec.base_key, scope)
            print(f"\n  {dom} {b_spec.nctrl_str} [{scope}]")
            for v in ("temp", "sal"):
                b = bm[v]
                print(f"    {v:4s} BASE : pt={b['pt_rmse']:.5f} avg={b['avg_rmse']:.5f} vol={b['avg_vol_rmse']:.5f} | "
                      f"top={b['top_0_9_avg']:.5f} up={b['upper_10_24_avg']:.5f} mid={b['mid_25_44_avg']:.5f} deep={b['deep_45p_avg']:.5f} | oor={b['oor_frac']*100:.4f}%")
                for label, (gamma, floor, cap) in [("DEF ", (0.65, 0.10, 0.95)), ("STR ", (1.00, 0.05, 0.95))]:
                    s = FieldKnotCase("cross_domain", dom, nctrl, holdout=h, gamma=gamma, floor=floor, cap=cap)
                    m = parse_metrics(CASES_DIR / s.key, scope)[v]
                    print(f"    {v:4s} {label} : pt={m['pt_rmse']:.5f} ({pct(m['pt_rmse'], b['pt_rmse'])}) "
                          f"avg={m['avg_rmse']:.5f} ({pct(m['avg_rmse'], b['avg_rmse'])}) "
                          f"vol={m['avg_vol_rmse']:.5f} ({pct(m['avg_vol_rmse'], b['avg_vol_rmse'])}) | "
                          f"top={m['top_0_9_avg']:.5f} ({pct(m['top_0_9_avg'], b['top_0_9_avg'])}) "
                          f"up={m['upper_10_24_avg']:.5f} ({pct(m['upper_10_24_avg'], b['upper_10_24_avg'])}) "
                          f"mid={m['mid_25_44_avg']:.5f} ({pct(m['mid_25_44_avg'], b['mid_25_44_avg'])}) "
                          f"deep={m['deep_45p_avg']:.5f} ({pct(m['deep_45p_avg'], b['deep_45p_avg'])}) | "
                          f"oor={m['oor_frac']*100:.4f}%")

    # 4. BoB isotropic convergence order
    print("\n=== 4. BoB ISOTROPIC CONVERGENCE (7^3 -> 45^3, core avg_rmse) ===")
    ns = [7, 11, 17, 25, 35, 45]
    for v in ("temp", "sal"):
        print(f"\n  [{v.upper()}]")
        for label, params in [("BASE (level-adapt)", None), ("DEF (0.65,0.10,0.95)", (0.65, 0.10, 0.95)), ("STR (1.00,0.05,0.95)", (1.00, 0.05, 0.95))]:
            vals_all, vals_top, vals_up = [], [], []
            for n in ns:
                if params is None:
                    s = FieldKnotCase("bob_conv", "bob", (n, n, n))
                    m = parse_metrics(BASE_CASES_DIR / s.base_key, "core")[v]
                else:
                    s = FieldKnotCase("bob_conv", "bob", (n, n, n), gamma=params[0], floor=params[1], cap=params[2])
                    m = parse_metrics(CASES_DIR / s.key, "core")[v]
                vals_all.append(m["avg_rmse"])
                vals_top.append(m["top_0_9_avg"])
                vals_up.append(m["upper_10_24_avg"])

            def order(a, b, na, nb):
                return -math.log(b / a) / math.log(nb / na)

            q_all_lo = order(vals_all[0], vals_all[3], ns[0], ns[3])
            q_all_hi = order(vals_all[3], vals_all[5], ns[3], ns[5])
            q_all_full = order(vals_all[0], vals_all[5], ns[0], ns[5])
            q_top_full = order(vals_top[0], vals_top[5], ns[0], ns[5])
            print(f"    {label:22s}: " + "  ".join(f"{n}:{x:.4f}" for n, x in zip(ns, vals_all)))
            print(f"      q(7->25)={q_all_lo:.2f}  q(25->45)={q_all_hi:.2f}  q(7->45)={q_all_full:.2f}  q_top0-9(7->45)={q_top_full:.2f}")


if __name__ == "__main__":
    main()
