#!/usr/bin/env python3
"""Re-run all forward studies from paper/paper_v2.tex with --cell_average_metrics 1.

Writes raw run outputs under runs/paper-forward-cell-avg/cases/<key>/ (deduplicated
and resumable) and writes NEW companion summary CSVs under paper/experiments/
(cell_avg_repro_*.csv) WITHOUT modifying any original CSV files.

Also performs an automated reproducibility audit comparing the newly computed
pointwise RMSE against the original paper CSVs across every study.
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
OUT_ROOT = ROOT / "runs" / "paper-forward-cell-avg"
CASES_DIR = OUT_ROOT / "cases"
EXP_DIR = ROOT / "paper" / "experiments"
MPAS_FILE = ROOT / "data" / "mpas_grid_tstep0.h5m"

DOMAINS = {
    "niskine": ROOT / "data" / "roms_3d_projected_niskine.h5m",
    "bob": ROOT / "data" / "roms_3d_projected_BoB.h5m",
    "gulfstream": ROOT / "data" / "roms_3d_projected_GulfStream.h5m",
}


@dataclass(frozen=True)
class CaseSpec:
    domain: str
    nctrl: tuple[int, int, int]
    degree: int = 2
    reg: float = 1.0
    allow_unreg: int = 0
    uniform_knots: bool = False
    holdout: float = 0.0
    seed: int = 42
    cons_weight: float = 0.0
    cons_tiles: int = 0

    @property
    def nctrl_str(self) -> str:
        return f"{self.nctrl[0]}x{self.nctrl[1]}x{self.nctrl[2]}"

    @property
    def key(self) -> str:
        reg_s = f"{self.reg:g}".replace(".", "p")
        k_s = "unif" if self.uniform_knots else "adapt"
        h_s = f"h{int(round(self.holdout * 100))}"
        w_s = f"{self.cons_weight:g}".replace(".", "p")
        return (
            f"{self.domain}-{self.nctrl_str}-p{self.degree}-reg{reg_s}"
            f"-{k_s}-{h_s}-s{self.seed}-w{w_s}-t{self.cons_tiles}"
        )


def build_study_specs() -> dict[str, list[CaseSpec]]:
    # 1. BoB forward convergence (Table 2, Fig. 5)
    bob_conv = [
        CaseSpec("bob", (7, 7, 7)),
        CaseSpec("bob", (11, 11, 11)),
        CaseSpec("bob", (17, 17, 17)),
        CaseSpec("bob", (25, 25, 25)),
        CaseSpec("bob", (35, 35, 35)),
        CaseSpec("bob", (45, 45, 45)),
        CaseSpec("bob", (25, 25, 17)),
        CaseSpec("bob", (17, 17, 25)),
        CaseSpec("bob", (25, 25, 35)),
        CaseSpec("bob", (35, 35, 25)),
        CaseSpec("bob", (45, 45, 25)),
    ]

    # 2. Gulf Stream & Niskine forward convergence (Table 3 + text)
    gs_nisk_conv = [
        CaseSpec("gulfstream", (20, 20, 40)),
        CaseSpec("gulfstream", (30, 30, 40)),
        CaseSpec("gulfstream", (40, 40, 40)),
        CaseSpec("gulfstream", (60, 40, 40)),
        CaseSpec("niskine", (25, 25, 25)),
        CaseSpec("niskine", (25, 25, 31)),
    ]

    # 3. 10% column holdout (Table 4, Fig. 6; forward only)
    holdout: list[CaseSpec] = []
    for dom, nctrl, seeds in [
        ("niskine", (17, 17, 25), [42, 43, 44]),
        ("niskine", (25, 25, 31), [42, 43, 44]),
        ("bob", (17, 17, 17), [42, 43, 44]),
        ("bob", (25, 25, 25), [42, 43, 44]),
        ("bob", (35, 35, 35), [42, 43, 44]),
        ("gulfstream", (20, 20, 40), [42, 43, 44]),
        ("gulfstream", (40, 40, 40), [42, 43, 44]),
        ("gulfstream", (60, 40, 40), [42]),
    ]:
        for s in seeds:
            holdout.append(CaseSpec(dom, nctrl, holdout=0.1, seed=s))

    # 4. Spline degree sweep (Table 5, Fig. 9)
    degree = [
        CaseSpec("bob", (25, 25, 25), degree=1, reg=0.0, allow_unreg=1, holdout=0.0),
        CaseSpec("bob", (25, 25, 25), degree=2, reg=0.0, allow_unreg=1, holdout=0.0),
        CaseSpec("bob", (25, 25, 25), degree=2, reg=1.0, allow_unreg=0, holdout=0.0),
        CaseSpec("bob", (25, 25, 25), degree=3, reg=1.0, allow_unreg=0, holdout=0.0),
        CaseSpec("bob", (25, 25, 25), degree=4, reg=1.0, allow_unreg=0, holdout=0.0),
        CaseSpec("bob", (25, 25, 25), degree=1, reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), degree=2, reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), degree=2, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), degree=3, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), degree=4, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), degree=1, reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), degree=2, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), degree=3, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("gulfstream", (40, 40, 40), degree=1, reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("gulfstream", (40, 40, 40), degree=2, reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("gulfstream", (40, 40, 40), degree=3, reg=1.0, allow_unreg=0, holdout=0.1),
    ]

    # 5. Regularization ablation (Table 6, Fig. 10)
    reg = [
        CaseSpec("bob", (25, 25, 25), reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=0.01, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=0.1, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=0.5, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=2.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=5.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (25, 25, 25), reg=10.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), reg=0.0, allow_unreg=1, holdout=0.0),
        CaseSpec("bob", (35, 35, 35), reg=1.0, allow_unreg=0, holdout=0.0),
        CaseSpec("bob", (35, 35, 35), reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), reg=0.1, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), reg=5.0, allow_unreg=0, holdout=0.1),
        CaseSpec("bob", (35, 35, 35), reg=10.0, allow_unreg=0, holdout=0.1),
        CaseSpec("niskine", (25, 25, 31), reg=0.0, allow_unreg=1, holdout=0.1),
        CaseSpec("niskine", (25, 25, 31), reg=1.0, allow_unreg=0, holdout=0.1),
        CaseSpec("niskine", (35, 35, 35), reg=1.0, allow_unreg=0, holdout=0.0),
        CaseSpec("niskine", (35, 35, 35), reg=2.0, allow_unreg=0, holdout=0.0),
        CaseSpec("niskine", (35, 35, 35), reg=5.0, allow_unreg=0, holdout=0.0),
        CaseSpec("niskine", (35, 35, 35), reg=10.0, allow_unreg=0, holdout=0.0),
        CaseSpec("niskine", (35, 35, 35), reg=20.0, allow_unreg=0, holdout=0.0),
    ]

    # 6. Adaptive vs. uniform vertical knots (Table 7, Fig. 12)
    vknots: list[CaseSpec] = []
    for dom, nctrl, h in [
        ("niskine", (25, 25, 17), 0.0),
        ("niskine", (25, 25, 31), 0.0),
        ("niskine", (25, 25, 31), 0.1),
        ("bob", (25, 25, 25), 0.0),
        ("bob", (25, 25, 25), 0.1),
        ("bob", (35, 35, 35), 0.0),
        ("bob", (35, 35, 35), 0.1),
        ("gulfstream", (40, 40, 40), 0.0),
        ("gulfstream", (40, 40, 40), 0.1),
    ]:
        vknots.append(CaseSpec(dom, nctrl, uniform_knots=False, holdout=h))
        vknots.append(CaseSpec(dom, nctrl, uniform_knots=True, holdout=h))

    # 7. Soft conservation sweep (Table 9, Fig. 15)
    cons: list[CaseSpec] = []
    for dom, nctrl, w, t, h in [
        ("niskine", (25, 25, 31), 0.0, 4, 0.0),
        ("niskine", (25, 25, 31), 0.1, 4, 0.0),
        ("niskine", (25, 25, 31), 1.0, 4, 0.0),
        ("niskine", (25, 25, 31), 10.0, 4, 0.0),
        ("niskine", (25, 25, 31), 100.0, 4, 0.0),
        ("niskine", (25, 25, 31), 1000.0, 4, 0.0),
        ("niskine", (25, 25, 31), 10.0, 1, 0.0),
        ("niskine", (25, 25, 31), 10.0, 2, 0.0),
        ("niskine", (25, 25, 31), 10.0, 8, 0.0),
        ("niskine", (25, 25, 31), 0.0, 4, 0.1),
        ("niskine", (25, 25, 31), 1.0, 4, 0.1),
        ("niskine", (25, 25, 31), 10.0, 4, 0.1),
        ("niskine", (25, 25, 31), 100.0, 4, 0.1),
        ("bob", (25, 25, 25), 0.0, 4, 0.0),
        ("bob", (25, 25, 25), 0.1, 4, 0.0),
        ("bob", (25, 25, 25), 1.0, 4, 0.0),
        ("bob", (25, 25, 25), 10.0, 4, 0.0),
        ("bob", (25, 25, 25), 100.0, 4, 0.0),
        ("bob", (25, 25, 25), 1000.0, 4, 0.0),
        ("bob", (25, 25, 25), 0.0, 8, 0.0),
        ("bob", (25, 25, 25), 10.0, 1, 0.0),
        ("bob", (25, 25, 25), 10.0, 2, 0.0),
        ("bob", (25, 25, 25), 10.0, 8, 0.0),
        ("bob", (25, 25, 25), 0.0, 4, 0.1),
        ("bob", (25, 25, 25), 1.0, 4, 0.1),
        ("bob", (25, 25, 25), 10.0, 4, 0.1),
        ("bob", (25, 25, 25), 100.0, 4, 0.1),
        ("bob", (35, 35, 35), 0.0, 4, 0.0),
        ("bob", (35, 35, 35), 1.0, 4, 0.0),
        ("bob", (35, 35, 35), 10.0, 4, 0.0),
        ("bob", (35, 35, 35), 100.0, 4, 0.0),
        ("gulfstream", (40, 40, 40), 0.0, 4, 0.0),
        ("gulfstream", (40, 40, 40), 1.0, 4, 0.0),
        ("gulfstream", (40, 40, 40), 10.0, 4, 0.0),
        ("gulfstream", (40, 40, 40), 100.0, 4, 0.0),
        ("gulfstream", (40, 40, 40), 10.0, 1, 0.0),
        ("gulfstream", (40, 40, 40), 10.0, 8, 0.0),
        ("gulfstream", (40, 40, 40), 0.0, 8, 0.0),
    ]:
        cons.append(CaseSpec(dom, nctrl, cons_weight=w, cons_tiles=t, holdout=h))

    return {
        "bob_convergence": bob_conv,
        "gs_niskine_convergence": gs_nisk_conv,
        "holdout": holdout,
        "degree": degree,
        "reg": reg,
        "vertical_knots": vknots,
        "conservation": cons,
    }


def find_exe() -> Path:
    prefix = os.environ.get("MFA_REMAP_PATH")
    if not prefix:
        sys.exit("ERROR: MFA_REMAP_PATH not set; run under `source load-env.sh`.")
    exe = Path(prefix) / "bin" / "remap_loop"
    if not exe.is_file():
        sys.exit(f"ERROR: Missing executable: {exe}")
    return exe


def case_complete(case_dir: Path, spec: CaseSpec) -> bool:
    needed = [
        case_dir / "run.log",
        case_dir / "source_reconstruction_metrics.csv",
        case_dir / "target_field_metrics.csv",
        case_dir / "cell_average_metrics.csv",
    ]
    if spec.cons_tiles > 0:
        needed.append(case_dir / "conservation_metrics.csv")
    return all(p.is_file() and p.stat().st_size > 0 for p in needed)


def run_case(exe: Path, spec: CaseSpec, idx: int, total: int) -> Path:
    case_dir = CASES_DIR / spec.key
    case_dir.mkdir(parents=True, exist_ok=True)
    if case_complete(case_dir, spec):
        print(f"[{idx:3d}/{total}] Reusing {spec.key}", flush=True)
        return case_dir

    cmd = [
        str(exe),
        "--dom_dim", "3",
        "--vars_degree", str(spec.degree),
        "--vars_nctrl", str(spec.nctrl[0]),
        "--vars_nctrl", str(spec.nctrl[1]),
        "--vars_nctrl", str(spec.nctrl[2]),
        "--regularization", str(spec.reg),
        "--reverse_regularization", str(spec.reg if spec.reg > 0 else 0),
        "--allow_unregularized", str(spec.allow_unreg),
        "--uniform_vertical_knots", "1" if spec.uniform_knots else "0",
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
    if spec.cons_tiles > 0:
        cmd.extend([
            "--conservation_weight", str(spec.cons_weight),
            "--conservation_tiles", str(spec.cons_tiles),
        ])

    env = os.environ.copy()
    env.setdefault("MFA_NUM_THREADS", "18")

    t0 = time.monotonic()
    print(f"[{idx:3d}/{total}] Running {spec.key} ...", flush=True)
    proc = subprocess.run(
        cmd, cwd=case_dir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (case_dir / "run.log").write_text(proc.stdout)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"FAILED ({proc.returncode}) in {dt:.1f}s: {spec.key}", file=sys.stderr, flush=True)
        print(proc.stdout[-1500:], file=sys.stderr, flush=True)
        raise RuntimeError(f"Case failed: {spec.key}")
    print(f"    -> done in {dt:.1f}s", flush=True)
    return case_dir


def parse_log(text: str) -> dict:
    def grab(pat: str, cast=float, default=""):
        m = re.search(pat, text)
        return cast(m.group(1)) if m else default

    return {
        "init_s": grab(r"Initialization time:\s*([0-9.]+)\s*s"),
        "encode_s": grab(r"Forward MFA encode time:\s*([0-9.]+)\s*s"),
        "target_decode_s": grab(r"Forward MFA science decode time:\s*([0-9.]+)\s*s"),
        "cell_avg_time_s": grab(r"Cell-average integration.*:\s*([0-9.]+)\s*s"),
        "max_pou_err": grab(r"max partition-of-unity err=([0-9.eE+-]+)"),
        "cg_iters_temp": grab(r"Conservation CG field 0:\s*iterations=(\d+)", int),
        "cg_iters_sal": grab(r"Conservation CG field 1:\s*iterations=(\d+)", int),
        "solver_warning": "WARNING: Least-squares solve failed" in text,
    }


def read_cell_avg_overall(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["level"] == "overall":
                var = "temp" if "temperature" in r["variable"] else "sal"
                out[(var, r["scope"])] = r
    return out


def read_cell_avg_levels(path: Path) -> list[dict]:
    out = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["level"] != "overall":
                out.append(r)
    return out


def read_src_overall(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["level"] == "overall":
                var = "temp" if "temperature" in r["variable"] else "sal"
                out[(var, r["scope"])] = r
    return out


def read_target_metrics(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            var = "temp" if "temperature" in r["variable"] else "sal"
            out[var] = r
    return out


def read_conservation_metrics(path: Path) -> dict[str, dict]:
    by_var = {"temp": {"global": None, "tiles": []}, "sal": {"global": None, "tiles": []}}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            var = "temp" if "temperature" in r["field"] else "sal"
            if r["patch"] == "global":
                by_var[var]["global"] = r
            else:
                by_var[var]["tiles"].append(r)
    out = {}
    for var, d in by_var.items():
        g = d["global"]
        tiles = d["tiles"]
        g_mesh = float(g["mesh_integral"])
        g_int_err = float(g["integral_error"])
        g_mean_err = float(g["mean_error"])
        g_rel = abs(g_int_err) / abs(g_mesh) if g_mesh != 0 else float("nan")
        if tiles:
            vols = [float(t["wet_volume"]) for t in tiles]
            merrs = [float(t["mean_error"]) for t in tiles]
            tot_vol = sum(vols)
            tile_rms_vol = math.sqrt(sum(v * e * e for v, e in zip(vols, merrs)) / tot_vol)
            tile_max_abs = max(abs(e) for e in merrs)
        else:
            tile_rms_vol = abs(g_mean_err)
            tile_max_abs = abs(g_mean_err)
        out[var] = {
            "n_wet_tiles": len(tiles) if tiles else 1,
            "global_mean_err": g_mean_err,
            "global_abs_mean_err": abs(g_mean_err),
            "global_rel_integral_err": g_rel,
            "tile_vol_rms_mean_err": tile_rms_vol,
            "tile_max_abs_mean_err": tile_max_abs,
        }
    return out


def ca_fields(row: dict | None, prefix: str) -> dict:
    keys = [
        "pt_rmse", "pt_vol_rmse", "pt_nrmse", "pt_p99", "pt_max", "pt_bias",
        "avg_rmse", "avg_vol_rmse", "avg_nrmse", "avg_p99", "avg_max", "avg_bias",
        "fv_shift_rms", "fv_shift_vol_rms", "fv_shift_max",
        "intracell_std_rms", "intracell_std_max",
        "quad_diff_dunavant_rms", "quad_diff_dunavant_max",
        "quad_diff_tri1_rms", "quad_diff_tri1_max",
    ]
    if not row:
        return {f"{prefix}{k}": "" for k in keys}
    return {f"{prefix}{k}": row[k] for k in keys}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def run_reproducibility_audit(studies_data: dict[str, list[dict]]) -> None:
    """Compare newly computed pointwise RMSE against original paper CSVs."""
    audit_rows: list[dict] = []

    def add_audit(study: str, case_id: str, var: str, scope: str, orig_val: str, new_val: str):
        if not orig_val or not new_val:
            return
        o = float(orig_val)
        n = float(new_val)
        abs_diff = abs(n - o)
        rel_diff = abs_diff / abs(o) if o != 0 else 0.0
        audit_rows.append({
            "study": study,
            "case_id": case_id,
            "variable": var,
            "scope": scope,
            "orig_pt_rmse": o,
            "new_pt_rmse": n,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
        })

    # 1. BoB convergence vs forward_control_convergence_results.csv
    orig_bob = {}
    with (EXP_DIR / "forward_control_convergence_results.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            orig_bob[r["controls"]] = r
    for r in studies_data["bob_convergence"]:
        ob = orig_bob.get(r["nctrl"])
        if ob:
            col = "temperature_source_rmse" if r["variable"] == "temp" else "salinity_source_rmse"
            add_audit("bob_convergence", r["nctrl"], r["variable"], "core", ob[col], r["core_pt_rmse"])

    # 2. Holdout vs holdout_summary.csv
    orig_ho = {}
    with (EXP_DIR / "holdout_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            orig_ho[(r["domain"], r["nctrl"], int(r["seed"]), r["variable"])] = r
    for r in studies_data["holdout"]:
        key = (r["domain"], r["nctrl"], int(r["seed"]), r["variable"])
        oh = orig_ho.get(key)
        if oh:
            add_audit("holdout", f"{r['domain']}-{r['nctrl']}-s{r['seed']}", r["variable"], "train", oh["train_rmse"], r["train_pt_rmse"])
            add_audit("holdout", f"{r['domain']}-{r['nctrl']}-s{r['seed']}", r["variable"], "holdout", oh["holdout_rmse"], r["holdout_pt_rmse"])

    # 3. Degree vs degree_study_summary.csv
    orig_deg = {}
    with (EXP_DIR / "degree_study_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["domain"], r["nctrl"], int(r["degree"]), float(r["regularization"]), float(r["holdout_fraction"]), r["variable"])
            orig_deg[key] = r
    for r in studies_data["degree"]:
        key = (r["domain"], r["nctrl"], int(r["degree"]), float(r["regularization"]), float(r["holdout_fraction"]), r["variable"])
        od = orig_deg.get(key)
        if od:
            cid = f"{r['domain']}-{r['nctrl']}-p{r['degree']}-reg{r['regularization']}-h{r['holdout_fraction']}"
            add_audit("degree", cid, r["variable"], "core", od["core_rmse"], r["core_pt_rmse"])
            if od["holdout_rmse"]:
                add_audit("degree", cid, r["variable"], "holdout", od["holdout_rmse"], r["holdout_pt_rmse"])

    # 4. Reg vs reg_study_summary.csv
    orig_reg = {}
    with (EXP_DIR / "reg_study_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["domain"], r["nctrl"], float(r["regularization"]), float(r["holdout_fraction"]), r["variable"])
            orig_reg[key] = r
    for r in studies_data["reg"]:
        key = (r["domain"], r["nctrl"], float(r["regularization"]), float(r["holdout_fraction"]), r["variable"])
        oreg = orig_reg.get(key)
        if oreg:
            cid = f"{r['domain']}-{r['nctrl']}-reg{r['regularization']}-h{r['holdout_fraction']}"
            add_audit("reg", cid, r["variable"], "core", oreg["core_rmse"], r["core_pt_rmse"])
            if oreg["holdout_rmse"]:
                add_audit("reg", cid, r["variable"], "holdout", oreg["holdout_rmse"], r["holdout_pt_rmse"])

    # 5. Vertical knots vs vertical_knots_summary.csv
    orig_vk = {}
    with (EXP_DIR / "vertical_knots_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["domain"], r["nctrl"], r["knot_mode"], float(r["holdout_fraction"]), r["variable"])
            orig_vk[key] = r
    for r in studies_data["vertical_knots"]:
        key = (r["domain"], r["nctrl"], r["knot_mode"], float(r["holdout_fraction"]), r["variable"])
        ovk = orig_vk.get(key)
        if ovk:
            cid = f"{r['domain']}-{r['nctrl']}-{r['knot_mode']}-h{r['holdout_fraction']}"
            add_audit("vertical_knots", cid, r["variable"], "core", ovk["core_rmse"], r["core_pt_rmse"])
            if ovk["holdout_rmse"]:
                add_audit("vertical_knots", cid, r["variable"], "holdout", ovk["holdout_rmse"], r["holdout_pt_rmse"])

    # 6. Conservation vs conservation_study_summary.csv
    orig_cons = {}
    with (EXP_DIR / "conservation_study_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["domain"], r["nctrl"], float(r["weight"]), int(r["tiles_per_axis"]), float(r["holdout_fraction"]), r["variable"])
            orig_cons[key] = r
    for r in studies_data["conservation"]:
        key = (r["domain"], r["nctrl"], float(r["weight"]), int(r["tiles_per_axis"]), float(r["holdout_fraction"]), r["variable"])
        oc = orig_cons.get(key)
        if oc:
            cid = f"{r['domain']}-{r['nctrl']}-w{r['weight']}-t{r['tiles_per_axis']}-h{r['holdout_fraction']}"
            add_audit("conservation", cid, r["variable"], "core", oc["core_rmse"], r["core_pt_rmse"])
            if oc["holdout_rmse"]:
                add_audit("conservation", cid, r["variable"], "holdout", oc["holdout_rmse"], r["holdout_pt_rmse"])

    write_csv(EXP_DIR / "cell_avg_repro_audit.csv", audit_rows)
    if audit_rows:
        max_rel = max(r["rel_diff"] for r in audit_rows)
        max_abs = max(r["abs_diff"] for r in audit_rows)
        worst = max(audit_rows, key=lambda r: r["rel_diff"])
        print(
            f"\n=== REPRODUCIBILITY AUDIT ({len(audit_rows)} checked pairs) ===\n"
            f"Max abs diff: {max_abs:.3e}\n"
            f"Max rel diff: {max_rel:.3e} ({worst['study']} {worst['case_id']} {worst['variable']} {worst['scope']}: "
            f"orig={worst['orig_pt_rmse']:.8g}, new={worst['new_pt_rmse']:.8g})",
            flush=True,
        )


def main():
    exe = find_exe()
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    studies = build_study_specs()

    # Collect unique CaseSpecs preserving deterministic order
    unique_specs: list[CaseSpec] = []
    seen: set[str] = set()
    for study_name, specs in studies.items():
        for sp in specs:
            if sp.key not in seen:
                seen.add(sp.key)
                unique_specs.append(sp)

    print(f"Total unique forward runs across 7 studies: {len(unique_specs)}", flush=True)
    t_all = time.monotonic()
    case_dirs: dict[str, Path] = {}
    for i, sp in enumerate(unique_specs, 1):
        case_dirs[sp.key] = run_case(exe, sp, i, len(unique_specs))
    print(f"\nAll {len(unique_specs)} runs complete in {(time.monotonic() - t_all)/60.0:.1f} min.", flush=True)

    # Assemble study-specific companion CSVs
    studies_data: dict[str, list[dict]] = {}

    # 1 & 2: Convergence studies (BoB, Gulf Stream + Niskine)
    for study_name, out_csv in [
        ("bob_convergence", EXP_DIR / "cell_avg_repro_bob_convergence.csv"),
        ("gs_niskine_convergence", EXP_DIR / "cell_avg_repro_gs_niskine_convergence.csv"),
    ]:
        rows = []
        for sp in studies[study_name]:
            cdir = case_dirs[sp.key]
            log_info = parse_log((cdir / "run.log").read_text())
            ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
            tgt = read_target_metrics(cdir / "target_field_metrics.csv")
            for var in ("temp", "sal"):
                core = ca[(var, "core")]
                tm = tgt[var]
                row = {
                    "domain": sp.domain,
                    "nctrl": sp.nctrl_str,
                    "ctrl_sites": sp.nctrl[0] * sp.nctrl[1] * sp.nctrl[2],
                    "variable": var,
                    **ca_fields(core, "core_"),
                    "target_min": tm["target_min"],
                    "target_max": tm["target_max"],
                    "target_oor_frac": tm["out_of_range_fraction"],
                    "encode_s": log_info["encode_s"],
                    "target_decode_s": log_info["target_decode_s"],
                    "cell_avg_time_s": log_info["cell_avg_time_s"],
                    "max_pou_err": log_info["max_pou_err"],
                }
                rows.append(row)
        studies_data[study_name] = rows
        write_csv(out_csv, rows)

    # 3: Holdout study
    ho_rows = []
    for sp in studies["holdout"]:
        cdir = case_dirs[sp.key]
        log_info = parse_log((cdir / "run.log").read_text())
        ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
        tgt = read_target_metrics(cdir / "target_field_metrics.csv")
        for var in ("temp", "sal"):
            tr = ca[(var, "train_core")]
            ho = ca[(var, "holdout_core")]
            co = ca[(var, "core")]
            tm = tgt[var]
            ho_rows.append({
                "domain": sp.domain,
                "nctrl": sp.nctrl_str,
                "seed": sp.seed,
                "variable": var,
                "train_count": tr["count"],
                "holdout_count": ho["count"],
                **ca_fields(tr, "train_"),
                **ca_fields(ho, "holdout_"),
                **ca_fields(co, "core_"),
                "target_oor_frac": tm["out_of_range_fraction"],
                "encode_s": log_info["encode_s"],
                "cell_avg_time_s": log_info["cell_avg_time_s"],
                "max_pou_err": log_info["max_pou_err"],
            })
    studies_data["holdout"] = ho_rows
    write_csv(EXP_DIR / "cell_avg_repro_holdout.csv", ho_rows)

    # 4: Degree study
    deg_rows = []
    for sp in studies["degree"]:
        cdir = case_dirs[sp.key]
        log_info = parse_log((cdir / "run.log").read_text())
        ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
        tgt = read_target_metrics(cdir / "target_field_metrics.csv")
        for var in ("temp", "sal"):
            co = ca[(var, "core")]
            tr = ca.get((var, "train_core"))
            ho = ca.get((var, "holdout_core"))
            tm = tgt[var]
            deg_rows.append({
                "domain": sp.domain,
                "nctrl": sp.nctrl_str,
                "ctrl_sites": sp.nctrl[0] * sp.nctrl[1] * sp.nctrl[2],
                "degree": sp.degree,
                "regularization": sp.reg,
                "holdout_fraction": sp.holdout,
                "variable": var,
                **ca_fields(co, "core_"),
                **ca_fields(tr, "train_"),
                **ca_fields(ho, "holdout_"),
                "target_min": tm["target_min"],
                "target_max": tm["target_max"],
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": log_info["encode_s"],
                "cell_avg_time_s": log_info["cell_avg_time_s"],
                "max_pou_err": log_info["max_pou_err"],
                "solver_warning": log_info["solver_warning"],
            })
    studies_data["degree"] = deg_rows
    write_csv(EXP_DIR / "cell_avg_repro_degree.csv", deg_rows)

    # 5: Regularization study
    reg_rows = []
    for sp in studies["reg"]:
        cdir = case_dirs[sp.key]
        log_info = parse_log((cdir / "run.log").read_text())
        ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
        tgt = read_target_metrics(cdir / "target_field_metrics.csv")
        for var in ("temp", "sal"):
            co = ca[(var, "core")]
            tr = ca.get((var, "train_core"))
            ho = ca.get((var, "holdout_core"))
            tm = tgt[var]
            reg_rows.append({
                "domain": sp.domain,
                "nctrl": sp.nctrl_str,
                "degree": sp.degree,
                "regularization": sp.reg,
                "holdout_fraction": sp.holdout,
                "variable": var,
                **ca_fields(co, "core_"),
                **ca_fields(tr, "train_"),
                **ca_fields(ho, "holdout_"),
                "target_min": tm["target_min"],
                "target_max": tm["target_max"],
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": log_info["encode_s"],
                "cell_avg_time_s": log_info["cell_avg_time_s"],
                "max_pou_err": log_info["max_pou_err"],
                "solver_warning": log_info["solver_warning"],
            })
    studies_data["reg"] = reg_rows
    write_csv(EXP_DIR / "cell_avg_repro_reg.csv", reg_rows)

    # 6: Vertical knots study (+ per-level CSV for Figure 12!)
    vk_rows = []
    vk_lvl_rows = []
    for sp in studies["vertical_knots"]:
        cdir = case_dirs[sp.key]
        log_info = parse_log((cdir / "run.log").read_text())
        ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
        tgt = read_target_metrics(cdir / "target_field_metrics.csv")
        knot_mode = "uniform" if sp.uniform_knots else "adaptive"
        for var in ("temp", "sal"):
            co = ca[(var, "core")]
            tr = ca.get((var, "train_core"))
            ho = ca.get((var, "holdout_core"))
            tm = tgt[var]
            vk_rows.append({
                "domain": sp.domain,
                "nctrl": sp.nctrl_str,
                "knot_mode": knot_mode,
                "holdout_fraction": sp.holdout,
                "variable": var,
                **ca_fields(co, "core_"),
                **ca_fields(tr, "train_"),
                **ca_fields(ho, "holdout_"),
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": log_info["encode_s"],
                "cell_avg_time_s": log_info["cell_avg_time_s"],
                "max_pou_err": log_info["max_pou_err"],
            })
        # Save per-level rows for core (holdout == 0) cases
        if sp.holdout == 0.0:
            for lr in read_cell_avg_levels(cdir / "cell_average_metrics.csv"):
                if lr["scope"] == "core":
                    var = "temp" if "temperature" in lr["variable"] else "sal"
                    vk_lvl_rows.append({
                        "domain": sp.domain,
                        "nctrl": sp.nctrl_str,
                        "knot_mode": knot_mode,
                        "variable": var,
                        "level": int(lr["level"]),
                        "count": int(lr["count"]),
                        "pt_rmse": lr["pt_rmse"],
                        "avg_rmse": lr["avg_rmse"],
                        "fv_shift_rms": lr["fv_shift_rms"],
                        "intracell_std_rms": lr["intracell_std_rms"],
                    })
    studies_data["vertical_knots"] = vk_rows
    write_csv(EXP_DIR / "cell_avg_repro_vertical_knots.csv", vk_rows)
    write_csv(EXP_DIR / "cell_avg_repro_vertical_knots_by_level.csv", vk_lvl_rows)

    # 7: Soft conservation study
    cons_rows = []
    for sp in studies["conservation"]:
        cdir = case_dirs[sp.key]
        log_info = parse_log((cdir / "run.log").read_text())
        ca = read_cell_avg_overall(cdir / "cell_average_metrics.csv")
        tgt = read_target_metrics(cdir / "target_field_metrics.csv")
        cons_m = read_conservation_metrics(cdir / "conservation_metrics.csv")
        for var in ("temp", "sal"):
            co = ca[(var, "core")]
            tr = ca.get((var, "train_core"))
            ho = ca.get((var, "holdout_core"))
            tm = tgt[var]
            cm = cons_m[var]
            cons_rows.append({
                "domain": sp.domain,
                "nctrl": sp.nctrl_str,
                "weight": sp.cons_weight,
                "tiles_per_axis": sp.cons_tiles,
                "n_wet_tiles": cm["n_wet_tiles"],
                "holdout_fraction": sp.holdout,
                "variable": var,
                "global_mean_err": cm["global_mean_err"],
                "global_abs_mean_err": cm["global_abs_mean_err"],
                "global_rel_integral_err": cm["global_rel_integral_err"],
                "tile_vol_rms_mean_err": cm["tile_vol_rms_mean_err"],
                "tile_max_abs_mean_err": cm["tile_max_abs_mean_err"],
                **ca_fields(co, "core_"),
                **ca_fields(tr, "train_"),
                **ca_fields(ho, "holdout_"),
                "target_oor_frac": tm["out_of_range_fraction"],
                "target_max_undershoot": tm["max_undershoot"],
                "target_max_overshoot": tm["max_overshoot"],
                "encode_s": log_info["encode_s"],
                "target_decode_s": log_info["target_decode_s"],
                "cell_avg_time_s": log_info["cell_avg_time_s"],
                "max_pou_err": log_info["max_pou_err"],
                "cg_iters": log_info["cg_iters_temp"] if var == "temp" else log_info["cg_iters_sal"],
            })
    studies_data["conservation"] = cons_rows
    write_csv(EXP_DIR / "cell_avg_repro_conservation.csv", cons_rows)

    run_reproducibility_audit(studies_data)


if __name__ == "__main__":
    main()
