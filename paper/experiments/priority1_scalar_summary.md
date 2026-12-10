# Priority 1: Cell-Based Scalar Remapping Results Summary

Completed: 2026-12-09.  
MFA build: `mfa@pointset-value-decode` (`codex/pointset-value-decode`, TBB, `MFA_NUM_THREADS=18`).  
Inputs: `data/mpas_grid_tstep0.h5m` paired with `data/roms_3d_projected_niskine.h5m`, `data/roms_3d_projected_BoB.h5m`, and `data/roms_3d_projected_GulfStream.h5m` (direct load via `Bathymetry`/`bathymetry` fallback).

Tracked CSVs in `paper/experiments/`:
- `degree_study_summary.csv`
- `reg_study_summary.csv`
- `holdout_summary.csv`
- `roundtrip_crosscheck_summary.csv`
- `runtime_summary.csv`

Generated figures in `paper/figures/` (standalone vector PDF + 300-DPI PNG):
- `p1_degree_accuracy.{pdf,png}`, `p1_degree_encode_time.{pdf,png}`
- `p1_regularization_ablation.{pdf,png}`, `p1_bob_reg_on_vs_off_spatial.{pdf,png}`
- `p1_holdout_vs_roundtrip.{pdf,png}`
- `p1_bob_mpas_vs_roms_smoothness.{pdf,png}`, `p1_gulfstream_surface_fields.{pdf,png}`

---

## 1. Spline Degree Comparison ($p = 1\text{–}4$)

Because MFA's $C^2$ data-density-adaptive Yeh regularizer (`ConsMatrix`, `deriv=2`) vanishes identically for piecewise-linear splines ($p=1$), $p=1$ is evaluated unregularized (`reg=0`) alongside an unregularized $p=2$ control, while $p=2,3,4$ use `reg=1`.

### Bay of Bengal $25^3$ (10% column holdout, 32,754 unseen 3D samples)

| Degree | Reg | Temp holdout RMSE (°C) | Temp holdout NRMSE | Sal holdout RMSE | Sal holdout NRMSE | Target Temp range (°C) | Encode (s) | Target decode (s) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1* | 0 | 0.04917 | 0.181% | 0.03775 | 0.578% | −18.44 – 27.95 | 0.172 | 0.056 |
| 2 | 0 | 0.04126 | 0.152% | 0.04098 | 0.627% | −8.50 – 1886.60 | 3.710 | 0.065 |
| **2** | **1** | **0.03441** | **0.127%** | **0.03001** | **0.459%** | **1.18 – 28.00 (0 OOR)** | **8.458** | **0.055** |
| 3 | 1 | 0.03292 | 0.121% | 0.02782 | 0.426% | 1.18 – 27.95 (0 OOR) | 31.800 | 0.074 |
| 4 | 1 | 0.03358 | 0.124% | 0.02828 | 0.433% | 1.19 – 27.91 (0 OOR) | 66.901 | 0.116 |

### Higher-resolution & Gulf Stream checks (10% column holdout)

| Domain / Lattice | Degree | Reg | Temp holdout RMSE (°C) | Sal holdout RMSE | Target Temp range (°C) | Encode (s) | Target decode (s) |
|---|---:|---:|---:|---:|---|---:|---:|
| BoB $35^3$ | 1* | 0 | 0.03599 | 0.03447 | −188.21 – 42.52 | 0.349 | 0.081 |
| **BoB $35^3$** | **2** | **1** | **0.02094** | **0.01777** | **1.18 – 27.86 (0 OOR)** | **42.606** | **0.063** |
| BoB $35^3$ | 3 | 1 | 0.02134 | 0.01742 | 1.19 – 27.89 (0 OOR) | 150.561 | 0.150 |
| Gulf Stream $40^3$ | 1* | 0 | 0.23080 | 0.06189 | 1.24 – 67.94 | 1.010 | 0.239 |
| **Gulf Stream $40^3$** | **2** | **1** | **0.21634** | **0.05292** | **1.77 – 26.49** | **26.096** | **0.380** |
| Gulf Stream $40^3$ | 3 | 1 | 0.22442 | 0.05504 | 1.77 – 26.39 | 93.086 | 0.883 |

**Takeaway:** Quadratic splines ($p=2$, `reg=1`) are the optimal choice across accuracy, generalization, physical bounds, and runtime. Degrees $p=3,4$ increase encode cost $3.5\text{–}7.9\times$ and slightly worsen out-of-sample holdout RMSE on BoB $35^3$ and Gulf Stream $40^3$ due to mild overfitting (even while in-sample RMSE drops).

---

## 2. Regularization Ablation ($p=2$, Yeh $c_{\mathrm{target}}$)

MFA applies Yeh's data-density-adaptive regularization: control point $i$ receives a second-derivative penalty only when its basis support sum $n_{\mathrm{sum},i} < c_{\mathrm{target}}$; densely supported interior control points are untouched.

### Bay of Bengal $35^3$ (10% column holdout + full fit)

| $c_{\mathrm{target}}$ | Temp train RMSE (°C) | Temp holdout RMSE (°C) | Sal holdout RMSE | Target Temp range (°C) | Temp OOR % | Encode (s) |
|---:|---:|---:|---:|---|---:|---:|
| 0 (off, full fit) | 0.01846 (core) | — | — | −2,510,340 – 16,916 | 0.036% | 14.19 |
| 0 (off, holdout) | 0.01842 | 1.18211 | 0.02488 | −2,584,458 – 101,240 | 0.168% | 29.92 |
| 0.1 | 0.01884 | 0.02191 | 0.01814 | 1.18 – 27.86 | 0.000% | 21.13 |
| **1.0** | **0.01927** | **0.02094** | **0.01777** | **1.18 – 27.86** | **0.000%** | **42.82** |
| 5.0 | 0.02122 | 0.02268 | 0.01815 | 1.19 – 27.87 | 0.000% | 55.12 |
| 10.0 | 0.02571 | 0.02789 | 0.02056 | 1.19 – 27.88 | 0.000% | 63.71 |

### Niskine $35^3$ Oscillation Diagnosis ($p=2$, full fit)

Niskine contains only 1,115 MPAS columns ($\approx 33.4 \times 33.4$), so $35 \times 35$ horizontal controls exceed horizontal source sampling density and leave barely-supported control points ($1 \le n_{\mathrm{sum}} < 2$) unregularized at $c_{\mathrm{target}} = 1$.

| $c_{\mathrm{target}}$ | Core Temp RMSE (°C) | Target Temp range (°C) | Temp OOR % | Encode (s) |
|---:|---:|---|---:|---:|
| 1.0 | 0.00751 | −44.06 – 70.51 | 2.057% | 147.43 |
| **2.0** | **0.00771** | **2.67 – 11.40** | **0.218%** | **20.75** |
| 5.0 | 0.02396 | 2.67 – 10.97 | 0.030% | 13.97 |
| 10.0 | 0.04885 | 2.65 – 10.92 | 0.061% | 16.04 |

**Takeaway:** Positive regularization is strictly required to stabilize coastal/bathymetric boundaries (`reg=0` diverges by $10^6\,^\circ\text{C}$ on BoB $35^3$ at shelf/coast cells, peaking at ROMS level 73). Setting $c_{\mathrm{target}}=1$ minimizes out-of-sample error whenever horizontal control spacing stays coarser than MPAS sampling density; when controls exceed local source density (Niskine $35^3$), raising $c_{\mathrm{target}}$ from 1 to 2 restores stability and cuts encode time $7.1\times$.

---

## 3. Multi-Seed 10% Column Holdout vs. In-Sample & Round-Trip ($p=2$, $c_{\mathrm{target}}=1$)

Holdout values report mean across 3 seeds (42, 43, 44; single seed 42 for Gulf Stream $60{\times}40{\times}40$).

| Domain | Controls | Temp train NRMSE | Temp holdout NRMSE | Temp round-trip NRMSE | Sal train NRMSE | Sal holdout NRMSE | Sal round-trip NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Niskine | $17{\times}17{\times}25$ | 0.261% | 0.320% | — | 0.679% | 0.819% | — |
| Niskine | $25{\times}25{\times}31$ | 0.164% | 0.355% | 0.175% (rev $25{\times}25{\times}55$) | 0.380% | 0.729% | 0.410% |
| BoB | $17^3$ | 0.268% | 0.270% | — | 0.731% | 0.749% | — |
| BoB | $25^3$ | 0.122% | 0.132% | 0.113% (rev $35{\times}35{\times}45$) | 0.429% | 0.469% | 0.461% |
| BoB | $35^3$ | 0.070% | 0.083% | 0.063% (rev $35{\times}35{\times}55$) | 0.240% | 0.283% | 0.254% |
| Gulf Stream | $20{\times}20{\times}40$ | 1.955% | 2.007% | — | 1.525% | 1.779% | — |
| Gulf Stream | $40^3$ | 0.850% | 0.903% | — | 0.785% | 0.944% | — |
| Gulf Stream | $60{\times}40{\times}40$ | 0.732% | 0.806% | — | 0.677% | 0.832% | — |

---

## 4. Fast-Decoder Runtime Benchmarks ($p=2$, $c_{\mathrm{target}}=1$, 18 TBB threads)

Medians over 3 timed replicates after 1 warm-up run (including full H5M target output). Throughput counts both decoded tracers ($2 \times N_{\mathrm{target}}$ values).

| Domain | Controls | Target pts/var | Init (s) | Encode (s) | Target decode (s) | H5M write (s) | Total (s) | Decode throughput (M vals/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Niskine | $25{\times}25{\times}31$ | 2.19M | 2.19 | 2.31 | 0.025 | 0.032 | 4.63 | 174.9 |
| BoB | $25^3$ | 6.89M | 2.26 | 8.50 | 0.090 | 0.058 | 11.19 | 153.2 |
| BoB | $35^3$ | 6.89M | 2.31 | 42.52 | 0.100 | 0.054 | 45.25 | 137.8 |
| Gulf Stream | $20{\times}20{\times}40$ | 34.13M | 2.64 | 4.82 | 0.487 | 0.247 | 9.48 | 140.2 |
| Gulf Stream | $40^3$ | 34.13M | 2.67 | 26.42 | 0.490 | 0.254 | 31.13 | 139.3 |
| Gulf Stream | $60{\times}40{\times}40$ | 34.13M | 2.67 | 44.07 | 0.460 | 0.253 | 48.76 | 148.4 |
