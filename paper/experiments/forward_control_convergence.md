# Experiment 1: forward control-lattice convergence

Status: completed Bay of Bengal pilot on 2026-09-17.

## Purpose

This experiment selects a forward MFA resolution for subsequent remapping
studies. It deliberately evaluates the forward fit without using the
MPAS-Ocean–ROMS–MPAS-Ocean loop, whose reverse leg still requires a separate
fidelity study.

The study asks:

1. How quickly does the MFA reconstruct the MPAS-Ocean samples used in the fit?
2. How much does the decoded field on wet ROMS cells change as the control
   lattice is refined?
3. Is refinement more valuable horizontally or vertically?
4. What resolution is an appropriate baseline for the next experiments?

Neither diagnostic is an independent truth test. Source reconstruction is an
in-sample residual, and agreement between successive ROMS fields measures
resolution sensitivity rather than physical accuracy. The two diagnostics are
therefore interpreted together.

## Fixed configuration

- Domain: Bay of Bengal
- Source: `data/mpas_grid_tstep0.h5m`
- Target: `data/roms_3d_projected_BoB.h5m`
- Fields: potential temperature and salinity
- Spline degree: 2 in all three parametric dimensions
- Regularization strength: 1
- Penalty: second derivative only (`reg1and2=0`)
- Target population: 68,921 wet ROMS cells, each with 100 levels
- Source metric population: 328,264 active samples from 6,396 core
  MPAS-Ocean cells; the 142-cell fitting halo is excluded
- Thread limit: `MFA_NUM_THREADS=18`
- Forward MFA serialization: disabled
- Parameterization, horizontal knots, and adaptive vertical-knot policy:
  unchanged from the application defaults

Each target-field comparison contains 6,892,100 values per tracer. The reported
normalized RMSE is RMSE divided by the reference field range.

## Isotropic sweep

| Controls | Control sites | Temperature source RMSE | Salinity source RMSE | Temperature ROMS change from preceding lattice | Salinity ROMS change from preceding lattice | Encode time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 7³ | 343 | 0.56034 | 0.14150 | — | — | 0.292 |
| 11³ | 1,331 | 0.21148 | 0.08099 | 2.024% | 1.640% | 0.460 |
| 17³ | 4,913 | 0.07284 | 0.04917 | 0.708% | 1.030% | 1.700 |
| 25³ | 15,625 | 0.03343 | 0.02901 | 0.239% | 0.742% | 8.782 |
| 35³ | 42,875 | 0.01923 | 0.01627 | 0.110% | 0.470% | 43.120 |
| 45³ | 91,125 | 0.01352 | 0.00994 | 0.060% | 0.289% | 150.985 |

“ROMS change” is the normalized RMSE between fields decoded by adjacent
configurations. It is not error against an independent ROMS truth field.

The in-sample source residual falls monotonically. From 35³ to 45³,
temperature RMSE falls by 29.7% and salinity RMSE by 38.9%, but encode time
increases by a factor of 3.50. The corresponding ROMS-field changes are already
small in range-normalized terms, although salinity remains more sensitive than
temperature.

The 99th-percentile source absolute errors at 35³ are 0.07893 for temperature
and 0.07381 for salinity; at 45³ they are 0.05525 and 0.04468, respectively.
Out-of-range reconstructed-source values are rare at both resolutions
(less than 0.01% for either field). These range checks do not establish local
monotonicity or conservation.

## Directional refinement

The anisotropic tests distinguish horizontal and vertical resolution near 25³.

| Controls | Control sites | Temperature source RMSE | Salinity source RMSE | Temperature ROMS change vs. 45³ | Salinity ROMS change vs. 45³ | Encode time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 25×25×17 | 10,625 | 0.05406 | 0.03433 | 0.179% | 0.576% | 5.795 |
| 17×17×25 | 7,225 | 0.05950 | 0.04610 | 0.221% | 0.817% | 2.569 |
| 25×25×25 | 15,625 | 0.03343 | 0.02901 | 0.119% | 0.515% | 8.782 |
| 25×25×35 | 21,875 | 0.03037 | 0.02620 | 0.109% | 0.457% | 15.074 |
| 35×35×25 | 30,625 | 0.02391 | 0.02061 | 0.0776% | 0.372% | 28.101 |
| 45×45×25 | 50,625 | 0.02083 | 0.01770 | 0.0580% | 0.288% | 58.469 |

At fixed 25×25 horizontal resolution, raising the vertical count from 25 to 35
changes the target temperature and salinity fields by 0.0524% and 0.268% of
range. At fixed 25 vertical controls, raising both horizontal counts from 25 to
35 changes them by 0.0958% and 0.387%. Horizontal refinement therefore has the
larger effect in this range. Consistently, 35×35×25 is closer to the 45³
reference than 25×25×35 for both fields.

## Decision

Use **35×35×35** as the provisional forward lattice for the reverse-fidelity
study and other accuracy-focused Bay of Bengal experiments. It is the last
isotropic point before a 3.5-fold encode-time increase, and its decoded ROMS
field differs from 45³ by 0.060% of the temperature range and 0.289% of the
salinity range. Use **25×25×25** for inexpensive exploratory runs where a
roughly fivefold reduction in encode time is worth approximately twice the
resolution sensitivity.

For the reverse-fidelity study, retain 17³, 25³, and 35³ as the
under-resolved, knee, and high-resolution forward cases. The 45³ field is a
sensitivity reference, not a converged or physically exact solution.

The anisotropic results suggest a possible later optimization around
35×35×25, but the current evidence is not sufficient to replace the isotropic
35³ baseline. The adaptive vertical knots differ whenever the vertical control
count changes, and the fields have not yet been assessed against independent
truth, conservation requirements, or downstream ROMS stability.

## Reproducibility and limitations

The implementation and runner record input and executable hashes, configuration,
thread count, timestamps, output hashes, and complete per-level metrics. Raw
outputs are under ignored `runs/forward-convergence-*` directories. The
version-controlled runner is `scripts/run-forward-convergence.sh`; summaries
are generated by `scripts/summarize-forward-convergence.py`.

These are development-quality timings: one measurement per configuration,
without a warm-up or uncertainty interval. All runs used the same inputs and
installed executable, but their manifests correctly record a dirty Git worktree
because the measurement implementation was not committed before execution.
Publication-quality results should be repeated from a clean revision, with
timing replicates and resource measurements. This pilot also covers only one
domain, one source state, degree two, and regularization strength one.
