# Forward control resolutions for Niskine and Gulf Stream

Status: development study completed 2026-09-17.

All runs use degree-two splines, regularization strength 1, a second-derivative
penalty, the existing deterministic parameterization and adaptive vertical-knot
policy, and `MFA_NUM_THREADS=18`. Timings are single observations.

## Niskine

Niskine has 21,868 wet target cells and 100 vertical target levels. Its
footprint selects 987 core MPAS-Ocean cells containing 60,023 active samples,
plus 128 halo cells.

### Isotropic sweep

| Controls | Control sites | Temperature source RMSE | Salinity source RMSE | Temperature target change from previous | Salinity target change from previous | Target temperature range | Encode time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7³ | 343 | 0.19108 | 0.01971 | — | — | 2.369–11.021 | 0.054 |
| 11³ | 1,331 | 0.06962 | 0.01123 | 2.102% | 3.394% | 2.658–10.895 | 0.073 |
| 17³ | 4,913 | 0.03141 | 0.00533 | 0.784% | 2.154% | 2.671–10.825 | 0.191 |
| 25³ | 15,625 | 0.01630 | 0.00244 | 0.349% | 1.105% | 2.670–10.816 | 1.512 |
| 35³ | 42,875 | 0.00751 | 0.00115 | 14.02% | 18.24% | -44.064–70.510 | 150.326 |
| 45³ | 91,125 | 0.00409 | 0.00067 | 1.018% | 2.116% | 2.659–13.111 | 143.175 |

Target changes are range-normalized RMSE between adjacent decoded fields. The
large 25³-to-35³ discontinuity and nonphysical 35³ temperature extrema show
that lower in-sample residual does not imply a safer target field. The 45³
result also overshoots the observed Niskine temperature maximum (10.757) by
more than two degrees.

### Directional checks around 25³

| Controls | Control sites | Temperature source RMSE | Salinity source RMSE | Temperature target change vs. 25³ | Salinity target change vs. 25³ | Target temperature range | Encode time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17×17×25 | 7,225 | 0.02146 | 0.00320 | 0.183% | 0.489% | 2.666–10.819 | 0.286 |
| 25×25×17 | 10,625 | 0.02821 | 0.00492 | 0.299% | 1.021% | 2.673–10.820 | 0.834 |
| 25×25×25 | 15,625 | 0.01630 | 0.00244 | — | — | 2.670–10.816 | 1.512 |
| 25×25×31 | 19,375 | 0.01380 | 0.00183 | 0.138% | 0.396% | 2.672–10.814 | 2.313 |
| 31×31×25 | 24,025 | 0.01426 | 0.00223 | 0.206% | 0.480% | 2.670–10.809 | 22.047 |

### Niskine recommendation

- Accuracy-focused baseline: **25×25×31**.
- Lower-cost exploratory setting: **17×17×25**.
- Do not use 35³ or 45³ under this regularization policy until their target
  oscillations are understood.

The 25×25×31 lattice improves source RMSE over 25³ by 15.3% for temperature and
25.0% for salinity with a modest encode-time increase, while preserving a
plausible decoded target range. The anisotropic comparison also indicates that
vertical controls are more valuable than horizontal controls in this compact,
deep-water domain.

## Gulf Stream

The four supplied meshes contain horizontal geometry and the fields
`Bathymetry`, `GRID_IMASK`, `angle`, `pm`, and `pn`. They do **not** contain
`ROMS3DLocations`, `SSH`, or 3-D temperature/salinity profiles. Consequently,
the current 3-D remapper cannot decode onto these grids or measure
configuration-to-configuration target-field changes without a defined vertical
coordinate.

The meshes cover nearly the same region at four horizontal resolutions:

| Mesh | Quad cells | Approximate refinement relative to previous | Selected core MPAS-Ocean cells |
|---|---:|---:|---:|
| grid0 | 4,256 | — | 17,922 |
| grid1 | 38,076 | 8.95× cells | 18,281 |
| grid2 | 341,341 | 8.97× cells | 18,410 |
| grid3 | 3,072,069 | 9.00× cells | 18,456 |

The finest footprint selects 18,456 core MPAS-Ocean cells with 1,181,238 active
samples, plus 480 halo cells. Because the target meshes describe nearly the same
physical footprint, target refinement does not by itself require a finer
source-field spline. The same MFA can be evaluated at each target resolution.

### Source-fit sweep over the grid3 footprint

| Controls | Control sites | Temperature source RMSE | Temperature normalized RMSE | Salinity source RMSE | Salinity normalized RMSE | Encode time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 17³ | 4,913 | 0.60794 | 2.442% | 0.12386 | 1.847% | 1.330 |
| 25³ | 15,625 | 0.39170 | 1.573% | 0.08752 | 1.305% | 3.538 |
| 35³ | 42,875 | 0.25266 | 1.015% | 0.06153 | 0.917% | 14.420 |
| 45³ | 91,125 | 0.17443 | 0.701% | 0.04416 | 0.658% | 47.978 |
| 35×35×45 | 55,125 | 0.25074 | 1.007% | 0.06047 | 0.902% | 23.167 |
| 45×45×35 | 70,875 | 0.17748 | 0.713% | 0.04576 | 0.682% | 29.310 |
| 45×45×55 | 111,375 | 0.17303 | 0.695% | 0.04339 | 0.647% | 72.292 |
| 55×55×45 | 136,125 | 0.13298 | 0.534% | 0.03457 | 0.515% | 79.861 |
| 65×65×45 | 190,125 | 0.10103 | 0.406% | 0.02706 | 0.403% | 139.352 |
| 75×75×45 | 253,125 | 0.08374 | 0.336% | 0.02304 | 0.343% | 174.297 |

Increasing vertical controls from 45 to 55 at fixed 45×45 improves source RMSE
by only 0.8% for temperature and 1.7% for salinity. Increasing both horizontal
counts from 45 to 55 at fixed 45 vertical controls improves them by 23.8% and
21.7%, respectively. The unresolved structure is therefore predominantly
horizontal, as expected for this current region.

### Gulf Stream recommendation

Use the same control resolution for all four target meshes:

- Practical baseline: **55×55×45**.
- High-accuracy sensitivity setting: **75×75×45**.
- Lower-cost exploratory setting: **45×45×35**.

The practical baseline keeps 45 vertical controls, beyond which the measured
gain is small, and increases horizontal resolution to represent the strong
front. The 75×75×45 setting reduces both normalized source RMSE values to about
0.34%, but uses 253,125 control sites—one per 4.7 active source samples—and is
not asserted to be converged.

These Gulf Stream choices are more provisional than the Niskine choice. They
are based only on in-sample source reconstruction. Once vertical coordinates
are added to the Gulf Stream meshes, repeat direct decoded-field comparisons,
check overshoot and conservation, and confirm whether one model can safely be
reused across grid0–grid3.
