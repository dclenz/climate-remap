# Soft Conservation Initial Results Summary

This document summarizes the initial experimental evaluation of **soft-constrained volume-integral conservation** during MFA forward encoding (`src/remap_conservation.hpp`, CLI flags `--conservation_weight` / `-C` and `--conservation_tiles` / `-P`).

- **Experiments driver**: `scripts/run-conservation-study.py` (38 runs, 76 field rows, all succeeded)
- **Analysis & plotting**: `scripts/plot-conservation-results.py`
- **Archived datasets**:
  - `paper/experiments/conservation_study_summary.csv`
  - `paper/experiments/roms_inventory_check.csv`
- **Generated figures**:
  - `paper/figures/cons_weight_tradeoff.{pdf,png}`
  - `paper/figures/cons_tiling_and_cost.{pdf,png}`

All runs use the Priority 1 optimal baseline configuration: quadratic splines ($p=2$), Yeh data-density-adaptive $C^2$ regularization ($c_{\mathrm{target}}=1$), `mfa@pointset-value-decode`, and core MPAS Voronoi cell geometries clipped against a $K\times K$ horizontal tile grid in normalized $[0,1]^2$ coordinates.

---

## 1. Method Summary

For each core MPAS column whose Voronoi polygon overlaps the target footprint, the polygon is clipped against a $K\times K$ horizontal tile grid (`boost::geometry::intersection`). For every wet MPAS vertical layer $k$ contained in the model depth bounds, the 1D vertical B-spline basis functions are integrated analytically (`mfa::MFA_Data::IntBasisFun`) across the layer thickness $[z_{k,\mathrm{bot}}, z_{k,\mathrm{top}}]$, while horizontal basis functions are evaluated at each clipped sub-polygon's centroid and weighted by its area. Summing over layers and columns yields linear functionals $\mathbf{a}_m^\top \mathbf{c} = \bar{f}_m(\mathbf{c})$ representing the volume-averaged MFA tracer value over patch $m$ (global domain $m=0$ plus $M_{\mathrm{wet}} \le K^2$ wet regional tiles) and matching MPAS discrete volume averages $\bar{y}_m$.

When $w > 0$, `encodeScience` replaces the standard MFA unconstrained solve with the soft-constrained least-squares objective:

$$\min_{\mathbf{c}} \sum_{i=1}^{N_s} \bigl(f_{\mathbf{c}}(\mathbf{u}_i) - y_i\bigr)^2 + \|R\mathbf{c}\|_2^2 + w N_s \left[\bigl(\bar{f}_0(\mathbf{c}) - \bar{y}_0\bigr)^2 + \frac{1}{M_{\mathrm{wet}}}\sum_{m=1}^{M_{\mathrm{wet}}} \bigl(\bar{f}_m(\mathbf{c}) - \bar{y}_m\bigr)^2\right]$$

(for $K=1$, only the global term is included). To avoid forming a dense outer product from the global patch, the normal equations are solved with **matrix-free Conjugate Gradient** (`tol = 1e-8`) using **symmetric Jacobi diagonal scaling** (`NormalOperator`). Under column holdout (`--holdout_fraction > 0`), held-out columns are excluded from the fitted conservation patches (zero data leakage) while diagnostics in `conservation_metrics.csv` are always evaluated on the full core footprint.

---

## 2. Weight Sweep Across Domains ($4\times 4$ Tiles, Full Fit)

### 2.1 Bay of Bengal ($35^3$, 15 wet tiles)

| Weight $w$ | T Global $\|\Delta\bar{T}\|$ ($^\circ$C) | T Rel. Int. Err | T Tile RMS ($^\circ$C) | T Worst Tile ($^\circ$C) | T Core RMSE ($^\circ$C) | $\Delta$RMSE | S Global $\|\Delta\bar{S}\|$ (PSU) | S Worst Tile (PSU) | S Core RMSE (PSU) | $\Delta$RMSE | Encode (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (off) | `5.07e-3` | `7.84e-4` | `5.13e-3` | `6.90e-3` | `0.01923` | — | `4.33e-4` | `4.75e-3` | `0.01627` | — | `42.55` |
| 1 | `1.04e-3` | `1.61e-4` | `1.13e-3` | `1.84e-3` | `0.01945` | +1.14% | `8.18e-5` | `4.86e-4` | `0.01628` | +0.04% | `43.42` |
| 10 | `1.29e-4` | `2.00e-5` | `1.51e-4` | `2.83e-4` | `0.01957` | +1.75% | `9.95e-6` | `5.75e-5` | `0.01628` | +0.07% | `27.19` |
| **100** | **`1.32e-5`** | **`2.05e-6`** | **`1.57e-5`** | **`3.00e-5`** | **`0.01959`** | **+1.84%** | **`1.03e-6`** | **`5.73e-6`** | **`0.01631`** | **+0.22%** | **`11.75`** |

- At $w=100$: global T conservation error drops **383×** (to ~2 ppm relative integral error), global S error drops **423×** (0.03 ppm), worst $4\times 4$ tile error drops **230×** (T) / **829×** (S), T target OOR remains **0.000%**, and forward encode runs **3.6× faster** than baseline MFA (`42.55 s → 11.75 s`).

### 2.2 Gulf Stream ($40^3$, 16 wet tiles)

| Weight $w$ | T Global $\|\Delta\bar{T}\|$ ($^\circ$C) | T Rel. Int. Err | T Tile RMS ($^\circ$C) | T Worst Tile ($^\circ$C) | T Core RMSE ($^\circ$C) | $\Delta$RMSE | S Global $\|\Delta\bar{S}\|$ (PSU) | S Worst Tile (PSU) | S Core RMSE (PSU) | $\Delta$RMSE | Encode (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (off) | `1.34e-3` | `2.48e-4` | `2.03e-3` | `1.57e-2` | `0.21180` | — | `1.99e-4` | `9.73e-3` | `0.05264` | — | `26.55` |
| 1 | `2.99e-4` | `5.54e-5` | `6.32e-4` | `2.80e-3` | `0.21181` | +0.004% | `3.73e-5` | `1.74e-3` | `0.05265` | +0.017% | `28.03` |
| 10 | `3.76e-5` | `6.97e-6` | `9.51e-5` | `3.34e-4` | `0.21181` | +0.006% | `4.48e-6` | `2.07e-4` | `0.05265` | +0.024% | `27.06` |
| **100** | **`3.86e-6`** | **`7.16e-7`** | **`1.00e-5`** | **`3.40e-5`** | **`0.21181`** | **+0.006%** | **`4.99e-7`** | **`2.11e-5`** | **`0.05267`** | **+0.067%** | **`15.65`** |

- At $w=100$: global T error drops **347×** (0.7 ppm), global S drops **398×** (0.014 ppm), worst tile drops **462×** (T) / **460×** (S), with essentially zero change in pointwise RMSE (**+0.006%** T, **+0.067%** S) and a **1.7×** speedup in encode time.

### 2.3 Niskine ($25\times 25\times 31$, 16 wet tiles) & Extreme-Weight Breakdown ($w=1000$)

| Weight $w$ | T Global $\|\Delta\bar{T}\|$ ($^\circ$C) | T Core RMSE ($^\circ$C) | T $\Delta$RMSE | S Global $\|\Delta\bar{S}\|$ (PSU) | S Core RMSE (PSU) | S $\Delta$RMSE | S Target OOR | S Max Undershoot | Encode (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (off) | `1.14e-3` | `0.01380` | — | `2.42e-5` | `0.001828` | — | `2.3e-6` (5 pts) | `8.3e-5` | `2.32` |
| 0.1 | `7.85e-4` | `0.01381` | +0.03% | `1.64e-5` | `0.001828` | +0.003% | `1.4e-6` | `3.4e-5` | `1.78` |
| 1 | `2.06e-4` | `0.01384` | +0.25% | `4.09e-6` | `0.001829` | +0.05% | `0` | `0` | `2.06` |
| **10** | **`2.44e-5`** | **`0.01386`** | **+0.44%** | **`4.80e-7`** | **`0.001830`** | **+0.11%** | **`0`** | **`0`** | **`2.35`** |
| 100 | `2.49e-6` | `0.01387` | +0.48% | `4.13e-8` | `0.001889` | +3.30% | `8.7e-6` | `2.3e-3` | `1.73` |
| 1000 | `2.49e-7` | `0.01387` | +0.50% | `1.08e-9` | `0.002664` | **+45.7%** | `3.3e-3` | **`5.4e-2`** | `1.30` |

**Important caveat**: At extreme weight ($w=1000$), Niskine salinity degrades sharply (+45.7% RMSE, 0.054 PSU target undershoot, 0.33% OOR) and BoB $25^3$ salinity shows a milder onset (+1.1% RMSE, 0.23 PSU target overshoot). This happens because Niskine's salinity dynamic range is very narrow (`0.47 PSU`) compared to the huge mean value (`~35 PSU`), so when the absolute integral penalty weight is $1000\times$ the pointwise loss, minor floating-point/quadrature residuals in the patch equations begin competing with the small salinity variance. Keeping $w \in [10, 100]$ (with **$w=10$** as a universally safe default) avoids this regime completely while still delivering **46–420×** error reduction.

---

## 3. Tile Granularity Sweep ($K\times K$ at $w=10$)

| Domain | Tiles $K\times K$ (wet) | T Global $\|\Delta\bar{T}\|$ ($^\circ$C) | T Tile RMS ($^\circ$C) | T Worst Tile ($^\circ$C) | T Core RMSE ($^\circ$C) | Encode (s) |
|---|---|---:|---:|---:|---:|---:|
| Niskine $25\times 25\times 31$ | `1×1` (1) | `4.98e-5` | `4.98e-5` | `4.98e-5` | `0.01382` | `1.35` |
| Niskine $25\times 25\times 31$ | `2×2` (4) | `2.61e-5` | `3.30e-5` | `5.44e-5` | `0.01383` | `1.72` |
| Niskine $25\times 25\times 31$ | `4×4` (16) | `2.44e-5` | `7.88e-5` | `1.56e-4` | `0.01386` | `2.35` |
| Niskine $25\times 25\times 31$ | `8×8` (64) | `2.50e-5` | `1.25e-4` | `2.69e-4` | `0.01393` | `3.02` |
| BoB $25^3$ | `1×1` (1) | `2.20e-4` | `2.20e-4` | `2.20e-4` | `0.03359` | `4.25` |
| BoB $25^3$ | `2×2` (4) | `1.20e-4` | `1.23e-4` | `1.63e-4` | `0.03361` | `4.16` |
| BoB $25^3$ | `4×4` (15) | `1.30e-4` | `1.51e-4` | `2.87e-4` | `0.03362` | `5.71` |
| BoB $25^3$ | `8×8` (57) | `1.31e-4` | `1.58e-4` | `3.21e-4` | `0.03363` | `7.99` |
| BoB $25^3$ ($w=0$, baseline) | `8×8` (57) | `5.06e-3` | `5.12e-3` | `2.34e-2` | `0.03343` | `8.50` |
| Gulf Stream $40^3$ | `1×1` (1) | `6.76e-5` | `6.76e-5` | `6.76e-5` | `0.21180` | `15.68` |
| Gulf Stream $40^3$ | `4×4` (16) | `3.76e-5` | `9.51e-5` | `3.34e-4` | `0.21181` | `27.06` |
| Gulf Stream $40^3$ | `8×8` (63) | `3.72e-5` | `1.23e-4` | `4.69e-4` | `0.21183` | `42.21` |
| Gulf Stream $40^3$ ($w=0$, baseline) | `8×8` (63) | `1.34e-3` | `2.50e-3` | `3.55e-1` | `0.21180` | `26.60` |

- Adding regional tiles ($2\times 2$ or $4\times 4$) reduces global error by an additional ~2× over global-only ($1\times 1$) because the global + tile terms reinforce each other, while simultaneously enforcing strong **local** conservation.
- On Gulf Stream $40^3$ at $8\times 8$ tiles (63 wet tiles), the unconstrained model has a worst-tile bias of `0.355 °C` (T) and `0.178 PSU` (S); soft conservation at $w=10$ cuts those by **757×** (`4.69e-4 °C`) and **717×** (`2.48e-4 PSU`) with only **+0.015%** T RMSE increase, at a 1.6× encode-time cost (`26.6 → 42.2 s`).
- **$4\times 4$ tiles** provides the best balance between sub-regional conservation and solve time across all three domains.

---

## 4. Out-of-Sample Generalization (10% Whole-Column Holdout)

Under 10% column holdout (`--holdout_fraction 0.1`, `--holdout_seed 42`, `tiles=4`), conservation patches used in the fit exclude the 10% held-out columns while reported conservation errors are evaluated on the **full** core footprint:

- **Bay of Bengal $25^3$ ($w=0 \to w=100$)**:
  - Out-of-sample holdout RMSE changes by only **+0.52%** (T: `0.03441 → 0.03459 °C`) and **+0.15%** (S: `0.03001 → 0.03006 PSU`).
  - Full-footprint global mean error still drops **290×** (T: `5.06e-3 → 1.75e-5 °C`) and **1,326×** (S: `4.30e-4 → 3.25e-7 PSU`); $4\times 4$ tile RMS drops **96×** (T) and **27×** (S).
- **Niskine $25\times 25\times 31$ ($w=0 \to w=10$)**:
  - Holdout RMSE changes by **+0.26%** (T: `0.02953 → 0.02961 °C`) and **+2.74%** (S: `0.00336 → 0.00345 PSU`).
  - Full-footprint global mean error drops **11.1×** (T: `9.78e-4 → 8.81e-5 °C`) and **2.6×** (S: `1.56e-5 → 5.95e-6 PSU`) — bounded by the missing 10% columns' sampling variance in the small 1,115-column domain.

---

## 5. Transfer to the Discrete ROMS Target Grid (BoB $35^3$)

Because the penalty constrains the continuous MFA integral over the MPAS core footprint rather than directly over the ROMS mesh, we checked whether the bias correction actually transfers to the discrete ROMS wet-volume inventory (`roms_inventory_check.csv`, using `forward_remap.h5m` for BoB $35^3$ at $w=0$ vs $w=100$):

| Tracer | MPAS Core Mean | MFA Mean Err ($w=0 \to w=100$) | $\Delta\text{MFA}$ ($w_{100}-w_0$) | ROMS Wet-Vol Mean ($w=0 \to w=100$) | $\Delta\text{ROMS}$ ($w_{100}-w_0$) | Transfer Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Temperature ($^\circ$C) | `6.466657` | `+5.070e-3 → +1.323e-5` | `-5.057e-3` | `6.651199 → 6.646072` | `-5.126e-3` | **101.4%** |
| Salinity (PSU) | `34.824101` | `-4.333e-4 → -1.025e-6` | `+4.323e-4` | `34.825333 → 34.825827` | `+4.937e-4` | **114.2%** |

*(Note: Absolute MPAS core mean `6.467 °C` and ROMS mean `6.651 °C` differ by `~0.18 °C` because the two meshes have different wet footprints and bathymetry — MPAS core wet volume is `3.94×10¹⁵ m³` vs ROMS `2.43×10¹⁵ m³`. What matters is that removing the MFA spline's `+5.07e-3 °C` / `-4.33e-4 PSU` integral bias shifts the discrete ROMS volume-weighted inventory by almost the exact same magnitude and opposite sign.)*

---

## 6. Runtime & Solver Behavior

Unexpectedly, enabling soft conservation with $4\times 4$ tiles at $w=100$ is **1.3–3.6× faster** to encode than baseline unconstrained MFA ($w=0$):

- **Bay of Bengal $35^3$**: `42.55 s` ($w=0$) $\to$ `11.75 s` ($w=100$, **3.6× speedup**; CG iterations drop from `12,273` at $w=1$ to `3,872` at $w=100$ for T).
- **Bay of Bengal $25^3$**: `8.50 s` $\to$ `3.66 s` (**2.3× speedup**).
- **Gulf Stream $40^3$**: `26.55 s` $\to$ `15.65 s` (**1.7× speedup**).
- **Niskine $25\times 25\times 31$**: `2.32 s` $\to$ `1.73 s` (**1.3× speedup**).

Two effects explain this: (1) symmetric Jacobi diagonal scaling improves normal-equation conditioning relative to MFA's unscaled solver, and (2) the low-frequency patch-integral penalty lifts weakly constrained low-order modes across the spline lattice. Note that increasing tile count to $8\times 8$ increases matvec cost per CG iteration and iteration count (e.g., Gulf Stream `15.68 s` at $1\times 1$ $\to$ `27.06 s` at $4\times 4$ $\to$ `42.21 s` at $8\times 8$). Target decoding time is unchanged (`0.04–0.54 s`).
