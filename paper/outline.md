# Paper outline and experiment plan

Working title: **Spline-Based Remapping for Ocean Climate Simulation**

## The paper's claim

Hypothesis:

> A regularized MFA spline can be a viable and useful coupling representation
> when it provides controllable field accuracy, acceptable conservation and
> bounds behavior, efficient evaluation, and reuse across target point sets.

Not claiming:

* spline fitting is inherently
conservative or monotone
* a small round-trip RMSE proves an accurate
forward transfer. 

Novelty: *Representation and workflow*
* fit a continuous model of the source state, decode it on a geometrically different target, and 
* potentially reuse the same model for multiple targets or downstream tasks. 

The comparison with a remapping matrix should include the lifecycle of each method: setup,
storage, repeated application, target changes, and scientific properties.

## Research questions

1. Can a  (regularized) spline fit to coarse MPAS
   temperature and salinity initialize a finer ROMS mesh with acceptably small
   field error?
2. How do accuracy and computational cost change with horizontal and vertical control-lattice resolution?
3. What tradeoffs does spline degree (for 1<=p<=4) make among accuracy, overshoot, robustness, and cost?
4. Appropriateness of round trip error metric:  
    a. At what reverse-model resolution does MPAS → ROMS → MPAS error become insensitive to the reverse fit?  
    b.  Does the round-trip proxy agree with a direct withheld-sample or independent reference test?
5. Ablation study on regularization strength
7. Are results stable across Bay of Bengal, Niskine, and the strong-gradient Gulf Stream region?
8. How does behavior change across the four increasing-resolution meshes?
9. What happens to tracer inventories, extrema, coastal values, and deep values?
10. How does MFA compare with a conventional conservative remapper and a simple interpolation baseline?
11. Do MFA-remapped initial conditions produce a stable, acceptably close ROMS trajectory over roughly ten short timesteps?
12. When do model construction and decoding amortize relative to simulation and conventional weight construction/application?

## Scope and terminology to settle

- Document whether those four files vary the ROMS target resolution, represent
  four source meshes, or contain both source and target information.
- Confirm whether this is an ocean-only MPAS component. Use “MPAS-Ocean” or the
  correct current component name consistently.
- Record temperature and salinity units.
- Decide whether the coupling is technically initialization, one-way periodic
  forcing, or both. The first paper can be limited to initialization plus a
  short trajectory.
- Define “one MPAS timestep” precisely: one model step, one archived output
  state, or an averaging interval.
- Define the actual number and duration of ROMS steps before freezing the
  experiment.
- State whether each source datum is a cell average or a point value. This
  matters when contrasting approximation and conservative remapping.

## Section-by-section outline

### Abstract

- Problem: coupling models on unlike meshes.
- Proposed approach: B-spline representation of MPAS
  fields which is subsequently evaluated on ROMS geometry.
- Evaluation: three regions; control count, degree, regularization, reverse
  convergence, mesh resolution, conservation/bounds, baseline, short trajectory.
- Results: leave blank until the complete matrix exists.
- Carefully bounded conclusion: identify when the method is promising and when conservative methods remain preferable.

### 1. Introduction

- Motivate global-to-regional ocean coupling and mismatched resolution/geometry.
- Explain what present couplers do: orchestration, communication, and a choice of
  interpolation/remapping services.
- Explain why another representation is worth studying:
  - target-independent continuous evaluation;
  - explicit complexity/smoothness controls;
  - possible compression and model reuse;
  - several fields can share basis work;
  - fit cost can be amortized over target meshes or regional steps.
- State that strict conservation and monotonicity are not automatic.
- List research questions and contributions.

### 2. Related work and model context

- Coupling frameworks: ESMF, OASIS/OASIS3-MCT, MCT, YAC, optionally C-Coupler.
- Classical remapping: nearest neighbor, bilinear/bicubic, SCRIP conservative.
- Higher-order/constrained remapping: Jones; Margolin and Shashkov; GECoRe;
  TempestRemap theory; common-refinement/MOAB.
- Evaluation frameworks: MIRA and recent warnings about “truly conserving”
  behavior with masks and imperfect geometry.
- MPAS mesh/model and ROMS terrain-following model.
- MFA scientific-data representation and domain decomposition.
- End with the gap: spline functional models have useful representation
  properties, but their coupling tradeoffs on these ocean meshes need direct
  measurement.

### 3. Method

- Input meshes and selected scalar fields.
- MPAS subset and halo policy.
- Coordinate projection and parameterization.
- B-spline equation and control lattice.
- Regularized least-squares equation; all strengths strictly positive.
- Forward encoding and target decoding.
- Mask handling and vertical-coordinate construction.
- Reverse model and exact MPAS target locations.
- Exact wet-ROMs polygon-union coverage and conservative vertical-support rule.
- Error formulas and eligibility.
- Conservation, bounds, spatial-subset, and cost metrics.
- Explicit decomposition showing why round-trip error contains forward and
  reverse errors.

### 4. Experimental design

- Dataset table and provenance.
- Experiment matrix E1–E10 below.
- Baselines and fairness rules.
- Reproducibility: revision, dirty state, hashes, settings, output manifest,
  thread count, repeats.
- Predeclare primary metrics to keep the large parameter study interpretable.

### 5. Results

Suggested order:

1. Implementation and reverse-loop validation.
2. Forward control-lattice convergence.
3. Degree and regularization tradeoff.
4. Cross-domain and four-mesh behavior.
5. Conservation, bounds, and spatial failure cases.
6. Comparison with conventional remapping.
7. ROMS short trajectory.
8. Runtime, memory, model size, and amortization.

Do not lead with a single best RMSE. Lead with the convergence evidence that
makes the metric trustworthy.

### 6. Discussion

- Operating regime where MFA is useful.
- What continuous target-independent representation buys in practice.
- Cases where pairwise conservative weights remain the better choice.
- Round-trip limitations and proxy validity.
- Coastal masks, sharp fronts, vertical anisotropy, and parameterization.
- Extension paths: conservation constraints/correction, local refinement,
  multi-block models, vectors, fluxes, wetting/drying, time-dependent coupling.

### 7. Conclusion

- Answer each research question briefly.
- Recommend a configuration or decision process, not a universal default.
- Separate evidence demonstrated in this study from proposed future work.

## Detailed experiment matrix

### E0. Dataset and implementation checks

Purpose: prevent geometry or indexing mistakes from masquerading as numerical
results.

- Verify field units, fill values, active-level indexing, and whether data are
  point values or cell averages.
- Verify ROMS wet masks and profile widths.
- Verify MPAS vertical centroids from SSH and layer thickness.
- Check exact output ordering against in-memory decoded arrays.
- Visualize surface, middle, and deep levels.
- Report selected/core/halo cells and full/partial/uncovered classifications.
- Confirm all metric values are finite and counts sum by level.

Acceptance: deterministic counts and byte-identical metrics for repeated runs at
the same settings.

### E1. Forward control-point convergence

Primary configuration: degree 2; one fixed positive regularization selected
before the sweep.

- Bay of Bengal pilot completed at regularization strength 1: isotropic
  7³, 11³, 17³, 25³, 35³, and 45³, plus focused anisotropic refinements.
- Then test anisotropic controls, since horizontal and vertical data density and
  smoothness differ. The pilot tested 17×17×25, 25×25×17, 25×25×35,
  35×35×25, and 45×45×25.
- The pilot is forward-only: it combines in-sample source reconstruction with
  direct comparison of decoded wet-ROMs fields and does not depend on an
  unvalidated reverse model.
- Provisional decision: use 35³ for accuracy studies, 25³ for inexpensive
  exploration, and 45³ only as the current sensitivity reference. Retain
  17³/25³/35³ as the under-resolved/knee/high forward cases in E2.
- Detailed settings, results, caveats, and provenance are recorded in
  `paper/experiments/forward_control_convergence.md`.
- Domain-specific extension: use 25×25×31 for Niskine; use 55×55×45 as the
  provisional practical Gulf Stream setting and 75×75×45 as its
  high-resolution sensitivity setting. The Gulf Stream files currently lack
  3-D target coordinates, so these choices are based on source reconstruction
  over the shared regional footprint and require later target-space validation.

Report per field:

- bias, RMSE, normalized RMSE;
- median, 95th, and 99th percentile absolute error;
- maximum error and its location/depth;
- error by level;
- coast/interior, surface/deep, and low/high-gradient subsets;
- source/reference and decoded ranges;
- inventory and mean change;
- coefficient count, serialized size, encode time, decode points/s, peak memory.

Plot an accuracy–model-size Pareto curve. A useful result is a knee, not merely a
monotonic trend.

### E2. Reverse-fit convergence

- Select at least three forward models: underresolved, near the E1 knee, and
  high resolution.
- Sweep reverse controls beyond 17³ until bias, RMSE, p99, maximum error, and
  spatial maps stop changing materially.
- Check more than one reverse regularization strength if the plateau is unclear.
- Quantify the difference between the final two reverse configurations as a
  proxy uncertainty.
- Strongly preferred: withhold a subset of MPAS samples from the forward fit and
  evaluate the forward spline directly at them. Compare this direct error trend
  with the loop trend.
- Alternative: evaluate both methods against an analytic manufactured field
  sampled on the real meshes.

Acceptance: a documented reverse setting for which conclusions about forward
configuration rankings no longer change.

Niskine pilot completed: hold the 25×25×31 forward model fixed and use
25×25×55 for the high-fidelity reverse leg. The reverse-proxy RMSE is less than
5% of the in-sample forward reconstruction RMSE for both tracers, and
25×25×65 does not improve the total loop metric. Use 25×25×45 for cheaper
exploratory work where an approximately 10% reverse-to-forward component ratio
is acceptable. Detailed results are in
`paper/experiments/reverse_fidelity_niskine.md`.

### E3. Degree 1–4

Two fairness views are needed:

1. same control lattice, which compares bases under identical lattice topology;
2. similar total coefficients/model size, which compares equal representation
   budgets.

For each degree, report:

- all primary errors;
- overshoot/undershoot and out-of-range fraction;
- gradient-sensitive errors if reliable gradients can be defined;
- encoding condition/failure warnings;
- encode/decode cost.

Use at least Bay of Bengal and the strong-gradient Gulf/Jet Stream case. Degree 4
may smooth well but overshoot or cost more; degree 1 may be robust but less smooth.
The experiment should expose this rather than assume an ordering.

### E4. Positive regularization sensitivity

- Provisional logarithmic strengths: 1e-3, 1e-2, 1e-1, 1, 10.
- Check actual MFA objective scaling before fixing these values.
- Hold degree and controls fixed.
- Plot error, p99, inventory error, and bounds violation versus strength.
- Inspect front/coast maps for smoothing.
- Choose a policy on Bay of Bengal or a designated tuning subset, then apply it
  unchanged elsewhere.

There is no unregularized experimental branch. The scientific question is how
much positive regularization is appropriate.

### E5. Domain transfer

- Bay of Bengal: canonical coastal, masked, vertically complex case.
- Niskine: smaller fully wet contrast case.
- Gulf/Jet Stream: strong-gradient and mesh-resolution case.
- Repeat a compact set selected from E1–E4.
- Normalize field errors so differing ranges do not dominate comparison.
- Report whether one control/regularization policy generalizes.

### E6. Four-mesh resolution experiment

After confirming mesh semantics:

- Tabulate cell count, wet count, spacing distribution, vertical layout, and
  nesting/coverage for grid0–grid3.
- Keep physical comparison region fixed.
- Plot error versus median cell spacing and versus cell count.
- Plot control coefficients required to reach target normalized RMSE.
- Plot decode time versus number of target points.
- Look for saturation at source information content.
- If only target resolution varies, say so and do not call it source convergence.
- If source and target vary together, add a crossed experiment if possible to
  separate their effects.

### E7. Conservation and admissibility

This is required, not optional, because temperature and salinity coupling invites
questions about heat/salt inventories.

- Define a geometrically common wet volume.
- Compare volume-weighted mean and total tracer inventory.
- Measure local minimum/maximum creation and fraction outside an accepted range.
- Separate coast/interior and bottom/surface.
- Add gradient bins to find front smearing.
- Compare all diagnostics with a conservative baseline.

If post-hoc mass correction is tested, report uncorrected and corrected results,
including whether correction worsens local error or bounds.

### E8. Conventional baseline

Minimum:

- first-order conservative ESMF/SCRIP or the method currently used by the group;
- a simple interpolation baseline if it can be made geometrically fair.

Preferred:

- TempestRemap or another higher-order conservative/consistent method.

Fair comparison checklist:

- identical source/target geometry and masks;
- identical vertical transfer policy, or horizontal and vertical errors reported
  separately;
- same fields and common evaluation region;
- setup and repeated-application costs separated;
- weights/model storage measured;
- conservation, bounds, and spatial errors all included.

The paper becomes much more compelling if it can say *where* MFA wins rather than
only that MFA reaches a small absolute error.

### E9. ROMS trajectory

- Initialize ROMS from:
  1. selected MFA configuration;
  2. conventional conservative baseline;
  3. high-fidelity/native reference if available.
- Run identical short integrations, provisionally 10 timesteps.
- Save diagnostics at step 0 and every step.
- Compare temperature, salinity, SSH, volume/inventories, solver warnings, and
  stability.
- Plot norm difference versus step.
- Inspect whether initial high-frequency errors rapidly adjust or grow.
- Do not interpret ten steps as climate forecast validation; this tests whether
  the remapped state is a practical initialization.

### E10. Performance and reuse

Measure:

- source selection/geometry preparation;
- encoding;
- decoding;
- model/weight serialization and I/O;
- baseline weight generation and application;
- peak memory and artifact size;
- one target versus all four related targets;
- one field versus temperature+salinity sharing basis work;
- end-to-end coupling overhead relative to approximately ten ROMS steps.

Use multiple timed repetitions after a warm-up and report median and range.
Historical development timings can motivate the work but should not appear as
headline benchmark results without full current provenance.

## Proposed primary figures

1. Workflow diagram: MPAS samples → regularized MFA → ROMS points → short ROMS
   run, with the reverse diagnostic shown as a dashed validation path.
2. Maps of the three regions and four Gulf/Jet meshes.
3. Control-point convergence and accuracy–size Pareto curves.
4. Reverse-model convergence proving the forward-dominated regime.
5. Degree/regularization tradeoff, including bounds violations.
6. Spatial error maps at surface, mid-depth, and bottom/coastal slices.
7. Four-mesh error and decode-cost scaling.
8. MFA versus baseline: accuracy, inventory, bounds, setup/application/storage.
9. ROMS trajectory difference over steps 0–10.
10. Amortized cost diagram or break-even curve.

## Proposed tables

1. Dataset geometry, fields, units, masks, and provenance.
2. Method properties: target independence, conservation, monotonicity, order,
   setup, apply, and storage.
3. Primary configurations and exact numerical settings.
4. Headline accuracy/conservation/bounds by domain and method.
5. Degree comparison.
6. Runtime, memory, artifact size, and amortization.
7. Limitations and recommended use cases.

## Minimum publishable evidence

Before making the central claim, complete:

- E0 implementation checks;
- E1 control convergence on all domains;
- E2 reverse convergence and one direct/proxy check;
- E3 degree 1–4 on at least two domains;
- E4 a compact positive-regularization sweep;
- E6 the four-mesh study;
- E7 conservation and bounds;
- E8 at least one credible conventional baseline;
- E9 one short ROMS trajectory;
- E10 current, provenance-backed cost measurements.

If schedule forces a narrower paper, retain reverse convergence, conservation,
the baseline, and the trajectory. These answer more consequential practitioner
questions than a very large parameter sweep.

## Current preliminary evidence

The repository records a regularized Bay of Bengal reference with degree-2
science models, 11³ forward controls, 17³ reverse controls, and strength 1 on
both legs:

| Field | Bias | RMSE | Maximum absolute error |
| --- | ---: | ---: | ---: |
| Temperature | -0.0000915246 | 0.0156696743 | 0.344090204 |
| Salinity | 0.0000139794 | 0.0149424929 | 0.238294726 |

There are 210,667 eligible points. This is an engineering baseline with known
settings but no retained full manifest-bearing run bundle. It should not be
presented as a final scientific result until reproduced and placed in the larger
experiment matrix.

## Author decision log

- [ ] Confirm Gulf Stream versus Jet Stream naming.
- [ ] Confirm model/component names and data provenance.
- [ ] Choose the conventional method currently used by the intended audience.
- [ ] Decide whether the paper studies initialization only or periodic forcing.
- [ ] Fix the ROMS step count and physical duration.
- [ ] Define success tolerances for accuracy, inventory, and bounds before final
      comparisons.
- [ ] Choose target venue and adapt length/style only after the evidence exists.
