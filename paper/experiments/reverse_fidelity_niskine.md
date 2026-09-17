# Experiment 2: Niskine reverse-fidelity convergence

Status: completed 2026-09-17.

## Purpose

The MPAS-Ocean–ROMS–MPAS-Ocean loop is useful only if the reverse fit is
sufficiently accurate that it does not dominate the measured error. This study
holds the selected Niskine forward model fixed, refines only the reverse MFA,
and measures:

1. convergence of the complete round-trip error;
2. sensitivity of the reconstructed MPAS-Ocean field to the reverse lattice;
3. the additional discrepancy introduced by resampling and fitting the
   forward-decoded ROMS field; and
4. whether horizontal or vertical reverse controls are more valuable.

The round trip remains a proxy, not an independent truth test. In particular,
the direct forward component below is the in-sample forward reconstruction
error at eligible MPAS-Ocean points. It does not measure the unknown error at
ROMS points.

## Fixed configuration

- Domain: Niskine
- Source: `data/mpas_grid_tstep0.h5m`
- Target: `data/roms_3d_projected_niskine.h5m`
- Fields: potential temperature and salinity
- Spline degree: 2 on both legs
- Forward controls: 25×25×31
- Forward and reverse regularization strength: 1
- Penalty: second derivative only (`reg1and2=0`)
- Target population: 21,868 wet ROMS cells × 100 levels
- Source selection: 987 core MPAS-Ocean cells plus 128 fitting-halo cells
- Round-trip population: 50,750 active levels from fully covered core cells
  with vertically supported target profiles
- Thread limit: `MFA_NUM_THREADS=18`
- MFA serialization: disabled
- Timings: one observation per configuration

The forward fit, decoded ROMS field, eligibility population, and regularization
are identical in every run. Only the reverse control lattice changes.

## Metrics and error decomposition

For original source values \(f\), the forward MFA evaluated at the same
eligible source points \(\widehat f_F\), and the round-trip result
\(\widehat f_R\), the reported decomposition is

\[
  \widehat f_R-f =
  (\widehat f_R-\widehat f_F) + (\widehat f_F-f).
\]

The second term is the in-sample forward reconstruction component. The first is
the **reverse-proxy component**: the additional discrepancy caused by sampling
the forward MFA on ROMS, fitting the reverse MFA, and decoding it back at the
source points. The two RMSE values do not add algebraically because their errors
can correlate, but their ratio is a useful scale comparison.

Round-trip metrics include bias, RMSE, range-normalized RMSE, median/p95/p99
absolute error, maximum error, ranges, out-of-range counts, and per-level
values. Successive round-trip fields are also compared directly on the same
eligible population.

## Isotropic sweep

| Reverse controls | Sites | Temperature RMSE | Temperature p99 | Salinity RMSE | Salinity p99 | Reverse encode (s) |
|---|---:|---:|---:|---:|---:|---:|
| 7³ | 343 | 0.153778 | 0.462742 | 0.0177154 | 0.0521502 | 1.80 |
| 11³ | 1,331 | 0.0659612 | 0.214167 | 0.0101882 | 0.0334816 | 1.91 |
| 17³ | 4,913 | 0.0284880 | 0.107491 | 0.00408307 | 0.0150260 | 2.17 |
| 25³ | 15,625 | 0.0155283 | 0.0599768 | 0.00203133 | 0.00811098 | 3.27 |
| 35³ | 42,875 | 0.0142611 | 0.0546710 | 0.00186636 | 0.00715398 | 14.41 |
| 45³ | 91,125 | 0.0140028 | 0.0536315 | 0.00184356 | 0.00714614 | 102.79 |

The round-trip RMSE falls rapidly through 25³ and approaches a plateau by 35³.
Refining 35³ to 45³ improves temperature RMSE by 1.81% and salinity RMSE by
1.22%, while reverse encode time increases by a factor of 7.13. The p99
salinity error changes by only 0.11%. Maximum errors are not monotonic:
temperature maximum error is 0.1836 at 25³, 0.2142 at 35³, and 0.1852 at 45³.
This confirms that the lattice decision should not use aggregate RMSE alone.

The direct difference between the 35³ and 45³ round-trip fields has RMSE
0.003346 for temperature and 0.0005029 for salinity. These are 0.0414% and
0.113% of the respective 35³ field ranges.

## Directional refinement

| Reverse controls | Sites | Temperature RMSE | Salinity RMSE | Reverse-proxy temperature RMSE | Reverse-proxy salinity RMSE | Encode (s) |
|---|---:|---:|---:|---:|---:|---:|
| 25×25×25 | 15,625 | 0.0155283 | 0.00203133 | 0.00665348 | 0.000960882 | 3.27 |
| 25×25×35 | 21,875 | 0.0144082 | 0.00189179 | 0.00307926 | 0.000448893 | 5.36 |
| 35×35×25 | 30,625 | 0.0153908 | 0.00200758 | 0.00693951 | 0.00100448 | 7.98 |
| 25×25×45 | 28,125 | 0.0140652 | 0.00185343 | 0.00146181 | 0.000186979 | 8.80 |
| 25×25×55 | 34,375 | 0.0140563 | 0.00185527 | 0.000623583 | 0.0000854110 | 12.14 |
| 25×25×65 | 40,625 | 0.0140910 | 0.00185719 | 0.000588619 | 0.0000882971 | 17.07 |
| 35×35×45 | 55,125 | 0.0139151 | 0.00182754 | 0.00246399 | 0.000348499 | 22.29 |
| 45×45×45 | 91,125 | 0.0140028 | 0.00184356 | 0.00173763 | 0.000231533 | 102.79 |

At comparable cost, vertical refinement is much more useful. The
25×25×35 lattice has fewer sites and lower total and reverse-proxy errors than
35×35×25 for both fields. This agrees with the forward Niskine study, which
also found greater value in vertical controls.

The vertical branch reaches its practical plateau at 25×25×55. Refining to
25×25×65 changes the round-trip field by an RMSE of 0.0006458 for temperature
and 0.00008006 for salinity. Total RMSE becomes 0.25% and 0.10% worse,
respectively, while encode time rises by 41%. The nonmonotonic movement is
smaller than the forward error scale and does not justify the additional
controls.

## Selected reverse setting

Use **25×25×55** as the high-fidelity Niskine reverse lattice.

At this setting:

- temperature round-trip RMSE is 0.0140563 (0.1752% of range), p99 absolute
  error is 0.0536416, and maximum absolute error is 0.182488;
- salinity round-trip RMSE is 0.00185527 (0.4098% of range), p99 absolute error
  is 0.00728293, and maximum absolute error is 0.0194984;
- reverse-proxy RMSE is 4.43% of the forward component for temperature and
  4.61% for salinity;
- 19 temperature samples (0.0374%) and one salinity sample (0.00197%) lie
  outside the original eligible-point range; and
- reverse encoding takes 12.14 s in the single recorded run.

For cheaper exploratory work, **25×25×45** is reasonable: its reverse-proxy
RMSE is approximately 10.4% of the forward component for temperature and
10.1% for salinity. The 25×25×55 setting is preferred when round-trip error is
used as evidence about the forward model.

## Interpretation and limitations

This study establishes that the Niskine loop can be made insensitive to
additional reverse resolution at the scale of the measured forward
reconstruction error. It does not prove that the forward ROMS field is accurate:

- the forward component is measured at source points used in fitting;
- error cancellation between forward and reverse components remains possible;
- the spline represents point samples, not guaranteed cell averages;
- conservation and independent ROMS-space truth are not assessed here; and
- timings are single development measurements from a dirty worktree.

A withheld-source or manufactured-field study remains desirable as an
independent check. The complete machine-readable summary and per-level metrics
are stored beside this document, and publication figures are generated by
`scripts/plot-reverse-convergence.py`.
