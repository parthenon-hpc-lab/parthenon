<!-- This file was made in part with generative AI. -->

# Local guide, alignment and magnetic geometry

The manufactured circular Alfvén wave gives an octave velocity amplitude
of 0.25, a sharp-guide Alfvén speed of 0.5 and therefore local Mach 0.5.
For its perpendicular increments the velocity and magnetic fluctuations
are anti-aligned. The test checks the guide propagation power and the
vanishing same-band strain on this wave. The zero-field case checks that
undefined local ratios enter weak-field bins. A divergence-free sinusoidal
fold has negligible stretching and finite magnetic-pressure structure.
Its opposite-polarity half-wavelength pairs have signed cosine −1 and
even angular correlation (P_2=1). Adding a longitudinal component and
projecting the field recovers the folded field spectra. These cases
distinguish signed coherence from a shared axis across field reversals.
[Local field and fold tests in the development plan](../../../../examhdturb/docs/mhd-snapshot-diagnostics-plan.md#2-test-the-effective-guide-field-with-zero-net-flux) ·
[Manufactured test](../test_snapshot_diagnostics.py)

For the reference pilot, compare both guide cutoffs at fixed octave, the
weighted and unweighted alignment estimators, and sharp, smooth, two-point
and shuffled orientations at fixed separation. On the 128³ grid, the
sub-Alfvénic fraction in octave `[8,16)` was 0.641 with `q < 8` and
0.356 with `q < 4`. The raw pair counts include overlapping spatial
samples. Independent snapshots or spatial blocks are required for
uncertainty estimates. [Report and plotting script](theory_report.py)

## Critical balance

The octave record `interaction_ratio` holds, for each polarity, the cell
counts of `chi± = |dz∓·∇dz±| / |v_A·∇dz±|` in logarithmic bins. The band
fields cover `[k,2k)`, `v_A` uses the heat-filtered guide at the same `k`
and the mean source density, and the last two bins hold underflow and
overflow. The report lists the ratio of the RMS rates (`chi_rms`) and the
quartiles of the local ratio. Values near one that do not depend on scale
support critical balance.

Both rates act on the actual gradients of the band, so the ratio follows
the elongation of the eddies. The regression test uses counterpropagating
waves of amplitude `a` with modes `(p,0,m)` and `(0,p,m)` on a guide field
`B0`, for which `chi = a p/(sqrt(2) B0 m)`.

On synthetic transverse fluctuations (128³, uniform density) with a measured
elongation from 1.15 to 9.18, `chi_rms` rises from 0.19 to 1.21. In a driven
256³ run with `v_A = 1` and a sonic Mach number of 0.48 it is 0.63, 0.68, 0.62,
and 0.37 for the octaves starting at `k = 4`, 8, 16, and 32, where the last one
lies in the dissipation range.

The pair structure functions give a second estimate. The report entry
`pairs.local_frame_eddies` solves
`S2(l_par, angle < cone) = S2(l_perp, angle > 90° - cone)` for the parallel
length at each separation, per polarity and guide definition, and forms
`chi± = (l_par±/v_A) (dz∓/l_perp)`. It also lists the logarithmic slope of
`l_par(l_perp)`, for which critical balance predicts 2/3 (1/2 with dynamic
alignment) and scale-independent anisotropy 1. Points without a parallel
counterpart in the measured range are empty. Request at least five to six
separations that cover the range of interest, and restrict a fit of the
slope to the inertial range. `--cone` sets the opening angle (default 10°).
The increments are those perpendicular to the guide, which lowers `l_par`
compared to an estimate from the full increments.

In a driven 256³ run with `dB/B0 = 0.26` the slopes for separations from 2
to 16 cells are 0.64 to 0.76, depending on time, polarity, and guide, and
`chi±` stays between 1.0 and 1.3 from 4 to 16 cells. The strength-matched
shuffled guide is not a null test here. Its axes stay close to the strong mean
field, so its slopes (0.71 to 0.79) hardly differ. It only separates the local
from the mean direction if the fluctuations are comparable to the mean field.
[Test of moments and inversion](../test_pair_statistics.py)

Fine angle bins matter because S2 grows strongly with the angle. Exports
with the former four bins of `|cos|` average the parallel direction over
0 to 41° and overestimate the parallel structure function by a factor of
about two (256³, `v_A = 1`, separation of 4 cells). Their
`direction_cos_edges` attribute identifies them.

Earlier versions derived `chi` for each pair from the components of the
separation vector along and across the guide. That number is set by the
sampled angle, `(dz/v_A) cot(theta)`, and does not depend on the shape of
the eddies: on synthetic fields it changed by less than 10 % while the
elongation changed by a factor of eight. It was removed, together with the
pair timescale moments (`timescale_valid_count`, `alfven_time_sum`,
`nonlinear_time_*`, `chi_*`, `aligned_chi_*`). Do not use these entries of
older exports to test critical balance.

## Intermittency

`structure_orders = P` in `<theory/pairs>` stores the structure functions
`<|x|^p>` for `p = 1..P` and the distributions of the increments for each
separation, guide definition, and polar bin, summed over the directions.
The increments `x` are

- `velocity_longitudinal` and `magnetic_longitudinal`, the component along
  the separation (`B/sqrt(rho0)` for the field),
- `velocity_transverse` and `magnetic_transverse`, two components across the
  separation, each counted as one sample, and
- `zplus_perpendicular` and `zminus_perpendicular`, the magnitude
  perpendicular to the guide.

Six orders are a good start. The option is off by default because it adds
about 50 sums per pair and guide. The distributions use 16 bins per
decade of `|x|/theory_pair_increment_scale` for both signs of `x`, followed by
underflow and overflow. The scale is the RMS of the velocity and magnetic
fluctuations. The last column of the moments is the signed cube.

The report entry `pairs.intermittency` lists, for all angles and for the cones
along and across the guide (`--cone`),

- `structure_functions`,
- `flatness` `<x⁴>/<x²>²`, which is 3 for a Gaussian component and 2 for the
  magnitude of two Gaussian components,
- `skewness` `<x³>/<x²>^(3/2)`, meaningful for the longitudinal increments,
- `relative_exponents`, the local slopes `dlog S_p / dlog S_3` between
  consecutive separations, and
- `resolved`, which is false if fewer than 100 samples contribute to the peak
  of `|x|^p` times the distribution.

Compare the relative exponents with `p/3` for self-similar scaling, with
`p/9 + 2[1 - (2/3)^(p/3)]` for vortex filaments, and with
`p/9 + 1 - (1/3)^(p/3)` for current sheets. Relative exponents extend the scaling
range, but they do not replace it. Check that they are constant over
several separations. Pairs in one snapshot are correlated, so the number of
samples overstates the statistical confidence. Average several snapshots for
orders above four.

In a driven 256³ run with `nu = 3e-4`, the flatness of the longitudinal
velocity increments decreases from 4.5 to 3.4 and their skewness from -0.27 to
-0.15 for separations from 4 to 32 cells. The perpendicular `z+` increments
have relative exponents of 1.38 to 1.66 for `p = 6` over all angles, clearly
below the self-similar value of 2.
[Test of moments and distributions](../test_pair_statistics.py)
