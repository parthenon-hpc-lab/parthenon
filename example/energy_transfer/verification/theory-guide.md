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

Earlier versions derived `chi` for each pair from the components of the
separation vector along and across the guide. That number is set by the
sampled angle, `(dz/v_A) cot(theta)`, and does not depend on the shape of
the eddies: on synthetic fields it changed by less than 10 % while the
elongation changed by a factor of eight. It was removed, together with the
pair timescale moments (`timescale_valid_count`, `alfven_time_sum`,
`nonlinear_time_*`, `chi_*`, `aligned_chi_*`). Do not use these entries of
older exports to test critical balance.
