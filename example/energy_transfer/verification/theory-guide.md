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
