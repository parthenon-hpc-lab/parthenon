<!-- This file was made in part with generative AI. -->

# MHD theory diagnostics on periodic snapshots

These opt-in diagnostics implement the single-snapshot measurements in the two
development plans. They share the energy-transfer executable's Parthenon mesh,
FFT decomposition, fields, projection and Nyquist derivative. Dense fields
stay in C++ device memory. The Python workflow launches the analysis and
checks or plots reduced BP5 arrays. [Alfvénic Mach number and tension plan](../future-development-plan.md) ·
[Snapshot diagnostics and theory plan](../../../../examhdturb/docs/mhd-snapshot-diagnostics-plan.md)

## Products and conventions

| Product | Contents and axes |
|---|---|
| State and spectra | Volume and mass-weighted raw moments, actual forcing-field availability, physical energy/power and a separate constant-reference-density Elsässer spectrum. The optional mean-field-frame spectrum has axes `[abs(k_parallel), k_perp, moment]` and a validity flag. It needs a mean field above both `field_floor` and `mean_frame_min_ratio`, each times the RMS field. |
| Cell joint histograms | Requested pairs of cell quantities with volume and mass weights. The same selection works for gas quantities in hydro mode. [Conditional PDFs](joint-histograms.md) |
| Windowed local spectrum | With `windows` in `<theory/local_spectra>`, subtract each squared-taper-weighted window mean and accumulate fluctuation power relative to the window's magnetic guide. Save removed mean power separately. Retain radial fluctuation power for windows with an unresolved guide and for the window Nyquist planes. [Estimator and verification](local-spectrum.md) |
| Local octave statistics | Half-open velocity band `[k,2k)`, two magnetic guides `q < k` and `q < k/2`, and positive discrete heat-kernel density averages at the corresponding scales. Joint speed bins and Mach moments carry cell counts and mass weights. The magnetic field is filtered as a vector. |
| Conditioned work | UU, BUT, BUPbb, and PU use the same donor right-hand sides as the unconditioned transfers. Arrays use `[selected donor, selected receiver, reference, cutoff, Mach bin, moment]`. The second reference uses the donor octave for the first kinetic receiver when selected. The optional BUT mediator array has a leading selected mediator axis. |
| Pair structure functions | Even integer separations use symmetric endpoints about the midpoint. The directions are the three grid axes and, by default, the ten face and body diagonals at the same length, with band-limited interpolation of the endpoints. Arrays use `[separation, guide definition, direction, polar bin, azimuth bin, moment]`. The polar bins are uniform in the angle between separation and vector guide (5° by default). The azimuth bins use the cosine of the angle to the transverse velocity increment. Missing axes have separate bins. |
| Pair controls and distributions | Sharp and heat-filtered guides at each selected filter ratio, the two-point vector mean, and a strength-matched shuffled heat-guide orientation. The control keeps the local strength and draws a direction from a bounded pool in the same log-strength bin. Store signed polarity, even orientation, unweighted and weighted alignment, amplitude–angle histograms, third-order vectors and local Mach histograms. |
| Magnetic geometry and induction | Spectral current, field-line curvature, stretching and current moments, field-strength/curvature histogram, filtered acceleration and alignment, magnetic stress anisotropy, coarse turbulent EMF, guide propagation, same-band straining and sweeping, and the histogram of the local strain to propagation ratio. |

Logarithmic bin arrays store regular bins first, then underflow and overflow.
Mach arrays add weak-field and invalid-density bins. Exceptional cells retain
valid transfer work for closure. Divide a weighted sum by its corresponding
weight to obtain a conditional mean. Signed negative work remains negative.
Transfer matrices retain the `[receiver, donor]` convention and positive BUT
adds kinetic energy.

Theory spectra and octave powers are volume averages. Conditional work,
physical-space pair moments and the existing transfer records are spatial
sums. Use `k_phys = 2π k_mode / L`. The physical energy variables use code
units with `mu0 = 1`. The reference-density diagnostic uses
`rho0 = mean(rho_source)` and `E0± = |u ± B/sqrt(rho0)|²/4`. Its DC is
retained. Pair differences remove constant modes. Source density is used for
physical state weights and accelerations. The filtered density for a local
Alfvén speed uses the density of the configured MHD analysis.

The isotropic and mean-field-frame spectra split the velocity power and the
energy of `sqrt(rho) u` into solenoidal and compressive parts with the
projection used by the MHD analysis. The mean and Nyquist modes without a
discrete derivative count as solenoidal. `density_power` and
`density_dilatation = Re(conj(rho_k) (i k·u_k))` describe the density
fluctuations and their correlation with the divergence. For `sqrt(rho) u`
the compressive part includes solenoidal flow in density gradients, so use the
velocity split for the mode content of the flow.

The spectra also contain the vorticity and current power, the velocity
gradient power `k²|u|²`, and the kinetic helicity `Re(conj(u)·(i k × u))`,
next to the current helicity. From these follow, with all sums over the
fluctuations,

```text
velocity_integral_length = sum(|u|²/k) / sum(|u|²)
velocity_taylor_length   = sqrt(5 sum(|u|²) / sum(k²|u|²))
magnetic_taylor_length   = sqrt(5 sum(|B|²) / sum(|k × B|²))
```

The integral lengths are means of `1/k`. Multiply them by `2π` for a
wavelength, or by `3π/4` for the longitudinal integral scale of isotropic
incompressible turbulence. If `viscosity` or `resistivity` is given in
`<analysis/input>`, the report entry `scales` adds the Reynolds numbers
`u_rms L/nu` and `(u_rms/√3) λ/nu`, and those with `eta`. They describe the
flow only if explicit dissipation dominates. For numerical dissipation use the
[effective coefficients](dissipation.md#effective-viscosity-and-resistivity).
In the `256³` run of the [shell budget](dissipation.md) with `nu = 3e-4` they
are 108 and 64 with `λ = 0.071` box lengths.

If the mean field is at least as strong as the RMS fluctuations, the
`mean_frame` option also projects the velocity on the Alfvén, slow, and fast
eigenvectors of a uniform state with the mean density, pressure, and field.
The record `wave_modes` has the axes `[abs(k_parallel), k_perp, moment]`. For
`k_perp = 0` both transverse components count as Alfvén. The split is a
linear one. It does not show that the fluctuations propagate as waves, and it
mixes the modes when the local field direction varies.
`theory_wave_modes_available` and the speeds are stored as attributes.
In a driven 256³ run with `v_A = 1`, a sound speed of 1.36, and a compressive
fraction of 0.4 %, the modes carry 56 % (Alfvén), 44 % (slow), and 0.5 %
(fast) of the velocity power. [Test](../test_snapshot_diagnostics.py)

The guide propagation and strain outputs are band-scale spatial estimates.
Their ratio `chi± = |dz∓·∇dz±| / |v_A·∇dz±|` compares the nonlinear and
Alfvén rates of the same band and is the quantity to use for critical
balance. [Interpretation](theory-guide.md#critical-balance)
The third-order vectors
can be used in an exact-law comparison after establishing its assumptions
and taking the appropriate separation-space divergence. The outputs also
keep the physical compressible pressure and transfer rates.

## Reproduce the GPU pilot

The reference runs use two A100 GPUs per case and single-precision fields.
The common exclusive radial cutoff 24 is applied on the native grid before
sampling at the coarse cell centers. The two coarse grids use this same
filtered input, so this check isolates sampling and discrete evaluation at
the chosen bandwidth. The magnetic field is unprojected in the pilot.
The report evaluates signed fluxes inside the common complete-shell range
and records the four-shell-step split on the quarter-octave grid.

```bash
gpu=/absolute/path/to/energy-transfer
source=/scratch/B/pgrete/hpc-workspace/data_ref/mhd/parthenon.opmd.00020.bp
output=/absolute/path/to/theory-pilot
verify=example/energy_transfer/verification
for size in 64 128; do
  python "$verify/theory_pilot.py" "$gpu" "$source" "$output/$size" --size "$size"
  python "$verify/theory_report.py" "$output/$size/analysis/transfer.00020.bp" \
    "$output/$size/summary.json" --plot "$output/$size/scale-map.png"
done
```

Append `--bracket PREVIOUS FOLLOWING` to the report command when two
compatible exports bracket the source time. This produces centered
finite differences of the kinetic and magnetic shell energies, the sum of
the measured instantaneous terms, and the unaccounted signed work.

## Verification records

- [Snapshot state, spectra and forcing](theory-state.md)
- [Mach-conditioned transfer and mediator closure](theory-work.md)
- [Local guide, alignment and magnetic geometry](theory-guide.md)

All five energy-transfer CTests passed. The new manufactured regression also
passed on four CPU ranks and two A100 GPUs, including checkpoint and restart
with conditional work and theory records present. Both GPU reference exports
passed the energy and transfer checks.

| Quantity | 64³ | 128³ |
|---|---:|---:|
| Volume RMS sonic Mach | 0.40979 | 0.40979 |
| Fluctuating velocity RMS / Alfvén speed RMS | 1.84390 | 1.84390 |
| Square root of kinetic/magnetic energy ratio | 1.86254 | 1.86254 |
| Sub-Alfvénic volume fraction at octave `[8,16)`, guide `q < 8` | 0.64052 | 0.64050 |
| Same octave, guide `q < 4` | 0.35532 | 0.35609 |
| Signed mechanical flux at mode 8 per cell | 0.13790 | 0.13791 |
| Maximum scaled conditioned-work closure error | 1.21e-6 | 7.82e-7 |
| Native restriction / coarse analysis time (s) | 8.49 / 4.84 | 8.63 / 19.46 |

The local crossover is sensitive to guide bandwidth even at a fixed octave.
The resolution comparison at the common cutoff showed much smaller changes.
Both analyses identified cycle 24045 at time 5 through the snapshot metadata
and resolved the magnetic power peak in unit mode bin 5. The BP5 files,
scale-map figures, summaries, logs and exact decks are retained under
`/scratch/B/pgrete/hpc-workspace/data_ref/mhd/theory-00020.ZASdQ7`.

The pilot tests spatial estimators on one time of one run. Its imposed
mean field and the common Fourier restriction limit what it can establish
about an emergent guide in the zero-net-flux campaign. Native sheet
segmentation and field-line connectivity require separate controlled
geometry and native field verification. Temporal ordering, lifetimes,
wave frequencies and quantitative reconnection rates require additional
snapshots or solver-native EMFs. Estimating viscosity or resistivity
requires explicit coefficients or the energy budget of three
[closely spaced snapshots](dissipation.md#effective-viscosity-and-resistivity).
