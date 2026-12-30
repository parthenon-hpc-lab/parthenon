<!-- This file was made in part with generative AI. -->

# Snapshot state, spectra and forcing

The manufactured variable-density fixture checks the volume and mass weights,
kinetic and magnetic Parseval sums, thermal energy, and both reference-density
Elsässer spectra. It compares FU summed over the complete shells with the
direct spatial sum of `rho u · a_drive`. The Alfvén-wave fixture checks the
perpendicular and parallel bins of the mean-field-frame spectrum. These
checks establish the energy normalization and separate physical compressible
energy from the constant-reference-density comparison. [Original MHD verification](compressible-basis.md) ·
[Manufactured test and FFT oracle](../test_snapshot_diagnostics.py)

The reference export carries source time, cycle, solver revision and the
restriction lineage. Reports flag acceleration as unavailable for this
snapshot. The instantaneous FU calculation requires the spatial acceleration
field. Both restricted grids agreed on the kinetic and magnetic spectrum
normalizations and gave a magnetic integral length of 0.02256 in the code
box units, using the `E_B/k_phys` moment with the DC excluded.
[GPU pilot results](theory-snapshot.md#verification-records)

```bash
python example/energy_transfer/test_snapshot_diagnostics.py "$cpu" --ranks 4
python example/energy_transfer/test_snapshot_diagnostics.py "$gpu" --ranks 2 --single
```

## Validity of the mean-field frame

`mean_frame = true` writes the spectrum only if `|<B>|/B_rms` reaches
`mean_frame_min_ratio` (default 0.01) and the mean exceeds `field_floor`.
The ratio is always stored as `theory_mean_field_ratio` when the state moments
or the mean-field frame are requested, and `mean_frame_available` holds the
decision. The absolute floor alone accepts zero-net-flux data: sampling every
fourth cell of the reference snapshot leaves a mean of `6e-5` times the RMS
field, which is far above the default floor of `1e-12` but does not define
a physical direction.
