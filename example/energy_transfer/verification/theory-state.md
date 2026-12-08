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
