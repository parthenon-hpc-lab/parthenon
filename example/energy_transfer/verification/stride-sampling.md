# First-cell sampling and reference snapshot exports

The half-resolution run selects `field[::2, ::2, ::2]` in source array order
`[z, y, x]`. For each local box, the reader starts at twice the global coarse
index and keeps offsets `0, 2, 4, …` along each axis. Conserved variables are
sampled before the pressure and velocity reconstruction. Point sampling
retains the original values and can alias unresolved modes into the coarse
spectrum. [Fourier restriction verification](resolution-and-numerics.md)

The manufactured spectrum test compares BP5 outputs from a distributed
`16³ → 8³` read to full-complex NumPy Fourier transforms of the exact slice.
Distinct even/odd density contrasts on all three axes make the zero-mode
power sensitive to the sampling origin. The test checks power for density,
velocity, density-weighted velocity, and magnetic field, as well as mode
counts, wavenumber sums, and BP5 sampling metadata.
[Manufactured spectrum test](../test_spectra.py)

```bash
python example/energy_transfer/test_spectra.py "$cpu" --ranks 4
python example/energy_transfer/test_spectra.py "$gpu" --ranks 2 --single
```

Both sample decks were used at the native resolution and on the `256³`
grid. The shared spectra check that the legacy and MHD inputs use the same
fields at each resolution. The legacy exports are checked against the
matrix-quadrant identity for density-weighted flux. The MHD exports are
checked against the Elsässer and kinetic/magnetic transfer identities.
[Reference snapshot instructions](../plan.md#reference-snapshot-input-decks) ·
[Legacy flux test](../test_flux.py) ·
[Compressible basis check](compressible-basis.md)

## Results

The manufactured spectrum check passed with the double-precision CPU build
at one and four ranks and with the single-precision CUDA build at two ranks.
The snapshot cases used the CUDA build on two A100 GPUs per case.

| Export | Grid | BP5 components | Wall time (s) | Maximum scaled residual |
|---|---:|---:|---:|---:|
| Legacy full | 512³ | 26 | 157.45 | 1.74e-8 |
| Legacy half | 256³ | 26 | 20.54 | 1.10e-8 |
| MHD full | 512³ | 147 | 426.56 | 4.18e-7 |
| MHD half | 256³ | 147 | 61.02 | 6.72e-7 |

The legacy residual is the largest discrepancy between the direct weighted
flux and its matrix-quadrant sum, scaled by the peak flux for each term.
The MHD residual is the largest required residual reported by the
compressible verification, including transfer-basis and conservation checks.
All components were finite and stored in one chunk from rank 0. The mode
counts were 134,217,728 and 16,777,216, respectively. All shared spectrum
records agreed between decks at each resolution with a relative tolerance
of `5e-10` and exact agreement for counts.

The retained results include the decks, commands, logs, build details, and
the residuals for each case in `runs.json`. To verify the BP5 files again,
run the following command from the repository root.

```bash
output=/scratch/B/pgrete/hpc-workspace/data_ref/mhd/energy-transfer-00020.C9IqA1
python "$output/check-outputs.py" "$PWD"
```
