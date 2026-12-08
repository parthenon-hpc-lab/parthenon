# Local parallel and perpendicular spectra

Enable the estimator in the periodic, cubic MHD theory analysis.

```text
<energy_transfer>
mhd_mode = compressible
mhd_theory = true
mhd_theory_local_windows = 16,32
mhd_theory_local_min_coherence = 0.01
```

A window of \(p\) cells uses a cell-centered, separable sine taper
\(w=\prod_d\sin[\pi(i_d+1/2)/p]\). Its origins are spaced by \(p/2\) in
each dimension and wrap periodically. The guide vector is
\(\sum w^2\boldsymbol B/\sum w^2\), using the configured magnetic projection.
Each window has its own guide, including in fields with zero box mean.
The coherence criterion is \(|\langle\boldsymbol B\rangle_{w^2}|^2 /
\langle|\boldsymbol B|^2\rangle_{w^2}\). The absolute field floor and the
coherence threshold determine which windows contribute directional power.

The C++ analysis Fourier-transforms \(w\boldsymbol u\), \(w\sqrt{\rho}\,
\boldsymbol u\), and \(w\boldsymbol B\) in each window and bins Fourier modes
using \(|k_\parallel|=|\boldsymbol k\cdot\hat{\boldsymbol B}_{\rm guide}|\)
and \(k_\perp=(|\boldsymbol k|^2-k_\parallel^2)^{1/2}\). Each transform is
normalized by \(p^3\). Its power is weighted by the ratio of window to box
volume and by real-FFT multiplicity. The squared tapers sum to unity at
every cell. Summing all reported power recovers the box-volume mean
without removing the DC. The finite window limits the Fourier resolution
to a mode spacing of \(N/p\) in box units, and the taper spreads a
monochromatic mode among nearby bins. Compare window widths before
interpreting anisotropy near this spacing.

| Record | Axis order |
|---|---|
| `mhd_theory_local_frame_spectra` | Window width, absolute parallel mode, perpendicular mode, moment |
| `mhd_theory_local_unassigned_spectra` | Window width, radial mode, moment |
| `mhd_theory_local_nyquist_spectra` | Window width, radial mode, moment |
| `mhd_theory_local_window_moments` | Window width, window statistic |

Unassigned power comes from weak or low-coherence guides. Nyquist power is
stored separately because a window mode on a Nyquist plane has ambiguous
direction. This record includes the Nyquist contribution regardless of
guide strength. Add the three spectra after summing their mode axes to
check Parseval. The moment labels identify velocity power, weighted kinetic
and magnetic energy, and the constant-reference-density Elsässer energies,
residual energy and cross helicity. Window counts distinguish weak,
low-coherence and assigned cases. Convert box mode coordinates to physical
wavenumbers with \(2\pi/L\).

The window ownership is fixed in mesh coordinates across MPI layouts.
Only the portions of windows beyond a rank's local box are exchanged, using
host-staged MPI. Each rank computes small batches of local heFFTe transforms
and reduces compact spectra. The checkpoint holds the reduced records
for each completed window width.

## Verification

The manufactured reference performs full-complex NumPy FFTs of the same
periodic windows and independently bins their power. One field has zero
net flux and guides in two different directions. Short windows recover
the dominant parallel waves in both sets of patches. Longer windows
span reversals and exercise the coherence gate. A second fixture has zero
magnetic field and exercises the unassigned spectrum. Tests check all
outputs and their closure against the full-box spectra. [Manufactured test](../test_local_spectra.py)

```bash
python example/energy_transfer/test_local_spectra.py "$cpu" --ranks 4
python example/energy_transfer/test_local_spectra.py "$gpu" --ranks 2 --single
```

All six energy-transfer CTests passed. The local spectrum regression passed
with four CPU ranks and two A100 GPUs. On the existing 128³ low-pass
reference snapshot, 98.1% of the 16-cell windows and 93.8% of the 32-cell
windows passed the guide criteria. The maximum scaled Parseval residual was
`4.51e-8`. An interrupted run resumed from the completed 16-cell spectrum
and computed the 32-cell spectrum. The reference snapshot has an imposed
mean field. The manufactured rotating fold supplies the zero-net-flux test.

The report verifies energy closure and renders directional kinetic and
magnetic power. Its summary includes the assigned window fraction and
separate power fractions. [Report code](theory_report.py)

```bash
python example/energy_transfer/verification/theory_report.py \
  transfer.00020.bp summary.json --local-spectrum-plot local-spectrum.png
```

The reference deck, restart command, BP5 result, summary and figure are
retained in `/scratch/B/pgrete/hpc-workspace/data_ref/mhd/local-spectrum-00020.5Ag1Db`.
