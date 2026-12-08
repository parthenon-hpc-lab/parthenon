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

For each field \(X\in\{\boldsymbol u,\sqrt{\rho}\boldsymbol u,\boldsymbol B\}\),
the C++ analysis computes \(\mu_X=\sum w^2X/\sum w^2\) and Fourier-transforms
\(w(X-\mu_X)\). A constant guide then contributes only to the separate
mean-power record. With the earlier estimator, a constant field retained
about 54% of its tapered power at DC for a 16-cell window and spread the
other 46% into nonzero modes. The new spectra bin the fluctuations
using \(|k_\parallel|=|\boldsymbol k\cdot\hat{\boldsymbol B}_{\rm guide}|\)
and \(k_\perp=(|\boldsymbol k|^2-k_\parallel^2)^{1/2}\). Each transform is
normalized by \(p^3\). Its power is weighted by the ratio of window to box
volume and by real-FFT multiplicity. The squared tapers sum to unity at
every cell. The mean contribution uses weight \(\sum w^2/N^3\) for each
window. The decomposition closes because
\(\sum w^2|X|^2=\sum w^2|X-\mu_X|^2+|\mu_X|^2\sum w^2\).
The same identity applied to sums, differences, and the cross term preserves
the Elsässer and cross-helicity moments. The fluctuation transform retains
its own DC coefficient, since its taper uses \(w\) and the removed mean uses
\(w^2\). The finite window limits Fourier resolution
to a mode spacing of \(N/p\) in box units, and the taper spreads a
monochromatic mode among nearby bins. Compare window widths before
interpreting anisotropy near this spacing.

| Record | Axis order |
|---|---|
| `mhd_theory_local_frame_spectra` | Window width, absolute parallel mode, perpendicular mode, moment |
| `mhd_theory_local_unassigned_spectra` | Window width, radial mode, moment |
| `mhd_theory_local_nyquist_spectra` | Window width, radial mode, moment |
| `mhd_theory_local_mean_power` | Window width, moment |
| `mhd_theory_local_window_moments` | Window width, window statistic |

Unassigned power comes from weak or low-coherence guides. Nyquist power is
stored separately because a window mode on a Nyquist plane has ambiguous
direction. This record includes the Nyquist contribution regardless of
guide strength. Add the three fluctuation spectra after summing their mode
axes, then add mean power to check Parseval against the full-box spectra.
The moment labels identify velocity power, weighted kinetic
and magnetic energy, and the constant-reference-density Elsässer energies,
residual energy and cross helicity. Window counts distinguish weak,
low-coherence and assigned cases. Convert box mode coordinates to physical
wavenumbers with \(2\pi/L\).

The window ownership is fixed in mesh coordinates across MPI layouts.
Only the portions of windows beyond a rank's local box are exchanged, using
host-staged MPI. Each rank stages small batches of windows and runs the
individual heFFTe transforms with a shared single-transform workspace.
The checkpoint holds the reduced records
for each completed window width.

## Verification

The manufactured reference performs full-complex NumPy FFTs of the same
periodic windows and independently bins their power. One field has zero
net flux and guides in two different directions. Short windows recover
the dominant parallel waves in both sets of patches. Longer windows
span reversals and exercise the coherence gate. A second fixture has zero
magnetic field and exercises the unassigned spectrum. A uniform oblique field
and uniform velocity test verify zero fluctuation power and all seven analytic
mean moments. The MPI fixture splits the grid along x, and an interruption
after the first window-width checkpoint exercises reuse. The tests check
spectral closure against the full-box spectra. [Manufactured test](../test_local_spectra.py)

```bash
python example/energy_transfer/test_local_spectra.py "$cpu" --ranks 4
python example/energy_transfer/test_local_spectra.py "$gpu" --ranks 2 --single
```

All six CPU energy-transfer CTests passed. The window regression also
passed on four CPU ranks and two A100 GPUs. The 128³ low-pass reference
rerun on two A100 GPUs resumed from the completed 16-cell spectrum and
computed the 32-cell spectrum. The closure error across all moments and
both window widths was `5.12e-8` relative to the larger of unity and the
full-box moment magnitude. The reference snapshot has an imposed mean field.

| Window width (cells) | Windows with a guide | Kinetic energy in window means | Magnetic energy in window means |
|---|---:|---:|---:|
| 16 | 98.10% | 79.85% | 25.52% |
| 32 | 93.75% | 57.27% | 8.58% |

Window means include field structure at and above the window scale. Their
fractions can exceed one for signed moments when fluctuations of opposite
sign partially cancel the means, as for the 16-cell residual energy here.
The manufactured rotating fold supplies the zero-net-flux test.

The report verifies energy closure and renders directional kinetic and
magnetic fluctuation power. Its summary includes the assigned window fraction
and the power fraction in each of the four records. [Report code](theory_report.py)

```bash
python example/energy_transfer/verification/theory_report.py \
  transfer.00020.bp summary.json --local-spectrum-plot local-spectrum.png
```

The reference deck, restart script and logs, BP5 result, summary and figure are
retained in `/scratch/B/pgrete/hpc-workspace/data_ref/mhd/local-spectrum-demeaned-00020.l9o6VC`.
Copy the deck and script to a fresh directory and run
`python run-restart-check.py "$gpu"` from that directory. The earlier total-power pilot remains in
`/scratch/B/pgrete/hpc-workspace/data_ref/mhd/local-spectrum-00020.5Ag1Db`.
