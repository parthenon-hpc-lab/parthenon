# Hydro snapshot analysis

Use the ordinary periodic cubic snapshot deck with the following options
in the analysis blocks. Set the grid and the input path to match the snapshot.

```ini
<analysis/input>
physics = hydro

<theory/transfers>
enabled = true

<theory/state>
enabled = true

<theory/spectra>
enabled = true

<theory/joint_histograms>
pairs = rho:sonic_mach,pressure:kinetic_energy
```

Primitive input uses density, velocity, and pressure. For
`quantity_type = conserved`, the reader uses momentum and computes
\(p=(\gamma-1)(E-\rho\lvert u\rvert^2/2)\). `read_acceleration = true` loads the
optional acceleration field. The reader needs no magnetic data. Hydro
restriction writes gas variables to a reusable primitive BP5 input.

Hydro shares the MHD shell geometry and the grouped theory records.
The skew spectral operators produce kinetic advection `UU`, pressure work
`PU`, the paired thermal exchange `SUP` and `USP`, internal-energy
redistribution `SS`, root-density redistribution `RR`, and optional
forcing `FU`. `PU` and `SUP` use different donor decompositions of gas
pressure work. `<theory/mediators>` enables the supported hydro mediator matrices.
The snapshot blocks also provide state moments, isotropic spectra, octave
kinetic and velocity power, and selected cell histograms. The
`input_physics` attribute identifies hydro exports.
Magnetic-guide diagnostics require an MHD mode. [Histogram options](joint-histograms.md)

## Verification

The regression reads primitive and conserved gas BP5 inputs with no
magnetic records. It compares transfers, mediator columns and energies
with the zero-field MHD limit. It also checks pressure dilatation using
a NumPy spectral derivative, the thermal exchange transpose identity,
and the kinetic energy sum from the original cells. A separate test step
writes and reuses a restricted hydro BP5. [Regression](../test_state_joint.py)

The checks passed on two CPU MPI ranks and two A100 GPUs. The CUDA
primitive-to-conserved comparison and pressure-exchange transpose check
use a matrix-scaled absolute tolerance of `1e-5`, with a unit floor on
the scale to handle near-zero entries.

```bash
python example/energy_transfer/test_state_joint.py "$cpu" --ranks 2
python example/energy_transfer/test_state_joint.py "$gpu" --ranks 2 --single
```
