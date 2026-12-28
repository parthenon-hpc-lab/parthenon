# Energy Transfer Analysis — Application Plan

## Purpose

GPU-portable shell-to-shell energy transfer analysis for turbulent MHD flows,
built on the Parthenon framework's FFTManager (HeFFTe backend). Replaces the
CPU-only Python implementation in `external/energy-transfer-analysis/`.

## File Structure

```
example/energy_transfer/
├── energy_transfer_driver.hpp   -- EnergyTransferDriver class (inherits Driver)
├── energy_transfer_driver.cpp   -- main(), ProcessPackages(), ProblemGenerator(), Execute()
├── CMakeLists.txt               -- builds "energy-transfer" target, links ADIOS2
├── parthinput.example           -- sample input deck (64^3, periodic, linear bins)
└── plan.md                      -- this file

external/energy-transfer-analysis/testing/
└── enzo_to_bp5.py              -- Python script: Enzo data (via yt) → ADIOS2/bp5
```

Registered in `example/CMakeLists.txt` via `add_subdirectory(energy_transfer)`.

## Architecture

Follows the standard Parthenon driver pattern:

1. `main()` — ParthenonManager setup, register callbacks, init, execute, finalize
2. `ProcessPackages()` — conditionally registers mesh fields (only when not reading
   from file). Uses `DoesParameterExist("energy_transfer", "input_file")` to decide.
3. `ProblemGenerator()` — no-op (data loading handled in Execute)
4. `EnergyTransferDriver::Execute()` — full analysis workflow

## Data Input

Two mutually exclusive modes, selected by presence of `input_file` in the
`<energy_transfer>` input block:

### Mode 1: ADIOS2/bp5 file (`input_file = path/to/data.bp`)

- Reads directly into flat device arrays, bypassing meshblock fields entirely
- File must end in `.bp`; validated at runtime
- File dimensions validated against mesh configuration (`[Nz, Ny, Nx]`)
- Always reads as `double` from file; converts to `Real` if built with single precision
- Uses ADIOS2 deferred mode: all variables queued, single `PerformGets()` flush
- Each rank reads its local chunk via `SetSelection` based on `UniformGridHelper::LocalMeshBox`
- Python conversion script: `external/energy-transfer-analysis/testing/enzo_to_bp5.py`

### Mode 2: Meshblock fields (no `input_file` parameter)

- Registers `rho`, `vel`, `mag`, `acc`, `pres` fields in `ProcessPackages`
- Gathers from meshblocks into flat arrays via `UniformGridHelper::FlatIndex`
- Intended for use when coupled to a running simulation or custom `ProblemGenerator`

Both paths feed into a shared `ComputeW` kernel: `W = sqrt(rho) * U`.

## Algorithm

### Phase 1: Setup

- Read configuration from `<energy_transfer>` input block
- Build shell edge array (linear or logarithmic binning)
- Load fields (ADIOS2 or meshblock gather, see above)
- Compute derived fields: `W = sqrt(rho) * U`, `b = B / sqrt(rho)`
- Forward FFT: `FT_W`, `FT_U`, `FT_B`, `FT_b`, `FT_P`, `FT_Acc` (conditionally)
- Precompute `div(U)` spectrally (single IFFT)

### Phase 2: Shell-to-Shell Transfer (double loop)

```
For each Q shell:
  Shell-filter Q-dependent fields (IFFT of masked Fourier coefficients)
  Compute Q-dependent derivatives (fused shell-filter + spectral derivative)
    - UdotGradW_Q = sum_j U_j * d(W_Q_i)/dx_j      (9 IFFTs, if UU)
    - UdotGradB_Q = sum_j U_j * d(B_Q_i)/dx_j      (9 IFFTs, if BB)
    - bDotGradB_Q = sum_j b_j * d(B_Q_i)/dx_j      (9 IFFTs, if BUT)
    - bDotGradW_Q = sum_j b_j * d(W_Q_i)/dx_j      (9 IFFTs, if UBTb)
    - grad(B.B_Q)/(2*sqrt(rho))                    (4 FFTs, if BUPbb)
    - div(W_Q/(2*sqrt(rho)))                       (4 FFTs, if UBPbb)
    - gradP_Q     = grad(P_Q) / sqrt(rho)           (3 IFFTs, if PU)
    - Acc_Q       = shell-filtered acceleration      (3 IFFTs, if FU)

  For each K shell:
    Shell-filter W_K (3 IFFTs)
    Shell-filter B_K (3 IFFTs, if BB)

    Compute inner products (parallel_reduce + MPI_Allreduce):
      UUA(K,Q) = -sum(W_K * UdotGradW_Q)
      UUC(K,Q) = -0.5 * sum(W_K * W_Q * DivU)
      BBA(K,Q) = -sum(B_K * UdotGradB_Q)
      BBC(K,Q) = -0.5 * sum(B_K * B_Q * DivU)
      BUT(K,Q) = +sum(W_K * bDotGradB_Q)
      UBTb(K,Q) = +sum(B_K * (bDotGradW_Q + W_Q * Divb))
      BUPbb(K,Q) = -sum(W_K * grad(B.B_Q)/(2*sqrt(rho)))
      UBPbb(K,Q) = -sum(B_K * B * div(W_Q/(2*sqrt(rho))))
      PU(K,Q)  = -sum(W_K * gradP_Q)
      FU(K,Q)  = +sum(W_K * sqrt(rho) * Acc_Q)
```

### Phase 3: Output

Single ADIOS2/bp5 file via openPMD. Each transfer term stored as a named
2D mesh dataset. Shell edges and metadata stored as iteration attributes.

### Optional Direct Hydrodynamic Cross-Scale Flux

`compute_flux_U` and `compute_flux_W` independently enable direct fluxes for
`X = U` and `X = W = sqrt(rho) U`, respectively. Both default to false. To run
only the direct flux calculation, set `compute_UU = false` (its default is true)
and leave all other shell-transfer switches false. Disable all `compute_spec_*`
switches as well when only fluxes are needed. No transfer matrices are allocated
and the double loop is skipped when all shell-transfer switches are false.

At cutoff `c = shell_edges[s]`, define `X_<` using modes in
`(shell_edges.front(), c]` and `X_>` using `(c, shell_edges.back()]`. Then compute

```
flux_X/advection   = -sum_x X_> . (U . grad) X_<
flux_X/compression = -0.5 sum_x X_> . X_< div(U)
flux_X/total       = advection + compression
```

The advecting velocity and its divergence are unfiltered. The unweighted option
uses the same advection/compression decomposition with `W` replaced by `U`;
for incompressible velocity the compression contribution vanishes. This is the
hydrodynamic redistribution term; pressure work and forcing are not included.

Positive flux denotes transfer from lower to higher wavenumbers. Values are
spatial sums, matching the transfer matrices; divide by `Nx*Ny*Nz` for spatial
averages. In particular, the weighted flux at index `s` equals
`sum(UU[s:, :s])`, and its components equal the corresponding sums of `UUA`
and `UUC`. The unweighted result equals this construction with `W` replaced by
`U`. At uniform density `rho0`, weighted flux is `rho0` times unweighted flux.

The mode range deliberately matches the configured shells, including their
exclusion of the mean mode and any truncation at the last edge. The mean velocity
is still included in the advecting field. Each output contains `n_shells + 1`
values, one per shell edge; the first and last are exactly zero because one
filtered set is empty. Shell edges must be strictly increasing.

The direct calculation needs 15 inverse transforms per interior cutoff per
enabled field (six for the two filtered vectors and nine for derivatives),
with linear work in the number of cutoffs and fixed-size device scratch arrays.
It does not sum or construct individual shell transfers. Device and MPI
reductions, and flux output, use double precision even in single-precision builds.

Output meshes `flux_u` and `flux_w` each have the components `advection`,
`compression`, and `total`. Iteration attributes `flux_cutoffs`,
`flux_sign`, `flux_normalization`, and `flux_mode_range` describe the conventions.
For example:

```python
s = io.Series("transfer.%05T.bp", io.Access.read_only)
it = s.iterations[0]
cutoffs = it.get_attribute("flux_cutoffs")
flux_w = it.meshes["flux_w"]["total"].load_chunk()
s.flush()
```

`test_flux.py` checks against an independent NumPy shell-transfer calculation
and against the driver's weighted matrices. It covers varying and constant
density, primitive and conserved inputs, each flux enabled alone, linear/log/test
bins, and a single shell. It requires `numpy`, `adios2`, and `openpmd_api`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python example/energy_transfer/test_flux.py \
    build-test/example/energy_transfer/energy-transfer
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python example/energy_transfer/test_flux.py \
    build-test/example/energy_transfer/energy-transfer --ranks 4
# Add --single when testing a Real=float build.
```

When regression testing is enabled and these Python modules are available at
configuration time, the serial check is also registered as the CTest test
`energy_transfer_flux`.

### Optional Power Spectra

The driver can also compute shell-averaged power spectra with
`utils::fft::CalcSpectrum`, reusing the flat fields already loaded for the
transfer analysis. These spectra use FFTManager's normalized forward transform,
so the summed spectral power is comparable to the volume-averaged real-space
power.

Each enabled spectrum is a 1D scalar openPMD record.

| Switch | Input field | Output record | Quantity |
|--------|-------------|---------------|----------|
| `compute_spec_U` | `U` | `spec_u_pow_sum` | Shell-summed squared velocity Fourier amplitude |
| `compute_spec_rho` | `rho` | `spec_rho_pow_sum` | Shell-summed squared density Fourier amplitude |
| `compute_spec_W` | `W = sqrt(rho) * U` | `spec_w_pow_sum` | Shell-summed squared density-weighted velocity Fourier amplitude |
| `compute_spec_B` | `B` | `spec_b_pow_sum` | Shell-summed squared magnetic-field Fourier amplitude |

When any spectrum is enabled, the iteration also contains `spec_k_sum` and
`spec_count_sum` with the shared sum of mode radii and weighted mode count.
The radius uses the integer Fourier mode vector. All six possible records
use the `shell` axis and share the `bin_set`
attribute `spec_integer_mode_shells`. Bin `i` covers `i <= |k_mode| < i + 1`
independently of the transfer-matrix binning. Power records describe their
physical dimensions in `unitDimension` and retain their input code units.

`compute_spec_U` also reports the real-space and spectral sums for total
velocity power and the mean mode. The `energy_transfer_spectra` CTest
regression checks the output layout and values against NumPy.

## Implemented Transfer Terms

| Term | Formula | Description |
|------|---------|-------------|
| UUA  | `-W_K * (U . grad)W_Q` | Kinetic advection |
| UUC  | `-0.5 * W_K * W_Q * div(U)` | Kinetic compression |
| UU   | UUA + UUC | Total kinetic |
| BBA  | `-B_K * (U . grad)B_Q` | Magnetic advection |
| BBC  | `-0.5 * B_K * B_Q * div(U)` | Magnetic compression |
| BB   | BBA + BBC | Total magnetic |
| BUT  | `+W_K * (b . grad)B_Q` | Magnetic tension -> KE |
| UBTb | `+B_K * div(b W_Q)` | KE -> magnetic tension |
| BUPbb | `-W_K * grad(B.B_Q)/(2*sqrt(rho))` | Magnetic pressure -> KE |
| UBPbb | `-B_K * B * div(W_Q/(2*sqrt(rho)))` | KE -> magnetic pressure |
| PU   | `-W_K * (1/sqrt(rho)) * grad(P_Q)` | Pressure -> KE |
| FU   | `+W_K * sqrt(rho) * Acc_Q` | Forcing -> KE |

## Key Design Decisions

- **Spectral derivatives** instead of real-space finite differences (more accurate,
  no ghost cell communication needed)
- **Fused shell-filter + derivative**: single Fourier-space kernel followed by one
  IFFT, halving the FFT count for derivative terms
- **Conditional allocation**: arrays sized to 0 when their term is disabled
- **Kokkos::fence()** after every Backward FFT (HeFFTe is async on GPU)
- **HostArray2D** for transfer matrices (dynamically sized, no arbitrary cap)
- **openPMD/ADIOS2** output for self-describing, Python-friendly I/O
- **Dual input modes**: direct ADIOS2 file read OR meshblock gather, selected by
  presence of `input_file` parameter (not a sentinel value)
- **Type-safe I/O**: always reads doubles from ADIOS2, converts to Real if needed
- **Dimension validation**: file shape checked against mesh at startup
- **Batched I/O**: ADIOS2 deferred mode with single PerformGets for all variables

## Configuration (`<energy_transfer>` block)

```
input_file = data.bp    # ADIOS2/bp5 input (must end in .bp); omit for meshblock mode
binning = lin|log|test  # shell edge distribution
num_shells = 20         # number of shells
compute_UU = true       # kinetic transfer
compute_flux_U = false  # direct hydrodynamic flux using U
compute_flux_W = false  # direct hydrodynamic flux using W=sqrt(rho)*U
compute_BB = false      # magnetic transfer
compute_BUT = false     # magnetic tension
compute_UBTb = false    # magnetic tension
compute_BUPbb = false   # magnetic pressure
compute_UBPbb = false   # magnetic pressure
compute_PU = false      # pressure
compute_FU = false      # forcing
compute_spec_U = true   # velocity power spectrum
compute_spec_rho = false # density power spectrum
compute_spec_W = false  # density-weighted velocity power spectrum, W=sqrt(rho)*U
compute_spec_B = false  # magnetic-field power spectrum
output_file = transfer  # output filename base (produces transfer.%05T.bp)
output_number = 0       # openPMD iteration/file number
```

## Python Conversion Script

`external/energy-transfer-analysis/testing/enzo_to_bp5.py`

Converts Enzo simulation data to the expected ADIOS2/bp5 format:

```bash
python enzo_to_bp5.py DD0024/data0024 --output enzo_data.bp --gamma 1.001
python enzo_to_bp5.py DD0024/data0024 --output enzo_data_64.bp --res 64 --gamma 1.001
```

- Reads via yt (`covering_grid`), transposes to `[k, j, i]` order
- Stores all fields as float64 in shape `[Nz, Ny, Nx]`
- Fields: `rho`, `vel_{x,y,z}`, `mag_{x,y,z}`, `acc_{x,y,z}` (optional), `pres` (optional)
- Supports downsampling via `--res` (volume averaging)
- Attributes: `resolution`, `domain_left`, `domain_right`, `gamma`

## Output Format

The following Python example reads the transfer and spectrum records through
openPMD.

```python
import openpmd_api as io

s = io.Series("transfer.%05T.bp", io.Access.read_only)
it = s.iterations[0]
shell_edges = it.get_attribute("shell_edges")
n_shells = it.get_attribute("n_shells")
scalar = io.Mesh_Record_Component.SCALAR
if "UU" in it.meshes:
    UU = it.meshes["UU"][scalar].load_chunk()
power = {
    field: it.meshes[f"spec_{field}_pow_sum"][scalar].load_chunk()
    for field in ("u", "rho", "w", "b")
    if f"spec_{field}_pow_sum" in it.meshes
}
k_sum = it.meshes["spec_k_sum"][scalar].load_chunk()
mode_count = it.meshes["spec_count_sum"][scalar].load_chunk()
s.flush()
s.close()
```

Divide the power and wavenumber sums by the mode count on nonempty bins to
obtain shell averages. The power values use code units without an inferred
SI conversion. The magnetic spectrum contains the squared magnetic-field
Fourier amplitude with a factor of one. Multiply by `1/2` for magnetic energy
in the analysis convention.

## Dependencies

- Parthenon with HeFFTe enabled (`PARTHENON_ENABLE_HEFFTE`)
- ADIOS2 with CXX and MPI components (linked explicitly in CMakeLists.txt)
- openPMD with ADIOS2 backend (for output)
- Uniform grid only (`refinement = none`, `pack_size = -1`)
- Periodic boundary conditions in all directions

## Known Limitations / TODO

- Assumes isotropic (cubic) domain: spectral derivatives use `2*pi/Lx` for all directions
- Missing terms: SS (internal energy), UBT, nuU, etaB (dissipation)
- The legacy path assumes a cubic domain. The MHD diagnostics check the
  grid and domain before the spectral analysis.
- Python script requires `yt` and `adios2` Python packages

## Post-processing for weakly compressible MHD shell models

This phase delivers GPU-capable snapshot post-processing, independently verified
transfer diagnostics in the standard and Elsässer bases, and data products for a
later modeling effort. It ends with cross-verification of the snapshots and
documented exports. Shell-model development and fitting belong to a later phase.

### C++ and Python responsibilities

- Implement all grid-scale snapshot processing in the Parthenon C++
  `energy-transfer` executable. This includes BP5 reads, conserved-to-primitive
  reconstruction, low-pass filtering and restriction, frozen-density and
  solenoidal variants, FFTs, transfer operators, spectra, and flow statistics.
  An optional separate Parthenon package with its own `StateDescriptor` can
  make flow diagnostics and transfer analysis independently selectable while
  sharing snapshot loading, derived fields, and the FFT infrastructure.
- Use distributed GPU execution as the production path. Read rank-local
  selections, reuse device scratch across shells and mediators, and write
  reduced diagnostics through openPMD. Keep mesh-sized work distributed and
  record peak per-rank memory and phase timings on representative GPU runs.
- Use Python for orchestration, reading the exported diagnostics, checking and
  plotting results, and comparisons across snapshots or simulations. Use NumPy
  FFTs as an independent oracle on small manufactured fields. Reproduction
  scripts for simulation snapshots invoke the C++ executable for grid-scale
  calculations, including creation of the low-pass inputs.

### Fields, bins, and transfer conventions

Use the simulation's magnetic units, in which the magnetic energy density is
`|B|²/2`. Let `r = sqrt(rho)`, `W = r U`, and `b = B/r`. Define the compressible
Elsässer fields `z^± = U ± b` and use their energy-weighted forms
`Z^± = r z^± = W ± B` as the fields to shell-filter. Their shell mechanical
energies follow from the same spatial inner product.

```text
E_U(K) = ||W_K||²/2          E_B(K) = ||B_K||²/2
E_±(K) = ||Z^±_K||²/4        E_+(K) + E_-(K) = E_U(K) + E_B(K)
E_+(K) - E_-(K) = <W_K, B_K>
E_U(K) - E_B(K) = <Z^+_K, Z^-_K>/2
```

Here `<.,.>` is the real spatial sum, and `K` receives from donor shell `Q`
as in the existing output. `<W,B>` and the physical cross helicity `<U,B>`
should be output separately. They differ by a factor of `sqrt(rho0)` at
constant density and have different dynamics when density varies. Compare the
same shell masks, derivative conventions, normalization, and mean-field
treatment in both bases. Keep the existing fluctuation-shell default and add
explicit accounting for the mean and any excluded high modes in full-budget
checks. Retain the mean fields as mediators and report their contribution
separately when measuring local and nonlocal interactions.

The standard transfer definitions and the classical incompressible Elsässer
transfers provide the two starting points. The fields `z^± = U ± b` also
occur in the isothermal compressible two-point law. The shell diagnostic here
uses `Z^±` and the adiabatic equations of the reference simulation.
[Grete et al.](https://arxiv.org/abs/1706.06339),
[Carati et al.](https://doi.org/10.1080/14685240600774017),
[Banerjee and Galtier](https://arxiv.org/abs/1301.2470)

### 1. Implement the standard and Elsässer transfer operators

- Preserve the current `UU`, `BB`, `BUT`, `UBTb`, `BUPbb`, `UBPbb`, `PU`,
  and `FU` definitions and switches as the legacy reference. For the new
  diagnostics offer an explicit discrete skew form for advection. For a
  mediator `v`, define `J_v X = (v·grad)X` and
  `(D_v X)_i = sum_j d_j(v_j X_i)`. Use `A_v = (J_v + D_v)/2` and
  `M_v = (D_v - J_v)/2`.
  With the same periodic spectral derivative on each side, `A_v` is
  skew-adjoint, and the matched tension pair `J_b B_Q` and `D_b W_Q` is
  antisymmetric in its receiver and donor. In the continuum,
  `A_v X = J_v X + X div(v)/2` and `M_v X = X div(v)/2`.
  Measure the discrete difference from the legacy product-rule split. In
  particular, the divergence-form `UBTb` and the split `UBTbTot` can differ
  on underresolved products. Use divergence form for the matched tension
  check and report the difference as a numerical diagnostic.
- For the ideal mechanical transfer, use the standard right-hand sides
  below. `C_U` and `C_B` are the existing magnetic-pressure exchange
  operators, and `p` is thermal pressure.

  ```text
  R_W(Q) = -A_U W_Q + J_b B_Q + C_U(B_Q) - grad(p_Q)/r + r a_Q
  R_B(Q) = -A_U B_Q + D_b W_Q + C_B(W_Q)
  C_U(B_Q) = -grad(B · B_Q)/(2r)
  C_B(W_Q) = -B div(W_Q/(2r))
  ```

- Evaluate the Elsässer operator directly on the same input and compare
  it with the independently assembled `R_W(Q) + s R_B(Q)`, where `s = ±1`.
  Accumulate each term against `Z^s_K/2`.

  ```text
  R_s(Q) = -A_(U-s b) Z^s_Q + s M_b Z^(-s)_Q
           + C_U(B_Q) + s C_B(W_Q) - grad(p_Q)/r + r a_Q
  ```

  Output the counterpropagating self-cascade, the compressible
  opposite-sign coupling, and the magnetic-pressure, thermal-pressure and
  forcing contributions. When resolving a contribution by Elsässer donor
  sign, expand `W_Q = (Z^+_Q + Z^-_Q)/2` and
  `B_Q = (Z^+_Q - Z^-_Q)/2` in the pressure operators. Thermal pressure and
  forcing have their own donors. Keep the mixed Elsässer receiver/RHS
  contractions for the residual-energy budget and reconstruction of
  the separate kinetic and magnetic tendencies. For mechanism-by-mechanism
  comparisons, group the `b` part of the self-cascade with the `M_b` term
  before comparing with the standard tension pair.
- Add an incompressible mode using `rho0 = mean(rho)` and the Fourier
  solenoidal projection of velocity and magnetic field. Its standard
  channels reduce to velocity and magnetic advection plus the two
  tension exchanges. Its direct Elsässer channels reduce to
  `-(rho0/2) <z^s_K, (z^(-s)·grad) z^s_Q>` with
  `z^s = U ± B/sqrt(rho0)`. Project the RHS for vector-rate comparisons.
  Pressure gradients have zero work in these solenoidal shell budgets.
- Reuse the FFT manager, shell filters, spectral derivatives, and existing
  reduction infrastructure. For new matrix diagnostics, compute donor RHSs
  in real space and evaluate receiver-shell contractions by Parseval in
  Fourier space where this saves repeated receiver inverse FFTs. Verify
  the real-to-complex mode weights against real-space sums. Use double
  accumulations and batch the MPI reductions. Output per-shell energies,
  transfer matrices, shell tendencies, and cumulative fluxes, with legal
  openPMD record and component names. Record basis, normalization, shell
  ranges, projection, and derivative/product conventions in metadata.
  Use the existing low-donor to high-receiver quadrant sum for the signed
  conservative flux across each cutoff. Keep pressure conversion and forcing
  identifiable as reservoir and external contributions, respectively.

### 2. Add density and internal-energy diagnostics

Keep thermal pressure work available with its current pressure-shell
decomposition for comparison. Add the adiabatic internal-energy variable
`S = sqrt(2 p/(gamma - 1))`, so `||S_K||²/2` is the shell internal energy.
The ideal redistribution term is `-A_U S_Q`. The two pressure-work terms
use matched donor definitions.

```text
R_(W<-S)(Q) = -grad(((gamma - 1)/2) S S_Q)/r
R_(S<-W)(Q) = -((gamma - 1)/2) S div(W_Q/r)
```

The pair is antisymmetric on exchange of receiver and donor, and summing
all shells gives `+<p,div U>` for kinetic energy and `-<p,div U>` for internal
energy. The shell donor is `S_Q` in this pair and `p_Q` in the existing
`PU` diagnostic. Compare the two decompositions after a complete donor sum
at fixed kinetic receiver. Add the continuity diagnostic
`R_r(Q) = -A_U r_Q`, together with the `rho` spectrum. The complete `r` norm
squared equals the mass sum.
Treat forcing, explicit dissipation, heating, and divergence cleaning as
separate terms when their inputs are available. Quantifying numerical
dissipation and checking the full simulation budget require the discrete
simulation RHS or time-resolved output.

### 3. Cross-check the formulations

| Comparison | Acceptance check |
|---|---|
| Standard and Elsässer, variable density | Compare direct and transformed donor RHSs, using the same product and pressure decomposition. Sum the two Elsässer energy transfers and compare with the standard mechanical transfer for each `(K,Q)` and matching mechanism. Use the mixed contractions to reconstruct each standard reservoir tendency. Repeat for fluxes with the same cutoffs. |
| Conservative transfer pairs | Check antisymmetry of skew `UU` and `BB`, tension and its transpose, magnetic-pressure exchange and its transpose, and the matched internal-energy pair. Verify ideal total energy exchange with complete shell coverage. Report separately the defect in the legacy product-rule formulas, the raw-versus-projected magnetic difference, and the effects of truncation. |
| Standard and Elsässer, incompressible | For constant density and solenoidal fields, the two routes give identical total transfers and fluxes. The two Elsässer self-cascades are separately antisymmetric and the opposite-sign coupling and pressure work vanish. Verify that the discrete `M_b` vanishes for solenoidal `b` with dealiased products, and quantify its product-rule defect with the legacy discretization. In an aligned Alfvénic test with one polarity absent, the nonlinear cascade vanishes. Check physical cross helicity in the unforced ideal limit. |
| Compressible to incompressible on the same fields | First freeze the density used in the weights while holding primitive fields fixed. This isolates density weighting with the original velocity divergence still present. Then use the solenoidal velocity and magnetic projections at constant density. With projected magnetic field fixed, optionally vary density contrast and the longitudinal velocity amplitude independently, using `rho0 + lambda (rho-rho0)` and `U_sol + eta U_long`. Confirm convergence to the incompressible result at `lambda = eta = 0` and measure scale-by-scale changes on the full snapshot. |

Use full-complex NumPy FFTs as the independent reference on small periodic
manufactured fields. Include variable density with nonzero velocity divergence,
a variable-density solenoidal-velocity case, a band-limited incompressible
triad, a single-polarity case, and nonzero means. Compare against the primitive
compressible Elsässer equations on a resolved fixture using
`dZ^s/dt = r dz^s/dt + z^s dr/dt`. Use precision-scaled tolerances with a common
physical scale for near-zero channels. Explicitly test the derivative convention
on Nyquist planes and the effect of aliasing, using low-pass or dealiased products
for reference checks that require the continuum product rule. Use serial and MPI
CPU builds for the small manufactured cases and optionally for the low-pass
verification boxes. Include representative GPU and single-precision cases.
Keep `test_flux.py` as the existing hydrodynamic regression and cover the
additional identities in a separate MHD regression.

### 4. Validate on the reference turbulence data

- Read `/scratch/B/pgrete/hpc-workspace/data_ref/mhd/parthenon.opmd.00020.bp`
  as conserved BP5 input. It contains iteration 20 at `t = 5`, with periodic
  boundaries on a unit cube and a `512³` mesh. The source configuration uses
  `256³` meshblocks and `gamma = 1.6666666667`. The pointwise sonic Mach number
  has RMS 0.422, and the RMS density fluctuation is 9.4% of the mean. Compute
  the velocity longitudinal energy fraction and spectral `div B` diagnostic
  alongside the transfers. The output contains `magnetic_psi` from GLM cleaning
  and has no acceleration field.
- Use `input_quantity_type = conserved` and
  `input_variable_prefix = /data/20/meshes/cons_lvl0`. Set the density field to
  `density`, momentum components to `momentum_density_{1,2,3}`, magnetic
  components to `magnetic_field_{1,2,3}`, and total energy to
  `total_energy_density`. Reconstruct velocity and pressure before freezing
  density or projecting fields. Record magnetic projection sensitivity and
  use the projected fields for ideal solenoidal identities. Disable forcing
  for this file.
- Use the GPU build for the `512³` native input, including the run that creates
  the periodic `64³` and `128³` low-pass inputs from reconstructed primitive
  fields. Retain the mean and record the cutoff and restriction procedure.
  Run the low-pass cross-checks on GPU, with CPU builds also available for
  those small input boxes. Use GPU builds on GPU nodes for all larger boxes and
  all native-resolution checks. Start the native runs with a modest logarithmic
  shell count.
- Compare transfers and signed fluxes over the common resolved shells.
  Quantify cutoff sensitivity, compare raw and projected magnetic fields,
  and record transfer residuals, GPU count, memory, and run time. Compare
  other snapshots with the same diagnostics and analysis conventions, using
  Python to compare the exported results on common physical wavenumbers.

### 5. Export interactions and flow diagnostics

- Add selected mediator-resolved transfers `T(K,Q|P)` on configurable
  logarithmic shells. Filter `U_P` or `b_P` in the advective and tension
  operators, `B_P` in the matched magnetic-pressure pair, and `S_P` in the
  matched internal-energy pressure pair. Keep `1/r` as a full coefficient
  and measure the contribution from its fluctuations. Start with chosen
  mediator bands and selected shell triples to bound the number of FFTs.
  For checks with complete mediator coverage, include the mean and verify
  that the sum over mediators recovers `T(K,Q)`. Label coverage explicitly
  in partial exports.
- Export the transfer matrices, signed fluxes, shell energies and tendencies,
  pressure conversion, helicity diagnostics, and compressibility measures
  needed to compare snapshots. Record snapshot identity and time, grid and
  domain, units and normalization, shell edges, mediator coverage, and the
  filtering and projection choices with each result. The mediator axis
  provides data on individual shell triples for the downstream modeling effort.
  [Lessinnes et al.](https://arxiv.org/abs/0807.5076)

### Running the MHD diagnostics

The new controls belong to `<energy_transfer>`. Set `mhd_mode` to
`compressible`, `frozen`, `incompressible`, or `hydro`. These modes default to
the new diagnostics and let the existing `compute_*` switches opt in to
legacy terms. `mhd_mode = none` retains the legacy defaults.

| Parameter | Effect |
|---|---|
| `mhd_project_magnetic` | Apply the solenoidal magnetic projection. It is always applied in incompressible mode. |
| `mhd_density_fraction`, `mhd_longitudinal_fraction` | Scale density fluctuations and the longitudinal velocity between zero and one. They default to one before the mode-specific reductions. |
| `mhd_shell_stride` | Retain every specified shell edge and the last edge. Larger strides reduce the number of donor transforms. |
| `mhd_include_mean`, `mhd_include_overflow` | Include the zero mode and any modes above the last requested edge. Both default to true for complete budgets. |
| `mhd_mediators`, `mhd_mediator_donors` | Select comma-separated zero-based shell indices or `all`. Mediator computation is off by default. When mediators are selected their donors default to all shells. |
| `mhd_pressure_donors`, `mhd_legacy_split`, `mhd_forcing` | Enable the magnetic-pressure donor-polarity split, the product-rule comparison, or loading acceleration. Only the product-rule comparison is on by default. |
| `mhd_inverse_density` | Export the contribution of `1/sqrt(rho) - 1/sqrt(mean(rho))` in tension and pressure, keeping the other donor and receiver fields fixed. Off by default. |
| `low_pass_resolution`, `low_pass_cutoff`, `low_pass_output`, `low_pass_only` | Write rank-local coarse primitive data to a new BP5 input. The output resolution must divide the source grid size. The cutoff defaults to half of the coarse resolution and is exclusive. Use `low_pass_only = true` to finish after restriction. |
| `input_stride` | Sample BP5 cells starting at index zero on each axis. The source shape must equal the analysis mesh shape times the stride. The default of one reads every cell. |
| `log_shells_per_octave` | Number of bins per octave with `binning = log`. The default is four. |

MHD shell edges are defined in double precision for consistent mode membership
across CPU and GPU precision. The new openPMD records have an `mhd_` prefix.
Matrices use `[receiver, donor]`, triads use `[mediator, receiver, donor]`,
and `mhd_rate_*` and `mhd_flux_*` use the corresponding sums. The thermal
pressure pair is stored as `mhd_SUP` for kinetic work and `mhd_USP` for
internal-energy work. `mhd_RR` is root-density redistribution.
`mhd_z_plus_classical` and `mhd_z_minus_classical` are the advective-only
incompressible cascades, alongside the matched discrete skew transfers.
The [verification overview](verification/README.md) provides the exact workflow.

For a pure gas snapshot, `mhd_mode = hydro` reads density and velocity or
momentum and reads pressure or reconstructs it from total energy. The hydro
mode shares the shell definitions, transfer normalization, restart behavior,
and `mhd_` output names. It exports the kinetic, internal-energy and
root-density channels `UU`, `PU`, `SUP`, `USP`, `SS` and `RR`, with `FU`
when forcing is requested. It also supports the corresponding mediator terms,
octave kinetic and velocity power, and Fourier restriction of the gas fields.
[Hydro mode and verification](verification/hydro.md)

### Reference snapshot input decks

The legacy deck computes transfers, spectra, and direct fluxes. The MHD deck
computes variable-density MHD and Elsässer transfers, including selected
mediator and donor bands. [parthinput.legacy](parthinput.legacy) ·
[parthinput.mhd](parthinput.mhd)

Both decks analyze the original magnetic field, use one transfer shell per
octave, and write iteration 20. The legacy shell calculation excludes the
mean mode. The MHD deck exports the mean as a separate band.

Run each deck from a separate output directory with a CUDA build. For the
native grid, run `mpiexec -n 2 "$gpu" -i "$input"` with absolute paths for
the executable and deck. For the half grid, run the same deck with the
following overrides.

```bash
half=(energy_transfer/input_stride=2)
for axis in 1 2 3; do
  half+=("parthenon/mesh/nx$axis=256" "parthenon/meshblock/nx$axis=128"
         "parthenon/mesh/x${axis}min=-0.0009765625"
         "parthenon/mesh/x${axis}max=0.9990234375")
done
mpiexec -n 2 "$gpu" -i "$input" "${half[@]}"
```

The half grid uses source indices `0, 2, …, 510` on all three axes. The
reader gathers the conserved values before primitive reconstruction,
without averaging or a spectral cutoff. The shifted bounds align the
coarse cell centers with those of the retained fine cells while keeping
the box length at one. Both BP5 exports record the source and analysis
shapes, stride, and available source time.

### Progress and restart

Rank 0 reports analysis phases and timed progress to the terminal. The
following controls belong to `<energy_transfer>` and times are in seconds.

| Parameter | Default | Effect |
|---|---:|---|
| `progress_interval` | 30 | Minimum time between progress messages within a phase. Zero leaves phase and checkpoint messages enabled. |
| `checkpoint_interval` | 600 | Save reduced results after this interval at the next completed work unit. Zero disables new checkpoint writes. |
| `resume` | true | Restore an existing checkpoint or exit successfully when the requested BP5 output is already complete. Use false to start a fresh calculation and replace that output. |

During analysis, the restart file is named after the output iteration,
for example `transfer.00000.bp.checkpoint`. All ranks decide which work to
skip from the same set of restored results. Rank 0 retains new reduced
results, writes a temporary file, and renames it over the previous checkpoint.
A write error is reported to all ranks at the work-unit boundary. Checkpoints
include donor columns, direct flux cutoffs, spectra, MHD setup diagnostics,
mediator–donor combinations, and completed theory products such as individual
local FFT window widths. An interruption inside a work unit restarts that unit.

Restart with the same analysis settings and output path. The file-based
reader checks the source BP5 path, file sizes and modification times, and
the recorded settings, code revision, analysis and FFT source fingerprint,
and precision. MPI rank counts and
MeshBlock sizes may change for the same file-backed grid. The analysis
rebuilds the FFT inputs needed by the missing work. Once results are
complete, it stages and publishes the usual openPMD BP5 and removes the
restart file. Checkpoints and completed analysis outputs from earlier versions
require a new output name or `resume = false`.

For `low_pass_output`, rank 0 reads the BP5 restriction signature and shares
the reuse decision. This works with `checkpoint_interval = 0`. An absent
restricted snapshot is regenerated, including when a combined job's transfer
output is already complete. All ranks write their subdomains into a staging
directory. Rank 0 publishes the closed BP5 output after all writers finish.
Use a new path or `resume = false` when the existing file lacks the matching
restriction signature. Progress is reported per field during restriction.

### MHD theory diagnostics

Set `mhd_theory = true` in an MHD analysis to export the compact
single-snapshot diagnostics from the two theory plans. With
`mhd_theory_only = true`, the analysis keeps shell energies and skips
shell-to-shell and mediator transfers. The fields and discrete spectral operators
are shared with the MHD transfer analysis. Outputs use `mhd_theory_*`
records and attributes.

| Parameter | Effect |
|---|---|
| `mhd_theory_octaves` | Comma-separated lower Fourier mode radii for octaves `[k,2k)`. The default is `2,4`. |
| `mhd_theory_pair_separations`, `mhd_theory_guide_ratios` | Even separations in cells and filter-to-separation ratios. Pair sampling is off until separations are provided. The default guide ratios are `2,4,8`. |
| `mhd_theory_log_bins`, `mhd_theory_log_min`, `mhd_theory_log_max`, `mhd_theory_field_floor` | Shared log10 histogram bins and the weak-field threshold in code magnetic units. Defaults are 24, −4, 2, and 1e−12. |
| `mhd_theory_joint_pairs` | Comma-separated `first:second` pairs of cell quantities, or `all` for every available pair. Empty by default. Exports joint counts and density sums for volume- and mass-weighted conditional PDFs. [Quantities and bin conventions](verification/joint-histograms.md) |
| `mhd_theory_geometry` | Add curvature, magnetic stress, band acceleration, coarse EMF, guide propagation, strain, and sweeping diagnostics. Off by default. |
| `mhd_theory_mean_frame` | Add a two-dimensional parallel/perpendicular spectrum relative to the box mean field when it exceeds the weak-field threshold. Off by default. |
| `mhd_theory_local_windows` | Comma-separated FFT window widths in cells, for example `16,32`. Each width must be even, fit in the box, and have a half-width that divides the grid side. Empty by default. |
| `mhd_theory_local_min_coherence` | Minimum squared vector mean divided by mean magnetic power inside each FFT window. The default is 0.01. The absolute `mhd_theory_field_floor` also applies. |
| `mhd_condition_receivers`, `mhd_condition_donors` | Select transfer shell indices for Mach-conditioned UU, BUT, BUPbb, and PU. Receiver selection enables the calculation. Donors default to all shells. |
| `mhd_condition_donor_scale`, `mhd_condition_mediators` | Also condition the first nonzero kinetic shell on the donor octave, or select a subset of configured mediators for Mach-conditioned BUT. |
| `mhd_elsasser_mediators` | Also decompose the direct Elsässer cascade and coupling into the configured mediator bands. |
| `mhd_snapshot_provenance` | Optional run lineage and physics notes to include with the available source time, cycle, solver deck and revision. |

Use the [snapshot theory verification](verification/theory-snapshot.md) for
array conventions, data availability, commands, and the reference pilot.
The [local spectrum verification](verification/local-spectrum.md) describes
the window estimator, power normalization, and plotting command.

### 6. Document each verification and maintain an overview

- Write a separate Markdown document, Python script, or Python notebook for
  **each verification check** under `example/energy_transfer/verification/`.
  Cover the two basis comparisons, conservative transfer pairs, the
  compressible-to-incompressible comparison, numerical and resolution
  sensitivity, CPU/GPU agreement on permitted small cases, and recovery of
  pair transfers from mediator sums. Give additional snapshot comparisons
  their own records as they are run.
- Each record includes a summary of what was checked, why it matters with
  references to the relevant literature, derivation, or implementation, and
  the observed results against the stated acceptance criteria. Include runnable
  commands to rerun the C++ analysis and provide Python code, inline or linked,
  to confirm the numerical results and regenerate the plots from the exports.
  Record the source revision, input or fixture, parameter deck, build and run
  flags, rank and GPU count, precision, and the paths or identifiers for the
  exported data.
- Maintain `verification/README.md` as the overview. Index every check by
  snapshot or fixture, resolution, backend, and verification status. Link
  the individual records and summarize failures, deviations, and unexpected
  behavior, including findings about the weakly compressible regime. For each
  anomaly, record the affected terms and scales, any sensitivity to resolution,
  filtering, projection or precision, and whether its origin is established
  or open.
