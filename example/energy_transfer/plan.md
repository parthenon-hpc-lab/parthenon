<!-- This file was made in part with generative AI. -->

# Energy-transfer analysis plan and current status

`energy-transfer` analyzes periodic, uniform hydro and MHD snapshots with
Parthenon, Kokkos, and heFFTe. It exports shell interactions, energy budgets,
and flow statistics for the weakly compressible turbulence study. The
current work delivers post-processing data and verifies the measurements.
Shell-model development and fitting are a later phase.

The C++ executable performs snapshot reads, reconstruction, filtering,
FFTs, and reductions. Python launches cases, reads compact BP5 outputs,
checks identities, plots results, and compares snapshots. Independent NumPy
calculations on manufactured fields serve as regression references.
[Analysis schema](analysis-schema.md) · [Verification overview](verification/README.md)

## Build and configure

Build the `energy-transfer` target with MPI, `PARTHENON_ENABLE_FFT=ON`,
and `PARTHENON_DISABLE_OPENPMD=OFF`. The openPMD build needs the ADIOS2
backend, and the executable links ADIOS2 C++ and MPI. Use a single-level
cubic mesh with periodic boundaries and a decomposition supported by
`FFTManager`. The theory and Fourier restriction paths validate the cube
and periodicity at startup. The legacy spectral path assumes this geometry.
[CPU and CUDA build commands](verification/README.md#reproduce-the-runs)

Use a GPU build on GPU nodes for large boxes and native reference runs.
CPU builds are suitable for manufactured cases and the small low-pass
verification boxes. Match the build precision and analysis settings when
reproducing a result. The Python verification scripts use `numpy`,
`adios2`, and `openpmd_api`. Plotting also uses `matplotlib`.

### Input and analysis blocks

| Block | Role |
|---|---|
| `<analysis/input>` | Snapshot `physics` (`hydro` or `mhd`), BP5 path, primitive or conserved layout, source variable names, sampling stride, gas `gamma`, and optional acceleration and provenance. |
| `<analysis/output>` | BP5 basename and iteration, progress, checkpoint interval, and resume policy. |
| `<analysis/low_pass>` | Optional Fourier restriction and separately reusable coarse BP5 input. |
| `<theory>` | Shared formulation, projections, shell definitions, histogram bins, and field floor. |
| `<theory/transfers>`, `<theory/mediators>` | Shell-pair and mediator-resolved transfers. |
| `<theory/state>`, `<theory/spectra>`, `<theory/local_spectra>`, `<theory/joint_histograms>`, `<theory/octaves>`, `<theory/geometry>`, `<theory/pairs>` | Independently selected state, spectral, and flow statistics. |
| `<theory/conditioned_work>` | Mach-conditioned work using the shell transfer operators. Requires the transfer unit. |
| `<analysis/legacy>` | Legacy transfer matrices, direct cutoff fluxes, and power spectra. |

A diagnostic block with settings is enabled by default. Set
`enabled = true` explicitly in a block that needs no options, or
`enabled = false` to turn a unit off. A snapshot-only job can select
individual statistics without requesting shell matrices. The mesh and
meshblock settings remain in the usual Parthenon blocks. The driver
accepts legacy `<energy_transfer>` keys as aliases and rejects conflicting
old and new settings. [Parameter reference](analysis-schema.md#input-blocks)

### Snapshot reads and resolution

- The executable reads rank-local ADIOS2 selections from BP5. It accepts
  float and double variables and converts them to the analysis build's
  `Real` type. Three-dimensional variables use the `[z, y, x]` order.
  Field mappings can address flat names or openPMD mesh components. When
  `<analysis/input>/file` is omitted, the driver gathers the registered
  meshblock fields.
- For conserved input, reconstruct `U` from momentum and `p` from total
  energy. In MHD the pressure reconstruction subtracts both kinetic
  energy and `|B|²/2`. Hydro uses the gas variables and subtracts kinetic
  energy. Select forcing only when the acceleration fields are available.
- `viscosity` and `resistivity` in `<analysis/input>` take the coefficients
  of the simulation and add the explicit dissipation of each shell to the
  transfer rates. `read_psi` adds the divergence cleaning term of GLM-MHD.
  The report turns the loss measured with three snapshots into an effective
  viscosity and resistivity and the Kolmogorov lengths.
  [Budget and definitions](verification/dissipation.md)
  [Hydro verification and example](verification/hydro.md)
- First-cell subsampling with `analysis/input/stride=s` reads source indices
  `0,s,2s,…` on each axis. The source shape must equal the analysis mesh
  shape multiplied by `s`. For conserved input, reconstruction follows
  sampling. This is the path used for the half-resolution comparison.
  [Stride verification](verification/stride-sampling.md)
- Products of modes above one third of the grid size alias onto resolved
  modes. `analysis/input/pad=2` reads a snapshot onto a mesh with twice its
  resolution per dimension and interpolates the primitive fields by
  zero-padding their spectra. This removes aliasing from quadratic products
  and their contraction with a receiver. It needs eight times the memory.
  [Size of the effect](verification/resolution-and-numerics.md#aliasing)
- Fourier restriction runs on the input analysis grid and applies an
  exclusive radial cutoff to reconstructed primitive fields. It shifts
  the filtered fields to the coarse cell centers and samples them at the
  requested resolution. The result is a separate primitive BP5 input.
  The coarse size must be a proper divisor of the input grid size.
  Use `analysis/low_pass/only=true` to finish after restriction.
  [Independent restriction check](verification/resolution-and-numerics.md)
- The optional [Enzo converter](enzo_to_bp5.py) uses yt to create a BP5
  input from an Enzo covering grid and supports volume averaging with
  `--res`. Its default fields can mix yt-derived units with native code
  units, so verify unit consistency before using its output for budgets.

<a id="running-the-mhd-diagnostics"></a>

## Transfer analysis

### Formulations and fields

The MHD formulations are `compressible`, `frozen_density`, and
`incompressible`. Compressible uses the analyzed density and velocity.
Frozen density holds the energy weight at the source mean density and
retains the configured velocity divergence. Incompressible combines the
mean density with solenoidal velocity and magnetic fields. In the
compressible formulation, `density_fraction` and `longitudinal_fraction`
vary density contrast and divergent velocity independently.
`project_magnetic` selects magnetic projection separately. Hydro supports
the compressible formulation and shares the gas transfer operators.

In the simulation's magnetic units let `r = sqrt(rho)`, `W = r U`, and
`b = B/r`. The energy-weighted Elsässer fields are `Z^± = W ± B`.
With the spatial inner product `<.,.>`, the shell energies satisfy:

```text
E_U(K) = ||W_K||²/2          E_B(K) = ||B_K||²/2
E_±(K) = ||Z^±_K||²/4        E_+(K) + E_-(K) = E_U(K) + E_B(K)
E_+(K) - E_-(K) = <W_K, B_K>
E_U(K) - E_B(K) = <Z^+_K, Z^-_K>/2
```

The shell products include both `<W,B>` and the physical cross helicity
`<U,B>`, as well as a fluctuation magnetic-helicity spectrum from the
periodic Coulomb-gauge vector potential. The separate snapshot Elsässer
spectra use the fixed reference density
`rho0 = mean(rho_source)` and the fields `U ± B/sqrt(rho0)`.
[Grete et al.](https://arxiv.org/abs/1706.06339) ·
[Carati et al.](https://doi.org/10.1080/14685240600774017) ·
[Banerjee and Galtier](https://arxiv.org/abs/1301.2470)

<a id="1-implement-the-standard-and-elsässer-transfer-operators"></a>

### Standard and Elsässer operators

For a mediator `v`, define `J_v X = (v·grad)X` and
`(D_v X)_i = sum_j d_j(v_j X_i)`. The theory operators use
`A_v = (J_v + D_v)/2` and `M_v = (D_v - J_v)/2`. The periodic spectral
derivative zeros the component Nyquist wavenumber. This gives
skew-adjoint `A_v` and a matched tension pair. The legacy product-rule
splits provide separate measures of the discretization difference.

```text
R_W(Q) = -A_U W_Q + J_b B_Q + C_U(B_Q) - grad(p_Q)/r + r a_Q
R_B(Q) = -A_U B_Q + D_b W_Q + C_B(W_Q)
C_U(B_Q) = -grad(B · B_Q)/(2r)
C_B(W_Q) = -B div(W_Q/(2r))
```

These terms give `UU`, `BB`, `BUT`, `UBTb`, `BUPbb`, `UBPbb`, `PU`,
and optional `FU`. In hydro the gas terms are `UU`, `PU`, and optional
`FU`, together with the thermal and density terms below. `terms` in
`<theory/transfers>` selects a subset, e.g., `incompressible` for `UU`,
`BB`, `BUT`, and `UBTb`. [Selection of terms](analysis-schema.md#selection-of-terms)

The Elsässer transfers separate counterpropagating self-cascade and
opposite-sign coupling, and include the pressure and forcing
contributions. For polarity `s = ±1`, it forms

```text
R_s(Q) = -A_(U-s b) Z^s_Q + s M_b Z^(-s)_Q
         + C_U(B_Q) + s C_B(W_Q) - grad(p_Q)/r + r a_Q
```

The receiver contraction is with `Z^s_K/2`. The transformed standard
channels and mixed contractions support component budgets and changes of
basis. The incompressible calculation also exports an advective classical
comparison. Optional pressure-donor polarity and inverse-density
decompositions are described in the verification records.
[Compressible basis](verification/compressible-basis.md) ·
[Incompressible basis](verification/incompressible-basis.md) ·
[Inverse density](verification/inverse-density.md)

<a id="2-add-density-and-internal-energy-diagnostics"></a>

### Internal energy and density

For adiabatic gas with `gamma > 1`, use
`S = sqrt(2 p/(gamma - 1))`. The shell internal energy is `||S_K||²/2`.
`SS` measures redistribution by `-A_U S_Q` and `RR` measures
root-density redistribution by `-A_U r_Q`. The full root-density norm
squared gives the mass sum in cell units. A separate density-power
spectrum measures the density field itself.

```text
SUP donor RHS = -grad(((gamma - 1)/2) S S_Q)/r
USP donor RHS = -((gamma - 1)/2) S div(W_Q/r)
```

`SUP` and `USP` form an antisymmetric thermal pressure-exchange pair.
Their full spatial sums give `+<p,div U>` for kinetic energy and
`-<p,div U>` for internal energy. `PU` uses pressure-shell donors
`p_Q` and `SUP` uses thermal-variable donors `S_Q`. Their complete
donor sums agree at each kinetic receiver. Use one decomposition for
a kinetic pressure-work budget. [Conservative pairs](verification/conservative-pairs.md)

<a id="5-export-interactions-and-flow-diagnostics"></a>

### Shells, mediators, and reductions

- The theory path uses double-precision shell edges and radii with the
  half-open rule `(low, high]`. Mean and overflow coverage are enabled by
  default. Matrices use `[receiver K, donor Q]` and mediator records add a
  leading `P` axis. Mediators include `U_P`, `(B/r)_P`, `B_P`, and
  `S_P` in the corresponding operators. Available subsets and complete
  mediator sums are documented separately. [Mediator verification](verification/mediators.md)
- Every transfer is a linear combination of shell products
  `<Y_K, F(X_Q)>` of a receiver and an operator on a donor, e.g.,
  `F(X) = (v·grad) X`. The analysis computes each product once and only
  if a selected transfer needs it. The Elsässer transfers and the
  standard ones use the same products of `W` and `B`.
- The discrete derivative is skew-adjoint, so `<Y_K, D_v X_Q> =
  -<X_Q, J_v Y_K>` holds to roundoff. The conservative and compressive
  products are therefore the negative transpose of the advective and
  gradient products. Mediator runs with a subset of the donors lack part
  of the transpose and evaluate both.
  [Consequences for the checks](verification/conservative-pairs.md)
- The products are formed in real space, one vector component at a time,
  transformed, and contracted with the receiver spectra via Parseval, with
  real-to-complex multiplicity and double-precision accumulation. Fields
  such as `W`, `B/r`, or `S` are evaluated in the kernels. Spectra are
  released when no remaining step uses them.
  [Cost and memory](verification/performance.md)
- The columns of a donor are reduced over MPI. Transfer rates sum over donors.
  A signed flux across cutoff `s` sums `T[K,Q]` for `K >= s, Q < s`.
  Conversion and forcing terms have separate channels.
- The legacy path also provides direct kinetic fluxes from filtered
  velocity `U` or density-weighted velocity `W`. `flux_u` and `flux_w`
  store advection, compression, and total. The weighted direct flux
  matches the corresponding legacy `UU` quadrant sum for the same shell
  coverage. Legacy `spec_*_pow_sum` spectra use unit integer-mode bins,
  independent of the transfer shells. [Direct-flux test](test_flux.py) ·
  [Legacy power-spectrum test](test_spectra.py)

## Snapshot diagnostics

| Unit | Current outputs |
|---|---|
| State and box spectra | Volume and mass-weighted state moments, isotropic powers with their solenoidal and compressive parts, density, vorticity, current, and helicity spectra, integral and Taylor lengths, forcing availability and work, and reference-density Elsässer spectra. MHD can also bin spectra by the box mean-field direction when the guide field passes the validity check, and split the velocity into linear MHD modes for a strong mean field. |
| Joint histograms | Requested ordered pairs of cell quantities, with cell counts and source-density sums. Regular logarithmic bins and exceptional bins support volume- or mass-weighted conditional PDFs. [Histogram conventions and Python example](verification/joint-histograms.md) |
| Local spectra | Windowed fluctuation power relative to the window's magnetic guide, including in zero-net-flux data with a valid local guide. The FFT uses squared-taper-weighted mean subtraction. Separate records retain removed mean power, unresolved-guide power, and window Nyquist power. [Estimator and closure](verification/local-spectrum.md) |
| Octaves and conditioned work | Power in `[k,2k)`, sharp magnetic guides at `q < k` and `q < k/2`, heat-filtered analysis density, and local Mach bins. Conditioned work uses `UU`, `BUT`, `BUPbb`, and `PU` donor terms, optional mediator selections, and retains signed work in exceptional bins for closure. [Conditioned work](verification/theory-work.md) |
| Magnetic geometry and pairs | Curvature, magnetic tension `(B·grad)B`, current, filtered stress and EMF, guide propagation and strain rates with their local ratio, and local-frame increments for separations along the grid axes and diagonals in uniform bins of the angle to the guide. Pair products include alignment, polarity, third-order vectors, and local Mach histograms across guide estimators. `structure_orders` adds higher-order structure functions and increment distributions. [Guide checks](verification/theory-guide.md) |

Hydro provides state, joint histograms, isotropic spectra, octave kinetic
and velocity power, and the gas transfer and mediator channels.
Magnetic-guide products require MHD. Local window FFTs stage bounded
batches of windows and reuse a heFFTe plan and its single-transform
workspace for the individual component transforms.
[Snapshot products and conventions](verification/theory-snapshot.md)

## Output and restart

Schema version 2 writes grouped openPMD records to BP5. Shared attributes
include `input_physics`, formulation, and shell edges. Each record has an
`analysis_group` and the relevant axes and bin metadata. For example,
`theory_transfers_matrix` has components `UU` and `PU`, and density
redistribution uses separate records with the same axis conventions.
Legacy records carry the `analysis/legacy` group. Reduced analysis
outputs are published by rank 0. Coarse field exports are written by all
ranks to a staged BP5, then published by rank 0 after the writers finish.

With `example/energy_transfer` on your Python path:

```python
from analysis_output import read_analysis

attrs, results = read_analysis("mhd.00020.bp")
uu = results["theory/transfers"]["matrix"]["UU"]
```

The grouped reader and verification tools also read retained flat BP5
exports. Transfer matrices, rates, fluxes, and shell energies use spatial
sums. Divide by the analyzed cell count for per-cell values. Snapshot
spectral powers and octave powers use volume means. Histogram counts,
density sums, and conditioned-work sums retain their individual
normalizations. Convert integer box modes to physical wavenumbers with
`2*pi/L`. [Record and axis reference](analysis-schema.md#grouped-output)

### Progress and restart

Rank 0 reports completed phases and periodic progress. In
`<analysis/output>`, `progress_interval` defaults to 30 seconds and
`checkpoint_interval` defaults to 600 seconds. A checkpoint is saved at
the next completed work unit after the interval. Use zero to disable
periodic checkpoint writes. Phase messages still appear when the progress
interval is zero.

All ranks plan from the same restored work units. Rank 0 writes the
reduced checkpoint to a temporary file and renames it over the previous
file. Write errors propagate to the ranks at the work-unit boundary. The
file contains completed reduced results such as donor columns, mediator
columns, individual joint histograms, and local FFT window sizes.
An interrupted unit is computed again, and the restart rebuilds the
FFT inputs needed by the missing work.

`resume=true` checks the settings, source identity, analysis revision
and source fingerprint, and precision. File-backed runs can change
MPI rank counts for compatible layouts. A matching completed BP5 is
reused. The low-pass BP5 carries its own restriction signature and can
be reused with periodic checkpointing disabled. Use a new path or
`analysis/output/resume=false` to regenerate outputs from another build
or settings. [Restart tests and reproduction](verification/checkpoint-restart.md)

<a id="4-validate-on-the-reference-turbulence-data"></a>

## Reference snapshot and runs

The reference is [snapshot 00020](../../../data_ref/mhd/parthenon.opmd.00020.bp)
at `t = 5`, with a periodic unit cube, a `512³` mesh, and conserved MHD
variables. Its RMS sonic Mach number is 0.422, and the RMS density contrast
is 9.40%. The snapshot includes `magnetic_psi` and lacks acceleration.
The sample decks supply the source path, variable mappings, and
`gamma = 1.6666666667`. [Reference properties](verification/README.md#findings-to-carry-forward)

### Reference snapshot input decks

The [legacy deck](parthinput.legacy) selects legacy matrices, spectra,
and direct fluxes. The [MHD deck](parthinput.mhd) selects variable-density
standard and Elsässer transfers, selected mediator bands, inverse-density
and pressure-donor diagnostics, and legacy spectra. Both use the raw
magnetic field, one requested transfer shell per octave, and iteration 20.

Run the decks in separate output directories with a CUDA build. For the
native grid, run `mpiexec -n 2 "$gpu" -i "$input"` with absolute paths for
the executable and deck. For the half-grid run:

```bash
half=(analysis/input/stride=2)
for axis in 1 2 3; do
  half+=("parthenon/mesh/nx$axis=256" "parthenon/meshblock/nx$axis=128"
         "parthenon/mesh/x${axis}min=-0.0009765625"
         "parthenon/mesh/x${axis}max=0.9990234375")
done
mpiexec -n 2 "$gpu" -i "$input" "${half[@]}"
```

The half grid uses source indices `0,2,…,510` on each axis. The shifted
bounds align the coarse cell centers with the retained fine cells while
keeping the box length at one. Use the Fourier restriction workflow for
the independent `64³` and `128³` low-pass comparisons.
[Retained native and half-grid runs](verification/stride-sampling.md) ·
[Low-pass and common-cutoff runs](verification/theory-snapshot.md#reproduce-the-gpu-pilot)

<a id="3-cross-check-the-formulations"></a>

## Verification status and interpretation

| Check | Current evidence |
|---|---|
| Basis and closures | Manufactured NumPy comparisons exercise primitive Elsässer tendencies and individual transfers. Retained reference runs check standard–Elsässer changes of basis, pressure exchange, transpose pairs, and mediator reconstruction. The earlier native CUDA verification had a maximum required scaled residual of `2.62e-7`. [Verification overview](verification/README.md#verification-records) |
| Hydro and joint PDFs | Manufactured gas-only primitive and conserved inputs reproduce the zero-field MHD limit for shared terms. All four selected joint histograms matched bin-for-bin between CPU and CUDA on the `128³` low-pass reference. About 27.3% of cells exceed the default plasma-beta upper edge of 100, and the overflow bin retains them. [Hydro](verification/hydro.md) · [Joint histograms](verification/joint-histograms.md) |
| Local diagnostics | The `128³` CUDA local-spectrum pilot resumed after the first window size and closed the power budget to `5.12e-8` with the mean contribution included. In the common-cutoff theory pilot, the local sub-Alfvénic fraction at the same octave changed from about 0.64 to 0.36 when the magnetic guide cutoff decreased from 8 to 4. [Local spectrum](verification/local-spectrum.md) · [Theory pilot](verification/theory-snapshot.md) |
| Grouped I/O and restart | Seven CPU energy-transfer regressions passed in the grouped-schema check. The grouped-schema and restart checks passed on two A100 GPUs. The updated reference decks ran at `64³` using stride 8, and the grouped MHD export had a maximum required scaled residual of `3.41e-7`. The earlier `512³` and `256³` datasets remain readable through the compatibility reader. [Schema verification](analysis-schema.md#verification) · [Restart](verification/checkpoint-restart.md) |

The verification notes retain the source or fixture, configuration,
precision and backend, measured residuals, and commands or code to
reproduce the checks. The CTest selector is `-L energy_transfer` for a
build with the analysis regressions enabled.
[Verification index and build instructions](verification/README.md)

### Interpretation limits and remaining work

- Compare raw and projected fields to measure sensitivity to magnetic
  divergence. The reference's raw-field diagnostic budget covers the
  implemented ideal terms. Explicit dissipation and GLM cleaning need the
  coefficients and the cleaning field of the solver. The Python
  `--bracket PREVIOUS FOLLOWING` report compares all terms with the time
  difference, and the residual measures numerical losses. The budget
  closes for one driven `256³` run with explicit dissipation. Snapshot
  `00020` has no such data. [Budget](verification/dissipation.md)
- Low-pass filtering changes both field structure and the set of
  receivers available above a cutoff. In the retained comparison,
  the mean pressure dilatation changes from about `-0.01773` at
  `512³` to `+0.00141` at `128³` and `+0.00454` at `64³`.
  Compare common shell ranges and cutoff conventions before interpreting
  resolution trends. Testing common-support partial fluxes and a Favre
  decomposition would add independent checks.
  [Resolution and numerics](verification/resolution-and-numerics.md) ·
  [Pressure exchange](verification/conservative-pairs.md)
- Current transfers use spherical shells. Local and mean-field
  anisotropy are measured through spectra and spatial increments.
  Directional shell transfers, transfers between solenoidal and
  compressive components, and helicity transfers remain possible
  extensions. Guide strength, window width, and filter choice matter
  when comparing directional diagnostics across runs.
- The legacy product-rule path has its own Nyquist and shell-edge
  precision conventions. The paired theory operators supply the
  reference for discrete closure. The retained field and time coverage
  support measurement and cross-verification ahead of shell-model
  calibration. Multi-time coverage and full solver budget checks are
  needed to constrain temporal evolution and unresolved losses.
