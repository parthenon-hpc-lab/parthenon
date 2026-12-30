# Weakly compressible MHD verification

The C++ `energy-transfer` executable produces all grid-scale results. This
directory documents checks of the output and provides Python tools to rerun,
compare, and plot the reduced results.

See the [analysis schema](../analysis-schema.md) for grouped inputs and BP5 records.

## Reproduce the runs

Enable MPI, heFFTe and openPMD in both builds. Set the GPU architecture for
the node. These are the CUDA A100 options used here with a host-staged MPI
installation. Set `ADIOS2_DIR` if CMake needs the ADIOS2 package location.

```bash
cmake -S . -B build-mhd-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DKokkos_ARCH_AMPERE80=ON -DKokkos_ENABLE_CUDA=ON \
  -DHeffte_ENABLE_GPU_AWARE_MPI=OFF -DPARTHENON_ENABLE_FFT=ON \
  -DPARTHENON_DISABLE_OPENPMD=OFF -DPARTHENON_SINGLE_PRECISION=ON
cmake --build build-mhd-cuda --target energy-transfer

cmake -S . -B build-mhd-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ENABLE_SERIAL=ON -DPARTHENON_ENABLE_FFT=ON \
  -DPARTHENON_DISABLE_OPENPMD=OFF -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build-mhd-cpu --target energy-transfer
ctest --test-dir build-mhd-cpu --output-on-failure -R '^energy_transfer_'
```

The Python scripts use `numpy`, `adios2`, and `openpmd_api`. Install
`matplotlib` to enable figures. From the repository root, with the input
located on the shared filesystem, run:

```bash
verify=example/energy_transfer/verification
gpu=build-mhd-cuda/example/energy_transfer/energy-transfer
cpu=build-mhd-cpu/example/energy_transfer/energy-transfer
snapshot=/scratch/B/pgrete/hpc-workspace/data_ref/mhd/parthenon.opmd.00020.bp
output=build-mhd-cuda/verification

python example/energy_transfer/test_mhd.py "$gpu" --single --ranks 4
python example/energy_transfer/test_mhd.py "$cpu" --ranks 4
python "$verify/snapshot.py" "$gpu" "$snapshot" "$output" \
  --gpu-ranks 4 --cpu-executable "$cpu" --cpu-ranks 4 \
  --sizes 512 64 128 --shell-stride 12 --mediators all
python "$verify/verify.py" "$output" --plots
```

The GPU build reads the full `512³` file and produces the `64³` and `128³`
inputs in C++. CPU comparisons use only the restricted inputs. Each case
directory contains the exact parameter deck, the log, the BP5 export, and
its plots. `runs.json` indexes the cases and `verification.json` contains
scaled residuals and common-cutoff comparisons. Use `--reuse` to resume a
run with the same deck and executable. If native and restricted runs
have separate output directories, pass the other directory to
`verify.py --additional`. Use `--native-size`, `--native-blocks`, `--iteration`,
`--gamma`, `--length`, and `--fields` for snapshots on other compatible
uniform periodic cubes. Compare existing results across snapshots with
`python "$verify/verify.py" "$output" --other other-output --plots`.

## Verification records

All four native cases passed on four A100s in CUDA single precision. All
sixteen restricted-grid cases passed across CPU double precision and CUDA
single precision, and both inverse-density snapshot cases passed on CUDA.
The largest required normalized residual on the native cases was
`2.62e-7`. The two Fourier and two energy-transfer CTest regressions passed.

| Check | Input and execution | Record |
|---|---|---|
| Variable-density change of basis and primitive Elsässer equations | Manufactured CPU/CUDA, reference (512³) CUDA and restricted inputs | [Compressible basis](compressible-basis.md) |
| Projected constant-density reduction and an aligned Alfvénic state | Manufactured CPU/CUDA and projected snapshot variants | [Incompressible basis](incompressible-basis.md) |
| Antisymmetric exchanges and pressure work | Manufactured CPU/CUDA and snapshot variants | [Conservative pairs](conservative-pairs.md) |
| Density, velocity divergence, and magnetic projection sensitivity | Raw, projected, and frozen-density snapshots | [Density and projection](density-and-projection.md) |
| Fourier restriction, Nyquist convention, aliasing, and resolution | Manufactured restriction, (64³), (128³), and native (512³) | [Resolution and numerics](resolution-and-numerics.md) |
| First-cell sampling and paired legacy/MHD exports | Manufactured CPU/CUDA, CUDA at 512³ and 256³ | [Stride sampling](stride-sampling.md) |
| Interrupted analysis, checkpoint failures, rank-count changes, and low-pass BP5 reuse | Manufactured CPU/CUDA and earlier CUDA restart at 256³ | [Checkpoint and restart](checkpoint-restart.md) |
| Snapshot state, spectra, reference-density Elsässer power, and forcing | Manufactured CPU/CUDA and common-cutoff CUDA at 64³ and 128³ | [Theory state and forcing](theory-state.md) |
| Joint histograms for conditional PDFs | Manufactured gas and magnetic fields | [Joint histograms](joint-histograms.md) |
| Hydro spectral transfers and snapshot diagnostics | Manufactured primitive and conserved BP5 inputs | [Hydro mode](hydro.md) |
| Mach-conditioned work and decomposition across mediators | Manufactured CPU/CUDA, including restart, and common-cutoff CUDA at 64³ and 128³ | [Theory work and mediator closure](theory-work.md) |
| Local guide estimators, alignment, polarity, and magnetic geometry | Manufactured CPU/CUDA and common-cutoff CUDA at 64³ and 128³ | [Theory guide-field checks](theory-guide.md) |
| Windowed local parallel/perpendicular fluctuation spectra, mean-power closure, and restart | Manufactured rotating folds, zero field and uniform oblique field, plus the 128³ low-pass reference on CUDA | [Local spectrum](local-spectrum.md) |
| Profiling regions, cost of the units, and setup of runs with several GPUs | Snapshot 00020 at `512³` and `256³` on one and two A100 GPUs | [Performance](performance.md) |
| CPU/GPU agreement and native resource use | CPU/CUDA on restricted grids, CUDA on the native grid | [CPU/GPU agreement](cpu-gpu.md) |
| Recovery of pair transfers from mediator sums | Manufactured and restricted inputs with complete mediator coverage | [Mediator sums](mediators.md) |
| Isolated inverse-density contributions in tension and pressure | Manufactured and projected restricted inputs | [Inverse-density coefficient](inverse-density.md) |

## Findings to carry forward

- The local spectra separate window-mean energy from fluctuations. In the
  128³ pilot, the means contain about 80% of the kinetic and 26% of the
  magnetic energy for 16-cell windows. The fraction in the means decreases
  with window size. Compare local spectra using the same window convention.
  [Local spectrum verification](local-spectrum.md)
- The reference snapshot has RMS Mach number 0.422 and RMS density contrast
  9.40%. About 0.229% of cells are locally supersonic, with a maximum Mach
  number of 1.48. The longitudinal velocity fraction is about 1.05% after
  excluding the mean. These measures describe different aspects of the flow
  and should accompany the transfers in comparisons.
- At native resolution the raw spectral RMS divergence of the magnetic
  field is about 5.22 in code units. The Helmholtz projection reduces this to
  about `1.13e-6` in the CUDA single-precision run. Keep both versions when
  measuring projection sensitivity.
- The legacy product-rule split changes the native projected magnetic
  advection matrix by about 1.18% of the common transfer scale. The paired
  discrete operators and basis identity have much smaller residuals.
  Compare legacy and skew-form results before interpreting differences as
  physical compressible effects.
- At constant density after both projections, the native discrete
  opposite-sign Elsässer term is still `1.48e-4` of the common transfer
  scale. The resolved manufactured test gives zero within tolerance.
  The projected native pressure-work residuals are below `9e-9` on that scale.
- Pressure dilatation changes sign with the snapshot resolution. The spatial
  mean `<p div(U)>` is about `-1.773e-2` at native resolution,
  `+1.411e-3` on the `128³` low-pass field, and `+4.543e-3` on the
  `64³` field. The energy exchange inferred from these low-pass inputs
  therefore depends on which scales are retained.
- The initial CPU/GPU check exposed a shell assignment difference at the
  logarithmic edge `sqrt(512)`. Defining the MHD edges in double precision
  resolved it. A manufactured on-edge Fourier mode guards this convention.
- The snapshot supplies `magnetic_psi` and does not provide the time-dependent
  GLM cleaning speed, acceleration, or an exact discrete RHS. The reported
  transfer budgets use ideal MHD terms. The projection comparison measures
  sensitivity to the raw magnetic divergence.
