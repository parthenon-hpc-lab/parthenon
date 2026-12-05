# CPU/GPU agreement and native resource use

## Check and rationale

Compare the C++ reduced exports from CPU double precision and CUDA single
precision on identical prefiltered input. The comparison checks
implementation and precision sensitivity independently of the refinement
comparison. Native runs verify the distributed GPU execution path. The
metric is maximum absolute transfer-matrix difference normalized by the
common transfer scale. [Precision and backend plan](../plan.md#4-validate-on-the-reference-turbulence-data)

## Results

The native projected compressible pass ran on four A100 80 GB GPUs, one
MPI rank per GPU, with host-staged heFFTe MPI. Its C++ transfer phase
took about 154 seconds. Device usage during an isolated native pass was about 12 GiB per
GPU with this rank layout. These are measurements from this node and
shell count. The four native transfer phases took 154–161 seconds.

At `64³` the maximum CPU/GPU matrix difference across the four modes was
`9.48e-7` on the common transfer scale. At `128³` it was `1.59e-6`.
Both satisfy the `1e-5` criterion. The initial result was about
`3.8e-4` before the shell-edge precision fix. In that run the cutoff
`sqrt(512)` was rounded below the exact Fourier radius in the single-precision
build. The corrected builds use identical shell edges and assign the same modes.

## Reproduction

Run the [overview workflow](README.md#reproduce-the-runs) with both
executables. Compare the `gpu_agreement` metrics with the `1e-5` threshold.
To sample memory alongside a native run, use this command on the GPU node.

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 2
```

The snapshot runner records C++ stage timings and the device information.
The [snapshot checker and plots](verify.py) read the reduced BP5 results.
