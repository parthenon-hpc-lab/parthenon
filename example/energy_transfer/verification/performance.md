<!-- This file was made in part with generative AI. -->

# Performance and profiling

## Profile a run

The units of the analysis, the transfer operators, the FFTs, and the input and
output are [Kokkos profiling regions](../../../doc/sphinx/src/instrumentation.rst).
Load a [Kokkos tool](https://github.com/kokkos/kokkos-tools) to measure them:

```bash
KOKKOS_TOOLS_LIBS=/path/to/libkp_space_time_stack.so energy-transfer -i input
```

The tool fences the device at the region boundaries. This also makes the times of the
heFFTe calls correct, which otherwise return before the GPU has finished. With several
ranks, write the output of each rank to its own file. Without a tool, the exported
`theory_setup_seconds`, `theory_transfer_seconds`, and `theory_mediator_seconds`
give the totals.

The cost of the transfers is proportional to the number of donor shells, so few
shells (`log_shells_per_octave = 1`) are sufficient for a profile.

## Set up runs with several GPUs

- **MPI transport.** Without InfiniBand devices, Open MPI selects the `ob1` layer, which
  was 10 times slower for messages between GPUs on one node. Set
  `OMPI_MCA_pml=ucx`, and compare both when moving to a new system.
- **Meshblocks.** The meshblocks define the real-space box of each rank.
  With two ranks, `FFTManager` splits Fourier space in z. Use slabs in y for the
  meshblocks, e.g., `nx1 = 512`, `nx2 = 256`, `nx3 = 512` for a `512³` grid. Each FFT
  then exchanges its data once. Slabs in z need two exchanges, and a split in x two or
  three. Other rank counts were not measured.

## Measurements

Snapshot 00020 (`512³`, MHD, double precision input), default `<theory/transfers>` on
A100 80 GB GPUs that are connected by PCIe, with cuFFT, `p2p_plined`, and
GPU-aware MPI through UCX. `256³` is the same snapshot with `stride = 2`.
Transfer time per donor shell:

| Grid | Precision | GPUs, slabs | Time per donor | One FFT | Share of FFTs |
|---|---|---|---|---|---|
| `256³` | double | 1 | 0.23 s | 2.3 ms | 81 % |
| `256³` | double | 2, y | 0.26 s | 2.9 ms | 91 % |
| `256³` | double | 2, z | 0.40 s | 4.6 ms | 94 % |
| `256³` | double | 2, x | 0.57 s | 6.7 ms | 96 % |
| `256³` | double | 2, y, `ob1` | 2.3 s | 28 ms | 99 % |
| `512³` | double | 1 | 1.1 s | 10.0 ms | 74 % |
| `512³` | double | 2, y | 1.6 s | 17.8 ms | 91 % |
| `512³` | double | 2, z | 2.6 s | 30 ms | 94 % |
| `512³` | single | 1 | 0.68 s | 6.2 ms | 74 % |
| `512³` | single | 2, y | 0.93 s | 10.2 ms | 90 % |

The share of the FFTs refers to setup and transfers without input.

The number of FFTs per donor and the largest amount of memory in Kokkos arrays depend
on the [selected terms](../analysis-schema.md#selection-of-terms):

| Terms | FFTs per donor | `512³`, double, 1 GPU | Memory |
|---|---|---|---|
| All (default) | 81 | 1.1 s | 27.6 GB |
| `incompressible` | 27 | 0.37 s | 21.3 GB |
| `incompressible`, `elsasser = true` | 30 | not measured | as above |

The input fields take 8.6 GB of the memory. With all terms, the process used 31 GB of the
GPU, including cuFFT and the CUDA context. Single precision halves the memory of the
arrays, and two GPUs share it.

- **FFTs dominate, and two GPUs are slower than one.** In a `512³` FFT on two GPUs,
  12 of 18 ms are spent waiting for messages. Each GPU sends 269 MB, i.e., about
  23 GB/s, which is close to the limit of PCIe 4.0. For the transfers, the second GPU
  only helps if the memory of one is not sufficient. Faster links between the GPUs
  should change this.
- **heFFTe options hardly matter once the layout is right.** Pencils or slabs,
  `alltoall`, `alltoallv`, and point-to-point messages are within 2 %. Contiguous
  transforms (`use_reorder`) are 10 % slower on two GPUs and twice as slow on one.
  Staging through the host is 6 times slower.
- **Each product is computed once.** The gradients of a donor component serve all
  advection terms, the Elsässer transfers use the products of the standard terms, and
  the conservative terms follow from a transpose. Evaluating each term separately took
  265 FFTs per donor and 11 GB instead of 3.5 GB at `256³`. At `512³` it did not fit on
  one GPU.

The snapshot diagnostics for three octaves, two pair separations, and windows of 32 cells
(time and share of the FFTs, two GPUs with slabs in y):

| Unit | `256³`, double, 1 GPU | `256³`, double, 2 GPUs | `512³`, single, 1 GPU | `512³`, double, 2 GPUs |
|---|---|---|---|---|
| Local spectra | 6.3 s, 91 % | 3.2 s, 84 % | 43.3 s, 91 % | 25.5 s, 86 % |
| Pairs | 6.7 s, 36 % | 5.4 s, 58 % | 36.6 s, 18 % | 34.9 s, 57 % |
| Octaves | 1.0 s, 51 % | 0.9 s, 71 % | 4.7 s, 25 % | 5.7 s, 67 % |

The local spectra are local to each rank, and their time halves with the second GPU.
They transform each component of each window separately, i.e., 36864 FFTs of size `32³`
at `256³`. `FFTManager::ForwardBatch` calls the plan once per transform to avoid a wrong
stride in the batched heFFTe path. One transform takes 0.16 ms through heFFTe. With
a batched 3D cuFFT plan the same number of transforms took 0.04 s instead of 5.7 s in a
separate test, which contains only the transforms.
On one GPU, the kernel with the increments dominates the pairs.

Reading the eight fields (8.6 GB) of the snapshot with a warm file cache:

| Setup | Input |
|---|---|
| 1 GPU | 2.3 s |
| 2 GPUs | 1.7 s |
| 1 GPU, process bound to one core | 6.8 s |

- **All fields share one buffer.** Allocating and initializing a buffer for each field
  took another 2.7 s on one GPU and 1.4 s on two.
- **Do not bind a process to a single core.** ADIOS2 reads with several threads.
  `mpiexec` of Open MPI binds each process to one core for up to two processes. Use, e.g.,
  `--bind-to none`.
