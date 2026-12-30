<!-- This file was made in part with generative AI. -->

# Restriction and numerical sensitivity

## Check and rationale

Check GPU or CPU restriction against an independent Fourier calculation on
a manufactured field. The independent result applies a radial low pass
and shifts samples to the coarse cell centers before downsampling. Compare
the snapshot fluxes at common physical cutoffs across native and restricted
resolutions. Compare skew and product-rule forms to distinguish a discrete
product-rule defect from measured compressible transfer. Each spectral
first derivative uses zero on its own Nyquist plane to preserve the real
field convention. [Numerical conventions](../plan.md#3-cross-check-the-formulations),
[transfer definitions](https://arxiv.org/abs/1706.06339)

## Results

The `16³ → 8³` distributed restriction agreed with the full-complex
NumPy reference for density, pressure, velocity and magnetic field in the
four-rank CPU and CUDA regressions. A pure real Nyquist mode retained kinetic
energy and had vanishing first-derivative work. An on-edge Fourier mode at
`sqrt(32)` landed in the lower shell in both builds. In the native projected CUDA case the normalized
product-rule differences were approximately `2.75e-3` for kinetic advection,
`1.18e-2` for magnetic advection, and `3.18e-3` for the velocity-to-magnetic
tension transfer. These are diagnostics of the discretization because
they compare two discrete forms on the very same fields.

At the common physical cutoff `k = 142.172` on the unit cube, the
projected compressible mechanical flux per cell was `0.10880` at `64³`,
`0.17668` at `128³`, and `0.20240` at `512³`. The higher-resolution
cases include more receiver modes above the cutoff and retain more
grid-scale structure in the primary fields. Interpret this comparison
with the retained range recorded in each output.

## Aliasing

Products of modes above one third of the grid size `N` alias onto resolved
modes. `analysis/input/pad = 2` refines the mesh by a factor of two and
interpolates the primitive fields by zero-padding their spectra. The mesh
blocks then describe the refined mesh, e.g., `nx1 = 512` for a `256³`
snapshot. Source Nyquist modes are split between both signs, so the source values
are retained. This removes aliasing in the quadratic products and in their
contraction with a receiver. Products with more factors, such as
`sqrt(rho) u`, `B/sqrt(rho)`, and the energy densities, are formed on the finer
grid with less, but not zero, aliasing.

The table lists the change without padding relative to the padded result.
The native cases use the direct kinetic flux `flux_w/total` of two driven
`256³` runs. The sampled case is a `512³` snapshot read with `stride = 4`,
which itself aliases the modes above the coarse grid.

| Case | Quantity | `k = N/16` | `N/8` | `N/4` | `N/3` |
|---|---|---|---|---|---|
| `256³`, weak mean field, `nu = eta = 3e-4` | kinetic flux | 0.03 % | 0.15 % | 4.8 % | 40 % |
| `256³`, `v_A = 1` | kinetic flux | -0.02 % | -0.12 % | -0.9 % | -3.3 % |
| `512³`, stride 4 to `128³` | total flux | -2.4 % | -3.1 % | -4.2 % | -4.7 % |
| `512³`, stride 4 to `128³` | `UU` flux | 3.4 % | 9.6 % | 7.8 % | 7.3 % |

The cutoffs are the closest shell edges (`N/3` is 90.5 for `256³` and 45.3
for `128³`). Fluxes at `N/3` of the first case are below 0.02 % of the
injection scale flux. In the native cases the difference is almost entirely in
the compression part. Padding is therefore optional for resolved native data at
`k < N/8`, and advisable for sampled data or for conclusions near the grid
scale. Transfer matrices need eight times the memory (more than 80 GB in
double precision for `256³` with padding), whereas the direct fluxes for
`<analysis/legacy>/compute_flux_W` with padding fit on one GPU.

Interpolation of shocks can undershoot. The analysis stops if the density or,
for the shell and snapshot diagnostics, the pressure is not positive.
[Test](../test_dealiasing.py)

## Reproduction

Run [test_mhd.py](../test_mhd.py) for the independent restriction test.
The [snapshot driver](snapshot.py) uses CUDA to create the coarse BP5
inputs from the native grid. Use the [overview commands](README.md#reproduce-the-runs)
with both resolutions to write comparison figures and the
`product_rule_*` metrics using [verify.py](verify.py).
