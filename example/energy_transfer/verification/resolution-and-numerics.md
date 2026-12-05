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

## Reproduction

Run [test_mhd.py](../test_mhd.py) for the independent restriction test.
The [snapshot driver](snapshot.py) uses CUDA to create the coarse BP5
inputs from the native grid. Use the [overview commands](README.md#reproduce-the-runs)
with both resolutions to write comparison figures and the
`product_rule_*` metrics using [verify.py](verify.py).
