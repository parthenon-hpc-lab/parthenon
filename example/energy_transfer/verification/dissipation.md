<!-- This file was made in part with generative AI. -->

# Explicit dissipation and the shell budget

## Definitions

`<analysis/input>/viscosity` is the kinematic viscosity `nu` and
`resistivity` is the magnetic diffusivity `eta`, both constant in space and
in the units of the snapshot. For a receiver shell `K` the transfer unit
stores, as spatial sums like the other rates,

```text
rate_viscous   = sum_x W_K . div(tau) / sqrt(rho),   W = sqrt(rho) u
                 tau_ij = nu rho (d_i u_j + d_j u_i - 2/3 delta_ij div u)
rate_resistive = -eta sum_x |curl B_K|^2
rate_cleaning  = -sum_x B_K . grad(psi)
```

These are the terms of AthenaPK with `viscosity_coeff = fixed` and
`resistivity_coeff = fixed`. The derivatives are spectral, whereas a
finite volume code uses second-order differences, which dissipate less close to
the grid scale. `read_psi = true` reads the cleaning field of GLM-MHD
(`psi_field`, default `psi`). Its term vanishes for a solenoidal field.

## Budget

`theory_report.py CURRENT REPORT --bracket PREVIOUS FOLLOWING` compares the
time difference of the shell energies of three snapshots with the exported
rates. The report separates ideal terms, forcing, cleaning, and explicit
dissipation. `explicit_terms` lists the available ones. The remaining
`residual_per_cell` contains numerical dissipation, terms without data, and
the error of the time bracket. Without coefficients it also contains the
physical dissipation, so do not read it as numerical dissipation in that
case.

The rates are averaged over both intervals with the weights of the difference
quotient. Otherwise, forcing that changes between the snapshots appears in the
residual.

The entry `dissipation` lists the rates per volume, their spectra, the
magnetic Prandtl number, and the lengths `(nu^3/eps)^(1/4)` and
`(eta^3/eps)^(1/4)`, where `eps` is the total explicit rate per mass. These
lengths assume a Kolmogorov cascade and that explicit dissipation dominates,
which the residual tests.

## Check with a driven simulation

A stationary `256³` AthenaPK run with `nu = eta = 3e-4` (GLM-MHD, weak mean
field) was restarted with three snapshots 0.005 time units apart. Rates per
cell in units of `1e-3` for the shells ending at the listed mode:

| Shell | Ideal terms | Forcing | Dissipation | Time difference | Residual |
|---|---|---|---|---|---|
| kinetic, 3.4 (forced) | -182.2 | 188.1 | -8.66 | -2.73 | 0.05 |
| kinetic, 9.5 | 4.86 | 0.01 | -4.44 | 0.42 | -0.01 |
| kinetic, 22.6 | 4.81 | 0.01 | -5.02 | -0.17 | 0.02 |
| magnetic, 9.5 | 9.95 | | -8.48 | 1.51 | 0.03 |
| magnetic, 22.6 | 11.69 | | -13.07 | -1.16 | 0.22 |

The forced shell had a residual of 1.9 with the forcing of the central
snapshot only. The remaining magnetic residual is positive for all shells
and sums to 1.8 % of the resistive losses. The lower dissipation of the
second-order resistive flux at high wavenumbers is a likely reason. The
cleaning term is at most `1.3e-5` per shell. Above `k = 90` the residual is as
large as the explicit dissipation, so interpret the shells there with care.

[Test of the rates and the bracket](../test_dissipation.py)
