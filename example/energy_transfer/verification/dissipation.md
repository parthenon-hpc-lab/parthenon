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
the grid scale. The components `viscous_unit` and `resistive_unit` hold the same
rates for `nu = 1` and `eta = 1`. `dissipation` in `<theory/transfers>` controls these
rates. It is on by default with all terms or a nonzero coefficient. `read_psi = true`
reads the cleaning field of GLM-MHD (`psi_field`, default `psi`). Its term vanishes for a
solenoidal field.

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

The entry `dissipation` lists the explicit rates per volume, their spectra, and
the [Kolmogorov lengths](#kolmogorov-lengths). They describe the flow only if
explicit dissipation dominates, which the residual tests.

## Effective viscosity and resistivity

With implicit dissipation (ILES), the numerical scheme removes the energy. With
`--bracket`, `time_bracket_budget.effective_dissipation` gives the viscosity and
resistivity that explain this loss,

```text
loss(K)   = ideal terms + forcing + cleaning - time difference
nu_eff(K) = loss_u(K) / (-rate_viscous_unit(K))
eta_eff(K) = loss_b(K) / (-rate_resistive_unit(K))
```

for each shell (`by_shell`) and in `total`. The loss contains explicit and
numerical dissipation, so with explicit coefficients the values are the total
effective ones. The lengths and, if the export contains `<theory/spectra>`, the
Reynolds numbers follow from the total.

- The three snapshots must be close to each other, and a driven run needs
  `read_acceleration = true`. Otherwise the forcing counts as a negative loss.
- In shells with more forcing than loss, the loss is a small difference of large
  terms. `total` excludes them (`shells_in_total`) and assigns them its
  coefficient.
- Numerical dissipation is not a Laplacian operator. If `by_shell` varies, the
  total is a mean weighted with the dissipation spectrum. It then depends on the
  resolution, the solver, and the flow, and is not a material property. The same
  holds for the effective Prandtl number.

## Kolmogorov lengths

`kolmogorov` contains the viscous length `(nu^3/eps)^(1/4)` and the resistive
length `(eta^3/eps)^(1/4)`, each as length, mode `L/(2 pi l)`, and number of cells.
`eps` is a rate per mass, and both conventions in the literature are listed:
`total_rate` uses the sum of the viscous and resistive losses, `own_rate` only the
loss of the channel. The resistive length applies for `Pm <= 1`. For `Pm > 1` the
eddies at the viscous length stretch the field to smaller scales. The additional
entry `resistive_high_prandtl`, the viscous length times `Pm^(-1/2)`, is then the
relevant one for `Pm` well above 1. All of them assume a Kolmogorov cascade. The
[Taylor lengths](theory-snapshot.md) follow from the spectra alone, but in ILES they
depend on the grid and the solver as well.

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

Without the coefficients in the input, the budget of the same snapshots gives
`nu_eff = 2.98e-4` and `eta_eff = 2.95e-4`. The viscosity of each shell is within 1 %
of the true value for shells ending at modes 4 to 64. The resistivity falls from 0.3 %
to 5 % below it between modes 4 and 45.

## Effective coefficients of an ILES

A driven `256³` run without explicit dissipation (HLLD, PPM, GLM-MHD, `v_A = 1` along
the mean field, `u_rms = 0.71`) was restarted with snapshots 0.0025 time units apart:

| Shell ending at mode | 9.5 | 22.6 | 45.3 | 76.1 | 107.6 | 128 | total |
|---|---|---|---|---|---|---|---|
| `nu_eff / 1e-5` | 1.9 | 2.4 | 3.6 | 4.3 | 2.3 | 0.4 | 2.85 |
| `eta_eff / 1e-5` | 2.2 | 2.9 | 4.9 | 7.2 | 4.5 | 3.2 | 4.21 |

Both rise by factors of 2 to 3 up to a third of the grid size and fall beyond it, so
the scheme does not act like a constant viscosity. The totals correspond to
`Re = 2470`, `Rm = 1670`, `Pm = 0.68`, and Kolmogorov lengths of 0.20 and 0.26 cells
(total rate). Four choices of the three snapshots change them by less than 0.5 %. This is
the error of the bracket, not that of the interpretation as a viscosity.

One of these choices starts from the snapshot written directly after the
restart, in which AthenaPK stores no acceleration yet. Its forced shell is off by more
than the loss, which the total excludes. Do not use such a snapshot for the budget
of the forced shells.

[Test of the rates and the bracket](../test_dissipation.py)
