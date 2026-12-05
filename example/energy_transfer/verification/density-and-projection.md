# Density, dilation, and magnetic projection

## Check and rationale

Compare each snapshot with full density, frozen density at identical
primitive velocity, and constant density with a solenoidal velocity.
Compare also raw versus projected magnetic fields at full density. This
isolates the effect of density in the weights, and then the effect of the
longitudinal part of the velocity. The raw comparison documents the
sensitivity to spectral magnetic divergence in a GLM snapshot.
[Grete et al.](https://arxiv.org/abs/1706.06339),
[comparison definitions](../plan.md#3-cross-check-the-formulations)

## Results

On the native reference input, RMS density contrast was 9.40%, RMS sonic Mach
number was 0.422, and the longitudinal kinetic-velocity fraction was 1.05%
with the mean excluded. About 0.229% of cells had Mach number greater than one.
These are measured flow diagnostics and remain separate from the transfer
changes. The raw spectral magnetic divergence RMS of 5.22 fell to
`1.13e-6` under projection. The table gives the native mechanical flux per
cell at the first two common physical cutoffs.

| Input variant | `k = 142.172` | `k = 1137.378` |
|---|---:|---:|
| Full density with projected magnetic field | 0.20240 | 0.02272 |
| Frozen density with projected magnetic field | 0.19813 | 0.02211 |
| Incompressible with both fields projected | 0.20135 | 0.01574 |
| Full density with raw magnetic field | 0.20272 | 0.02257 |

The effect of removing longitudinal velocity is stronger at the second
cutoff. The common-cutoff data in `verification.json` include the separate
channels and the third, highest common cutoff.

## Reproduction

Run all four snapshot variants using the [overview commands](README.md#reproduce-the-runs).
The C++ executable performs reconstruction, density freezing, and
projection. The Python [snapshot comparison code](verify.py) reports
common physical cutoffs and generates `compare-*.png` for the
frozen-density, incompressible, and raw comparisons.
