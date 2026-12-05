# Mediator sums and shell triples

## Check and rationale

Verify that summing over a complete mediator axis recovers the pair
transfers, including the mean mediator. The check covers advection,
tension, magnetic pressure, and thermal exchange. The identity confirms
that a shell-triple export and its corresponding pair transfer use the
same projection and operator conventions. The exported mediator and donor
lists identify sparse selections. The density coefficient remains a
full field in these transfers. [Lessinnes et al.](https://arxiv.org/abs/0807.5076),
[export specification](../plan.md#5-export-interactions-and-flow-diagnostics)

## Results

Complete mediator sums passed in the CPU and CUDA manufactured regressions.
The manufactured sparse selection preserved the stored mediator and donor
indices and matched the corresponding slices of the complete result.
On the projected compressible CUDA low-pass cases, the
largest normalized mediator-sum residuals were `2.08e-7` at `64³`
and `2.05e-7` at `128³`. The
`triad_*` entries in `verification.json` report the residual separately
for each transfer operator.

## Reproduction

Run the [overview workflow](README.md#reproduce-the-runs) with
`--mediators all`. [test_mhd.py](../test_mhd.py) checks the identity
on the manufactured grid. [verify.py](verify.py) sums the mediator axis
and creates `mediators.png` showing the absolute transfer magnitudes
per mediator. In a direct C++ deck use `mhd_mediators` and
`mhd_mediator_donors` to select bands for a larger run.
