# Conservative exchanges and pressure work

## Check and rationale

Check transpose antisymmetry of kinetic and magnetic advection, the
magnetic-tension and magnetic-pressure pairs, internal-energy advection
and exchange, and the root-density redistribution. Sum over complete
pressure donors and verify the equivalence of the `PU` and `SUP`
kinetic pressure-work decompositions. Check full ideal adiabatic exchange
and, when exported, compare the total kinetic pressure work with the
direct spatial sum of `p div(U)`. The checks isolate conservative
redistribution and conversion between reservoirs.
[Grete et al.](https://arxiv.org/abs/1706.06339),
[pressure-work derivation](../plan.md#2-add-density-and-internal-energy-diagnostics)

## Results

The manufactured four-rank CPU cases passed the transpose and
pressure-work tests. The native projected CUDA case passed the same
reduced-matrix checks with a maximum required residual below `1e-5`.
The verification JSON lists the `pair_*`, `pressure_work_sum`, and
`adiabatic_ideal_exchange` residuals for each case. Reduced precision can
leave small absolute cancellation defects in near-zero mean-shell entries,
so the tests scale those residuals by the case transfer scale.

The direct pressure-dilatation mean was `-0.0177251` on the native projected
case, `+0.0014111` at `128³`, and `+0.0045433` at `64³`. For each of these
cases the `PU` donor sum agrees with the direct spatial calculation and
the matched internal-energy exchange cancels it. The sign difference
persists after the budget check and reflects the chosen low-pass fields.

## Reproduction

Use the [overview commands](README.md#reproduce-the-runs). The
[manufactured oracle](../test_mhd.py) independently evaluates each donor RHS.
The [snapshot checker and plots](verify.py) use the C++ transfer exports.
