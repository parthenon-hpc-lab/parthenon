# Incompressible reduction

## Check and rationale

Freeze density to the volume mean, project both vector fields to their
solenoidal parts, and compare the standard budget with the two Elsässer
budgets. In a resolved incompressible case, the skew and classical
advective forms agree, each polarity has an antisymmetric self-cascade,
and pressure work and opposite-sign coupling vanish. A manufactured state
with one polarity equal to zero checks cancellation of the nonlinear
cascade. [Carati et al.](https://doi.org/10.1080/14685240600774017),
[operator derivation](../plan.md#1-implement-the-standard-and-elsässer-transfer-operators)

## Results

On the four-rank CPU manufactured case, the maximum transfer matrix error
was `2.49e-14` in spatial-sum units, and the single-polarity cascade
vanished within the regression tolerance. The verification report treats
the coupling on the projected simulation data separately from the exact
discrete basis identity. The test for vanishing coupling uses the resolved
manufactured field, where both products satisfy the spectral product rule.

On the projected native CUDA snapshot, the three pressure-work residuals
were below `9e-9` on the common transfer scale. The opposite-sign term was
about `1.48e-4`, and the classical and skew cascade matrices differed by up
to `2.41e-3`. These differences remain after projection and show the
finite-grid product-rule defect in the incompressible calculation. The
matched discrete standard and Elsässer budgets still agreed within
`2.62e-7` on the same scale.

## Reproduction

Run the manufactured and projected snapshot cases in the
[overview](README.md#reproduce-the-runs). For existing exports, run
[verify.py](verify.py) with `--plots` and inspect the
`incompressible_*` residuals in `verification.json`. The reference and
single-polarity fixture are in [test_mhd.py](../test_mhd.py).
