# Inverse-density coefficient

## Check and rationale

Use `mhd_inverse_density = true` to replace the factor `1/sqrt(rho)` by
`1/sqrt(rho) - 1/sqrt(mean(rho))` in the tension and pressure operators,
holding the donor and receiver energy fields fixed. This isolates the
coefficient from changes to the energy fields themselves. Compare
the resulting terms against the manufactured Fourier oracle, and
verify the tension, magnetic-pressure, and thermal-pressure transpose
pairs and the complete pressure donor sum.
[Grete et al.](https://arxiv.org/abs/1706.06339),
[configuration and transfer definitions](../plan.md#running-the-mhd-diagnostics)

## Results

The manufactured comparison passed on CPU and CUDA. The projected
`64³` and `128³` CUDA snapshots passed the transpose and pressure donor
sum checks with maximum normalized residuals of `1.10e-8` and
`5.13e-9`. The largest coefficient contributions were in the tension pair,
at about 1.95% and 2.30% of the common transfer scale, respectively.
The magnetic-pressure contributions were about 0.77% and 0.90% of that
scale. These amplitudes isolate the coefficient with the energy fields fixed.

## Reproduction

Run [test_mhd.py](../test_mhd.py) to compare with the manufactured NumPy
calculation. To repeat the measurement on the restricted reference
snapshot, use the variables and the input in the
[overview](README.md#reproduce-the-runs).

```bash
python "$verify/snapshot.py" "$gpu" "$snapshot" "$output/inverse-density" \
  --gpu-ranks 4 --sizes 64 128 --shell-stride 12 --modes compressible \
  --inverse-density
python "$verify/verify.py" "$output/inverse-density" --plots
```

[verify.py](verify.py) writes the `inverse_density_*` residuals and
magnitudes to `verification.json` and plots the coefficient contribution
as a signed flux in `inverse-density.png`.
