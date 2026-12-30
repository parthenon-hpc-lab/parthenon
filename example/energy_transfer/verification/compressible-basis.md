# Variable-density standard and Elsässer transfers

## Check and rationale

Compare the directly computed energy-weighted Elsässer transfers with the
transformation of the standard kinetic and magnetic donor RHSs. Check each
`(K,Q)` matrix, the cutoff fluxes, and the mixed contractions used to
reconstruct kinetic energy. On a smooth manufactured field, independently
compute the primitive compressible Elsässer equations and apply
`dZ/dt = sqrt(rho) dz/dt + z d(sqrt(rho))/dt` before checking the shell
tendencies. The square-root weighting keeps the mechanical-energy sum
identical across the two bases. [Grete et al.](https://arxiv.org/abs/1706.06339),
[Banerjee and Galtier](https://arxiv.org/abs/1301.2470),
[operator derivation](../plan.md#1-implement-the-standard-and-elsässer-transfer-operators)

Both bases now combine the same shell products, so the `*_basis` residuals of new
exports are zero by construction. The NumPy reference and the primitive equations
remain independent. [Details](conservative-pairs.md#what-the-pair-residuals-test)

## Results

The four-rank double-precision CPU manufactured primitive and conserved
inputs agreed with the independent FFT reference to maximum absolute
matrix errors of `2.13e-14` and `3.55e-14` in spatial-sum units. On
four CUDA ranks in single precision the errors were `1.27e-5` and
`1.40e-5` in the same units. The scaled matrix, flux, and independent
primitive-equation tests passed. The native projected `512³` CUDA result
satisfied the change of basis and flux checks. The maximum over all
required normalized residuals was `2.61e-7`, below the `1e-5` criterion.

## Reproduction

Run the manufactured regression and the snapshot workflow in the
[overview](README.md#reproduce-the-runs). The independent NumPy code is
[test_mhd.py](../test_mhd.py). The shared [verification code](verify.py)
checks the `*_basis` metrics in `verification.json` and plots the transfer
matrices, fluxes, and residuals with `--plots`.
