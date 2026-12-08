# Conditioned work and mediator closure

The variable-density manufactured fixture sums each Mach-stratified work
array across all bins, including exceptional categories. The result is
compared with the existing signed UU, BUT, BUPbb, and PU matrix entries at
the same receiver and donor. It also checks the split into positive and
negative signed work, the first-kinetic-shell donor-octave conditioning,
BUT–UBTb exchange, Mach-conditioned mediator BUT, and recovery of the direct
Elsässer cascade and coupling from complete mediator coverage. The restarted
case compares every restored output array to a continuous run.
[Conservative-pair conventions](conservative-pairs.md) ·
[Mediator-sum conventions](mediators.md) ·
[Manufactured test](../test_snapshot_diagnostics.py)

The reference pilot checks signed work closure on selected pairs and retains
the `k=8` signed mechanical flux using common complete shells. The
conditioned sums agreed with the unconditioned matrices to a maximum scaled
error of `1.21e-6` on the 64³ case and `7.82e-7` on
the 128³ case. The signed `k=8` flux was approximately 0.1379 per cell
on both grids. Conditioned means describe associations within the sampled
time. Testing a causal relation requires companion times or controlled
forcing comparisons. [Report and plotting script](theory_report.py)
