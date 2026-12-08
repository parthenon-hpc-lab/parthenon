# Energy transfer checkpoint and restart

The regression interrupts a manufactured periodic `32³` analysis after
completed MHD donor work, mediator work, legacy donor work, and the first
spectrum. It resumes the same output each time. This tests that all ranks
skip the same saved work, that results are assembled from both restored and
new reductions, and that restarting an already complete analysis does not
change its BP5 files. [Checkpoint regression](../test_checkpoint.py) ·
[Restart controls](../plan.md#progress-and-restart)

The regression passed with double precision on CPU at one and four MPI
ranks and with single precision on two A100 GPUs. The resumed run agreed
with the uninterrupted run for every exported component, including
transfers, triads, fluxes, and spectra. The completed-output rerun left all
file modification times unchanged.

```bash
ctest --test-dir build-entrans -R '^energy_transfer_checkpoint$' --output-on-failure
python example/energy_transfer/test_checkpoint.py \
  build-entrans/example/energy_transfer/energy-transfer --ranks 4
python example/energy_transfer/test_checkpoint.py "$gpu" --ranks 2 --single
```

The reference snapshot `00020` also passed on two A100 GPUs at `256³`.
This run used `parthinput.mhd`, the documented half-grid overrides, and
`energy_transfer/checkpoint_interval=5` and
`energy_transfer/progress_interval=5`. The process was stopped after a
checkpoint containing the MHD setup results and the first donor column.
The restarted command reused both and completed the remaining work. The
maximum required MHD residual was `6.72e-7`, below the single-precision
tolerance of `1e-5`. Relative to the previously retained half-grid MHD
analysis, all 141 MHD records agreed with a maximum scaled difference of
`7.76e-16`. [Half-grid run instructions](../plan.md#reference-snapshot-input-decks) ·
[MHD verification code](verify.py)
