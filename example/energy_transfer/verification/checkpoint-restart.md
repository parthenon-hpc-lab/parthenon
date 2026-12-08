# Energy transfer checkpoint and restart

The regression interrupts a manufactured periodic `32³` analysis after
completed MHD donor work, mediator work, legacy donor work, and the first
spectrum. It resumes the same output each time. This tests that all ranks
skip the same saved work, that results are assembled from both restored and
new reductions, and that restarting an already complete analysis does not
change its BP5 files. The MPI case saves the first checkpoint on one rank and
resumes with the requested rank count. The test compares every reduced output
with an uninterrupted reference. [Checkpoint regression](../test_checkpoint.py) ·
[Restart controls](../plan.md#progress-and-restart)

The failure cases change the analysis settings, truncate the checkpoint, and
block the temporary file with a directory to force a rank-0 write error. They
require the job to exit promptly, and the write-error case checks that the
last committed checkpoint is still usable. The low-pass cases verify reuse
with periodic checkpoints disabled, rejection and explicit replacement after
a cutoff change, and regeneration of a missing low-pass product while a
completed transfer BP5 stays untouched. The [local spectra regression](local-spectrum.md)
also interrupts the theory analysis after a completed window width.

The updated regression passed on CPU at one and four ranks and in CUDA
single precision on two A100 GPUs. All resumed arrays agreed with the fresh
reference to the regression tolerance. The injected write error left the
previous checkpoint byte-for-byte intact. A CUDA rebuild after a local source
edit at the same Git revision rejected reuse of the held 128³ pilot output.

```bash
ctest --test-dir build-entrans -R '^energy_transfer_checkpoint$' --output-on-failure
python example/energy_transfer/test_checkpoint.py \
  build-entrans/example/energy_transfer/energy-transfer --ranks 4
python example/energy_transfer/test_checkpoint.py "$gpu" --ranks 2 --single
```

Before these restart changes, the reference snapshot `00020` also passed on
two A100 GPUs at `256³`.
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
