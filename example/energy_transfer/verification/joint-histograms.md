# Joint snapshot histograms

Enable cell histograms with `mhd_theory = true` and select ordered pairs in
`<energy_transfer>`. These histograms use the cell values on the analysis
grid. They can be enabled in a theory-only job or alongside shell transfers.

```ini
<energy_transfer>
mhd_mode = compressible
mhd_theory = true
mhd_theory_joint_pairs = rho:sonic_mach,alfven_mach:plasma_beta
```

The first quantity specifies the conditioning axis. `all` selects one
orientation of each pair of available quantities. Use an empty setting to
omit the histograms. Each pair accumulates bins on the device, reduces
them across MPI ranks, and is saved as its own checkpoint work unit.

| Quantity | Cell value in input units |
|---|---|
| `rho`, `pressure` | Source density and thermal pressure |
| `speed`, `sound_speed`, `sonic_mach` | \(\lvert u\rvert\), \(\sqrt{\gamma p/\rho}\), and their ratio |
| `kinetic_energy`, `internal_energy` | \(\rho\lvert u\rvert^2/2\) and \(p/(\gamma-1)\) |
| `magnetic_strength`, `magnetic_energy` | \(\lvert B\rvert\) and \(\lvert B\rvert^2/2\) |
| `alfven_speed`, `alfven_mach`, `plasma_beta` | \(\lvert B\rvert/\sqrt{\rho}\), \(\lvert u\rvert/v_A\), and \(2p/\lvert B\rvert^2\) |

Velocity and magnetic field follow the selected analysis projections.
Density follows the source cells as in the state moments. The first three
rows are available in hydro mode.

`mhd_theory_state_joint` has axes `[pair, first bin, second bin, weight]`.
Use the `mhd_theory_joint_pairs` and `mhd_theory_joint_weights` attributes
to identify pairs and weights. The weight columns are cell count and the
sum of source density. The cell volume is constant and cancels in the
normalization of either PDF. The regular bins are half-open in log10 space and
use `mhd_theory_log10_bin_edges`. Four extra bins follow for underflow
(including zero), overflow, weak field, and nonfinite values. Alfvén Mach
number and plasma beta use the weak-field bin at or below
`mhd_theory_field_floor`. Alfvén speed remains defined there. Each pair
includes the entire grid in its weight totals.

## Calculate a conditional PDF

From `example/energy_transfer/verification`, load the BP5 export and call
`conditional_pdf`. The density returned here integrates over the regular
log10 bins of the second quantity for each populated regular bin of the
first quantity. Empty rows return NaN. Use the raw histogram for tail
probabilities and conditioning on exceptional bins.

```python
from theory_report import conditional_pdf, load

attrs, data = load("transfer.00020.bp")
edges, pdf = conditional_pdf(attrs, data, "rho:sonic_mach", weight="mass_density")
```

## Verification

The manufactured regression compares each cell and mass bin to a NumPy
reduction. Its examples include zero speed, weak magnetic field and upper
tails, and verify that the conditional PDFs integrate to one on populated
regular rows. The MPI restart test interrupts a run after its first
joint histogram, verifies that the rerun restores it, and compares all
66 pairs against the reference. The report checks total cell count and
total density for each exported pair. [Regression](../test_state_joint.py) · [Report](theory_report.py)

The regression passed on two CPU ranks and on two A100 GPUs. On the 128³
low-pass reference snapshot, each of the four selected pairs recovers
2,097,152 cells. All histogram counts and density sums agree exactly
between the CPU double-precision and CUDA single-precision runs. For the
`alfven_mach:plasma_beta` pair, about 27.3% of the volume falls above the
default upper edge of \(\beta=100\). The overflow bin retains these cells.
[CPU reference report](../../../../data_ref/mhd/state-joint-00020.deVTRg/cpu/summary.json) ·
[CUDA reference report](../../../../data_ref/mhd/state-joint-00020.deVTRg/cuda/summary.json)

```bash
python example/energy_transfer/test_state_joint.py "$cpu" --ranks 2
python example/energy_transfer/test_state_joint.py "$gpu" --ranks 2 --single
```
