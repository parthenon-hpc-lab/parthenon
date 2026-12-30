<!-- This file was made in part with generative AI. -->

# Energy-transfer analysis schema

Use `<analysis/input>` to describe the snapshot and `<theory>` for shared
analysis settings. Add the blocks for the diagnostics you want. A block
with settings is active unless it sets `enabled = false`. For a unit
that needs no options, set `enabled = true` in its block. Shared settings
alone do not request diagnostics.

## Input blocks

| Block | Parameters |
|---|---|
| `<analysis/input>` | `physics` (`hydro` or `mhd`), `file`, `quantity_type` (`primitive` or `conserved`), `stride`, `pad`, `gamma`, `read_acceleration`, `viscosity`, `resistivity`, `read_psi`, `provenance`, and source variable mappings such as `variable_prefix`, `rho_field`, or `velocity_mesh`. |
| `<analysis/output>` | `file`, `iteration`, `progress_interval`, `checkpoint_interval`, and `resume`. |
| `<analysis/low_pass>` | `resolution`, `cutoff` in box modes, `file`, and `only`. The cutoff defaults to half of the coarse resolution. |
| `<analysis/legacy>` | The existing `compute_*` switches for legacy transfer matrices, spectra, and direct fluxes. |
| `<theory>` | `formulation` (`compressible`, `frozen_density`, or `incompressible`), `density_fraction`, `longitudinal_fraction`, `project_magnetic`, `binning`, `num_shells`, `log_shells_per_octave`, `shell_stride`, `include_mean`, `include_overflow`, `log_bins`, `log_min`, `log_max`, and [`field_floor`](#weak-magnetic-fields). Hydro uses the compressible formulation. |
| `<theory/transfers>` | `terms`, `elsasser`, `dissipation`, `legacy_split`, `pressure_donors`, and `inverse_density`. Use `enabled = true` to compute shell matrices, rates, and fluxes with the defaults. [Selection of terms](#selection-of-terms) |
| `<theory/mediators>` | `shells`, `donors`, `terms`, and `elsasser`. The shell selections take indices or `all`. `terms` works as for the transfers, without `PU` and `FU`. |
| `<theory/conditioned_work>` | `receivers`, `donors`, `mediators`, and `donor_scale`. This unit uses the transfer operators and requires `<theory/transfers>`. |
| `<theory/state>` | `enabled = true` computes volume- and mass-weighted state moments. |
| `<theory/spectra>` | Global isotropic spectra and an optional `mean_frame` spectrum. The box mean defines an axis only if the mean field is at least `mean_frame_min_ratio` (0.01) times the RMS field. |
| `<theory/local_spectra>` | `windows` in cells and `min_coherence`. |
| `<theory/joint_histograms>` | `pairs` as comma-separated `first:second` entries or `all`. |
| `<theory/octaves>` | `lower_modes`. These default to `2,4`. |
| `<theory/geometry>` | `enabled = true` computes magnetic geometry. Add `<theory/octaves>` for geometry measures by band. |
| `<theory/pairs>` | `separations` in cells, `guide_ratios`, `polar_bins` (18 uniform bins of the angle between separation and guide), `diagonals` (`true` adds the 10 face and body diagonals to the 3 grid axes), and `structure_orders` (highest order of the structure functions, 0 by default). |

For example, this selection produces joint PDF data from a hydro snapshot.
Set the periodic mesh dimensions and bounds in the ordinary Parthenon mesh
blocks.

```ini
<analysis/input>
physics = hydro
file = snapshot.bp

<theory/joint_histograms>
pairs = rho:sonic_mach,pressure:kinetic_energy
```

[Sample spectra deck](parthinput.example) · [Legacy reference deck](parthinput.legacy) · [MHD reference deck](parthinput.mhd)

### Selection of terms

`terms` in `<theory/transfers>` is a comma-separated list of `UU`, `BB`, `BUT`,
`UBTb`, `BUPbb`, `UBPbb`, `PU`, `FU`, `SUP`, `USP`, `SS`, and `RR`, or one of the
groups `incompressible` (the first four) and `all` (the default). The analysis only
transforms and stores the fields that the selection needs. For example, this block
computes the terms of the incompressible equations and nothing else:

```ini
<theory/transfers>
terms = incompressible
```

| Option | Default | Effect |
|---|---|---|
| `elsasser` | with all terms | Cascade and coupling of the Elsässer energies, and their pressure and forcing channels for the selected terms |
| `dissipation` | with all terms or a nonzero `viscosity` or `resistivity` | Rates of the explicit terms, including divergence cleaning |
| `legacy_split` | with all terms | Product-rule splits of `UU`, `BB`, and `UBTb`, if selected |
| `pressure_donors` | `false` | Magnetic pressure by donor polarity. Requires `elsasser`, `BUPbb`, and `UBPbb` |
| `inverse_density` | `false` | Contributions of the density contrast to the selected tension and pressure terms |

- The totals (`mechanical_total` and `z_*_total`, `z_*_mixed`, `z_*_transformed`) are
  only written if all terms of the momentum and induction equations are selected.
- The shell energies are written for the fields of the selected terms.
- The selection of terms does not change the fields. Use `formulation` for a constant
  density or solenoidal fields.
- The time difference budget of `theory_report.py` needs all ideal terms of an energy.

### Weak magnetic fields

A magnetic field at or below `field_floor` times the RMS field has no direction and no
Alfvén speed for the Mach numbers, plasma beta, field-line geometry, pairs, and local
spectra. The RMS is that of the analyzed field, including its mean. The floor has to
exceed roundoff: with zero net flux, a filtered field vanishes if only the mean mode
passes the filter. The default is `1e-12` in double and `1e-6` in single precision. Use
`1e-6` also for single-precision snapshots in a double-precision build. The output holds
the relative value as `theory_relative_field_floor` and the value in units of the
magnetic field as `theory_field_floor`.

## Grouped output

The iteration carries `analysis_schema_version = 2`, `input_physics`, and
shared metadata such as `theory_formulation` and `theory_shell_edges`.
Each mesh record carries its `analysis_group`, such as `theory/transfers`
or `theory/joint_histograms`. The structured Python view uses the same
groups as the input deck.

| Group | Example records and components |
|---|---|
| `theory/transfers` | `theory_transfers_matrix`, `theory_transfers_rate`, and `theory_transfers_flux` with transfer components such as `UU` and `PU`. With `dissipation`, the rates include `viscous_unit` and `resistive_unit`, i.e., the dissipation for unit coefficients. With a nonzero `viscosity` or `resistivity`, or with `read_psi`, the rates include the components `viscous`, `resistive`, and `cleaning`. The `density_matrix`, `density_rate`, and `density_flux` records carry `RR`, whose units differ from energy transfer. |
| `theory/mediators` | `theory_mediators_triad` with transfer components such as `UU` and `BUT`, and `theory_mediators_density_triad` for `RR`. |
| `theory/state` | `theory_state_moments`. |
| `theory/spectra` | `theory_spectra_isotropic`, `theory_spectra_mean_frame`, and, with a mean field at least as strong as the RMS fluctuations, `theory_spectra_wave_modes`. |
| `theory/joint_histograms` | `theory_joint_histograms_counts`, with pair names, bin edges, and weight labels on the record. |
| `theory/local_spectra` | `theory_local_spectra_directional`, `theory_local_spectra_unassigned`, `theory_local_spectra_nyquist`, and `theory_local_spectra_mean_power`. |
| `analysis/legacy` | Existing record keys such as `UU`, `flux_w`, or `spec_u_pow_sum`, with the group attribute added for discovery. |

With `example/energy_transfer` on your Python path, read the grouped arrays
using the example's BP5 reader.

```python
from analysis_output import read_analysis

attrs, results = read_analysis("transfer.00020.bp")
uu = results["theory/transfers"]["matrix"]["UU"]
```

Existing `<energy_transfer>` keys are accepted as aliases. Conflicting
old and new settings raise an error. Command-line overrides of updated
decks use block-qualified names such as `analysis/input/stride=2` and
`analysis/output/checkpoint_interval=5`. The Python reader and
verification scripts also open older flat BP5 exports. Checkpoints
remain tied to the build that produced them. Use a fresh output path,
or set `analysis/output/resume=false` to regenerate an existing output.

[Joint histograms](verification/joint-histograms.md) · [Hydro mode](verification/hydro.md) · [Local spectra](verification/local-spectrum.md)

## Verification

The grouped-input regression reads a histogram-only hydro export, checks
the transfer and mediator components in a combined export, and verifies
that conflicting old and new input keys are rejected. The grouped reader
was also checked against the retained flat histogram and transfer BP5
files. [Regression](test_state_joint.py)

Both reference decks were exercised on two A100 GPUs using snapshot
`00020` at `analysis/input/stride=8` with a 64³ mesh and 32³ meshblocks.
The MHD export passed the existing transfer checks with a maximum required
scaled residual of `3.41e-7`. The legacy deck produced the `analysis/legacy`
group, and the MHD deck produced legacy spectra and grouped transfer and
mediator records. [Reference outputs](../../../data_ref/mhd/grouped-schema-00020.roJU9Y)
