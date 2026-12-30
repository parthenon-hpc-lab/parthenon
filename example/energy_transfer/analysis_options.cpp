//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

#include "analysis_options.hpp"

#include <string>
#include <utility>

#include "parameter_input.hpp"

namespace energy_transfer {
namespace {
constexpr auto old_block = "energy_transfer";
constexpr const char *snapshot_units[]{state_block, spectra_block,    local_spectra_block,
                                       joint_block, octaves_block,    geometry_block,
                                       pairs_block, conditioned_block};

template <typename T>
void SetAlias(parthenon::ParameterInput &input, const std::string &old_name,
              const char *block, const std::string &name, const T &value) {
  if (input.DoesParameterExist(block, name)) {
    PARTHENON_REQUIRE_THROWS(input.Get<T>(block, name) == value,
                             "Conflicting settings for energy_transfer/" + old_name +
                                 " and " + block + "/" + name);
  } else {
    input.Set<T>(block, name, value);
  }
}

template <typename T>
void Alias(parthenon::ParameterInput &input, const std::string &old_name,
           const char *block, const std::string &name) {
  if (input.DoesParameterExist(old_block, old_name))
    SetAlias(input, old_name, block, name, input.Get<T>(old_block, old_name));
}
} // namespace

bool Enabled(parthenon::ParameterInput &input, const char *block) {
  return input.DoesParameterExist(block, "enabled") ? input.GetBoolean(block, "enabled")
                                                    : input.DoesBlockExist(block);
}

bool SnapshotEnabled(parthenon::ParameterInput &input) {
  for (const auto *unit : snapshot_units)
    if (Enabled(input, unit)) return true;
  return false;
}

void NormalizeAnalysisInput(parthenon::ParameterInput &input) {
  const bool flat = input.DoesBlockExist(old_block);
  const bool old_mode = input.DoesParameterExist(old_block, "mhd_mode");
  const bool old_snapshot = input.DoesParameterExist(old_block, "mhd_theory");
  const bool read_snapshot = old_snapshot && input.GetBoolean(old_block, "mhd_theory");
  const bool only = read_snapshot &&
                    input.DoesParameterExist(old_block, "mhd_theory_only") &&
                    input.GetBoolean(old_block, "mhd_theory_only");
  const auto mode = old_mode ? input.GetString(old_block, "mhd_mode") : "none";
  if (old_mode) {
    PARTHENON_REQUIRE_THROWS(mode == "none" || mode == "hydro" ||
                                 mode == "compressible" || mode == "frozen" ||
                                 mode == "incompressible",
                             "Invalid energy_transfer/mhd_mode: " + mode);
    if (mode != "none") {
      SetAlias(input, "mhd_mode", input_block, "physics",
               std::string(mode == "hydro" ? "hydro" : "mhd"));
      SetAlias(input, "mhd_mode", theory_block, "formulation",
               std::string(mode == "frozen"  ? "frozen_density"
                           : mode == "hydro" ? "compressible"
                                             : mode));
    }
  }
  const auto enable_alias = [&](const char *name, const char *unit, bool enabled) {
    // A configured canonical block is enabled unless its switch is explicit.
    PARTHENON_REQUIRE_THROWS(
        !input.DoesBlockExist(unit) || Enabled(input, unit) == enabled,
        std::string("Conflicting unit selection in energy_transfer/") + name + " and <" +
            unit + ">");
    SetAlias(input, name, unit, "enabled", enabled);
  };
  if (old_mode || old_snapshot)
    enable_alias(only ? "mhd_theory_only" : "mhd_mode", transfers_block,
                 mode != "none" && !only);
  if (old_snapshot) {
    PARTHENON_REQUIRE_THROWS(!read_snapshot || mode != "none",
                             "energy_transfer/mhd_theory requires mhd_mode");
    for (const auto *unit : {state_block, spectra_block, octaves_block})
      enable_alias("mhd_theory", unit, read_snapshot);
  }
  if (input.DoesParameterExist(old_block, "mhd_mediators"))
    enable_alias("mhd_mediators", mediators_block,
                 mode != "none" && !only &&
                     !input.GetString(old_block, "mhd_mediators").empty());
  constexpr std::pair<const char *, const char *> optional_units[]{
      {"mhd_theory_joint_pairs", joint_block},
      {"mhd_theory_local_windows", local_spectra_block},
      {"mhd_theory_pair_separations", pairs_block},
      {"mhd_condition_receivers", conditioned_block}};
  for (const auto &[name, unit] : optional_units) {
    if (input.DoesParameterExist(old_block, name))
      enable_alias(name, unit,
                   read_snapshot && !input.GetString(old_block, name).empty());
  }
  if (input.DoesParameterExist(old_block, "mhd_theory_geometry"))
    enable_alias("mhd_theory_geometry", geometry_block,
                 read_snapshot && input.GetBoolean(old_block, "mhd_theory_geometry"));

  if (flat) {
    for (const auto &name : input.GetParameterNames(old_block)) {
      if (name.starts_with("input_") && name != "input_stride" && name != "input_pad")
        Alias<std::string>(input, name, input_block, name.substr(6));
      if (name.starts_with("compute_")) Alias<bool>(input, name, legacy_block, name);
    }
  }
  Alias<int>(input, "input_stride", input_block, "stride");
  Alias<int>(input, "input_pad", input_block, "pad");
  Alias<parthenon::Real>(input, "gamma", input_block, "gamma");
  Alias<std::string>(input, "mhd_snapshot_provenance", input_block, "provenance");
  Alias<std::string>(input, "output_file", output_block, "file");
  Alias<int>(input, "output_number", output_block, "iteration");
  Alias<bool>(input, "resume", output_block, "resume");
  Alias<parthenon::Real>(input, "checkpoint_interval", output_block,
                         "checkpoint_interval");
  Alias<parthenon::Real>(input, "progress_interval", output_block, "progress_interval");
  Alias<int>(input, "low_pass_resolution", low_pass_block, "resolution");
  Alias<parthenon::Real>(input, "low_pass_cutoff", low_pass_block, "cutoff");
  Alias<std::string>(input, "low_pass_output", low_pass_block, "file");
  Alias<bool>(input, "low_pass_only", low_pass_block, "only");
  Alias<std::string>(input, "binning", theory_block, "binning");
  Alias<int>(input, "num_shells", theory_block, "num_shells");
  Alias<int>(input, "log_shells_per_octave", theory_block, "log_shells_per_octave");
  Alias<int>(input, "mhd_shell_stride", theory_block, "shell_stride");
  Alias<bool>(input, "mhd_include_mean", theory_block, "include_mean");
  Alias<bool>(input, "mhd_include_overflow", theory_block, "include_overflow");
  Alias<bool>(input, "mhd_project_magnetic", theory_block, "project_magnetic");
  Alias<bool>(input, "mhd_forcing", input_block, "read_acceleration");
  Alias<parthenon::Real>(input, "mhd_density_fraction", theory_block, "density_fraction");
  Alias<parthenon::Real>(input, "mhd_longitudinal_fraction", theory_block,
                         "longitudinal_fraction");
  Alias<bool>(input, "mhd_legacy_split", transfers_block, "legacy_split");
  Alias<bool>(input, "mhd_pressure_donors", transfers_block, "pressure_donors");
  Alias<bool>(input, "mhd_inverse_density", transfers_block, "inverse_density");
  Alias<std::string>(input, "mhd_mediators", mediators_block, "shells");
  Alias<std::string>(input, "mhd_mediator_donors", mediators_block, "donors");
  Alias<bool>(input, "mhd_elsasser_mediators", mediators_block, "elsasser");
  Alias<bool>(input, "mhd_theory_mean_frame", spectra_block, "mean_frame");
  Alias<std::string>(input, "mhd_theory_joint_pairs", joint_block, "pairs");
  Alias<std::string>(input, "mhd_theory_local_windows", local_spectra_block, "windows");
  Alias<parthenon::Real>(input, "mhd_theory_local_min_coherence", local_spectra_block,
                         "min_coherence");
  Alias<std::string>(input, "mhd_theory_octaves", octaves_block, "lower_modes");
  Alias<std::string>(input, "mhd_theory_guide_ratios", pairs_block, "guide_ratios");
  Alias<std::string>(input, "mhd_theory_pair_separations", pairs_block, "separations");
  Alias<std::string>(input, "mhd_condition_receivers", conditioned_block, "receivers");
  Alias<std::string>(input, "mhd_condition_donors", conditioned_block, "donors");
  Alias<std::string>(input, "mhd_condition_mediators", conditioned_block, "mediators");
  Alias<bool>(input, "mhd_condition_donor_scale", conditioned_block, "donor_scale");
  Alias<int>(input, "mhd_theory_log_bins", theory_block, "log_bins");
  Alias<parthenon::Real>(input, "mhd_theory_log_min", theory_block, "log_min");
  Alias<parthenon::Real>(input, "mhd_theory_log_max", theory_block, "log_max");
  Alias<parthenon::Real>(input, "mhd_theory_field_floor", theory_block, "field_floor");

  // Preserve the defaults of a flat deck when it selects the legacy analysis.
  if (flat && mode == "none" && !Enabled(input, transfers_block) &&
      !Enabled(input, mediators_block) && !SnapshotEnabled(input) &&
      !(input.DoesParameterExist(low_pass_block, "only") &&
        input.GetBoolean(low_pass_block, "only"))) {
    for (const auto *name : {"compute_UU", "compute_spec_U"})
      if (!input.DoesParameterExist(legacy_block, name))
        input.SetBoolean(legacy_block, name, true);
  }
}
} // namespace energy_transfer
