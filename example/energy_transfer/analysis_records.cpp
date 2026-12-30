//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <openPMD/openPMD.hpp>

#include "analysis_options.hpp"
#include "globals.hpp"
#include "mhd_diagnostics.hpp"

namespace energy_transfer {
namespace {
struct Layout {
  const char *group;
  std::string record, component;
  const char *axes;
  const char *normalization;
};

Layout RecordLayout(std::string_view key) {
  key.remove_prefix(4); // Internal diagnostic identifiers retain the historical prefix.
  if (!key.starts_with("theory_")) {
    if (key.starts_with("triad_")) {
      const auto channel = key.substr(6);
      return {mediators_block, channel == "RR" ? "density_triad" : "triad",
              std::string(channel), "mediator,receiver,donor", "spatial sum"};
    }
    for (const auto &[prefix, record, axes] : {std::tuple{"rate_", "rate", "receiver"},
                                               std::tuple{"flux_", "flux", "cutoff"}}) {
      if (key.starts_with(prefix)) {
        const auto channel = key.substr(std::string_view(prefix).size());
        return {transfers_block,
                (channel == "RR" ? "density_" : "") + std::string(record),
                std::string(channel), axes, "spatial sum"};
      }
    }
    constexpr std::pair<const char *, const char *> shell_records[]{
        {"energy_u", "kinetic_energy"},
        {"energy_b", "magnetic_energy"},
        {"energy_internal", "internal_energy"},
        {"energy_plus", "elsasser_plus_energy"},
        {"energy_minus", "elsasser_minus_energy"},
        {"mass_spectrum", "mass_spectrum"},
        {"density_power", "density_power"},
        {"residual_energy", "residual_energy"},
        {"cross_helicity", "cross_helicity"},
        {"weighted_cross_helicity", "weighted_cross_helicity"},
        {"magnetic_helicity", "magnetic_helicity"}};
    for (const auto &[name, record] : shell_records) {
      if (key == name) return {transfers_block, record, {}, "shell", "spatial sum"};
    }
    return {transfers_block, key == "RR" ? "density_matrix" : "matrix", std::string(key),
            "receiver,donor", "spatial sum"};
  }

  key.remove_prefix(7);
  const auto scalar = [&](const char *unit, std::string name, const char *axes,
                          const char *normalization = "raw sums") -> Layout {
    return {unit, std::move(name), {}, axes, normalization};
  };
  if (key == "state_joint")
    return scalar(joint_block, "counts", "pair,first_bin,second_bin,weight");
  if (key == "state_moments") return scalar(state_block, "moments", "weight,moment");
  if (key == "spectra")
    return scalar(spectra_block, "isotropic", "mode,moment",
                  "volume-mean power; mode sums");
  if (key == "mean_frame_spectra")
    return scalar(spectra_block, "mean_frame", "parallel_mode,perpendicular_mode,moment",
                  "volume-mean power; mode sums");
  if (key == "wave_mode_spectra")
    return scalar(spectra_block, "wave_modes", "parallel_mode,perpendicular_mode,moment",
                  "volume-mean power; mode sums");
  if (key == "local_window_moments")
    return scalar(local_spectra_block, "window_moments", "window,moment");
  if (key == "local_frame_spectra")
    return scalar(local_spectra_block, "directional",
                  "window,parallel_mode,perpendicular_mode,moment", "volume mean");
  if (key == "local_mean_power")
    return scalar(local_spectra_block, "mean_power", "window,moment", "volume mean");
  if (key == "local_unassigned_spectra" || key == "local_nyquist_spectra")
    return scalar(local_spectra_block,
                  key == "local_nyquist_spectra" ? "nyquist" : "unassigned",
                  "window,radial_mode,moment", "volume mean");
  if (key == "octave_power")
    return scalar(octaves_block, "power", "octave,moment", "volume mean");
  if (key == "octave_mach")
    return scalar(octaves_block, "mach", "octave,guide_cutoff,Mach_bin,moment");
  if (key == "octave_speed_joint")
    return scalar(octaves_block, "speed_joint",
                  "octave,guide_cutoff,speed_bin,alfven_speed_bin,weight");
  if (key == "geometry_moments") return scalar(geometry_block, "moments", "moment");
  if (key == "curvature_joint")
    return scalar(geometry_block, "curvature_joint", "field_bin,curvature_bin");
  if (key == "band_force" || key == "coarse_moments")
    return scalar(geometry_block, std::string(key), "octave,moment");
  if (key == "propagation")
    return scalar(geometry_block, "propagation", "octave,polarity,moment");
  if (key == "interaction_ratio")
    return scalar(geometry_block, "interaction_ratio", "octave,polarity,bin");
  if (key == "pair_moments")
    return scalar(pairs_block, "moments",
                  "separation,guide,direction,polar_bin,azimuth_bin,moment");
  if (key == "pair_ratios")
    return scalar(pairs_block, "ratios", "separation,guide,direction,quantity,bin");
  if (key == "pair_structure")
    return scalar(pairs_block, "structure_functions",
                  "separation,guide,polar_bin,increment,moment");
  if (key == "pair_increments")
    return scalar(pairs_block, "increments",
                  "separation,guide,polar_bin,increment,sign,bin");
  if (key == "pair_alignment_joint")
    return scalar(pairs_block, "alignment_joint",
                  "separation,guide,direction,quantity,product_bin,angle_bin");
  if (key.starts_with("condition_mediator_"))
    return scalar(conditioned_block, std::string(key.substr(10)),
                  "mediator,donor,receiver,reference,guide_cutoff,Mach_bin,moment");
  if (key.starts_with("condition_"))
    return scalar(conditioned_block, std::string(key.substr(10)),
                  "donor,receiver,reference,guide_cutoff,Mach_bin,moment");
  PARTHENON_THROW("Unmapped theory record " + std::string(key));
}

std::string RecordName(const Layout &layout) {
  std::string name = layout.group;
  std::replace(name.begin(), name.end(), '/', '_');
  return name + "_" + layout.record;
}

struct MetadataScope {
  const char *group;
  std::string name;
};

MetadataScope Scope(std::string_view name) {
  if (name.starts_with("mhd_")) name.remove_prefix(4);
  if (!name.starts_with("theory_")) {
    if (name == "elsasser_mediator_terms") return {mediators_block, std::string(name)};
    return {nullptr, "theory_" + std::string(name)};
  }
  name.remove_prefix(7);
  // These names are shared coordinate systems or input conventions.
  constexpr std::pair<const char *, const char *> product_prefixes[]{
      {"joint_", joint_block},      {"local_", local_spectra_block},
      {"state_", state_block},      {"octave_", octaves_block},
      {"pair_", pairs_block},       {"condition_", conditioned_block},
      {"geometry_", geometry_block}};
  for (const auto &[prefix, group] : product_prefixes) {
    if (name.starts_with(prefix))
      return {group, std::string(name.substr(std::string_view(prefix).size()))};
  }
  constexpr std::pair<const char *, const char *> product_metadata[]{
      {"mean_frame_", spectra_block},        {"spectrum_", spectra_block},
      {"spectral_", spectra_block},          {"mach_", octaves_block},
      {"speed_joint_", octaves_block},       {"guide_cutoff_", octaves_block},
      {"band_force_", geometry_block},       {"coarse_", geometry_block},
      {"propagation_", geometry_block},      {"polarities", geometry_block},
      {"interaction_ratio_", geometry_block}};
  for (const auto &[prefix, group] : product_metadata) {
    if (name.starts_with(prefix)) return {group, std::string(name)};
  }
  return {nullptr, "theory_" + std::string(name)};
}

std::vector<std::string> AxisLabels(const char *text) {
  std::istringstream labels(text);
  std::vector<std::string> result;
  std::string label;
  while (std::getline(labels, label, ','))
    result.push_back(label);
  return result;
}
} // namespace

void MhdDiagnostics::Write(openPMD::Iteration &iteration) const {
  if (mode.empty()) return;
  iteration.setAttribute("theory_formulation", formulation);
  iteration.setAttribute("theory_shell_edges", edges);
  iteration.setAttribute("theory_include_mean", static_cast<int>(include_mean));
  iteration.setAttribute("theory_include_overflow", static_cast<int>(include_overflow));
  iteration.setAttribute("theory_magnetic_projection",
                         static_cast<int>(magnetic_projection));
  iteration.setAttribute("theory_gamma", gamma);
  iteration.setAttribute(
      "theory_operator",
      std::string("periodic spectral skew form; zero Nyquist derivative"));
  iteration.setAttribute("analysis_resolution", resolution);
  iteration.setAttribute("analysis_rank_count", parthenon::Globals::nranks);
  iteration.setAttribute("analysis_execution_space",
                         std::string(Kokkos::DefaultExecutionSpace::name()));
  iteration.setAttribute("analysis_real_bits",
                         static_cast<int>(sizeof(parthenon::Real) * 8));
  iteration.setAttribute("analysis_box_length", box_length);

  std::map<std::string, const char *> groups;
  for (const auto &[name, dataset] : datasets) {
    const auto layout = RecordLayout(name);
    const auto record_name = RecordName(layout);
    auto mesh = iteration.meshes[record_name];
    if (groups.emplace(record_name, layout.group).second) {
      mesh.setAttribute("analysis_group", std::string(layout.group));
      mesh.setAttribute("analysis_product", layout.record);
      mesh.setAttribute("normalization", std::string(layout.normalization));
      mesh.setAxisLabels(AxisLabels(layout.axes));
      mesh.setGridSpacing(std::vector<double>(dataset.shape.size(), 1.));
      mesh.setGridGlobalOffset(std::vector<double>(dataset.shape.size(), 0.));
      if (std::string_view(layout.group) == transfers_block ||
          std::string_view(layout.group) == mediators_block)
        mesh.setAttribute("shell_edges_attribute", std::string("theory_shell_edges"));
      if (layout.record.ends_with("flux"))
        mesh.setAttribute("flux_sign", std::string("positive: low to high wavenumbers"));
    }
    if (layout.component.empty()) mesh.setAttribute("analysis_quantity", name.substr(4));
    auto field = mesh[layout.component.empty() ? openPMD::MeshRecordComponent::SCALAR
                                               : layout.component];
    field.setPosition(std::vector<double>(dataset.shape.size(), 0.));
    field.resetDataset(openPMD::Dataset(openPMD::Datatype::DOUBLE, dataset.shape));
    field.storeChunkRaw(dataset.values.data(), openPMD::Offset(dataset.shape.size(), 0),
                        dataset.shape);
  }
  const auto write_metadata = [&](const std::string &key, const auto &value) {
    const auto scope = Scope(key);
    if (!scope.group) {
      iteration.setAttribute(scope.name, value);
      return;
    }
    for (const auto &[name, group] : groups)
      if (std::string_view(group) == scope.group)
        iteration.meshes[name].setAttribute(scope.name, value);
  };
  for (const auto &[name, value] : statistics)
    write_metadata(name, value);
  for (const auto &[name, value] : descriptions)
    write_metadata(name, value);
  for (const auto &[name, value] : coordinates)
    if (!value.empty()) write_metadata(name, value);
  for (const auto &[name, value] : labels)
    if (!value.empty()) write_metadata(name, value);

  for (const auto &[name, group] : groups) {
    auto mesh = iteration.meshes[name];
    const std::string_view unit(group);
    if (unit == joint_block || unit == octaves_block || unit == pairs_block ||
        unit == geometry_block || unit == conditioned_block) {
      if (const auto it = coordinates.find("mhd_theory_log10_bin_edges");
          it != coordinates.end())
        mesh.setAttribute("log10_bin_edges", it->second);
    }
    if (unit == transfers_block)
      mesh.setAttribute("pressure_donors", static_cast<int>(pressure_donors));
    if (unit == mediators_block) {
      mesh.setAttribute("shells", mediators);
      mesh.setAttribute("donors", mediator_donors);
    }
  }
}

} // namespace energy_transfer
