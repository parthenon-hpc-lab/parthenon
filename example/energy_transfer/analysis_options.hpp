//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#ifndef EXAMPLE_ENERGY_TRANSFER_ANALYSIS_OPTIONS_HPP_
#define EXAMPLE_ENERGY_TRANSFER_ANALYSIS_OPTIONS_HPP_

namespace parthenon {
class ParameterInput;
}

namespace energy_transfer {
inline constexpr auto input_block = "analysis/input";
inline constexpr auto output_block = "analysis/output";
inline constexpr auto low_pass_block = "analysis/low_pass";
inline constexpr auto legacy_block = "analysis/legacy";
inline constexpr auto theory_block = "theory";
inline constexpr auto transfers_block = "theory/transfers";
inline constexpr auto mediators_block = "theory/mediators";
inline constexpr auto conditioned_block = "theory/conditioned_work";
inline constexpr auto state_block = "theory/state";
inline constexpr auto spectra_block = "theory/spectra";
inline constexpr auto local_spectra_block = "theory/local_spectra";
inline constexpr auto joint_block = "theory/joint_histograms";
inline constexpr auto octaves_block = "theory/octaves";
inline constexpr auto geometry_block = "theory/geometry";
inline constexpr auto pairs_block = "theory/pairs";

// Translate existing flat decks before package registration or signature generation.
void NormalizeAnalysisInput(parthenon::ParameterInput &input);
bool Enabled(parthenon::ParameterInput &input, const char *block);
bool SnapshotEnabled(parthenon::ParameterInput &input);
} // namespace energy_transfer

#endif // EXAMPLE_ENERGY_TRANSFER_ANALYSIS_OPTIONS_HPP_
