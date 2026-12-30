// This file was made in part with generative AI.

#ifndef EXAMPLE_ENERGY_TRANSFER_MHD_SNAPSHOT_DIAGNOSTICS_HPP_
#define EXAMPLE_ENERGY_TRANSFER_MHD_SNAPSHOT_DIAGNOSTICS_HPP_

#include <utility>

#include "analysis_checkpoint.hpp"
#include "mhd_spectral.hpp"

namespace energy_transfer {

struct SnapshotFields {
  const Field &rho, &velocity, &magnetic, &pressure, &acceleration, &weighted;
  const FourierField &velocity_ft, &magnetic_ft, &weighted_ft, &density_ft, &force_ft;
};

enum class SnapshotQuantity {
  rho,
  pressure,
  speed,
  sound_speed,
  sonic_mach,
  kinetic_energy,
  internal_energy,
  magnetic_strength,
  alfven_speed,
  alfven_mach,
  plasma_beta,
  magnetic_energy
};

struct SnapshotOptions {
  SnapshotOptions(parthenon::ParameterInput &input, MhdDiagnostics &out,
                  bool transfers_enabled);
  void Describe(MhdDiagnostics &out) const;
  // Convert the relative field floor with the RMS of the analyzed magnetic field
  void SetFieldFloor(const SpectralOperators &ops, const Field &magnetic,
                     MhdDiagnostics &out);
  double OctaveForShell(int shell, const MhdDiagnostics &out) const;

  // Units that work on the spectra of the fields
  bool NeedsSpectra() const {
    return spectra || geometry || !octaves.empty() || !separations.empty();
  }

  bool enabled = false;
  bool state = false;
  bool spectra = false;
  bool geometry = false;
  bool mean_frame = false;
  bool donor_scale = false;
  double mean_frame_min_ratio = 0;
  int bins = 0;
  double log_min = 0, log_max = 0;
  double relative_field_floor = 0; // in units of the RMS magnetic field
  double field_floor = 0;          // in units of the magnetic field
  std::vector<double> octaves, guide_ratios;
  std::vector<std::pair<SnapshotQuantity, SnapshotQuantity>> joint_pairs;
  std::vector<int> local_windows;
  double local_min_coherence = 0.;
  int polar_bins = 0;
  bool pair_diagonals = false;
  int structure_orders = 0;
  std::vector<int> separations, receivers, donors, mediators, mediator_donors;
};

void AnalyzeSnapshot(const SpectralOperators &ops, const SnapshotFields &fields,
                     const SnapshotOptions &options, MhdDiagnostics &out,
                     AnalysisCheckpoint &checkpoint);

class MachConditioning {
 public:
  MachConditioning(const SpectralOperators &ops, const SnapshotFields &fields,
                   const SnapshotOptions &options, const MhdDiagnostics &out);
  void Prepare(int donor);
  bool Active() const { return active_; }
  void Record(AnalysisCheckpoint::Values &columns, const std::string &term,
              const Field &rhs) const;
  static void Place(MhdDiagnostics &out, const SnapshotOptions &options, int donor,
                    const std::string &term, const std::vector<double> &values,
                    int mediator = -1);

 private:
  using Mask = Kokkos::View<unsigned char **, Kokkos::LayoutRight>;
  const SpectralOperators &ops_;
  const SnapshotFields fields_;
  const SnapshotOptions &options_;
  const MhdDiagnostics &out_;
  std::vector<Field> receivers_;
  std::vector<Mask> receiver_mach_;
  Mask donor_mach_;
  bool active_ = false;
  bool use_donor_scale_ = false;
};

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_MHD_SNAPSHOT_DIAGNOSTICS_HPP_
