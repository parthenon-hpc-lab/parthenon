// This file was made in part with generative AI.

#ifndef EXAMPLE_ENERGY_TRANSFER_MHD_DIAGNOSTICS_HPP_
#define EXAMPLE_ENERGY_TRANSFER_MHD_DIAGNOSTICS_HPP_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "defs.hpp"
#include "parthenon_arrays.hpp"

namespace openPMD {
class Iteration;
}

namespace parthenon {
class FFTManager;
class ParameterInput;
} // namespace parthenon

namespace energy_transfer {

class AnalysisCheckpoint;

using Field = parthenon::ParArray1D<parthenon::Real>;

struct MhdDataset {
  std::vector<std::uint64_t> shape;
  std::vector<double> values;
};

struct MhdDiagnostics {
  std::map<std::string, MhdDataset> datasets;
  std::map<std::string, double> statistics;
  std::map<std::string, std::string> descriptions;
  std::map<std::string, std::vector<double>> coordinates;
  std::map<std::string, std::vector<std::string>> labels;
  std::vector<double> edges;
  std::vector<int> mediators;
  std::vector<int> mediator_donors;
  std::string mode;
  std::string formulation;
  int resolution = 0;
  bool magnetic_projection = false;
  bool include_mean = false;
  bool include_overflow = false;
  bool pressure_donors = false;
  double box_length = 0;
  double gamma = 0;

  bool IsHydro() const { return mode == "hydro"; }

  // Called on rank 0. Keep the datasets alive until the series flushes.
  void Write(openPMD::Iteration &iteration) const;
};

std::vector<int> SelectShellIndices(const std::string &text, int count);

// With overwrite_input, a projection replaces the velocity and the magnetic field.
MhdDiagnostics AnalyzeMhd(parthenon::ParameterInput &input, parthenon::FFTManager &fft,
                          const Field &rho, const Field &velocity, const Field &magnetic,
                          const Field &pressure, const Field &acceleration,
                          const Field &psi, const std::vector<double> &edges,
                          parthenon::Real length, parthenon::Real gamma,
                          AnalysisCheckpoint &checkpoint, bool transfers_enabled,
                          bool mediators_enabled, bool overwrite_input);

struct SnapshotIdentity {
  std::optional<int> cycle;
  double time_unit = 1.;
  std::string iteration, revision, solver_deck, parent;
};

void WriteLowPass(parthenon::FFTManager &fft, int resolution, parthenon::Real cutoff,
                  const std::string &filename, const std::string &source,
                  const Field &rho, const Field &velocity, const Field &magnetic,
                  const Field &pressure, const Field &acceleration, double length,
                  double gamma, double time, const SnapshotIdentity &identity,
                  const std::string &signature, AnalysisCheckpoint &checkpoint);

} // namespace energy_transfer

#endif // EXAMPLE_ENERGY_TRANSFER_MHD_DIAGNOSTICS_HPP_
