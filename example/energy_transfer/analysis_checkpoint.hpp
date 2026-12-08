#ifndef EXAMPLE_ENERGY_TRANSFER_ANALYSIS_CHECKPOINT_HPP_
#define EXAMPLE_ENERGY_TRANSFER_ANALYSIS_CHECKPOINT_HPP_

#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace parthenon {
class ParameterInput;
}

namespace energy_transfer {

struct CheckpointError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Every rank plans work from the same immutable restart snapshot. Rank 0
// retains newly reduced data for the next checkpoint.
class AnalysisCheckpoint {
 public:
  using Values = std::map<std::string, std::vector<double>>;
  static constexpr auto signature_attribute = "energy_transfer_checkpoint_signature";

  AnalysisCheckpoint(parthenon::ParameterInput &input, const std::string &source,
                     const std::string &output, int iteration, bool low_pass_only);
  ~AnalysisCheckpoint();
  AnalysisCheckpoint(const AnalysisCheckpoint &) = delete;
  AnalysisCheckpoint &operator=(const AnalysisCheckpoint &) = delete;

  bool Complete() const { return complete_; }
  const Values *FindRestored(const std::string &unit) const;
  // Collective. Only rank 0 needs to supply the reduced payload.
  void Save(const std::string &unit, Values values);
  void Report(const std::string &message, bool phase = false);

  // The writer closes the staged BP5 series before rank 0 publishes it.
  void
  Publish(const std::function<void(const std::string &, const std::string &)> &write);
  // All ranks write the staged grid. Rank 0 publishes the closed BP5 directory.
  void PublishLowPass(
      const std::function<void(const std::string &, const std::string &)> &write);

 private:
  using Clock = std::chrono::steady_clock;
  const bool root_;
  const bool resume_;
  const double checkpoint_interval_;
  const double progress_interval_;
  const bool low_pass_only_;
  const Clock::time_point start_ = Clock::now();
  Clock::time_point last_checkpoint_ = start_;
  Clock::time_point last_report_ = start_;
  std::filesystem::path pattern_, output_, checkpoint_, staging_;
  std::string signature_;
  int lock_ = -1;
  bool complete_ = false;
  bool replace_output_ = false;
  bool dirty_ = false;
  std::map<std::string, Values> restored_, pending_;
  void FlushOnRoot();
};

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_ANALYSIS_CHECKPOINT_HPP_
