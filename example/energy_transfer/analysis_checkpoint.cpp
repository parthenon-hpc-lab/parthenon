#include "analysis_checkpoint.hpp"
#include "analysis_options.hpp"

#include <adios2.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <openPMD/openPMD.hpp>

#include "defs.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "provenance.hpp"
#include "utils/error_checking.hpp"
#include "utils/instrument.hpp"

namespace energy_transfer {
namespace {
namespace fs = std::filesystem;
constexpr std::uint64_t checkpoint_version = 0x455452414e530002;

bool IsRoot() { return parthenon::Globals::my_rank == 0; }

void Broadcast(std::string &value) {
#ifdef MPI_PARALLEL
  std::uint64_t size = value.size();
  PARTHENON_MPI_CHECK(MPI_Bcast(&size, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));
  if (!IsRoot()) value.resize(size);
  for (std::uint64_t offset = 0; offset < size;) {
    const int count =
        std::min<std::uint64_t>(size - offset, std::numeric_limits<int>::max());
    PARTHENON_MPI_CHECK(
        MPI_Bcast(value.data() + offset, count, MPI_CHAR, 0, MPI_COMM_WORLD));
    offset += count;
  }
#endif
}

void OnRoot(const std::function<void()> &operation) {
  std::string error;
  if (IsRoot()) {
    try {
      operation();
    } catch (const std::exception &exception) {
      error = exception.what();
    }
  }
  Broadcast(error);
  if (!error.empty()) throw CheckpointError(error);
}

std::string Signature(parthenon::ParameterInput &input, const std::string &source,
                      bool low_pass) {
  std::ostringstream result;
  result << checkpoint_version << ' ' << sizeof(parthenon::Real) << ' '
         << provenance::PARTHENON_GIT_HASH << ' ' << ENERGY_TRANSFER_SOURCE_HASH << '\n';
  if (low_pass) {
    const bool forcing =
        (Enabled(input, legacy_block) && input.GetBoolean(legacy_block, "compute_FU")) ||
        (input.DoesParameterExist(input_block, "read_acceleration") &&
         input.GetBoolean(input_block, "read_acceleration"));
    result << "low-pass " << forcing << ' ' << input.GetString(input_block, "physics")
           << '\n';
  }
  std::map<std::string, std::string> parameters;
  for (const auto &block : input.GetBlockNames()) {
    if (block == "energy_transfer" || block == output_block) continue;
    if (!source.empty() && !block.starts_with("analysis/") && block != theory_block &&
        !block.starts_with("theory/") && block != "parthenon/mesh")
      continue;
    for (const auto &name : input.GetParameterNames(block)) {
      if (low_pass && (block == theory_block || block.starts_with("theory/") ||
                       block == legacy_block))
        continue;
      if (low_pass && block == low_pass_block && name != "resolution" && name != "cutoff")
        continue;
      if (low_pass && block == input_block &&
          (name == "read_acceleration" || name == "provenance"))
        continue;
      if (block == "parthenon/mesh" && name == "num_packs") continue;
      parameters.emplace(block + "/" + name, input.GetAsUnresolvedString(block, name));
    }
  }
  for (const auto &[name, value] : parameters)
    result << std::quoted(name) << ' ' << std::quoted(value) << '\n';
  if (!source.empty()) {
    const auto path = fs::canonical(source);
    result << std::quoted(path.string()) << '\n';
    std::vector<fs::path> files;
    if (fs::is_directory(path)) {
      for (const auto &item : fs::recursive_directory_iterator(path))
        if (item.is_regular_file()) files.push_back(item.path());
    } else {
      files.push_back(path);
    }
    std::sort(files.begin(), files.end());
    for (const auto &file : files)
      result << std::quoted(file.string()) << ' ' << fs::file_size(file) << ' '
             << fs::last_write_time(file).time_since_epoch().count() << '\n';
  }
  return result.str();
}

bool MatchesLowPass(const fs::path &path, const std::string &signature) {
  adios2::ADIOS adios;
  auto io = adios.DeclareIO("CheckLowPassOutput");
  io.SetEngine("BP5");
  auto reader = io.Open(path.string(), adios2::Mode::ReadRandomAccess);
  const auto saved =
      io.InquireAttribute<std::string>(AnalysisCheckpoint::signature_attribute);
  const bool matches =
      reader.Steps() == 1 && saved && saved.Data() == std::vector<std::string>{signature};
  reader.Close();
  return matches;
}

void WriteSize(std::ostream &out, std::uint64_t size) {
  out.write(reinterpret_cast<const char *>(&size), sizeof(size));
}
void WriteString(std::ostream &out, const std::string &value) {
  WriteSize(out, value.size());
  out.write(value.data(), value.size());
}

void SyncFile(const fs::path &path) {
  const int file = open(path.c_str(), O_RDONLY);
  if (file < 0)
    throw std::system_error(errno, std::generic_category(), "Opening " + path.string());
  const int error = fsync(file) == 0 ? 0 : errno;
  close(file);
  if (error != 0)
    throw std::system_error(error, std::generic_category(), "Syncing " + path.string());
}

class CheckpointReader {
 public:
  explicit CheckpointReader(std::string_view input) : input_(input) {}
  std::uint64_t Size() {
    const auto bytes = Take(sizeof(std::uint64_t));
    std::uint64_t value;
    std::memcpy(&value, bytes.data(), bytes.size());
    return value;
  }
  std::string String() { return std::string(Take(Size())); }
  std::vector<double> Array() {
    const auto n = Size();
    if (n > input_.size() / sizeof(double)) Invalid();
    const auto bytes = Take(n * sizeof(double));
    std::vector<double> values(n);
    if (n != 0) std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  }
  bool Empty() const { return input_.empty(); }
  [[noreturn]] static void Invalid() {
    throw CheckpointError("Invalid or truncated energy-transfer checkpoint");
  }

 private:
  std::string_view Take(std::uint64_t size) {
    if (size > input_.size()) Invalid();
    auto result = input_.substr(0, size);
    input_.remove_prefix(size);
    return result;
  }
  std::string_view input_;
};
} // namespace

AnalysisCheckpoint::AnalysisCheckpoint(parthenon::ParameterInput &input,
                                       const std::string &source,
                                       const std::string &output, int iteration,
                                       bool low_pass_only)
    : root_(IsRoot()), resume_(input.GetOrAddBoolean(output_block, "resume", true)),
      checkpoint_interval_(input.GetOrAddReal(output_block, "checkpoint_interval", 600)),
      progress_interval_(input.GetOrAddReal(output_block, "progress_interval", 30)),
      low_pass_only_(low_pass_only) {
  PARTHENON_REQUIRE_THROWS(
      std::isfinite(checkpoint_interval_) && checkpoint_interval_ >= 0 &&
          std::isfinite(progress_interval_) && progress_interval_ >= 0,
      "Progress and checkpoint intervals must be finite and non-negative");
  pattern_ = output;
  output_ = pattern_;
  if (!low_pass_only_) {
    const std::regex marker("%([0-9]*)T");
    std::string name = pattern_.filename().string();
    if (!std::regex_search(name, marker)) {
      const auto pos = name.ends_with(".bp") ? name.size() - 3 : name.size();
      name.insert(pos, ".%05T");
    }
    if (!name.ends_with(".bp")) name += ".bp";
    pattern_ = pattern_.parent_path() / name;
    std::smatch match;
    std::regex_search(name, match, marker);
    std::ostringstream number;
    if (!match[1].str().empty())
      number << std::setfill('0') << std::setw(std::stoi(match[1]));
    number << iteration;
    output_ = pattern_.parent_path() /
              name.replace(match.position(), match.length(), number.str());
  }
  checkpoint_ = output_.string() + ".checkpoint";
  staging_ = output_.string() + ".pending";
  replace_output_ = !resume_;
  std::string saved, completed;
  try {
    OnRoot([&] {
      if (low_pass_only_ && output_.extension() != ".bp")
        throw std::runtime_error("analysis/low_pass/file must end with .bp");
      if (output_.has_parent_path()) fs::create_directories(output_.parent_path());
      const auto lockfile = output_.string() + ".lock";
      lock_ = open(lockfile.c_str(), O_CREAT | O_RDWR, 0666);
      if (lock_ < 0 || flock(lock_, LOCK_EX | LOCK_NB) != 0)
        throw std::system_error(errno, std::generic_category(), "Locking " + lockfile);
      if (!source.empty() && fs::exists(output_) && fs::equivalent(source, output_))
        throw std::runtime_error("Energy-transfer output must differ from its input BP5");
      signature_ = Signature(input, source, low_pass_only_);
      if (low_pass_only_) {
        if (resume_ && fs::exists(output_)) {
          bool matches = false;
          try {
            matches = MatchesLowPass(output_, signature_);
          } catch (const std::exception &exception) {
            throw std::runtime_error(
                "Cannot read low-pass output " + output_.string() +
                ". Set analysis/output/resume=false to replace it. " + exception.what());
          }
          if (!matches)
            throw std::runtime_error(
                "Existing low-pass output " + output_.string() +
                " does not match this restriction. Choose another "
                "analysis/low_pass/file or set analysis/output/resume=false "
                "to replace it.");
          completed = "yes";
        }
        return;
      }
      if (resume_ && fs::exists(checkpoint_)) {
        std::ifstream in(checkpoint_, std::ios::binary);
        in.exceptions(std::ios::badbit);
        if (!in)
          throw std::runtime_error("Cannot open checkpoint " + checkpoint_.string());
        saved.assign(std::istreambuf_iterator<char>(in), {});
        CheckpointReader reader(saved);
        if (reader.Size() != checkpoint_version || reader.String() != signature_)
          throw std::runtime_error(
              "Checkpoint " + checkpoint_.string() +
              " does not match this analysis. Choose another analysis/output/file "
              "or set analysis/output/resume=false to start over.");
        replace_output_ = reader.Size() != 0;
      } else if (!resume_) {
        fs::remove(checkpoint_);
      }

      if (resume_ && fs::exists(output_) && !replace_output_) {
        openPMD::Series series(output_.string(), openPMD::Access::READ_ONLY);
        auto it = series.iterations[iteration];
        if (!it.containsAttribute(signature_attribute) ||
            it.getAttribute(signature_attribute).get<std::string>() != signature_) {
          throw std::runtime_error(
              "Existing output " + output_.string() +
              " does not match this analysis. Choose another analysis/output/file "
              "or set analysis/output/resume=false to replace it.");
        }
        series.close();
        completed = "yes";
        saved.clear();
        fs::remove(checkpoint_);
      }
    });
    Broadcast(completed);
    complete_ = !completed.empty();
    if (low_pass_only_)
      Broadcast(signature_);
    else
      Broadcast(saved);
    if (!saved.empty()) {
      CheckpointReader reader(saved);
      reader.Size();
      reader.String();
      reader.Size();
      const auto count = reader.Size();
      for (std::uint64_t i = 0; i < count; ++i) {
        auto &values = restored_[reader.String()];
        const auto fields = reader.Size();
        for (std::uint64_t f = 0; f < fields; ++f) {
          auto name = reader.String();
          values.emplace(std::move(name), reader.Array());
        }
      }
      if (!reader.Empty()) CheckpointReader::Invalid();
      Report("Restored " + std::to_string(restored_.size()) +
                 " completed work units from " + checkpoint_.string(),
             true);
    }
    if (complete_) Report("Analysis already complete in " + output_.string(), true);
  } catch (...) {
    if (lock_ >= 0) close(lock_);
    throw;
  }
}

AnalysisCheckpoint::~AnalysisCheckpoint() {
  if (lock_ >= 0) close(lock_);
}

const AnalysisCheckpoint::Values *
AnalysisCheckpoint::FindRestored(const std::string &unit) const {
  const auto it = restored_.find(unit);
  return it == restored_.end() ? nullptr : &it->second;
}

void AnalysisCheckpoint::Save(const std::string &unit, Values values) {
  if (checkpoint_interval_ == 0) return;
  OnRoot([&] {
    if (restored_.contains(unit) || !pending_.try_emplace(unit, std::move(values)).second)
      throw std::runtime_error("Duplicate energy-transfer work unit " + unit);
    dirty_ = true;
    if (std::chrono::duration<double>(Clock::now() - last_checkpoint_).count() >=
        checkpoint_interval_)
      FlushOnRoot();
  });
}

void AnalysisCheckpoint::FlushOnRoot() try {
  if (!dirty_) return;
  PARTHENON_INSTRUMENT
  const auto next = checkpoint_.string() + ".tmp";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(next, std::ios::binary | std::ios::trunc);
  WriteSize(out, checkpoint_version);
  WriteString(out, signature_);
  WriteSize(out, replace_output_);
  const auto count = restored_.size() + pending_.size();
  WriteSize(out, count);
  for (const auto *units : {&restored_, &pending_}) {
    for (const auto &[key, values] : *units) {
      WriteString(out, key);
      WriteSize(out, values.size());
      for (const auto &[name, array] : values) {
        WriteString(out, name);
        WriteSize(out, array.size());
        out.write(reinterpret_cast<const char *>(array.data()),
                  array.size() * sizeof(double));
      }
    }
  }
  out.close();
  SyncFile(next);
  fs::rename(next, checkpoint_);
  dirty_ = false;
  last_checkpoint_ = Clock::now();
  Report("Checkpoint saved " + std::to_string(count) + " work units to " +
             checkpoint_.string(),
         true);
} catch (const std::exception &exception) {
  throw std::runtime_error("Cannot write energy-transfer checkpoint " +
                           checkpoint_.string() + ": " + exception.what());
}

void AnalysisCheckpoint::Report(const std::string &message, bool phase) {
  if (!root_) return;
  const auto now = Clock::now();
  if (!phase &&
      (progress_interval_ == 0 ||
       std::chrono::duration<double>(now - last_report_).count() < progress_interval_))
    return;
  std::cout << "[energy-transfer +"
            << std::chrono::duration_cast<std::chrono::seconds>(now - start_).count()
            << "s] " << message << std::endl;
  last_report_ = now;
}

void AnalysisCheckpoint::Publish(
    const std::function<void(const std::string &, const std::string &)> &write) {
  PARTHENON_INSTRUMENT
  OnRoot([&] {
    FlushOnRoot();
    Report("Writing BP5 output " + output_.string(), true);
    fs::remove_all(staging_);
    fs::create_directory(staging_);
    write((staging_ / pattern_.filename()).string(), signature_);
    if (replace_output_) fs::remove_all(output_);
    fs::rename(staging_ / output_.filename(), output_);
    fs::remove(staging_);
    fs::remove(checkpoint_);
    Report("Completed " + output_.string(), true);
  });
}

void AnalysisCheckpoint::PublishLowPass(
    const std::function<void(const std::string &, const std::string &)> &write) {
  OnRoot([&] {
    Report("Writing low-pass input " + output_.string(), true);
    fs::remove_all(staging_);
    fs::create_directory(staging_);
  });
  write((staging_ / output_.filename()).string(), signature_);
#ifdef MPI_PARALLEL
  PARTHENON_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
#endif
  OnRoot([&] {
    if (replace_output_) fs::remove_all(output_);
    fs::rename(staging_ / output_.filename(), output_);
    fs::remove(staging_);
    fs::remove(checkpoint_);
    Report("Completed " + output_.string(), true);
  });
}

} // namespace energy_transfer
