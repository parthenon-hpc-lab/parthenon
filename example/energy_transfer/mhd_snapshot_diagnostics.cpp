// This file was made in part with generative AI.

#include "mhd_snapshot_diagnostics.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <type_traits>

#include "analysis_options.hpp"
#include "mhd_local_spectra.hpp"
#include "parameter_input.hpp"
#include "utils/instrument.hpp"

namespace energy_transfer {
namespace {

constexpr auto prefix = "mhd_theory_";
using Values = AnalysisCheckpoint::Values;
using Shape = std::vector<std::uint64_t>;
using Vec = Kokkos::Array<double, 3>;
using Mask = Kokkos::View<unsigned char **, Kokkos::LayoutRight>;

std::vector<double> PositiveList(const std::string &text) {
  std::vector<double> result;
  std::istringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    std::size_t parsed = 0;
    const auto value = std::stod(token, &parsed);
    PARTHENON_REQUIRE_THROWS(parsed == token.size() && std::isfinite(value) && value > 0,
                             "MHD theory scales must be positive finite values");
    result.push_back(value);
  }
  std::sort(result.begin(), result.end());
  PARTHENON_REQUIRE_THROWS(std::adjacent_find(result.begin(), result.end()) ==
                               result.end(),
                           "MHD theory scales must be unique");
  return result;
}

KOKKOS_INLINE_FUNCTION Vec Read(const Field &field, std::size_t i, std::size_t n) {
  return {field(i), field(i + n), field(i + 2 * n)};
}
KOKKOS_INLINE_FUNCTION double Dot(const Vec &a, const Vec &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
KOKKOS_INLINE_FUNCTION Vec Cross(const Vec &a, const Vec &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
KOKKOS_INLINE_FUNCTION Vec Scale(const Vec &a, double factor) {
  return {factor * a[0], factor * a[1], factor * a[2]};
}
KOKKOS_INLINE_FUNCTION Vec Add(const Vec &a, const Vec &b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
KOKKOS_INLINE_FUNCTION double Norm(const Vec &a) { return Kokkos::sqrt(Dot(a, a)); }
KOKKOS_INLINE_FUNCTION Vec Perpendicular(const Vec &a, const Vec &unit) {
  return Add(a, Scale(unit, -Dot(a, unit)));
}

// Each row holds a small set of additive moments. Sharding limits contention
// from counts and other moments accumulated by every cell.
class Hist {
 public:
  static constexpr int shards = 32;
  Hist(const std::string &name, int rows, int columns)
      : values(name, rows, shards, columns) {}
  KOKKOS_INLINE_FUNCTION void Add(int row, std::size_t i, int col, double value) const {
    Kokkos::atomic_add(&values(row, (i / 32) % shards, col), value);
  }
  std::vector<double> Reduce(bool global = true) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
    const auto columns = host.extent(2);
    std::vector<double> reduced(host.extent(0) * columns);
    for (std::size_t row = 0; row < host.extent(0); ++row)
      for (int shard = 0; shard < shards; ++shard)
        for (std::size_t col = 0; col < columns; ++col)
          reduced[row * columns + col] += host(row, shard, col);
    if (global) Sum(reduced.data(), reduced.size());
    return reduced;
  }

 private:
  Kokkos::View<double ***, Kokkos::LayoutRight> values;
};

struct LogBins {
  int count;
  double low, high, floor;
  explicit LogBins(const SnapshotOptions &o)
      : count(o.bins), low(o.log_min), high(o.log_max), floor(o.field_floor) {}
  // Finite regular bins, followed by underflow, overflow, weak field, invalid rho.
  KOKKOS_INLINE_FUNCTION int Finite(double x) const {
    if (x <= 0) return count;
    const double log = Kokkos::log10(x);
    if (log < low) return count;
    if (log >= high || !Kokkos::isfinite(log)) return count + 1;
    return Kokkos::min(count - 1, int((log - low) * count / (high - low)));
  }
  KOKKOS_INLINE_FUNCTION int Mach(double u, double b, double rho) const {
    if (!(rho > 0) || !Kokkos::isfinite(rho)) return count + 3;
    if (!(b > floor)) return count + 2;
    return Finite(u * Kokkos::sqrt(rho) / b);
  }
};

using Quantity = SnapshotQuantity;
constexpr std::array quantity_names{
    "rho",          "pressure",       "speed",           "sound_speed",
    "sonic_mach",   "kinetic_energy", "internal_energy", "magnetic_strength",
    "alfven_speed", "alfven_mach",    "plasma_beta",     "magnetic_energy"};

std::vector<std::pair<Quantity, Quantity>> JointPairs(std::string text, bool hydro) {
  text.erase(std::remove_if(text.begin(), text.end(),
                            [](unsigned char c) { return std::isspace(c); }),
             text.end());
  std::vector<std::pair<Quantity, Quantity>> pairs;
  const auto end =
      hydro ? quantity_names.begin() + static_cast<int>(Quantity::magnetic_strength)
            : quantity_names.end();
  if (text == "all") {
    for (auto first = quantity_names.begin(); first != end; ++first)
      for (auto second = first + 1; second != end; ++second)
        pairs.emplace_back(static_cast<Quantity>(first - quantity_names.begin()),
                           static_cast<Quantity>(second - quantity_names.begin()));
    return pairs;
  }
  if (text.empty()) return pairs;
  const auto quantity = [&](const std::string &name) {
    const auto found = std::find(quantity_names.begin(), end, name);
    PARTHENON_REQUIRE_THROWS(found != end,
                             "Unknown or unavailable joint histogram quantity: " + name);
    return static_cast<Quantity>(found - quantity_names.begin());
  };
  PARTHENON_REQUIRE_THROWS(text.back() != ',',
                           "Expected a joint histogram pair after ','");
  std::istringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    const auto split = token.find(':');
    PARTHENON_REQUIRE_THROWS(split != std::string::npos,
                             "Expected first:second in mhd_theory_joint_pairs: " + token);
    const auto pair = std::make_pair(quantity(token.substr(0, split)),
                                     quantity(token.substr(split + 1)));
    PARTHENON_REQUIRE_THROWS(pair.first != pair.second &&
                                 std::find(pairs.begin(), pairs.end(), pair) ==
                                     pairs.end(),
                             "Joint histogram pairs must be distinct: " + token);
    pairs.push_back(pair);
  }
  return pairs;
}

KOKKOS_INLINE_FUNCTION int JointBin(Quantity field, const LogBins &bins, double rho,
                                    double p, double u2, double b2, double gamma) {
  double value = 0;
  switch (field) {
  case Quantity::rho:
    value = rho;
    break;
  case Quantity::pressure:
    value = p;
    break;
  case Quantity::speed:
    value = Kokkos::sqrt(u2);
    break;
  case Quantity::sound_speed:
    value = Kokkos::sqrt(gamma * p / rho);
    break;
  case Quantity::sonic_mach:
    value = Kokkos::sqrt(u2 * rho / (gamma * p));
    break;
  case Quantity::kinetic_energy:
    value = 0.5 * rho * u2;
    break;
  case Quantity::internal_energy:
    value = p / (gamma - 1);
    break;
  case Quantity::magnetic_strength:
    value = Kokkos::sqrt(b2);
    break;
  case Quantity::alfven_speed:
    value = Kokkos::sqrt(b2 / rho);
    break;
  case Quantity::magnetic_energy:
    value = 0.5 * b2;
    break;
  case Quantity::alfven_mach:
  case Quantity::plasma_beta:
    if (!Kokkos::isfinite(b2)) return bins.count + 3;
    if (b2 <= bins.floor * bins.floor) return bins.count + 2;
    value = field == Quantity::alfven_mach ? Kokkos::sqrt(u2 * rho / b2) : 2 * p / b2;
    break;
  }
  return Kokkos::isfinite(value) ? bins.Finite(value) : bins.count + 3;
}

Values JointHistogram(const SpectralOperators &ops, const SnapshotFields &fields,
                      const SnapshotOptions &options, Quantity first, Quantity second,
                      double gamma) {
  const LogBins bins(options);
  const int width = bins.count + 4;
  const auto n = ops.nr;
  const auto rho = fields.rho, p = fields.pressure, u = fields.velocity,
             b = fields.magnetic;
  Hist hist("Snapshot joint histogram", width * width, 2);
  Kokkos::parallel_for(
      "Bin joint cell quantities", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
        const auto velocity = Read(u, i, n);
        const auto magnetic = b.extent(0) ? Read(b, i, n) : Vec{};
        const auto u2 = Dot(velocity, velocity), b2 = Dot(magnetic, magnetic);
        const auto x = JointBin(first, bins, rho(i), p(i), u2, b2, gamma);
        const auto y = JointBin(second, bins, rho(i), p(i), u2, b2, gamma);
        const auto row = x * width + y;
        hist.Add(row, i, 0, 1.);
        hist.Add(row, i, 1, rho(i));
      });
  return {{"histogram", hist.Reduce()}};
}

template <typename T, std::size_t NC>
std::vector<T> SelectColumns(const std::vector<T> &values, std::size_t width,
                             const std::array<int, NC> &columns) {
  std::vector<T> result;
  result.reserve(values.size() / width * NC);
  for (std::size_t row = 0; row < values.size(); row += width)
    for (const int column : columns)
      result.push_back(values[row + column]);
  return result;
}

void Put(MhdDiagnostics &out, const std::string &name, Shape shape,
         const std::vector<double> &values) {
  out.datasets.insert_or_assign(prefix + name, MhdDataset{std::move(shape), values});
}

void PutSlice(MhdDiagnostics &out, const std::string &name, std::size_t slices,
              std::size_t slice, Shape shape, const std::vector<double> &values) {
  shape.insert(shape.begin(), slices);
  const auto size = std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                                    std::multiplies<std::size_t>());
  PARTHENON_REQUIRE_THROWS(size == slices * values.size(), "Invalid MHD theory slice");
  auto [it, inserted] =
      out.datasets.try_emplace(prefix + name, MhdDataset{std::move(shape), {}});
  if (inserted) it->second.values.resize(size);
  std::copy(values.begin(), values.end(),
            it->second.values.begin() + slice * values.size());
}

template <class Compute>
Values Work(AnalysisCheckpoint &checkpoint, const std::string &key,
            const std::string &phase, Compute compute) {
  if (const auto *saved = checkpoint.FindRestored(key)) return *saved;
  checkpoint.Report(phase, true);
  PARTHENON_INSTRUMENT_REGION(key)
  auto values = compute();
  checkpoint.Save(key, values);
  return values;
}

// Filter one component at a time in shared scratch. The real-space kernel for
// the heat filter is the exponential of the periodic discrete Laplacian.
enum class Kernel { sharp, heat };
void Filter(const SpectralOperators &ops, const FourierField &source, const Field &dest,
            double upper, Kernel kernel, double lower = 0) {
  const auto grid = ops.geometry;
  const auto nf = ops.nf, nr = ops.nr;
  const auto work = ops.inverse;
  for (std::size_t c = 0; c < dest.extent(0) / nr; ++c) {
    Kokkos::parallel_for(
        "MHD theory filter", Policy(0, nf), KOKKOS_LAMBDA(std::size_t i) {
          const auto k = grid.Mode(i);
          const auto radius = grid.Radius(i);
          double weight = radius >= lower && radius < upper ? 1. : 0.;
          if (kernel == Kernel::heat) {
            double lap = 0;
            const int nx = grid.grid.nx1;
            for (int d = 0; d < 3; ++d) {
              const auto s = nx * Kokkos::sin(M_PI * k[d] / nx) / (M_PI * upper);
              lap += s * s;
            }
            weight = Kokkos::exp(-0.5 * lap);
          }
          work(i) = source(i + c * nf) * Real(weight);
        });
    ops.Backward(work.data(), dest.data() + c * nr);
  }
}

struct BandFields {
  BandFields(const SpectralOperators &ops)
      : velocity("MHD octave velocity", 3 * ops.nr),
        guide("MHD low-pass vector field", 3 * ops.nr),
        density("MHD low-pass density", ops.nr) {}
  void SetBand(const SpectralOperators &ops, const SnapshotFields &f, double k) {
    Filter(ops, f.velocity_ft, velocity, 2 * k, Kernel::sharp, k);
  }
  void SetGuide(const SpectralOperators &ops, const SnapshotFields &f, double cutoff,
                Kernel kernel = Kernel::sharp) {
    Filter(ops, f.magnetic_ft, guide, cutoff, kernel);
    Filter(ops, f.density_ft, density, cutoff, Kernel::heat);
  }
  Field velocity, guide, density;
};

void MakeMach(const SpectralOperators &ops, const SnapshotFields &fields,
              BandFields &band, const LogBins bins, double scale, const Mask &mask) {
  const auto n = ops.nr;
  band.SetBand(ops, fields, scale);
  for (int c = 0; c < 2; ++c) {
    band.SetGuide(ops, fields, scale / (1 + c));
    const auto u = band.velocity, b = band.guide, rho = band.density;
    Kokkos::parallel_for(
        "MHD local Mach classes", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
          mask(c, i) = bins.Mach(Norm(Read(u, i, n)), Norm(Read(b, i, n)), rho(i));
        });
  }
}

const std::vector<std::string> state_moments{"weight",
                                             "rho",
                                             "rho_squared",
                                             "u_x",
                                             "u_y",
                                             "u_z",
                                             "u_squared",
                                             "B_x",
                                             "B_y",
                                             "B_z",
                                             "B_squared",
                                             "sound_speed",
                                             "sound_speed_squared",
                                             "alfven_speed",
                                             "alfven_speed_squared",
                                             "sonic_mach",
                                             "sonic_mach_squared",
                                             "alfven_mach",
                                             "alfven_mach_squared",
                                             "plasma_beta",
                                             "valid_magnetic_weight",
                                             "kinetic_energy",
                                             "magnetic_energy",
                                             "internal_energy",
                                             "forcing_power"};
constexpr int internal_energy_moment = 23;
constexpr std::array hydro_state_columns{0, 1, 2, 3, 4, 5, 6, 11, 12, 15, 16, 21, 23, 24};

struct GlobalMoments {
  using value_type = double[];
  std::size_t n, value_count;
  Field density, velocity, magnetic, pressure, acceleration;
  double gamma, field_floor;

  KOKKOS_INLINE_FUNCTION void init(double *sum) const {
    for (std::size_t i = 0; i < value_count; ++i)
      sum[i] = 0;
  }
  KOKKOS_INLINE_FUNCTION void join(double *dst, const double *src) const {
    for (std::size_t i = 0; i < value_count; ++i)
      dst[i] += src[i];
  }
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double *sum) const {
    const auto u = Read(velocity, i, n);
    const auto B = magnetic.extent(0) ? Read(magnetic, i, n) : Vec{};
    const double rho = density(i), p = pressure(i);
    const auto u2 = Dot(u, u), b2 = Dot(B, B);
    const auto cs2 = gamma * p / rho, va2 = b2 / rho;
    const auto ms2 = u2 / cs2;
    const bool magnetic_valid = b2 > field_floor * field_floor;
    const auto ma2 = magnetic_valid ? u2 / va2 : 0.;
    const auto force =
        acceleration.extent(0) ? rho * Dot(u, Read(acceleration, i, n)) : 0.;
    const double samples[]{1,
                           rho,
                           rho * rho,
                           u[0],
                           u[1],
                           u[2],
                           u2,
                           B[0],
                           B[1],
                           B[2],
                           b2,
                           Kokkos::sqrt(cs2),
                           cs2,
                           Kokkos::sqrt(va2),
                           va2,
                           Kokkos::sqrt(ms2),
                           ms2,
                           Kokkos::sqrt(ma2),
                           ma2,
                           magnetic_valid ? (2 * p / b2) : 0.,
                           double(magnetic_valid),
                           0.5 * rho * u2,
                           0.5 * b2,
                           p / (gamma - 1),
                           force};
    constexpr auto count = sizeof(samples) / sizeof(*samples);
    for (std::size_t j = 0; j < count; ++j) {
      sum[j] += samples[j];
      sum[count + j] += rho * samples[j];
    }
  }
};

Values Global(const SpectralOperators &ops, const SnapshotFields &fields,
              const SnapshotOptions &options, double gamma) {
  const auto n = ops.nr;
  const auto cols = state_moments.size();
  std::vector<double> result(2 * cols);
  GlobalMoments moments{n,
                        result.size(),
                        fields.rho,
                        fields.velocity,
                        fields.magnetic,
                        fields.pressure,
                        fields.acceleration,
                        gamma,
                        options.field_floor};
  const Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
      result.data(), result.size());
  Kokkos::parallel_reduce("MHD volume and mass moments", Policy(0, n), moments, host);
  Sum(result.data(), result.size());
  return {{"state_moments", std::move(result)}};
}

const std::vector<std::string> octave_power{"kinetic_energy", "magnetic_energy",
                                            "velocity_power", "magnetic_energy_below_k",
                                            "magnetic_energy_below_k_over_2"};
constexpr std::array hydro_octave_columns{0, 2};
const std::vector<std::string> mach_moments{
    "count",    "density_sum",      "velocity_squared_sum", "alfven_speed_squared_sum",
    "mach_sum", "mach_squared_sum", "sub_alfvenic_count",   "sub_alfvenic_density_sum"};

Values Octave(const SpectralOperators &ops, const SnapshotFields &fields,
              const SnapshotOptions &options, double k) {
  const auto grid = ops.geometry;
  const auto nf = ops.nf, n = ops.nr;
  const auto W = fields.weighted_ft, B = fields.magnetic_ft, U = fields.velocity_ft;
  std::vector<double> energy(5);
  Kokkos::parallel_reduce(
      "MHD octave Fourier powers", Policy(0, nf),
      KOKKOS_LAMBDA(std::size_t i, double &eu, double &eb, double &u, double &low,
                    double &far) {
        const auto radius = grid.Radius(i);
        if (radius >= 2 * k) return;
        const double weight = grid.Multiplicity(i);
        for (int j = 0; j < 3; ++j) {
          const auto b = B.extent(0) ? 0.5 * weight * Kokkos::norm(B(i + j * nf)) : 0.;
          if (radius < k) {
            low += b;
            if (radius < k / 2) far += b;
          } else {
            eu += 0.5 * weight * Kokkos::norm(W(i + j * nf));
            eb += b;
            u += weight * Kokkos::norm(U(i + j * nf));
          }
        }
      },
      energy[0], energy[1], energy[2], energy[3], energy[4]);
  Sum(energy.data(), energy.size());
  if (!B.extent(0)) return {{"octave_power", std::move(energy)}};
  const LogBins bins(options);
  const auto nm = bins.count + 4, ns = bins.count + 2;
  BandFields band(ops);
  band.SetBand(ops, fields, k);
  Hist mach("MHD octave Mach histogram", 2 * nm, mach_moments.size());
  Hist joint("MHD joint speed histogram", 2 * ns * ns, 2);
  for (int c = 0; c < 2; ++c) {
    band.SetGuide(ops, fields, k / (1 + c));
    const auto u = band.velocity, b = band.guide, r = band.density;
    Kokkos::parallel_for(
        "MHD octave local Mach moments", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
          const auto speed = Norm(Read(u, i, n)), field = Norm(Read(b, i, n));
          const double rho = r(i);
          const auto id = bins.Mach(speed, field, rho);
          const auto row = c * nm + id;
          mach.Add(row, i, 0, 1);
          mach.Add(row, i, 2, speed * speed);
          if (id == bins.count + 3) return;
          const auto va = field / Kokkos::sqrt(rho);
          const auto cell = (c * ns + bins.Finite(speed)) * ns + bins.Finite(va);
          joint.Add(cell, i, 0, 1);
          joint.Add(cell, i, 1, rho);
          mach.Add(row, i, 1, rho);
          mach.Add(row, i, 3, va * va);
          if (id == bins.count + 2) return;
          const auto ma = speed / va;
          if (!Kokkos::isfinite(ma) || !Kokkos::isfinite(ma * ma)) return;
          mach.Add(row, i, 4, ma);
          mach.Add(row, i, 5, ma * ma);
          mach.Add(row, i, 6, ma < 1 ? 1 : 0);
          mach.Add(row, i, 7, ma < 1 ? rho : 0);
        });
  }
  return {{"octave_power", std::move(energy)},
          {"octave_mach", mach.Reduce()},
          {"octave_speed_joint", joint.Reduce()}};
}

const std::vector<std::string> work_moments{"count",         "density_sum",
                                            "signed_work",   "positive_work",
                                            "negative_work", "work_squared"};
const std::string work_prefix = "theory_work/";

const std::vector<std::string> spectrum_moments{"mode_count",
                                                "mode_radius_sum",
                                                "velocity_power",
                                                "weighted_kinetic_energy",
                                                "magnetic_energy",
                                                "z0_plus_energy",
                                                "z0_minus_energy",
                                                "z0_residual_energy",
                                                "z0_cross_helicity",
                                                "acceleration_power",
                                                "current_helicity",
                                                "magnetic_energy_over_physical_k",
                                                "velocity_solenoidal_power",
                                                "velocity_compressive_power",
                                                "weighted_solenoidal_energy",
                                                "weighted_compressive_energy",
                                                "density_power",
                                                "density_dilatation",
                                                "vorticity_power",
                                                "velocity_gradient_power",
                                                "kinetic_helicity",
                                                "velocity_power_over_physical_k",
                                                "current_power"};
constexpr std::array hydro_spectrum_columns{0,  1,  2,  3,  9,  12, 13, 14,
                                            15, 16, 17, 18, 19, 20, 21};
constexpr int gradient_moment = 19, velocity_length_moment = 21, current_moment = 22;
const std::vector<std::string> wave_moments{"mode_count", "alfven_power", "slow_power",
                                            "fast_power"};

// Speeds of the uniform state that defines the linear MHD modes.
struct WaveSpeeds {
  double sound_squared, alfven_squared;
};

Values Spectra(const SpectralOperators &ops, const SnapshotFields &f, double rho0,
               Vec guide, int frame_bins, double frame_width, bool wave_modes,
               WaveSpeeds speeds) {
  const auto grid = ops.geometry;
  const auto n = ops.nf;
  const auto ft_u = f.velocity_ft, ft_b = f.magnetic_ft, ft_w = f.weighted_ft;
  const auto ft_a = f.force_ft, ft_rho = f.density_ft;
  const auto inverse_root_rho = 1 / std::sqrt(rho0);
  const double wave_scale = ops.scale, scale2 = wave_scale * wave_scale;
  const auto rows = int(std::ceil(std::sqrt(3.) * (grid.grid.nx1 / 2))) + 1;
  Hist hist("MHD theory spectra", rows, spectrum_moments.size());
  Hist frame("MHD mean-field frame spectra", std::max(1, frame_bins * frame_bins),
             spectrum_moments.size());
  Hist waves("MHD linear mode spectra", wave_modes ? frame_bins * frame_bins : 1,
             wave_moments.size());
  Kokkos::parallel_for(
      "MHD reference-density Elsasser spectra", Policy(0, n),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto radius = grid.Radius(i);
        const auto bin = int(radius);
        const auto weight = grid.Multiplicity(i);
        const auto k = grid.DerivativeMode(i);
        double uu = 0, bb = 0, ww = 0, ub = 0, aa = 0, current = 0, helicity = 0, k2 = 0;
        Kokkos::complex<double> ku{}, kw{}, kb{};
        for (int d = 0; d < 3; ++d) {
          const int j = (d + 1) % 3, l = (d + 2) % 3;
          const auto u = ft_u(i + d * n);
          uu += Kokkos::norm(u);
          ww += Kokkos::norm(ft_w(i + d * n));
          k2 += double(k[d]) * k[d];
          ku += double(k[d]) * Kokkos::complex<double>(u);
          // Re(conj(u) . (i k x u))
          const auto cross = double(k[j]) * Kokkos::complex<double>(ft_u(i + l * n)) -
                             double(k[l]) * Kokkos::complex<double>(ft_u(i + j * n));
          helicity += wave_scale * (u.imag() * cross.real() - u.real() * cross.imag());
          kw += double(k[d]) * Kokkos::complex<double>(ft_w(i + d * n));
          if (ft_b.extent(0)) {
            const auto b = ft_b(i + d * n);
            const auto curl = Complex(0, wave_scale) * (Real(k[j]) * ft_b(i + l * n) -
                                                        Real(k[l]) * ft_b(i + j * n));
            bb += Kokkos::norm(b);
            kb += double(k[d]) * Kokkos::complex<double>(b);
            ub += double(u.real()) * b.real() + double(u.imag()) * b.imag();
            current += double(b.real()) * curl.real() + double(b.imag()) * curl.imag();
          }
          if (ft_a.extent(0)) aa += Kokkos::norm(ft_a(i + d * n));
        }
        const auto b0b0 = bb * inverse_root_rho * inverse_root_rho;
        const auto ub0 = ub * inverse_root_rho;
        // Modes without a direction (mean and pure Nyquist) are divergence-free.
        const auto uu_comp = k2 > 0 ? Kokkos::norm(ku) / k2 : 0.;
        const auto ww_comp = k2 > 0 ? Kokkos::norm(kw) / k2 : 0.;
        // Real part of conj(rho) * (i k.u)
        const auto density = Kokkos::complex<double>(ft_rho(i));
        const auto dilatation =
            wave_scale * (density.imag() * ku.real() - density.real() * ku.imag());
        const double values[]{1,
                              radius,
                              uu,
                              0.5 * ww,
                              0.5 * bb,
                              0.25 * (uu + b0b0 + 2 * ub0),
                              0.25 * (uu + b0b0 - 2 * ub0),
                              0.5 * (uu - b0b0),
                              ub0,
                              aa,
                              current,
                              radius > 0 ? 0.5 * bb / (wave_scale * radius) : 0.,
                              uu - uu_comp,
                              uu_comp,
                              0.5 * (ww - ww_comp),
                              0.5 * ww_comp,
                              Kokkos::norm(density),
                              dilatation,
                              scale2 * Kokkos::max(0., k2 * uu - Kokkos::norm(ku)),
                              scale2 * k2 * uu,
                              helicity,
                              radius > 0 ? uu / (wave_scale * radius) : 0.,
                              scale2 * Kokkos::max(0., k2 * bb - Kokkos::norm(kb))};
        for (int j = 0; j < int(sizeof(values) / sizeof(*values)); ++j)
          hist.Add(bin, i, j, weight * values[j]);
        if (frame_bins > 0) {
          const auto mode = grid.Mode(i);
          const Vec wave{double(mode[0]), double(mode[1]), double(mode[2])};
          const auto bpar =
              ModeBin(Kokkos::abs(Dot(guide, wave)), radius, frame_width, frame_bins);
          const auto bperp =
              ModeBin(Norm(Cross(guide, wave)), radius, frame_width, frame_bins);
          for (int j = 0; j < int(sizeof(values) / sizeof(*values)); ++j)
            frame.Add(bpar * frame_bins + bperp, i, j, weight * values[j]);
          if (wave_modes && k2 > 0) {
            // Project on the eigenvectors of the linear modes. Slow and fast modes
            // span the plane of k and the guide, in which the symmetric matrix m has
            // the squared frequencies as eigenvalues.
            const Vec dk{double(k[0]), double(k[1]), double(k[2])};
            const auto kpar = Dot(guide, dk);
            const auto across = Cross(guide, dk);
            const auto kperp = Norm(across);
            const auto normal = Kokkos::max(kperp, 1e-300);
            Kokkos::complex<double> parallel{}, perpendicular{};
            for (int d = 0; d < 3; ++d) {
              const auto u = Kokkos::complex<double>(ft_u(i + d * n));
              parallel += guide[d] * u;
              perpendicular += (dk[d] - kpar * guide[d]) / normal * u;
            }
            if (kperp <= 1e-10 * Kokkos::abs(kpar)) perpendicular = 0; // all Alfven
            const auto cs2 = speeds.sound_squared, va2 = speeds.alfven_squared;
            const auto m_parallel = cs2 * kpar * kpar;
            const auto m_perpendicular = cs2 * kperp * kperp + va2 * k2;
            const auto angle =
                0.5 * Kokkos::atan2(2 * cs2 * kpar * kperp, m_parallel - m_perpendicular);
            const auto c = Kokkos::cos(angle), s = Kokkos::sin(angle);
            const auto fast = Kokkos::norm(c * parallel + s * perpendicular);
            const auto slow = Kokkos::norm(c * perpendicular - s * parallel);
            const double modes[]{1, Kokkos::max(0., uu - fast - slow), slow, fast};
            for (int j = 0; j < 4; ++j)
              waves.Add(bpar * frame_bins + bperp, i, j, weight * modes[j]);
          }
        }
      });
  Values result{{"spectra", hist.Reduce()}};
  if (frame_bins > 0) result.emplace("mean_frame_spectra", frame.Reduce());
  if (wave_modes) result.emplace("wave_mode_spectra", waves.Reduce());
  return result;
}

const std::vector<std::string> geometry_moments{
    "count",           "direction_valid_count", "B_fourth",
    "stretch_squared", "B_cross_J_squared",     "B_dot_J_squared",
    "current_squared", "curvature_sum",         "curvature_squared"};
const std::vector<std::string> band_force_moments{"count",
                                                  "tension_squared",
                                                  "advection_squared",
                                                  "magnetic_pressure_squared",
                                                  "tension_dot_velocity",
                                                  "tension_times_speed",
                                                  "alignment_sum",
                                                  "alignment_valid_count"};
const std::vector<std::string> coarse_moments{
    "count", "valid_tensor_count", "vector_coherence_sum", "tensor_anisotropy_sum",
    "turbulent_emf_squared"};

const std::vector<std::string> propagation_moments{
    "guide_propagation_squared", "same_band_strain_squared", "velocity_sweeping_squared"};

class Geometry {
 public:
  Geometry(const SpectralOperators &ops, const SnapshotFields &fields, const LogBins bins,
           Values *output)
      : ops_(ops), fields_(fields), bins_(bins),
        stretching_("MHD stretching", 3 * ops.nr), current_("MHD current", 3 * ops.nr),
        uadv_("MHD advective acceleration", 3 * ops.nr),
        pacc_("MHD magnetic pressure acceleration", 3 * ops.nr),
        tension_ft_("MHD tension acceleration spectrum", 3 * ops.nf),
        advection_ft_("MHD advection acceleration spectrum", 3 * ops.nf),
        pressure_ft_("MHD magnetic pressure acceleration spectrum", 3 * ops.nf) {
    Initialize(ops, fields, bins, output);
  }

  void Initialize(const SpectralOperators &ops, const SnapshotFields &fields,
                  const LogBins bins, Values *output) {
    const auto n = ops.nr, nf = ops.nf;
    const auto B = fields.magnetic, U = fields.velocity, density = fields.rho;
    const auto T = stretching_, J = current_, A = uadv_, P = pacc_;
    const auto grid = ops.geometry;
    const auto factor = ops.scale;
    const auto ft = fields.magnetic_ft;
    auto curl = ops.inverse;
    for (int c = 0; c < 3; ++c) {
      ops.Advect(ft.data() + c * nf, {{{{B.data(), n}, T.data() + c * n}}}, 1);
      ops.Advect(fields.velocity_ft.data() + c * nf,
                 {{{{U.data(), n}, A.data() + c * n}}}, 1);
    }
    for (int d = 0; d < 3; ++d) {
      Kokkos::parallel_for(
          "MHD curl B", Policy(0, nf), KOKKOS_LAMBDA(std::size_t i) {
            const auto k = grid.DerivativeMode(i);
            const int j = (d + 1) % 3, l = (d + 2) % 3;
            curl(i) = Complex(0, factor) *
                      (Real(k[j]) * ft(i + l * nf) - Real(k[l]) * ft(i + j * nf));
          });
      ops.Backward(curl.data(), J.data() + d * n);
    }

    if (output) {
      const auto ns = bins.count + 2;
      Hist moments("MHD magnetic geometry", 1, geometry_moments.size());
      Hist joint("MHD curvature and field strength", ns * ns, 1);
      Kokkos::parallel_for(
          "MHD direction and curvature moments", Policy(0, n),
          KOKKOS_LAMBDA(std::size_t i) {
            const auto b = Read(B, i, n), t = Read(T, i, n), j = Read(J, i, n);
            const auto b2 = Dot(b, b);
            const auto bj = Dot(b, j);
            moments.Add(0, i, 0, 1);
            moments.Add(0, i, 2, b2 * b2);
            moments.Add(0, i, 3, Dot(t, t));
            const auto bxj = Cross(b, j);
            moments.Add(0, i, 4, Dot(bxj, bxj));
            moments.Add(0, i, 5, bj * bj);
            moments.Add(0, i, 6, Dot(j, j));
            if (!(b2 > bins.floor * bins.floor)) return;
            const auto kappa = Norm(Add(t, Scale(b, -Dot(t, b) / b2))) / b2;
            if (!Kokkos::isfinite(kappa) || !Kokkos::isfinite(kappa * kappa)) return;
            moments.Add(0, i, 1, 1);
            moments.Add(0, i, 7, kappa);
            moments.Add(0, i, 8, kappa * kappa);
            joint.Add(bins.Finite(Kokkos::sqrt(b2)) * ns + bins.Finite(kappa), i, 0, 1);
          });
      output->emplace("geometry_moments", moments.Reduce());
      output->emplace("curvature_joint", joint.Reduce());
    }
    const auto scalar = ops.scalar;
    Kokkos::parallel_for(
        "MHD magnetic pressure scalar", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
          const auto b = Read(B, i, n);
          scalar(i) = 0.5 * Dot(b, b);
        });
    ops.Gradient(scalar, P);
    Kokkos::parallel_for(
        "MHD accelerations per unit mass", Policy(0, 3 * n),
        KOKKOS_LAMBDA(std::size_t i) {
          T(i) /= density(i % n);
          P(i) /= -density(i % n);
        });
    ops.Forward(T.data(), tension_ft_.data(), 3);
    ops.Forward(A.data(), advection_ft_.data(), 3);
    ops.Forward(P.data(), pressure_ft_.data(), 3);
  }

  std::vector<double> BandForces(double k) const {
    const auto n = ops_.nr;
    // The full accelerations are stored as spectra after construction.
    const auto T = stretching_, A = uadv_, P = pacc_, U = current_;
    Filter(ops_, tension_ft_, T, 2 * k, Kernel::sharp, k);
    Filter(ops_, advection_ft_, A, 2 * k, Kernel::sharp, k);
    Filter(ops_, pressure_ft_, P, 2 * k, Kernel::sharp, k);
    Filter(ops_, fields_.velocity_ft, U, 2 * k, Kernel::sharp, k);
    Hist moments("MHD band acceleration moments", 1, band_force_moments.size());
    Kokkos::parallel_for(
        "MHD band acceleration and alignment", Policy(0, n),
        KOKKOS_LAMBDA(std::size_t i) {
          const auto t = Read(T, i, n), a = Read(A, i, n), p = Read(P, i, n);
          const auto u = Read(U, i, n);
          const auto t2 = Dot(t, t);
          const auto dot = Dot(t, u);
          const auto norm = Kokkos::sqrt(t2 * Dot(u, u));
          const double values[]{1,
                                t2,
                                Dot(a, a),
                                Dot(p, p),
                                dot,
                                norm,
                                norm > 0 ? dot / norm : 0.,
                                norm > 0 ? 1. : 0.};
          for (int j = 0; j < int(sizeof(values) / sizeof(*values)); ++j)
            moments.Add(0, i, j, values[j]);
        });
    return moments.Reduce();
  }

  std::vector<double> Coarse(double k) const {
    const auto n = ops_.nr, nf = ops_.nf;
    const auto U = fields_.velocity, B = fields_.magnetic;
    const auto uf = fields_.velocity_ft, bf = fields_.magnetic_ft;
    const auto ubar = current_, bbar = stretching_, emf = uadv_;
    const double cutoff = k;
    const auto temp = ops_.scalar;
    FourierField temp_ft("MHD coarse product spectrum", nf);
    // Tensor trace and squared Frobenius norm suffice to measure the
    // rotationally invariant anisotropy of its three eigenvalues.
    Field trace("MHD filtered magnetic power", n),
        frobenius("MHD filtered tensor norm", n);
    Filter(ops_, uf, ubar, cutoff, Kernel::heat);
    Filter(ops_, bf, bbar, cutoff, Kernel::heat);
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        Kokkos::parallel_for(
            "MHD magnetic stress product", Policy(0, n),
            KOKKOS_LAMBDA(std::size_t i) { temp(i) = B(i + a * n) * B(i + b * n); });
        ops_.Forward(temp.data(), temp_ft.data());
        Filter(ops_, temp_ft, temp, cutoff, Kernel::heat);
        Kokkos::parallel_for(
            "MHD magnetic stress invariants", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
              if (a == b) trace(i) += temp(i);
              frobenius(i) += (a == b ? 1 : 2) * temp(i) * temp(i);
            });
      }
      const auto ec = Kokkos::subview(
          emf, Kokkos::make_pair(std::size_t(a) * n, std::size_t(a + 1) * n));
      Kokkos::parallel_for(
          "MHD induction cross product", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
            temp(i) = Cross(Read(U, i, n), Read(B, i, n))[a];
          });
      ops_.Forward(temp.data(), temp_ft.data());
      // The tensor vector acts as a staging area for the filtered EMF components.
      Filter(ops_, temp_ft, temp, cutoff, Kernel::heat);
      Kokkos::deep_copy(ec, temp.KokkosView());
    }
    Hist moments("MHD coarse field coherence", 1, coarse_moments.size());
    Kokkos::parallel_for(
        "MHD vector coherence and coarse EMF", Policy(0, n),
        KOKKOS_LAMBDA(std::size_t i) {
          const auto b = Read(bbar, i, n), u = Read(ubar, i, n);
          const auto e = Add(Read(emf, i, n), Scale(Cross(u, b), -1));
          const auto tr = double(trace(i));
          moments.Add(0, i, 0, 1);
          moments.Add(0, i, 4, Dot(e, e));
          if (tr > 0) {
            moments.Add(0, i, 1, 1);
            moments.Add(0, i, 2, Dot(b, b) / tr);
            const auto normalized = double(frobenius(i)) / (tr * tr);
            moments.Add(0, i, 3, Kokkos::sqrt(Kokkos::max(0., (3 * normalized - 1) / 2)));
          }
        });
    return moments.Reduce();
  }

  // Coarse() leaves the heat-filtered guide and sweeping velocity in scratch.
  // Reuse each derivative across the three contractions for that polarity.
  Values Propagation(double k, double rho0) const {
    const auto n = ops_.nr, nf = ops_.nf;
    const auto bbar = stretching_, ubar = current_;
    const auto uband = uadv_, bband = pacc_;
    Filter(ops_, fields_.velocity_ft, uband, 2 * k, Kernel::sharp, k);
    Filter(ops_, fields_.magnetic_ft, bband, 2 * k, Kernel::sharp, k);
    Field products("MHD propagation, strain and sweeping scratch", 3 * n);
    const auto derivative = ops_.temporary;
    const auto spectrum = ops_.inverse;
    const auto U = fields_.velocity_ft, B = fields_.magnetic_ft;
    const auto grid = ops_.geometry;
    const auto scale = ops_.scale;
    const auto r0 = 1 / std::sqrt(rho0);
    std::vector<double> values(6);
    // Local rates of the vector dz, summed over its components.
    Field propagation("MHD squared guide propagation", n),
        strain("MHD squared nonlinear strain", n);
    const auto bins = bins_;
    const int ns = bins.count + 2;
    Hist ratio("MHD strain to propagation ratio", 2 * ns, 1);
    for (int s : {1, -1}) {
      double power[3]{};
      Kokkos::deep_copy(propagation, Real{});
      Kokkos::deep_copy(strain, Real{});
      for (int component = 0; component < 3; ++component) {
        Kokkos::deep_copy(products, Real{});
        for (int dir = 0; dir < 3; ++dir) {
          Kokkos::parallel_for(
              "MHD band Elsasser derivative", Policy(0, nf),
              KOKKOS_LAMBDA(std::size_t i) {
                const auto radius = grid.Radius(i);
                const auto idx = i + component * nf;
                const auto wave = grid.DerivativeMode(i)[dir];
                spectrum(i) =
                    radius >= k && radius < 2 * k
                        ? Complex(0, wave * scale) * (U(idx) + Real(s * r0) * B(idx))
                        : Complex{};
              });
          ops_.Backward(spectrum.data(), derivative.data());
          Kokkos::parallel_for(
              "MHD guide, strain and sweeping action", Policy(0, n),
              KOKKOS_LAMBDA(std::size_t i) {
                const auto d = derivative(i);
                const auto idx = i + dir * n;
                products(i) += bbar(idx) * r0 * d;
                products(i + n) += (uband(idx) - s * r0 * bband(idx)) * d;
                products(i + 2 * n) += ubar(idx) * d;
              });
        }
        double p = 0, q = 0, u = 0;
        Kokkos::parallel_reduce(
            "MHD propagation and nonlinear power", Policy(0, n),
            KOKKOS_LAMBDA(std::size_t i, double &p, double &q, double &u) {
              const auto a = Read(products, i, n);
              p += a[0] * a[0];
              q += a[1] * a[1];
              u += a[2] * a[2];
              propagation(i) += a[0] * a[0];
              strain(i) += a[1] * a[1];
            },
            p, q, u);
        power[0] += p;
        power[1] += q;
        power[2] += u;
      }
      std::copy_n(power, 3, values.begin() + (s == 1 ? 0 : 3));
      const int row = s == 1 ? 0 : ns;
      Kokkos::parallel_for(
          "MHD local interaction ratio", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
            const double linear = propagation(i), nonlinear = strain(i);
            // Without propagation the ratio diverges, without strain it vanishes.
            const auto bin = nonlinear > 0 ? bins.Finite(Kokkos::sqrt(nonlinear / linear))
                                           : bins.Finite(0.);
            ratio.Add(row + bin, i, 0, 1);
          });
    }
    Sum(values.data(), values.size());
    return {{"propagation", std::move(values)}, {"interaction_ratio", ratio.Reduce()}};
  }

 private:
  const SpectralOperators &ops_;
  const SnapshotFields fields_;
  const LogBins bins_;
  Field stretching_, current_, uadv_, pacc_;
  FourierField tension_ft_, advection_ft_, pressure_ft_;
};

constexpr int azimuth_bins = 4;
constexpr int angle_bins = 12;
const std::vector<std::string> pair_moments{"count",
                                            "valid_guide_count",
                                            "valid_perpendicular_axis_count",
                                            "weak_guide_count",
                                            "invalid_density_count",
                                            "guide_speed_sum",
                                            "parallel_length_sum",
                                            "perpendicular_length_sum",
                                            "delta_u_squared",
                                            "delta_b0_squared",
                                            "delta_zplus_squared",
                                            "delta_zminus_squared",
                                            "delta_zplus_fourth",
                                            "delta_zminus_fourth",
                                            "perpendicular_zplus_squared",
                                            "perpendicular_zminus_squared",
                                            "valid_ub_angle_count",
                                            "ub_cosine_sum",
                                            "ub_sine_sum",
                                            "ub_cross_sum",
                                            "ub_product_sum",
                                            "valid_zz_angle_count",
                                            "zz_cosine_sum",
                                            "zz_sine_sum",
                                            "zz_cross_sum",
                                            "zz_product_sum",
                                            "polarity_valid_count",
                                            "polarity_cosine_sum",
                                            "polarity_reversals",
                                            "polarity_P2_sum",
                                            "Yplus_x",
                                            "Yplus_y",
                                            "Yplus_z",
                                            "Yminus_x",
                                            "Yminus_y",
                                            "Yminus_z"};
const std::vector<std::string> pair_ratio_names{"velocity_MA", "magnetic_increment_MA"};

// Unit separation vectors: grid axes, then face and body diagonals. The diagonals
// add pairs along fields that are oblique to the grid.
std::vector<Vec> PairDirections(bool diagonals) {
  std::vector<Vec> result{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  if (!diagonals) return result;
  const double f = 1 / std::sqrt(2.), b = 1 / std::sqrt(3.);
  for (const auto &v :
       {Vec{f, f, 0}, Vec{f, -f, 0}, Vec{f, 0, f}, Vec{f, 0, -f}, Vec{0, f, f},
        Vec{0, f, -f}, Vec{b, b, b}, Vec{b, b, -b}, Vec{b, -b, b}, Vec{b, -b, -b}})
    result.push_back(v);
  return result;
}

// Evaluate the band-limited field at an offset in cells. Offsets that are not
// integer interpolate, with the Nyquist modes kept real.
void Shift(const SpectralOperators &ops, const FourierField &source, const Field &dest,
           const Vec &offset) {
  const auto grid = ops.geometry;
  const auto nf = ops.nf, nr = ops.nr;
  const auto scratch = ops.inverse;
  for (int c = 0; c < 3; ++c) {
    Kokkos::parallel_for(
        "MHD shift to pair endpoint", Policy(0, nf), KOKKOS_LAMBDA(std::size_t i) {
          const auto k = grid.Mode(i);
          double angle = 0, amplitude = 1;
          for (int d = 0; d < 3; ++d) {
            const auto phase = 2 * M_PI * k[d] * offset[d] / grid.grid.nx1;
            if (2 * Kokkos::abs(k[d]) == grid.grid.nx1)
              amplitude *= Kokkos::cos(phase);
            else
              angle += phase;
          }
          scratch(i) = source(i + c * nf) * Complex(amplitude * Kokkos::cos(angle),
                                                    amplitude * Kokkos::sin(angle));
        });
    ops.Backward(scratch.data(), dest.data() + c * nr);
  }
}

struct Angle {
  double cosine, sine, cross, product;
};
KOKKOS_INLINE_FUNCTION Angle Alignment(const Vec &a, const Vec &b) {
  const auto weight = Kokkos::sqrt(Dot(a, a) * Dot(b, b));
  const auto cross = Norm(Cross(a, b));
  return {weight > 0 ? Dot(a, b) / weight : 0.,
          weight > 0 ? Kokkos::min(1., cross / weight) : 0., cross, weight};
}

constexpr int direction_pool_slots = 32;
using DirectionPool = Kokkos::View<double **[3], Kokkos::LayoutRight>;

KOKKOS_INLINE_FUNCTION std::uint64_t Hash(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

KOKKOS_INLINE_FUNCTION std::uint64_t GlobalCell(std::size_t i, const SpectralGrid &grid) {
  const auto box = grid.grid.real_box;
  const auto x = i % box.size[0] + box.low[0];
  const auto y = i / box.size[0] % box.size[1] + box.low[1];
  const auto z = i / (std::size_t(box.size[0]) * box.size[1]) + box.low[2];
  return (std::uint64_t(z) * grid.grid.nx2 + y) * grid.grid.nx1 + x;
}

// Deterministic bounded reservoir of orientations within each guide-strength
// bin. Use global cell indices so the control is independent of rank layout.
DirectionPool ShuffledDirections(const SpectralOperators &ops, const Field &guide,
                                 LogBins bins) {
  const auto n = ops.nr;
  const auto grid = ops.geometry;
  const int ns = bins.count + 2;
  const auto empty = std::numeric_limits<std::uint64_t>::max();
  Kokkos::View<std::uint64_t **, Kokkos::LayoutRight> key(
      "MHD orientation sample priorities", ns, direction_pool_slots);
  Kokkos::deep_copy(key, empty);
  Kokkos::parallel_for(
      "MHD sample guide orientations", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
        const auto strength = Norm(Read(guide, i, n));
        if (!(strength > bins.floor)) return;
        const auto cell = GlobalCell(i, grid);
        const auto slot = Hash(cell) % direction_pool_slots;
        const auto priority = Hash(cell ^ 0xc52ba97a1de42609ULL);
        Kokkos::atomic_min(&key(bins.Finite(strength), slot), priority);
      });
  auto global = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, key);
  PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, global.data(), global.size(),
                                    MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD));
  Kokkos::deep_copy(key, global);
  DirectionPool pool("MHD strength-matched orientations", ns, direction_pool_slots);
  Kokkos::parallel_for(
      "MHD collect guide orientation winners", Policy(0, n),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto b = Read(guide, i, n);
        const auto strength = Norm(b);
        if (!(strength > bins.floor)) return;
        const auto cell = GlobalCell(i, grid);
        const auto slot = Hash(cell) % direction_pool_slots;
        const auto priority = Hash(cell ^ 0xc52ba97a1de42609ULL);
        const auto bin = bins.Finite(strength);
        if (key(bin, slot) == priority) {
          for (int d = 0; d < 3; ++d)
            pool(bin, slot, d) = b[d] / strength;
        }
      });
  auto directions = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pool);
  Sum(directions.data(), directions.size());
  Kokkos::deep_copy(pool, directions);
  return pool;
}

// Increments relative to the separation (longitudinal and two transverse components)
// and magnitudes perpendicular to the guide.
const std::vector<std::string> increment_names{
    "velocity_longitudinal", "velocity_transverse", "magnetic_longitudinal",
    "magnetic_transverse",   "zplus_perpendicular", "zminus_perpendicular"};
constexpr int increment_count = 6;
// Logarithmic bins of |x| / scale, followed by underflow and overflow.
constexpr int increment_bins = 112;
constexpr double increment_log_min = -5, increment_log_max = 2;

KOKKOS_INLINE_FUNCTION int IncrementBin(double x) {
  const auto position = (Kokkos::log10(x) - increment_log_min) * increment_bins /
                        (increment_log_max - increment_log_min);
  if (!(x > 0) || position < 0) return increment_bins;
  return position < increment_bins ? int(position) : increment_bins + 1;
}

// RMS of the velocity and the magnetic fluctuations in velocity units
double FluctuationScale(const SpectralOperators &ops, const SnapshotFields &f,
                        double rho0) {
  const auto grid = ops.geometry;
  const auto n = ops.nf;
  const auto u = f.velocity_ft, b = f.magnetic_ft;
  double sum = 0;
  Kokkos::parallel_reduce(
      "MHD increment scale", Policy(0, n),
      KOKKOS_LAMBDA(std::size_t i, double &total) {
        if (grid.Radius(i) == 0) return;
        for (int d = 0; d < 3; ++d)
          total += grid.Multiplicity(i) *
                   (Kokkos::norm(u(i + d * n)) + Kokkos::norm(b(i + d * n)) / rho0);
      },
      sum);
  Sum(&sum, 1);
  return sum > 0 ? std::sqrt(sum) : 1.;
}

Values Pairs(const SpectralOperators &ops, const SnapshotFields &f,
             const SnapshotOptions &o, int separation, double rho0,
             double increment_scale) {
  const auto n = ops.nr;
  const auto ratio_bins = o.bins + 4, amp_bins = o.bins + 2;
  const auto methods = 2 * o.guide_ratios.size() + 2;
  const auto directions = PairDirections(o.pair_diagonals);
  const auto polar_bins = o.polar_bins;
  const std::size_t samples = methods * directions.size();
  const auto increment_distance =
      2 * M_PI * separation / (ops.scale * ops.geometry.grid.nx1);
  const auto inverse_ref_rho = 1 / std::sqrt(rho0);
  const LogBins bins(o);
  Hist moments("MHD oriented pair moments",
               samples * (polar_bins + 1) * (azimuth_bins + 1), pair_moments.size());
  const int ratio_count = pair_ratio_names.size();
  Hist ratios("MHD pair Mach ratios", samples * ratio_count * ratio_bins, 1);
  Hist alignment("MHD pair angle-amplitude distributions",
                 samples * 2 * amp_bins * angle_bins, 1);
  // Columns: count, sum |x|^p for p = 1, ..., orders, and the signed cube.
  const int orders = o.structure_orders;
  const auto structure_rows =
      orders > 0 ? methods * (polar_bins + 1) * increment_count : 1;
  Hist structure("MHD increment structure functions", structure_rows, orders + 2);
  Hist increments("MHD increment distributions",
                  orders > 0 ? structure_rows * 2 * (increment_bins + 2) : 1, 1);
  Field u1("MHD velocity at first endpoint", 3 * n),
      u2("MHD velocity at second endpoint", 3 * n);
  Field b1("MHD field at first endpoint", 3 * n),
      b2("MHD field at second endpoint", 3 * n);
  BandFields local(ops);
  const int half = separation / 2;
  const auto grid = ops.geometry;
  DirectionPool control;
  for (std::size_t dir = 0; dir < directions.size(); ++dir) {
    const auto direction = directions[dir];
    const auto across =
        Cross(direction, std::abs(direction[2]) < 0.9 ? Vec{0, 0, 1} : Vec{1, 0, 0});
    const auto first = Scale(across, 1 / Norm(across));
    const auto second = Cross(direction, first);
    Shift(ops, f.velocity_ft, u1, Scale(direction, -half));
    Shift(ops, f.velocity_ft, u2, Scale(direction, half));
    Shift(ops, f.magnetic_ft, b1, Scale(direction, -half));
    Shift(ops, f.magnetic_ft, b2, Scale(direction, half));
    for (std::size_t method = 0; method < methods; ++method) {
      const bool two_point = method + 2 == methods;
      const bool random = method + 1 == methods;
      const auto ratio =
          two_point || random ? o.guide_ratios.front() : o.guide_ratios[method / 2];
      const auto cutoff = ops.geometry.grid.nx1 / (ratio * separation);
      if (two_point)
        Filter(ops, f.density_ft, local.density, cutoff, Kernel::heat);
      else
        local.SetGuide(ops, f, cutoff,
                       random || method % 2 != 0 ? Kernel::heat : Kernel::sharp);
      if (random && dir == 0) control = ShuffledDirections(ops, local.guide, bins);
      const auto guide = local.guide, density = local.density;
      const auto pool = control;
      const auto sample = method * directions.size() + dir;
      Kokkos::parallel_for(
          "MHD local-frame increments", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
            const auto v = Add(Read(u2, i, n), Scale(Read(u1, i, n), -1));
            const auto bleft = Read(b1, i, n), bright = Read(b2, i, n);
            const auto db = Scale(Add(bright, Scale(bleft, -1)), inverse_ref_rho);
            const auto zp = Add(v, db), zm = Add(v, Scale(db, -1));
            const auto B = two_point ? Scale(Add(bleft, bright), 0.5) : Read(guide, i, n);
            const double rho = density(i);
            const auto field = Norm(B);
            const bool valid_rho = rho > 0 && Kokkos::isfinite(rho);
            const bool valid_guide = field > bins.floor;
            auto unit = valid_guide ? Scale(B, 1 / field) : Vec{};
            if (random && valid_guide) {
              const auto cell = GlobalCell(i, grid);
              const auto start =
                  Hash(cell ^ (0x5842c68d18e30e33ULL + dir)) % direction_pool_slots;
              const auto bin = bins.Finite(field);
              for (int j = 0; j < direction_pool_slots; ++j) {
                const auto slot = (start + j) % direction_pool_slots;
                const Vec candidate{pool(bin, slot, 0), pool(bin, slot, 1),
                                    pool(bin, slot, 2)};
                if (Dot(candidate, candidate) > 0) {
                  unit = candidate;
                  break;
                }
              }
            }
            const auto vp = Perpendicular(v, unit), bp = Perpendicular(db, unit);
            const auto zpp = Add(vp, bp), zmp = Add(vp, Scale(bp, -1));
            const auto polar = Alignment(bleft, bright);
            const auto ua = Alignment(vp, bp), za = Alignment(zpp, zmp);
            const auto av = Norm(vp), ap = Norm(zpp), am = Norm(zmp);
            const auto mu = Kokkos::abs(Dot(direction, unit));
            const auto perpendicular = Perpendicular(direction, unit);
            const auto perp_norm = Norm(perpendicular);
            const bool have_perp = valid_guide && av > 0 && perp_norm > 0;
            const auto phi =
                have_perp ? Kokkos::abs(Dot(perpendicular, vp)) / (av * perp_norm) : 0.;
            // Uniform bins in angle resolve the narrow cone around the guide.
            const auto angle = Kokkos::atan2(perp_norm, mu) * 2 / M_PI * polar_bins;
            const int polar_bin = valid_guide
                                      ? Kokkos::min(polar_bins - 1, int(angle + 1e-10))
                                      : polar_bins;
            const int azimuth_bin =
                have_perp ? Kokkos::min(azimuth_bins - 1, int(phi * azimuth_bins))
                          : azimuth_bins;
            const auto row =
                (sample * (polar_bins + 1) + polar_bin) * (azimuth_bins + 1) +
                azimuth_bin;
            const auto ellpar = increment_distance * mu;
            const auto ellperp = increment_distance * perp_norm;
            const auto va = valid_guide && valid_rho ? field / Kokkos::sqrt(rho) : 0.;
            const auto p2 = Dot(zp, zp), m2 = Dot(zm, zm);
            const bool angle_ub = valid_guide && ua.product > 0;
            const bool angle_zz = valid_guide && za.product > 0;
            const bool valid_polarity =
                Norm(bleft) > bins.floor && Norm(bright) > bins.floor;
            const double values[]{
                1.,
                double(valid_guide),
                double(have_perp),
                double(!valid_guide),
                double(!valid_rho),
                va,
                ellpar,
                valid_guide ? ellperp : 0.,
                Dot(v, v),
                Dot(db, db),
                p2,
                m2,
                p2 * p2,
                m2 * m2,
                valid_guide ? ap * ap : 0.,
                valid_guide ? am * am : 0.,
                double(angle_ub),
                angle_ub ? ua.cosine : 0.,
                angle_ub ? ua.sine : 0.,
                angle_ub ? ua.cross : 0.,
                angle_ub ? ua.product : 0.,
                double(angle_zz),
                angle_zz ? za.cosine : 0.,
                angle_zz ? za.sine : 0.,
                angle_zz ? za.cross : 0.,
                angle_zz ? za.product : 0.,
                double(valid_polarity),
                valid_polarity ? polar.cosine : 0.,
                valid_polarity && polar.cosine < 0 ? 1. : 0.,
                valid_polarity ? 0.5 * (3 * polar.cosine * polar.cosine - 1) : 0.,
                zm[0] * p2,
                zm[1] * p2,
                zm[2] * p2,
                zp[0] * m2,
                zp[1] * m2,
                zp[2] * m2};
            for (int j = 0; j < int(sizeof(values) / sizeof(*values)); ++j)
              moments.Add(row, i, j, values[j]);
            if (orders > 0) {
              const auto structure_row =
                  (method * (polar_bins + 1) + polar_bin) * increment_count;
              const auto record = [&](int quantity, double x) {
                const auto size = Kokkos::abs(x);
                const auto target = structure_row + quantity;
                structure.Add(target, i, 0, 1);
                double power = 1;
                for (int p = 1; p <= orders; ++p)
                  structure.Add(target, i, p, power *= size);
                structure.Add(target, i, orders + 1, x * x * x);
                increments.Add((target * 2 + (x < 0)) * (increment_bins + 2) +
                                   IncrementBin(size / increment_scale),
                               i, 0, 1);
              };
              record(0, Dot(v, direction));
              record(1, Dot(v, first));
              record(1, Dot(v, second));
              record(2, Dot(db, direction));
              record(3, Dot(db, first));
              record(3, Dot(db, second));
              if (valid_guide) {
                record(4, ap);
                record(5, am);
              }
            }
            const auto velocity_bin = bins.Mach(av, field, rho);
            const auto magnetic_bin = bins.Mach(Norm(bp), field, rho0);
            const auto ratio_row = sample * ratio_count * ratio_bins;
            ratios.Add(ratio_row + velocity_bin, i, 0, 1);
            ratios.Add(ratio_row + ratio_bins + magnetic_bin, i, 0, 1);
            if (angle_ub) {
              const auto a = bins.Finite(Kokkos::sqrt(ua.product));
              const auto t = Kokkos::min(angle_bins - 1, int(ua.sine * angle_bins));
              alignment.Add((sample * 2 * amp_bins + a) * angle_bins + t, i, 0, 1);
            }
            if (angle_zz) {
              const auto a = bins.Finite(Kokkos::sqrt(za.product));
              const auto t = Kokkos::min(angle_bins - 1, int(za.sine * angle_bins));
              alignment.Add(((sample * 2 + 1) * amp_bins + a) * angle_bins + t, i, 0, 1);
            }
          });
    }
  }
  Values result{{"pair_moments", moments.Reduce()},
                {"pair_ratios", ratios.Reduce()},
                {"pair_alignment_joint", alignment.Reduce()}};
  if (orders > 0) {
    result.emplace("pair_structure", structure.Reduce());
    result.emplace("pair_increments", increments.Reduce());
  }
  return result;
}

} // namespace

SnapshotOptions::SnapshotOptions(parthenon::ParameterInput &input, MhdDiagnostics &out,
                                 bool transfers_enabled) {
  enabled = SnapshotEnabled(input);
  if (!enabled) return;
  state = Enabled(input, state_block);
  spectra = Enabled(input, spectra_block);
  geometry = Enabled(input, geometry_block);
  mean_frame = spectra && input.GetOrAddBoolean(spectra_block, "mean_frame", false);
  if (mean_frame) {
    mean_frame_min_ratio = input.GetOrAddReal(
        spectra_block, "mean_frame_min_ratio", 0.01,
        "Smallest |<B>|/B_rms that defines the axis of the mean-field frame");
    PARTHENON_REQUIRE_THROWS(mean_frame_min_ratio >= 0 && mean_frame_min_ratio <= 1,
                             "theory/spectra/mean_frame_min_ratio must be in [0,1]");
  }
  const bool conditioned = Enabled(input, conditioned_block);
  donor_scale =
      conditioned && input.GetOrAddBoolean(conditioned_block, "donor_scale", true);
  bins = input.GetOrAddInteger(theory_block, "log_bins", 24);
  log_min = input.GetOrAddReal(theory_block, "log_min", -4);
  log_max = input.GetOrAddReal(theory_block, "log_max", 2);
  // A filtered field that should vanish keeps the roundoff of the FFTs.
  relative_field_floor = input.GetOrAddReal(
      theory_block, "field_floor", std::is_same_v<parthenon::Real, float> ? 1e-6 : 1e-12,
      "Magnetic field in units of the RMS field below which it has no direction");
  PARTHENON_REQUIRE_THROWS(bins > 0 && bins <= 128 && std::isfinite(log_min) &&
                               std::isfinite(log_max) && log_min < log_max &&
                               relative_field_floor > 0 && relative_field_floor < 1,
                           "Invalid MHD theory logarithmic histogram settings");
  if (Enabled(input, joint_block))
    joint_pairs =
        JointPairs(input.GetOrAddString(
                       joint_block, "pairs", "",
                       "Comma-separated first:second snapshot histogram pairs, or all"),
                   out.IsHydro());
  const auto windows = Enabled(input, local_spectra_block)
                           ? input.GetOrAddString(local_spectra_block, "windows", "")
                           : std::string{};
  for (const auto width : PositiveList(windows)) {
    PARTHENON_REQUIRE_THROWS(
        std::fmod(width, 2.) == 0 && width <= out.resolution &&
            out.resolution % (static_cast<int>(width) / 2) == 0,
        "MHD local spectrum windows must have even width and their half-width "
        "must divide the mesh side");
    local_windows.push_back(static_cast<int>(width));
  }
  if (!local_windows.empty()) {
    local_min_coherence = input.GetOrAddReal(local_spectra_block, "min_coherence", 0.01);
    PARTHENON_REQUIRE_THROWS(local_min_coherence >= 0 && local_min_coherence <= 1,
                             "MHD local spectrum minimum coherence must be in [0,1]");
  }
  if (Enabled(input, octaves_block))
    octaves = PositiveList(input.GetOrAddString(octaves_block, "lower_modes", "2,4"));
  if (Enabled(input, pairs_block)) {
    guide_ratios =
        PositiveList(input.GetOrAddString(pairs_block, "guide_ratios", "2,4,8"));
    PARTHENON_REQUIRE_THROWS(!guide_ratios.empty(),
                             "At least one guide filter ratio is required");
    for (const auto separation :
         PositiveList(input.GetOrAddString(pairs_block, "separations", ""))) {
      PARTHENON_REQUIRE_THROWS(
          separation <= out.resolution / 2 && std::fmod(separation, 2.) == 0,
          "Use even pair separations in cells at most half the box size");
      separations.push_back(static_cast<int>(separation));
    }
    polar_bins = input.GetOrAddInteger(
        pairs_block, "polar_bins", 18,
        "Uniform bins of the angle between separation and guide in [0,90] degrees");
    PARTHENON_REQUIRE_THROWS(polar_bins > 0 && polar_bins <= 90,
                             "theory/pairs/polar_bins must be in [1,90]");
    structure_orders = input.GetOrAddInteger(
        pairs_block, "structure_orders", 0,
        "Highest order of the structure functions of the increments. Also stores the "
        "distributions of the increments. 0 disables both");
    PARTHENON_REQUIRE_THROWS(structure_orders == 0 ||
                                 (structure_orders >= 2 && structure_orders <= 12),
                             "theory/pairs/structure_orders must be 0 or in [2,12]");
    pair_diagonals = input.GetOrAddBoolean(
        pairs_block, "diagonals", true,
        "Add face and body diagonals to the separations along the grid axes");
  }
  const int count = out.edges.size() - 1;
  if (conditioned)
    receivers = SelectShellIndices(
        input.GetOrAddString(conditioned_block, "receivers", ""), count);
  const auto first_kinetic = std::max<std::ptrdiff_t>(
      0,
      std::upper_bound(out.edges.begin(), out.edges.end(), 0.) - out.edges.begin() - 1);
  donor_scale = donor_scale && !receivers.empty() && receivers.front() == first_kinetic;
  if (!receivers.empty()) {
    donors = SelectShellIndices(input.GetOrAddString(conditioned_block, "donors", "all"),
                                count);
    PARTHENON_REQUIRE_THROWS(
        transfers_enabled && !donors.empty(),
        "MHD conditional work needs transfer diagnostics and donor shells");
    for (const auto k : receivers) {
      PARTHENON_REQUIRE_THROWS(
          out.edges[k + 1] > 0,
          "MHD conditioning requires a nonzero kinetic receiver band");
    }
  }
  if (conditioned)
    mediators = SelectShellIndices(
        input.GetOrAddString(conditioned_block, "mediators", ""), count);
  PARTHENON_REQUIRE_THROWS(
      !out.IsHydro() ||
          !(geometry || mean_frame || !local_windows.empty() || !separations.empty() ||
            !receivers.empty() || !mediators.empty()),
      "Hydro theory diagnostics cannot use magnetic geometry, guide frames, pair "
      "separations, or Alfvenic Mach-conditioned work");
  if (!mediators.empty()) {
    PARTHENON_REQUIRE_THROWS(!receivers.empty() &&
                                 std::includes(out.mediators.begin(), out.mediators.end(),
                                               mediators.begin(), mediators.end()),
                             "Conditioned mediators must be selected by mhd_mediators");
    std::set_intersection(donors.begin(), donors.end(), out.mediator_donors.begin(),
                          out.mediator_donors.end(), std::back_inserter(mediator_donors));
    PARTHENON_REQUIRE_THROWS(!mediator_donors.empty(),
                             "No selected conditioned mediator donors");
  }
  Describe(out);
}

void SnapshotOptions::SetFieldFloor(const SpectralOperators &ops, const Field &magnetic,
                                    MhdDiagnostics &out) {
  double power = 0;
  const auto n = ops.nr;
  if (magnetic.extent(0) > 0)
    Kokkos::parallel_reduce(
        "MHD magnetic field scale", Policy(0, n),
        KOKKOS_LAMBDA(std::size_t i, double &sum) {
          const auto b = Read(magnetic, i, n);
          sum += Dot(b, b);
        },
        power);
  Sum(&power, 1);
  const auto &grid = ops.geometry.grid;
  field_floor =
      relative_field_floor * std::sqrt(power / (double(grid.nx1) * grid.nx2 * grid.nx3));
  out.statistics["theory_field_floor"] = field_floor;
}

double SnapshotOptions::OctaveForShell(int shell, const MhdDiagnostics &out) const {
  if (out.edges[shell] > 0) return out.edges[shell];
  if (out.edges[shell + 1] > 0) return out.edges[shell + 1] / 2;
  const auto lower = std::upper_bound(out.edges.begin(), out.edges.end(), 0.);
  return *lower / 2;
}

void SnapshotOptions::Describe(MhdDiagnostics &out) const {
  const std::string root = prefix;
  auto &edges = out.coordinates[root + "log10_bin_edges"];
  for (int i = 0; i <= bins; ++i)
    edges.push_back(log_min + i * (log_max - log_min) / bins);
  out.labels[root + "state_weights"] = {"volume_cells", "mass_density"};
  if (!joint_pairs.empty()) {
    auto &labels = out.labels[root + "joint_pairs"];
    for (const auto &[first, second] : joint_pairs)
      labels.push_back(std::string(quantity_names[static_cast<int>(first)]) + ":" +
                       quantity_names[static_cast<int>(second)]);
    out.labels[root + "joint_bins_extra"] = {"underflow", "overflow", "weak_field",
                                             "nonfinite"};
    out.labels[root + "joint_weights"] = out.labels.at(root + "state_weights");
    out.descriptions[root + "joint_axes"] = "pair,first bin,second bin,weight";
  }
  out.coordinates[root + "octave_lower_mode"] = octaves;
  out.statistics["theory_relative_field_floor"] = relative_field_floor;
  if (out.IsHydro()) {
    out.descriptions[root + "filters"] = "Fourier octaves [k,2k)";
    out.descriptions[root + "normalization"] =
        "spectra and octave energies are volume means; moments and histograms are raw "
        "sums";
    out.descriptions[root + "velocity_density"] =
        "analysis velocity; state and histogram weights use source density";
    out.labels[root + "state_moments"] =
        SelectColumns(state_moments, state_moments.size(), hydro_state_columns);
    out.labels[root + "spectrum_moments"] =
        SelectColumns(spectrum_moments, spectrum_moments.size(), hydro_spectrum_columns);
    out.labels[root + "octave_power_labels"] =
        SelectColumns(octave_power, octave_power.size(), hydro_octave_columns);
    return;
  }
  out.descriptions[root + "filters"] =
      "octaves [k,2k); sharp vector guide |mode|<cutoff; density periodic discrete "
      "heat kernel exp(-sum[(n sin(pi mode/n)/(pi cutoff))^2]/2); even integer midpoint "
      "pairs";
  out.descriptions[root + "normalization"] =
      "spectra and octave energies are volume means; moments and conditional work are "
      "raw sums";
  out.descriptions[root + "guide_frame"] =
      "frame axes use the vector guide and perpendicular velocity increment; "
      "two-point and strength-matched shuffled heat guide use the lowest Delta/ell "
      "ratio; "
      "the shuffled control draws orientation from a bounded pool in the same log "
      "field-strength bin";
  out.descriptions[root + "velocity_density"] =
      "analysis velocity and magnetic projection; volume/mass state and acceleration use "
      "source "
      "density, local Mach uses heat-filtered analysis density; spectra reference "
      "rho0=mean source density";
  out.descriptions[root + "spectral_conventions"] =
      "mode radius in integer unit bins; physical k=2pi*mode/L; DC included; Nyquist "
      "derivative zero; "
      "constant reference density Elsasser energies |u +/- B/sqrt(rho0)|^2/4";
  out.descriptions[root + "forcing"] =
      "availability stored as mhd_theory_forcing_available";
  out.descriptions[root + "pair_third_order"] =
      "Y uses full increments and sign from first endpoint to second";
  out.descriptions[root + "interaction_ratio_definition"] =
      "cell counts of chi = |dz(-s).grad dz(s)| / |v_A.grad dz(s)| for the band [k,2k), "
      "heat-filtered guide field and mean source density; exceptional bins are "
      "underflow, overflow";
  out.descriptions[root + "condition_axes"] =
      "selected donor,selected receiver,reference scale,guide cutoff,Mach bin,moment";
  out.descriptions[root + "condition_sign"] =
      "positive work adds kinetic energy; negative_work stores the signed negative "
      "contribution";
  out.labels[root + "state_moments"] = state_moments;
  out.labels[root + "spectrum_moments"] = spectrum_moments;
  out.labels[root + "octave_power_labels"] = octave_power;
  out.labels[root + "mach_moments"] = mach_moments;
  out.labels[root + "mach_exceptions"] = {"underflow", "overflow", "weak_field",
                                          "invalid_density"};
  out.labels[root + "condition_references"] = {"receiver_octave",
                                               "donor_octave_first_receiver"};
  out.labels[root + "condition_moments"] = work_moments;
  out.labels[root + "geometry_labels"] = geometry_moments;
  out.labels[root + "band_force_labels"] = band_force_moments;
  out.labels[root + "coarse_labels"] = coarse_moments;
  out.labels[root + "propagation_labels"] = propagation_moments;
  out.labels[root + "polarities"] = {"plus", "minus"};
  out.labels[root + "pair_moments"] = pair_moments;
  out.labels[root + "pair_ratios"] = pair_ratio_names;
  out.labels[root + "pair_alignments"] = {"velocity_magnetic", "elsasser_plus_minus"};
  if (structure_orders > 0) {
    out.labels[root + "pair_increments"] = increment_names;
    auto &moments = out.labels[root + "pair_structure_moments"];
    moments.push_back("count");
    for (int p = 1; p <= structure_orders; ++p)
      moments.push_back("absolute_power_" + std::to_string(p));
    moments.push_back("signed_cube");
    auto &edges = out.coordinates[root + "pair_increment_log10_edges"];
    for (int i = 0; i <= increment_bins; ++i)
      edges.push_back(increment_log_min +
                      i * (increment_log_max - increment_log_min) / increment_bins);
  }
  if (!separations.empty()) {
    auto &vectors = out.coordinates[root + "pair_direction_vectors_xyz"];
    auto &names = out.labels[root + "pair_directions"];
    for (const auto &direction : PairDirections(pair_diagonals)) {
      std::string name;
      for (int d = 0; d < 3; ++d) {
        vectors.push_back(direction[d]);
        if (direction[d] != 0)
          name += std::string(direction[d] < 0 ? "-"
                              : name.empty()   ? ""
                                               : "+") +
                  "xyz"[d];
      }
      names.push_back(name);
    }
    auto &polar_edges = out.coordinates[root + "pair_polar_angle_edges_degrees"];
    for (int i = 0; i <= polar_bins; ++i)
      polar_edges.push_back(90. * i / polar_bins);
    auto &azimuth_edges = out.coordinates[root + "pair_azimuth_cos_edges"];
    for (int i = 0; i <= azimuth_bins; ++i)
      azimuth_edges.push_back(double(i) / azimuth_bins);
  }
  out.labels[root + "speed_joint_weights"] = {"volume_cells", "mass_density"};
  std::vector<std::string> frames;
  for (const auto ratio : guide_ratios) {
    std::ostringstream label;
    label << ratio;
    frames.push_back("sharp_" + label.str());
    frames.push_back("heat_" + label.str());
  }
  frames.push_back("two_point");
  frames.push_back("strength_matched_shuffled_heat");
  out.labels[root + "pair_frames"] = std::move(frames);
  out.coordinates[root + "guide_cutoff_factor"] = {1., 0.5};
  out.coordinates[root + "pair_separation_cells"] = {separations.begin(),
                                                     separations.end()};
  out.coordinates[root + "guide_ratios"] = guide_ratios;
  out.coordinates[root + "alignment_sine_edges"].resize(angle_bins + 1);
  for (int i = 0; i <= angle_bins; ++i)
    out.coordinates[root + "alignment_sine_edges"][i] = double(i) / angle_bins;
  if (!receivers.empty()) {
    out.coordinates[root + "condition_receivers"] = {receivers.begin(), receivers.end()};
    out.coordinates[root + "condition_donors"] = {donors.begin(), donors.end()};
    auto &rec = out.coordinates[root + "condition_receiver_octaves"];
    auto &don = out.coordinates[root + "condition_donor_octaves"];
    for (const auto shell : receivers)
      rec.push_back(OctaveForShell(shell, out));
    for (const auto shell : donors)
      don.push_back(OctaveForShell(shell, out));
  }
  if (!mediators.empty()) {
    out.coordinates[root + "condition_mediators"] = {mediators.begin(), mediators.end()};
    out.coordinates[root + "condition_mediator_donors"] = {mediator_donors.begin(),
                                                           mediator_donors.end()};
    out.descriptions[root + "condition_mediator_axes"] =
        "selected mediator,selected donor,selected receiver,reference scale,guide "
        "cutoff,Mach bin,moment";
  }
  out.statistics["theory_condition_donor_scale"] = donor_scale;
}

void AnalyzeSnapshot(const SpectralOperators &ops, const SnapshotFields &fields,
                     const SnapshotOptions &options, MhdDiagnostics &out,
                     AnalysisCheckpoint &checkpoint) {
  const auto rho0 = out.statistics.at("rho_mean");
  out.statistics["theory_forcing_available"] = fields.acceleration.extent(0) > 0;
  out.statistics["theory_reference_density"] = rho0;
  const bool hydro = out.IsHydro();
  std::vector<double> v;
  if (options.state || options.mean_frame)
    v = Work(checkpoint, "theory/state", "Computing MHD theory state", [&] {
          return Global(ops, fields, options, out.gamma);
        }).at("state_moments");
  double mean_b = 0, mean_b_ratio = 0;
  if (!v.empty() && !hydro) {
    mean_b = Norm({v[7] / v[0], v[8] / v[0], v[9] / v[0]});
    mean_b_ratio = v[10] > 0 ? mean_b / std::sqrt(v[10] / v[0]) : 0.;
    out.statistics["theory_mean_field_ratio"] = mean_b_ratio;
  }
  if (options.state && hydro)
    Put(out, "state_moments", {2, hydro_state_columns.size()},
        SelectColumns(v, state_moments.size(), hydro_state_columns));
  else if (options.state)
    Put(out, "state_moments", {2, state_moments.size()}, v);
  const auto pairs = options.joint_pairs.size();
  if (pairs > 0) {
    const auto &labels = out.labels.at("mhd_theory_joint_pairs");
    const auto width = static_cast<std::uint64_t>(options.bins + 4);
    for (std::size_t i = 0; i < pairs; ++i) {
      const auto [first, second] = options.joint_pairs[i];
      const auto data =
          Work(checkpoint, "theory/joint/" + labels[i],
               "Computing joint histogram " + labels[i], [&] {
                 return JointHistogram(ops, fields, options, first, second, out.gamma);
               });
      PutSlice(out, "state_joint", pairs, i, {width, width, 2}, data.at("histogram"));
    }
  }
  if (options.state) {
    const auto mean_u = Norm({v[3] / v[0], v[4] / v[0], v[5] / v[0]});
    const auto fluct_u = std::sqrt(std::max(0., v[6] / v[0] - mean_u * mean_u));
    const auto fluct_b = std::sqrt(std::max(0., v[10] / v[0] - mean_b * mean_b));
    const auto va = std::sqrt(v[14] / v[0]);
    out.statistics["theory_velocity_fluctuation_rms"] = fluct_u;
    out.statistics["theory_magnetic_fluctuation_rms"] = fluct_b;
    if (!hydro) {
      out.statistics["theory_alfven_speed_rms"] = va;
      out.statistics["theory_box_rms_speed_ratio"] =
          va > 0 ? fluct_u / va : std::numeric_limits<double>::quiet_NaN();
      out.statistics["theory_energy_ratio_sqrt"] =
          v[22] > 0 ? std::sqrt(v[21] / v[22]) : std::numeric_limits<double>::quiet_NaN();
      out.coordinates["mhd_theory_mean_B"] = {v[7] / v[0], v[8] / v[0], v[9] / v[0]};
    }
    out.statistics["theory_forcing_power_volume"] =
        fields.acceleration.extent(0) ? v[24] / v[0]
                                      : std::numeric_limits<double>::quiet_NaN();
  }

  if (options.spectra) {
    const auto max_k = std::sqrt(3.) * (out.resolution / 2);
    const auto frame_width = std::max(1., std::ceil((max_k + 1) / 64));
    // A residual mean of zero-net-flux data does not define an axis.
    const bool has_axis = options.mean_frame && mean_b > options.field_floor &&
                          mean_b_ratio >= options.mean_frame_min_ratio;
    const int frame_bins = has_axis ? int(max_k / frame_width) + 1 : 0;
    const auto direction =
        frame_bins > 0 ? Scale({v[7], v[8], v[9]}, 1 / (v[0] * mean_b)) : Vec{};
    out.statistics["theory_mean_frame_available"] = frame_bins > 0;
    // Linear modes require a mean field that exceeds the RMS fluctuations.
    const bool wave_modes = frame_bins > 0 && 2 * mean_b_ratio * mean_b_ratio >= 1;
    WaveSpeeds speeds{};
    if (options.mean_frame && !hydro) {
      const auto pressure = (out.gamma - 1) * v[internal_energy_moment] / v[0];
      speeds = {out.gamma * pressure / rho0, mean_b * mean_b / rho0};
      out.statistics["theory_wave_modes_available"] = wave_modes;
    }
    const auto spectra =
        Work(checkpoint, "theory/spectra", "Computing theory spectra", [&] {
          return Spectra(ops, fields, rho0, direction, frame_bins, frame_width,
                         wave_modes, speeds);
        });
    const auto &power = spectra.at("spectra");
    const auto rows = power.size() / spectrum_moments.size();
    if (hydro)
      Put(out, "spectra", {rows, hydro_spectrum_columns.size()},
          SelectColumns(power, spectrum_moments.size(), hydro_spectrum_columns));
    else
      Put(out, "spectra", {rows, spectrum_moments.size()}, power);
    if (frame_bins > 0) {
      const auto n = static_cast<std::uint64_t>(frame_bins);
      Put(out, "mean_frame_spectra", {n, n, spectrum_moments.size()},
          spectra.at("mean_frame_spectra"));
      out.coordinates["mhd_theory_mean_frame_axis"] = {direction[0], direction[1],
                                                       direction[2]};
      auto &edges = out.coordinates["mhd_theory_mean_frame_mode_edges"];
      for (int i = 0; i <= frame_bins; ++i)
        edges.push_back(i * frame_width);
      out.descriptions["mhd_theory_mean_frame_axes"] =
          "absolute parallel mode,perpendicular mode,moment";
    }
    if (wave_modes) {
      const auto n = static_cast<std::uint64_t>(frame_bins);
      Put(out, "wave_mode_spectra", {n, n, wave_moments.size()},
          spectra.at("wave_mode_spectra"));
      out.labels["mhd_theory_wave_moments"] = wave_moments;
      out.statistics["theory_wave_sound_speed"] = std::sqrt(speeds.sound_squared);
      out.statistics["theory_wave_alfven_speed"] = std::sqrt(speeds.alfven_squared);
    }
    const auto fluctuations = [&](int moment) {
      double sum = 0;
      for (std::size_t row = 1; row < rows; ++row)
        sum += power[row * spectrum_moments.size() + moment];
      return sum;
    };
    const auto ratio = [](double a, double b) {
      return b > 0 ? a / b : std::numeric_limits<double>::quiet_NaN();
    };
    // Same definition as for the magnetic field, i.e., the mean of 1/k.
    out.statistics["theory_velocity_integral_length"] =
        ratio(fluctuations(velocity_length_moment), fluctuations(2));
    out.statistics["theory_velocity_taylor_length"] =
        std::sqrt(ratio(5 * fluctuations(2), fluctuations(gradient_moment)));
    if (!hydro) {
      out.statistics["theory_magnetic_taylor_length"] =
          std::sqrt(ratio(10 * fluctuations(4), fluctuations(current_moment)));
      double integral = 0, magnetic = 0, peak = 0, log_peak = 0;
      int peak_bin = -1, log_peak_bin = -1;
      for (std::size_t row = 1; row < rows; ++row) {
        const auto *cell = power.data() + row * spectrum_moments.size();
        integral += cell[11];
        magnetic += cell[4];
        if (cell[4] > peak) {
          peak = cell[4];
          peak_bin = row;
        }
        const auto logarithmic_power = cell[0] > 0 ? cell[4] * cell[1] / cell[0] : 0.;
        if (logarithmic_power > log_peak) {
          log_peak = logarithmic_power;
          log_peak_bin = row;
        }
      }
      out.statistics["theory_magnetic_integral_length"] =
          magnetic > 0 ? integral / magnetic : std::numeric_limits<double>::quiet_NaN();
      out.statistics["theory_magnetic_power_peak_bin"] = peak_bin;
      out.statistics["theory_log_magnetic_power_peak_bin"] = log_peak_bin;
    }
  }
  if (!options.local_windows.empty()) {
    // The local FFTs have even widths and retain their Nyquist power,
    // including when the box itself has an odd grid size.
    const auto local_corner = std::sqrt(3.) * (0.5 * out.resolution);
    const auto width = std::max(double(out.resolution) / options.local_windows.back(),
                                std::ceil((local_corner + 1) / 64));
    const auto bins = std::uint64_t(local_corner / width) + 1;
    auto &edges = out.coordinates["mhd_theory_local_mode_edges"];
    for (std::size_t i = 0; i <= bins; ++i)
      edges.push_back(i * width);
    out.coordinates["mhd_theory_local_window_cells"] = {options.local_windows.begin(),
                                                        options.local_windows.end()};
    out.coordinates["mhd_theory_local_native_mode_spacing"].reserve(
        options.local_windows.size());
    out.statistics["theory_local_min_coherence"] = options.local_min_coherence;
    out.descriptions["mhd_theory_local_frame_axes"] =
        "window,absolute parallel mode,perpendicular mode,moment";
    out.descriptions["mhd_theory_local_radial_axes"] = "window,radial mode,moment";
    out.descriptions["mhd_theory_local_mean_power_axes"] = "window,moment";
    out.descriptions["mhd_theory_local_window"] =
        "periodic cell-centered separable sine taper, 50% overlap, mean B weighted by "
        "squared taper; subtract squared-taper means before tapering U, B and W; "
        "Nyquist planes and removed mean power stored separately";
    out.descriptions["mhd_theory_local_normalization"] =
        "per-bin contribution to box-volume mean, squared tapers sum to unity";
    out.labels["mhd_theory_local_spectrum_moments"] = {
        "velocity_power",   "weighted_kinetic_energy", "magnetic_energy",
        "z0_plus_energy",   "z0_minus_energy",         "z0_residual_energy",
        "z0_cross_helicity"};
    out.labels["mhd_theory_local_window_moment_labels"] = {"count",
                                                           "assigned_count",
                                                           "weak_count",
                                                           "low_coherence_count",
                                                           "guide_magnitude_sum",
                                                           "magnetic_power_sum",
                                                           "coherence_sum"};
    const auto moments = out.labels.at("mhd_theory_local_spectrum_moments").size();
    const auto statistics = out.labels.at("mhd_theory_local_window_moment_labels").size();
    const auto count = options.local_windows.size();
    for (std::size_t i = 0; i < count; ++i) {
      const auto window = options.local_windows[i];
      out.coordinates["mhd_theory_local_native_mode_spacing"].push_back(
          double(out.resolution) / window);
      const auto data =
          Work(checkpoint, "theory/local_spectrum/" + std::to_string(window),
               "Computing local spectra with " + std::to_string(window) + "-cell windows",
               [&] {
                 return LocalSpectra(ops, fields, window, bins, width, rho0,
                                     options.field_floor, options.local_min_coherence,
                                     checkpoint);
               });
      PutSlice(out, "local_frame_spectra", count, i, {bins, bins, moments},
               data.at("local_frame_spectra"));
      PutSlice(out, "local_unassigned_spectra", count, i, {bins, moments},
               data.at("local_unassigned_spectra"));
      PutSlice(out, "local_nyquist_spectra", count, i, {bins, moments},
               data.at("local_nyquist_spectra"));
      PutSlice(out, "local_mean_power", count, i, {moments}, data.at("local_mean_power"));
      PutSlice(out, "local_window_moments", count, i, {statistics},
               data.at("local_window_moments"));
    }
  }
  const auto no = options.octaves.size();
  const auto nm = static_cast<std::size_t>(options.bins + 4), ns = nm - 2;
  std::unique_ptr<Geometry> geometry;
  if (options.geometry) {
    const auto *saved = checkpoint.FindRestored("theory/geometry");
    bool need_geometry = !saved;
    for (std::size_t i = 0; i < no; ++i)
      need_geometry |=
          checkpoint.FindRestored("theory/octave/" + std::to_string(i)) == nullptr;
    Values data;
    if (saved) data = *saved;
    if (need_geometry) {
      checkpoint.Report("Computing magnetic geometry and acceleration fields", true);
      PARTHENON_INSTRUMENT_REGION("theory/geometry")
      geometry = std::make_unique<Geometry>(ops, fields, LogBins(options),
                                            saved ? nullptr : &data);
    }
    if (!saved) checkpoint.Save("theory/geometry", data);
    Put(out, "geometry_moments", {geometry_moments.size()}, data.at("geometry_moments"));
    Put(out, "curvature_joint", {ns, ns}, data.at("curvature_joint"));
  }
  for (std::size_t i = 0; i < no; ++i) {
    const auto k = options.octaves[i];
    const auto data = Work(checkpoint, "theory/octave/" + std::to_string(i),
                           (hydro ? "Computing hydro octave power at k="
                                  : "Computing local Mach statistics at k=") +
                               std::to_string(k),
                           [&] {
                             auto values = Octave(ops, fields, options, k);
                             if (geometry) {
                               values.emplace("band_force", geometry->BandForces(k));
                               values.emplace("coarse_moments", geometry->Coarse(k));
                               values.merge(geometry->Propagation(k, rho0));
                             }
                             return values;
                           });
    if (hydro) {
      PutSlice(out, "octave_power", no, i, {hydro_octave_columns.size()},
               SelectColumns(data.at("octave_power"), octave_power.size(),
                             hydro_octave_columns));
      continue;
    }
    PutSlice(out, "octave_power", no, i, {octave_power.size()}, data.at("octave_power"));
    PutSlice(out, "octave_mach", no, i, {2, nm, mach_moments.size()},
             data.at("octave_mach"));
    PutSlice(out, "octave_speed_joint", no, i, {2, ns, ns, 2},
             data.at("octave_speed_joint"));
    if (options.geometry) {
      PutSlice(out, "band_force", no, i, {band_force_moments.size()},
               data.at("band_force"));
      PutSlice(out, "coarse_moments", no, i, {coarse_moments.size()},
               data.at("coarse_moments"));
      PutSlice(out, "propagation", no, i, {2, propagation_moments.size()},
               data.at("propagation"));
      PutSlice(out, "interaction_ratio", no, i, {2, ns}, data.at("interaction_ratio"));
    }
  }
  geometry.reset();
  const auto np = options.separations.size(),
             frames = 2 * options.guide_ratios.size() + 2,
             nd = PairDirections(options.pair_diagonals).size();
  const auto increment_scale =
      options.structure_orders > 0 ? FluctuationScale(ops, fields, rho0) : 1.;
  if (options.structure_orders > 0)
    out.statistics["theory_pair_increment_scale"] = increment_scale;
  for (std::size_t i = 0; i < np; ++i) {
    const auto sep = options.separations[i];
    const auto data =
        Work(checkpoint, "theory/pair/" + std::to_string(i),
             "Computing local-frame pairs at separation " + std::to_string(sep),
             [&] { return Pairs(ops, fields, options, sep, rho0, increment_scale); });
    PutSlice(out, "pair_moments", np, i,
             {frames, nd, std::uint64_t(options.polar_bins + 1), azimuth_bins + 1,
              pair_moments.size()},
             data.at("pair_moments"));
    PutSlice(out, "pair_ratios", np, i, {frames, nd, pair_ratio_names.size(), nm},
             data.at("pair_ratios"));
    PutSlice(out, "pair_alignment_joint", np, i, {frames, nd, 2, ns, angle_bins},
             data.at("pair_alignment_joint"));
    if (options.structure_orders > 0) {
      const auto polar = std::uint64_t(options.polar_bins + 1);
      PutSlice(out, "pair_structure", np, i,
               {frames, polar, increment_names.size(),
                std::uint64_t(options.structure_orders + 2)},
               data.at("pair_structure"));
      PutSlice(out, "pair_increments", np, i,
               {frames, polar, increment_names.size(), 2, increment_bins + 2},
               data.at("pair_increments"));
    }
  }
}

MachConditioning::MachConditioning(const SpectralOperators &ops,
                                   const SnapshotFields &fields,
                                   const SnapshotOptions &options,
                                   const MhdDiagnostics &out)
    : ops_(ops), fields_(fields), options_(options), out_(out) {
  BandFields band(ops);
  for (const auto k : options.receivers) {
    receivers_.emplace_back("MHD conditioned receiver", 3 * ops.nr);
    const auto low = out.edges[k], high = out.edges[k + 1];
    // Exactly the same (lo, hi] convention as the transfer contractions.
    ops.Filter(fields.weighted_ft, receivers_.back(), low, high);
    receiver_mach_.emplace_back("MHD receiver Mach bins", 2, ops.nr);
    MakeMach(ops_, fields_, band, LogBins(options), options.OctaveForShell(k, out),
             receiver_mach_.back());
  }
  if (options.donor_scale) donor_mach_ = Mask("MHD donor Mach bins", 2, ops.nr);
}

void MachConditioning::Prepare(int donor) {
  PARTHENON_INSTRUMENT
  active_ = std::binary_search(options_.donors.begin(), options_.donors.end(), donor);
  use_donor_scale_ = active_ && options_.donor_scale;
  if (use_donor_scale_) {
    const auto R = options_.OctaveForShell(donor, out_);
    const auto K = options_.OctaveForShell(options_.receivers.front(), out_);
    if (R == K) {
      Kokkos::deep_copy(donor_mach_, receiver_mach_.front());
    } else {
      BandFields band(ops_);
      MakeMach(ops_, fields_, band, LogBins(options_), R, donor_mach_);
    }
  }
}

void MachConditioning::Record(Values &columns, const std::string &term,
                              const Field &rhs) const {
  if (!active_) return;
  PARTHENON_INSTRUMENT
  const auto n = ops_.nr;
  const int nb = options_.bins + 4;
  const auto rho = fields_.rho;
  Hist sums("MHD Mach-conditioned signed work", receivers_.size() * 4 * nb,
            work_moments.size());
  for (std::size_t k = 0; k < receivers_.size(); ++k) {
    const auto W = receivers_[k];
    const auto mr = receiver_mach_[k], mq = donor_mach_;
    const bool donor = k == 0 && use_donor_scale_;
    Kokkos::parallel_for(
        "MHD conditional transfer moments", Policy(0, n), KOKKOS_LAMBDA(std::size_t i) {
          const auto work = Dot(Read(W, i, n), Read(rhs, i, n));
          const double values[]{
              1.,         rho(i), work, Kokkos::max(0., work), Kokkos::min(0., work),
              work * work};
          for (int c = 0; c < 2; ++c) {
            const auto row = (k * 4 + c) * nb + mr(c, i);
            for (int j = 0; j < int(sizeof(values) / sizeof(*values)); ++j) {
              sums.Add(row, i, j, values[j]);
              if (donor) sums.Add((k * 4 + 2 + c) * nb + mq(c, i), i, j, values[j]);
            }
          }
        });
  }
  columns.emplace(work_prefix + term, sums.Reduce(false));
}

void MachConditioning::Place(MhdDiagnostics &out, const SnapshotOptions &options,
                             int donor, const std::string &term,
                             const std::vector<double> &values, int mediator) {
  const auto &donors = mediator < 0 ? options.donors : options.mediator_donors;
  const auto it = std::lower_bound(donors.begin(), donors.end(), donor);
  PARTHENON_REQUIRE_THROWS(it != donors.end() && *it == donor,
                           "Unexpected conditioned donor");
  const auto nd = donors.size();
  const auto iq = std::size_t(it - donors.begin());
  Shape shape{options.receivers.size(), 2, 2, std::uint64_t(options.bins + 4),
              work_moments.size()};
  if (mediator < 0) {
    PutSlice(out, "condition_" + term.substr(work_prefix.size()), nd, iq, shape, values);
  } else {
    const auto p =
        std::lower_bound(options.mediators.begin(), options.mediators.end(), mediator);
    PARTHENON_REQUIRE_THROWS(p != options.mediators.end() && *p == mediator,
                             "Unexpected conditioned mediator");
    const auto np = options.mediators.size();
    shape.insert(shape.begin(), nd);
    shape.insert(shape.begin(), np);
    const auto name =
        std::string(prefix) + "condition_mediator_" + term.substr(work_prefix.size());
    auto [dataset, fresh] =
        out.datasets.try_emplace(name, MhdDataset{std::move(shape), {}});
    if (fresh) dataset->second.values.resize(np * nd * values.size());
    const auto offset = ((p - options.mediators.begin()) * nd + iq) * values.size();
    std::copy(values.begin(), values.end(), dataset->second.values.begin() + offset);
  }
}

} // namespace energy_transfer
