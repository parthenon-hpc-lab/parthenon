// This file was made in part with generative AI.

#include "mhd_diagnostics.hpp"

#include "analysis_checkpoint.hpp"
#include "analysis_options.hpp"
#include "mhd_snapshot_diagnostics.hpp"
#include "transfer_terms.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <utility>

#include <Kokkos_Core.hpp>
#include <adios2.h>
#include <openPMD/openPMD.hpp>

#include "globals.hpp"
#include "parameter_input.hpp"
#include "utils/error_checking.hpp"
#include "utils/fft_manager.hpp"
#include "utils/instrument.hpp"

namespace energy_transfer {

std::vector<int> SelectShellIndices(const std::string &text, int count) {
  std::vector<int> result;
  if (text == "all") {
    result.resize(count);
    std::iota(result.begin(), result.end(), 0);
  } else {
    std::istringstream input(text);
    std::string token;
    while (std::getline(input, token, ',')) {
      std::size_t parsed = 0;
      const auto index = std::stoi(token, &parsed);
      PARTHENON_REQUIRE_THROWS(parsed == token.size() && index >= 0 && index < count,
                               "MHD shell index out of bounds");
      result.push_back(index);
    }
    std::sort(result.begin(), result.end());
    PARTHENON_REQUIRE_THROWS(std::adjacent_find(result.begin(), result.end()) ==
                                 result.end(),
                             "MHD shell selections must be unique");
  }
  return result;
}

namespace {

// Sum N quantities per shell with the weights of Parseval's theorem. Each work item
// visits every shell_lanes-th mode of a block and updates the shared sums only when the
// shell changes. The updates are distributed across many independent addresses.
constexpr int shell_shards = 256, shell_lanes = 32, shell_modes = 32;
using PartialSums = Kokkos::View<double ***, Kokkos::LayoutRight>;

template <int N, typename Function>
struct ShellSumKernel {
  SpectralGrid grid;
  Kokkos::View<int *> bins;
  PartialSums partial;
  Kokkos::Array<int, N> slots;
  double points;
  Function function;

  std::size_t WorkItems() const {
    constexpr std::size_t block = shell_lanes * shell_modes;
    return (bins.extent(0) + block - 1) / block * shell_lanes;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t item) const {
    const std::size_t first =
        item / shell_lanes * shell_lanes * shell_modes + item % shell_lanes;
    const int shard = item % shell_shards;
    double sums[N] = {};
    int current = -1;
    for (int m = 0; m < shell_modes; ++m) {
      const std::size_t p = first + m * shell_lanes;
      if (p >= bins.extent(0)) break;
      const int shell = bins(p);
      if (shell < 0) continue;
      if (shell != current) {
        Flush(current, shard, sums);
        current = shell;
      }
      const double weight = points * grid.Multiplicity(p);
      const Kokkos::Array<double, N> values = function(p);
      for (int i = 0; i < N; ++i)
        sums[i] += weight * values[i];
    }
    Flush(current, shard, sums);
  }

  KOKKOS_INLINE_FUNCTION void Flush(int shell, int shard, double (&sums)[N]) const {
    for (int i = 0; i < N; ++i) {
      if (shell >= 0 && slots[i] >= 0)
        Kokkos::atomic_add(&partial(slots[i], shell, shard), sums[i]);
      sums[i] = 0;
    }
  }
};

KOKKOS_INLINE_FUNCTION double RealProduct(const Complex &a, const Complex &b) {
  return double(a.real()) * b.real() + double(a.imag()) * b.imag();
}

// Shell sums of several quantities. Only the small array of partial sums is mirrored to
// the host.
class ShellSums {
 public:
  ShellSums(const SpectralOperators &ops, const std::vector<double> &edges)
      : ops(ops), count(edges.size() - 1),
        points(double(ops.geometry.grid.nx1) * ops.geometry.grid.nx2 *
               ops.geometry.grid.nx3),
        bin("MHD shell index", ops.nf) {
    InitializeBins(edges);
  }

  void InitializeBins(const std::vector<double> &edges) {
    Kokkos::View<double *> device_edges("MHD shell edges", edges.size());
    auto host = Kokkos::create_mirror_view(device_edges);
    std::copy(edges.begin(), edges.end(), host.data());
    Kokkos::deep_copy(device_edges, host);
    const auto grid = ops.geometry;
    const auto bins = bin;
    const auto total = count;
    Kokkos::parallel_for(
        "MHD bin lookup", Policy(0, ops.nf), KOKKOS_LAMBDA(std::size_t p) {
          const auto radius = grid.Radius(p);
          int shell = 0;
          while (shell < total && radius > device_edges(shell + 1))
            ++shell;
          bins(p) = radius > device_edges(0) && shell < total ? shell : -1;
        });
  }

  ShellMask Mask(int shell) const { return {bin.data(), shell}; }

  void Reset(int quantities) {
    if (int(partial.extent(0)) != quantities)
      partial = PartialSums("MHD shell partials", quantities, count, shell_shards);
    else
      Kokkos::deep_copy(partial, 0.0);
  }

  // Add function(mode) to the quantities given by slots. Negative slots are skipped.
  template <int N, typename Function>
  void Add(const Kokkos::Array<int, N> &slots, const Function &function) const {
    const ShellSumKernel<N, Function> kernel{ops.geometry, bin,    partial,
                                             slots,        points, function};
    Kokkos::parallel_for("MHD Parseval shell sums", Policy(0, kernel.WorkItems()),
                         kernel);
  }

  // Rank-local sums with the indices [quantity][shell]
  std::vector<std::vector<double>> Collect() const {
    PARTHENON_INSTRUMENT
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, partial);
    std::vector<std::vector<double>> out(host.extent(0), std::vector<double>(count));
    for (std::size_t i = 0; i < out.size(); ++i)
      for (int shell = 0; shell < count; ++shell)
        for (int shard = 0; shard < shell_shards; ++shard)
          out[i][shell] += host(i, shell, shard);
    return out;
  }

  const SpectralOperators &ops;
  int count;
  double points;

 private:
  Kokkos::View<int *> bin;
  PartialSums partial;
};

using Columns = AnalysisCheckpoint::Values;

void ReduceColumns(Columns &columns) {
  PARTHENON_INSTRUMENT
  // All ranks build the same ordered set of columns. Reduce one packed buffer
  // per work unit so it can be checkpointed before computing the next donor.
  std::vector<double> packed;
  packed.reserve(columns.size() * columns.begin()->second.size());
  for (const auto &[name, value] : columns)
    packed.insert(packed.end(), value.begin(), value.end());
  Sum(packed.data(), packed.size());
  auto item = packed.begin();
  for (auto &[name, value] : columns) {
    std::copy_n(item, value.size(), value.begin());
    item += value.size();
  }
}

// Insert the column of one donor into [block][receiver][donor] matrices.
void PlaceColumn(Columns &matrices, const std::string &name,
                 const std::vector<double> &column, std::size_t blocks, std::size_t block,
                 std::size_t donors, std::size_t donor) {
  const auto n = column.size();
  auto &matrix = matrices.try_emplace(name, blocks * n * donors, 0.).first->second;
  for (std::size_t k = 0; k < n; ++k)
    matrix[(block * n + k) * donors + donor] = column[k];
}

void PlacePair(MhdDiagnostics &out, const SnapshotOptions &options, Columns &matrices,
               const Columns &columns, int q) {
  for (const auto &[name, column] : columns) {
    if (name.starts_with("theory_work/"))
      MachConditioning::Place(out, options, q, name, column);
    else
      PlaceColumn(matrices, name, column, 1, 0, out.edges.size() - 1, q);
  }
}

std::string TriadKey(int p, int q) {
  return "mhd/triad/" + std::to_string(p) + "/" + std::to_string(q);
}

void PlaceTriad(MhdDiagnostics &out, const SnapshotOptions &options, Columns &matrices,
                const Columns &columns, std::size_t p, std::size_t q) {
  for (const auto &[name, column] : columns) {
    if (name.starts_with("theory_work/"))
      MachConditioning::Place(out, options, out.mediator_donors[q], name, column,
                              out.mediators[p]);
    else
      PlaceColumn(matrices, name, column, out.mediators.size(), p,
                  out.mediator_donors.size(), q);
  }
}

void AddEnergies(MhdDiagnostics &out, const std::string &name, std::vector<double> values,
                 double factor = 1.) {
  Sum(values.data(), values.size());
  for (auto &value : values)
    value *= factor;
  const auto size = values.size();
  out.datasets.emplace(name, MhdDataset{{size}, std::move(values)});
}

void ExportPairs(MhdDiagnostics &out, Columns matrices) {
  const int n = out.edges.size() - 1;
  for (auto &[name, value] : matrices) {
    std::vector<double> flux(n + 1), tendency(n);
    for (int k = 0; k < n; ++k) {
      for (int q = 0; q < n; ++q) {
        tendency[k] += value[k * n + q];
        for (int s = q + 1; s <= k; ++s)
          flux[s] += value[k * n + q];
      }
    }
    const auto size = static_cast<std::uint64_t>(n);
    out.datasets.emplace("mhd_" + name, MhdDataset{{size, size}, std::move(value)});
    out.datasets.emplace("mhd_rate_" + name, MhdDataset{{size}, std::move(tendency)});
    out.datasets.emplace("mhd_flux_" + name, MhdDataset{{size + 1}, std::move(flux)});
  }
}

void ExportTriads(MhdDiagnostics &out, Columns matrices) {
  for (auto &[name, value] : matrices)
    out.datasets.emplace("mhd_triad_" + name,
                         MhdDataset{{out.mediators.size(), out.edges.size() - 1,
                                     out.mediator_donors.size()},
                                    std::move(value)});
}

void ValidateInput(const SpectralOperators &ops, const Field &rho,
                   const Field &pressure) {
  int invalid = 0;
  Kokkos::parallel_reduce(
      "MHD field validation", Policy(0, ops.nr),
      KOKKOS_LAMBDA(std::size_t i, int &bad) {
        if (!Kokkos::isfinite(rho(i)) || rho(i) <= 0 || !Kokkos::isfinite(pressure(i)) ||
            pressure(i) <= 0)
          bad = 1;
      },
      Kokkos::Max<int>(invalid));
  PARTHENON_REQUIRE_THROWS(Maximum(invalid) <= 0,
                           "MHD analysis requires positive finite rho and p");
}

void FlowStatistics(MhdDiagnostics &out, const SpectralOperators &ops, const Field &rho,
                    const Field &u, const Field &pressure, Real gamma) {
  const auto n = ops.nr;
  double density = 0, density2 = 0, p = 0, mach2 = 0, supersonic = 0, max_mach2 = 0;
  Kokkos::parallel_reduce(
      "MHD flow statistics", Policy(0, n),
      KOKKOS_LAMBDA(std::size_t i, double &r, double &r2, double &pr, double &m2,
                    double &sup, double &max_m) {
        const auto local_rho = double(rho(i));
        const auto local_pressure = double(pressure(i));
        const auto vx = double(u(i)), vy = double(u(i + n)), vz = double(u(i + 2 * n));
        const auto local_m2 =
            local_rho * (vx * vx + vy * vy + vz * vz) / (double(gamma) * local_pressure);
        r += local_rho;
        r2 += local_rho * local_rho;
        pr += local_pressure;
        m2 += local_m2;
        sup += local_m2 > 1 ? 1. : 0.;
        if (local_m2 > max_m) max_m = local_m2;
      },
      density, density2, p, mach2, supersonic, Kokkos::Max<double>(max_mach2));
  double moments[]{density, density2, p, mach2, supersonic};
  Sum(moments, 5);
  const auto count =
      double(ops.geometry.grid.nx1) * ops.geometry.grid.nx2 * ops.geometry.grid.nx3;
  const auto mean = moments[0] / count;
  out.statistics["rho_mean"] = mean;
  out.statistics["rho_relative_rms"] =
      std::sqrt(std::max(0., moments[1] / count - mean * mean)) / mean;
  out.statistics["pressure_mean"] = moments[2] / count;
  out.statistics["sonic_mach_rms"] = std::sqrt(moments[3] / count);
  out.statistics["sonic_mach_max"] = std::sqrt(Maximum(max_mach2));
  out.statistics["supersonic_fraction"] = moments[4] / count;
}

void FourierStatistics(MhdDiagnostics &out, const SpectralOperators &ops,
                       const FourierField &u, const FourierField &b,
                       const std::string &suffix) {
  const auto grid = ops.geometry;
  const auto n = ops.nf;
  const bool has_magnetic_field = b.extent(0) > 0;
  double total = 0, longitudinal = 0, div_u = 0, div_b = 0;
  Kokkos::parallel_reduce(
      "MHD Fourier statistics", Policy(0, n),
      KOKKOS_LAMBDA(std::size_t p, double &t, double &l, double &du, double &db) {
        const auto k = grid.DerivativeMode(p);
        const auto weight = grid.Multiplicity(p);
        const auto k2 = double(k[0]) * k[0] + double(k[1]) * k[1] + double(k[2]) * k[2];
        Kokkos::complex<double> ku, kb;
        for (int i = 0; i < 3; ++i) {
          const auto up = u(p + i * n);
          ku += double(k[i]) * Kokkos::complex<double>(up.real(), up.imag());
          if (has_magnetic_field) {
            const auto bp = b(p + i * n);
            kb += double(k[i]) * Kokkos::complex<double>(bp.real(), bp.imag());
          }
          if (grid.Radius(p) > 0) t += weight * Kokkos::norm(up);
        }
        du += weight * Kokkos::norm(ku);
        db += weight * Kokkos::norm(kb);
        if (k2 > 0) l += weight * Kokkos::norm(ku) / k2;
      },
      total, longitudinal, div_u, div_b);
  double moments[]{total, longitudinal, div_u, div_b};
  Sum(moments, 4);
  out.statistics["longitudinal_velocity_fraction" + suffix] =
      moments[0] > 0 ? moments[1] / moments[0] : 0;
  out.statistics["div_u_rms" + suffix] = ops.scale * std::sqrt(moments[2]);
  if (has_magnetic_field)
    out.statistics["div_b_rms" + suffix] = ops.scale * std::sqrt(moments[3]);
}

} // namespace

namespace {

// Fields of the analyzed formulation. Spectra are computed at their first use and
// released when no remaining work needs them.
class AnalysisFields {
 public:
  // Velocity, magnetic field, W = sqrt(rho) u, S (internal energy), sqrt(rho), pressure,
  // density, and acceleration
  static constexpr std::array<char, 8> spectra{'u', 'B', 'W', 'S', 'r', 'p', 'd', 'a'};

  AnalysisFields(const SpectralOperators &operators, MhdDiagnostics &out,
                 const Field &rho, const Field &input_velocity,
                 const Field &input_magnetic, const Field &pressure,
                 const Field &acceleration, double density_fraction,
                 Real longitudinal_fraction, bool record_statistics, bool overwrite_input)
      : ops(operators), velocity(input_velocity), magnetic(input_magnetic),
        pressure(pressure), acceleration(acceleration), gm1(out.gamma - 1),
        root{rho.data(), out.statistics.at("rho_mean"), density_fraction} {
    PARTHENON_INSTRUMENT
    // Release() may discard these entries, but references to them stay valid.
    for (const char name : spectra)
      stored[name] = {};
    if (record_statistics)
      FourierStatistics(out, ops, Spectrum('u'), Spectrum('B'), "_input");
    if (longitudinal_fraction != 1) {
      const auto &ft = Spectrum('u');
      if (!overwrite_input) velocity = Field("MHD projected velocity", 3 * ops.nr);
      ops.Project(velocity, ft, longitudinal_fraction);
    }
    if (out.magnetic_projection) {
      const auto &ft = Spectrum('B');
      if (!overwrite_input) magnetic = Field("MHD projected magnetic field", 3 * ops.nr);
      ops.Project(magnetic, ft, 0);
    }
    if (!record_statistics) return;
    if (longitudinal_fraction != 1 || out.magnetic_projection)
      FourierStatistics(out, ops, Spectrum('u'), Spectrum('B'), "_analysis");
    out.statistics["pressure_dilatation"] = PressureDilatation();
  }

  double PressureDilatation() {
    const auto divergence = ops.scalar;
    const auto p = pressure;
    ops.Divergence(Spectrum('u'), divergence);
    double sum = 0;
    Kokkos::parallel_reduce(
        "MHD pressure dilatation", Policy(0, ops.nr),
        KOKKOS_LAMBDA(std::size_t i, double &total) {
          total += double(p(i)) * divergence(i);
        },
        sum);
    Sum(&sum, 1);
    return sum;
  }

  CellField Velocity() const { return {velocity.data(), ops.nr}; }
  CellField Magnetic() const { return {magnetic.data(), ops.nr}; }
  CellField Alfven() const {
    return {magnetic.data(), ops.nr, CellField::Weight::inverse_root, root};
  }
  // B (1/sqrt(rho) - 1/sqrt(<rho>))
  CellField AlfvenDeviation() const {
    return {magnetic.data(), ops.nr, CellField::Weight::inverse_root_deviation, root,
            InverseRootReference()};
  }
  CellField InternalEnergy() const {
    return {pressure.data(), ops.nr, CellField::Weight::internal_energy, {}, gm1};
  }
  Real InverseRootReference() const { return 1 / std::sqrt(root.mean); }

  // Spectrum of all components of a field. Overwrites ops.scalar.
  const FourierField &Spectrum(char name) {
    auto &ft = stored.at(name);
    const bool vector = name == 'u' || name == 'B' || name == 'W' || name == 'a';
    const auto &source = name == 'B' ? magnetic : name == 'a' ? acceleration : velocity;
    if (ft.extent(0) > 0 || (vector && source.extent(0) == 0)) return ft;
    const int components = vector ? 3 : 1;
    ft = FourierField(std::string("MHD spectrum ") + name, components * ops.nf);
    if (vector && name != 'W') {
      ops.Forward(source.data(), ft.data(), 3);
    } else if (name == 'p') {
      ops.Forward(pressure.data(), ft.data());
    } else if (name == 'r' || name == 'd') {
      Store(root, name == 'd');
      ops.Forward(ops.scalar.data(), ft.data());
    } else {
      const auto field =
          name == 'S' ? InternalEnergy()
                      : CellField{velocity.data(), ops.nr, CellField::Weight::root, root};
      for (int c = 0; c < components; ++c) {
        Store(field, c);
        ops.Forward(ops.scalar.data(), ft.data() + c * ops.nf);
      }
    }
    return ft;
  }

  void Release(char name) { stored.at(name) = {}; }

  // Spectra that the snapshot units and the conditioned work read
  static bool Snapshot(char name) {
    return name == 'u' || name == 'B' || name == 'W' || name == 'd' || name == 'a';
  }

  // Inputs of the snapshot units. The spectra and W are empty unless requested.
  SnapshotFields SnapshotInputs(const Field &rho, bool with_spectra, bool with_weighted) {
    if (with_spectra)
      for (const char name : spectra)
        if (Snapshot(name)) Spectrum(name);
    if (with_weighted && weighted.extent(0) == 0) {
      weighted = Field("MHD weighted velocity", 3 * ops.nr);
      const auto W = weighted, u = velocity;
      const auto r = root;
      const auto n = ops.nr;
      Kokkos::parallel_for(
          "MHD weighted velocity", Policy(0, 3 * n),
          KOKKOS_LAMBDA(std::size_t i) { W(i) = r(i % n) * u(i); });
    }
    return {rho,           velocity,       magnetic,       pressure,       acceleration,
            weighted,      stored.at('u'), stored.at('B'), stored.at('W'), stored.at('d'),
            stored.at('a')};
  }

  void Store(const CellField &field, int component) const {
    const auto out = ops.scalar.data();
    Kokkos::parallel_for(
        "MHD evaluate field", Policy(0, ops.nr),
        KOKKOS_LAMBDA(std::size_t p) { out[p] = field(p, component); });
  }

  void Store(const RootDensity &density, bool square) const {
    const auto out = ops.scalar.data();
    Kokkos::parallel_for(
        "MHD evaluate density", Policy(0, ops.nr), KOKKOS_LAMBDA(std::size_t p) {
          out[p] = square ? density.Square(p) : density(p);
        });
  }

  const SpectralOperators &ops;
  Field velocity, magnetic;
  const Field pressure, acceleration;
  const Real gm1;
  const RootDensity root;

 private:
  std::map<char, FourierField> stored;
  Field weighted;
};

// Mediating fields of the bilinear operators, either complete or of one shell
struct Mediators {
  CellField u, b, B, S;
  CellField b_deviation{};
  std::vector<Field> storage{};
};

// Evaluates the shell products of a plan. Vector fields are processed by component, so
// that the work arrays hold scalars and the donor fields need not be stored.
class ShellTransfers {
 public:
  ShellTransfers(const SpectralOperators &operators, MhdDiagnostics &out,
                 AnalysisFields &fields)
      : ops(operators), out(out), fields(fields), sums(ops, out.edges) {}

  Mediators FullMediators() const {
    return {fields.Velocity(), fields.Alfven(), fields.Magnetic(),
            fields.InternalEnergy(), fields.AlfvenDeviation()};
  }

  Mediators ShellMediators(const TransferPlan &plan, int shell) {
    PARTHENON_INSTRUMENT
    Mediators result;
    const auto mask = sums.Mask(shell);
    const auto filter = [&](const char *label, char spectrum, const CellField &source,
                            int components) -> CellField {
      const auto &field =
          result.storage.emplace_back(std::string(label), components * ops.nr);
      for (int c = 0; c < components; ++c) {
        const auto destination = field.data() + c * ops.nr;
        if (spectrum) {
          ops.Select(fields.Spectrum(spectrum).data() + c * ops.nf, mask, destination);
        } else {
          fields.Store(source, c);
          ops.Forward(ops.scalar.data(), ops.spectrum.data());
          ops.Select(ops.spectrum.data(), mask, destination);
        }
      }
      return {field.data(), ops.nr};
    };
    const auto needs = [&](const char *first, const char *second) {
      return plan.Needs(first) || plan.Needs(second);
    };
    if (needs(form::advect_u, form::conserve_u))
      result.u = filter("MHD U mediator", 0, fields.Velocity(), 3);
    if (needs(form::advect_b, form::conserve_b))
      result.b = filter("MHD Alfven mediator", 0, fields.Alfven(), 3);
    if (needs(form::magnetic_gradient, form::magnetic_compression))
      result.B = filter("MHD B mediator", 'B', {}, 3);
    if (needs(form::thermal_gradient, form::thermal_compression))
      result.S = filter("MHD S mediator", 'S', {}, 1);
    return result;
  }

  // Rank-local products of one donor shell with all receivers
  Columns Evaluate(const TransferPlan &plan, int q, const Mediators &mediators) {
    PARTHENON_INSTRUMENT
    const auto mask = sums.Mask(q);
    sums.Reset(plan.Products().size());
    for (const char donor : {'W', 'B', 'S', 'r'})
      if (plan.HasDonor(donor)) Transport(plan, donor, mask, mediators);
    if (plan.HasDonor('p')) {
      const auto source = fields.Spectrum('p').data();
      const auto selected = ops.spectrum.data();
      Kokkos::parallel_for(
          "MHD pressure shell", Policy(0, ops.nf), KOKKOS_LAMBDA(std::size_t p) {
            selected[p] = mask(p) ? source[p] : Complex{};
          });
      WeightedGradient(plan, form::pressure_gradient, 'p', -1);
    }
    if (plan.HasDonor('a')) {
      const auto force = ops.temporary.data(), work = ops.scalar.data();
      const auto root = fields.root;
      for (int c = 0; c < 3; ++c) {
        ops.Select(fields.Spectrum('a').data() + c * ops.nf, mask, force);
        Kokkos::parallel_for(
            "MHD forcing product", Policy(0, ops.nr),
            KOKKOS_LAMBDA(std::size_t p) { work[p] = root(p) * force[p]; });
        Contract(plan, form::forcing, 'a', c);
      }
    }
    Columns columns;
    const auto values = sums.Collect();
    for (std::size_t i = 0; i < values.size(); ++i)
      columns.emplace(plan.Products()[i].Name(), values[i]);
    return columns;
  }

  // Work per cell conditioned on the local Mach number. This needs the right-hand sides
  // in real space, including the conservative form of the advection.
  void ConditionedWork(const TransferPlan &plan, int q, const Mediators &m,
                       bool tension_only, const MachConditioning &conditioning,
                       Columns &columns) {
    if (!conditioning.Active()) return;
    PARTHENON_INSTRUMENT
    const auto mask = sums.Mask(q);
    const auto nr = ops.nr, nf = ops.nf;
    const Field rhs("MHD conditioned right-hand side", 3 * nr);
    const auto work = ops.scalar.data(), field = ops.temporary.data();
    const auto root = fields.root;
    const auto gradient = [&](Real factor, const ShellMask &modes,
                              const Complex *source) {
      for (int c = 0; c < 3; ++c)
        ops.Derivative(source, c, rhs.data() + c * nr, modes);
      DivideByRoot(rhs, factor);
    };
    if (plan.Selected("UU") && !tension_only) {
      const auto source = fields.Spectrum('W').data();
      for (int c = 0; c < 3; ++c) {
        const auto target = rhs.data() + c * nr;
        ops.Advect(source + c * nf, {{{m.u, target}}}, 1, mask);
        ops.Select(source + c * nf, mask, field);
        ops.Conserve(m.u, field);
        ops.Backward(ops.inverse.data(), work);
        Kokkos::parallel_for(
            "MHD skew form", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
              target[p] = Real(-0.5) * (target[p] + work[p]);
            });
      }
      conditioning.Record(columns, "UU", rhs);
    }
    if (plan.Selected("BUT")) {
      for (int c = 0; c < 3; ++c)
        ops.Advect(fields.Spectrum('B').data() + c * nf, {{{m.b, rhs.data() + c * nr}}},
                   1, mask);
      conditioning.Record(columns, "BUT", rhs);
    }
    if (tension_only) return;
    if (plan.Selected("BUPbb")) {
      const auto product = Scratch("MHD gradient source");
      for (int c = 0; c < 3; ++c) {
        ops.Select(fields.Spectrum('B').data() + c * nf, mask, field);
        AddProduct(m.B, c, field, product);
      }
      ops.Forward(product, ops.spectrum.data());
      gradient(-0.5, {}, ops.spectrum.data());
      conditioning.Record(columns, "BUPbb", rhs);
    }
    if (plan.Selected("PU")) {
      gradient(-1, mask, fields.Spectrum('p').data());
      conditioning.Record(columns, "PU", rhs);
    }
  }

  void ExportMagneticHelicities() {
    PARTHENON_INSTRUMENT
    const auto f = ops.nf;
    const auto grid = ops.geometry;
    const auto scale = ops.scale;
    const auto U = fields.Spectrum('u'), B = fields.Spectrum('B');
    sums.Reset(2);
    sums.Add<2>(
        {0, 1}, KOKKOS_LAMBDA(const std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          const Real k2 = Real(k[0]) * k[0] + Real(k[1]) * k[1] + Real(k[2]) * k[2];
          Kokkos::Array<double, 2> values{0, 0};
          for (int d = 0; d < 3; ++d) {
            const auto b = B(p + d * f);
            values[0] += RealProduct(b, U(p + d * f));
            if (!(k2 > 0)) continue;
            // Periodic Coulomb-gauge vector potential of the nonzero, resolved modes
            const int j = (d + 1) % 3, l = (d + 2) % 3;
            values[1] +=
                RealProduct(Complex(0, 1 / (scale * k2)) *
                                (Real(k[j]) * B(p + l * f) - Real(k[l]) * B(p + j * f)),
                            b);
          }
          return values;
        });
    const auto values = sums.Collect();
    AddEnergies(out, "mhd_cross_helicity", values[0]);
    AddEnergies(out, "mhd_magnetic_helicity", values[1]);
  }

  // Energies of the fields that the selected transfers use
  void ExportEnergies(bool kinetic, bool magnetic, bool internal, bool density) {
    PARTHENON_INSTRUMENT
    const auto f = ops.nf;
    if (kinetic || magnetic) {
      const auto W = kinetic ? fields.Spectrum('W') : FourierField{};
      const auto B = magnetic ? fields.Spectrum('B') : FourierField{};
      sums.Reset(3);
      sums.Add<3>(
          {0, 1, 2}, KOKKOS_LAMBDA(const std::size_t p) {
            Kokkos::Array<double, 3> values{0, 0, 0};
            for (int d = 0; d < 3; ++d) {
              const auto w = kinetic ? W(p + d * f) : Complex{};
              const auto b = magnetic ? B(p + d * f) : Complex{};
              values[0] += RealProduct(w, w);
              values[1] += RealProduct(b, b);
              values[2] += RealProduct(w, b);
            }
            return values;
          });
      const auto values = sums.Collect();
      const auto &w = values[0], &b = values[1], &cross = values[2];
      if (kinetic) AddEnergies(out, "mhd_energy_u", w, 0.5);
      if (magnetic) AddEnergies(out, "mhd_energy_b", b, 0.5);
      if (kinetic && magnetic) {
        auto plus = w, minus = w, residual = w;
        for (int k = 0; k < sums.count; ++k) {
          plus[k] = (w[k] + b[k] + 2 * cross[k]) / 4;
          minus[k] = (w[k] + b[k] - 2 * cross[k]) / 4;
          residual[k] = (w[k] - b[k]) / 2;
        }
        AddEnergies(out, "mhd_energy_plus", std::move(plus));
        AddEnergies(out, "mhd_energy_minus", std::move(minus));
        AddEnergies(out, "mhd_residual_energy", std::move(residual));
        AddEnergies(out, "mhd_weighted_cross_helicity", cross);
      }
    }
    if (internal) ExportPower("mhd_energy_internal", fields.Spectrum('S'), 0.5);
    if (density) {
      ExportPower("mhd_mass_spectrum", fields.Spectrum('r'), 1.);
      fields.Store(fields.root, true);
      ops.Forward(ops.scalar.data(), ops.spectrum.data());
      ExportPower("mhd_density_power", ops.spectrum, 1.);
    }
  }

  void ExportPower(const std::string &name, const FourierField &field, double factor) {
    sums.Reset(1);
    sums.Add<1>(
        {0}, KOKKOS_LAMBDA(const std::size_t p) {
          return Kokkos::Array<double, 1>{RealProduct(field(p), field(p))};
        });
    AddEnergies(out, name, sums.Collect()[0], factor);
  }

  // Shell rates of the explicit terms of the solver. The stress uses the kinematic
  // viscosity nu, i.e., nu rho (d_i u_j + d_j u_i - 2/3 delta_ij div u), and the
  // resistive term is the curl of eta curl B. A cleaning field psi of the GLM-MHD
  // equations adds -grad(psi) to the induction equation. The rates for unit
  // coefficients are always stored, because they turn a measured energy loss into
  // an effective viscosity or resistivity.
  void ExportExplicitTerms(double nu, double eta, const Field &psi) {
    PARTHENON_INSTRUMENT
    const auto nr = ops.nr, nf = ops.nf;
    const auto grid = ops.geometry;
    const auto scale = ops.scale;
    const auto root = fields.root;
    const auto store = [&](const std::string &name, const std::vector<double> &values,
                           double sign, double coefficient) {
      AddEnergies(out, "mhd_rate_" + name + "_unit", values, sign);
      if (coefficient > 0)
        AddEnergies(out, "mhd_rate_" + name, values, sign * coefficient);
    };
    {
      const auto &u = fields.Spectrum('u');
      const Field div("MHD velocity divergence", nr);
      const FourierField force("MHD viscous force spectrum", nf);
      const auto stress = ops.scalar, du = ops.temporary;
      ops.Divergence(u, div);
      sums.Reset(1);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          ops.Derivative(u.data() + i * nf, j, stress.data());
          if (i != j) ops.Derivative(u.data() + j * nf, i, du.data());
          Kokkos::parallel_for(
              "MHD viscous stress", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
                const Real strain =
                    i == j ? 2 * stress(p) - Real(2. / 3.) * div(p) : stress(p) + du(p);
                stress(p) = root.Square(p) * strain;
              });
          ops.Forward(stress.data(), ops.spectrum.data());
          ops.AddDerivative(ops.spectrum.data(), j, force.data(), j == 0);
        }
        ops.Backward(force.data(), stress.data());
        Kokkos::parallel_for(
            "MHD weighted viscous force", Policy(0, nr),
            KOKKOS_LAMBDA(std::size_t p) { stress(p) /= root(p); });
        ops.Forward(stress.data(), force.data());
        const auto W = fields.Spectrum('W').data() + i * nf;
        sums.Add<1>(
            {0}, KOKKOS_LAMBDA(const std::size_t p) {
              return Kokkos::Array<double, 1>{RealProduct(force(p), W[p])};
            });
      }
      store("viscous", sums.Collect()[0], 1., nu);
    }
    if (out.IsHydro()) return;
    const auto B = fields.Spectrum('B');
    sums.Reset(1);
    sums.Add<1>(
        {0}, KOKKOS_LAMBDA(const std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          Kokkos::Array<double, 1> value{0};
          for (int d = 0; d < 3; ++d) {
            const int j = (d + 1) % 3, l = (d + 2) % 3;
            const auto curl =
                scale * (Real(k[j]) * B(p + l * nf) - Real(k[l]) * B(p + j * nf));
            value[0] += RealProduct(curl, curl);
          }
          return value;
        });
    store("resistive", sums.Collect()[0], -1., eta);
    if (psi.extent(0) == 0) return;
    const auto potential = ops.spectrum;
    ops.Forward(psi.data(), potential.data());
    sums.Reset(1);
    sums.Add<1>(
        {0}, KOKKOS_LAMBDA(const std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          Kokkos::Array<double, 1> value{0};
          for (int d = 0; d < 3; ++d)
            value[0] +=
                RealProduct(Complex(0, scale * k[d]) * potential(p), B(p + d * nf));
          return value;
        });
    AddEnergies(out, "mhd_rate_cleaning", sums.Collect()[0], -1.);
  }

  // All forms of one donor field. A vector is processed by component c with the donor
  // X_c in ops.temporary.
  void Transport(const TransferPlan &plan, char donor, const ShellMask &mask,
                 const Mediators &m) {
    PARTHENON_INSTRUMENT
    const auto nr = ops.nr, nf = ops.nf;
    const auto needs = [&](const std::string &name) { return plan.Needs(name, donor); };
    const bool vector = donor == 'W' || donor == 'B';
    const auto work = ops.scalar.data(), x = ops.temporary.data();

    // The first destination is ops.scalar, so one velocity needs no further array.
    std::vector<std::string> advections;
    Kokkos::Array<Advection, 3> targets{};
    const std::array<std::pair<std::string, const CellField *>, 3> velocities{
        {{form::advect_u, &m.u},
         {form::advect_b, &m.b},
         {std::string(form::advect_b) + form::deviation, &m.b_deviation}}};
    for (const auto &[name, velocity] : velocities) {
      if (!needs(name)) continue;
      const auto i = advections.size();
      targets[i] = {*velocity,
                    i == 0 ? work : Scratch("MHD advection " + std::to_string(i))};
      advections.push_back(name);
    }
    const int count = advections.size();

    const std::string gradient =
        vector ? form::magnetic_gradient : form::thermal_gradient;
    const bool has_gradient = needs(gradient) || needs(gradient + form::deviation);
    const bool compress = needs(form::magnetic_compression),
               heat = needs(form::thermal_compression);
    const std::array<std::pair<const char *, const CellField *>, 2> conserved{
        {{form::conserve_u, &m.u}, {form::conserve_b, &m.b}}};
    const std::array<std::pair<const char *, const Real *>, 2> dilated{
        {{form::dilate_u, needs(form::dilate_u) ? DivU() : nullptr},
         {form::dilate_b, needs(form::dilate_b) ? DivB() : nullptr}}};
    const bool needs_field = has_gradient || compress || heat ||
                             needs(form::conserve_u) || needs(form::conserve_b) ||
                             needs(form::dilate_u) || needs(form::dilate_b);
    const auto source = fields.Spectrum(donor).data();
    const auto product = has_gradient ? Scratch("MHD gradient source") : nullptr;
    if (compress || heat) ReserveDivergence();

    for (int c = 0; c < (vector ? 3 : 1); ++c) {
      if (count > 0) {
        ops.Advect(source + c * nf, targets, count, mask);
        for (int i = 0; i < count; ++i)
          Contract(plan, advections[i], donor, c, targets[i].destination);
      }
      if (!needs_field) continue;
      ops.Select(source + c * nf, mask, x);
      for (const auto &[name, velocity] : conserved) {
        if (!needs(name)) continue;
        ops.Conserve(*velocity, x);
        ContractSpectrum(plan, name, donor, c);
      }
      for (const auto &[name, dilation] : dilated) {
        if (!needs(name)) continue;
        const auto div = dilation;
        Kokkos::parallel_for(
            "MHD product rule compression", Policy(0, nr),
            KOKKOS_LAMBDA(std::size_t p) { work[p] = x[p] * div[p]; });
        Contract(plan, name, donor, c);
      }
      if (has_gradient) AddProduct(vector ? m.B : m.S, c, x, product);
      if (compress || heat) {
        const auto root = fields.root;
        Kokkos::parallel_for(
            "MHD recover donor velocity", Policy(0, nr),
            KOKKOS_LAMBDA(std::size_t p) { work[p] = x[p] / root(p); });
        ops.Forward(work, ops.spectrum.data());
        ops.AddDerivative(ops.spectrum.data(), c, divergence_ft.data(), c == 0);
      }
    }
    const Real half_gm1 = fields.gm1 / 2;
    if (has_gradient) {
      ops.Forward(product, ops.spectrum.data());
      WeightedGradient(plan, gradient, donor, vector ? Real(-0.5) : -half_gm1);
    }
    if (compress || heat) {
      ops.Backward(divergence_ft.data(), x);
      const auto scale_product = [&](const char *name, const CellField &field,
                                     Real factor, int components) {
        for (int c = 0; c < components; ++c) {
          StoreProduct(field, c, x, factor);
          Contract(plan, name, donor, c);
        }
      };
      if (compress) scale_product(form::magnetic_compression, m.B, -0.5, 3);
      if (heat) scale_product(form::thermal_compression, m.S, -half_gm1, 1);
    }
  }

  // Contract factor grad(phi)/r, given the spectrum of phi in ops.spectrum.
  void WeightedGradient(const TransferPlan &plan, const std::string &name, char donor,
                        Real factor) {
    PARTHENON_INSTRUMENT
    const auto derivative = ops.temporary.data(), work = ops.scalar.data();
    const auto root = fields.root;
    const Real reference = fields.InverseRootReference();
    for (int c = 0; c < 3; ++c) {
      ops.Derivative(ops.spectrum.data(), c, derivative);
      for (const bool deviation : {false, true}) {
        const auto variant = deviation ? name + form::deviation : name;
        if (!plan.Needs(variant, donor)) continue;
        const Real offset = deviation ? reference : 0;
        Kokkos::parallel_for(
            "MHD pressure gradient weighting", Policy(0, ops.nr),
            KOKKOS_LAMBDA(std::size_t p) {
              work[p] = factor * (1 / root(p) - offset) * derivative[p];
            });
        Contract(plan, variant, donor, c);
      }
    }
  }

  // Set or add the product of a mediator component with a scalar field.
  void AddProduct(const CellField &field, int c, const Real *x, Real *sum) const {
    Kokkos::parallel_for(
        "MHD pressure product", Policy(0, ops.nr), KOKKOS_LAMBDA(std::size_t p) {
          const Real value = field(p, c) * x[p];
          sum[p] = c == 0 ? value : sum[p] + value;
        });
  }

  void StoreProduct(const CellField &field, int c, const Real *x, Real factor) const {
    const auto work = ops.scalar.data();
    Kokkos::parallel_for(
        "MHD compression product", Policy(0, ops.nr),
        KOKKOS_LAMBDA(std::size_t p) { work[p] = factor * field(p, c) * x[p]; });
  }

  void DivideByRoot(const Field &field, Real factor) const {
    const auto root = fields.root;
    const auto n = ops.nr;
    Kokkos::parallel_for(
        "MHD divide by root density", Policy(0, 3 * n),
        KOKKOS_LAMBDA(std::size_t i) { field(i) *= factor / root(i % n); });
  }

  // Transform component c of a right-hand side and contract it with the receivers.
  void Contract(const TransferPlan &plan, const std::string &name, char donor, int c,
                const Real *rhs = nullptr) {
    ops.Forward(rhs ? rhs : ops.scalar.data(), ops.inverse.data());
    ContractSpectrum(plan, name, donor, c);
  }

  // Contract component c of a right-hand side in ops.inverse.
  void ContractSpectrum(const TransferPlan &plan, const std::string &name, char donor,
                        int c) {
    Kokkos::Array<const Complex *, 2> receivers{nullptr, nullptr};
    Kokkos::Array<int, 2> slots{-1, -1};
    int count = 0;
    for (const char receiver : {'W', 'B', 'S', 'r'}) {
      const int slot = plan.Find(name, donor, receiver);
      if (slot < 0) continue;
      PARTHENON_REQUIRE(count < 2, "Too many receivers of a shell product");
      receivers[count] = fields.Spectrum(receiver).data() + c * ops.nf;
      slots[count++] = slot;
    }
    const auto rhs = ops.inverse.data();
    sums.Add<2>(
        slots, KOKKOS_LAMBDA(const std::size_t p) {
          Kokkos::Array<double, 2> values{0, 0};
          for (int i = 0; i < count; ++i)
            values[i] = RealProduct(rhs[p], receivers[i][p]);
          return values;
        });
  }

 private:
  // Persistent scalar work arrays, allocated at their first use
  Real *Scratch(const std::string &label) {
    auto &field = scratch[label];
    if (field.extent(0) == 0) field = Field(label, ops.nr);
    return field.data();
  }

  const Real *DivU() { return DivergenceOf("MHD div velocity", fields.Velocity()); }
  const Real *DivB() { return DivergenceOf("MHD div Alfven velocity", fields.Alfven()); }

  const Real *DivergenceOf(const std::string &label, const CellField &field) {
    if (const auto it = scratch.find(label); it != scratch.end())
      return it->second.data();
    const auto result = Scratch(label);
    for (int d = 0; d < 3; ++d) {
      fields.Store(field, d);
      ops.Forward(ops.scalar.data(), ops.spectrum.data());
      ops.AddDerivative(ops.spectrum.data(), d, ops.inverse.data(), d == 0);
    }
    ops.Backward(ops.inverse.data(), result);
    return result;
  }

  void ReserveDivergence() {
    if (divergence_ft.extent(0) == 0)
      divergence_ft = FourierField("MHD divergence spectrum", ops.nf);
  }

  const SpectralOperators &ops;
  MhdDiagnostics &out;
  AnalysisFields &fields;
  ShellSums sums;
  std::map<std::string, Field> scratch;
  FourierField divergence_ft;
};

} // namespace

MhdDiagnostics AnalyzeMhd(parthenon::ParameterInput &input, parthenon::FFTManager &fft,
                          const Field &rho, const Field &velocity, const Field &magnetic,
                          const Field &pressure, const Field &acceleration,
                          const Field &psi, const std::vector<double> &edges, Real length,
                          Real gamma, AnalysisCheckpoint &checkpoint,
                          bool transfers_enabled, bool mediators_enabled,
                          bool overwrite_input) {
  PARTHENON_INSTRUMENT
  Kokkos::Timer timer;
  MhdDiagnostics out;
  out.formulation = input.GetOrAddString(
      theory_block, "formulation", "compressible",
      std::vector<std::string>{"compressible", "frozen_density", "incompressible"});
  const bool hydro = input.GetString(input_block, "physics") == "hydro";
  PARTHENON_REQUIRE_THROWS(!hydro || out.formulation == "compressible",
                           "Hydro supports the compressible formulation");
  out.mode = hydro ? "hydro" : out.formulation;
  out.magnetic_projection =
      out.formulation == "incompressible" ||
      input.GetOrAddBoolean(theory_block, "project_magnetic", false);
  out.include_mean = input.GetOrAddBoolean(theory_block, "include_mean", true);
  out.include_overflow = input.GetOrAddBoolean(theory_block, "include_overflow", true);
  PARTHENON_REQUIRE_THROWS(!hydro || !out.magnetic_projection,
                           "Hydro analysis cannot use magnetic projection");
  const double viscosity = input.GetOrAddReal(input_block, "viscosity", 0.,
                                              "Kinematic viscosity of the simulation");
  const double resistivity = input.GetOrAddReal(input_block, "resistivity", 0.,
                                                "Magnetic diffusivity of the simulation");
  PARTHENON_REQUIRE_THROWS(std::isfinite(viscosity) && viscosity >= 0 &&
                               std::isfinite(resistivity) && resistivity >= 0 &&
                               !(hydro && resistivity > 0),
                           "analysis/input/viscosity and resistivity must be finite and "
                           "non-negative, and hydro has no resistivity");
  out.resolution = fft.GetKernelHelper().nx1;
  out.box_length = length;
  out.gamma = gamma;

  const int stride = input.GetOrAddInteger(theory_block, "shell_stride", 1);
  PARTHENON_REQUIRE_THROWS(stride > 0, "mhd_shell_stride must be positive");
  out.edges.push_back(edges.front());
  for (std::size_t i = stride; i + 1 < edges.size(); i += stride)
    out.edges.push_back(edges[i]);
  out.edges.push_back(edges.back());
  if (out.include_mean) {
    out.edges.front() = 0;
    out.edges.insert(out.edges.begin(), -1);
  }
  const auto max_k = std::sqrt(3.) * (out.resolution / 2);
  if (out.include_overflow) {
    const auto bump = std::nextafter(max_k, std::numeric_limits<double>::infinity());
    // Treat roundoff around the grid corner as a single edge.
    if (out.edges.back() < max_k - 4 * max_k * std::numeric_limits<double>::epsilon()) {
      out.edges.push_back(bump);
    } else {
      out.edges.back() = std::max(out.edges.back(), bump);
    }
  }
  const auto n = out.edges.size() - 1;
  if (mediators_enabled)
    out.mediators =
        SelectShellIndices(input.GetOrAddString(mediators_block, "shells", "all"), n);
  if (!out.mediators.empty()) {
    out.mediator_donors =
        SelectShellIndices(input.GetOrAddString(mediators_block, "donors", "all"), n);
    PARTHENON_REQUIRE_THROWS(!out.mediator_donors.empty(),
                             "Select at least one MHD donor shell");
  }
  const double density_fraction =
      out.formulation == "compressible"
          ? input.GetOrAddReal(theory_block, "density_fraction", 1.)
          : 0.;
  const Real longitudinal_fraction =
      out.formulation == "incompressible"
          ? 0.
          : input.GetOrAddReal(theory_block, "longitudinal_fraction", 1.);
  PARTHENON_REQUIRE_THROWS(density_fraction >= 0 && density_fraction <= 1 &&
                               longitudinal_fraction >= 0 && longitudinal_fraction <= 1,
                           "MHD density and longitudinal fractions must be in [0,1]");
  TransferPlan pairs, triads;
  if (transfers_enabled)
    pairs = TransferPlan::Pairs(input, out, acceleration.extent(0) > 0);
  if (!out.mediators.empty()) triads = TransferPlan::Triads(input, out);
  out.pressure_donors = pairs.pressure_donors;
  if (triads.elsasser)
    out.descriptions["mhd_elsasser_mediator_terms"] =
        "cascade uses u_P minus polarity*b_P; coupling uses b_P";
  SnapshotOptions snapshot(input, out, transfers_enabled);
  PARTHENON_REQUIRE_THROWS(snapshot.receivers.empty() || pairs.Selected("UU") ||
                               pairs.Selected("BUT") || pairs.Selected("BUPbb") ||
                               pairs.Selected("PU"),
                           "theory/conditioned_work requires one of the transfers UU, "
                           "BUT, BUPbb, or PU");
  const auto *setup = checkpoint.FindRestored("mhd/setup");
  if (setup) {
    for (const auto &[name, values] : *setup) {
      if (name.starts_with("stat/"))
        out.statistics.emplace(name.substr(5), values.at(0));
      else
        out.datasets.emplace(name, MhdDataset{{values.size()}, values});
    }
  }

  Columns pair_products, triad_products;
  bool donor_work = false;
  for (std::size_t q = 0; transfers_enabled && q < n; ++q) {
    const auto *saved = checkpoint.FindRestored("mhd/donor/" + std::to_string(q));
    if (saved)
      PlacePair(out, snapshot, pair_products, *saved, q);
    else
      donor_work = true;
  }
  bool mediator_work = false;
  for (std::size_t p = 0; p < out.mediators.size(); ++p) {
    for (std::size_t q = 0; q < out.mediator_donors.size(); ++q) {
      const auto *saved =
          checkpoint.FindRestored(TriadKey(out.mediators[p], out.mediator_donors[q]));
      if (saved)
        PlaceTriad(out, snapshot, triad_products, *saved, p, q);
      else
        mediator_work = true;
    }
  }

  if (!setup || donor_work || mediator_work || snapshot.enabled) {
    checkpoint.Report("Preparing MHD spectral fields", true);
    SpectralOperators ops(fft, length);
    if (!setup) {
      ValidateInput(ops, rho, pressure);
      out.statistics["viscosity"] = viscosity;
      out.statistics["resistivity"] = resistivity;
      out.statistics["density_fraction"] = density_fraction;
      out.statistics["longitudinal_fraction"] = longitudinal_fraction;
      FlowStatistics(out, ops, rho, velocity, pressure, gamma);
    }
    AnalysisFields fields(ops, out, rho, velocity, magnetic, pressure, acceleration,
                          density_fraction, longitudinal_fraction, !setup,
                          overwrite_input);
    if (snapshot.enabled) snapshot.SetFieldFloor(ops, fields.magnetic, out);
    // Keep only the spectra that the next step uses. Others are computed again if a
    // later step needs them, because a few FFTs cost less than the memory.
    const auto release = [&](bool pairs_left, bool triads_left) {
      const bool transfers_left = pairs_left || triads_left;
      const bool snapshot_next =
          transfers_left ? !snapshot.receivers.empty() : snapshot.NeedsSpectra();
      for (const char field : AnalysisFields::spectra) {
        const bool used = (pairs_left && pairs.Uses(field)) ||
                          (triads_left && triads.Uses(field)) ||
                          (snapshot_next && AnalysisFields::Snapshot(field));
        if (!used) fields.Release(field);
      }
    };
    std::optional<ShellTransfers> transfers;
    if (donor_work || mediator_work ||
        (!setup && (transfers_enabled || !out.mediators.empty())))
      transfers.emplace(ops, out, fields);
    if (!setup) {
      if (transfers) {
        checkpoint.Report(out.IsHydro() ? "Computing hydro shell energies"
                                        : "Computing MHD shell energies and helicities",
                          true);
        const auto uses = [&](char field) {
          return pairs.Uses(field) || triads.Uses(field);
        };
        if (uses('B')) transfers->ExportMagneticHelicities();
        if (pairs.dissipation)
          transfers->ExportExplicitTerms(viscosity, resistivity, psi);
        release(donor_work, mediator_work);
        transfers->ExportEnergies(uses('W'), uses('B'), uses('S'), uses('r'));
      }
      out.statistics["setup_seconds"] = Maximum(timer.seconds());
      Columns values;
      for (const auto &[name, value] : out.statistics)
        values.emplace("stat/" + name, std::vector<double>{value});
      for (const auto &[name, dataset] : out.datasets)
        values.emplace(name, dataset.values);
      checkpoint.Save("mhd/setup", std::move(values));
    }
    release(donor_work, mediator_work);
    bool condition_work = false;
    for (const auto q : snapshot.donors)
      condition_work |= !checkpoint.FindRestored("mhd/donor/" + std::to_string(q));
    for (const auto p : snapshot.mediators)
      for (const auto q : snapshot.mediator_donors)
        condition_work |= !checkpoint.FindRestored(TriadKey(p, q));
    std::unique_ptr<MachConditioning> conditioning;
    if (condition_work) {
      checkpoint.Report("Preparing Mach-conditioned receiver shells", true);
      conditioning = std::make_unique<MachConditioning>(
          ops, fields.SnapshotInputs(rho, true, false), snapshot, out);
    }
    timer.reset();
    if (donor_work) {
      checkpoint.Report(out.IsHydro() ? "Computing hydro donor columns"
                                      : "Computing MHD and Elsasser donor columns",
                        true);
      const auto mediators = transfers->FullMediators();
      for (std::size_t q = 0; q < n; ++q) {
        const auto key = "mhd/donor/" + std::to_string(q);
        if (checkpoint.FindRestored(key)) continue;
        checkpoint.Report("MHD donor " + std::to_string(q + 1) + "/" + std::to_string(n));
        PARTHENON_INSTRUMENT_REGION("Donor column")
        auto columns = transfers->Evaluate(pairs, q, mediators);
        if (conditioning) {
          conditioning->Prepare(q);
          transfers->ConditionedWork(pairs, q, mediators, false, *conditioning, columns);
        }
        ReduceColumns(columns);
        PlacePair(out, snapshot, pair_products, columns, q);
        checkpoint.Save(key, std::move(columns));
      }
    }
    if (snapshot.mediators.empty()) conditioning.reset();
    out.statistics["transfer_seconds"] = Maximum(timer.seconds());
    timer.reset();
    release(false, mediator_work);
    if (mediator_work) {
      PARTHENON_INSTRUMENT_REGION("Mediators")
      checkpoint.Report("Computing MHD mediator transfers", true);
      for (std::size_t p = 0; p < out.mediators.size(); ++p) {
        const bool conditional =
            conditioning &&
            std::binary_search(snapshot.mediators.begin(), snapshot.mediators.end(),
                               out.mediators[p]);
        std::optional<Mediators> mediators;
        for (std::size_t q = 0; q < out.mediator_donors.size(); ++q) {
          const auto donor = out.mediator_donors[q];
          const auto key = TriadKey(out.mediators[p], donor);
          if (checkpoint.FindRestored(key)) continue;
          checkpoint.Report("MHD mediator " + std::to_string(p + 1) + "/" +
                            std::to_string(out.mediators.size()) + ", donor " +
                            std::to_string(q + 1) + "/" +
                            std::to_string(out.mediator_donors.size()));
          if (!mediators) mediators = transfers->ShellMediators(triads, out.mediators[p]);
          auto columns = transfers->Evaluate(triads, donor, *mediators);
          if (conditional) {
            conditioning->Prepare(donor);
            transfers->ConditionedWork(triads, donor, *mediators, true, *conditioning,
                                       columns);
          }
          ReduceColumns(columns);
          PlaceTriad(out, snapshot, triad_products, columns, p, q);
          checkpoint.Save(key, std::move(columns));
        }
      }
    }
    conditioning.reset();
    transfers.reset();
    release(false, false);
    out.statistics["mediator_seconds"] = Maximum(timer.seconds());
    if (snapshot.enabled)
      AnalyzeSnapshot(ops,
                      fields.SnapshotInputs(rho, snapshot.NeedsSpectra(),
                                            !snapshot.local_windows.empty()),
                      snapshot, out, checkpoint);
  } else {
    out.statistics["transfer_seconds"] = 0;
    out.statistics["mediator_seconds"] = 0;
  }
  if (transfers_enabled) ExportPairs(out, pairs.Assemble(pair_products, n, n));
  if (!out.mediators.empty())
    ExportTriads(out, triads.Assemble(triad_products, n, out.mediator_donors.size()));
  return out;
}

void WriteLowPass(parthenon::FFTManager &fft, int resolution, Real cutoff,
                  const std::string &filename, const std::string &source,
                  const Field &rho, const Field &velocity, const Field &magnetic,
                  const Field &pressure, const Field &acceleration, double length,
                  double gamma, double time, const SnapshotIdentity &identity,
                  const std::string &signature, AnalysisCheckpoint &checkpoint) {
  PARTHENON_INSTRUMENT
  SpectralOperators ops(fft, length);
  const auto grid = ops.geometry;
  const auto nx = grid.grid.nx1;
  PARTHENON_REQUIRE_THROWS(
      resolution > 0 && resolution < nx && nx % resolution == 0,
      "low_pass_resolution must be a proper divisor of the input resolution");
  PARTHENON_REQUIRE_THROWS(cutoff > 0 && cutoff <= 0.5 * resolution,
                           "low_pass_cutoff must lie in (0, low_pass_resolution/2]");
  PARTHENON_REQUIRE_THROWS(filename.size() >= 3 &&
                               filename.substr(filename.size() - 3) == ".bp",
                           "low_pass_output must end with .bp");
  ValidateInput(ops, rho, pressure);

  const int stride = nx / resolution;
  const auto box = grid.grid.real_box;
  adios2::Dims start(3), count(3), shape(3, resolution);
  for (int d = 0; d < 3; ++d) {
    start[2 - d] = (box.low[d] + stride - 1) / stride;
    count[2 - d] = (box.high[d] + stride) / stride - start[2 - d];
  }
  const auto points = count[0] * count[1] * count[2];
  const auto x0 = start[2], y0 = start[1], z0 = start[0];
  const auto sx = count[2], sy = count[1];
  const Kokkos::View<double *> coarse("MHD rank-local low-pass output", points);
  const Real phase = M_PI * (stride - 1) / nx;

  adios2::ADIOS adios(MPI_COMM_WORLD);
  auto io = adios.DeclareIO("EnergyTransferLowPass");
  io.SetEngine("BP5");
  io.DefineAttribute(AnalysisCheckpoint::signature_attribute, signature);
  io.DefineAttribute("input_physics", std::string(magnetic.extent(0) ? "mhd" : "hydro"));
  io.DefineAttribute("energy_transfer_source", source);
  io.DefineAttribute("energy_transfer_input_resolution", nx);
  io.DefineAttribute("energy_transfer_low_pass_cutoff", double(cutoff));
  io.DefineAttribute(
      "energy_transfer_restriction",
      std::string("radial Fourier cutoff, then coarse cell-center sampling"));
  io.DefineAttribute("energy_transfer_box_length", length);
  io.DefineAttribute("energy_transfer_gamma", gamma);
  if (std::isfinite(time)) io.DefineAttribute("energy_transfer_time", time);
  io.DefineAttribute("energy_transfer_time_unit", identity.time_unit);
  if (identity.cycle) io.DefineAttribute("energy_transfer_cycle", *identity.cycle);
  if (!identity.iteration.empty())
    io.DefineAttribute("energy_transfer_source_iteration", identity.iteration);
  if (!identity.revision.empty())
    io.DefineAttribute("energy_transfer_source_revision", identity.revision);
  if (!identity.solver_deck.empty())
    io.DefineAttribute("energy_transfer_source_deck", identity.solver_deck);
  if (!identity.parent.empty())
    io.DefineAttribute("energy_transfer_source_parent", identity.parent);
  std::vector<std::pair<std::string, const Real *>> fields{{"rho", rho.data()},
                                                           {"pres", pressure.data()}};
  const std::array<std::pair<const char *, const Field *>, 3> vectors{
      {{"vel", &velocity}, {"mag", &magnetic}, {"acc", &acceleration}}};
  for (const auto &[name, field] : vectors) {
    if (field->extent(0) == 0) continue;
    for (int d = 0; d < 3; ++d) {
      fields.emplace_back(std::string(name) + "_" + "xyz"[d], field->data() + d * ops.nr);
    }
  }
  for (const auto &[name, pointer] : fields)
    io.DefineVariable<double>(name, shape, start, count);
  auto writer = io.Open(filename, adios2::Mode::Write);
  writer.BeginStep();
  const auto f = ops.spectrum;
  const auto filtered = ops.scalar;
  const auto host = Kokkos::create_mirror_view(coarse);
  for (const auto &[name, raw] : fields) {
    checkpoint.Report("Low-pass field " + name, true);
    ops.Forward(raw, f.data());
    Kokkos::parallel_for(
        "MHD low-pass and center shift", Policy(0, ops.nf), KOKKOS_LAMBDA(std::size_t p) {
          const auto k = grid.Mode(p);
          const Real angle = phase * (k[0] + k[1] + k[2]);
          f(p) = grid.Radius(p) < cutoff
                     ? f(p) * Complex(Kokkos::cos(angle), Kokkos::sin(angle))
                     : Complex{};
        });
    ops.Backward(f.data(), filtered.data());
    Kokkos::parallel_for(
        "MHD sample coarse cell centers", Policy(0, points),
        KOKKOS_LAMBDA(std::size_t p) {
          const int i = (p % sx + x0) * stride;
          const int j = ((p / sx) % sy + y0) * stride;
          const int k = (p / (sx * sy) + z0) * stride;
          coarse(p) = filtered(grid.grid.RealFlatIndex(k, j, i));
        });
    if (points > 0) {
      Kokkos::deep_copy(host, coarse);
      writer.Put(io.InquireVariable<double>(name), host.data(), adios2::Mode::Sync);
    }
  }
  writer.EndStep();
  writer.Close();
}

} // namespace energy_transfer
