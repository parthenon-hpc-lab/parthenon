// This file was made in part with generative AI.

#include "mhd_diagnostics.hpp"

#include "analysis_checkpoint.hpp"
#include "analysis_options.hpp"
#include "mhd_snapshot_diagnostics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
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

void SpectralOperators::Transport(const Field &v, const Field &x,
                                  const FourierField &x_ft, const Field &rhs,
                                  Real j_coeff, Real d_coeff) const {
  PARTHENON_INSTRUMENT
  const auto n = nr;
  const auto grid = geometry;
  const auto factor = scale * d_coeff;
  const auto product = scalar.data();
  const auto derivative = temporary.data();
  const auto term = spectrum.data();
  const auto div = inverse.data();
  for (std::size_t c = 0; c < x.extent(0) / nr; ++c) {
    const auto source = x.data() + c * nr;
    const auto target = rhs.data() + c * nr;
    if (j_coeff != 0) {
      for (int d = 0; d < 3; ++d) {
        Derivative(x_ft.data() + c * nf, d, derivative);
        const auto speed = v.data() + d * n;
        Kokkos::parallel_for(
            "MHD advective form", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
              target[p] += j_coeff * speed[p] * derivative[p];
            });
      }
    }
    if (d_coeff != 0) {
      Kokkos::deep_copy(inverse, Complex{});
      for (int d = 0; d < 3; ++d) {
        const auto speed = v.data() + d * n;
        Kokkos::parallel_for(
            "MHD conservative product", Policy(0, nr),
            KOKKOS_LAMBDA(std::size_t p) { product[p] = speed[p] * source[p]; });
        Forward(product, term);
        Kokkos::parallel_for(
            "MHD conservative derivative", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
              div[p] += Complex(0, factor * grid.DerivativeMode(p)[d]) * term[p];
            });
      }
      Backward(div, derivative);
      Kokkos::parallel_for(
          "MHD add conservative form", Policy(0, nr),
          KOKKOS_LAMBDA(std::size_t p) { target[p] += derivative[p]; });
    }
  }
}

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

using ShellValues = std::array<std::vector<double>, 2>;

// Distribute each shell's atomic updates across many independent addresses.
// Only the small array of partial sums is mirrored to the host.
class ShellProducts {
 public:
  ShellProducts(const SpectralOperators &ops, const std::vector<double> &edges)
      : ops(ops), count(edges.size() - 1),
        nsample(double(ops.geometry.grid.nx1) * ops.geometry.grid.nx2 *
                ops.geometry.grid.nx3),
        bin("MHD shell index", ops.nf), partial("MHD shell partials", count, shards, 2),
        rhs_ft("MHD RHS spectrum", 3 * ops.nf) {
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

  ShellValues Contract(const Field &rhs, const FourierField &a,
                       const FourierField &b) const {
    const int components = rhs.extent(0) / ops.nr;
    ops.Forward(rhs.data(), rhs_ft.data(), components);
    return Contract(rhs_ft, components, a, b);
  }

  ShellValues Contract(const FourierField &rhs, int components, const FourierField &a,
                       const FourierField &b) const {
    PARTHENON_INSTRUMENT
    const auto n = ops.nf;
    const auto grid = ops.geometry;
    const auto cache = partial;
    const auto bins = bin;
    const auto points = nsample;
    const bool has_second_receiver = b.extent(0) > 0;
    Kokkos::deep_copy(cache, 0.0);
    Kokkos::parallel_for(
        "MHD Parseval shell products", Policy(0, n), KOKKOS_LAMBDA(std::size_t p) {
          const int shell = bins(p);
          if (shell < 0) return;
          double da = 0, db = 0;
          for (int c = 0; c < components; ++c) {
            const auto idx = p + c * n;
            const auto r = rhs(idx);
            const auto x = a(idx);
            da += double(r.real()) * x.real() + double(r.imag()) * x.imag();
            if (has_second_receiver) {
              const auto y = b(idx);
              db += double(r.real()) * y.real() + double(r.imag()) * y.imag();
            }
          }
          const auto weight = points * grid.Multiplicity(p);
          const int shard = (p / 32) % shards;
          Kokkos::atomic_add(&cache(shell, shard, 0), da * weight);
          if (has_second_receiver)
            Kokkos::atomic_add(&cache(shell, shard, 1), db * weight);
        });
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cache);
    ShellValues out{std::vector<double>(count), std::vector<double>(count)};
    for (int shell = 0; shell < count; ++shell) {
      for (int shard = 0; shard < shards; ++shard) {
        for (int a = 0; a < 2; ++a)
          out[a][shell] += host(shell, shard, a);
      }
    }
    return out;
  }

  const SpectralOperators &ops;
  int count;
  double nsample;

 private:
  static constexpr int shards = 256;
  Kokkos::View<int *> bin;
  Kokkos::View<double **[2]> partial;
  FourierField rhs_ft;
};

struct ShellField {
  ShellField(const std::string &label, const SpectralOperators &ops, int components)
      : real(label, components * ops.nr), ft(label + " spectrum", components * ops.nf) {}
  Field real;
  FourierField ft;
};

using Columns = AnalysisCheckpoint::Values;

void AddColumn(Columns &columns, const std::string &name,
               const std::vector<double> &value, double factor = 1) {
  auto &column = columns.try_emplace(name, value.size(), 0.).first->second;
  for (std::size_t k = 0; k < value.size(); ++k)
    column[k] += factor * value[k];
}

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

void PlaceColumn(MhdDiagnostics &out, const SnapshotOptions &options, Columns &matrices,
                 const Columns &columns, int q, int n) {
  for (const auto &[name, column] : columns) {
    if (name.starts_with("theory_work/")) {
      MachConditioning::Place(out, options, q, name, column);
      continue;
    }
    auto &matrix = matrices.try_emplace(name, std::size_t(n) * n, 0.).first->second;
    for (int k = 0; k < n; ++k)
      matrix[k * n + q] = column.at(k);
  }
}

std::string TriadKey(int p, int q) {
  return "mhd/triad/" + std::to_string(p) + "/" + std::to_string(q);
}

void PlaceTriad(MhdDiagnostics &out, const SnapshotOptions &options,
                const Columns &columns, std::size_t p, std::size_t q) {
  const auto n = out.edges.size() - 1;
  const auto nd = out.mediator_donors.size();
  const auto np = out.mediators.size();
  for (const auto &[name, column] : columns) {
    if (name.starts_with("theory_work/")) {
      MachConditioning::Place(out, options, out.mediator_donors[q], name, column,
                              out.mediators[p]);
      continue;
    }
    auto &dataset =
        out.datasets.try_emplace("mhd_triad_" + name, MhdDataset{{np, n, nd}, {}})
            .first->second;
    if (dataset.values.empty()) dataset.values.resize(np * n * nd);
    for (std::size_t k = 0; k < n; ++k)
      dataset.values[(p * n + k) * nd + q] = column.at(k);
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

void ExportMatrices(MhdDiagnostics &out, Columns &matrices, int n) {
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

class TransferAnalysis {
 public:
  TransferAnalysis(const SpectralOperators &operators, MhdDiagnostics &out,
                   const Field &rho, const Field &velocity, const Field &magnetic,
                   const Field &pressure, const Field &acceleration,
                   double density_fraction, Real longitudinal_fraction, bool legacy_split,
                   bool inverse_density, bool record_statistics)
      : ops(operators), out(out), products(ops, out.edges), n(products.count),
        velocity(velocity), magnetic(magnetic), acceleration(acceleration),
        radius("MHD root density", ops.nr), weighted("MHD weighted velocity", 3 * ops.nr),
        alfven("MHD Alfven velocity", magnetic.extent(0)),
        thermal("MHD internal-energy field", ops.nr),
        magnetic_ft("MHD magnetic spectrum", out.IsHydro() ? 0 : 3 * ops.nf),
        velocity_ft("MHD velocity spectrum", 3 * ops.nf),
        weighted_ft("MHD weighted velocity spectrum", 3 * ops.nf),
        thermal_ft("MHD internal energy spectrum", ops.nf),
        radius_ft("MHD root density spectrum", ops.nf),
        rho_ft("MHD density spectrum", ops.nf),
        pressure_ft("MHD pressure spectrum", ops.nf),
        acceleration_ft("MHD acceleration spectrum",
                        acceleration.extent(0) ? 3 * ops.nf : 0),
        wq("MHD W donor", ops, 3), bq("MHD B donor", ops, out.IsHydro() ? 0 : 3),
        pq("MHD p donor", ops, 1), sq("MHD S donor", ops, 1), rq("MHD r donor", ops, 1),
        aq("MHD acceleration donor", ops, acceleration.extent(0) ? 3 : 0),
        vector_rhs("MHD vector RHS", 3 * ops.nr), scalar_rhs("MHD scalar RHS", ops.nr),
        scalar_work("MHD pressure product", ops.nr),
        vector_work("MHD pressure scratch", 3 * ops.nr),
        vector_spectrum("MHD pressure spectrum scratch", 3 * ops.nf),
        signed_advecting("MHD Elsasser mediator", magnetic.extent(0)),
        signed_q("MHD Elsasser donor", ops, out.IsHydro() ? 0 : 3),
        opposite_q("MHD opposite Elsasser donor", ops, out.IsHydro() ? 0 : 3),
        div_b("MHD div Alfven velocity", legacy_split && !out.IsHydro() ? ops.nr : 0),
        div_u("MHD div velocity", legacy_split ? ops.nr : 0),
        inverse_density_alfven("MHD inverse-density Alfven correction",
                               inverse_density ? 3 * ops.nr : 0),
        legacy_split(legacy_split) {
    InitializeFields(rho, velocity, magnetic, pressure, density_fraction,
                     longitudinal_fraction, record_statistics);
  }

  void InitializeFields(const Field &rho, const Field &velocity, const Field &magnetic,
                        const Field &pressure, double density_fraction,
                        Real longitudinal_fraction, bool record_statistics) {
    PARTHENON_INSTRUMENT
    ops.Forward(velocity.data(), velocity_ft.data(), 3);
    const bool has_magnetic_field = !out.IsHydro();
    if (has_magnetic_field) ops.Forward(magnetic.data(), magnetic_ft.data(), 3);
    if (record_statistics)
      FourierStatistics(out, ops, velocity_ft, magnetic_ft, "_input");
    const auto nr = ops.nr;
    if (longitudinal_fraction != 1) {
      this->velocity = Field("MHD projected velocity", 3 * nr);
      ops.Project(this->velocity, velocity_ft, longitudinal_fraction);
    }
    if (out.magnetic_projection) {
      this->magnetic = Field("MHD projected magnetic field", 3 * nr);
      ops.Project(this->magnetic, magnetic_ft, 0);
    }
    if (record_statistics && (longitudinal_fraction != 1 || out.magnetic_projection)) {
      FourierStatistics(out, ops, velocity_ft, magnetic_ft, "_analysis");
    }
    const auto mean = out.statistics.at("rho_mean");
    reference_inverse_density = 1 / std::sqrt(mean);
    const Real gm1 = out.gamma - 1;
    const auto W = weighted, b = alfven, r = radius, S = thermal;
    const auto work = scalar_work, u = this->velocity, B = this->magnetic;
    Kokkos::parallel_for(
        "MHD energy variables", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
          work(p) = Real(mean + density_fraction * (double(rho(p)) - mean));
          r(p) = Kokkos::sqrt(work(p));
          S(p) = Kokkos::sqrt(2 * pressure(p) / gm1);
          for (int d = 0; d < 3; ++d) {
            const auto i = p + d * nr;
            W(i) = r(p) * u(i);
            if (has_magnetic_field) b(i) = B(i) / r(p);
          }
        });
    ops.Forward(work.data(), rho_ft.data());
    ops.Forward(radius.data(), radius_ft.data());
    ops.Forward(weighted.data(), weighted_ft.data(), 3);
    ops.Forward(thermal.data(), thermal_ft.data());
    ops.Forward(pressure.data(), pressure_ft.data());
    if (inverse_density_alfven.extent(0) > 0) {
      const auto correction = inverse_density_alfven;
      const auto reference = reference_inverse_density;
      Kokkos::parallel_for(
          "MHD inverse-density Alfven product", Policy(0, 3 * nr),
          KOKKOS_LAMBDA(std::size_t p) {
            correction(p) = B(p) * (1 / r(p % nr) - reference);
          });
    }
    if (record_statistics) {
      ops.Divergence(velocity_ft, work);
      double pressure_dilatation = 0;
      Kokkos::parallel_reduce(
          "MHD pressure dilatation", Policy(0, nr),
          KOKKOS_LAMBDA(std::size_t p, double &sum) {
            sum += double(pressure(p)) * work(p);
          },
          pressure_dilatation);
      Sum(&pressure_dilatation, 1);
      out.statistics["pressure_dilatation"] = pressure_dilatation;
    }
    if (acceleration.extent(0))
      ops.Forward(acceleration.data(), acceleration_ft.data(), 3);
    if (legacy_split) ops.Divergence(velocity_ft, div_u);
    if (legacy_split && has_magnetic_field) {
      ops.Forward(alfven.data(), vector_spectrum.data(), 3);
      ops.Divergence(vector_spectrum, div_b);
    }
  }

  void ExportEnergies() {
    PARTHENON_INSTRUMENT
    const auto w = products.Contract(weighted_ft, 3, weighted_ft, magnetic_ft);
    AddEnergies(out, "mhd_energy_u", w[0], 0.5);
    AddEnergies(out, "mhd_energy_internal",
                products.Contract(thermal_ft, 1, thermal_ft, {})[0], 0.5);
    AddEnergies(out, "mhd_mass_spectrum",
                products.Contract(radius_ft, 1, radius_ft, {})[0]);
    AddEnergies(out, "mhd_density_power", products.Contract(rho_ft, 1, rho_ft, {})[0]);
    if (out.IsHydro()) return;

    const auto b = products.Contract(magnetic_ft, 3, magnetic_ft, velocity_ft);
    auto plus = w[0], minus = w[0], residual = w[0];
    for (int k = 0; k < n; ++k) {
      plus[k] = (w[0][k] + b[0][k] + 2 * w[1][k]) / 4;
      minus[k] = (w[0][k] + b[0][k] - 2 * w[1][k]) / 4;
      residual[k] = (w[0][k] - b[0][k]) / 2;
    }
    AddEnergies(out, "mhd_energy_b", b[0], 0.5);
    AddEnergies(out, "mhd_energy_plus", std::move(plus));
    AddEnergies(out, "mhd_energy_minus", std::move(minus));
    AddEnergies(out, "mhd_residual_energy", std::move(residual));
    AddEnergies(out, "mhd_weighted_cross_helicity", w[1]);
    AddEnergies(out, "mhd_cross_helicity", b[1]);

    // Periodic Coulomb-gauge vector potential of the nonzero, resolved modes.
    const auto f = ops.nf;
    const auto grid = ops.geometry;
    const auto B = magnetic_ft, potential = vector_spectrum;
    const auto scale = ops.scale;
    Kokkos::parallel_for(
        "MHD magnetic vector potential", Policy(0, f), KOKKOS_LAMBDA(std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          const Real k2 = Real(k[0]) * k[0] + Real(k[1]) * k[1] + Real(k[2]) * k[2];
          for (int d = 0; d < 3; ++d) {
            const int j = (d + 1) % 3, l = (d + 2) % 3;
            potential(p + d * f) =
                k2 > 0 ? Complex(0, 1 / (scale * k2)) *
                             (Real(k[j]) * B(p + l * f) - Real(k[l]) * B(p + j * f))
                       : Complex{};
          }
        });
    AddEnergies(out, "mhd_magnetic_helicity",
                products.Contract(vector_spectrum, 3, magnetic_ft, {})[0]);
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
    const auto rhs = vector_rhs, stress = scalar_work, div = scalar_rhs, r = radius;
    const auto sum = vector_spectrum;
    const auto store = [&](const std::string &name, const std::vector<double> &values,
                           double sign, double coefficient) {
      AddEnergies(out, "mhd_rate_" + name + "_unit", values, sign);
      if (coefficient > 0)
        AddEnergies(out, "mhd_rate_" + name, values, sign * coefficient);
    };
    const auto term = ops.spectrum;
    const auto du = vector_work;
    Kokkos::deep_copy(sum, Complex{});
    ops.Divergence(velocity_ft, div);
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        ops.Derivative(velocity_ft.data() + i * nf, j, du.data());
        ops.Derivative(velocity_ft.data() + j * nf, i, du.data() + nr);
        const Real trace = i == j ? 2. / 3. : 0.;
        Kokkos::parallel_for(
            "MHD viscous stress", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
              stress(p) = r(p) * r(p) * (du(p) + du(p + nr) - trace * div(p));
            });
        ops.Forward(stress.data(), term.data());
        Kokkos::parallel_for(
            "MHD viscous force", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
              const auto k = grid.DerivativeMode(p);
              sum(p + i * nf) += Complex(0, scale * k[j]) * term(p);
              if (i != j) sum(p + j * nf) += Complex(0, scale * k[i]) * term(p);
            });
      }
    }
    for (int i = 0; i < 3; ++i)
      ops.Backward(sum.data() + i * nf, rhs.data() + i * nr);
    Kokkos::parallel_for(
        "MHD weighted viscous force", Policy(0, 3 * nr),
        KOKKOS_LAMBDA(std::size_t p) { rhs(p) /= r(p % nr); });
    store("viscous", products.Contract(rhs, weighted_ft, {})[0], 1., nu);
    if (!out.IsHydro()) {
      const auto B = magnetic_ft;
      Kokkos::parallel_for(
          "MHD current spectrum", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
            const auto k = grid.DerivativeMode(p);
            for (int d = 0; d < 3; ++d) {
              const int j = (d + 1) % 3, l = (d + 2) % 3;
              sum(p + d * nf) = Complex(0, scale) *
                                (Real(k[j]) * B(p + l * nf) - Real(k[l]) * B(p + j * nf));
            }
          });
      store("resistive", products.Contract(sum, 3, sum, {})[0], -1., eta);
    }
    if (psi.extent(0) > 0) {
      ops.Gradient(psi, rhs);
      AddEnergies(out, "mhd_rate_cleaning", products.Contract(rhs, magnetic_ft, {})[0],
                  -1.);
    }
  }

  void Filter(const FourierField &original, const ShellField &field, int q) const {
    ops.Filter(original, field.real, field.ft, out.edges[q], out.edges[q + 1]);
  }

  void BindDonor(int q) const {
    PARTHENON_INSTRUMENT
    Filter(weighted_ft, wq, q);
    if (!out.IsHydro()) Filter(magnetic_ft, bq, q);
    Filter(thermal_ft, sq, q);
    Filter(radius_ft, rq, q);
  }

  void Standard(int q, Columns &mat, const Field &advecting, const Field &tension,
                const Field &magnetic_mediator, const Field &thermal_mediator,
                bool complete, MachConditioning *conditioning = nullptr) {
    PARTHENON_INSTRUMENT
    const auto nr = ops.nr;
    const auto rhs = vector_rhs, work = scalar_work, r = radius;
    const auto kinetic = [&](const std::string &name, const std::string &sign_term = {}) {
      StoreVector(mat, name, 0, complete, sign_term);
      if (conditioning && (complete || name == "BUT"))
        conditioning->Record(mat, name, rhs);
    };
    const auto advect = [&](const ShellField &field, const std::string &name, int role) {
      Kokkos::deep_copy(rhs, Real{});
      ops.Transport(advecting, field.real, field.ft, rhs, -0.5, -0.5);
      if (role == 0)
        kinetic(name);
      else
        StoreVector(mat, name, role, complete);
    };
    advect(wq, "UU", 0);
    if (!out.IsHydro()) {
      advect(bq, "BB", 1);

      Kokkos::deep_copy(rhs, Real{});
      ops.Transport(tension, bq.real, bq.ft, rhs, 1., 0.);
      kinetic("BUT");

      Kokkos::deep_copy(rhs, Real{});
      ops.Transport(tension, wq.real, wq.ft, rhs, 0., 1.);
      StoreVector(mat, "UBTb", 1, complete);

      MagneticPressureU(magnetic_mediator, bq.real);
      kinetic("BUPbb", "magnetic_pressure");
      MagneticPressureB(magnetic_mediator, wq.real);
      StoreVector(mat, "UBPbb", 1, complete, "magnetic_pressure");
    }

    // The matched internal-energy pressure pair is an alternative donor
    // decomposition of thermal pressure work. Keep it separate from PU.
    const Real half_gm1 = (out.gamma - 1) / 2;
    const auto heat = sq.real;
    Kokkos::parallel_for(
        "MHD thermal pressure product", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
          work(p) = half_gm1 * thermal_mediator(p) * heat(p);
        });
    PressureGradient(work, -1.);
    StoreVector(mat, "SUP", 0, false);

    VelocityDivergence(wq.real, 1.);
    const auto s_rhs = scalar_rhs;
    Kokkos::parallel_for(
        "MHD thermal pressure receiver", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
          s_rhs(p) = -half_gm1 * thermal_mediator(p) * work(p);
        });
    AddColumn(mat, "USP", products.Contract(s_rhs, thermal_ft, {})[0]);

    Kokkos::deep_copy(s_rhs, Real{});
    ops.Transport(advecting, sq.real, sq.ft, s_rhs, -0.5, -0.5);
    AddColumn(mat, "SS", products.Contract(s_rhs, thermal_ft, {})[0]);

    Kokkos::deep_copy(s_rhs, Real{});
    ops.Transport(advecting, rq.real, rq.ft, s_rhs, -0.5, -0.5);
    AddColumn(mat, "RR", products.Contract(s_rhs, radius_ft, {})[0]);

    if (!complete) return;
    Filter(pressure_ft, pq, q);
    PressureGradient(pq.real, -1.);
    kinetic("PU", "thermal_pressure");
    if (inverse_density_alfven.extent(0) > 0) InverseDensityTransfers(mat);

    if (acceleration.extent(0)) {
      Filter(acceleration_ft, aq, q);
      const auto force = aq.real;
      Kokkos::parallel_for(
          "MHD forcing product", Policy(0, 3 * nr),
          KOKKOS_LAMBDA(std::size_t i) { rhs(i) = r(i % nr) * force(i); });
      StoreVector(mat, "FU", 0, true, "forcing");
    }

    if (legacy_split) {
      ProductRule(mat, "UU_legacy", wq, velocity, div_u, weighted_ft, -1., -0.5);
      if (!out.IsHydro()) {
        ProductRule(mat, "BB_legacy", bq, velocity, div_u, magnetic_ft, -1., -0.5);
        ProductRule(mat, "UBTb_split", wq, alfven, div_b, magnetic_ft, 1., 1.);
      }
    }
  }

  void Elsasser(Columns &mat, const Field &advecting, const Field &tension,
                bool complete = true) {
    PARTHENON_INSTRUMENT
    const auto nr = ops.nr, nf = ops.nf;
    const auto W = wq.real, B = bq.real;
    const auto W_ft = wq.ft, B_ft = bq.ft;
    const auto z = signed_q.real, other = opposite_q.real;
    const auto z_ft = signed_q.ft, other_ft = opposite_q.ft;
    const auto v = signed_advecting, u = advecting, b = tension;
    const auto rhs = vector_rhs;
    for (const int s : {1, -1}) {
      Kokkos::parallel_for(
          "MHD Elsasser fields", Policy(0, 3 * nr), KOKKOS_LAMBDA(std::size_t p) {
            z(p) = W(p) + s * B(p);
            other(p) = W(p) - s * B(p);
            v(p) = u(p) - s * b(p);
          });
      Kokkos::parallel_for(
          "MHD Elsasser spectra", Policy(0, 3 * nf), KOKKOS_LAMBDA(std::size_t p) {
            z_ft(p) = W_ft(p) + Real(s) * B_ft(p);
            other_ft(p) = W_ft(p) - Real(s) * B_ft(p);
          });

      Kokkos::deep_copy(rhs, Real{});
      ops.Transport(v, z, z_ft, rhs, -0.5, 0.);
      if (complete && out.formulation == "incompressible") {
        const auto classical = products.Contract(rhs, weighted_ft, magnetic_ft);
        const std::string name = s == 1 ? "z_plus_classical" : "z_minus_classical";
        AddColumn(mat, name, classical[0]);
        AddColumn(mat, name, classical[1], s);
      }
      ops.Transport(v, z, z_ft, rhs, 0., -0.5);
      StoreSign(mat, "cascade", s, products.Contract(rhs, weighted_ft, magnetic_ft), 1,
                complete);
      Kokkos::deep_copy(rhs, Real{});
      ops.Transport(b, other, other_ft, rhs, -0.5 * s, 0.5 * s);
      StoreSign(mat, "coupling", s, products.Contract(rhs, weighted_ft, magnetic_ft), 1,
                complete);
    }

    if (complete && out.pressure_donors) {
      // The contribution of a single polarity to W_Q and B_Q is Z^t_Q/2
      // and t Z^t_Q/2, respectively.
      for (const int t : {1, -1}) {
        Kokkos::parallel_for(
            "MHD Elsasser pressure donor", Policy(0, 3 * nr),
            KOKKOS_LAMBDA(std::size_t p) { z(p) = 0.5 * (W(p) + t * B(p)); });
        MagneticPressureU(magnetic, z);
        const auto cu = products.Contract(rhs, weighted_ft, magnetic_ft);
        MagneticPressureB(magnetic, z);
        const auto cb = products.Contract(rhs, weighted_ft, magnetic_ft);
        for (const int s : {1, -1}) {
          const std::string receiver = s == 1 ? "plus" : "minus";
          const std::string donor = t == 1 ? "plus" : "minus";
          const std::string name = "z_" + receiver + "_magnetic_pressure_from_" + donor;
          AddColumn(mat, name, cu[0], 0.5 * t);
          AddColumn(mat, name, cu[1], 0.5 * t * s);
          AddColumn(mat, name, cb[0], 0.5 * s);
          AddColumn(mat, name, cb[1], 0.5);
        }
      }
    }
  }

  void Mediators(AnalysisCheckpoint &checkpoint, bool elsasser,
                 const SnapshotOptions &options, MachConditioning *conditioning) {
    PARTHENON_INSTRUMENT
    checkpoint.Report("Computing MHD mediator transfers", true);
    const auto &p_indices = out.mediators;
    const auto &q_indices = out.mediator_donors;
    const int magnetic_components = out.IsHydro() ? 0 : 3;
    FourierField alfven_ft("MHD Alfven mediator spectrum", magnetic_components * ops.nf);
    if (magnetic_components) ops.Forward(alfven.data(), alfven_ft.data(), 3);
    ShellField u("MHD U mediator", ops, 3),
        b("MHD Alfven mediator", ops, magnetic_components),
        B("MHD B mediator", ops, magnetic_components), S("MHD S mediator", ops, 1);
    for (std::size_t p = 0; p < p_indices.size(); ++p) {
      auto *conditional = std::binary_search(options.mediators.begin(),
                                             options.mediators.end(), p_indices[p])
                              ? conditioning
                              : nullptr;
      bool filtered = false;
      for (std::size_t q = 0; q < q_indices.size(); ++q) {
        const auto key = TriadKey(p_indices[p], q_indices[q]);
        if (checkpoint.FindRestored(key)) continue;
        checkpoint.Report("MHD mediator " + std::to_string(p + 1) + "/" +
                          std::to_string(p_indices.size()) + ", donor " +
                          std::to_string(q + 1) + "/" + std::to_string(q_indices.size()));
        if (!filtered) {
          Filter(velocity_ft, u, p_indices[p]);
          if (magnetic_components) {
            Filter(alfven_ft, b, p_indices[p]);
            Filter(magnetic_ft, B, p_indices[p]);
          }
          Filter(thermal_ft, S, p_indices[p]);
          filtered = true;
        }
        Columns columns;
        BindDonor(q_indices[q]);
        if (conditional) conditional->Prepare(q_indices[q]);
        Standard(q_indices[q], columns, u.real, b.real, B.real, S.real, false,
                 conditional);
        if (elsasser) Elsasser(columns, u.real, b.real, false);
        ReduceColumns(columns);
        PlaceTriad(out, options, columns, p, q);
        checkpoint.Save(key, std::move(columns));
      }
    }
  }

  SnapshotFields SnapshotInputs(const Field &rho, const Field &pressure) const {
    return {rho,         velocity,    magnetic,    pressure, acceleration,   weighted,
            velocity_ft, magnetic_ft, weighted_ft, rho_ft,   acceleration_ft};
  }

  const SpectralOperators &ops;
  MhdDiagnostics &out;
  const ShellProducts products;
  int n;
  Field velocity, magnetic, acceleration, radius, weighted, alfven, thermal;

  void ProductRule(Columns &mat, const std::string &name, const ShellField &field,
                   const Field &mediator, const Field &dilation,
                   const FourierField &target, Real adv, Real compression) const {
    PARTHENON_INSTRUMENT
    const auto nr = ops.nr;
    const auto x = field.real, rhs = vector_rhs;
    Kokkos::parallel_for(
        "MHD product rule compression", Policy(0, 3 * nr),
        KOKKOS_LAMBDA(std::size_t i) { rhs(i) = compression * x(i) * dilation(i % nr); });
    ops.Transport(mediator, field.real, field.ft, rhs, adv, 0.);
    AddColumn(mat, name, products.Contract(rhs, target, {})[0]);
  }

  void InverseDensityTransfers(Columns &mat) const {
    PARTHENON_INSTRUMENT
    const auto reference = reference_inverse_density;
    const auto nr = ops.nr;
    const auto rhs = vector_rhs, work = scalar_work, s_rhs = scalar_rhs;
    const auto S = thermal, sq_real = sq.real;
    const Real half_gm1 = (out.gamma - 1) / 2;
    Kokkos::deep_copy(rhs, Real{});
    ops.Transport(inverse_density_alfven, bq.real, bq.ft, rhs, 1., 0.);
    StoreVector(mat, "BUT_inverse_density", 0, false);
    Kokkos::deep_copy(rhs, Real{});
    ops.Transport(inverse_density_alfven, wq.real, wq.ft, rhs, 0., 1.);
    StoreVector(mat, "UBTb_inverse_density", 1, false);

    MagneticPressureU(magnetic, bq.real, reference);
    StoreVector(mat, "BUPbb_inverse_density", 0, false);
    MagneticPressureB(magnetic, wq.real, reference);
    StoreVector(mat, "UBPbb_inverse_density", 1, false);
    PressureGradient(pq.real, -1., reference);
    StoreVector(mat, "PU_inverse_density", 0, false);

    Kokkos::parallel_for(
        "MHD inverse-density thermal pressure product", Policy(0, nr),
        KOKKOS_LAMBDA(std::size_t p) { work(p) = half_gm1 * S(p) * sq_real(p); });
    PressureGradient(work, -1., reference);
    StoreVector(mat, "SUP_inverse_density", 0, false);
    VelocityDivergence(wq.real, 1., reference);
    Kokkos::parallel_for(
        "MHD inverse-density thermal energy transfer", Policy(0, nr),
        KOKKOS_LAMBDA(std::size_t p) { s_rhs(p) = -half_gm1 * S(p) * work(p); });
    AddColumn(mat, "USP_inverse_density", products.Contract(s_rhs, thermal_ft, {})[0]);
  }

  void PressureGradient(const Field &source, Real factor, Real reference = 0) const {
    ops.Gradient(source, vector_rhs);
    const auto nr = ops.nr;
    const auto r = radius, rhs = vector_rhs;
    Kokkos::parallel_for(
        "MHD pressure gradient weighting", Policy(0, 3 * nr),
        KOKKOS_LAMBDA(std::size_t i) {
          rhs(i) *=
              reference == 0 ? factor / r(i % nr) : factor * (1 / r(i % nr) - reference);
        });
  }

  void MagneticPressureU(const Field &mediator, const Field &donor,
                         Real reference = 0) const {
    const auto nr = ops.nr;
    const auto work = scalar_work;
    Kokkos::parallel_for(
        "MHD magnetic pressure product", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
          work(p) = mediator(p) * donor(p) + mediator(p + nr) * donor(p + nr) +
                    mediator(p + 2 * nr) * donor(p + 2 * nr);
        });
    PressureGradient(work, -0.5, reference);
  }

  void VelocityDivergence(const Field &donor, Real factor, Real reference = 0) const {
    const auto nr = ops.nr;
    const auto vel = vector_work, r = radius;
    Kokkos::parallel_for(
        "MHD recover donor velocity", Policy(0, 3 * nr), KOKKOS_LAMBDA(std::size_t i) {
          vel(i) = reference == 0 ? factor * donor(i) / r(i % nr)
                                  : factor * donor(i) * (1 / r(i % nr) - reference);
        });
    ops.Forward(vel.data(), vector_spectrum.data(), 3);
    ops.Divergence(vector_spectrum, scalar_work);
  }

  void MagneticPressureB(const Field &mediator, const Field &donor,
                         Real reference = 0) const {
    VelocityDivergence(donor, 0.5, reference);
    const auto nr = ops.nr;
    const auto rhs = vector_rhs, div = scalar_work;
    Kokkos::parallel_for(
        "MHD magnetic compression", Policy(0, 3 * nr),
        KOKKOS_LAMBDA(std::size_t i) { rhs(i) = -mediator(i) * div(i % nr); });
  }

  void StoreVector(Columns &mat, const std::string &term, int role, bool complete,
                   const std::string &sign_term = {}) const {
    if (!complete) {
      const auto &receiver = role == 0 ? weighted_ft : magnetic_ft;
      AddColumn(mat, term, products.Contract(vector_rhs, receiver, {})[0]);
      return;
    }
    const auto product = products.Contract(vector_rhs, weighted_ft, magnetic_ft);
    AddColumn(mat, term, product[role]);
    AddColumn(mat, "mechanical_total", product[role]);
    if (out.IsHydro()) return;
    for (const int s : {1, -1}) {
      const std::string stem = s == 1 ? "z_plus_" : "z_minus_";
      const auto factor = role == 0 ? 1 : s;
      AddColumn(mat, stem + "transformed", product[0], 0.5 * factor);
      AddColumn(mat, stem + "transformed", product[1], 0.5 * factor * s);
      if (!sign_term.empty()) StoreSign(mat, sign_term, s, product, factor);
    }
  }

  static void StoreSign(Columns &mat, const std::string &name, int s,
                        const ShellValues &value, int factor = 1, bool complete = true) {
    const std::string stem = s == 1 ? "z_plus_" : "z_minus_";
    AddColumn(mat, stem + name, value[0], 0.5 * factor);
    AddColumn(mat, stem + name, value[1], 0.5 * factor * s);
    if (!complete) return;
    AddColumn(mat, stem + "total", value[0], 0.5 * factor);
    AddColumn(mat, stem + "total", value[1], 0.5 * factor * s);
    AddColumn(mat, stem + "mixed", value[0], 0.5 * factor);
    AddColumn(mat, stem + "mixed", value[1], -0.5 * factor * s);
  }

 private:
  FourierField magnetic_ft, velocity_ft, weighted_ft, thermal_ft, radius_ft, rho_ft,
      pressure_ft, acceleration_ft;
  ShellField wq, bq, pq, sq, rq, aq;
  Field vector_rhs, scalar_rhs, scalar_work, vector_work;
  FourierField vector_spectrum;
  Field signed_advecting;
  ShellField signed_q, opposite_q;
  Field div_b, div_u, inverse_density_alfven;
  bool legacy_split;
  Real reference_inverse_density;
};

} // namespace

MhdDiagnostics AnalyzeMhd(parthenon::ParameterInput &input, parthenon::FFTManager &fft,
                          const Field &rho, const Field &velocity, const Field &magnetic,
                          const Field &pressure, const Field &acceleration,
                          const Field &psi, const std::vector<double> &edges, Real length,
                          Real gamma, AnalysisCheckpoint &checkpoint,
                          bool transfers_enabled, bool mediators_enabled) {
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
  out.pressure_donors = transfers_enabled &&
                        input.GetOrAddBoolean(transfers_block, "pressure_donors", false);
  const bool inverse_density =
      transfers_enabled &&
      input.GetOrAddBoolean(transfers_block, "inverse_density", false);
  const bool elsasser_mediators =
      mediators_enabled && input.GetOrAddBoolean(mediators_block, "elsasser", false);
  PARTHENON_REQUIRE_THROWS(!out.IsHydro() ||
                               !(out.magnetic_projection || out.pressure_donors ||
                                 inverse_density || elsasser_mediators),
                           "Hydro analysis cannot use magnetic projection, inverse "
                           "density, or Elsasser options");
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
  if (elsasser_mediators)
    out.descriptions["mhd_elsasser_mediator_terms"] =
        "cascade uses u_P minus polarity*b_P; coupling uses b_P";
  const SnapshotOptions snapshot(input, out, transfers_enabled);
  const auto *setup = checkpoint.FindRestored("mhd/setup");
  if (setup) {
    for (const auto &[name, values] : *setup) {
      if (name.starts_with("stat/"))
        out.statistics.emplace(name.substr(5), values.at(0));
      else
        out.datasets.emplace(name, MhdDataset{{values.size()}, values});
    }
  }

  Columns matrices;
  bool donor_work = false;
  for (std::size_t q = 0; transfers_enabled && q < n; ++q) {
    const auto *saved = checkpoint.FindRestored("mhd/donor/" + std::to_string(q));
    if (saved)
      PlaceColumn(out, snapshot, matrices, *saved, q, n);
    else
      donor_work = true;
  }
  bool mediator_work = false;
  for (std::size_t p = 0; p < out.mediators.size(); ++p) {
    for (std::size_t q = 0; q < out.mediator_donors.size(); ++q) {
      const auto *saved =
          checkpoint.FindRestored(TriadKey(out.mediators[p], out.mediator_donors[q]));
      if (saved)
        PlaceTriad(out, snapshot, *saved, p, q);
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
    const bool legacy_split =
        transfers_enabled && input.GetOrAddBoolean(transfers_block, "legacy_split", true);
    TransferAnalysis analysis(ops, out, rho, velocity, magnetic, pressure, acceleration,
                              density_fraction, longitudinal_fraction, legacy_split,
                              inverse_density, !setup);
    if (!setup) {
      if (transfers_enabled || mediators_enabled) {
        checkpoint.Report(out.IsHydro() ? "Computing hydro shell energies"
                                        : "Computing MHD shell energies and helicities",
                          true);
        analysis.ExportEnergies();
        analysis.ExportExplicitTerms(viscosity, resistivity, psi);
      }
      out.statistics["setup_seconds"] = Maximum(timer.seconds());
      Columns values;
      for (const auto &[name, value] : out.statistics)
        values.emplace("stat/" + name, std::vector<double>{value});
      for (const auto &[name, dataset] : out.datasets)
        if (!name.starts_with("mhd_triad_")) values.emplace(name, dataset.values);
      checkpoint.Save("mhd/setup", std::move(values));
    }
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
          ops, analysis.SnapshotInputs(rho, pressure), snapshot, out);
    }
    timer.reset();
    if (donor_work)
      checkpoint.Report(out.IsHydro() ? "Computing hydro donor columns"
                                      : "Computing MHD and Elsasser donor columns",
                        true);
    for (std::size_t q = 0; donor_work && q < n; ++q) {
      const auto key = "mhd/donor/" + std::to_string(q);
      if (checkpoint.FindRestored(key)) continue;
      checkpoint.Report("MHD donor " + std::to_string(q + 1) + "/" + std::to_string(n));
      PARTHENON_INSTRUMENT_REGION("Donor column")
      Columns columns;
      analysis.BindDonor(q);
      if (conditioning) conditioning->Prepare(q);
      analysis.Standard(q, columns, analysis.velocity, analysis.alfven, analysis.magnetic,
                        analysis.thermal, true, conditioning.get());
      if (!out.IsHydro()) analysis.Elsasser(columns, analysis.velocity, analysis.alfven);
      ReduceColumns(columns);
      PlaceColumn(out, snapshot, matrices, columns, q, n);
      checkpoint.Save(key, std::move(columns));
    }
    if (snapshot.mediators.empty()) conditioning.reset();
    out.statistics["transfer_seconds"] = Maximum(timer.seconds());
    timer.reset();
    if (mediator_work)
      analysis.Mediators(checkpoint, elsasser_mediators, snapshot, conditioning.get());
    conditioning.reset();
    out.statistics["mediator_seconds"] = Maximum(timer.seconds());
    if (snapshot.enabled)
      AnalyzeSnapshot(ops, analysis.SnapshotInputs(rho, pressure), snapshot, out,
                      checkpoint);
  } else {
    out.statistics["transfer_seconds"] = 0;
    out.statistics["mediator_seconds"] = 0;
  }
  ExportMatrices(out, matrices, n);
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
  Field coarse("MHD rank-local low-pass output", points);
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
  const auto host = coarse.GetHostMirror();
  std::vector<double> buffer(points);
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
      std::copy_n(host.data(), points, buffer.data());
      writer.Put(io.InquireVariable<double>(name), buffer.data(), adios2::Mode::Sync);
    }
  }
  writer.EndStep();
  writer.Close();
}

} // namespace energy_transfer
