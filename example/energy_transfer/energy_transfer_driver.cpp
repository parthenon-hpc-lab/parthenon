// This file was made in part with generative AI.

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <adios2.h>
#include <openPMD/openPMD.hpp>

#include "analysis_checkpoint.hpp"
#include "analysis_options.hpp"
#include "energy_transfer_driver.hpp"
#include "mhd_diagnostics.hpp"
#include <parthenon/driver.hpp>
#include <utils/calc_spectrum.hpp>
#include <utils/instrument.hpp>

using namespace parthenon::driver::prelude;
using energy_transfer::AnalysisCheckpoint;
using energy_transfer::EnergyTransferDriver;
using namespace energy_transfer;

// Keep shell-transfer accumulations, MPI collectives, and output matrices in double
// precision even when the application is built with Real=float.
using TransferReal = double;

Packages_t ProcessPackages(std::unique_ptr<ParameterInput> &pin);
void ProblemGenerator(MeshBlock *pmb, ParameterInput *pin);

int main(int argc, char *argv[]) {
  ParthenonManager pman;
  pman.app_input->ProcessPackages = ProcessPackages;
  pman.app_input->ProblemGenerator = ProblemGenerator;

  auto manager_status = pman.ParthenonInitEnv(argc, argv);
  if (manager_status == ParthenonStatus::complete) {
    pman.ParthenonFinalize();
    return 0;
  }
  if (manager_status == ParthenonStatus::error) {
    pman.ParthenonFinalize();
    return 1;
  }

  int result = 0;
  try {
    NormalizeAnalysisInput(*pman.pinput);
  } catch (const std::exception &exception) {
    if (parthenon::Globals::my_rank == 0) std::cerr << exception.what() << '\n';
    pman.ParthenonFinalize();
    return 1;
  }
  pman.ParthenonInitPackagesAndMesh();
  try {
    EnergyTransferDriver driver(pman.pinput.get(), pman.app_input.get(),
                                pman.pmesh.get());
    driver.Execute();
  } catch (const energy_transfer::CheckpointError &exception) {
    if (parthenon::Globals::my_rank == 0) std::cerr << exception.what() << '\n';
    result = 1;
  }
  pman.ParthenonFinalize();
  return result;
}

Packages_t ProcessPackages(std::unique_ptr<ParameterInput> &pin) {
  Packages_t packages;

  auto package = std::make_shared<parthenon::StateDescriptor>("energy_transfer");

  // Only register mesh fields when not reading from an ADIOS2/bp5 file
  const bool read_from_file = pin->DoesParameterExist(input_block, "file");
  if (!read_from_file) {
    parthenon::Metadata m_scalar({parthenon::Metadata::Cell, parthenon::Metadata::Derived,
                                  parthenon::Metadata::OneCopy});
    parthenon::Metadata m_vector({parthenon::Metadata::Cell, parthenon::Metadata::Derived,
                                  parthenon::Metadata::OneCopy,
                                  parthenon::Metadata::Vector},
                                 std::vector<int>{3});

    package->AddField("rho", m_scalar);
    package->AddField("vel", m_vector);
    package->AddField("mag", m_vector);
    package->AddField("acc", m_vector);
    package->AddField("pres", m_scalar);
  }

  packages.Add(package);
  return packages;
}

void ProblemGenerator(MeshBlock *pmb, ParameterInput *pin) {}

template <typename Scalar>
static std::vector<Scalar> BuildShellEdges(const std::string &binning, int num_shells,
                                           int cells, int log_shells_per_octave) {
  std::vector<Scalar> edges;
  if (binning == "lin") {
    edges.push_back(0.5);
    for (int i = 1; i < num_shells; ++i)
      edges.push_back(0.5 + i);
    edges.push_back(Scalar(cells) / 2.0 * std::sqrt(3.0));
  } else if (binning == "log") {
    edges.push_back(0.0);
    const Scalar exponent =
        std::log(Scalar(cells) / 8.0) / std::log(2.0) * log_shells_per_octave + 1.0;
    for (int i = 0; i <= static_cast<int>(exponent) + 1; ++i) {
      edges.push_back(4.0 * std::pow(2.0, (Scalar(i) - 1.0) / log_shells_per_octave));
    }
  } else if (binning == "test") {
    edges = {0.5, 1.5, 2.5, 16.0, 26.5, 28.5, 32.0};
  } else {
    PARTHENON_FAIL("Unknown binning type: " + binning);
  }
  return edges;
}

// Relation between the source cells and this rank's box, in x, y, z order. The
// analysis cell pad * i takes the source cell stride * i. With padding, the cells
// in between start from zero and PadSpectrally fills them.
struct InputSampling {
  std::size_t stride, pad;
  Kokkos::Array<std::size_t, 3> cells; // analysis cells of the local box
  Kokkos::Array<std::size_t, 3> first; // first local cell with a source value
  Kokkos::Array<std::size_t, 3> count; // extent of the source selection
};

// Buffers for the source selection of one field in the precision of the input file. All
// fields share them, because allocating and initializing them takes as long as reading.
template <typename InputReal>
struct InputBuffers {
  Kokkos::View<InputReal *, Kokkos::HostSpace> host;
  // Only allocated for a conversion or sampling. Without a GPU this is the host buffer.
  Kokkos::View<InputReal *, Kokkos::DefaultExecutionSpace::memory_space> device;

  void ReserveHost(std::size_t size) {
    if (host.extent(0) != size)
      host = decltype(host)(
          Kokkos::view_alloc("Input field buffer", Kokkos::WithoutInitializing), size);
  }

  void CopyToDevice() {
    if (device.extent(0) != host.extent(0))
      device = Kokkos::create_mirror_view(
          Kokkos::view_alloc(Kokkos::WithoutInitializing,
                             Kokkos::DefaultExecutionSpace::memory_space{}),
          host);
    Kokkos::deep_copy(device, host);
  }
};

template <typename InputReal>
static void CopyInputField(InputBuffers<InputReal> &buffers,
                           parthenon::ParArray1D<Real> dest, std::size_t offset,
                           std::size_t dest_size, const InputSampling &map) {
  PARTHENON_INSTRUMENT
  const bool direct = map.stride == 1 && map.pad == 1;
  if constexpr (std::is_same_v<InputReal, Real>) {
    if (direct) {
      auto dest_sub =
          Kokkos::subview(dest, Kokkos::make_pair(offset, offset + dest_size));
      Kokkos::deep_copy(dest_sub, buffers.host);
      return;
    }
  }
  buffers.CopyToDevice();
  const auto staged = buffers.device;
  parthenon::par_for(
      "SampleInputField", std::size_t(0), dest_size - 1,
      KOKKOS_LAMBDA(const std::size_t idx) {
        std::size_t source = idx;
        if (!direct) {
          const Kokkos::Array<std::size_t, 3> cell{idx % map.cells[0],
                                                   (idx / map.cells[0]) % map.cells[1],
                                                   idx / (map.cells[0] * map.cells[1])};
          source = 0;
          for (int d = 2; d >= 0; --d) {
            const auto distance = cell[d] + map.pad - map.first[d];
            if (distance % map.pad != 0) {
              dest(offset + idx) = 0;
              return;
            }
            source = source * map.count[d] + map.stride * (distance / map.pad - 1);
          }
        }
        dest(offset + idx) = static_cast<Real>(staged(source));
      });
  Kokkos::fence();
}

// Trigonometric interpolation of fields that hold the source values at every pad-th
// cell and zeros elsewhere. Their spectrum repeats the source spectrum, so it is
// sufficient to keep the original modes. The source Nyquist modes are split evenly
// between both signs, which retains the source values.
static void PadSpectrally(parthenon::FFTManager *fft_mgr,
                          const parthenon::ParArray1D<Real> &fields, int pad) {
  PARTHENON_INSTRUMENT
  const auto nr = fft_mgr->size_real_space_box();
  const auto nf = fft_mgr->size_fourier_space_box();
  const auto grid = fft_mgr->GetKernelHelper();
  parthenon::ParArray1D<Kokkos::complex<Real>> spectrum("Padding spectrum", nf);
  const auto &box = grid.fourier_box;
  for (std::size_t c = 0; c < fields.extent(0) / nr; ++c) {
    Kokkos::fence();
    fft_mgr->Forward(fields.data() + c * nr, spectrum.data());
    Kokkos::fence();
    parthenon::par_for(
        "Remove spectral replicas", box.low[2], box.high[2], box.low[1], box.high[1],
        box.low[0], box.high[0], KOKKOS_LAMBDA(const int k, const int j, const int i) {
          const auto mode = grid.Wavevector(k, j, i);
          const int extent[]{grid.nx3, grid.nx2, grid.nx1};
          Real weight = pad * pad * pad;
          for (int d = 0; d < 3; ++d) {
            const auto excess = 2 * Kokkos::abs(mode[d]) * pad - extent[d];
            weight *= excess < 0 ? 1. : (excess == 0 ? 0.5 : 0.);
          }
          spectrum(grid.FourierFlatIndex(k, j, i)) *= weight;
        });
    Kokkos::fence();
    fft_mgr->Backward(spectrum.data(), fields.data() + c * nr);
    Kokkos::fence();
  }
}

KOKKOS_INLINE_FUNCTION
static int ComponentWavenumber(const std::array<int, 3> &kji_vec, const int dir) {
  return kji_vec[2 - dir];
}

// ============================================================================
// Helper: Shell-filter a field in Fourier space and IFFT to real space.
// Extracts modes with k_low < |k| <= k_high.
// FT_field: input Fourier coefficients (n_comp * fft_size_outbox)
// real_out: output real-space field (n_comp * fft_size_inbox)
// FT_scratch: working array (n_comp * fft_size_outbox)
// ============================================================================
static void ShellFilter(parthenon::FFTManager *fft_mgr, int n_comp,
                        const parthenon::ParArray1D<Kokkos::complex<Real>> &FT_field,
                        parthenon::ParArray1D<Kokkos::complex<Real>> &FT_scratch,
                        parthenon::ParArray1D<Real> &real_out, Real k_low, Real k_high) {
  auto fb = fft_mgr->fourier_space_box();
  auto kernel_helper = fft_mgr->GetKernelHelper();
  const auto fft_size_outbox = fft_mgr->size_fourier_space_box();
  const auto fft_size_inbox = fft_mgr->size_real_space_box();

  auto FT_in = FT_field.data();
  auto FT_out = FT_scratch.data();
  const int nc = n_comp;

  parthenon::par_for(
      "ShellFilter", fb.low[2], fb.high[2], fb.low[1], fb.high[1], fb.low[0], fb.high[0],
      KOKKOS_LAMBDA(const int k, const int j, const int i) {
        auto k_vec = kernel_helper.Wavevector(k, j, i);
        auto k_mag = Kokkos::sqrt(
            Real(k_vec[0] * k_vec[0] + k_vec[1] * k_vec[1] + k_vec[2] * k_vec[2]));
        auto idx = kernel_helper.FourierFlatIndex(k, j, i);
        bool in_shell = (k_mag > k_low) && (k_mag <= k_high);
        for (int n = 0; n < nc; n++) {
          FT_out[idx + n * fft_size_outbox] = in_shell ? FT_in[idx + n * fft_size_outbox]
                                                       : Kokkos::complex<Real>(0.0, 0.0);
        }
      });

  for (int n = 0; n < n_comp; n++) {
    fft_mgr->Backward(FT_scratch.data() + n * fft_size_outbox,
                      real_out.data() + n * fft_size_inbox);
  }
  Kokkos::fence();
}

// ============================================================================
// Helper: Fused shell-filter + spectral derivative.
// Computes d(field_Q)/dx_dir for modes in shell (k_low, k_high].
// Result stored in deriv_out (single component, fft_size_inbox).
// FT_field_comp: single component of Fourier field (fft_size_outbox)
// ============================================================================
static void ShellFilterDerivative(
    parthenon::FFTManager *fft_mgr,
    const parthenon::ParArray1D<Kokkos::complex<Real>> &FT_field_full, int comp_offset,
    parthenon::ParArray1D<Kokkos::complex<Real>> &FT_scratch, int scratch_offset,
    parthenon::ParArray1D<Real> &deriv_out, int out_offset, Real k_low, Real k_high,
    int dir, Real two_pi_over_L) {
  auto fb = fft_mgr->fourier_space_box();
  auto kernel_helper = fft_mgr->GetKernelHelper();
  const auto fft_size_outbox = fft_mgr->size_fourier_space_box();

  auto FT_in = FT_field_full.data();
  auto FT_out = FT_scratch.data();
  const Kokkos::complex<Real> imag_unit(0.0, 1.0);
  const int d = dir;
  const Real scale = two_pi_over_L;
  const std::size_t in_off = comp_offset;
  const std::size_t out_off = scratch_offset;

  parthenon::par_for(
      "ShellFilterDeriv", fb.low[2], fb.high[2], fb.low[1], fb.high[1], fb.low[0],
      fb.high[0], KOKKOS_LAMBDA(const int k, const int j, const int i) {
        auto k_vec = kernel_helper.Wavevector(k, j, i);
        auto k_mag = Kokkos::sqrt(
            Real(k_vec[0] * k_vec[0] + k_vec[1] * k_vec[1] + k_vec[2] * k_vec[2]));
        auto idx = kernel_helper.FourierFlatIndex(k, j, i);
        bool in_shell = (k_mag > k_low) && (k_mag <= k_high);
        Real k_phys = scale * ComponentWavenumber(k_vec, d);
        FT_out[idx + out_off] = in_shell ? imag_unit * k_phys * FT_in[idx + in_off]
                                         : Kokkos::complex<Real>(0.0, 0.0);
      });

  fft_mgr->Backward(FT_scratch.data() + scratch_offset, deriv_out.data() + out_offset);
  Kokkos::fence();
}

// ============================================================================
// Helper: Spectral divergence of a 3-component vector field.
// FT_vec: 3 * fft_size_outbox complex values
// div_out: fft_size_inbox real values
// ============================================================================
static void SpectralDivergence(parthenon::FFTManager *fft_mgr,
                               const parthenon::ParArray1D<Kokkos::complex<Real>> &FT_vec,
                               parthenon::ParArray1D<Kokkos::complex<Real>> &FT_scratch,
                               parthenon::ParArray1D<Real> &div_out, Real two_pi_over_L) {
  auto fb = fft_mgr->fourier_space_box();
  auto kernel_helper = fft_mgr->GetKernelHelper();
  const auto fft_size_outbox = fft_mgr->size_fourier_space_box();

  auto FT_in = FT_vec.data();
  auto FT_out = FT_scratch.data();
  const Kokkos::complex<Real> imag_unit(0.0, 1.0);
  const Real scale = two_pi_over_L;

  parthenon::par_for(
      "SpectralDiv", fb.low[2], fb.high[2], fb.low[1], fb.high[1], fb.low[0], fb.high[0],
      KOKKOS_LAMBDA(const int k, const int j, const int i) {
        auto k_vec = kernel_helper.Wavevector(k, j, i);
        auto idx = kernel_helper.FourierFlatIndex(k, j, i);
        // div = i*(kx*Fx + ky*Fy + kz*Fz)
        auto sum = Kokkos::complex<Real>(0.0, 0.0);
        for (int d = 0; d < 3; d++) {
          Real k_phys = scale * ComponentWavenumber(k_vec, d);
          sum += k_phys * FT_in[idx + d * fft_size_outbox];
        }
        FT_out[idx] = imag_unit * sum;
      });

  fft_mgr->Backward(FT_scratch.data(), div_out.data());
  Kokkos::fence();
}

// ============================================================================
// Direct kinetic flux at each shell edge, using X = U or W = sqrt(rho) U.
// X_< contains (edges.front(), cutoff], X_> contains (cutoff, edges.back()].
// These products equal sum_{K>=s,Q<s} T(K,Q), without constructing T:
//   A = -sum_x X_> . (U . grad) X_<
//   C = -0.5 sum_x X_> . X_< div(U)
// Positive flux transfers energy toward larger wavenumbers. As for the shell
// matrices, these are spatial sums, not volume averages. The advecting U is full.
// ============================================================================
static void CrossScaleFlux(parthenon::FFTManager *fft_mgr,
                           const parthenon::ParArray1D<Kokkos::complex<Real>> &FT_field,
                           const parthenon::ParArray1D<Real> &velocity,
                           const parthenon::ParArray1D<Real> &div_velocity,
                           parthenon::ParArray1D<Kokkos::complex<Real>> &FT_scratch,
                           const std::vector<Real> &edges, Real two_pi_over_L,
                           parthenon::HostArray2D<TransferReal> &flux,
                           AnalysisCheckpoint &checkpoint, const std::string &name) {
  checkpoint.Report("Computing " + name, true);
  PARTHENON_INSTRUMENT
  const auto nr = fft_mgr->size_real_space_box();
  const auto nf = fft_mgr->size_fourier_space_box();
  parthenon::ParArray1D<Real> low("flux_low", 3 * nr);
  parthenon::ParArray1D<Real> high("flux_high", 3 * nr);
  parthenon::ParArray1D<Real> advection("flux_advection", 3 * nr);
  parthenon::ParArray1D<Real> derivative("flux_derivative", nr);

  // At the first/last edge one side is empty, so both endpoint fluxes are zero.
  for (std::size_t s = 1; s + 1 < edges.size(); ++s) {
    const auto key = name + "/" + std::to_string(s);
    if (checkpoint.FindRestored(key)) continue;
    checkpoint.Report(name + " cutoff " + std::to_string(s) + "/" +
                      std::to_string(edges.size() - 2));
    ShellFilter(fft_mgr, 3, FT_field, FT_scratch, low, edges.front(), edges[s]);
    ShellFilter(fft_mgr, 3, FT_field, FT_scratch, high, edges[s], edges.back());
    Kokkos::deep_copy(advection, 0.0);
    for (int c = 0; c < 3; ++c) {
      for (int d = 0; d < 3; ++d) {
        ShellFilterDerivative(fft_mgr, FT_field, c * nf, FT_scratch, 0, derivative, 0,
                              edges.front(), edges[s], d, two_pi_over_L);
        const auto out_offset = c * nr;
        const auto vel_offset = d * nr;
        parthenon::par_for(
            "FluxAdvection", std::size_t(0), nr - 1,
            KOKKOS_LAMBDA(const std::size_t idx) {
              advection(out_offset + idx) += velocity(vel_offset + idx) * derivative(idx);
            });
      }
    }

    std::array<TransferReal, 2> sums{{0.0, 0.0}};
    Kokkos::parallel_reduce(
        "FluxReduce", Kokkos::RangePolicy<>(0, 3 * nr),
        KOKKOS_LAMBDA(const std::size_t idx, TransferReal &adv, TransferReal &comp) {
          const auto h = static_cast<TransferReal>(high(idx));
          adv -= h * static_cast<TransferReal>(advection(idx));
          comp -= 0.5 * h * static_cast<TransferReal>(low(idx)) *
                  static_cast<TransferReal>(div_velocity(idx % nr));
        },
        sums[0], sums[1]);
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
#endif
    flux(s, 0) = sums[0];
    flux(s, 1) = sums[1];
    flux(s, 2) = sums[0] + sums[1];
    checkpoint.Save(key, {{"flux", {flux(s, 0), flux(s, 1), flux(s, 2)}}});
  }
}

// ============================================================================
// Main Execute method
// ============================================================================
parthenon::DriverStatus EnergyTransferDriver::Execute() {
  PreExecute();
  PARTHENON_INSTRUMENT

  // --- Configuration ---
  const bool legacy = Enabled(*pinput, legacy_block);
  const auto binning = pinput->GetOrAddString(theory_block, "binning", "lin");
  const auto side = pmesh->mesh_size.nx(parthenon::X1DIR);
  const int default_shells =
      std::min(20, static_cast<int>(0.5 + std::sqrt(3.) * side / 2));
  const auto num_shells =
      pinput->GetOrAddInteger(theory_block, "num_shells", default_shells);
  const auto compute_BB =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_BB", false);
  const auto compute_BUT =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_BUT", false);
  const auto compute_UBTb =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_UBTb", false);
  const auto compute_BUPbb =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_BUPbb", false);
  const auto compute_UBPbb =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_UBPbb", false);
  const auto compute_PU =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_PU", false);
  const auto compute_FU =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_FU", false);
  const auto physics =
      pinput->GetOrAddString(input_block, "physics", "mhd", {"hydro", "mhd"});
  const bool hydro = physics == "hydro";
  const bool compute_transfers = Enabled(*pinput, transfers_block);
  const bool compute_mediators = Enabled(*pinput, mediators_block);
  const bool compute_theory = SnapshotEnabled(*pinput);
  const bool compute_mhd = compute_transfers || compute_mediators || compute_theory;
  const bool restrict = Enabled(*pinput, low_pass_block);
  const auto low_pass_resolution =
      restrict ? pinput->GetOrAddInteger(low_pass_block, "resolution", 0) : 0;
  const bool low_pass_only =
      restrict && pinput->GetOrAddBoolean(low_pass_block, "only", false);
  const auto compute_UU =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_UU", false);
  PARTHENON_REQUIRE_THROWS(low_pass_resolution >= 0 &&
                               (!low_pass_only || low_pass_resolution > 0),
                           "low_pass_only requires a positive low_pass_resolution");
  const bool need_pressure = compute_PU || compute_mhd || low_pass_resolution > 0;
  const bool need_acceleration =
      compute_FU || ((compute_mhd || low_pass_resolution > 0) &&
                     pinput->GetOrAddBoolean(input_block, "read_acceleration", false));
  const bool need_psi =
      compute_mhd && !hydro && pinput->GetOrAddBoolean(input_block, "read_psi", false);
  const auto compute_flux_U =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_flux_U", false);
  const auto compute_flux_W =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_flux_W", false);
  const bool compute_shell_transfers = compute_UU || compute_BB || compute_BUT ||
                                       compute_UBTb || compute_BUPbb || compute_UBPbb ||
                                       compute_PU || compute_FU;

  // energy spectra config
  const auto compute_spec_U =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_spec_U", false);
  const auto compute_spec_rho =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_spec_rho", false);
  const auto compute_spec_W =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_spec_W", false);
  const auto compute_spec_B =
      legacy && pinput->GetOrAddBoolean(legacy_block, "compute_spec_B", false);

  // Input data config
  const bool read_from_file = pinput->DoesParameterExist(input_block, "file");
  const auto input_file =
      read_from_file ? pinput->GetString(input_block, "file") : std::string();
  const auto stride = pinput->GetOrAddInteger(input_block, "stride", 1);
  PARTHENON_REQUIRE_THROWS(stride > 0, "analysis/input/stride must be positive");
  PARTHENON_REQUIRE_THROWS(stride == 1 || read_from_file,
                           "analysis/input/stride requires input_file");
  const auto input_stride = static_cast<std::size_t>(stride);
  const auto pad = pinput->GetOrAddInteger(
      input_block, "pad", 1,
      "Analyze on a mesh refined by this factor. Zero-pads the input spectra to "
      "suppress aliasing of the products");
  PARTHENON_REQUIRE_THROWS(pad > 0, "analysis/input/pad must be positive");
  PARTHENON_REQUIRE_THROWS(pad == 1 || read_from_file,
                           "analysis/input/pad requires an input file");
  const auto input_quantity_type =
      read_from_file ? pinput->GetOrAddString(input_block, "quantity_type", "primitive")
                     : std::string("primitive");
  PARTHENON_REQUIRE_THROWS(input_quantity_type == "primitive" ||
                               input_quantity_type == "conserved",
                           "analysis/input/quantity_type must be 'primitive' "
                           "or 'conserved'");
  PARTHENON_REQUIRE_THROWS(!need_psi || read_from_file,
                           "analysis/input/read_psi requires an input file");
  const bool input_conserved = input_quantity_type == "conserved";
  const bool need_gamma =
      (input_conserved && need_pressure) || compute_mhd || low_pass_resolution > 0;
  const Real gamma =
      need_gamma ? pinput->GetOrAddReal(input_block, "gamma", 5.0 / 3.0) : 0.0;
  PARTHENON_REQUIRE_THROWS(!need_gamma || (std::isfinite(gamma) && gamma > 1),
                           "analysis/input/gamma must be finite and greater than one");
  const auto output_file = pinput->GetOrAddString(output_block, "file", "transfer");
  const auto output_number = pinput->GetOrAddInteger(output_block, "iteration", 0);
  if (output_number < 0) {
    PARTHENON_FAIL("analysis/output/iteration must be non-negative");
  }

  const auto low_pass_output =
      low_pass_resolution > 0 ? pinput->GetString(low_pass_block, "file") : std::string();
  const auto low_pass_cutoff =
      low_pass_resolution > 0
          ? pinput->GetOrAddReal(low_pass_block, "cutoff", 0.5 * low_pass_resolution)
          : Real(0);
  AnalysisCheckpoint checkpoint(*pinput, input_file,
                                low_pass_only ? low_pass_output : output_file,
                                output_number, low_pass_only);
  std::optional<AnalysisCheckpoint> restriction;
  if (!low_pass_only && low_pass_resolution > 0)
    restriction.emplace(*pinput, input_file, low_pass_output, output_number, true);
  if (checkpoint.Complete() && (!restriction || restriction->Complete())) {
    Driver::PostExecute(DriverStatus::complete);
    return DriverStatus::complete;
  }
  const bool write_output = parthenon::Globals::my_rank == 0;

  auto mesh_size = pmesh->mesh_size;
  const auto Nx = mesh_size.nx(parthenon::X1DIR);
  const auto Ny = mesh_size.nx(parthenon::X2DIR);
  const auto Nz = mesh_size.nx(parthenon::X3DIR);
  const Real Lx = pinput->GetReal("parthenon/mesh", "x1max") -
                  pinput->GetReal("parthenon/mesh", "x1min");
  if (compute_mhd || low_pass_resolution > 0) {
    const Real Ly = pinput->GetReal("parthenon/mesh", "x2max") -
                    pinput->GetReal("parthenon/mesh", "x2min");
    const Real Lz = pinput->GetReal("parthenon/mesh", "x3max") -
                    pinput->GetReal("parthenon/mesh", "x3min");
    const auto tolerance = 8 * std::numeric_limits<Real>::epsilon() * Lx;
    PARTHENON_REQUIRE_THROWS(Nx == Ny && Nx == Nz && Lx > 0 &&
                                 std::abs(Lx - Ly) <= tolerance &&
                                 std::abs(Lx - Lz) <= tolerance,
                             "MHD diagnostics require a cubic grid and domain");
    for (const char *name :
         {"ix1_bc", "ox1_bc", "ix2_bc", "ox2_bc", "ix3_bc", "ox3_bc"}) {
      PARTHENON_REQUIRE_THROWS(pinput->GetString("parthenon/mesh", name) == "periodic",
                               "MHD diagnostics require periodic boundaries");
    }
  }
  const Real two_pi_over_L = 2.0 * M_PI / Lx;

  // Build shell edges
  PARTHENON_REQUIRE_THROWS(num_shells > 0, "energy_transfer/num_shells must be positive");
  const int log_shells_per_octave =
      binning == "log" ? pinput->GetOrAddInteger(theory_block, "log_shells_per_octave", 4)
                       : 4;
  PARTHENON_REQUIRE_THROWS(log_shells_per_octave > 0,
                           "energy_transfer/log_shells_per_octave must be positive");
  const auto shell_edges =
      BuildShellEdges<Real>(binning, num_shells, Nx, log_shells_per_octave);
  const int n_shells = static_cast<int>(shell_edges.size()) - 1;
  for (int s = 0; s < n_shells; ++s) {
    PARTHENON_REQUIRE_THROWS(shell_edges[s] < shell_edges[s + 1],
                             "Energy transfer shell edges must be strictly increasing; "
                             "reduce num_shells for this mesh resolution");
  }

  if (parthenon::Globals::my_rank == 0) {
    std::cout << "Energy transfer analysis: " << n_shells
              << " shells, binning=" << binning << std::endl;
    std::cout << "Shell edges: ";
    for (const auto &e : shell_edges)
      std::cout << e << " ";
    std::cout << std::endl;
  }

  checkpoint.Report("Preparing FFT layout and input fields", true);

  // --- Get FFT infrastructure ---
  PARTHENON_REQUIRE_THROWS(pmesh->DefaultNumPartitions() == 1,
                           "Only pack_size=-1 currently supported for energy transfer.");
  auto FFTMgr = pmesh->GetFFTManager();
  auto UniformGridHelper = pmesh->GetUniformGridHelper();
  const auto fft_size_inbox = FFTMgr->size_real_space_box();
  const auto fft_size_outbox = FFTMgr->size_fourier_space_box();

  // --- Allocate real-space working arrays (only what's needed) ---
  const bool need_mag =
      compute_BB || compute_BUT || compute_UBTb || compute_BUPbb || compute_UBPbb;
  PARTHENON_REQUIRE_THROWS(
      !hydro || !(need_mag || compute_spec_B),
      "Hydro analysis cannot calculate magnetic transfers or spectra");
  const bool need_b_flat = compute_BUT || compute_UBTb;
  const bool need_FT_b = compute_UBTb;
  const bool need_DivU = compute_UU || compute_BB;
  const bool need_FT_W = compute_UU || compute_UBTb || compute_UBPbb || compute_BUT ||
                         compute_BUPbb || compute_PU || compute_FU;
  const bool need_scalar_scratch = compute_UBTb || compute_BUPbb;
  const bool need_mag_loaded =
      !hydro && (need_mag || compute_spec_B || compute_mhd || low_pass_resolution > 0 ||
                 (input_conserved && need_pressure));

  parthenon::ParArray1D<Real> rho_flat("rho_flat", fft_size_inbox);
  parthenon::ParArray1D<Real> vel_flat("vel_flat", 3 * fft_size_inbox);
  parthenon::ParArray1D<Real> mag_flat("mag_flat",
                                       need_mag_loaded ? 3 * fft_size_inbox : 0);
  parthenon::ParArray1D<Real> W_flat(
      "W_flat", !low_pass_only && (need_FT_W || compute_spec_W || compute_flux_W)
                    ? 3 * fft_size_inbox
                    : 0);
  parthenon::ParArray1D<Real> pres_flat("pres_flat", need_pressure ? fft_size_inbox : 0);
  parthenon::ParArray1D<Real> acc_flat("acc_flat",
                                       need_acceleration ? 3 * fft_size_inbox : 0);
  parthenon::ParArray1D<Real> psi_flat("psi_flat", need_psi ? fft_size_inbox : 0);
  double input_time = std::numeric_limits<double>::quiet_NaN();
  energy_transfer::SnapshotIdentity identity;
  double source_low_pass_cutoff = std::numeric_limits<double>::quiet_NaN();
  std::string source_restriction;
  std::vector<double> source_position, source_spacing;
  const auto provenance = compute_theory
                              ? pinput->GetOrAddString(input_block, "provenance", "")
                              : std::string();

  // --- Load fields: either from ADIOS2/bp5 file or from existing meshblock data ---
  const adios2::Dims mesh_shape = {static_cast<std::size_t>(Nz),
                                   static_cast<std::size_t>(Ny),
                                   static_cast<std::size_t>(Nx)};
  adios2::Dims source_shape(3);
  for (int d = 0; d < 3; ++d) {
    PARTHENON_REQUIRE_THROWS(mesh_shape[d] % pad == 0,
                             "The mesh must be divisible by analysis/input/pad");
    source_shape[d] = mesh_shape[d] / pad * input_stride;
  }
  if (read_from_file) {
    PARTHENON_INSTRUMENT_REGION("Read input file")
    PARTHENON_REQUIRE_THROWS(
        input_file.size() >= 3 && input_file.substr(input_file.size() - 3) == ".bp",
        "input_file must be an ADIOS2/bp5 file (ending in .bp), got: " + input_file);

    // BP5 reads rectangular selections. Bound the selection by the first and
    // last retained cells in this rank's box, in z, y, x order.
    const auto &local_box = UniformGridHelper->local_mesh_box;
    adios2::Dims start(3), count(3);
    InputSampling sampling{input_stride, static_cast<std::size_t>(pad)};
    for (int d = 0; d < 3; ++d) {
      const auto low = local_box.low[2 - d], high = local_box.high[2 - d];
      const auto first = (low + pad - 1) / pad, last = high / pad;
      PARTHENON_REQUIRE_THROWS(last >= first,
                               "analysis/input/pad exceeds the FFT box of a rank");
      start[d] = input_stride * first;
      count[d] = input_stride * (last - first) + 1;
      sampling.cells[2 - d] = local_box.size[2 - d];
      sampling.first[2 - d] = first * pad - low;
      sampling.count[2 - d] = count[d];
    }
    const auto source_points = count[0] * count[1] * count[2];

    adios2::ADIOS adios(MPI_COMM_WORLD);
    adios2::IO io = adios.DeclareIO("InputReader");
    adios2::Engine reader = io.Open(input_file, adios2::Mode::Read);
    reader.BeginStep();

    const auto input_variable_prefix =
        pinput->GetOrAddString(input_block, "variable_prefix", "");
    auto time = io.InquireAttribute<double>("energy_transfer_time");
    const auto meshes = input_variable_prefix.find("/meshes");
    const auto source_iteration = meshes == std::string::npos
                                      ? std::string()
                                      : input_variable_prefix.substr(0, meshes);
    if (!time && !source_iteration.empty())
      time = io.InquireAttribute<double>(source_iteration + "/time");
    if (time && !time.Data().empty()) input_time = time.Data()[0];
    if (compute_theory || low_pass_resolution > 0) {
      const auto attribute = [&](const std::string &name) {
        const auto value = io.InquireAttribute<std::string>(name);
        return value && !value.Data().empty() ? value.Data()[0] : std::string();
      };
      identity.parent = attribute("energy_transfer_source");
      identity.iteration = attribute("energy_transfer_source_iteration");
      identity.revision = attribute("energy_transfer_source_revision");
      identity.solver_deck = attribute("energy_transfer_source_deck");
      source_restriction = attribute("energy_transfer_restriction");
      const auto identity_cycle = io.InquireAttribute<int>("energy_transfer_cycle");
      const auto time_unit = io.InquireAttribute<double>("energy_transfer_time_unit");
      const auto cutoff = io.InquireAttribute<double>("energy_transfer_low_pass_cutoff");
      if (identity_cycle && !identity_cycle.Data().empty())
        identity.cycle = identity_cycle.Data()[0];
      if (time_unit && !time_unit.Data().empty())
        identity.time_unit = time_unit.Data()[0];
      if (cutoff && !cutoff.Data().empty()) source_low_pass_cutoff = cutoff.Data()[0];
      if (!source_iteration.empty()) {
        identity.iteration = source_iteration;
        const auto cycle = io.InquireAttribute<int>(source_iteration + "/NCycle");
        const auto units = io.InquireAttribute<double>(source_iteration + "/timeUnitSI");
        const auto spacing =
            io.InquireAttribute<double>(input_variable_prefix + "/gridSpacing");
        if (cycle && !cycle.Data().empty()) identity.cycle = cycle.Data()[0];
        if (units && !units.Data().empty()) identity.time_unit = units.Data()[0];
        if (spacing) source_spacing = spacing.Data();
        identity.revision = attribute(source_iteration + "/ParthenonGitHash");
        identity.solver_deck = attribute(source_iteration + "/InputFile");
      }
    }
    auto join_input_name = [&](const std::string &mesh,
                               const std::string &field) -> std::string {
      std::string name = input_variable_prefix;
      auto append = [&](const std::string &part) {
        if (part.empty()) return;
        if (!name.empty() && name.back() != '/') name += "/";
        name += part;
      };
      append(mesh);
      append(field);
      return name;
    };
    auto input_name = [&](const std::string &mesh_param, const std::string &field_param,
                          const std::string &flat_default,
                          const std::string &component_default) -> std::string {
      const auto mesh = pinput->GetOrAddString(input_block, mesh_param, std::string(""));
      const auto field_default = mesh.empty() ? flat_default : component_default;
      const auto field = pinput->GetOrAddString(input_block, field_param, field_default);
      return join_input_name(mesh, field);
    };

    auto validate_shape = [&](const std::string &name, const adios2::Dims &shape) {
      PARTHENON_REQUIRE_THROWS(shape.size() == 3, "ADIOS2 variable '" + name +
                                                      "' must be three-dimensional");
      PARTHENON_REQUIRE_THROWS(
          shape == source_shape,
          "ADIOS2 variable '" + name + "' dimensions [" + std::to_string(shape[0]) +
              ", " + std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
              "] do not match mesh dimensions times input_stride / pad [" +
              std::to_string(source_shape[0]) + ", " + std::to_string(source_shape[1]) +
              ", " + std::to_string(source_shape[2]) + "]");
    };

    std::tuple<InputBuffers<double>, InputBuffers<float>> input_buffers;
    auto read_field = [&](const std::string &name, parthenon::ParArray1D<Real> dest,
                          const std::size_t offset) {
      checkpoint.Report("Reading input field " + name, true);
      auto read = [&](auto var, auto zero) {
        using InputReal = decltype(zero);
        validate_shape(name, var.Shape());
        auto &buffers = std::get<InputBuffers<InputReal>>(input_buffers);
        buffers.ReserveHost(source_points);
        var.SetSelection({start, count});
        {
          PARTHENON_INSTRUMENT_REGION("Read input selection")
          reader.Get(var, buffers.host.data(), adios2::Mode::Sync);
        }
        CopyInputField(buffers, dest, offset, fft_size_inbox, sampling);
      };

      if (auto var = io.InquireVariable<double>(name)) {
        read(var, double{});
      } else if (auto var = io.InquireVariable<float>(name)) {
        read(var, float{});
      } else {
        PARTHENON_FAIL("Variable '" + name + "' not found as float or double in " +
                       input_file);
      }
    };

    const auto rho_name = input_name("rho_mesh", "rho_field", "rho", "SCALAR");
    if (compute_theory) {
      const auto position = io.InquireAttribute<double>(rho_name + "/position");
      if (position) source_position = position.Data();
    }
    read_field(rho_name, rho_flat, 0);

    if (input_conserved) {
      read_field(input_name("momentum_mesh", "momentum_x_field", "mom_x", "x"), vel_flat,
                 0);
      read_field(input_name("momentum_mesh", "momentum_y_field", "mom_y", "y"), vel_flat,
                 fft_size_inbox);
      read_field(input_name("momentum_mesh", "momentum_z_field", "mom_z", "z"), vel_flat,
                 2 * fft_size_inbox);
    } else {
      read_field(input_name("velocity_mesh", "velocity_x_field", "vel_x", "x"), vel_flat,
                 0);
      read_field(input_name("velocity_mesh", "velocity_y_field", "vel_y", "y"), vel_flat,
                 fft_size_inbox);
      read_field(input_name("velocity_mesh", "velocity_z_field", "vel_z", "z"), vel_flat,
                 2 * fft_size_inbox);
    }

    if (need_mag_loaded) {
      read_field(input_name("magnetic_mesh", "magnetic_x_field", "mag_x", "x"), mag_flat,
                 0);
      read_field(input_name("magnetic_mesh", "magnetic_y_field", "mag_y", "y"), mag_flat,
                 fft_size_inbox);
      read_field(input_name("magnetic_mesh", "magnetic_z_field", "mag_z", "z"), mag_flat,
                 2 * fft_size_inbox);
    }

    if (need_pressure) {
      if (input_conserved) {
        read_field(input_name("total_energy_mesh", "total_energy_field", "total_energy",
                              "SCALAR"),
                   pres_flat, 0);
      } else {
        read_field(input_name("pressure_mesh", "pressure_field", "pres", "SCALAR"),
                   pres_flat, 0);
      }
    }

    if (need_psi)
      read_field(input_name("psi_mesh", "psi_field", "psi", "SCALAR"), psi_flat, 0);

    if (need_acceleration) {
      read_field(input_name("acceleration_mesh", "acceleration_x_field", "acc_x", "x"),
                 acc_flat, 0);
      read_field(input_name("acceleration_mesh", "acceleration_y_field", "acc_y", "y"),
                 acc_flat, fft_size_inbox);
      read_field(input_name("acceleration_mesh", "acceleration_z_field", "acc_z", "z"),
                 acc_flat, 2 * fft_size_inbox);
    }

    if (input_conserved) {
      parthenon::par_for(
          "ConvertMomentumToVelocity", std::size_t(0), fft_size_inbox - 1,
          KOKKOS_LAMBDA(const std::size_t idx) {
            if (pad > 1 && rho_flat(idx) == 0) return; // no source value yet
            const Real inv_rho = 1.0 / rho_flat(idx);
            for (int n = 0; n < 3; n++) {
              vel_flat(n * fft_size_inbox + idx) *= inv_rho;
            }
          });
      Kokkos::fence();

      if (need_pressure) {
        const Real gm1 = gamma - 1.0;
        parthenon::par_for(
            "ConvertTotalEnergyToPressure", std::size_t(0), fft_size_inbox - 1,
            KOKKOS_LAMBDA(const std::size_t idx) {
              if (pad > 1 && rho_flat(idx) == 0) return;
              Real v2 = 0.0;
              Real b2 = 0.0;
              for (int n = 0; n < 3; n++) {
                const Real v = vel_flat(n * fft_size_inbox + idx);
                v2 += v * v;
                if (need_mag_loaded) {
                  const Real b = mag_flat(n * fft_size_inbox + idx);
                  b2 += b * b;
                }
              }
              pres_flat(idx) =
                  gm1 * (pres_flat(idx) - 0.5 * rho_flat(idx) * v2 - 0.5 * b2);
            });
        Kokkos::fence();
        if (!need_mag && !compute_spec_B && !compute_mhd && low_pass_resolution == 0) {
          mag_flat = parthenon::ParArray1D<Real>();
        }
      }
    }

    reader.EndStep();
    reader.Close();
    if (pad > 1) {
      checkpoint.Report("Zero-padding input spectra", true);
      for (const auto &field :
           {rho_flat, vel_flat, mag_flat, pres_flat, acc_flat, psi_flat})
        PadSpectrally(FFTMgr, field, pad);
      Real min_rho;
      Kokkos::parallel_reduce(
          "Minimum padded density", fft_size_inbox,
          KOKKOS_LAMBDA(const std::size_t idx, Real &value) {
            value = Kokkos::min(value, rho_flat(idx));
          },
          Kokkos::Min<Real>(min_rho));
      PARTHENON_REQUIRE_THROWS(min_rho > 0,
                               "The density interpolated for analysis/input/pad is not "
                               "positive. Use pad=1 for snapshots with strong shocks");
    }

  } else {
    // Gather from existing Parthenon meshblock fields
    auto &md = pmesh->mesh_data.Get();
    IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
    IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
    IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);

    auto rho_var = md->PackVariables(std::vector<std::string>{"rho"});
    auto vel_var = md->PackVariables(std::vector<std::string>{"vel"});

    auto helper = UniformGridHelper->GetKernelHelper();
    const int num_blocks = pmesh->GetNumMeshBlocksThisRank();

    parthenon::par_for(
        "GatherFields", 0, num_blocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          const auto idx = helper.FlatIndex(b, k, j, i);
          rho_flat(idx) = rho_var(b, 0, k, j, i);
          for (int n = 0; n < 3; n++) {
            vel_flat(n * fft_size_inbox + idx) = vel_var(b, n, k, j, i);
          }
        });

    if (need_mag_loaded) {
      auto mag_var = md->PackVariables(std::vector<std::string>{"mag"});
      parthenon::par_for(
          "GatherMag", 0, num_blocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
          KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
            const auto idx = helper.FlatIndex(b, k, j, i);
            for (int n = 0; n < 3; n++) {
              mag_flat(n * fft_size_inbox + idx) = mag_var(b, n, k, j, i);
            }
          });
    }

    if (need_pressure) {
      auto pres_var = md->PackVariables(std::vector<std::string>{"pres"});
      parthenon::par_for(
          "GatherPres", 0, num_blocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
          KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
            const auto idx = helper.FlatIndex(b, k, j, i);
            pres_flat(idx) = pres_var(b, 0, k, j, i);
          });
    }

    if (need_acceleration) {
      auto acc_var = md->PackVariables(std::vector<std::string>{"acc"});
      parthenon::par_for(
          "GatherAcc", 0, num_blocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
          KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
            const auto idx = helper.FlatIndex(b, k, j, i);
            for (int n = 0; n < 3; n++) {
              acc_flat(n * fft_size_inbox + idx) = acc_var(b, n, k, j, i);
            }
          });
    }
  }

  if (low_pass_resolution > 0) {
    auto &low_pass = low_pass_only ? checkpoint : *restriction;
    if (!low_pass.Complete()) {
      low_pass.PublishLowPass([&](const std::string &filename,
                                  const std::string &signature) {
        energy_transfer::WriteLowPass(
            *FFTMgr, low_pass_resolution, low_pass_cutoff, filename,
            read_from_file ? input_file : "mesh fields", rho_flat, vel_flat, mag_flat,
            pres_flat, acc_flat, Lx, gamma, input_time, identity, signature, low_pass);
      });
    }
    restriction.reset();
  }
  if (low_pass_only || checkpoint.Complete()) {
    Driver::PostExecute(DriverStatus::complete);
    return DriverStatus::complete;
  }

  energy_transfer::MhdDiagnostics mhd;
  if (compute_mhd) {
    // Keep MHD shell membership independent of Real precision. In particular,
    // an exactly on-edge lattice mode belongs to the lower shell.
    const auto mhd_edges =
        BuildShellEdges<double>(binning, num_shells, Nx, log_shells_per_octave);
    mhd = energy_transfer::AnalyzeMhd(
        *pinput, *FFTMgr, rho_flat, vel_flat, mag_flat, pres_flat, acc_flat, psi_flat,
        mhd_edges, Lx, gamma, checkpoint, compute_transfers, compute_mediators, !legacy);
  }

  // --- Allocate transfer matrices (host 2D views) ---
  auto make_matrix = [&](const std::string &name, const bool enabled) {
    const int n = enabled ? n_shells : 0;
    return parthenon::HostArray2D<TransferReal>(name, n, n);
  };
  auto UUA_matrix = make_matrix("UUA", compute_UU);
  auto UUC_matrix = make_matrix("UUC", compute_UU);
  auto BBA_matrix = make_matrix("BBA", compute_BB);
  auto BBC_matrix = make_matrix("BBC", compute_BB);
  auto BUT_matrix = make_matrix("BUT", compute_BUT);
  auto UBTb_matrix = make_matrix("UBTb", compute_UBTb);
  auto UBTbA_matrix = make_matrix("UBTbA", compute_UBTb);
  auto UBTbC_matrix = make_matrix("UBTbC", compute_UBTb);
  auto BUPbb_matrix = make_matrix("BUPbb", compute_BUPbb);
  auto UBPbb_matrix = make_matrix("UBPbb", compute_UBPbb);
  auto PU_matrix = make_matrix("PU", compute_PU);
  auto FU_matrix = make_matrix("FU", compute_FU);

  const std::vector<parthenon::HostArray2D<TransferReal>> matrices{
      UUA_matrix,   UUC_matrix,   BBA_matrix,   BBC_matrix,   BUT_matrix, UBTb_matrix,
      UBTbA_matrix, UBTbC_matrix, BUPbb_matrix, UBPbb_matrix, PU_matrix,  FU_matrix};
  bool shell_work = false;
  for (int q = 0; compute_shell_transfers && q < n_shells; ++q) {
    const auto *saved = checkpoint.FindRestored("legacy/" + std::to_string(q));
    shell_work |= saved == nullptr;
    if (!saved) continue;
    for (const auto &matrix : matrices) {
      if (matrix.extent(0) == 0) continue;
      const auto &column = saved->at(matrix.KokkosView().label());
      for (int k = 0; k < n_shells; ++k)
        matrix(k, q) = column.at(k);
    }
  }

  auto restore_flux = [&](const std::string &name, bool enabled,
                          parthenon::HostArray2D<TransferReal> &flux) {
    if (!enabled) return false;
    flux = parthenon::HostArray2D<TransferReal>(name, shell_edges.size(), 3);
    Kokkos::deep_copy(flux, 0.0);
    bool missing = false;
    for (std::size_t s = 1; s + 1 < shell_edges.size(); ++s) {
      const auto *saved = checkpoint.FindRestored(name + "/" + std::to_string(s));
      missing |= saved == nullptr;
      if (!saved) continue;
      for (int t = 0; t < 3; ++t)
        flux(s, t) = saved->at("flux").at(t);
    }
    return missing;
  };
  parthenon::HostArray2D<TransferReal> flux_u_h, flux_w_h;
  const bool flux_u_work = restore_flux("flux_u", compute_flux_U, flux_u_h);
  const bool flux_w_work = restore_flux("flux_w", compute_flux_W, flux_w_h);

  const bool fft_W = (shell_work && need_FT_W) || flux_w_work;
  // Compute W only for unfinished transfers, fluxes, or spectra.
  if (fft_W || (compute_spec_W && !checkpoint.FindRestored("spectrum/W")))
    parthenon::par_for(
        "ComputeW", std::size_t(0), fft_size_inbox - 1,
        KOKKOS_LAMBDA(const std::size_t idx) {
          const Real sqrt_rho = Kokkos::sqrt(rho_flat(idx));
          for (int n = 0; n < 3; n++) {
            W_flat(n * fft_size_inbox + idx) =
                sqrt_rho * vel_flat(n * fft_size_inbox + idx);
          }
        });
  Kokkos::fence();

  const bool legacy_work = shell_work || flux_u_work || flux_w_work;
  if (legacy_work) checkpoint.Report("Preparing legacy transfer FFTs", true);
  const bool fft_U = (shell_work && need_DivU) || flux_u_work || flux_w_work;
  // --- Forward FFT fields that are needed ---
  parthenon::ParArray1D<Real> DivU("DivU", fft_U ? fft_size_inbox : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_scratch(
      "FT_scratch", legacy_work ? 3 * fft_size_outbox : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_W("FT_W",
                                                    fft_W ? 3 * fft_size_outbox : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_U("FT_U",
                                                    fft_U ? 3 * fft_size_outbox : 0);

  for (int n = 0; n < 3; n++) {
    if (fft_W) {
      FFTMgr->Forward(W_flat.data() + n * fft_size_inbox,
                      FT_W.data() + n * fft_size_outbox);
    }
    if (fft_U) {
      FFTMgr->Forward(vel_flat.data() + n * fft_size_inbox,
                      FT_U.data() + n * fft_size_outbox);
    }
  }
  if (!compute_spec_W) {
    W_flat = parthenon::ParArray1D<Real>();
  }
  if (fft_U) {
    SpectralDivergence(FFTMgr, FT_U, FT_scratch, DivU, two_pi_over_L);
  }

  if (flux_u_work) {
    CrossScaleFlux(FFTMgr, FT_U, vel_flat, DivU, FT_scratch, shell_edges, two_pi_over_L,
                   flux_u_h, checkpoint, "flux_u");
  }
  if (flux_w_work) {
    CrossScaleFlux(FFTMgr, FT_W, vel_flat, DivU, FT_scratch, shell_edges, two_pi_over_L,
                   flux_w_h, checkpoint, "flux_w");
  }
  FT_U = parthenon::ParArray1D<Kokkos::complex<Real>>();

  parthenon::ParArray1D<Kokkos::complex<Real>> FT_B(
      "FT_B", (shell_work && need_mag) ? 3 * fft_size_outbox : 0);
  if (shell_work && need_mag) {
    for (int n = 0; n < 3; n++) {
      FFTMgr->Forward(mag_flat.data() + n * fft_size_inbox,
                      FT_B.data() + n * fft_size_outbox);
    }
  }

  // Forward FFT pressure and acceleration if needed
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_P(
      "FT_P", (shell_work && compute_PU) ? fft_size_outbox : 0);
  if (shell_work && compute_PU) {
    FFTMgr->Forward(pres_flat.data(), FT_P.data());
    pres_flat = parthenon::ParArray1D<Real>();
  }

  parthenon::ParArray1D<Kokkos::complex<Real>> FT_Acc(
      "FT_Acc", (shell_work && compute_FU) ? 3 * fft_size_outbox : 0);
  if (shell_work && compute_FU) {
    for (int n = 0; n < 3; n++) {
      FFTMgr->Forward(acc_flat.data() + n * fft_size_inbox,
                      FT_Acc.data() + n * fft_size_outbox);
    }
    acc_flat = parthenon::ParArray1D<Real>();
  }

  // Compute b = B/sqrt(rho) and its FT for magnetic tension terms.
  parthenon::ParArray1D<Real> b_flat(
      "b_flat", (shell_work && need_b_flat) ? 3 * fft_size_inbox : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_b(
      "FT_b", (shell_work && need_FT_b) ? 3 * fft_size_outbox : 0);
  if (shell_work && need_b_flat) {
    parthenon::par_for(
        "ComputeSmallB", std::size_t(0), fft_size_inbox - 1,
        KOKKOS_LAMBDA(const std::size_t idx) {
          const Real inv_sqrt_rho = 1.0 / Kokkos::sqrt(rho_flat(idx));
          for (int n = 0; n < 3; n++) {
            b_flat(n * fft_size_inbox + idx) =
                mag_flat(n * fft_size_inbox + idx) * inv_sqrt_rho;
          }
        });
    Kokkos::fence();
  }
  if (shell_work && need_FT_b) {
    for (int n = 0; n < 3; n++) {
      FFTMgr->Forward(b_flat.data() + n * fft_size_inbox,
                      FT_b.data() + n * fft_size_outbox);
    }
  }

  // Shell-filtered work arrays are needed only for pending legacy columns.
  const auto shell_nr = shell_work ? fft_size_inbox : 0;
  const auto shell_nf = shell_work ? fft_size_outbox : 0;
  parthenon::ParArray1D<Real> W_Q(
      "W_Q", (compute_UU || compute_UBTb || compute_UBPbb) ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> W_K(
      "W_K", (compute_UU || compute_BUT || compute_BUPbb || compute_PU || compute_FU)
                 ? 3 * shell_nr
                 : 0);
  parthenon::ParArray1D<Real> B_Q("B_Q", need_mag ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> B_K(
      "B_K", (compute_BB || compute_UBTb || compute_UBPbb) ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> UdotGradW_Q("UdotGradW_Q", compute_UU ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> UdotGradB_Q("UdotGradB_Q", compute_BB ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> bDotGradB_Q("bDotGradB_Q", compute_BUT ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> DivbW_Q("DivbW_Q", compute_UBTb ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> bDotGradW_Q("bDotGradW_Q", compute_UBTb ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> Divb("Divb", compute_UBTb ? shell_nr : 0);
  parthenon::ParArray1D<Real> scalar_scratch("scalar_scratch",
                                             need_scalar_scratch ? shell_nr : 0);
  parthenon::ParArray1D<Real> gradBdotBQ("gradBdotBQ", compute_BUPbb ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_scalar_scratch(
      "FT_scalar_scratch", need_scalar_scratch ? shell_nf : 0);
  parthenon::ParArray1D<Real> W_Q_over_sqrt_rho("W_Q_over_sqrt_rho",
                                                compute_UBPbb ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> DivWQOverSqrtRho("DivWQOverSqrtRho",
                                               compute_UBPbb ? shell_nr : 0);
  parthenon::ParArray1D<Kokkos::complex<Real>> FT_vector_scratch(
      "FT_vector_scratch", compute_UBPbb ? 3 * shell_nf : 0);
  parthenon::ParArray1D<Real> gradP_Q("gradP_Q", compute_PU ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> Acc_Q("Acc_Q", compute_FU ? 3 * shell_nr : 0);
  parthenon::ParArray1D<Real> dW_Q_dx("dW_Q_dx", shell_nr);

  if (shell_work && compute_UBTb) {
    SpectralDivergence(FFTMgr, FT_b, FT_scratch, Divb, two_pi_over_L);
    FT_b = parthenon::ParArray1D<Kokkos::complex<Real>>();
  }

  // --- Main double loop ---
  if (shell_work) checkpoint.Report("Computing legacy donor columns", true);
  for (int q = 0; shell_work && q < n_shells; q++) {
    const auto key = "legacy/" + std::to_string(q);
    if (checkpoint.FindRestored(key)) continue;
    const Real Q_low = shell_edges[q];
    const Real Q_high = shell_edges[q + 1];

    checkpoint.Report("Legacy donor " + std::to_string(q + 1) + "/" +
                      std::to_string(n_shells));
    PARTHENON_INSTRUMENT_REGION("Legacy donor column")

    // Shell-filter W_Q
    if (compute_UU || compute_UBTb || compute_UBPbb) {
      ShellFilter(FFTMgr, 3, FT_W, FT_scratch, W_Q, Q_low, Q_high);
    }

    if (compute_UU) {
      // Compute (U dot grad) W_Q spectrally: for each W component i,
      // UdotGradW_Q[i] = sum_j U_j * d(W_Q_i)/dx_j
      // First zero UdotGradW_Q
      Kokkos::deep_copy(Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::memory_space>(
                            UdotGradW_Q.data(), 3 * fft_size_inbox),
                        0.0);

      for (int comp_i = 0; comp_i < 3; comp_i++) {
        for (int dir_j = 0; dir_j < 3; dir_j++) {
          // Compute d(W_Q_i)/dx_j via fused shell filter + derivative
          ShellFilterDerivative(FFTMgr, FT_W, comp_i * fft_size_outbox, FT_scratch, 0,
                                dW_Q_dx, 0, Q_low, Q_high, dir_j, two_pi_over_L);

          // UdotGradW_Q[i] += U_j * d(W_Q_i)/dx_j
          const std::size_t vel_offset = dir_j * fft_size_inbox;
          const std::size_t out_offset = comp_i * fft_size_inbox;
          parthenon::par_for(
              "AccumAdvection", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                UdotGradW_Q(out_offset + idx) +=
                    vel_flat(vel_offset + idx) * dW_Q_dx(idx);
              });
        }
      }
    }

    // Shell-filter B_Q and compute (U dot grad) B_Q
    if (compute_BB || compute_BUT || compute_BUPbb) {
      ShellFilter(FFTMgr, 3, FT_B, FT_scratch, B_Q, Q_low, Q_high);
    }

    if (compute_BB) {
      Kokkos::deep_copy(Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::memory_space>(
                            UdotGradB_Q.data(), 3 * fft_size_inbox),
                        0.0);

      for (int comp_i = 0; comp_i < 3; comp_i++) {
        for (int dir_j = 0; dir_j < 3; dir_j++) {
          ShellFilterDerivative(FFTMgr, FT_B, comp_i * fft_size_outbox, FT_scratch, 0,
                                dW_Q_dx, 0, Q_low, Q_high, dir_j, two_pi_over_L);
          const std::size_t vel_offset = dir_j * fft_size_inbox;
          const std::size_t out_offset = comp_i * fft_size_inbox;
          parthenon::par_for(
              "AccumAdvectionB", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                UdotGradB_Q(out_offset + idx) +=
                    vel_flat(vel_offset + idx) * dW_Q_dx(idx);
              });
        }
      }
    }

    // Compute (b dot grad) B_Q for BUT term
    if (compute_BUT) {
      Kokkos::deep_copy(Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::memory_space>(
                            bDotGradB_Q.data(), 3 * fft_size_inbox),
                        0.0);

      for (int comp_i = 0; comp_i < 3; comp_i++) {
        for (int dir_j = 0; dir_j < 3; dir_j++) {
          ShellFilterDerivative(FFTMgr, FT_B, comp_i * fft_size_outbox, FT_scratch, 0,
                                dW_Q_dx, 0, Q_low, Q_high, dir_j, two_pi_over_L);
          // bDotGradB_Q[i] += b_j * d(B_Q_i)/dx_j
          // b_j = mag_j / sqrt(rho)
          const std::size_t mag_offset = dir_j * fft_size_inbox;
          const std::size_t out_offset = comp_i * fft_size_inbox;
          parthenon::par_for(
              "AccumTension", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                const Real b_j = mag_flat(mag_offset + idx) / Kokkos::sqrt(rho_flat(idx));
                bDotGradB_Q(out_offset + idx) += b_j * dW_Q_dx(idx);
              });
        }
      }
    }

    if (compute_UBTb) {
      Kokkos::deep_copy(Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::memory_space>(
                            DivbW_Q.data(), 3 * fft_size_inbox),
                        0.0);
      Kokkos::deep_copy(Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::memory_space>(
                            bDotGradW_Q.data(), 3 * fft_size_inbox),
                        0.0);

      for (int comp_i = 0; comp_i < 3; comp_i++) {
        for (int dir_j = 0; dir_j < 3; dir_j++) {
          const std::size_t b_offset = dir_j * fft_size_inbox;
          const std::size_t out_offset = comp_i * fft_size_inbox;
          parthenon::par_for(
              "ComputeBWQ", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                scalar_scratch(idx) = b_flat(b_offset + idx) * W_Q(out_offset + idx);
              });
          FFTMgr->Forward(scalar_scratch.data(), FT_scalar_scratch.data());
          ShellFilterDerivative(FFTMgr, FT_scalar_scratch, 0, FT_scratch, 0, dW_Q_dx, 0,
                                -1.0, Real(Nx + Ny + Nz), dir_j, two_pi_over_L);
          parthenon::par_for(
              "AccumDivbWQ", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                DivbW_Q(out_offset + idx) += dW_Q_dx(idx);
              });

          ShellFilterDerivative(FFTMgr, FT_W, comp_i * fft_size_outbox, FT_scratch, 0,
                                dW_Q_dx, 0, Q_low, Q_high, dir_j, two_pi_over_L);
          parthenon::par_for(
              "AccumbDotGradW", std::size_t(0), fft_size_inbox - 1,
              KOKKOS_LAMBDA(const std::size_t idx) {
                bDotGradW_Q(out_offset + idx) += b_flat(b_offset + idx) * dW_Q_dx(idx);
              });
        }
      }
    }

    if (compute_BUPbb) {
      parthenon::par_for(
          "ComputeBdotBQ", std::size_t(0), fft_size_inbox - 1,
          KOKKOS_LAMBDA(const std::size_t idx) {
            Real bdotbq = 0.0;
            for (int n = 0; n < 3; n++) {
              bdotbq +=
                  mag_flat(n * fft_size_inbox + idx) * B_Q(n * fft_size_inbox + idx);
            }
            scalar_scratch(idx) = bdotbq;
          });
      FFTMgr->Forward(scalar_scratch.data(), FT_scalar_scratch.data());
      for (int dir_j = 0; dir_j < 3; dir_j++) {
        ShellFilterDerivative(FFTMgr, FT_scalar_scratch, 0, FT_scratch, 0, gradBdotBQ,
                              dir_j * fft_size_inbox, -1.0, Real(Nx + Ny + Nz), dir_j,
                              two_pi_over_L);
      }
      parthenon::par_for(
          "ScaleGradBdotBQ", std::size_t(0), fft_size_inbox - 1,
          KOKKOS_LAMBDA(const std::size_t idx) {
            const Real scale = 0.5 / Kokkos::sqrt(rho_flat(idx));
            for (int n = 0; n < 3; n++) {
              gradBdotBQ(n * fft_size_inbox + idx) *= scale;
            }
          });
    }

    if (compute_UBPbb) {
      parthenon::par_for(
          "ComputeWQOverSqrtRho", std::size_t(0), fft_size_inbox - 1,
          KOKKOS_LAMBDA(const std::size_t idx) {
            const Real scale = 0.5 / Kokkos::sqrt(rho_flat(idx));
            for (int n = 0; n < 3; n++) {
              W_Q_over_sqrt_rho(n * fft_size_inbox + idx) =
                  scale * W_Q(n * fft_size_inbox + idx);
            }
          });
      for (int n = 0; n < 3; n++) {
        FFTMgr->Forward(W_Q_over_sqrt_rho.data() + n * fft_size_inbox,
                        FT_vector_scratch.data() + n * fft_size_outbox);
      }
      SpectralDivergence(FFTMgr, FT_vector_scratch, FT_scratch, DivWQOverSqrtRho,
                         two_pi_over_L);
    }

    // Compute (1/sqrt(rho)) * grad(P_Q) for PU term
    if (compute_PU) {
      for (int dir_j = 0; dir_j < 3; dir_j++) {
        ShellFilterDerivative(FFTMgr, FT_P, 0, FT_scratch, 0, gradP_Q,
                              dir_j * fft_size_inbox, Q_low, Q_high, dir_j,
                              two_pi_over_L);
      }
      // Scale by 1/sqrt(rho)
      parthenon::par_for(
          "ScaleGradP", std::size_t(0), fft_size_inbox - 1,
          KOKKOS_LAMBDA(const std::size_t idx) {
            const Real inv_sqrt_rho = 1.0 / Kokkos::sqrt(rho_flat(idx));
            for (int n = 0; n < 3; n++) {
              gradP_Q(n * fft_size_inbox + idx) *= inv_sqrt_rho;
            }
          });
    }

    // Shell-filter Acc_Q for FU term
    if (compute_FU) {
      ShellFilter(FFTMgr, 3, FT_Acc, FT_scratch, Acc_Q, Q_low, Q_high);
    }

    // Inner K loop
    for (int kk = 0; kk < n_shells; kk++) {
      checkpoint.Report("Legacy donor " + std::to_string(q + 1) + "/" +
                        std::to_string(n_shells) + ", receiver " +
                        std::to_string(kk + 1) + "/" + std::to_string(n_shells));
      const Real K_low = shell_edges[kk];
      const Real K_high = shell_edges[kk + 1];

      // Shell-filter W_K
      if (compute_UU || compute_BUT || compute_BUPbb || compute_PU || compute_FU) {
        ShellFilter(FFTMgr, 3, FT_W, FT_scratch, W_K, K_low, K_high);
      }

      // Shell-filter B_K
      if (compute_BB || compute_UBTb || compute_UBPbb) {
        ShellFilter(FFTMgr, 3, FT_B, FT_scratch, B_K, K_low, K_high);
      }

      // --- UU advection: -sum(W_K * UdotGradW_Q) ---
      if (compute_UU) {
        TransferReal local_sum_adv = 0.0;
        Kokkos::parallel_reduce(
            "UUA_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(W_K(idx)) *
                     static_cast<TransferReal>(UdotGradW_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_adv));

        TransferReal global_sum_adv = local_sum_adv;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_adv, &global_sum_adv, 1, MPI_DOUBLE,
                                          MPI_SUM, MPI_COMM_WORLD));
#endif
        UUA_matrix(kk, q) = -global_sum_adv;

        // UU compression: -0.5 * sum(W_K * W_Q * DivU)
        TransferReal local_sum_comp = 0.0;
        Kokkos::parallel_reduce(
            "UUC_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              const auto local_idx = idx % fft_size_inbox;
              sum += static_cast<TransferReal>(W_K(idx)) *
                     static_cast<TransferReal>(W_Q(idx)) *
                     static_cast<TransferReal>(DivU(local_idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_comp));

        TransferReal global_sum_comp = local_sum_comp;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_comp, &global_sum_comp, 1,
                                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
#endif
        UUC_matrix(kk, q) = -0.5 * global_sum_comp;
      }

      // --- BB advection: -sum(B_K * UdotGradB_Q) ---
      if (compute_BB) {
        TransferReal local_sum_adv = 0.0;
        Kokkos::parallel_reduce(
            "BBA_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(UdotGradB_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_adv));

        TransferReal global_sum_adv = local_sum_adv;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_adv, &global_sum_adv, 1, MPI_DOUBLE,
                                          MPI_SUM, MPI_COMM_WORLD));
#endif
        BBA_matrix(kk, q) = -global_sum_adv;

        // BB compression: -0.5 * sum(B_K * B_Q * DivU)
        TransferReal local_sum_comp = 0.0;
        Kokkos::parallel_reduce(
            "BBC_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              const auto local_idx = idx % fft_size_inbox;
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(B_Q(idx)) *
                     static_cast<TransferReal>(DivU(local_idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_comp));

        TransferReal global_sum_comp = local_sum_comp;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_comp, &global_sum_comp, 1,
                                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
#endif
        BBC_matrix(kk, q) = -0.5 * global_sum_comp;
      }

      // --- BUT: +sum(W_K * bDotGradB_Q) ---
      if (compute_BUT) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "BUT_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(W_K(idx)) *
                     static_cast<TransferReal>(bDotGradB_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal global_sum = local_sum;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
#endif
        BUT_matrix(kk, q) = global_sum;
      }

      if (compute_UBTb) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "UBTb_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(DivbW_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal local_sum_adv = 0.0;
        Kokkos::parallel_reduce(
            "UBTbA_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(bDotGradW_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_adv));

        TransferReal local_sum_comp = 0.0;
        Kokkos::parallel_reduce(
            "UBTbC_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              const auto local_idx = idx % fft_size_inbox;
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(W_Q(idx)) *
                     static_cast<TransferReal>(Divb(local_idx));
            },
            Kokkos::Sum<TransferReal>(local_sum_comp));

        TransferReal global_sum = local_sum;
        TransferReal global_sum_adv = local_sum_adv;
        TransferReal global_sum_comp = local_sum_comp;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_adv, &global_sum_adv, 1, MPI_DOUBLE,
                                          MPI_SUM, MPI_COMM_WORLD));
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum_comp, &global_sum_comp, 1,
                                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
#endif
        UBTbA_matrix(kk, q) = global_sum_adv;
        UBTbC_matrix(kk, q) = global_sum_comp;
        UBTb_matrix(kk, q) = global_sum;
      }

      if (compute_BUPbb) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "BUPbb_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(W_K(idx)) *
                     static_cast<TransferReal>(gradBdotBQ(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal global_sum = local_sum;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
#endif
        BUPbb_matrix(kk, q) = -global_sum;
      }

      if (compute_UBPbb) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "UBPbb_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              const auto local_idx = idx % fft_size_inbox;
              sum += static_cast<TransferReal>(B_K(idx)) *
                     static_cast<TransferReal>(mag_flat(idx)) *
                     static_cast<TransferReal>(DivWQOverSqrtRho(local_idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal global_sum = local_sum;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
#endif
        UBPbb_matrix(kk, q) = -global_sum;
      }

      // --- PU: -sum(W_K * (1/sqrt(rho)) * gradP_Q) ---
      if (compute_PU) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "PU_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              sum += static_cast<TransferReal>(W_K(idx)) *
                     static_cast<TransferReal>(gradP_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal global_sum = local_sum;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
#endif
        PU_matrix(kk, q) = -global_sum;
      }

      // --- FU: +sum(W_K * sqrt(rho) * Acc_Q) ---
      if (compute_FU) {
        TransferReal local_sum = 0.0;
        Kokkos::parallel_reduce(
            "FU_reduce", Kokkos::RangePolicy<>(0, 3 * fft_size_inbox),
            KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum) {
              const auto local_idx = idx % fft_size_inbox;
              sum += static_cast<TransferReal>(W_K(idx)) *
                     Kokkos::sqrt(static_cast<TransferReal>(rho_flat(local_idx))) *
                     static_cast<TransferReal>(Acc_Q(idx));
            },
            Kokkos::Sum<TransferReal>(local_sum));

        TransferReal global_sum = local_sum;
#ifdef MPI_PARALLEL
        PARTHENON_MPI_CHECK(MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM,
                                          MPI_COMM_WORLD));
#endif
        FU_matrix(kk, q) = global_sum;
      }

    } // end K loop
    AnalysisCheckpoint::Values column;
    if (write_output) {
      for (const auto &matrix : matrices) {
        if (matrix.extent(0) == 0) continue;
        auto &values = column[matrix.KokkosView().label()];
        for (int k = 0; k < n_shells; ++k)
          values.push_back(matrix(k, q));
      }
    }
    checkpoint.Save(key, std::move(column));
  } // end Q loop

  // Calculate and retain each globally reduced spectrum independently.
  using HostSpectrum = parthenon::HostArray2D<TransferReal>;
  auto spectrum = [&](const std::string &field, const energy_transfer::Field &data,
                      int components, HostSpectrum &host) {
    const auto key = "spectrum/" + field;
    if (const auto *saved = checkpoint.FindRestored(key)) {
      if (write_output) {
        const auto &values = saved->at("bins");
        host = HostSpectrum(field, values.size() / 3, 3);
        for (std::size_t i = 0; i < host.extent(0); ++i)
          for (int c = 0; c < 3; ++c)
            host(i, c) = values[3 * i + c];
      }
      return false;
    }
    checkpoint.Report("Computing " + field + " spectrum", true);
    PARTHENON_INSTRUMENT_REGION("Legacy spectrum")
    auto reduced = parthenon::utils::fft::CalcSpectrum(pmesh, data, components);
    AnalysisCheckpoint::Values unit;
    if (write_output) {
      host = reduced.GetHostMirrorAndCopy();
      std::vector<double> values;
      values.reserve(host.size());
      for (std::size_t i = 0; i < host.extent(0); ++i)
        for (int c = 0; c < 3; ++c)
          values.push_back(host(i, c));
      unit.emplace("bins", std::move(values));
    }
    checkpoint.Save(key, std::move(unit));
    return true;
  };
  HostSpectrum spectra_u_h, spectra_rho_h, spectra_w_h, spectra_b_h;
  if (compute_spec_U && spectrum("U", vel_flat, 3, spectra_u_h)) {
    // Sanity checks (compare power in real space to spectral space power)
    Kokkos::Array<TransferReal, 4> sums{{0.0, 0.0, 0.0, 0.0}};
    Kokkos::parallel_reduce(
        "U2_sum", Kokkos::RangePolicy<>(0, fft_size_inbox),
        KOKKOS_LAMBDA(const std::size_t idx, TransferReal &sum_usqr, TransferReal &sum_u1,
                      TransferReal &sum_u2, TransferReal &sum_u3) {
          const auto u1 = static_cast<TransferReal>(vel_flat(idx));
          const auto u2 = static_cast<TransferReal>(vel_flat(idx + fft_size_inbox));
          const auto u3 = static_cast<TransferReal>(vel_flat(idx + 2 * fft_size_inbox));
          sum_u1 += u1;
          sum_u2 += u2;
          sum_u3 += u3;
          sum_usqr += SQR(u1) + SQR(u2) + SQR(u3);
        },
        sums[0], sums[1], sums[2], sums[3]);

#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
#endif
    const auto norm = static_cast<TransferReal>(Nx) * static_cast<TransferReal>(Ny) *
                      static_cast<TransferReal>(Nz);
    sums[0] /= norm;
    sums[1] /= norm;
    sums[2] /= norm;
    sums[3] /= norm;

    if (write_output) {
      TransferReal spec_sum = 0.0;
      for (int i = 0; i < static_cast<int>(spectra_u_h.extent(0)); i++) {
        spec_sum += spectra_u_h(i, 0);
      }
      std::cerr << "sum u^2=" << sums[0] << " sum uhat^2=" << spec_sum
                << " <u>^2=" << SQR(sums[1]) + SQR(sums[2]) + SQR(sums[3])
                << " uhat(0)^2=" << spectra_u_h(0, 0) << " sum u_1=" << sums[1]
                << " sum u_2=" << sums[2] << " sum u_3=" << sums[3] << "\n";
    }
  }
  if (compute_spec_rho) spectrum("rho", rho_flat, 1, spectra_rho_h);
  if (compute_spec_W) spectrum("W", W_flat, 3, spectra_w_h);
  if (compute_spec_B) spectrum("B", mag_flat, 3, spectra_b_h);

  // The spectra have been reduced to rank 0. All other diagnostics are
  // globally reduced as well, so they can be written through a serial series.
  checkpoint.Publish([&](const std::string &fname, const std::string &signature) {
    openPMD::Series series(fname, openPMD::Access::CREATE, "{}");

    series.setIterationEncoding(openPMD::IterationEncoding::fileBased);

    auto it = series.iterations[static_cast<uint64_t>(output_number)];
    it.open();
    it.setAttribute(AnalysisCheckpoint::signature_attribute, signature);
    it.setAttribute("analysis_schema_version", 2);
    it.setAttribute("input_physics", physics);
    it.setAttribute("shell_edges", shell_edges);
    it.setAttribute("n_shells", n_shells);
    it.setAttribute("binning", binning);
    if (binning == "log") it.setAttribute("log_shells_per_octave", log_shells_per_octave);
    if (read_from_file) {
      it.setAttribute("input_file", input_file);
      it.setAttribute("input_stride", stride);
      it.setAttribute("input_pad", pad);
      it.setAttribute("input_shape", source_shape);
      it.setAttribute("analysis_shape", mesh_shape);
      if (std::isfinite(input_time)) it.setAttribute("input_time", input_time);
    }
    if (read_from_file || compute_mhd) {
      if (std::isfinite(input_time)) it.setTime(input_time);
      it.setTimeUnitSI(identity.time_unit);
      if (identity.cycle) it.setAttribute("input_cycle", *identity.cycle);
      if (!identity.iteration.empty())
        it.setAttribute("input_iteration_path", identity.iteration);
      if (!identity.revision.empty())
        it.setAttribute("input_solver_revision", identity.revision);
      if (!identity.solver_deck.empty())
        it.setAttribute("input_solver_deck", identity.solver_deck);
      if (!identity.parent.empty())
        it.setAttribute("input_parent_snapshot", identity.parent);
      if (!source_restriction.empty())
        it.setAttribute("input_restriction", source_restriction);
      if (std::isfinite(source_low_pass_cutoff))
        it.setAttribute("input_low_pass_cutoff_mode", source_low_pass_cutoff);
      if (!source_position.empty())
        it.setAttribute("input_cell_position_zyx", source_position);
      if (!source_spacing.empty()) it.setAttribute("input_spacing_zyx", source_spacing);
      if (!provenance.empty()) it.setAttribute("input_provenance", provenance);
      it.setAttribute("analysis_origin_xyz",
                      std::vector<double>{mesh_size.xmin(parthenon::X1DIR),
                                          mesh_size.xmin(parthenon::X2DIR),
                                          mesh_size.xmin(parthenon::X3DIR)});
      it.setAttribute(
          "analysis_box_length_xyz",
          std::vector<double>{
              mesh_size.xmax(parthenon::X1DIR) - mesh_size.xmin(parthenon::X1DIR),
              mesh_size.xmax(parthenon::X2DIR) - mesh_size.xmin(parthenon::X2DIR),
              mesh_size.xmax(parthenon::X3DIR) - mesh_size.xmin(parthenon::X3DIR)});
      it.setAttribute("analysis_geometry",
                      std::string("periodic Cartesian cell-centered"));
    }
    mhd.Write(it);

    auto write_matrix = [&](const std::string &name,
                            const parthenon::HostArray2D<TransferReal> &matrix) {
      auto mesh = it.meshes[name];
      mesh.setAttribute("analysis_group", std::string(legacy_block));
      auto comp = mesh[openPMD::MeshRecordComponent::SCALAR];
      openPMD::Extent extent = {static_cast<uint64_t>(n_shells),
                                static_cast<uint64_t>(n_shells)};
      comp.resetDataset(
          openPMD::Dataset(openPMD::determineDatatype<TransferReal>(), extent));
      // Keep the view's allocation alive through the deferred write, including
      // the totals constructed in the conditionals below.
      auto owner = std::make_shared<parthenon::HostArray2D<TransferReal>>(matrix);
      comp.storeChunk(std::shared_ptr<TransferReal>(owner, owner->data()), {0, 0},
                      extent);
    };

    if (compute_UU) {
      write_matrix("UUA", UUA_matrix);
      write_matrix("UUC", UUC_matrix);
      parthenon::HostArray2D<TransferReal> UU_matrix("UU", n_shells, n_shells);
      for (int kk = 0; kk < n_shells; kk++)
        for (int q = 0; q < n_shells; q++)
          UU_matrix(kk, q) = UUA_matrix(kk, q) + UUC_matrix(kk, q);
      write_matrix("UU", UU_matrix);
    }
    if (compute_BB) {
      write_matrix("BBA", BBA_matrix);
      write_matrix("BBC", BBC_matrix);
      parthenon::HostArray2D<TransferReal> BB_matrix("BB", n_shells, n_shells);
      for (int kk = 0; kk < n_shells; kk++)
        for (int q = 0; q < n_shells; q++)
          BB_matrix(kk, q) = BBA_matrix(kk, q) + BBC_matrix(kk, q);
      write_matrix("BB", BB_matrix);
    }
    if (compute_BUT) {
      write_matrix("BUT", BUT_matrix);
    }
    if (compute_UBTb) {
      write_matrix("UBTb", UBTb_matrix);
      write_matrix("UBTbA", UBTbA_matrix);
      write_matrix("UBTbC", UBTbC_matrix);
      parthenon::HostArray2D<TransferReal> UBTbTot_matrix("UBTbTot", n_shells, n_shells);
      for (int kk = 0; kk < n_shells; kk++)
        for (int q = 0; q < n_shells; q++)
          UBTbTot_matrix(kk, q) = UBTbA_matrix(kk, q) + UBTbC_matrix(kk, q);
      write_matrix("UBTbTot", UBTbTot_matrix);
    }
    if (compute_BUPbb) {
      write_matrix("BUPbb", BUPbb_matrix);
    }
    if (compute_UBPbb) {
      write_matrix("UBPbb", UBPbb_matrix);
    }
    if (compute_PU) {
      write_matrix("PU", PU_matrix);
    }
    if (compute_FU) {
      write_matrix("FU", FU_matrix);
    }

    auto write_vector_from_matrix = [](openPMD::MeshRecordComponent comp,
                                       const parthenon::HostArray2D<TransferReal> &matrix,
                                       int idx) {
      const auto num_bins = matrix.extent(0);
      auto outdata = std::make_shared<TransferReal[]>(num_bins);
      for (std::size_t i = 0; i < num_bins; i++) {
        outdata[i] = matrix(i, idx);
      }

      openPMD::Extent extent = {static_cast<uint64_t>(num_bins)};
      comp.resetDataset(
          openPMD::Dataset(openPMD::determineDatatype<TransferReal>(), extent));
      comp.storeChunk(std::move(outdata), {0}, extent);
    };

    if (compute_spec_U || compute_spec_rho || compute_spec_W || compute_spec_B) {
      it.setAttribute("spec_binning",
                      std::string("shell i covers i <= |k_mode| < i + 1"));
      it.setAttribute("spec_normalization",
                      std::string("power sum equals volume-averaged squared amplitude"));

      auto write_spectrum_column =
          [&](const std::string &name,
              const parthenon::HostArray2D<TransferReal> &spectra, int column) {
            auto mesh = it.meshes[name];
            mesh.setAttribute("analysis_group", std::string(legacy_block));
            mesh.setAxisLabels({"shell"});
            mesh.setGridSpacing(std::vector<double>{1.0});
            mesh.setGridGlobalOffset({0.0});
            mesh.setAttribute("bin_set", std::string("spec_integer_mode_shells"));
            auto comp = mesh[openPMD::MeshRecordComponent::SCALAR];
            comp.setPosition(std::vector<double>{0.0});
            write_vector_from_matrix(comp, spectra, column);
            return mesh;
          };

      const parthenon::HostArray2D<TransferReal> *bins = nullptr;
      using Dimension = openPMD::UnitDimension;
      auto write_power = [&](const std::string &name,
                             const parthenon::HostArray2D<TransferReal> &spectra,
                             const openPMD::unit_representations::AsMap &dimension) {
        auto mesh = write_spectrum_column(name, spectra, 0);
        mesh.setUnitDimension(dimension);
        mesh.setAttribute("units", std::string("code units"));
        if (bins == nullptr) bins = &spectra;
      };

      if (compute_spec_U)
        write_power("spec_u_pow_sum", spectra_u_h,
                    {{Dimension::L, 2}, {Dimension::T, -2}});
      if (compute_spec_rho)
        write_power("spec_rho_pow_sum", spectra_rho_h,
                    {{Dimension::L, -6}, {Dimension::M, 2}});
      // W^2 and B^2 both have energy-density units in this analysis.
      const openPMD::unit_representations::AsMap energy_density{
          {Dimension::L, -1}, {Dimension::M, 1}, {Dimension::T, -2}};
      if (compute_spec_W) write_power("spec_w_pow_sum", spectra_w_h, energy_density);
      if (compute_spec_B) write_power("spec_b_pow_sum", spectra_b_h, energy_density);

      // CalcSpectrum uses the same mode bins for every field on this grid.
      write_spectrum_column("spec_k_sum", *bins, 1);
      write_spectrum_column("spec_count_sum", *bins, 2);
    }

    if (compute_flux_U || compute_flux_W) {
      it.setAttribute("flux_cutoffs", shell_edges);
      it.setAttribute("flux_sign", std::string("positive: low to high wavenumbers"));
      it.setAttribute("flux_normalization", std::string("spatial sum"));
      it.setAttribute("flux_mode_range",
                      std::string("(shell_edges.front, shell_edges.back]"));
      auto write_flux = [&](const std::string &prefix,
                            const parthenon::HostArray2D<TransferReal> &flux) {
        auto mesh = it.meshes[prefix];
        mesh.setAttribute("analysis_group", std::string(legacy_block));
        write_vector_from_matrix(mesh["advection"], flux, 0);
        write_vector_from_matrix(mesh["compression"], flux, 1);
        write_vector_from_matrix(mesh["total"], flux, 2);
      };
      if (compute_flux_U) write_flux("flux_u", flux_u_h);
      if (compute_flux_W) write_flux("flux_w", flux_w_h);
    }

    series.close();
  });

  Driver::PostExecute(DriverStatus::complete);
  return DriverStatus::complete;
}
