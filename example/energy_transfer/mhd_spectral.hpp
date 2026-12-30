// This file was made in part with generative AI.

#ifndef EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_
#define EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_

#include <limits>

#include <Kokkos_Core.hpp>

#include "mhd_diagnostics.hpp"
#include "utils/error_checking.hpp"
#include "utils/fft_manager.hpp"
#include "utils/instrument.hpp"

namespace energy_transfer {

using parthenon::Real;
using Complex = Kokkos::complex<Real>;
using FourierField = parthenon::ParArray1D<Complex>;
using Policy = Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>;

inline void Sum(double *values, int count) {
  PARTHENON_MPI_CHECK(
      MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
}

inline double Maximum(double value) {
  PARTHENON_MPI_CHECK(
      MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
  return value;
}

struct SpectralGrid {
  parthenon::FFTManager::KernelHelper grid;

  KOKKOS_INLINE_FUNCTION
  Kokkos::Array<int, 3> Mode(std::size_t p) const {
    const auto &box = grid.fourier_box;
    const auto nx = box.size[0], ny = box.size[1];
    const int i = p % nx + box.low[0];
    const int j = (p / nx) % ny + box.low[1];
    const int k = p / (std::size_t(nx) * ny) + box.low[2];
    const auto mode = grid.Wavevector(k, j, i);
    return {mode[2], mode[1], mode[0]};
  }

  KOKKOS_INLINE_FUNCTION
  Kokkos::Array<int, 3> DerivativeMode(std::size_t p) const {
    auto mode = Mode(p);
    const Kokkos::Array<int, 3> extent{grid.nx1, grid.nx2, grid.nx3};
    // A real discrete first derivative annihilates the Nyquist mode on its axis.
    for (int d = 0; d < 3; ++d) {
      if (extent[d] % 2 == 0 && mode[d] == extent[d] / 2) mode[d] = 0;
    }
    return mode;
  }

  KOKKOS_INLINE_FUNCTION
  double Radius(std::size_t p) const {
    const auto k = Mode(p);
    return Kokkos::sqrt(double(k[0]) * k[0] + double(k[1]) * k[1] + double(k[2]) * k[2]);
  }

  KOKKOS_INLINE_FUNCTION
  double Multiplicity(std::size_t p) const {
    const auto kx = Mode(p)[0];
    return (kx == 0 || 2 * kx == grid.nx1) ? 1.0 : 2.0;
  }
};

// Bin index of a mode component. Lattice modes projected on an axis often lie
// exactly on a bin edge, so tolerate roundoff. Small components result from
// cancellation, hence the tolerance scales with the full radius.
KOKKOS_INLINE_FUNCTION
int ModeBin(double component, double radius, double width, int count) {
  constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();
  return Kokkos::min(count - 1,
                     int(component / width + roundoff * Kokkos::max(1., radius / width)));
}

// Square root of the analyzed density, whose contrast can be reduced
struct RootDensity {
  const Real *density = nullptr;
  double mean = 1, fraction = 1;

  KOKKOS_INLINE_FUNCTION Real Square(std::size_t p) const {
    return Real(mean + fraction * (double(density[p]) - mean));
  }
  KOKKOS_INLINE_FUNCTION Real operator()(std::size_t p) const {
    return Kokkos::sqrt(Square(p));
  }
};

// Component d of an input field with a local weight. Evaluating the weight in the
// kernels avoids storing fields such as W, b = B/sqrt(rho), or S.
struct CellField {
  enum class Weight { none, root, inverse_root, inverse_root_deviation, internal_energy };

  const Real *data = nullptr;
  std::size_t n = 0;
  Weight weight = Weight::none;
  RootDensity root{};
  Real parameter = 0; // reference inverse root density or gamma - 1

  KOKKOS_INLINE_FUNCTION Real operator()(std::size_t p, int d = 0) const {
    const Real value = data[p + d * n];
    switch (weight) {
    case Weight::root:
      return root(p) * value;
    case Weight::inverse_root:
      return value / root(p);
    case Weight::inverse_root_deviation:
      return value * (1 / root(p) - parameter);
    case Weight::internal_energy:
      return Kokkos::sqrt(2 * value / parameter);
    default:
      return value;
    }
  }
};

// Modes of one shell, or all modes without a lookup table
struct ShellMask {
  const int *bin = nullptr;
  int shell = 0;
  KOKKOS_INLINE_FUNCTION bool operator()(std::size_t p) const {
    return bin == nullptr || bin[p] == shell;
  }
};

// Destination of sum_d v_d d_d(source)
struct Advection {
  CellField velocity;
  Real *destination = nullptr;
};

// The operators share the scratch arrays below. Each method lists those it overwrites.
class SpectralOperators {
 public:
  SpectralOperators(parthenon::FFTManager &fft, Real length)
      : fft(fft), geometry{fft.GetKernelHelper()}, nr(fft.size_real_space_box()),
        nf(fft.size_fourier_space_box()), scale(2 * M_PI / length),
        scalar("MHD scalar scratch", nr), temporary("MHD inverse scratch", nr),
        spectrum("MHD product spectrum", nf), inverse("MHD inverse spectrum", nf) {}

  void Forward(const Real *field, Complex *value, int components = 1) const {
    Kokkos::fence();
    for (int c = 0; c < components; ++c) {
      fft.Forward(field + c * nr, value + c * nf);
    }
    Kokkos::fence();
  }

  void Backward(const Complex *value, Real *field) const {
    Kokkos::fence();
    fft.Backward(value, field);
    Kokkos::fence();
  }

  // Overwrites inverse.
  void Select(const Complex *source, const ShellMask &mask, Real *destination) const {
    const auto work = inverse.data();
    Kokkos::parallel_for(
        "MHD shell mask", Policy(0, nf),
        KOKKOS_LAMBDA(std::size_t p) { work[p] = mask(p) ? source[p] : Complex{}; });
    Backward(work, destination);
  }

  // Overwrites inverse.
  void Filter(const FourierField &original, const Field &filtered, double low,
              double high) const {
    PARTHENON_INSTRUMENT
    const auto grid = geometry;
    const auto work = inverse.data();
    for (std::size_t c = 0; c < filtered.extent(0) / nr; ++c) {
      const auto src = original.data() + c * nf;
      Kokkos::parallel_for(
          "MHD band mask", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
            const auto radius = grid.Radius(p);
            work[p] = radius > low && radius <= high ? src[p] : Complex{};
          });
      Backward(work, filtered.data() + c * nr);
    }
  }

  // Overwrites inverse.
  void Derivative(const Complex *source, int d, Real *destination,
                  const ShellMask &mask = {}) const {
    const auto grid = geometry;
    const auto factor = scale;
    const auto work = inverse.data();
    Kokkos::parallel_for(
        "MHD spectral derivative", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
          work[p] = mask(p) ? Complex(0, factor * grid.DerivativeMode(p)[d]) * source[p]
                            : Complex{};
        });
    Backward(work, destination);
  }

  // Add the derivative of source along d in Fourier space. The first call sets sum.
  void AddDerivative(const Complex *source, int d, Complex *sum, bool first) const {
    const auto grid = geometry;
    const auto factor = scale;
    Kokkos::parallel_for(
        "MHD add spectral derivative", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
          const auto value = Complex(0, factor * grid.DerivativeMode(p)[d]) * source[p];
          sum[p] = first ? value : sum[p] + value;
        });
  }

  // Set the destinations to (v.grad) of one component. All velocities share the three
  // derivatives. Overwrites temporary and inverse.
  void Advect(const Complex *source, const Kokkos::Array<Advection, 3> &terms, int count,
              const ShellMask &mask = {}) const {
    PARTHENON_INSTRUMENT
    const auto derivative = temporary.data();
    for (int d = 0; d < 3; ++d) {
      Derivative(source, d, derivative, mask);
      Kokkos::parallel_for(
          "MHD advective form", Policy(0, nr), KOKKOS_LAMBDA(std::size_t p) {
            for (int i = 0; i < count; ++i) {
              const auto &term = terms[i];
              const Real value = term.velocity(p, d) * derivative[p];
              term.destination[p] = d == 0 ? value : term.destination[p] + value;
            }
          });
    }
  }

  // Set inverse to the spectrum of div(v x) for one component x. Overwrites scalar and
  // spectrum.
  void Conserve(const CellField &v, const Real *x) const {
    PARTHENON_INSTRUMENT
    const auto product = scalar.data();
    for (int d = 0; d < 3; ++d) {
      Kokkos::parallel_for(
          "MHD conservative product", Policy(0, nr),
          KOKKOS_LAMBDA(std::size_t p) { product[p] = v(p, d) * x[p]; });
      Forward(product, spectrum.data());
      AddDerivative(spectrum.data(), d, inverse.data(), d == 0);
    }
  }

  void Gradient(const Field &source, const Field &target) const {
    PARTHENON_INSTRUMENT
    Forward(source.data(), spectrum.data());
    for (int d = 0; d < 3; ++d) {
      Derivative(spectrum.data(), d, target.data() + d * nr);
    }
  }

  void Divergence(const FourierField &source, const Field &target) const {
    PARTHENON_INSTRUMENT
    const auto grid = geometry;
    const auto n = nf;
    const auto factor = scale;
    const auto work = inverse.data();
    Kokkos::parallel_for(
        "MHD spectral divergence", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          work[p] =
              Complex(0, factor) * (Real(k[0]) * source(p) + Real(k[1]) * source(p + n) +
                                    Real(k[2]) * source(p + 2 * n));
        });
    Backward(work, target.data());
  }

  void Project(const Field &field, const FourierField &ft,
               Real longitudinal_fraction) const {
    const auto grid = geometry;
    const auto n = nf;
    Kokkos::parallel_for(
        "MHD Helmholtz projection", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
          const auto k = grid.DerivativeMode(p);
          const Real k2 = Real(k[0]) * k[0] + Real(k[1]) * k[1] + Real(k[2]) * k[2];
          if (k2 == 0) return;
          const auto coefficient =
              (1 - longitudinal_fraction) / k2 *
              (Real(k[0]) * ft(p) + Real(k[1]) * ft(p + n) + Real(k[2]) * ft(p + 2 * n));
          for (int d = 0; d < 3; ++d)
            ft(p + d * n) -= Real(k[d]) * coefficient;
        });
    for (int d = 0; d < 3; ++d)
      Backward(ft.data() + d * nf, field.data() + d * nr);
  }

  parthenon::FFTManager &fft;
  SpectralGrid geometry;
  std::size_t nr, nf;
  Real scale;
  Field scalar, temporary;
  FourierField spectrum, inverse;
};

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_
