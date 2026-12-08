#ifndef EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_
#define EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_

#include <Kokkos_Core.hpp>

#include "mhd_diagnostics.hpp"
#include "utils/error_checking.hpp"
#include "utils/fft_manager.hpp"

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

  void Filter(const FourierField &original, const Field &filtered,
              const FourierField &filtered_ft, double low, double high) const {
    const auto n = nf;
    const auto grid = geometry;
    for (std::size_t c = 0; c < filtered.extent(0) / nr; ++c) {
      auto src = original.data() + c * nf;
      auto dst = filtered_ft.data() + c * nf;
      Kokkos::parallel_for(
          "MHD shell mask", Policy(0, n), KOKKOS_LAMBDA(std::size_t p) {
            const auto radius = grid.Radius(p);
            dst[p] = radius > low && radius <= high ? src[p] : Complex{};
          });
      Backward(dst, filtered.data() + c * nr);
    }
  }

  void Derivative(const Complex *source, int d, Real *destination) const {
    const auto grid = geometry;
    const auto factor = scale;
    const auto work = inverse.data();
    Kokkos::parallel_for(
        "MHD spectral derivative", Policy(0, nf), KOKKOS_LAMBDA(std::size_t p) {
          work[p] = Complex(0, factor * grid.DerivativeMode(p)[d]) * source[p];
        });
    Backward(work, destination);
  }

  void Gradient(const Field &source, const Field &target) const {
    Forward(source.data(), spectrum.data());
    for (int d = 0; d < 3; ++d) {
      Derivative(spectrum.data(), d, target.data() + d * nr);
    }
  }

  void Divergence(const FourierField &source, const Field &target) const {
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

  // Add j_coeff * J_v X + d_coeff * D_v X. Accumulate all three
  // conservative derivatives in Fourier space before transforming back.
  void Transport(const Field &v, const Field &x, const FourierField &x_ft,
                 const Field &rhs, Real j_coeff, Real d_coeff) const {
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

  parthenon::FFTManager &fft;
  SpectralGrid geometry;
  std::size_t nr, nf;
  Real scale;
  Field scalar, temporary;
  FourierField spectrum, inverse;
};

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_MHD_SPECTRAL_HPP_
