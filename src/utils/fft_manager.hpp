//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

// This file was made in part with generative AI.

#ifndef UTILS_FFT_MANAGER_HPP_
#define UTILS_FFT_MANAGER_HPP_

#include <complex>
#include <memory>

#include "parthenon_arrays.hpp"
#include "utils/uniform_grid_helper.hpp"

namespace parthenon {

class Mesh;

class FFTManager {
  friend class Mesh;

 public:
  explicit FFTManager(Mesh *mesh);
  // Rank-local cubic FFTs for spatially windowed spectra.
  FFTManager(int local_side, int max_batch);
  ~FFTManager();

  void Forward(const Real *input, Kokkos::complex<Real> *output);
  void ForwardBatch(int batch, const Real *input, Kokkos::complex<Real> *output);

  void Backward(const Kokkos::complex<Real> *input, Real *output);

  // -----------------------------
  // Box info
  // -----------------------------

  parthenon::Box3D fourier_space_box() const;
  parthenon::Box3D real_space_box() const;

  std::size_t size_fourier_space_box() const; // total number of points
  std::size_t size_real_space_box() const;

  // -----------------------------
  // Device-copyable kernel helper
  // -----------------------------
  struct KernelHelper {
    parthenon::Box3D fourier_box;
    parthenon::Box3D real_box;
    int nx1, nx2, nx3;

    // Flat index into the local Fourier-space array
    KOKKOS_INLINE_FUNCTION
    std::int64_t FourierFlatIndex(const int k, const int j, const int i) const {
      return ((std::int64_t)(k - fourier_box.low[2]) * fourier_box.size[1] +
              (j - fourier_box.low[1])) *
                 fourier_box.size[0] +
             i - fourier_box.low[0];
    }

    // Flat index into the local real-space array
    KOKKOS_INLINE_FUNCTION
    std::int64_t RealFlatIndex(const int k, const int j, const int i) const {
      return ((std::int64_t)(k - real_box.low[2]) * real_box.size[1] +
              (j - real_box.low[1])) *
                 real_box.size[0] +
             i - real_box.low[0];
    }

    // Integer wavevector components (handles negative frequencies)
    // For r2c transforms, kx >= 0 always
    KOKKOS_INLINE_FUNCTION
    std::array<int, 3> Wavevector(const int k, const int j, const int i) const {
      return {k <= nx3 / 2 ? k : k - nx3, j <= nx2 / 2 ? j : j - nx2, i};
    }
  };

  // Returns a device-copyable helper for use inside Kokkos kernels.
  // Capture by value in KOKKOS_LAMBDA:
  //   auto helper = fftManager->GetKernelHelper();
  //   par_for(..., KOKKOS_LAMBDA(...) { helper.FourierFlatIndex(...); });
  KernelHelper GetKernelHelper() const {
    return {fourier_space_box(), real_space_box(), nx1_, nx2_, nx3_};
  }

 private:
  struct Impl;                 // opaque implementation
  std::unique_ptr<Impl> impl_; // owns backend-specific data

  Mesh *mesh_ = nullptr;

  // Global mesh dimensions, stored during Initialize()
  int nx1_ = 0, nx2_ = 0, nx3_ = 0;
};

} // namespace parthenon

#endif // UTILS_FFT_MANAGER_HPP_
