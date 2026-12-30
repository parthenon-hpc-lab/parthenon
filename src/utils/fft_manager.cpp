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

#include <memory>
#include <vector>

#include "fft_manager.hpp"
#include "heffte.h"
#include "mesh/mesh.hpp"
#include "utils/error_checking.hpp"
#include "utils/instrument.hpp"

namespace parthenon {

struct FFTManager::Impl {
// @pgrete: Can the backend selection be made nicer?
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  using BackendTag = heffte::backend::default_backend<heffte::tag::gpu>::type;
#elif defined(KOKKOS_ENABLE_SYCL)
  static_assert(false, "heFFTe's SYCL backend is not yet tested with Parthenon. Please "
                       "test and enable this code.");
#else
  using BackendTag = heffte::backend::default_backend<heffte::tag::cpu>::type;
#endif

  heffte::fft3d_r2c<BackendTag> fft_plan;
  ParArray1D<std::complex<Real>> workspace_;
  int max_batch;

  Impl(const heffte::box3d<> &real_space_box, const heffte::box3d<> &fourier_space_box,
       int r2c_direction, MPI_Comm comm, heffte::plan_options options, int batch = 1)
      : fft_plan(real_space_box, fourier_space_box, r2c_direction, comm, options),
        workspace_("fft workspace", fft_plan.size_workspace()), max_batch(batch) {
  }
};

FFTManager::FFTManager(Mesh *mesh) : mesh_(mesh) {
  auto UniformGridHelper = mesh_->GetUniformGridHelper();

  auto mesh_size = mesh_->mesh_size;
  nx1_ = mesh_size.nx(X1DIR);
  nx2_ = mesh_size.nx(X2DIR);
  nx3_ = mesh_size.nx(X3DIR);

  std::int64_t r2c_direction = 0;

  heffte::box3d<> real_indexes({0, 0, 0}, {nx1_ - 1, nx2_ - 1, nx3_ - 1});
  heffte::box3d<> complex_indexes({0, 0, 0}, {nx1_ / 2, nx2_ - 1, nx3_ - 1});

  assert(real_indexes.r2c(r2c_direction) == complex_indexes);

  auto &mesh_start_idx = UniformGridHelper->local_mesh_box.low;
  auto &mesh_end_idx = UniformGridHelper->local_mesh_box.high;

  const heffte::box3d<> real_space_box(
      {mesh_start_idx[0], mesh_start_idx[1], mesh_start_idx[2]},
      {static_cast<int>(mesh_end_idx[0]), static_cast<int>(mesh_end_idx[1]),
       static_cast<int>(mesh_end_idx[2])});

  std::array<int, 3> proc_grid =
      heffte::proc_setup_min_surface(complex_indexes, parthenon::Globals::nranks);

  std::vector<heffte::box3d<>> complex_boxes =
      heffte::split_world(complex_indexes, proc_grid);

  heffte::box3d<> const fourier_space_box = complex_boxes[parthenon::Globals::my_rank];

  heffte::plan_options options = heffte::default_options<Impl::BackendTag>();
  options.algorithm = heffte::reshape_algorithm::p2p_plined;

  impl_ = std::make_unique<Impl>(real_space_box, fourier_space_box, r2c_direction,
                                 MPI_COMM_WORLD, options);
} // FFTManager::FFTManager

FFTManager::FFTManager(int local_side, int max_batch)
    : nx1_(local_side), nx2_(local_side), nx3_(local_side) {
  PARTHENON_REQUIRE_THROWS(local_side > 0 && max_batch > 0,
                           "Rank-local FFT dimensions and batch must be positive");
  const heffte::box3d<> real_box({0, 0, 0},
                                 {local_side - 1, local_side - 1, local_side - 1});
  const auto options = heffte::default_options<Impl::BackendTag>();
  impl_ = std::make_unique<Impl>(real_box, real_box.r2c(0), 0, MPI_COMM_SELF, options,
                                 max_batch);
}

// -----------------------------
// Forward / Backward
// -----------------------------
void FFTManager::Forward(const Real *input, Kokkos::complex<Real> *output) {
  PARTHENON_INSTRUMENT
  impl_->fft_plan.forward(
      // We have the interface use Kokkos:complex so that complex arithmetic in Kokkos
      // kernels is possible,
      // but heFFTe's interface uses std::complex, so we need to reinterpret_cast here.
      input, reinterpret_cast<std::complex<Real> *>(output), impl_->workspace_.data(),
      heffte::scale::full);
}

void FFTManager::ForwardBatch(int batch, const Real *input,
                              Kokkos::complex<Real> *output) {
  PARTHENON_REQUIRE_THROWS(batch > 0 && batch <= impl_->max_batch,
                           "FFT batch exceeds the plan's configured batch capacity");
  const auto nr = impl_->fft_plan.size_inbox();
  const auto nf = impl_->fft_plan.size_outbox();
  // heFFTe's no-reshape batched R2C path can use a real-box stride for the
  // complex output. Reuse the plan and its single-transform workspace here.
  for (int b = 0; b < batch; ++b)
    Forward(input + b * nr, output + b * nf);
}

void FFTManager::Backward(const Kokkos::complex<Real> *input, Real *output) {
  PARTHENON_INSTRUMENT
  impl_->fft_plan.backward(reinterpret_cast<const std::complex<Real> *>(input), output,
                           impl_->workspace_.data(), heffte::scale::none);
}

// -----------------------------
// Boxes and sizes
// -----------------------------
parthenon::Box3D FFTManager::fourier_space_box() const {
  parthenon::Box3D box;
  const auto &b = impl_->fft_plan.outbox();
  for (int i = 0; i < 3; i++) {
    box.low[i] = b.low[i];
    box.high[i] = b.high[i];
    box.size[i] = b.high[i] - b.low[i] + 1;
  }
  return box;
}

parthenon::Box3D FFTManager::real_space_box() const {
  parthenon::Box3D box;
  const auto &b = impl_->fft_plan.inbox();
  for (int i = 0; i < 3; i++) {
    box.low[i] = b.low[i];
    box.high[i] = b.high[i];
    box.size[i] = b.high[i] - b.low[i] + 1;
  }
  return box;
}

std::size_t FFTManager::size_fourier_space_box() const {
  const auto box = fourier_space_box();
  return static_cast<std::size_t>(box.size[0]) * static_cast<std::size_t>(box.size[1]) *
         static_cast<std::size_t>(box.size[2]);
}

std::size_t FFTManager::size_real_space_box() const {
  const auto box = real_space_box();
  return static_cast<std::size_t>(box.size[0]) * static_cast<std::size_t>(box.size[1]) *
         static_cast<std::size_t>(box.size[2]);
}

FFTManager::~FFTManager() = default;

} // namespace parthenon
