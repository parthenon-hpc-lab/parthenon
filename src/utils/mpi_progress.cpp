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

#include "utils/mpi_progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "globals.hpp"
#include "parthenon_mpi.hpp"
#include "utils/error_checking.hpp"

namespace parthenon {

namespace {
double Now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
} // namespace

MPIProgressThread &MPIProgressThread::Instance() {
  static MPIProgressThread instance;
  return instance;
}

MPIProgressThread::~MPIProgressThread() {
  if (thread_.joinable()) {
    stop_ = true;
    thread_.join();
  }
}

void MPIProgressThread::ReadEnvironment() {
  const char *us = std::getenv("PARTHENON_MPI_PROGRESS_US");
  if (us != nullptr && std::string(us) != "") {
    requested_ = true;
    interval_us_ = std::max(0, std::atoi(us));
  }
  const char *cpu = std::getenv("PARTHENON_MPI_PROGRESS_CPU");
  if (cpu != nullptr && std::string(cpu) != "") cpu_setting_ = cpu;
}

// Decide which CPU to pin the progress thread to, and remove it from the main thread's
// affinity mask when it was chosen automatically. Must be called on the main thread.
void MPIProgressThread::ChooseCPU() {
#ifdef __linux__
  if (cpu_setting_ == "none") return;
  if (cpu_setting_ != "auto") {
    pinned_cpu_ = std::atoi(cpu_setting_.c_str());
    return;
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return;
  if (CPU_COUNT(&mask) < 2) return;
  for (int c = CPU_SETSIZE - 1; c >= 0; --c) {
    if (CPU_ISSET(c, &mask)) {
      pinned_cpu_ = c;
      break;
    }
  }
  CPU_CLR(pinned_cpu_, &mask);
  removed_from_main_ = (sched_setaffinity(0, sizeof(mask), &mask) == 0);
#endif
}

void MPIProgressThread::Loop() {
#ifdef MPI_PARALLEL
#ifdef __linux__
  if (pinned_cpu_ >= 0) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(pinned_cpu_, &mask);
    pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
  }
#endif
  const auto interval = std::chrono::microseconds(interval_us_);
  std::int64_t n = 0;
  while (!stop_.load(std::memory_order_relaxed)) {
    int flag;
    MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, comm_, &flag, MPI_STATUS_IGNORE);
    ++n;
    if (interval_us_ > 0) {
      std::this_thread::sleep_for(interval);
    } else {
      std::this_thread::yield();
    }
  }
  iterations_ = n;
#endif
}

int MPIProgressThread::InitMPI(int *argc, char ***argv) {
#ifdef MPI_PARALLEL
  ReadEnvironment();
  int initialized;
  PARTHENON_MPI_CHECK(MPI_Initialized(&initialized));
  if (initialized) return MPI_SUCCESS;
  if (!requested_) return MPI_Init(argc, argv);
  int provided;
  return MPI_Init_thread(argc, argv, MPI_THREAD_MULTIPLE, &provided);
#else
  return 0;
#endif
}

void MPIProgressThread::Start() {
#ifdef MPI_PARALLEL
  if (running_) return;
  // MPI may have been initialized by the application, in which case InitMPI did not run
  ReadEnvironment();
  if (!requested_) return;
  int provided;
  PARTHENON_MPI_CHECK(MPI_Query_thread(&provided));
  if (provided < MPI_THREAD_MULTIPLE) {
    if (Globals::my_rank == 0)
      std::printf(
          "### WARNING: PARTHENON_MPI_PROGRESS_US is set but MPI does not provide "
          "MPI_THREAD_MULTIPLE (provided = %d), not starting the MPI progress "
          "thread\n",
          provided);
    requested_ = false;
    return;
  }
  PARTHENON_MPI_CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &comm_));
  ChooseCPU();
  stop_ = false;
  t_start_ = Now();
  thread_ = std::thread([this]() { Loop(); });
  running_ = true;

  // Report the pinning of every rank on rank 0
  int info[3] = {pinned_cpu_, removed_from_main_ ? 1 : 0, 0};
#ifdef __linux__
  info[2] = sched_getcpu();
#endif
  std::vector<int> all(Globals::my_rank == 0 ? 3 * Globals::nranks : 0);
  PARTHENON_MPI_CHECK(
      MPI_Gather(info, 3, MPI_INT, all.data(), 3, MPI_INT, 0, MPI_COMM_WORLD));
  if (Globals::my_rank == 0) {
    std::printf("MPI progress thread started: interval %d us (%s), CPU setting '%s'\n",
                interval_us_, interval_us_ > 0 ? "sleep" : "yield", cpu_setting_.c_str());
    for (int r = 0; r < Globals::nranks; ++r)
      std::printf("  rank %d: progress thread CPU %d%s, main thread on CPU %d\n", r,
                  all[3 * r], all[3 * r + 1] ? " (removed from main thread mask)" : "",
                  all[3 * r + 2]);
    std::fflush(stdout);
  }
#endif
}

void MPIProgressThread::Stop() {
#ifdef MPI_PARALLEL
  if (!running_) return;
  stop_ = true;
  thread_.join();
  running_ = false;
  const double dt = Now() - t_start_;
  double loc[2] = {static_cast<double>(iterations_), dt};
  double mx[2], mn[2];
  PARTHENON_MPI_CHECK(MPI_Reduce(loc, mx, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  PARTHENON_MPI_CHECK(MPI_Reduce(loc, mn, 2, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
  if (Globals::my_rank == 0) {
    std::printf("MPI progress thread: %.0f-%.0f iterations over %.3f s, mean period "
                "%.2f-%.2f us\n",
                mn[0], mx[0], dt, 1e6 * dt / std::max(mx[0], 1.0),
                1e6 * dt / std::max(mn[0], 1.0));
    std::fflush(stdout);
  }
  PARTHENON_MPI_CHECK(MPI_Comm_free(&comm_));
#endif
}

} // namespace parthenon
