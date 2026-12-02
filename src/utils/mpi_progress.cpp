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

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "globals.hpp"
#include "parthenon_mpi.hpp"
#include "utils/error_checking.hpp"

namespace parthenon {

namespace {
// Parse a non-negative integer, returning -1 if str is not one
int ParseNonNegativeInt(const std::string &str) {
  if (str.empty() || str.size() > 9 ||
      !std::all_of(str.begin(), str.end(), [](char c) { return c >= '0' && c <= '9'; }))
    return -1;
  return std::stoi(str);
}

#ifdef MPI_PARALLEL
// Delete callback of an MPI_COMM_SELF attribute, which MPI_Finalize calls before it shuts
// MPI down, so the thread is stopped even if the application finalizes MPI itself
int StopOnFinalize(MPI_Comm /*comm*/, int keyval, void * /*attr*/, void * /*extra*/) {
  MPIProgressThread::Instance().Stop();
  return MPI_Comm_free_keyval(&keyval);
}
#endif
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
    interval_us_ = ParseNonNegativeInt(us);
    PARTHENON_REQUIRE_THROWS(interval_us_ >= 0,
                             "PARTHENON_MPI_PROGRESS_US must be a non-negative integer "
                             "number of microseconds, got '" +
                                 std::string(us) + "'");
  }
  const char *cpu = std::getenv("PARTHENON_MPI_PROGRESS_CPU");
  if (cpu != nullptr && std::string(cpu) != "") cpu_setting_ = cpu;
  PARTHENON_REQUIRE_THROWS(cpu_setting_ == "auto" || cpu_setting_ == "none" ||
                               ParseNonNegativeInt(cpu_setting_) >= 0,
                           "PARTHENON_MPI_PROGRESS_CPU must be 'auto', 'none' or a CPU "
                           "number, got '" +
                               cpu_setting_ + "'");
}

// Decide which CPU to pin the progress thread to, and remove it from the main thread's
// affinity mask when it was chosen automatically. Must be called on the main thread.
void MPIProgressThread::ChooseCPU() {
#ifdef __linux__
  if (cpu_setting_ == "none") return;
  if (cpu_setting_ != "auto") {
    pinned_cpu_ = ParseNonNegativeInt(cpu_setting_);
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

// Pin the progress thread to pinned_cpu_. Returns false if that failed.
bool MPIProgressThread::PinThread() {
#ifdef __linux__
  if (pinned_cpu_ < 0) return true;
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(pinned_cpu_, &mask);
  return pthread_setaffinity_np(thread_.native_handle(), sizeof(mask), &mask) == 0;
#else
  return true;
#endif
}

void MPIProgressThread::Loop() {
#ifdef MPI_PARALLEL
  const auto interval = std::chrono::microseconds(interval_us_);
  while (!stop_.load(std::memory_order_relaxed)) {
    int flag;
    MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, comm_, &flag, MPI_STATUS_IGNORE);
    if (interval_us_ > 0) {
      std::this_thread::sleep_for(interval);
    } else {
      std::this_thread::yield();
    }
  }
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
      PARTHENON_WARN("PARTHENON_MPI_PROGRESS_US is set but MPI does not provide "
                     "MPI_THREAD_MULTIPLE (provided = " +
                     std::to_string(provided) +
                     "), not starting the MPI progress thread");
    requested_ = false;
    return;
  }
  PARTHENON_MPI_CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &comm_));
  ChooseCPU();
  stop_ = false;
  thread_ = std::thread([this]() { Loop(); });
  running_ = true;
  const bool pin_failed = !PinThread();
  int keyval;
  PARTHENON_MPI_CHECK(
      MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, StopOnFinalize, &keyval, nullptr));
  PARTHENON_MPI_CHECK(MPI_Comm_set_attr(MPI_COMM_SELF, keyval, nullptr));

  // Summarize the pinning over all ranks on rank 0
  int counts[3] = {pinned_cpu_ >= 0 && !pin_failed, removed_from_main_, pin_failed};
  int totals[3] = {0, 0, 0};
  PARTHENON_MPI_CHECK(MPI_Reduce(counts, totals, 3, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD));
  if (Globals::my_rank == 0) {
    std::printf("MPI progress thread started: interval %d us (%s), CPU setting '%s', "
                "pinned on %d of %d ranks (CPU removed from the main thread on %d)\n",
                interval_us_, interval_us_ > 0 ? "sleep" : "yield", cpu_setting_.c_str(),
                totals[0], Globals::nranks, totals[1]);
    if (totals[2] > 0)
      PARTHENON_WARN("Pinning the MPI progress thread failed on " +
                     std::to_string(totals[2]) + " ranks");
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
  PARTHENON_MPI_CHECK(MPI_Comm_free(&comm_));
#endif
}

} // namespace parthenon
