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

// Optional background thread that periodically calls MPI_Iprobe so that the MPI library
// can progress outstanding requests (e.g. rendezvous sends) while the main thread is busy
// outside of MPI. MPI is initialized before the input file is read, so this is controlled
// by environment variables:
//
//   PARTHENON_MPI_PROGRESS_US   unset: no progress thread (MPI_Init as usual)
//                               N > 0: call MPI_Iprobe, then sleep N microseconds
//                               0:     call MPI_Iprobe, then yield (busy loop)
//   PARTHENON_MPI_PROGRESS_CPU  auto (default): pin the thread to the highest CPU in the
//                               process affinity mask and remove that CPU from the main
//                               thread's mask (only if the mask has more than one CPU)
//                               none: don't pin
//                               N: pin the thread to CPU N
//
// Other values of either variable are an error. The thread is stopped by
// ParthenonFinalize, or by MPI_Finalize if the application finalizes MPI itself.
//
// Requesting the thread requires MPI_THREAD_MULTIPLE. If MPI does not provide it, a
// warning is printed and no thread is started.

#ifndef UTILS_MPI_PROGRESS_HPP_
#define UTILS_MPI_PROGRESS_HPP_

#include <atomic>
#include <string>
#include <thread>

#include "parthenon_mpi.hpp"

namespace parthenon {

// There is one progress thread per process, owned by the singleton instance.
class MPIProgressThread {
 public:
  static MPIProgressThread &Instance();

  MPIProgressThread(const MPIProgressThread &) = delete;
  MPIProgressThread &operator=(const MPIProgressThread &) = delete;

  // Initialize MPI (if it is not initialized already), requesting MPI_THREAD_MULTIPLE if
  // the progress thread is requested. Returns the MPI error code.
  int InitMPI(int *argc, char ***argv);

  // Start the progress thread if it was requested and MPI supports it. Collective.
  void Start();

  // Stop the progress thread (if running). Collective if the thread was started. If it
  // is not called before MPI_Finalize, MPI_Finalize calls it.
  void Stop();

  bool Running() const { return running_; }

 private:
  MPIProgressThread() = default;
  // Joins the thread if Stop was never called, without calling MPI
  ~MPIProgressThread();

  void ReadEnvironment();
  void ChooseCPU();
  bool PinThread();
  void Loop();

  bool requested_{false};
  int interval_us_{0};
  std::string cpu_setting_{"auto"};
  int pinned_cpu_{-1};
  bool removed_from_main_{false};

  std::thread thread_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_{false};
#ifdef MPI_PARALLEL
  MPI_Comm comm_{MPI_COMM_NULL};
#endif
};

} // namespace parthenon

#endif // UTILS_MPI_PROGRESS_HPP_
