//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2022 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2022-2026. Triad National Security, LLC. All rights reserved.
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

#include <algorithm>
#include <cstddef>
#include <iostream> // debug
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bvals_in_one.hpp"
#include "bvals_utils.hpp"
#include "coalesced_buffers.hpp"
#include "config.hpp"
#include "globals.hpp"
#include "interface/variable.hpp"
#include "kokkos_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "mesh/meshblock.hpp"
#include "utils/error_checking.hpp"
#include "utils/loop_utils.hpp"

namespace parthenon {

using namespace loops;
using namespace loops::shorthands;

namespace {
template <BoundaryType BTYPE>
void BuildBoundaryBufferSubset(std::shared_ptr<MeshData<Real>> &md,
                               Mesh::comm_buf_map_t &buf_map) {
  Mesh *pmesh = md->GetMeshPointer();
  // Number of buffers of each size, and how many of those are for allocated variables
  std::unordered_map<std::size_t, std::size_t> nbufs, nbufs_allocated;

  // The exact sizes of the send and receive buffers of each boundary, in the order
  // ForEachBoundary visits them. Multigrid logic requires blocks sending messages to
  // themselves (since the same block can show up on two multigrid levels). This doesn't
  // require any data transfer, so the message size can be zero. It is essentially just a
  // flag to show that the block is done being used on one level and can be used on the
  // next level. Remesh transfers between an old and a new block that share a gid do
  // carry data.
  std::vector<std::pair<int, int>> buf_sizes;
  ForEachBoundary<BTYPE>(
      md, [&](auto pmb, sp_mbd_t /*rc*/, const nb_t &nb, const sp_cv_t v) {
        int send_size = 0, recv_size = 0;
        if (pmb->gid != nb.gid || !nb.offsets.IsCell() || nb.remesh_transfer) {
          if constexpr (IsSender(BTYPE)) send_size = GetSendBufferSize(pmb, nb, v);
          if constexpr (IsReceiver(BTYPE))
            if (nb.rank != Globals::my_rank) recv_size = GetReceiveBufferSize(pmb, nb, v);
        }
        buf_sizes.emplace_back(send_size, recv_size);
        if constexpr (IsSender(BTYPE)) {
          nbufs[send_size] += 1;
          nbufs_allocated[send_size] += v->IsAllocated();
        }
        if constexpr (IsReceiver(BTYPE)) {
          if (nb.rank != Globals::my_rank) {
            nbufs[recv_size] += 1;
            nbufs_allocated[recv_size] += v->IsAllocated();
          }
        }
      });

  // Make sure there is a pool for buffers of a size, with enough free buffers
  const auto reserve_pool = [&](int buf_size) {
    if (!pmesh->pool_map.Contains(buf_size)) {
      // Minimum number of comm buffers to initialize a pool of a
      // given shape with. As an upper bound, we use the maximum
      // number that might be present.
      const std::size_t nbuf = std::min(pmesh->CommBufferChunkSize(), nbufs.at(buf_size));
      pmesh->pool_map.AddPool(buf_size, nbuf);
    }
    const std::int64_t new_buffers_req =
        nbufs_allocated.at(buf_size) -
        pmesh->pool_map.GetPool(buf_size).NumBuffersInPool();
    if (new_buffers_req > 0) {
      pmesh->pool_map.AddFreeObjectsToPool(buf_size, new_buffers_req);
    }
  };
  const auto get_resource_method = [pmesh](int buf_size) {
    return [pmesh, buf_size](int size) {
      PARTHENON_REQUIRE(size <= buf_size,
                        "Asking for a buffer that is larger than size of pool.");
      return buf_pool_t<Real>::owner_t(pmesh->pool_map.GetPool(buf_size).Get());
    };
  };

  int ibound = 0;
  ForEachBoundary<BTYPE>(
      md, [&](auto pmb, sp_mbd_t /*rc*/, const nb_t &nb, const sp_cv_t v) {
        const auto [send_size, recv_size] = buf_sizes[ibound++];
        const int receiver_rank = nb.rank;
        const int sender_rank = Globals::my_rank;

#ifdef MPI_PARALLEL
        // Get a bi-directional mpi tag for this pair of blocks
        auto comm_label = v->label();
        mpi_comm_t comm = pmesh->GetMPIComm(comm_label);

#else
      // Setting to zero is fine here since this doesn't actually get used when everything
      // is on the same rank
      mpi_comm_t comm = 0;
#endif

        bool use_sparse_buffers = v->IsSet(Metadata::Sparse);

        // Build send buffer (unless this is a receiving flux boundary)
        if constexpr (IsSender(BTYPE)) {
          reserve_pool(send_size);
          pmesh->LockCommLaneNumbers(BTYPE);
          for (int lane = 0; lane < pmesh->GetNumberOfCommLanes(BTYPE); ++lane) {
            auto s_key = SendKey(pmb, nb, v, BTYPE, lane);
            const int tag = pmesh->tag_map.GetTag(pmb, nb, lane);
            if (buf_map.count(s_key) == 0)
              buf_map[s_key] = CommBuffer<buf_pool_t<Real>::owner_t>(
                  tag, sender_rank, receiver_rank, comm, get_resource_method(send_size),
                  use_sparse_buffers);
          }
        }

        // Also build the non-local receive buffers here
        if constexpr (IsReceiver(BTYPE)) {
          if (sender_rank != receiver_rank) {
            reserve_pool(recv_size);
            pmesh->LockCommLaneNumbers(BTYPE);
            for (int lane = 0; lane < pmesh->GetNumberOfCommLanes(BTYPE); ++lane) {
              auto r_key = ReceiveKey(pmb, nb, v, BTYPE, lane);
              const int tag = pmesh->tag_map.GetTag(pmb, nb, lane);
              if (buf_map.count(r_key) == 0)
                buf_map[r_key] = CommBuffer<buf_pool_t<Real>::owner_t>(
                    tag, receiver_rank, sender_rank, comm, get_resource_method(recv_size),
                    use_sparse_buffers);
            }
          }
        }
      });
}

template <BoundaryType BTYPE>
void RegisterCoalescedCommsSubset(std::shared_ptr<MeshData<Real>> &md) {
  Mesh *pmesh = md->GetMeshPointer();
  // Register the partition even if it has no off-rank neighbors, so that coalesced
  // communication on it is a no-op rather than an error
  if constexpr (IsSender(BTYPE)) {
    PARTHENON_REQUIRE(
        md->partition != nullptr,
        "Coalesced comms require MeshData built from a BlockListPartition.");
    pmesh->pcoalesced_comms->RegisterPartition(md->partition.get());
  }
  pmesh->LockCommLaneNumbers(BTYPE);
  const int nlanes = pmesh->GetNumberOfCommLanes(BTYPE);
  ForEachBoundary<BTYPE>(
      md, [&](auto pmb, sp_mbd_t /*rc*/, const nb_t &nb, const sp_cv_t v) {
        const int receiver_rank = nb.rank;
        const int sender_rank = Globals::my_rank;
        if (receiver_rank != sender_rank) {
          for (int lane = 0; lane < nlanes; ++lane) {
            if constexpr (IsSender(BTYPE)) {
              pmesh->pcoalesced_comms->AddSendBuffer(md->partition.get(), pmb, nb, v,
                                                     BTYPE, lane);
            }
            if constexpr (IsReceiver(BTYPE)) {
              pmesh->pcoalesced_comms->AddRecvBuffer(pmb, nb, v, BTYPE, lane);
            }
          }
        }
      });
}

} // namespace

TaskStatus BuildBoundaryBuffers(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md->GetMeshPointer();

  BuildBoundaryBufferSubset<BoundaryType::any>(md, pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::flxcor_send>(md, pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::flxcor_recv>(md, pmesh->boundary_comm_map);

  return TaskStatus::complete;
}

TaskStatus BuildGMGBoundaryBuffers(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md->GetMeshPointer();

  BuildBoundaryBufferSubset<BoundaryType::gmg_same>(md, pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::gmg_prolongate_send>(md,
                                                               pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::gmg_prolongate_recv>(md,
                                                               pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::gmg_restrict_send>(md,
                                                             pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::gmg_restrict_recv>(md,
                                                             pmesh->boundary_comm_map);

  return TaskStatus::complete;
}

TaskStatus RegisterCoalescedComms(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  RegisterCoalescedCommsSubset<BoundaryType::any>(md);
  RegisterCoalescedCommsSubset<BoundaryType::flxcor_send>(md);
  RegisterCoalescedCommsSubset<BoundaryType::flxcor_recv>(md);

  return TaskStatus::complete;
}

TaskStatus RegisterCoalescedCommsGMG(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  RegisterCoalescedCommsSubset<BoundaryType::gmg_same>(md);
  RegisterCoalescedCommsSubset<BoundaryType::gmg_prolongate_send>(md);
  RegisterCoalescedCommsSubset<BoundaryType::gmg_prolongate_recv>(md);
  RegisterCoalescedCommsSubset<BoundaryType::gmg_restrict_send>(md);
  RegisterCoalescedCommsSubset<BoundaryType::gmg_restrict_recv>(md);

  return TaskStatus::complete;
}

TaskStatus BuildRemeshSendBuffers(std::shared_ptr<MeshData<Real>> &md_old) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md_old->GetMeshPointer();
  BuildBoundaryBufferSubset<BoundaryType::remesh_send>(md_old, pmesh->boundary_comm_map);
  if (pmesh->do_coalesced_comms)
    RegisterCoalescedCommsSubset<BoundaryType::remesh_send>(md_old);
  return TaskStatus::complete;
}

TaskStatus BuildRemeshReceiveBuffers(std::shared_ptr<MeshData<Real>> &md_new) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md_new->GetMeshPointer();
  BuildBoundaryBufferSubset<BoundaryType::remesh_recv>(md_new, pmesh->boundary_comm_map);
  if (pmesh->do_coalesced_comms)
    RegisterCoalescedCommsSubset<BoundaryType::remesh_recv>(md_new);
  return TaskStatus::complete;
}

TaskStatus RegisterCoalescedComms(Mesh *pmesh) {
  for (auto &partition : pmesh->GetDefaultBlockPartitions()) {
    auto &md = pmesh->mesh_data.Add("base", partition);
    RegisterCoalescedComms(md);
  }
  return TaskStatus::complete;
}

} // namespace parthenon
