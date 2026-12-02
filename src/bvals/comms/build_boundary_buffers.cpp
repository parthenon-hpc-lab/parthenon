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
  // carry data. Buffers with metadata hold just the metadata (from a pool of that size)
  // while their variable is unallocated.
  constexpr int metadata_size = BufferMetadataSize(BTYPE);
  std::vector<std::pair<int, int>> buf_sizes;
  const auto count_buffer = [&](int buf_size, bool allocated) {
    nbufs[buf_size] += 1;
    nbufs_allocated[buf_size] += allocated;
    if (metadata_size > 0) {
      nbufs[metadata_size] += 1;
      nbufs_allocated[metadata_size] += !allocated;
    }
  };
  ForEachBoundary<BTYPE>(
      md, [&](auto pmb, sp_mbd_t /*rc*/, const nb_t &nb, const sp_cv_t v) {
        int send_size = metadata_size, recv_size = metadata_size;
        if (pmb->gid != nb.gid || !nb.offsets.IsCell() || nb.remesh_transfer) {
          if constexpr (IsSender(BTYPE)) send_size += GetSendBufferSize(pmb, nb, v);
          if constexpr (IsReceiver(BTYPE))
            if (nb.rank != Globals::my_rank)
              recv_size += GetReceiveBufferSize(pmb, nb, v);
        }
        buf_sizes.emplace_back(send_size, recv_size);
        if constexpr (IsSender(BTYPE)) count_buffer(send_size, v->IsAllocated());
        if constexpr (IsReceiver(BTYPE))
          if (nb.rank != Globals::my_rank) count_buffer(recv_size, v->IsAllocated());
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

  const auto get_metadata_resource = get_resource_method(metadata_size);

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
          if (metadata_size > 0) reserve_pool(metadata_size);
          pmesh->LockCommLaneNumbers(BTYPE);
          for (int lane = 0; lane < pmesh->GetNumberOfCommLanes(BTYPE); ++lane) {
            auto s_key = SendKey(pmb, nb, v, BTYPE, lane);
            const int tag = pmesh->tag_map.GetTag(pmb, nb, lane);
            if (buf_map.count(s_key) == 0)
              buf_map[s_key] = CommBuffer<buf_pool_t<Real>::owner_t>(
                  tag, sender_rank, receiver_rank, comm, get_resource_method(send_size),
                  use_sparse_buffers, metadata_size, get_metadata_resource);
          }
        }

        // Also build the non-local receive buffers here
        if constexpr (IsReceiver(BTYPE)) {
          if (sender_rank != receiver_rank) {
            reserve_pool(recv_size);
            if (metadata_size > 0) reserve_pool(metadata_size);
            pmesh->LockCommLaneNumbers(BTYPE);
            for (int lane = 0; lane < pmesh->GetNumberOfCommLanes(BTYPE); ++lane) {
              auto r_key = ReceiveKey(pmb, nb, v, BTYPE, lane);
              const int tag = pmesh->tag_map.GetTag(pmb, nb, lane);
              if (buf_map.count(r_key) == 0)
                buf_map[r_key] = CommBuffer<buf_pool_t<Real>::owner_t>(
                    tag, receiver_rank, sender_rank, comm, get_resource_method(recv_size),
                    use_sparse_buffers, metadata_size, get_metadata_resource);
            }
          }
        }
      });
}

template <BoundaryType BTYPE>
void RegisterCoalescedCommsSubset(std::shared_ptr<MeshData<Real>> &md) {
  Mesh *pmesh = md->GetMeshPointer();
  if (!pmesh->UseCoalescedComms(BTYPE)) return;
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

template <BoundaryType... BTYPES>
TaskStatus BuildBuffers(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md->GetMeshPointer();
  (BuildBoundaryBufferSubset<BTYPES>(md, pmesh->boundary_comm_map), ...);
  (RegisterCoalescedCommsSubset<BTYPES>(md), ...);
  return TaskStatus::complete;
}

template TaskStatus
BuildBuffers<BoundaryType::any, BoundaryType::flxcor_send, BoundaryType::flxcor_recv,
             BoundaryType::gmg_same, BoundaryType::gmg_prolongate_send,
             BoundaryType::gmg_prolongate_recv, BoundaryType::gmg_restrict_send,
             BoundaryType::gmg_restrict_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
BuildBuffers<BoundaryType::remesh_send>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
BuildBuffers<BoundaryType::remesh_recv>(std::shared_ptr<MeshData<Real>> &);

TaskStatus BuildBoundaryBuffers(Mesh *pmesh) {
  PARTHENON_INSTRUMENT
  // JMM: Estimates about chunk size, pre-allocation, etc., are tuned to all blocks on a
  // rank, so the buffers are built on the base partition. Coalesced comms identify a
  // MeshData by its partition, so they are registered on the default partitions.
  // TODO(JMM): I don't like that we need to add base with the base partition here. We
  // shouldn't have to, but I don't know how to fix it without a refactor.
  auto &md_base = pmesh->mesh_data.Add("base", pmesh->GetBasePartition());
  BuildBoundaryBufferSubset<BoundaryType::any>(md_base, pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::flxcor_send>(md_base, pmesh->boundary_comm_map);
  BuildBoundaryBufferSubset<BoundaryType::flxcor_recv>(md_base, pmesh->boundary_comm_map);
  if (pmesh->do_coalesced_comms) {
    for (auto &partition : pmesh->GetDefaultBlockPartitions()) {
      auto &md = pmesh->mesh_data.Add("base", partition);
      RegisterCoalescedCommsSubset<BoundaryType::any>(md);
      RegisterCoalescedCommsSubset<BoundaryType::flxcor_send>(md);
      RegisterCoalescedCommsSubset<BoundaryType::flxcor_recv>(md);
    }
  }
  return TaskStatus::complete;
}

} // namespace parthenon
