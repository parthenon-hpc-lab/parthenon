//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2022-2026 The Parthenon collaboration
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
#include <cstdio>
#include <iostream> // debug
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "bnd_info.hpp"
#include "bvals/boundary_conditions.hpp"
#include "bvals_in_one.hpp"
#include "bvals_utils.hpp"
#include "coalesced_buffers.hpp"
#include "config.hpp"
#include "globals.hpp"
#include "interface/variable.hpp"
#include "kokkos_abstraction.hpp"
#include "mesh/forest/logical_coordinate_transformation.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "mesh/meshblock.hpp"
#include "prolong_restrict/prolong_restrict.hpp"

#include "tasks/tasks.hpp"
#include "utils/error_checking.hpp"
#include "utils/loop_utils.hpp"

namespace parthenon {

using namespace loops;
using namespace loops::shorthands;

template <BoundaryType bound_type>
TaskStatus SendBoundBufsWithRestrictOption(std::shared_ptr<MeshData<Real>> &md,
                                           bool do_restriction) {
  PARTHENON_INSTRUMENT

  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, true);

  if (cache.RequiresReinitialize(pmesh))
    InitializeBufferCache<bound_type>(md, &(pmesh->boundary_comm_map), &cache,
                                      SendKey<sp_cv_t>);

  auto [rebuild, nbound, other_communication_unfinished] =
      CheckSendBufferCacheForRebuild<bound_type, true>(md);

  if (nbound == 0) {
    return TaskStatus::complete;
  }

  bool can_write_combined{true};
  if (pmesh->UseCoalescedComms(bound_type))
    can_write_combined =
        pmesh->pcoalesced_comms->IsAvailableForWrite(md.get(), bound_type);

  if (other_communication_unfinished || !can_write_combined) {
    return TaskStatus::incomplete;
  }

  if (rebuild) {
    if constexpr (bound_type == BoundaryType::gmg_restrict_send ||
                  bound_type == BoundaryType::remesh_send) {
      // Restrict whole blocks into their coarse buffers where the receiver is coarser
      RebuildBufferCache<bound_type, true>(md, nbound, BndInfo::GetSendBndInfo,
                                           ProResInfo::GetInteriorRestrict);
    } else if constexpr (bound_type == BoundaryType::gmg_prolongate_send) {
      RebuildBufferCache<bound_type, true>(md, nbound, BndInfo::GetSendBndInfo,
                                           ProResInfo::GetNull);
    } else {
      RebuildBufferCache<bound_type, true>(md, nbound, BndInfo::GetSendBndInfo,
                                           ProResInfo::GetSend);
    }
  }
  // Restrict
  if (md->NumBlocks() > 0 && do_restriction) {
    auto pmb = md->GetBlockData(0)->GetBlockPointer();
    StateDescriptor *resolved_packages = pmb->resolved_packages.get();
    refinement::Restrict(resolved_packages, cache.prores_cache, pmb->cellbounds,
                         pmb->c_cellbounds);
  }

  // Load buffer data
  auto &bnd_info = cache.bnd_info;
  PARTHENON_DEBUG_REQUIRE(bnd_info.size() == nbound, "Need same size for boundary info");
  const int nteams_per_buffer = GetNteamsPerBoundaryBuffer(pmesh, nbound);
  const int work_chunk_size = pmesh->boundary_buffer_work_chunk_size;
  auto &sending_nonzero_flags = cache.sending_non_zero_flags;
  auto &sending_nonzero_flags_h = cache.sending_non_zero_flags_h;
  if (sending_nonzero_flags.size() != (nbound * nteams_per_buffer)) {
    sending_nonzero_flags =
        ParArray1D<bool>("sending_nonzero_flags", nbound * nteams_per_buffer);
    sending_nonzero_flags_h = Kokkos::create_mirror_view(sending_nonzero_flags);
  }

  Kokkos::parallel_for(
      PARTHENON_AUTO_LABEL,
      Kokkos::TeamPolicy<>(parthenon::DevExecSpace(), nbound * nteams_per_buffer,
                           Kokkos::AUTO),
      KOKKOS_LAMBDA(parthenon::team_mbr_t team_member) {
        const int b = team_member.league_rank() / nteams_per_buffer;
        const int bteam = team_member.league_rank() % nteams_per_buffer;
        const int iflag = team_member.league_rank();

        // The metadata is sent even when the variable is unallocated
        constexpr int nmeta = BufferMetadataSize(bound_type);
        if constexpr (nmeta > 0) {
          if (bteam == 0) {
            Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
              for (int m = 0; m < nmeta; ++m)
                bnd_info(b).buf(m) = bnd_info(b).meta[m];
            });
          }
        }
        if (!bnd_info(b).allocated || bnd_info(b).same_to_same) {
          Kokkos::single(Kokkos::PerTeam(team_member),
                         [&]() { sending_nonzero_flags(iflag) = false; });
          return;
        }
        const Real threshold = bnd_info(b).var.allocation_threshold;
        // Dense variables have a zero threshold, and flux correction and remesh buffers
        // are always sent, so none of these need the check for non-zero values
        const bool check_threshold = (threshold > 0.0) &&
                                     (bound_type != BoundaryType::flxcor_send) &&
                                     (bound_type != BoundaryType::remesh_send);
        bool non_zero[3]{false, false, false};
        int idx_offset = nmeta;
        for (int it = 0; it < bnd_info(b).ntopological_elements; ++it) {
          auto &idxer = bnd_info(b).idxer[it];
          const int iel = static_cast<int>(bnd_info(b).topo_idx[it]) % 3;
          const int Ni = idxer.template EndIdx<5>() - idxer.template StartIdx<5>() + 1;
          const auto idxer_size = idxer.size();
          if (Ni <= 0 || idxer_size == 0) continue;
          const int n_units = static_cast<int>(idxer_size / Ni);
          const SplitFlatIndexRangeAmongTeams split(nteams_per_buffer, work_chunk_size,
                                                    n_units);
          // TODO(LFR): Finish threading index splitting through reductions
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange<>(team_member, split.GetStart(bteam),
                                        split.GetEnd(bteam)),
              [&](const int idx, bool &lnon_zero) {
                const auto [t, u, v, k, j, i] = idxer(idx * Ni);
                Real *var = &bnd_info(b).var(iel, t, u, v, k, j, i);
                Real *buf = &bnd_info(b).buf(idx * Ni + idx_offset);

                Kokkos::parallel_for(Kokkos::ThreadVectorRange<>(team_member, Ni),
                                     [&](int m) { buf[m] = var[m]; });

                bool mnon_zero = !check_threshold;
                if (check_threshold) {
                  Kokkos::parallel_reduce(
                      Kokkos::ThreadVectorRange<>(team_member, Ni),
                      [&](int m, bool &llnon_zero) {
                        llnon_zero = llnon_zero || (std::abs(buf[m]) >= threshold);
                      },
                      Kokkos::LOr<bool, parthenon::DevMemSpace>(mnon_zero));
                }

                lnon_zero = lnon_zero || mnon_zero;
              },
              Kokkos::LOr<bool, parthenon::DevMemSpace>(non_zero[iel]));
          idx_offset += idxer.size();
        }
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          sending_nonzero_flags(iflag) = non_zero[0] || non_zero[1] || non_zero[2];
        });
      });

  // Send buffers
  if (Globals::sparse_config.enabled)
    Kokkos::deep_copy(sending_nonzero_flags_h, sending_nonzero_flags);
  const bool coal_comm = pmesh->UseCoalescedComms(bound_type);
#ifdef MPI_PARALLEL
  if (!coal_comm) Kokkos::fence();
#endif
  for (std::size_t ibuf = 0; ibuf < cache.buf_vec.size(); ++ibuf) {
    auto &buf = *cache.buf_vec[ibuf];
    // Send what was packed, which fills the buffer except for the empty buffers of
    // (local) multigrid messages from a block to itself
    const int packed_size = cache.bnd_info_h(ibuf).size();
    const int send_size = packed_size > 0 ? packed_size : -1;
    if (!Globals::sparse_config.enabled) {
      buf.Send(coal_comm, send_size);
    } else {
      // Reduce flags over all of the teams that contributed to filling a given buffer
      bool sending_nonz{false};
      for (int i = ibuf * nteams_per_buffer; i < (ibuf + 1) * nteams_per_buffer; ++i)
        sending_nonz = sending_nonz || sending_nonzero_flags_h(i);

      if (sending_nonz) {
        buf.Send(coal_comm, send_size);
      } else {
        buf.SendNull(coal_comm);
      }
    }
  }
  if (pmesh->UseCoalescedComms(bound_type))
    pmesh->pcoalesced_comms->PackAndSend(md.get(), bound_type);

  return TaskStatus::complete;
}

template TaskStatus
SendBoundBufsWithRestrictOption<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &,
                                                   bool);
template TaskStatus
SendBoundBufsWithRestrictOption<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &,
                                                     bool);
template TaskStatus
SendBoundBufsWithRestrictOption<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &,
                                                        bool);
template TaskStatus SendBoundBufsWithRestrictOption<BoundaryType::gmg_restrict_send>(
    std::shared_ptr<MeshData<Real>> &, bool);
template TaskStatus SendBoundBufsWithRestrictOption<BoundaryType::gmg_prolongate_send>(
    std::shared_ptr<MeshData<Real>> &, bool);
template TaskStatus SendBoundBufsWithRestrictOption<BoundaryType::flxcor_send>(
    std::shared_ptr<MeshData<Real>> &, bool);
template TaskStatus
SendBoundBufsWithRestrictOption<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &,
                                                        bool);
template TaskStatus SendBoundBufsWithRestrictOption<BoundaryType::remesh_send>(
    std::shared_ptr<MeshData<Real>> &, bool);

template <BoundaryType bound_type>
TaskStatus SendBoundBufsComplete(std::shared_ptr<MeshData<Real>> &md) {
  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, true);
  bool done = std::all_of(cache.buf_vec.begin(), cache.buf_vec.end(),
                          [](auto pbuf) { return pbuf->IsAvailableForWrite(); });
  if (pmesh->UseCoalescedComms(bound_type))
    done = pmesh->pcoalesced_comms->IsAvailableForWrite(md.get(), bound_type) && done;
  return done ? TaskStatus::complete : TaskStatus::incomplete;
}

template TaskStatus
SendBoundBufsComplete<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::gmg_restrict_send>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus SendBoundBufsComplete<BoundaryType::gmg_prolongate_send>(
    std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::flxcor_send>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SendBoundBufsComplete<BoundaryType::remesh_send>(std::shared_ptr<MeshData<Real>> &);

template <BoundaryType bound_type>
TaskStatus StartReceiveBoundBufs(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT
  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);
  if (cache.RequiresReinitialize(pmesh))
    InitializeBufferCache<bound_type>(md, &(pmesh->boundary_comm_map), &cache,
                                      ReceiveKey<sp_cv_t>);
  if (!pmesh->UseCoalescedComms(bound_type)) {
    std::for_each(std::begin(cache.buf_vec), std::end(cache.buf_vec),
                  [](auto pbuf) { pbuf->TryStartReceive(); });
  }

  return TaskStatus::complete;
}

template TaskStatus
StartReceiveBoundBufs<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::gmg_restrict_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus StartReceiveBoundBufs<BoundaryType::gmg_prolongate_recv>(
    std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::flxcor_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
StartReceiveBoundBufs<BoundaryType::remesh_recv>(std::shared_ptr<MeshData<Real>> &);

template <BoundaryType bound_type>
TaskStatus ReceiveBoundBufs(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);
  if (cache.RequiresReinitialize(pmesh))
    InitializeBufferCache<bound_type>(md, &(pmesh->boundary_comm_map), &cache,
                                      ReceiveKey<sp_cv_t>);

  const bool coal_comm = pmesh->UseCoalescedComms(bound_type);
  if (coal_comm) pmesh->pcoalesced_comms->TryReceiveAny(md.get(), bound_type);
  bool all_received = true;
  std::for_each(std::begin(cache.buf_vec), std::end(cache.buf_vec),
                [&all_received, coal_comm](auto pbuf) {
                  all_received = pbuf->TryReceive(coal_comm) && all_received;
                });
  // Some MPI implementations only progress rendezvous sends while the sending rank is
  // inside MPI, so if we leave the exchange with sends in flight the receiving rank
  // can be stalled until we next call MPI. Remesh transfers send from a different
  // MeshData than they receive into, so the remesh driver has to wait on those instead.
  // Running the MPI progress thread (PARTHENON_MPI_PROGRESS_US) may make this wait
  // unnecessary.
  if (coal_comm && all_received && pmesh->coalesced_wait_for_sends &&
      !IsRemeshTransfer(bound_type))
    all_received = pmesh->pcoalesced_comms->IsAvailableForWrite(
        md.get(), GetAssociatedSender(bound_type));

  int ibound = 0;
  if (Globals::sparse_config.enabled && all_received) {
    ForEachBoundary<bound_type>(
        md, [&](auto pmb, sp_mbd_t rc, const nb_t &nb, const sp_cv_t v) {
          const std::size_t ibuf = cache.idx_vec[ibound];
          auto &buf = *cache.buf_vec[ibuf];

          // Allocate variable if it is receiving actual data in any boundary
          // (the state could also be BufferState::received_null, which corresponds to no
          // data)
          if (buf.GetState() == BufferState::received && !v->IsAllocated()) {
            constexpr bool flag_uninitialized = true;
            constexpr bool only_control = true;
            pmb->AllocateSparse(v->label(), only_control, flag_uninitialized);
          }
          ++ibound;
        });
  }
  if (all_received) return TaskStatus::complete;
  return TaskStatus::incomplete;
}

template TaskStatus
ReceiveBoundBufs<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::gmg_restrict_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::gmg_prolongate_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::flxcor_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ReceiveBoundBufs<BoundaryType::remesh_recv>(std::shared_ptr<MeshData<Real>> &);

namespace {
// Set the counters received at the front of the remesh buffers on the new blocks that
// moved from another rank at the same level
void SetRemeshCounters(std::shared_ptr<MeshData<Real>> &md, const int nbound) {
  constexpr auto bound_type = BoundaryType::remesh_recv;
  constexpr int nmeta = BufferMetadataSize(bound_type);
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);
  bool any_moved = false;
  ForEachBoundary<bound_type>(
      md, [&](auto pmb, sp_mbd_t rc, const nb_t &nb, const sp_cv_t v) {
        any_moved = any_moved || nb.loc == pmb->loc;
      });
  if (!any_moved) return;

  // Every remesh receive buffer holds at least the metadata, since a null send still
  // sends it and the receive allocates a metadata-only buffer for it
  for (int b = 0; b < nbound; ++b) {
    PARTHENON_DEBUG_REQUIRE(cache.bnd_info_h(b).buf.size() >= nmeta,
                            "Remesh receive buffer is missing its metadata.");
  }
  auto &bnd_info = cache.bnd_info;
  ParArray2D<Real> meta("remesh counters", nbound, nmeta);
  parthenon::par_for(
      PARTHENON_AUTO_LABEL, 0, nbound - 1, 0, nmeta - 1,
      KOKKOS_LAMBDA(const int b, const int m) { meta(b, m) = bnd_info(b).buf(m); });
  auto meta_h = meta.GetHostMirrorAndCopy();

  int ibound = 0;
  ForEachBoundary<bound_type>(
      md, [&](auto pmb, sp_mbd_t rc, const nb_t &nb, const sp_cv_t v) {
        const std::size_t ibuf = cache.idx_vec[ibound++];
        if (nb.loc != pmb->loc) return;
        if (pmb->pmr) pmb->pmr->DerefinementCount() = static_cast<int>(meta_h(ibuf, 0));
        v->dealloc_count = static_cast<int>(meta_h(ibuf, 1));
      });
}
} // namespace

template <BoundaryType bound_type>
TaskStatus SetBounds(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);

  auto [rebuild, nbound] = CheckReceiveBufferCacheForRebuild<bound_type, false>(md);

  if (nbound == 0) {
    return TaskStatus::complete;
  }

  if (rebuild) {
    constexpr bool set_without_prolongation =
        bound_type == BoundaryType::gmg_restrict_recv ||
        bound_type == BoundaryType::remesh_recv;
    if constexpr (bound_type == BoundaryType::gmg_prolongate_recv) {
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetInteriorProlongate);
    } else if constexpr (set_without_prolongation) {
      // Remesh prolongation onto newly refined blocks happens after all of the remesh
      // data has arrived, so nothing is prolongated when setting
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetNull);
    } else {
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetSet);
    }
  }
  // const Real threshold = Globals::sparse_config.allocation_threshold;
  auto &bnd_info = cache.bnd_info;
  const int nteams_per_buffer = GetNteamsPerBoundaryBuffer(pmesh, nbound);
  const int work_chunk_size = pmesh->boundary_buffer_work_chunk_size;

  Kokkos::parallel_for(
      PARTHENON_AUTO_LABEL,
      Kokkos::TeamPolicy<>(parthenon::DevExecSpace(), nbound * nteams_per_buffer,
                           Kokkos::AUTO),
      KOKKOS_LAMBDA(parthenon::team_mbr_t team_member) {
        const int b = team_member.league_rank() / nteams_per_buffer;
        const int bteam = team_member.league_rank() % nteams_per_buffer;
        if (bnd_info(b).same_to_same) return;
        int idx_offset = BufferMetadataSize(bound_type);
        for (int it = 0; it < bnd_info(b).ntopological_elements; ++it) {
          auto &idxer = bnd_info(b).idxer[it];
          auto &lcoord_trans = bnd_info(b).lcoord_trans;
          auto &var = bnd_info(b).var;
          const auto [tel, ftemp] =
              lcoord_trans.InverseTransform(bnd_info(b).topo_idx[it]);
          Real fac = ftemp; // Can't capture structured bindings
          const int iel = static_cast<int>(tel) % 3;
          const int Ni = idxer.template EndIdx<5>() - idxer.template StartIdx<5>() + 1;
          const bool use_buf = bnd_info(b).buf_allocated;
          if (bnd_info(b).allocated &&
              (use_buf || bound_type != BoundaryType::flxcor_recv)) {
            const auto idxer_size = idxer.size();
            if (Ni <= 0 || idxer_size == 0) continue;
            const int n_units = static_cast<int>(idxer_size / Ni);
            const SplitFlatIndexRangeAmongTeams split(nteams_per_buffer, work_chunk_size,
                                                      n_units);
            const Real default_val = bnd_info(b).var.sparse_default_val;
            // Use simpler loops when the index transformation is trivial and/or every
            // index in the range is active
            const bool identity = lcoord_trans.IsIdentity();
            const bool all_active = idxer.AllActive();
            // Templating on whether or not data comes from the buffer keeps the
            // innermost loops free of branches
            auto unpack = [&](auto use_buf_t) {
              using use_buf_type = decltype(use_buf_t);
              Kokkos::parallel_for(
                  Kokkos::TeamThreadRange<>(team_member, split.GetStart(bteam),
                                            split.GetEnd(bteam)),
                  [&](const int idx) {
                    [[maybe_unused]] const Real *buf = nullptr;
                    if constexpr (use_buf_type::value)
                      buf = &bnd_info(b).buf(idx * Ni + idx_offset);
                    auto val = [&](const int m) {
                      if constexpr (use_buf_type::value) {
                        return fac * buf[m];
                      } else {
                        return default_val;
                      }
                    };
                    const auto [t, u, v, k, j, i] = idxer(idx * Ni);
                    // Have to do this because of some weird issue about structure
                    // bindings being captured
                    const int tt = t;
                    const int uu = u;
                    const int vv = v;
                    const int kk = k;
                    const int jj = j;
                    const int ii = i;
                    if (identity && all_active) {
                      Real *var_ptr = &var(iel, tt, uu, vv, kk, jj, ii);
                      Kokkos::parallel_for(Kokkos::ThreadVectorRange<>(team_member, Ni),
                                           [&](int m) { var_ptr[m] = val(m); });
                    } else if (identity) {
                      Kokkos::parallel_for(
                          Kokkos::ThreadVectorRange<>(team_member, Ni), [&](int m) {
                            if (idxer.IsActive(kk, jj, ii + m))
                              var(iel, tt, uu, vv, kk, jj, ii + m) = val(m);
                          });
                    } else {
                      Kokkos::parallel_for(
                          Kokkos::ThreadVectorRange<>(team_member, Ni), [&](int m) {
                            const auto [il, jl, kl] =
                                lcoord_trans.InverseTransform({ii + m, jj, kk});
                            if (idxer.IsActive(kl, jl, il))
                              var(iel, tt, uu, vv, kl, jl, il) = val(m);
                          });
                    }
                  });
            };
            if (use_buf) {
              unpack(std::true_type());
            } else {
              unpack(std::false_type());
            }
          }
          idx_offset += idxer.size();
        }
      });
#ifdef MPI_PARALLEL
  Kokkos::fence();
#endif
  if constexpr (bound_type == BoundaryType::remesh_recv) SetRemeshCounters(md, nbound);
  std::for_each(std::begin(cache.buf_vec), std::end(cache.buf_vec),
                [](auto pbuf) { pbuf->Stale(); });
  if (nbound > 0 && pmesh->multilevel && md->NumBlocks() > 0) {
    // Restrict
    auto pmb = md->GetBlockData(0)->GetBlockPointer();
    StateDescriptor *resolved_packages = pmb->resolved_packages.get();
    refinement::Restrict(resolved_packages, cache.prores_cache, pmb->cellbounds,
                         pmb->c_cellbounds);
  }
  return TaskStatus::complete;
}

template TaskStatus SetBounds<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus SetBounds<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus SetBounds<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SetBounds<BoundaryType::gmg_restrict_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SetBounds<BoundaryType::gmg_prolongate_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SetBounds<BoundaryType::flxcor_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus SetBounds<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
SetBounds<BoundaryType::remesh_recv>(std::shared_ptr<MeshData<Real>> &);

template <BoundaryType bound_type>
TaskStatus ProlongateBounds(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);

  auto [rebuild, nbound] = CheckReceiveBufferCacheForRebuild<bound_type, false>(md);

  // We should not rebuild the cache here even if it is flagged as such. When using
  // coalesced communication, the state of the buffers associated with this MeshData
  // partition can be updated by TryReceives on other MeshData partitions. As a result,
  // the buffer states and allocation statuses can change between calls to SetBounds and
  // ProlongateBounds. This would trigger a rebuild of the buffer cache when the receive
  // states are unknown (which is a requirement for rebuilding the receive buffer cache).

  if (nbound > 0 && pmesh->multilevel && md->NumBlocks() > 0) {
    auto pmb = md->GetBlockData(0)->GetBlockPointer();
    StateDescriptor *resolved_packages = pmb->resolved_packages.get();

    // Prolongate from coarse buffer
    refinement::ProlongateShared(resolved_packages, cache.prores_cache, pmb->cellbounds,
                                 pmb->c_cellbounds);
    refinement::ProlongateInternal(resolved_packages, cache.prores_cache, pmb->cellbounds,
                                   pmb->c_cellbounds);
  }
  return TaskStatus::complete;
}

template TaskStatus
ProlongateBounds<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateBounds<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateBounds<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateBounds<BoundaryType::gmg_prolongate_recv>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateBounds<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);

template <BoundaryType bound_type>
TaskStatus ProlongateInternalBounds(std::shared_ptr<MeshData<Real>> &md) {
  PARTHENON_INSTRUMENT

  Mesh *pmesh = md->GetMeshPointer();
  auto &cache = md->GetBvarsCache().GetSubCache(bound_type, false);

  auto [rebuild, nbound] = CheckReceiveBufferCacheForRebuild<bound_type, false>(md);

  if (rebuild) {
    if constexpr (bound_type == BoundaryType::gmg_prolongate_recv) {
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetInteriorProlongate);
    } else if constexpr (bound_type == BoundaryType::gmg_restrict_recv) {
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetNull);
    } else {
      RebuildBufferCache<bound_type, false>(md, nbound, BndInfo::GetSetBndInfo,
                                            ProResInfo::GetSet);
    }
  }

  if (nbound > 0 && pmesh->multilevel && md->NumBlocks() > 0) {
    auto pmb = md->GetBlockData(0)->GetBlockPointer();
    StateDescriptor *resolved_packages = pmb->resolved_packages.get();

    // Prolongate from coarse buffer
    refinement::ProlongateInternal(resolved_packages, cache.prores_cache, pmb->cellbounds,
                                   pmb->c_cellbounds);
  }
  return TaskStatus::complete;
}
template TaskStatus
ProlongateInternalBounds<BoundaryType::any>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateInternalBounds<BoundaryType::local>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateInternalBounds<BoundaryType::nonlocal>(std::shared_ptr<MeshData<Real>> &);
template TaskStatus ProlongateInternalBounds<BoundaryType::gmg_prolongate_recv>(
    std::shared_ptr<MeshData<Real>> &);
template TaskStatus
ProlongateInternalBounds<BoundaryType::gmg_same>(std::shared_ptr<MeshData<Real>> &);

bool IsMeshMultilevel(std::shared_ptr<MeshData<Real>> &md) {
  return md->GetMeshPointer()->multilevel;
}

TaskID AddFluxCorrectionTasks(TaskID dependency, TaskList &tl,
                              std::shared_ptr<MeshData<Real>> &md, bool multilevel) {
  if (!multilevel) return dependency;
  tl.AddTask(dependency, TF(SendBoundBufs<BoundaryType::flxcor_send>), md);
  auto receive =
      tl.AddTask(dependency, TF(ReceiveBoundBufs<BoundaryType::flxcor_recv>), md);
  return tl.AddTask(receive, TF(SetBounds<BoundaryType::flxcor_recv>), md);
}
} // namespace parthenon
