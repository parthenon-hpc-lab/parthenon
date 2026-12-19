//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include "config.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <algorithm>
#include <limits>
#include <map>
#include <set>

#include "bvals/comms/calc_indices.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"

namespace parthenon {
namespace {
PhysicalParticleLocator MakeLocator(geometry::PhysicalCoordinatesView px,
                                    const IndexShape &bounds, int ndim) {
  constexpr auto interior = IndexDomain::interior;
  return {px, bounds.GetBoundsI(interior), bounds.GetBoundsJ(interior),
          bounds.GetBoundsK(interior), ndim};
}
} // namespace

void Mesh::RefreshPhysicalParticleNeighbors() {
  if (!packages.AllPackages().count(geometry::physical_coordinates_package) ||
      std::none_of(resolved_packages->AllSwarms().begin(),
                   resolved_packages->AllSwarms().end(), [](const auto &field) {
                     return field.second.IsSet(Metadata::PhysicalParticles);
                   }))
    return;

  // Local neighbors can use their position views directly. Send each block's positions
  // once to each neighboring rank, even when several remote blocks use that geometry.
  std::unordered_map<int, PhysicalParticleLocator> locators;
#ifdef MPI_PARALLEL
  struct Peer {
    std::set<int> send_gids;
    std::map<int, const NeighborBlock *> recv_blocks;
    std::vector<Real> send, recv;
  };
  std::map<int, Peer> peers;
#endif
  for (auto &block : block_list) {
    for (int f = 0; f < 2 * ndim; ++f) {
      if (block->boundary_flag[f] == BoundaryFlag::user)
        geometry::FillPhysicalCoordinateBoundary(*block, static_cast<BoundaryFace>(f),
                                                 false);
    }
    block->exec_space.fence("Finish extending the physical swarm boundary");
    auto px = geometry::GetPhysicalCoordinates(*block);
    locators.emplace(block->gid, MakeLocator(px, block->cellbounds, ndim));
#ifdef MPI_PARALLEL
    for (const auto &neighbor : block->GetNeighbors()) {
      if (neighbor.rank == Globals::my_rank) continue;
      auto &peer = peers[neighbor.rank];
      peer.send_gids.insert(block->gid);
      peer.recv_blocks.emplace(neighbor.gid, &neighbor);
    }
#endif
  }

#ifdef MPI_PARALLEL
  if (!peers.empty()) {
    const auto p = locators.begin()->second.positions.nodes;
    const auto count = p.size();
    const auto comm = GetMPIComm(geometry::physical_coordinates_field);
    std::vector<MPI_Request> requests;
    requests.reserve(2 * peers.size());
    for (auto &[rank, peer] : peers) {
      const auto nsend = count * peer.send_gids.size();
      const auto nrecv = count * peer.recv_blocks.size();
      PARTHENON_REQUIRE(nsend <= std::numeric_limits<int>::max() &&
                            nrecv <= std::numeric_limits<int>::max(),
                        "Physical particle geometry message exceeds the MPI count limit");
      peer.recv.resize(nrecv);
      requests.emplace_back();
      PARTHENON_MPI_CHECK(MPI_Irecv(peer.recv.data(), nrecv, MPI_PARTHENON_REAL, rank, 0,
                                    comm, &requests.back()));
      peer.send.resize(nsend);
      auto out = peer.send.begin();
      for (int gid : peer.send_gids) {
        const auto host = locators.at(gid).positions.nodes.GetHostMirrorAndCopy();
        out = std::copy_n(host.data(), count, out);
      }
      requests.emplace_back();
      PARTHENON_MPI_CHECK(MPI_Isend(peer.send.data(), nsend, MPI_PARTHENON_REAL, rank, 0,
                                    comm, &requests.back()));
    }
    PARTHENON_MPI_CHECK(
        MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE));
    for (const auto &[rank, peer] : peers) {
      auto in = peer.recv.begin();
      for (const auto &[gid, neighbor] : peer.recv_blocks) {
        const auto bounds = CalcIndexShapes(neighbor->block_size)[0];
        constexpr auto interior = IndexDomain::interior;
        const auto ni = bounds.GetBoundsI(IndexDomain::entire, TE::NN).e + 1;
        const auto nj = bounds.GetBoundsJ(IndexDomain::entire, TE::NN).e + 1;
        const auto nk = bounds.GetBoundsK(IndexDomain::entire, TE::NN).e + 1;
        ParArrayND<Real, VariableState> nodes("Remote particle mesh vertices", 3, nk, nj,
                                              ni);
        PARTHENON_REQUIRE(nodes.size() == count,
                          "Incompatible physical particle block shapes");
        auto host = nodes.GetHostMirror();
        std::copy_n(in, count, host.data());
        in += count;
        nodes.DeepCopy(host);
        geometry::PhysicalCoordinatesView px{
            nodes,
            locators.begin()->second.positions.handedness,
            {bounds.GetBoundsI(interior).s, bounds.GetBoundsJ(interior).s,
             bounds.GetBoundsK(interior).s},
            neighbor->loc.level() > GetRootLevel()};
        locators.emplace(gid, MakeLocator(px, bounds, ndim));
      }
    }
  }
#endif

  for (auto &block : block_list) {
    const auto &neighbors = block->GetNeighbors();
    auto &views = block->physical_particle_neighbors;
    auto &host = block->physical_particle_neighbors_host;
    if (neighbors.empty()) {
      views = {};
      host = {};
      continue;
    }
    views = ParArray1DRaw<PhysicalParticleNeighbor>(
        ViewOfViewAlloc("Particle neighbor geometry"), neighbors.size());
    host = create_view_of_view_mirror(views);
    for (int n = 0; n < neighbors.size(); ++n)
      host(n) = {locators.at(neighbors[n].gid),
                 geometry::GetPhysicalPeriodicImage(*block, neighbors[n])};
    Kokkos::deep_copy(views, host);
  }
}

} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
