//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "mesh/mesh_rezone_exchange.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <array>
#include <limits>
#include <map>
#include <tuple>

#include "bvals/comms/calc_indices.hpp"
#include "coordinates/physical_coordinate_refinement.hpp"
#include "mesh/mesh.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry::detail {
namespace {
using DeviceBuffer = ParArray1DRaw<Real>;
using HostBuffer = Kokkos::View<Real *, LayoutWrapper, Kokkos::HostSpace>;

struct HaloField {
  const FieldArray &array;
  TopologicalElement element;
  CellLevel level;

  int GetDim(int d) const { return array.GetDim(d); }
  bool IsSet(MetadataFlag flag) const {
    return (flag == Metadata::CommunicateOne && element == TopologicalElement::CC) ||
           (flag == Metadata::Fine && level == CellLevel::fine);
  }
};

struct SharedNodeIndex {
  SpatiallyMaskedIndexer6D packed;
  Kokkos::Array<int, 3> start{};
  int stride = 1;

  KOKKOS_INLINE_FUNCTION int Map(int axis, int index) const {
    return start[axis] + stride * (index - start[axis]);
  }
};

NodeBounds SharedBounds(const MeshBlock &block, const NeighborBlock &nb) {
  constexpr auto interior = IndexDomain::interior;
  constexpr auto node = TopologicalElement::NN;
  const auto &shape = block.cellbounds;
  NodeBounds bounds{shape.GetBoundsI(interior, node), shape.GetBoundsJ(interior, node),
                    shape.GetBoundsK(interior, node)};
  const auto level = block.loc.level();
  const auto offsets = static_cast<std::array<int, 3>>(nb.offsets);
  for (int axis = 0; axis < 3; ++axis) {
    auto &[lo, hi] = bounds[axis];
    if (offsets[axis] < 0) {
      hi = lo;
    } else if (offsets[axis] > 0) {
      lo = hi;
    } else if (nb.loc.level() > level) {
      const int middle = lo + (hi - lo) / 2;
      if (nb.origin_loc.l(axis) & 1) {
        lo = middle;
      } else {
        hi = middle;
      }
    }
  }
  return bounds;
}

SharedNodeIndex GetSharedNodeIndex(const MeshBlock &block, const NeighborBlock &nb,
                                   const FieldArray &array) {
  auto bounds = SharedBounds(block, nb);
  SharedNodeIndex shared;
  shared.stride = nb.loc.level() < block.loc.level() ? 2 : 1;
  for (int axis = 0; axis < 3; ++axis) {
    auto &[lo, hi] = bounds[axis];
    shared.start[axis] = lo;
    // Compact the fine nodal face to only vertices coincident with the coarse nodes.
    hi = lo + (hi - lo) / shared.stride;
  }
  shared.packed = SpatiallyMaskedIndexer6D(
      block_ownership_t(true), {0, array.GetDim(6) - 1}, {0, array.GetDim(5) - 1},
      {0, array.GetDim(4) - 1}, bounds[2], bounds[1], bounds[0]);
  return shared;
}

struct HaloBuffer {
  SpatiallyMaskedIndexer6D receive;
  SharedNodeIndex shared;
  DeviceBuffer send;
  DeviceBuffer incoming;
#ifdef MPI_PARALLEL
  HostBuffer host_send;
  HostBuffer host_receive;
#endif
};

bool SharesInterface(const MeshBlock &block, const NeighborBlock &neighbor,
                     bool include_periodic) {
  const auto offsets = static_cast<std::array<int, 3>>(neighbor.offsets);
  for (int axis = 0; axis < 3; ++axis) {
    if (offsets[axis] == 0) continue;
    const auto flag = block.boundary_flag[2 * axis + (offsets[axis] > 0)];
    if (flag != BoundaryFlag::block &&
        !(include_periodic && flag == BoundaryFlag::periodic))
      return false;
  }
  return !neighbor.offsets.IsCell();
}

} // namespace

RezoneExchange::RezoneExchange(Mesh &mesh, Interfaces interfaces)
    : mesh_(mesh), interfaces_(interfaces), faces_(mesh.block_list.size()),
      movable_faces_(mesh.block_list.size()), fixed_nodes_(mesh.block_list.size()) {
  const bool nodes_only = interfaces == Interfaces::shared_nodes;
  std::map<std::tuple<int, int, int>, int> local_link;
  bool compatible = true;
  for (int b = 0; b < mesh.block_list.size(); ++b) {
    const auto &block = *mesh.block_list[b];
    for (const auto &neighbor : block.GetNeighbors()) {
      if (!SharesInterface(block, neighbor, nodes_only)) continue;
      const bool same = NeighborIsSame(BlockInfo(&block), neighbor);
      for (int axis = 0; axis < 3; ++axis) {
        compatible &= neighbor.lcoord_trans.dir_connection[axis] == axis &&
                      !neighbor.lcoord_trans.dir_flip[axis];
      }
      if (neighbor.offsets.IsFace()) {
        movable_faces_[b][neighbor.offsets.Face()] = true;
        if (same) faces_[b][neighbor.offsets.Face()] = true;
      }
      if (!same && !nodes_only) {
        const int stride = neighbor.loc.level() < block.loc.level() ? 2 : 1;
        fixed_nodes_[b].push_back({SharedBounds(block, neighbor), stride});
      }
      local_link.emplace(
          std::make_tuple(block.gid, neighbor.gid, neighbor.offsets.GetIdx()),
          links_.size());
      links_.push_back({b, &neighbor, same});
      tags_.AddNeighbor(&block, neighbor);
    }
  }
  PARTHENON_REQUIRE_THROWS(AllRanksAccept(compatible),
                           "Physical remapping requires aligned block interfaces");
  for (auto &link : links_) {
    const auto &neighbor = *link.neighbor;
    if (neighbor.rank == Globals::my_rank)
      link.reverse = local_link.at({neighbor.gid, mesh_.block_list[link.block]->gid,
                                    neighbor.offsets.GetReverseIdx()});
  }
  tags_.ResolveMap();
}

bool RezoneExchange::AllRanksAccept(bool accepted) const {
#ifdef MPI_PARALLEL
  int global = 0;
  const int local = accepted;
  PARTHENON_MPI_CHECK(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                                    mesh_.GetMPIComm(physical_coordinates_field)));
  return global != 0;
#else
  return accepted;
#endif
}

void RezoneExchange::Exchange(const std::vector<FieldArray> &arrays,
                              TopologicalElement element, CellLevel level) {
  PARTHENON_REQUIRE(interfaces_ == Interfaces::swept_faces,
                    "Ghost exchange requires same-level rezone interfaces");
  Transfer(arrays, element, level, TransferOp::copy);
}

void RezoneExchange::SumSharedNodes(const std::vector<FieldArray> &arrays) {
  Transfer(arrays, TopologicalElement::NN, CellLevel::same, TransferOp::sum);
}

bool RezoneExchange::ValidAMRInterfaces(const std::vector<FieldArray> &positions) {
  if (!AllRanksAccept(Transfer(positions, TopologicalElement::NN, CellLevel::same,
                               TransferOp::compare)))
    return false;
  bool valid = true;
  constexpr auto interior = IndexDomain::interior;
  for (const auto &link : links_) {
    const auto &block = *mesh_.block_list[link.block];
    const auto &neighbor = *link.neighbor;
    if (neighbor.loc.level() >= block.loc.level()) continue;
    const auto [ib, jb, kb] = SharedBounds(block, neighbor);
    const auto &shape = block.cellbounds;
    const int i0 = shape.GetBoundsI(interior).s;
    const int j0 = shape.GetBoundsJ(interior).s;
    const int k0 = shape.GetBoundsK(interior).s;
    int inherited = -1;
    if (neighbor.loc.level() > mesh_.GetRootLevel()) {
      inherited = 0;
      for (int axis = 0; axis < mesh_.ndim; ++axis) {
        const auto dir = static_cast<CoordinateDirection>(X1DIR + axis);
        const int block_half = (block.loc.l(axis) & 1) * (block.block_size.nx(dir) / 2);
        inherited |= (block_half & 1) << axis;
      }
    }
    const auto px = positions[link.block];
    int invalid = 0;
    Kokkos::parallel_reduce(
        "Check hanging vertices on coarse/fine rezone interfaces",
        Kokkos::MDRangePolicy<DevExecSpace, Kokkos::Rank<3>>(
            {kb.s, jb.s, ib.s}, {kb.e + 1, jb.e + 1, ib.e + 1}),
        KOKKOS_LAMBDA(int k, int j, int i, int &count) {
          const int di = (i - i0) & 1, dj = (j - j0) & 1, dk = (k - k0) & 1;
          const int varying = di + 2 * dj + 4 * dk;
          if (varying == 0) return;
          const int parity = (((i - i0) / 2) & 1) | ((((j - j0) / 2) & 1) << 1) |
                             ((((k - k0) / 2) & 1) << 2);
          auto vertex = [&](int bits) {
            const int x = i - di + 2 * (bits & 1);
            const int y = j - dj + 2 * ((bits >> 1) & 1);
            const int z = k - dk + 2 * (bits >> 2);
            return Point{px(0, z, y, x), px(1, z, y, x), px(2, z, y, x)};
          };
          const auto expected = SubdivisionVertex(vertex, varying, inherited, parity);
          const Point actual{px(0, k, j, i), px(1, k, j, i), px(2, k, j, i)};
          Real scale = Norm(vertex(0));
          for (int bits = varying; bits != 0; bits = (bits - 1) & varying)
            scale = Kokkos::max(scale, Norm(vertex(bits)));
          const Real tolerance = 64 * std::numeric_limits<Real>::epsilon() * scale;
          if (!(Norm(expected - actual) <= tolerance ||
                SamePlanarSurface(vertex, varying, actual, tolerance)))
            ++count;
        },
        invalid);
    valid &= invalid == 0;
  }
  return AllRanksAccept(valid);
}

bool RezoneExchange::Transfer(const std::vector<FieldArray> &arrays,
                              TopologicalElement element, CellLevel level,
                              TransferOp op) {
  if (links_.empty()) return true;
  const bool sum = op == TransferOp::sum;
  const bool compare = op == TransferOp::compare;
  const bool shared_nodes = sum || compare;
  const bool donors = element == TopologicalElement::CC;
  std::vector<HaloBuffer> buffers(links_.size());
  for (int n = 0; n < links_.size(); ++n) {
    const auto &link = links_[n];
    const auto &neighbor = *link.neighbor;
    if (compare && link.same_level) continue;
    if (!shared_nodes && (!link.same_level || (donors && !neighbor.offsets.IsFace())))
      continue;
    const auto &block = *mesh_.block_list[link.block];
    const auto data = arrays[link.block];
    auto &buffer = buffers[n];
    SpatiallyMaskedIndexer6D send;
    if (shared_nodes) {
      buffer.shared = GetSharedNodeIndex(block, neighbor, data);
      send = buffer.receive = buffer.shared.packed;
    } else {
      const HaloField field{data, element, level};
      send = CalcIndices(neighbor, BlockInfo(&block), &field, element,
                         IndexRangeType::BoundaryInteriorSend, false);
      buffer.receive = CalcIndices(neighbor, BlockInfo(&block), &field, element,
                                   IndexRangeType::BoundaryExteriorRecv, false);
    }
    buffer.send = DeviceBuffer("rezone halo send", send.size());
    const auto values = buffer.send;
    const auto shared = buffer.shared;
    Kokkos::parallel_for(
        "Pack rezone halo", Kokkos::RangePolicy<DevExecSpace>(0, send.size()),
        KOKKOS_LAMBDA(int q) {
          const auto [l, m, c, k, j, i] = send(q);
          if (shared_nodes) {
            values(q) =
                data(l, m, c, shared.Map(2, k), shared.Map(1, j), shared.Map(0, i));
          } else {
            values(q) = data(l, m, c, k, j, i);
          }
        });
  }

#ifdef MPI_PARALLEL
  const auto comm = mesh_.GetMPIComm(physical_coordinates_field);
  std::vector<MPI_Request> requests;
  requests.reserve(2 * links_.size());
  for (int n = 0; n < links_.size(); ++n) {
    const auto &link = links_[n];
    auto &buffer = buffers[n];
    if (link.reverse >= 0 || !buffer.send.is_allocated()) continue;
    const auto &neighbor = *link.neighbor;
    const int tag = tags_.GetTag(mesh_.block_list[link.block].get(), neighbor);
    buffer.host_receive = HostBuffer("rezone host receive", buffer.receive.size());
    requests.emplace_back();
    PARTHENON_MPI_CHECK(MPI_Irecv(buffer.host_receive.data(), buffer.receive.size(),
                                  MPI_PARTHENON_REAL, neighbor.rank, tag, comm,
                                  &requests.back()));
    buffer.host_send =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), buffer.send);
    requests.emplace_back();
    PARTHENON_MPI_CHECK(MPI_Isend(buffer.host_send.data(), buffer.host_send.size(),
                                  MPI_PARTHENON_REAL, neighbor.rank, tag, comm,
                                  &requests.back()));
  }
  if (!requests.empty()) {
    PARTHENON_MPI_CHECK(
        MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE));
  }
#endif

  bool agree = true;
  for (int n = 0; n < links_.size(); ++n) {
    const auto &link = links_[n];
    auto &buffer = buffers[n];
    if (!buffer.send.is_allocated()) continue;
    if (link.reverse >= 0) {
      buffer.incoming = buffers[link.reverse].send;
    } else {
#ifdef MPI_PARALLEL
      buffer.incoming =
          Kokkos::create_mirror_view_and_copy(DevMemSpace(), buffer.host_receive);
#endif
    }
    const auto incoming = buffer.incoming;
    const auto data = arrays[link.block];
    const auto receive = buffer.receive;
    const auto shared = buffer.shared;
    if (compare) {
      const auto &bounds = mesh_.block_list[link.block]->cellbounds;
      constexpr auto interior = IndexDomain::interior;
      const auto ib = bounds.GetBoundsI(interior, TE::NN);
      const auto jb = bounds.GetBoundsJ(interior, TE::NN);
      const auto kb = bounds.GetBoundsK(interior, TE::NN);
      int inconsistent = 0;
      Kokkos::parallel_reduce(
          "Compare coarse/fine interface positions",
          Kokkos::RangePolicy<DevExecSpace>(0, receive.size()),
          KOKKOS_LAMBDA(int q, int &count) {
            const auto [l, m, c, k, j, i] = receive(q);
            const auto x = shared.Map(0, i);
            const auto y = shared.Map(1, j);
            const auto z = shared.Map(2, k);
            const Real a = data(l, m, c, z, y, x);
            const Real b = incoming(q);
            Real scale = 0;
            for (int d = 0; d < 3; ++d) {
              scale = Kokkos::max(scale, Kokkos::abs(data(d, z, y, x)));
              scale = Kokkos::max(scale, Kokkos::abs(data(d, kb.e, jb.e, ib.e) -
                                                     data(d, kb.s, jb.s, ib.s)));
            }
            constexpr Real eps = 64 * std::numeric_limits<Real>::epsilon();
            if (!(Kokkos::abs(a - b) <= eps * scale)) ++count;
          },
          inconsistent);
      agree &= inconsistent == 0;
      continue;
    }
    Kokkos::parallel_for(
        "Unpack rezone halo", Kokkos::RangePolicy<DevExecSpace>(0, receive.size()),
        KOKKOS_LAMBDA(int q) {
          const auto [l, m, c, k, j, i] = receive(q);
          // Every neighbor supplies its local contribution once in a sum. The buffers
          // hold the values packed before any receiving block has accumulated them.
          if (sum) {
            Kokkos::atomic_add(
                &data(l, m, c, shared.Map(2, k), shared.Map(1, j), shared.Map(0, i)),
                incoming(q));
          } else if (receive.IsActive(k, j, i)) {
            data(l, m, c, k, j, i) = incoming(q);
          }
        });
  }
  Kokkos::fence("Finish exchanging rezone halos");
  return agree;
}

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
