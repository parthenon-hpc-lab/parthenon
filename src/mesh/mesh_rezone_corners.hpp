//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef MESH_MESH_REZONE_CORNERS_HPP_
#define MESH_MESH_REZONE_CORNERS_HPP_

#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include "mesh/domain.hpp"

namespace parthenon::geometry::detail {

// Fine cells at offsets 0 and 1 inside a base cell are assigned to its lower and
// upper vertices, respectively. Keep the original ghost offsets for each layout.
struct CornerIndex {
  using Indices = Kokkos::Array<int, 3>; // k, j, i
  Indices base_start, fine_start, fine_end, scale;
  int corner_count = 1;

  CornerIndex() = default;
  CornerIndex(const IndexShape &base, const IndexShape &fine) {
    constexpr auto interior = IndexDomain::interior;
    base_start = {base.GetBoundsK(interior).s, base.GetBoundsJ(interior).s,
                  base.GetBoundsI(interior).s};
    fine_start = {fine.GetBoundsK(interior).s, fine.GetBoundsJ(interior).s,
                  fine.GetBoundsI(interior).s};
    fine_end = {fine.GetBoundsK(interior).e, fine.GetBoundsJ(interior).e,
                fine.GetBoundsI(interior).e};
    for (int d = 0; d < 3; ++d) {
      scale[d] = fine_end[d] > fine_start[d] ? 2 : 1;
      corner_count *= scale[d];
    }
  }

  KOKKOS_INLINE_FUNCTION Indices Parent(const Indices &corner) const {
    Indices base;
    for (int d = 0; d < 3; ++d)
      base[d] = base_start[d] + ParentOffset(d, corner[d], false);
    return base;
  }

  KOKKOS_INLINE_FUNCTION Indices Node(const Indices &corner) const {
    Indices node;
    for (int d = 0; d < 3; ++d)
      node[d] = base_start[d] + ParentOffset(d, corner[d], true);
    return node;
  }

  KOKKOS_INLINE_FUNCTION int ChildBits(const Indices &corner) const {
    int bits = 0;
    for (int d = 0; d < 3; ++d)
      if (scale[d] == 2) bits |= ((corner[d] - fine_start[d]) & 1) << (2 - d);
    return bits;
  }

  template <typename Visit>
  KOKKOS_INLINE_FUNCTION void ForEachCorner(const Indices &base, bool nodal,
                                            const Visit &visit) const {
    Indices first;
    for (int d = 0; d < 3; ++d)
      first[d] =
          fine_start[d] + scale[d] * (base[d] - base_start[d]) - (nodal && scale[d] == 2);
    for (int bits = 0; bits < corner_count; ++bits) {
      const Indices corner{first[0] + (bits >> 2), first[1] + ((bits >> 1) & 1),
                           first[2] + (bits & 1)};
      bool inside = true;
      for (int d = 0; d < 3; ++d)
        inside &= fine_start[d] <= corner[d] && corner[d] <= fine_end[d];
      if (inside) visit(corner[0], corner[1], corner[2]);
    }
  }

  template <typename Sample>
  KOKKOS_INLINE_FUNCTION Real Sum(const Indices &base, bool nodal,
                                  const Sample &sample) const {
    Real total = 0;
    ForEachCorner(base, nodal, [&](int k, int j, int i) { total += sample(k, j, i); });
    return total;
  }

 private:
  KOKKOS_INLINE_FUNCTION int ParentOffset(int axis, int fine, bool nodal) const {
    if (scale[axis] == 1) return 0;
    const int offset = fine - fine_start[axis] + nodal;
    return (offset - (offset & 1)) / 2;
  }
};

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // MESH_MESH_REZONE_CORNERS_HPP_
