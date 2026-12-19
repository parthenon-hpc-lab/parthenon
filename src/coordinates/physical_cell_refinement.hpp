//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_PHYSICAL_CELL_REFINEMENT_HPP_
#define COORDINATES_PHYSICAL_CELL_REFINEMENT_HPP_

#include "bvals/comms/bnd_info.hpp"
#include "coordinates/simplex_geometry.hpp"

namespace parthenon::geometry::detail {

template <bool Restrict, bool FineGrid = false>
struct TransferPhysicalCell {
  static constexpr bool uses_region = true;
  static constexpr bool OperationRequired(TopologicalElement fine,
                                          TopologicalElement coarse) {
    return fine == TE::CC && coarse == TE::CC;
  }

  template <int Dim, TopologicalElement Fine, TopologicalElement Coarse>
  KOKKOS_INLINE_FUNCTION static void
  Do(int l, int m, int n, int k, int j, int i, const IndexRange &ckb,
     const IndexRange &cjb, const IndexRange &cib, const IndexRange &kb,
     const IndexRange &jb, const IndexRange &ib, const ProResInfo &info) {
    const int fi = (i - cib.s) * 2 + ib.s;
    const int fj = Dim >= 2 ? (j - cjb.s) * 2 + jb.s : jb.s;
    const int fk = Dim == 3 ? (k - ckb.s) * 2 + kb.s : kb.s;
    constexpr int count = 1 << Dim;
    const auto &fine = info.fine;
    const auto &coarse = info.coarse;
    if constexpr (Restrict) {
      Real sum = 0, weight = 0;
      const bool use_mass = info.mass_density.IsAllocated();
      for (int c = 0; c < count; ++c) {
        const int x = fi + (c & 1);
        const int y = fj + ((c >> 1) & 1);
        const int z = fk + (c >> 2);
        Real w = 1;
        if (!info.extensive) {
          w = info.physical_coords.template Cell<Dim>(z, y, x).measure;
          if (use_mass) w *= info.mass_density(z, y, x);
        }
        sum += fine(l, m, n, z, y, x) * w;
        weight += w;
      }
      coarse(l, m, n, k, j, i) = info.extensive ? sum : weight > 0 ? sum / weight : 0;
    } else {
      const Real value = coarse(l, m, n, k, j, i);
      Real measures[count];
      Real total = 0;
      if (info.extensive) {
        CellVertices<Dim> parent;
        int inherited_corner;
        if constexpr (FineGrid) {
          // A parent Fine cell coincides with one newly refined base cell. Its
          // already-prolongated vertices describe the donor for the next split.
          parent = LoadCell<Dim>(info.physical_coords, k, j, i);
          inherited_corner = info.physical_coords.template InheritedCorner<Dim>(k, j, i);
        } else {
          // The coarse position buffer is ready even for halos whose fine hanging
          // vertices are filled after shared field prolongation.
          const auto &positions = info.coarse_positions;
          parent = LoadCell<Dim>(
              [&](int z, int y, int x) {
                return Point{positions(0, z, y, x), positions(1, z, y, x),
                             positions(2, z, y, x)};
              },
              k, j, i);
          const int parity =
              ((i - cib.s) & 1) | (((j - cjb.s) & 1) << 1) | (((k - ckb.s) & 1) << 2);
          const int origin = positions.coordinate_parent_corner;
          inherited_corner = origin < 0 ? -1 : origin ^ parity;
        }
        for (int c = 0; c < count; ++c) {
          const auto child = CornerCell(parent, c, inherited_corner);
          measures[c] =
              MeasureRefinedCell(child, c, info.physical_coords.handedness).measure;
          total += measures[c];
        }
      }
      for (int c = 0; c < count; ++c) {
        Real child_value = value;
        if (info.extensive)
          child_value *= total > 0 ? measures[c] / total : Real{1} / count;
        fine(l, m, n, fk + (c >> 2), fj + ((c >> 1) & 1), fi + (c & 1)) = child_value;
      }
    }
  }
};

struct RestrictPhysicalFlux {
  static constexpr bool OperationRequired(TopologicalElement fine,
                                          TopologicalElement coarse) {
    return fine == coarse && (fine == TE::F1 || fine == TE::F2 || fine == TE::F3);
  }

  template <int Dim, TopologicalElement Fine, TopologicalElement Coarse>
  KOKKOS_INLINE_FUNCTION static void
  Do(int l, int m, int n, int k, int j, int i, const IndexRange &ckb,
     const IndexRange &cjb, const IndexRange &cib, const IndexRange &kb,
     const IndexRange &jb, const IndexRange &ib, const ProResInfo &info) {
    constexpr int axis = static_cast<int>(Fine) % 3;
    if constexpr (axis < Dim) {
      constexpr auto dir = static_cast<CoordinateDirection>(X1DIR + axis);
      constexpr int ni = axis != 0 ? 2 : 1;
      constexpr int nj = Dim >= 2 && axis != 1 ? 2 : 1;
      constexpr int nk = Dim == 3 && axis != 2 ? 2 : 1;
      const int fi = (i - cib.s) * 2 + ib.s;
      const int fj = Dim >= 2 ? (j - cjb.s) * 2 + jb.s : jb.s;
      const int fk = Dim == 3 ? (k - ckb.s) * 2 + kb.s : kb.s;
      const bool upper = axis == 0   ? fi == ib.e + 1
                         : axis == 1 ? fj == jb.e + 1
                                     : fk == kb.e + 1;
      Real area = 0, integral = 0;
      for (int z = fk; z < fk + nk; ++z)
        for (int y = fj; y < fj + nj; ++y)
          for (int x = fi; x < fi + ni; ++x) {
            const Real w = info.physical_coords
                               .template Face<Dim>(dir, upper, z - (upper && axis == 2),
                                                   y - (upper && axis == 1),
                                                   x - (upper && axis == 0))
                               .measure;
            area += w;
            integral += w * info.fine(axis, l, m, n, z, y, x);
          }
      info.coarse(axis, l, m, n, k, j, i) = area > 0 ? integral / area : 0;
    }
  }

  static constexpr bool uses_region = true;
};

} // namespace parthenon::geometry::detail

#endif // COORDINATES_PHYSICAL_CELL_REFINEMENT_HPP_
