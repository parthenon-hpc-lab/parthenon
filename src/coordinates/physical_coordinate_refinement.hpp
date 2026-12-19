//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_
#define COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_

#include "config.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include "prolong_restrict/pr_ops.hpp"

namespace parthenon::geometry::detail {

template <bool Restrict>
struct CopyCoincidentVertex {
  static constexpr bool OperationRequired(TopologicalElement fine,
                                          TopologicalElement coarse) {
    return fine == TE::NN && coarse == TE::NN;
  }

  template <int Dim, TopologicalElement Fine, TopologicalElement Coarse>
  KOKKOS_INLINE_FUNCTION static void
  Do(int l, int m, int n, int k, int j, int i, const IndexRange &ckb,
     const IndexRange &cjb, const IndexRange &cib, const IndexRange &kb,
     const IndexRange &jb, const IndexRange &ib, const Coordinates_t &,
     const Coordinates_t &, const ParArrayND<Real, VariableState> *coarse,
     const ParArrayND<Real, VariableState> *fine) {
    const int fi = (i - cib.s) * 2 + ib.s;
    const int fj = Dim >= 2 ? (j - cjb.s) * 2 + jb.s : jb.s;
    const int fk = Dim == 3 ? (k - ckb.s) * 2 + kb.s : kb.s;
    if constexpr (Restrict) {
      (*coarse)(l, m, n, k, j, i) = (*fine)(l, m, n, fk, fj, fi);
    } else {
      (*fine)(l, m, n, fk, fj, fi) = (*coarse)(l, m, n, k, j, i);
    }
  }
};

struct ProlongatePhysicalVertex {
  static constexpr bool OperationRequired(TopologicalElement fine,
                                          TopologicalElement coarse) {
    return fine == TE::NN && IsSubmanifold(fine, coarse);
  }

  template <int Dim, TopologicalElement Fine, TopologicalElement Coarse>
  KOKKOS_INLINE_FUNCTION static void
  Do(int l, int m, int n, int k, int j, int i, const IndexRange &ckb,
     const IndexRange &cjb, const IndexRange &cib, const IndexRange &kb,
     const IndexRange &jb, const IndexRange &ib, const Coordinates_t &,
     const Coordinates_t &, const ParArrayND<Real, VariableState> *coarse,
     const ParArrayND<Real, VariableState> *fine) {
    constexpr int dx = !TopologicalOffsetI(Coarse);
    constexpr int dy = Dim >= 2 && !TopologicalOffsetJ(Coarse);
    constexpr int dz = Dim == 3 && !TopologicalOffsetK(Coarse);
    constexpr int varying = dx + 2 * dy + 4 * dz;
    if constexpr (varying != 0) {
      const int fi = (i - cib.s) * 2 + ib.s;
      const int fj = Dim >= 2 ? (j - cjb.s) * 2 + jb.s : jb.s;
      const int fk = Dim == 3 ? (k - ckb.s) * 2 + kb.s : kb.s;
      auto vertex = [&](int bit) {
        return (*fine)(l, m, n, fk + 2 * ((bit >> 2) & 1), fj + 2 * ((bit >> 1) & 1),
                       fi + 2 * (bit & 1));
      };
      const int parent_corner = coarse->coordinate_parent_corner;
      if (parent_corner >= 0) {
        // Previously refined cells inherit fan centers on their diagonals. For
        // a face, use just the tangential bits so both cells select the same diagonal.
        const int local =
            ((i - cib.s) & 1) | (((j - cjb.s) & 1) << 1) | (((k - ckb.s) & 1) << 2);
        const int first = (parent_corner ^ local) & varying;
        const int second = first ^ varying;
        const Real lo = vertex(Kokkos::min(first, second));
        const Real hi = vertex(Kokkos::max(first, second));
        (*fine)(l, m, n, fk + dz, fj + dy, fi + dx) = lo + Real{0.5} * (hi - lo);
        return;
      }
      const Real origin = vertex(0);
      Real offset = 0;
      // Use the same vertex order as CornerCell. The coincident vertices on
      // the fine buffer have already been injected or synchronized.
      for (int b = varying; b != 0; b = (b - 1) & varying) {
        offset += vertex(b) - origin;
      }
      constexpr int count = (1 + dx) * (1 + dy) * (1 + dz);
      (*fine)(l, m, n, fk + dz, fj + dy, fi + dx) = origin + offset / count;
    }
  }
};

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_
