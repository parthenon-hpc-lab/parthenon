//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_
#define COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_

#include "config.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include "coordinates/simplex_geometry.hpp"
#include "prolong_restrict/pr_ops.hpp"

namespace parthenon::geometry::detail {

// A hanging vertex can move tangentially without changing a parent segment or
// planar fan. For a warped face, keep the inherited fan center to preserve its
// triangles and the volume they enclose.
template <typename Vertex>
KOKKOS_INLINE_FUNCTION bool SamePlanarSurface(const Vertex &vertex, int varying,
                                              const Point &p, Real tolerance) {
  const auto a = vertex(0);
  const auto ap = p - a;
  const int first = varying & -varying;
  const auto b = vertex(first);
  if (first == varying) {
    const auto ab = b - a;
    const Real length = Norm(ab);
    if (!(length > 0)) return false;
    const auto tangent = (Real{1} / length) * ab;
    const Real along = Dot(ap, tangent);
    return along >= -tolerance && along <= length + tolerance &&
           Norm(ap - along * tangent) <= tolerance;
  }

  const auto c = vertex(varying);
  const auto d = vertex(varying ^ first);
  const auto normal = Cross(b - a, d - a);
  const Real area = Norm(normal);
  if (!(area > 0)) return false;
  const auto unit = (Real{1} / area) * normal;
  if (!(Kokkos::abs(Dot(unit, c - a)) <= tolerance &&
        Kokkos::abs(Dot(unit, ap)) <= tolerance))
    return false;
  const Kokkos::Array<Point, 4> face{a, b, c, d};
  for (int e = 0; e < 4; ++e) {
    const auto edge = face[(e + 1) % 4] - face[e];
    if (!(Dot(Cross(edge, p - face[e]), unit) >= -tolerance * Norm(edge))) return false;
  }
  return true;
}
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
      const int offset = coarse->coordinate_restriction_offset;
      (*coarse)(l, m, n, k, j, i) = (*fine)(l, m, n, fk + ((offset >> 2) & 1),
                                            fj + ((offset >> 1) & 1), fi + (offset & 1));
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
      const int local =
          ((i - cib.s) & 1) | (((j - cjb.s) & 1) << 1) | (((k - ckb.s) & 1) << 2);
      (*fine)(l, m, n, fk + dz, fj + dy, fi + dx) =
          SubdivisionVertex(vertex, varying, coarse->coordinate_parent_corner, local);
    }
  }
};

template <bool Shared>
struct ProlongateNodalGhost {
  static constexpr bool OperationRequired(TopologicalElement fine,
                                          TopologicalElement coarse) {
    if constexpr (Shared) return fine == TE::NN && coarse == TE::NN;
    return fine == TE::NN && IsSubmanifold(fine, coarse);
  }

  template <int Dim, TopologicalElement Fine, TopologicalElement Coarse>
  KOKKOS_INLINE_FUNCTION static void
  Do(int l, int m, int n, int k, int j, int i, const IndexRange &ckb,
     const IndexRange &cjb, const IndexRange &cib, const IndexRange &kb,
     const IndexRange &jb, const IndexRange &ib, const Coordinates_t &coords,
     const Coordinates_t &coarse_coords, const ParArrayND<Real, VariableState> *coarse,
     const ParArrayND<Real, VariableState> *fine) {
    const int fi = (i - cib.s) * 2 + ib.s + !TopologicalOffsetI(Coarse);
    const int fj = Dim >= 2 ? (j - cjb.s) * 2 + jb.s + !TopologicalOffsetJ(Coarse) : jb.s;
    const int fk = Dim == 3 ? (k - ckb.s) * 2 + kb.s + !TopologicalOffsetK(Coarse) : kb.s;
    const bool outside = fi < ib.s || fi > ib.e + 1 ||
                         (Dim >= 2 && (fj < jb.s || fj > jb.e + 1)) ||
                         (Dim == 3 && (fk < kb.s || fk > kb.e + 1));
    if (!outside) return;
    if constexpr (Shared) {
      CopyCoincidentVertex<false>::template Do<Dim, Fine, Coarse>(
          l, m, n, k, j, i, ckb, cjb, cib, kb, jb, ib, coords, coarse_coords, coarse,
          fine);
    } else {
      ProlongatePhysicalVertex::template Do<Dim, Fine, Coarse>(
          l, m, n, k, j, i, ckb, cjb, cib, kb, jb, ib, coords, coarse_coords, coarse,
          fine);
    }
  }
};

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // COORDINATES_PHYSICAL_COORDINATE_REFINEMENT_HPP_
