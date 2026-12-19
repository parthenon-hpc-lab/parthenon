//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_SWEPT_GEOMETRY_HPP_
#define COORDINATES_SWEPT_GEOMETRY_HPP_

#include "coordinates/simplex_geometry.hpp"

namespace parthenon::geometry {

struct FaceSweep {
  Real gained = 0;
  Real lost = 0;

  KOKKOS_INLINE_FUNCTION Real Net() const { return gained - lost; }
};

namespace detail {

KOKKOS_INLINE_FUNCTION FaceSweep SplitTriangleRate(const Kokkos::Array<Real, 3> &rate) {
  const Real net = (rate[0] + rate[1] + rate[2]) / 3;
  const int positives = (rate[0] > 0) + (rate[1] > 0) + (rate[2] > 0);
  if (positives == 0) return {0, -net};
  if (positives == 3) return {net, 0};

  // A linear rate has a triangular region on the side of the unique-sign vertex.
  // Its area fraction equals the product of the two edge intersection fractions.
  const bool lone_positive = positives == 1;
  for (int n = 0; n < 3; ++n) {
    if ((rate[n] > 0) != lone_positive) continue;
    const Real peak = rate[n];
    const Real edge1 = peak / (peak - rate[(n + 1) % 3]);
    const Real edge2 = peak / (peak - rate[(n + 2) % 3]);
    const Real contribution = (peak / 3) * edge1 * edge2;
    if (lone_positive) return {contribution, Kokkos::fmax(Real{0}, contribution - net)};
    return {Kokkos::fmax(Real{0}, net - contribution), -contribution};
  }
  return {};
}

KOKKOS_INLINE_FUNCTION FaceSweep SplitEdgeRate(Real a, Real b) {
  const Real net = Real{0.5} * (a + b);
  if (a >= 0 && b >= 0) return {net, 0};
  if (a <= 0 && b <= 0) return {0, -net};

  const Real positive = Kokkos::fmax(a, b);
  const Real negative = Kokkos::fmin(a, b);
  const Real gained = Real{0.5} * positive * (positive / (positive - negative));
  return {gained, Kokkos::fmax(Real{0}, gained - net)};
}

template <typename Rate>
KOKKOS_INLINE_FUNCTION FaceSweep IntegrateSweep(const Rate &rate) {
  const auto start = rate(0);
  const auto middle = rate(Real{0.5});
  const auto end = rate(1);
  // Simpson integrates the signed sweep exactly for linear vertex trajectories.
  // The directional parts use the same quadrature after spatial clipping.
  return {(start.gained + 4 * middle.gained + end.gained) / 6,
          (start.lost + 4 * middle.lost + end.lost) / 6};
}

} // namespace detail

// Positive normal motion enlarges the oriented cell. The two directional measures
// retain opposing donor contributions even where the net sweep is zero.
KOKKOS_INLINE_FUNCTION FaceSweep
SweepTriangle(const Kokkos::Array<Point, 3> &old_triangle,
              const Kokkos::Array<Point, 3> &new_triangle, Real handedness = 1) {
  const Point v0 = new_triangle[0] - old_triangle[0];
  const Point v1 = new_triangle[1] - old_triangle[1];
  const Point v2 = new_triangle[2] - old_triangle[2];
  const Point edge1 = old_triangle[1] - old_triangle[0];
  const Point edge2 = old_triangle[2] - old_triangle[0];
  return detail::IntegrateSweep([&](Real t) {
    const Point area =
        (handedness * Real{0.5}) * Cross(edge1 + t * (v1 - v0), edge2 + t * (v2 - v0));
    return detail::SplitTriangleRate({Dot(v0, area), Dot(v1, area), Dot(v2, area)});
  });
}

KOKKOS_INLINE_FUNCTION FaceSweep SweepFace(const Kokkos::Array<Point, 4> &old_face,
                                           const Kokkos::Array<Point, 4> &new_face,
                                           const Point &old_center,
                                           const Point &new_center, Real handedness = 1) {
  FaceSweep result;
  for (int e = 0; e < 4; ++e) {
    const int next = (e + 1) % 4;
    const auto sweep =
        SweepTriangle({old_center, old_face[e], old_face[next]},
                      {new_center, new_face[e], new_face[next]}, handedness);
    result.gained += sweep.gained;
    result.lost += sweep.lost;
  }
  return result;
}

// The edge is oriented around a planar cell with the given unit normal.
KOKKOS_INLINE_FUNCTION FaceSweep SweepEdge(const Kokkos::Array<Point, 2> &old_edge,
                                           const Kokkos::Array<Point, 2> &new_edge,
                                           const Point &normal) {
  const Point v0 = new_edge[0] - old_edge[0];
  const Point v1 = new_edge[1] - old_edge[1];
  const Point tangent = old_edge[1] - old_edge[0];
  return detail::IntegrateSweep([&](Real t) {
    const Point conormal = Cross(tangent + t * (v1 - v0), normal);
    return detail::SplitEdgeRate(Dot(v0, conormal), Dot(v1, conormal));
  });
}

KOKKOS_INLINE_FUNCTION FaceSweep SweepPoint(const Point &old_point,
                                            const Point &new_point,
                                            const Point &outward_unit_tangent) {
  const Real sweep = Dot(new_point - old_point, outward_unit_tangent);
  return {Kokkos::fmax(Real{0}, sweep), Kokkos::fmax(Real{0}, -sweep)};
}

template <int Dim>
struct EmbeddedCellSweep {
  Real before = 0, after = 0;
  Kokkos::Array<FaceSweep, 2 * Dim> faces{};
  bool valid = false;
};

// Conservative reduced-dimensional motion stays within the original line or plane.
// Face sweeps are oriented in the positive logical direction on both sides.
template <int Dim>
KOKKOS_INLINE_FUNCTION EmbeddedCellSweep<Dim>
SweepEmbeddedCell(const CellVertices<Dim> &old_cell, const CellVertices<Dim> &new_cell,
                  int corner = -1) {
  static_assert(Dim == 1 || Dim == 2);
  EmbeddedCellSweep<Dim> result;
  const auto origin = old_cell.vertices[0];
  Point orientation{};
  if constexpr (Dim == 1) {
    orientation = old_cell.vertices[1] - origin;
  } else {
    const auto center = CellFanCenter(old_cell, corner);
    for (int axis = 0; axis < 2; ++axis)
      for (int side = 0; side < 2; ++side) {
        const auto face = old_cell.Face(axis, side);
        orientation = orientation + Cross(face[0] - center, face[1] - center);
      }
  }
  const Real norm = Norm(orientation);
  if (!(norm > 0)) return result;
  const auto unit = (Real{1} / norm) * orientation;
  Real scale = 0;
  for (int v = 0; v < (1 << Dim); ++v)
    scale = Kokkos::max(scale, Norm(old_cell.vertices[v]));
  const Real tolerance = 64 * std::numeric_limits<Real>::epsilon() * scale;
  for (int v = 0; v < (1 << Dim); ++v) {
    const auto offset = new_cell.vertices[v] - origin;
    if constexpr (Dim == 1) {
      const auto residual = offset - Dot(offset, unit) * unit;
      if (!(Norm(residual) <= tolerance)) return result;
    } else {
      if (!(Kokkos::abs(Dot(old_cell.vertices[v] - origin, unit)) <= tolerance &&
            Kokkos::abs(Dot(offset, unit)) <= tolerance))
        return result;
    }
  }

  if constexpr (Dim == 1) {
    result.before = norm;
    result.after = Dot(new_cell.vertices[1] - new_cell.vertices[0], unit);
    for (int side = 0; side < 2; ++side)
      result.faces[side] =
          SweepPoint(old_cell.vertices[side], new_cell.vertices[side], unit);
  } else {
    const auto old_center = CellFanCenter(old_cell, corner);
    const auto new_center = CellFanCenter(new_cell, corner);
    for (int axis = 0; axis < 2; ++axis) {
      for (int side = 0; side < 2; ++side) {
        const auto a = old_cell.Face(axis, side);
        const auto b = new_cell.Face(axis, side);
        const auto a0 = a[0] - old_center, a1 = a[1] - old_center;
        const auto b0 = b[0] - new_center, b1 = b[1] - new_center;
        const Real before = Dot(Cross(a0, a1), unit);
        const Real after = Dot(Cross(b0, b1), unit);
        const Real mixed = Dot(Cross(a0, b1) + Cross(b0, a1), unit);
        // Nonnegative quadratic Bernstein coefficients certify the triangle
        // orientation throughout linear vertex motion.
        if (!(before >= 0 && after >= 0 && mixed >= 0)) return result;
        result.before += Real{0.5} * before;
        result.after += Real{0.5} * after;
        const Kokkos::Array<Point, 2> old_edge{a[!side], a[side]};
        const Kokkos::Array<Point, 2> new_edge{b[!side], b[side]};
        result.faces[2 * axis + side] = SweepEdge(old_edge, new_edge, unit);
      }
    }
  }
  result.valid = result.before > 0 && result.after > 0 &&
                 Kokkos::isfinite(result.before) && Kokkos::isfinite(result.after);
  return result;
}

} // namespace parthenon::geometry

#endif // COORDINATES_SWEPT_GEOMETRY_HPP_
