//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_SIMPLEX_GEOMETRY_HPP_
#define COORDINATES_SIMPLEX_GEOMETRY_HPP_

#include <cstddef>
#include <limits>

#include <Kokkos_Array.hpp>
#include <Kokkos_Macros.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include "basic_types.hpp"

namespace parthenon::geometry {

using Point = Kokkos::Array<Real, 3>;

KOKKOS_INLINE_FUNCTION Point operator+(const Point &a, const Point &b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

KOKKOS_INLINE_FUNCTION Point operator-(const Point &a, const Point &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

KOKKOS_INLINE_FUNCTION Point operator*(Real scale, const Point &p) {
  return {scale * p[0], scale * p[1], scale * p[2]};
}

KOKKOS_INLINE_FUNCTION Real Dot(const Point &a, const Point &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

KOKKOS_INLINE_FUNCTION Point Cross(const Point &a, const Point &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

KOKKOS_INLINE_FUNCTION Real Norm(const Point &v) { return Kokkos::sqrt(Dot(v, v)); }

template <std::size_t N>
KOKKOS_INLINE_FUNCTION Point Mean(const Kokkos::Array<Point, N> &points) {
  const Point origin = points[0];
  Point offset{};
  for (std::size_t n = 1; n < N; ++n)
    offset = offset + (points[n] - origin);
  return origin + (Real{1} / N) * offset;
}

struct ElementGeometry {
  Real measure = 0;
  Point centroid{};
};

struct CellGeometry : ElementGeometry {
  // In 3D a negative simplex measure identifies a locally inverted fan.
  // In 2D the orientation is relative to the cell's area vector.
  Real min_signed_simplex_measure = 0;
};

struct FaceGeometry : ElementGeometry {
  Point area_vector{};
};

KOKKOS_INLINE_FUNCTION ElementGeometry MeasureEdge(const Point &a, const Point &b) {
  return {Norm(b - a), a + Real{0.5} * (b - a)};
}

// Vertex bits select the upper node in each logical direction, fastest direction first.
template <int Dim>
struct CellVertices {
  static_assert(Dim >= 1 && Dim <= 3);
  Kokkos::Array<Point, 1 << Dim> vertices{};

  // In 3D the vertices are counterclockwise as seen from outside a right-handed cell.
  // In 2D the edge runs counterclockwise around the cell.
  KOKKOS_INLINE_FUNCTION Kokkos::Array<Point, 1 << (Dim - 1)> Face(int axis,
                                                                   int side) const {
    const int base = side << axis;
    if constexpr (Dim == 1) {
      return {vertices[base]};
    } else if constexpr (Dim == 2) {
      const int offset = 1 << (1 - axis);
      if (side != axis) return {vertices[base], vertices[base | offset]};
      return {vertices[base | offset], vertices[base]};
    } else {
      const int u = 1 << ((axis + 1) % 3);
      const int v = 1 << ((axis + 2) % 3);
      if (side) {
        return {vertices[base], vertices[base | u], vertices[base | u | v],
                vertices[base | v]};
      }
      return {vertices[base], vertices[base | v], vertices[base | u | v],
              vertices[base | u]};
    }
  }
};

template <int Dim, typename GetNode>
KOKKOS_INLINE_FUNCTION CellVertices<Dim> LoadCell(const GetNode &node, int k, int j,
                                                  int i) {
  CellVertices<Dim> cell;
  for (int v = 0; v < (1 << Dim); ++v) {
    cell.vertices[v] = node(k + ((v >> 2) & 1), j + ((v >> 1) & 1), i + (v & 1));
  }
  return cell;
}

namespace detail {

template <typename Vertex>
KOKKOS_INLINE_FUNCTION auto SubdivisionVertex(const Vertex &vertex, int varying,
                                              int parent_corner, int local) {
  if (parent_corner >= 0) {
    // Previously refined cells inherit fan centers on their diagonals. A shared
    // face uses only tangential bits so both sides select the same diagonal.
    const int first = (parent_corner ^ local) & varying;
    const int second = first ^ varying;
    const auto lo = vertex(Kokkos::min(first, second));
    return lo + Real{0.5} * (vertex(Kokkos::max(first, second)) - lo);
  }
  const auto origin = vertex(0);
  auto offset = origin - origin;
  int count = 1;
  for (int b = varying; b != 0; b = (b - 1) & varying) {
    offset = offset + (vertex(b) - origin);
    ++count;
  }
  return origin + (Real{1} / count) * offset;
}

} // namespace detail

// The doubled logical lattice contains parent vertices, edge midpoints, face centers,
// and the cell center. Supply the parent corner when splitting an inherited fan.
template <int Dim>
KOKKOS_INLINE_FUNCTION CellVertices<Dim> CornerCell(const CellVertices<Dim> &parent,
                                                    int corner, int parent_corner = -1) {
  CellVertices<Dim> child;
  for (int v = 0; v < (1 << Dim); ++v) {
    const int fixed_upper = corner & v;
    const auto vertex = [&](int b) { return parent.vertices[fixed_upper | b]; };
    child.vertices[v] = detail::SubdivisionVertex(vertex, corner ^ v, parent_corner, 0);
  }
  return child;
}

template <int Dim>
KOKKOS_INLINE_FUNCTION Point DiagonalMidpoint(const CellVertices<Dim> &cell, int a,
                                              int b) {
  // Use increasing vertex order so both cells sharing a face average in the same order.
  const int lo = Kokkos::min(a, b);
  const int hi = Kokkos::max(a, b);
  return cell.vertices[lo] + Real{0.5} * (cell.vertices[hi] - cell.vertices[lo]);
}

KOKKOS_INLINE_FUNCTION Point CornerFaceCenter(const CellVertices<3> &cell, int corner,
                                              int axis, bool upper) {
  const int tangents = 7 ^ (1 << axis);
  const int a = (corner & tangents) | (upper << axis);
  return DiagonalMidpoint(cell, a, a ^ tangents);
}

struct HexFanCenters {
  Point cell;
  Kokkos::Array<Point, 6> faces;
};

KOKKOS_INLINE_FUNCTION HexFanCenters FanCenters(const CellVertices<3> &cell) {
  HexFanCenters centers{Mean(cell.vertices), {}};
  for (int axis = 0; axis < 3; ++axis)
    for (int side = 0; side < 2; ++side)
      centers.faces[2 * axis + side] = Mean(cell.Face(axis, side));
  return centers;
}

KOKKOS_INLINE_FUNCTION HexFanCenters CornerFanCenters(const CellVertices<3> &child,
                                                      int corner) {
  // In child-local bits, corner identifies the inherited parent corner. The opposite
  // vertex is the parent cell center. The midpoint of this diagonal is the mapped
  // child center. For each face, use the same diagonal rule in the tangential axes.
  HexFanCenters centers{DiagonalMidpoint(child, corner, corner ^ 7), {}};
  for (int axis = 0; axis < 3; ++axis)
    for (int side = 0; side < 2; ++side)
      centers.faces[2 * axis + side] = CornerFaceCenter(child, corner, axis, side);
  return centers;
}

template <int Dim>
KOKKOS_INLINE_FUNCTION Point CellFanCenter(const CellVertices<Dim> &cell, int corner) {
  return corner < 0 ? Mean(cell.vertices)
                    : DiagonalMidpoint(cell, corner, corner ^ ((1 << Dim) - 1));
}

// Map a point in the unit logical cell through the segment, triangle, or tetrahedron
// containing it. The largest centered logical component chooses the boundary face.
template <int Dim>
KOKKOS_INLINE_FUNCTION Point MapCellPoint(const CellVertices<Dim> &cell,
                                          const Point &logical, int corner = -1) {
  if constexpr (Dim == 1) {
    return cell.vertices[0] + logical[0] * (cell.vertices[1] - cell.vertices[0]);
  } else {
    const Point center = CellFanCenter(cell, corner);
    Point x{};
    int face_axis = 0;
    for (int d = 0; d < Dim; ++d) {
      x[d] = 2 * logical[d] - 1;
      if (Kokkos::abs(x[d]) > Kokkos::abs(x[face_axis])) face_axis = d;
    }
    const int side = x[face_axis] >= 0;
    const int face_bit = side << face_axis;
    const Real face_radius = Kokkos::abs(x[face_axis]);
    int u = (face_axis + 1) % Dim;
    if constexpr (Dim == 2) {
      return center +
             (Real{0.5} * (face_radius - x[u])) * (cell.vertices[face_bit] - center) +
             (Real{0.5} * (face_radius + x[u])) *
                 (cell.vertices[face_bit | (1 << u)] - center);
    } else {
      int v = (face_axis + 2) % Dim;
      if (Kokkos::abs(x[v]) > Kokkos::abs(x[u])) {
        const int previous_u = u;
        u = v;
        v = previous_u;
      }
      const int edge_bits = face_bit | ((x[u] >= 0) << u);
      const Real edge_radius = Kokkos::abs(x[u]);
      const auto center_face = corner < 0
                                   ? Mean(cell.Face(face_axis, side))
                                   : CornerFaceCenter(cell, corner, face_axis, side);
      return center + (face_radius - edge_radius) * (center_face - center) +
             (Real{0.5} * (edge_radius - x[v])) * (cell.vertices[edge_bits] - center) +
             (Real{0.5} * (edge_radius + x[v])) *
                 (cell.vertices[edge_bits | (1 << v)] - center);
    }
  }
}

// Find the unit-cell logical coordinates of a point in the physical simplex fan.
// Shared simplex boundaries admit the same logical point from either side.
template <int Dim>
KOKKOS_INLINE_FUNCTION bool LocateCellPoint(const CellVertices<Dim> &cell,
                                            const Point &position, Point &logical,
                                            int corner = -1) {
  constexpr Real tolerance = 64 * std::numeric_limits<Real>::epsilon();
  auto accept = [&](Point bary, const Point &v0, const Point &v1, const Point &v2,
                    const Point &v3) {
    const Real sum = bary[0] + bary[1] + bary[2];
    if (!(bary[0] >= -tolerance && bary[1] >= -tolerance && bary[2] >= -tolerance &&
          sum <= 1 + tolerance))
      return false;
    logical = (1 - sum) * v0 + bary[0] * v1 + bary[1] * v2 + bary[2] * v3;
    for (int d = 0; d < Dim; ++d)
      logical[d] = Kokkos::min(Real{1}, Kokkos::max(Real{0}, logical[d]));
    return true;
  };
  if constexpr (Dim == 1) {
    const auto edge = cell.vertices[1] - cell.vertices[0];
    const auto offset = position - cell.vertices[0];
    const Real squared_length = Dot(edge, edge);
    if (!(squared_length > 0)) return false;
    const Real t = Dot(offset, edge) / squared_length;
    const auto residual = offset - t * edge;
    if (!(Dot(residual, residual) <= tolerance * tolerance * squared_length))
      return false;
    return accept({t, 0, 0}, {}, {1, 0, 0}, {}, {});
  } else {
    const auto center = CellFanCenter(cell, corner);
    const auto offset = position - center;
    CellVertices<Dim> reference;
    for (int v = 0; v < (1 << Dim); ++v)
      reference.vertices[v] = {Real(v & 1), Real((v >> 1) & 1), Real((v >> 2) & 1)};
    const auto logical_center = Mean(reference.vertices);
    for (int axis = 0; axis < Dim; ++axis) {
      for (int side = 0; side < 2; ++side) {
        const auto face = cell.Face(axis, side);
        const auto ref = reference.Face(axis, side);
        if constexpr (Dim == 2) {
          const auto a = face[0] - center;
          const auto b = face[1] - center;
          const auto normal = Cross(a, b);
          const Real norm = Dot(normal, normal);
          if (!(norm > 0)) continue;
          const Real distance = Dot(normal, offset);
          if (!(distance * distance <=
                tolerance * tolerance * norm * Kokkos::max(Dot(a, a), Dot(b, b))))
            continue;
          const Point bary{Dot(Cross(offset, b), normal) / norm,
                           Dot(Cross(a, offset), normal) / norm, 0};
          if (accept(bary, logical_center, ref[0], ref[1], {})) return true;
        } else {
          const auto face_center =
              corner < 0 ? Mean(face) : CornerFaceCenter(cell, corner, axis, side);
          const auto ref_face_center = Mean(ref);
          const auto a = face_center - center;
          for (int e = 0; e < 4; ++e) {
            const int next = (e + 1) % 4;
            const auto b = face[e] - center;
            const auto c = face[next] - center;
            const Real det = Dot(a, Cross(b, c));
            if (det == 0) continue;
            const Point bary{Dot(offset, Cross(b, c)) / det,
                             Dot(a, Cross(offset, c)) / det,
                             Dot(a, Cross(b, offset)) / det};
            if (accept(bary, logical_center, ref_face_center, ref[e], ref[next]))
              return true;
          }
        }
      }
    }
    return false;
  }
}

template <typename Visit>
KOKKOS_INLINE_FUNCTION void ForEachFaceTriangle(const Kokkos::Array<Point, 4> &face,
                                                const Point &center, const Visit &visit) {
  for (int e = 0; e < 4; ++e)
    visit(center, face[e], face[(e + 1) % 4]);
}

KOKKOS_INLINE_FUNCTION FaceGeometry MeasureFace(const Kokkos::Array<Point, 4> &face,
                                                const Point &center) {
  FaceGeometry result;
  Point moment{};
  ForEachFaceTriangle(face, center, [&](const Point &c, const Point &a, const Point &b) {
    const Point area = Real{0.5} * Cross(a - c, b - c);
    const Real measure = Norm(area);
    result.area_vector = result.area_vector + area;
    result.measure += measure;
    moment = moment + (measure / 3) * ((a - c) + (b - c));
  });
  result.centroid =
      result.measure > 0 ? center + (Real{1} / result.measure) * moment : center;
  return result;
}

// The fan points are supplied explicitly so a refined cell can inherit the
// reference-space centers of the parent's piecewise-affine map.
template <int Dim>
KOKKOS_INLINE_FUNCTION CellGeometry
MeasureCell(const CellVertices<Dim> &cell, const Point &center,
            const Kokkos::Array<Point, 2 * Dim> &face_centers, Real handedness = 1) {
  if constexpr (Dim == 1) {
    const auto edge = MeasureEdge(cell.vertices[0], cell.vertices[1]);
    return {edge, edge.measure};
  } else {
    CellGeometry result;
    Point moment{};
    Point normal{};
    if constexpr (Dim == 2) {
      normal =
          Cross(cell.vertices[3] - cell.vertices[0], cell.vertices[2] - cell.vertices[1]);
    }
    bool first = true;
    auto add = [&](Real measure, const Point &simplex_centroid_offset) {
      if (first || measure < result.min_signed_simplex_measure)
        result.min_signed_simplex_measure = measure;
      first = false;
      result.measure += measure;
      moment = moment + measure * simplex_centroid_offset;
    };
    for (int axis = 0; axis < Dim; ++axis) {
      for (int side = 0; side < 2; ++side) {
        const auto face = cell.Face(axis, side);
        if constexpr (Dim == 2) {
          const Point a = face[0] - center;
          const Point b = face[1] - center;
          const Point area = Real{0.5} * Cross(a, b);
          const Real orientation = Dot(area, normal);
          const Real measure = orientation == 0 ? 0 : Norm(area);
          add(orientation < 0 ? -measure : measure, (Real{1} / 3) * (a + b));
        } else {
          ForEachFaceTriangle(
              face, face_centers[2 * axis + side],
              [&](const Point &c, const Point &a, const Point &b) {
                const Real measure =
                    handedness * Dot(c - center, Cross(a - c, b - c)) / 6;
                add(measure, Real{0.25} * ((c - center) + (a - center) + (b - center)));
              });
        }
      }
    }
    result.centroid =
        result.measure > 0 ? center + (Real{1} / result.measure) * moment : center;
    return result;
  }
}

template <int Dim>
KOKKOS_INLINE_FUNCTION CellGeometry MeasureCell(const CellVertices<Dim> &cell,
                                                Real handedness = 1) {
  if constexpr (Dim == 3) {
    const auto centers = FanCenters(cell);
    return MeasureCell(cell, centers.cell, centers.faces, handedness);
  }
  return MeasureCell(cell, Mean(cell.vertices), {}, handedness);
}

template <int Dim>
KOKKOS_INLINE_FUNCTION CellGeometry MeasureRefinedCell(const CellVertices<Dim> &cell,
                                                       int corner, Real handedness) {
  if constexpr (Dim == 3) {
    const auto centers = CornerFanCenters(cell, corner);
    return MeasureCell(cell, centers.cell, centers.faces, handedness);
  } else if constexpr (Dim == 2) {
    return MeasureCell(cell, DiagonalMidpoint(cell, corner, corner ^ 3), {}, handedness);
  } else {
    return MeasureCell(cell, handedness);
  }
}

// The integrated area vector points out of the cell. In 2D a face is an edge
// and its conormal lies in the incident simplex. In 1D a face is a point.
template <int Dim>
KOKKOS_INLINE_FUNCTION FaceGeometry MeasureCellFace(const CellVertices<Dim> &cell,
                                                    int axis, bool upper, int corner = -1,
                                                    Real handedness = 1) {
  const auto face = cell.Face(axis, upper);
  if constexpr (Dim == 3) {
    const auto center =
        corner < 0 ? Mean(face) : CornerFaceCenter(cell, corner, axis, upper);
    auto geometry = MeasureFace(face, center);
    geometry.area_vector = handedness * geometry.area_vector;
    return geometry;
  } else if constexpr (Dim == 2) {
    const auto center =
        corner < 0 ? Mean(cell.vertices) : DiagonalMidpoint(cell, corner, corner ^ 3);
    const auto edge = MeasureEdge(face[0], face[1]);
    const auto tangent = face[1] - face[0];
    const auto normal = Cross(face[0] - center, face[1] - center);
    const Real length = Norm(normal);
    const auto conormal =
        length > 0 ? Cross(tangent, (Real{1} / length) * normal) : Point{};
    return {edge, conormal};
  } else {
    const auto tangent = cell.vertices[upper] - cell.vertices[!upper];
    const Real length = Norm(tangent);
    return {{1, face[0]}, length > 0 ? (Real{1} / length) * tangent : Point{}};
  }
}

} // namespace parthenon::geometry

#endif // COORDINATES_SIMPLEX_GEOMETRY_HPP_
