//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include <catch2/catch.hpp>

#include "coordinates/simplex_geometry.hpp"
#include "coordinates/swept_geometry.hpp"
#include "kokkos_abstraction.hpp"
#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
#include "interface/update.hpp"
#include "mesh/mesh_rezone_corners.hpp"
#endif

using parthenon::Real;
using namespace parthenon::geometry;

namespace {
KOKKOS_INLINE_FUNCTION Point AffineNode(int k, int j, int i) {
  return {Real(1 + 2 * i + j), Real(2 + 3 * j + k), Real(3 + 4 * k)};
}
} // namespace

TEST_CASE("Simplex measures handle embedded segments and quadrilaterals", "[geometry]") {
  const CellVertices<1> segment{{Point{1, 2, 3}, Point{3, 5, 9}}};
  const auto line = MeasureCell(segment);
  CHECK(line.measure == Approx(7));
  CHECK(line.centroid[0] == Approx(2));
  CHECK(line.centroid[1] == Approx(3.5));
  CHECK(line.centroid[2] == Approx(6));

  const CellVertices<2> quad{
      {Point{0, 0, 0}, Point{2, 0, 0}, Point{0, 0, 3}, Point{2, 0, 3}}};
  const auto surface = MeasureCell(quad);
  CHECK(surface.measure == Approx(6));
  CHECK(surface.centroid[0] == Approx(1));
  CHECK(surface.centroid[2] == Approx(1.5));
  CHECK(surface.min_signed_simplex_measure == Approx(1.5));

  const CellVertices<2> crossed{
      {Point{0, 0, 0}, Point{2, 0, 0}, Point{2, 0, 3}, Point{0, 0, 3}}};
  CHECK(MeasureCell(crossed).min_signed_simplex_measure <= 0);
}

TEST_CASE("Simplex measures are callable in device kernels", "[geometry]") {
  Kokkos::View<CellGeometry, parthenon::DevMemSpace> result("cell_geometry");
  parthenon::par_for(
      parthenon::loop_pattern_flatrange_tag, "Measure affine cell",
      parthenon::DevExecSpace(), 0, 0, KOKKOS_LAMBDA(int) {
        const auto cell =
            LoadCell<3>([](int k, int j, int i) { return AffineNode(k, j, i); }, 0, 0, 0);
        result() = MeasureCell(cell);
      });
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
  CHECK(host().measure == Approx(24));
  CHECK(host().centroid[0] == Approx(2.5));
  CHECK(host().centroid[1] == Approx(4));
  CHECK(host().centroid[2] == Approx(5));
  CHECK(host().min_signed_simplex_measure == Approx(1));
}

TEST_CASE("Warped cell faces share oriented area and distinguish scalar area",
          "[geometry]") {
  auto cell = LoadCell<3>(AffineNode, 0, 0, 0);
  cell.vertices[7][0] += 1;
  Point area_sum{};
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      const auto face = cell.Face(axis, side);
      const auto geometry = MeasureFace(face, Mean(face));
      area_sum = area_sum + geometry.area_vector;
      if (axis == 0 && side == 1) CHECK(geometry.measure > Norm(geometry.area_vector));
    }
  }
  CHECK(Norm(area_sum) == Approx(0).margin(1e-6));
  CHECK(MeasureCell(cell).min_signed_simplex_measure > 0);

  for (auto &vertex : cell.vertices)
    vertex[0] *= -1;
  CHECK(MeasureCell(cell).min_signed_simplex_measure < 0);
  CHECK(MeasureCell(cell).measure < 0);
}

TEST_CASE("Face sweeps reproduce the change in simplex cell measure", "[geometry]") {
  const auto old_cell = LoadCell<3>(AffineNode, 0, 0, 0);
  auto new_cell = old_cell;
  new_cell.vertices[0] = new_cell.vertices[0] + Point{-0.125, -0.25, 0.25};
  new_cell.vertices[5] = new_cell.vertices[5] + Point{0.25, -0.125, 0.5};
  new_cell.vertices[7] = new_cell.vertices[7] + Point{0.5, 0.25, 0.75};

  Real net = 0;
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      const auto old_face = old_cell.Face(axis, side);
      const auto new_face = new_cell.Face(axis, side);
      net += SweepFace(old_face, new_face, Mean(old_face), Mean(new_face)).Net();
    }
  }
  CHECK(net == Approx(MeasureCell(new_cell).measure - MeasureCell(old_cell).measure));
}

TEST_CASE("A face with zero net sweep retains its two donor contributions",
          "[geometry]") {
  const Kokkos::Array<Point, 3> old_triangle{Point{0, 0, 0}, Point{1, 0, 0},
                                             Point{0, 1, 0}};
  const Kokkos::Array<Point, 3> new_triangle{Point{0, 0, -0.125}, Point{1, 0, 0},
                                             Point{0, 1, 0.125}};
  const auto sweep = SweepTriangle(old_triangle, new_triangle);
  CHECK(sweep.Net() == Approx(0).margin(1e-12));
  CHECK(sweep.gained == Approx(1.0 / 96));
  CHECK(sweep.lost == Approx(sweep.gained));

  const auto reverse = SweepTriangle(old_triangle, new_triangle, -1);
  CHECK(reverse.gained == Approx(sweep.lost));
  CHECK(reverse.lost == Approx(sweep.gained));
}

TEST_CASE("Reduced-dimensional sweeps measure planar area and straight length",
          "[geometry]") {
  const Kokkos::Array<Point, 2> old_edge{Point{0, 0, 0}, Point{0, 2, 0}};
  const Kokkos::Array<Point, 2> new_edge{Point{1, 0, 0}, Point{2, 2, 0}};
  const auto area = SweepEdge(old_edge, new_edge, Point{0, 0, 1});
  CHECK(area.gained == Approx(3));
  CHECK(area.lost == 0);

  const auto length = SweepPoint(Point{0, 0, 2}, Point{0, 0, 3}, Point{0, 0, -1});
  CHECK(length.gained == 0);
  CHECK(length.lost == Approx(1));
}

TEST_CASE("Corner simplices partition a warped hex and carry its first moment",
          "[geometry]") {
  auto parent = LoadCell<3>(AffineNode, 0, 0, 0);
  parent.vertices[0] = parent.vertices[0] + Point{-0.125, 0.25, 0.125};
  parent.vertices[5] = parent.vertices[5] + Point{0.125, -0.25, 0.5};
  parent.vertices[7] = parent.vertices[7] + Point{0.5, 0.125, 0.375};
  const auto parent_geometry = MeasureCell(parent);
  CHECK(parent_geometry.min_signed_simplex_measure > 0);
  Real volume = 0;
  Point moment{};
  for (int corner = 0; corner < 8; ++corner) {
    const auto child = CornerCell(parent, corner);
    const auto centers = CornerFanCenters(child, corner);
    const auto geometry = MeasureCell(child, centers.cell, centers.faces);
    CHECK(geometry.min_signed_simplex_measure > 0);
    volume += geometry.measure;
    moment = moment + geometry.measure * geometry.centroid;

    for (int axis = 0; axis < 3; ++axis) {
      const int sibling = corner ^ (1 << axis);
      const auto other = CornerFanCenters(CornerCell(parent, sibling), sibling);
      const bool upper = (corner & (1 << axis)) == 0;
      CHECK(Norm(centers.faces[2 * axis + upper] - other.faces[2 * axis + !upper]) == 0);
    }
  }
  CHECK(volume == Approx(parent_geometry.measure));
  for (int d = 0; d < 3; ++d)
    CHECK(moment[d] == Approx(parent_geometry.measure * parent_geometry.centroid[d]));
}

TEST_CASE("Nested physical corners preserve measures and first moments", "[geometry]") {
  const auto check = []<int Dim>() {
    auto root = LoadCell<Dim>(AffineNode, 0, 0, 0);
    root.vertices[(1 << Dim) - 1] =
        root.vertices[(1 << Dim) - 1] + Point{0.5, -0.25, 0.375};
    for (int corner = 0; corner < (1 << Dim); ++corner) {
      const auto parent = CornerCell(root, corner);
      const auto geometry = MeasureRefinedCell(parent, corner, 1);
      Real measure = 0;
      Point moment{};
      for (int c = 0; c < (1 << Dim); ++c) {
        const auto child = MeasureRefinedCell(CornerCell(parent, c, corner), c, 1);
        CHECK(child.min_signed_simplex_measure > 0);
        measure += child.measure;
        moment = moment + child.measure * child.centroid;
      }
      CHECK(measure == Approx(geometry.measure));
      for (int d = 0; d < 3; ++d)
        CHECK(moment[d] == Approx(measure * geometry.centroid[d]));
    }
  };
  check.template operator()<1>();
  check.template operator()<2>();
  check.template operator()<3>();
}

TEST_CASE("Physical simplex points recover their logical cell coordinates",
          "[geometry]") {
  const auto check = []<int Dim>() {
    auto root = LoadCell<Dim>(AffineNode, 0, 0, 0);
    root.vertices[(1 << Dim) - 1] =
        root.vertices[(1 << Dim) - 1] + Point{0.31, -0.27, 0.18};
    for (int c = -1; c < (1 << Dim); ++c) {
      const auto cell = c < 0 ? root : CornerCell(root, c);
      for (Real x : {Real{0}, Real{0.22}, Real{0.5}, Real{0.91}, Real{1}}) {
        for (Real y : {Real{0}, Real{0.3}, Real{0.5}, Real{1}}) {
          for (Real z : {Real{0}, Real{0.4}, Real{0.5}, Real{1}}) {
            const Point logical{x, Dim >= 2 ? y : 0, Dim == 3 ? z : 0};
            auto physical = MapCellPoint(cell, logical, c);
            Point recovered{};
            REQUIRE(LocateCellPoint(cell, physical, recovered, c));
            CHECK(Norm(logical - recovered) == Approx(0).margin(2e-6));
          }
        }
      }
      Point outside{};
      CHECK_FALSE(LocateCellPoint(cell, Point{0, -100, 0}, outside, c));
    }
  };
  check.template operator()<1>();
  check.template operator()<2>();
  check.template operator()<3>();
}

TEST_CASE("Physical face descriptors are oriented and additive under subdivision",
          "[geometry]") {
  auto parent = LoadCell<3>(AffineNode, 0, 0, 0);
  parent.vertices[7] = parent.vertices[7] + Point{0.5, -0.25, 0.375};
  Point net{};
  for (int axis = 0; axis < 3; ++axis) {
    for (bool upper : {false, true}) {
      const auto whole = MeasureCellFace(parent, axis, upper);
      net = net + whole.area_vector;
      Real measure = 0;
      Point vector{}, moment{};
      for (int c = 0; c < 8; ++c) {
        if (((c >> axis) & 1) != upper) continue;
        const auto piece = MeasureCellFace(CornerCell(parent, c), axis, upper, c);
        measure += piece.measure;
        vector = vector + piece.area_vector;
        moment = moment + piece.measure * piece.centroid;
      }
      CHECK(measure == Approx(whole.measure));
      CHECK(Norm(vector - whole.area_vector) == Approx(0).margin(2e-6));
      for (int d = 0; d < 3; ++d)
        CHECK(moment[d] == Approx(whole.measure * whole.centroid[d]));
    }
  }
  CHECK(Norm(net) == Approx(0).margin(2e-6));

  const CellVertices<2> tilted{
      {Point{0, 0, 0}, Point{3, 0, 4}, Point{0, 2, 0}, Point{3, 2, 4}}};
  const auto side = MeasureCellFace(tilted, 0, true);
  CHECK(side.measure == Approx(2));
  CHECK(side.area_vector[0] == Approx(1.2));
  CHECK(side.area_vector[2] == Approx(1.6));
  const CellVertices<1> line{{Point{0, 0, 0}, Point{3, 0, 4}}};
  const auto endpoint = MeasureCellFace(line, 0, false);
  CHECK(endpoint.measure == 1);
  CHECK(endpoint.area_vector[0] == Approx(-0.6));
  CHECK(endpoint.area_vector[2] == Approx(-0.8));
}

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
struct LinearFaceFlux {
  KOKKOS_INLINE_FUNCTION Real flux(parthenon::CoordinateDirection dir, int, int k, int j,
                                   int i) const {
    if (dir == parthenon::X1DIR) return Real{2} * i;
    if (dir == parthenon::X2DIR) return Real{3} * j;
    return Real{5} * k;
  }
};

TEST_CASE("Physical flux divergence uses face measures and cell volume", "[geometry]") {
  const parthenon::ParArrayND<Real, parthenon::VariableState> node("flux geometry", 3, 2,
                                                                   2, 2);
  const PhysicalCoordinatesView px{node, 1};
  parthenon::par_for(
      "Set physical flux geometry", 0, 1, 0, 1, 0, 1, KOKKOS_LAMBDA(int k, int j, int i) {
        node(0, k, j, i) = 2 * i;
        node(1, k, j, i) = 3 * j;
        node(2, k, j, i) = 5 * k;
      });
  Kokkos::View<Real, parthenon::DevMemSpace> result("physical flux divergence");
  parthenon::par_for(
      parthenon::loop_pattern_flatrange_tag, "Evaluate physical flux divergence",
      parthenon::DevExecSpace(), 0, 0, KOKKOS_LAMBDA(int) {
        result() =
            parthenon::Update::PhysicalFluxDivHelper<3>(0, 0, 0, 0, px, LinearFaceFlux{});
      });
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
  CHECK(host() == Approx(-3));
}

TEST_CASE("Fine corners gather to cells and nodes in active dimensions", "[geometry]") {
  using parthenon::IndexShape;
  using parthenon::geometry::detail::CornerIndex;
  const int ndim = GENERATE(1, 2, 3);
  const IndexShape base(ndim == 3 ? 3 : 0, ndim >= 2 ? 3 : 0, 3, 2);
  const IndexShape fine(ndim == 3 ? 6 : 0, ndim >= 2 ? 6 : 0, 6, 4);
  const CornerIndex map(base, fine);
  const CornerIndex::Indices first{ndim == 3 ? 2 : 0, ndim >= 2 ? 2 : 0, 2};
  const CornerIndex::Indices middle{ndim == 3 ? 3 : 0, ndim >= 2 ? 3 : 0, 3};
  auto check_gather = [&](const CornerIndex::Indices &index, bool nodal, int expected) {
    int count = 0;
    int mask = 0;
    map.ForEachCorner(index, nodal, [&](int k, int j, int i) {
      const CornerIndex::Indices corner{k, j, i};
      const auto owner = nodal ? map.Node(corner) : map.Parent(corner);
      for (int d = 0; d < 3; ++d)
        CHECK(owner[d] == index[d]);
      const int bit = 1 << map.ChildBits(corner);
      CHECK((mask & bit) == 0);
      mask |= bit;
      ++count;
    });
    CHECK(count == expected);
  };
  check_gather(first, false, 1 << ndim);
  check_gather(first, true, 1);
  check_gather(middle, true, 1 << ndim);

  auto ghost = map.fine_start;
  --ghost[2];
  CHECK(map.Parent(ghost)[2] == first[2] - 1);
  CHECK(map.Node(ghost)[2] == first[2]);
}
#endif
