//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include <catch2/catch.hpp>

#include "coordinates/simplex_geometry.hpp"
#include "kokkos_abstraction.hpp"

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
  Kokkos::parallel_for(
      "Measure affine cell", Kokkos::RangePolicy<parthenon::DevExecSpace>(0, 1),
      KOKKOS_LAMBDA(int) {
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
