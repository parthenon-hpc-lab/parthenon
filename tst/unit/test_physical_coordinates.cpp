//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include <sstream>

#include <catch2/catch.hpp>

#include "application_input.hpp"
#include "coordinates/physical_coordinates.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"

TEST_CASE("Physical coordinates are enrolled and initialized on opt-in meshes",
          "[geometry]") {
  using namespace parthenon;
  using namespace parthenon::geometry;

  const bool enable = GENERATE(false, true);
  std::stringstream input;
  input << R"(
<parthenon/mesh>
nx1 = 4
nx2 = 4
nx3 = 4
x1min = 1
x1max = 2
x2min = 0.25
x2max = 0.75
x3min = 0.5
x3max = 1.5
ix1_bc = outflow
ox1_bc = outflow
ix2_bc = outflow
ox2_bc = outflow
ix3_bc = outflow
ox3_bc = outflow
physical_coordinates = )"
        << (enable ? "true\n" : "false\n");
  ParameterInput pin;
  pin.LoadFromStream(input);
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  auto &block = *mesh.block_list.front();
  const auto &data = block.meshblock_data.Get();
  REQUIRE(data->HasVariable(physical_coordinates_field) == enable);
  if (!enable) return;

  const auto &variable = data->Get(physical_coordinates_field);
  CHECK(variable.metadata().IsCoordinateField());
  CHECK(variable.IsSet(Metadata::Restart));
  CHECK(variable.IsSet(Metadata::OneCopy));
  CHECK(variable.GetDim(4) == 3);

  const int i = block.cellbounds.GetBoundsI(IndexDomain::interior).s;
  const int j = block.cellbounds.GetBoundsJ(IndexDomain::interior).s;
  const int k = block.cellbounds.GetBoundsK(IndexDomain::interior).s;
  auto view = GetPhysicalCoordinates(block);
  auto nodes = view.nodes.GetHostMirrorAndCopy();

  Point expected{1, 0.25, 0.5};
  if constexpr (IsCoord<UniformCylindrical>()) {
    expected = {std::cos(0.5), std::sin(0.5), 0.25};
  } else if constexpr (IsCoord<UniformSpherical>()) {
    expected = {std::sin(0.25) * std::cos(0.5), std::sin(0.25) * std::sin(0.5),
                std::cos(0.25)};
  }
  for (int d = 0; d < 3; ++d)
    CHECK(nodes(d, k, j, i) == Approx(expected[d]).margin(1e-6));

  Kokkos::View<CellGeometry, DevMemSpace> result("physical_cell");
  Kokkos::parallel_for(
      "Measure physical cell", Kokkos::RangePolicy<DevExecSpace>(0, 1),
      KOKKOS_LAMBDA(int) { result() = view.Cell<3>(k, j, i); });
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
  CHECK(host().measure > 0);
  CHECK(host().min_signed_simplex_measure > 0);
}
