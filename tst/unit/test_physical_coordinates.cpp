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
#include "mesh/mesh_rezone.hpp"
#include "parameter_input.hpp"

namespace {
using namespace parthenon;
using namespace parthenon::geometry;

void LoadInput(ParameterInput &pin, bool enable) {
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
  pin.LoadFromStream(input);
}
} // namespace

TEST_CASE("Physical coordinates are enrolled and initialized on opt-in meshes",
          "[geometry]") {
  const bool enable = GENERATE(false, true);
  ParameterInput pin;
  LoadInput(pin, enable);
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  auto &block = *mesh.block_list.front();
  const auto &data = block.meshblock_data.Get();
  REQUIRE(data->HasVariable(physical_coordinates_field) == enable);
  if (!enable) return;

  const auto &variable = data->Get(physical_coordinates_field);
  CHECK(variable.metadata().IsCoordinateField());
  CHECK(variable.IsSet(Metadata::Derived));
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
    expected = {std::cos(Real{0.5}), std::sin(Real{0.5}), Real{0.25}};
  } else if constexpr (IsCoord<UniformSpherical>()) {
    expected = {std::sin(Real{0.25}) * std::cos(Real{0.5}),
                std::sin(Real{0.25}) * std::sin(Real{0.5}), std::cos(Real{0.25})};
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

TEST_CASE("Interior rezoning conserves cell totals and a uniform intensive field",
          "[geometry][remap]") {
  ParameterInput pin;
  LoadInput(pin, true);
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("remap_test");
  pkg->AddField("rho", Metadata({Metadata::Cell, Metadata::RemapDensity}));
  pkg->AddField("mass_average", Metadata({Metadata::Cell, Metadata::RemapMassWeighted}));
  pkg->AddField("volume_average",
                Metadata({Metadata::Cell, Metadata::RemapVolumeWeighted}));
  pkg->AddField("integral", Metadata({Metadata::Cell, Metadata::RemapExtensive}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  auto &block = *mesh.block_list.front();
  auto &state = *block.meshblock_data.Get();
  const auto view = GetPhysicalCoordinates(block);
  auto px = view.nodes;
  auto rho = state.Get("rho").data;
  auto mass_average = state.Get("mass_average").data;
  auto volume_average = state.Get("volume_average").data;
  auto integral = state.Get("integral").data;
  const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior);
  const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior);
  const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior);
  const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                     {kb.e + 1, jb.e + 1, ib.e + 1});
  Kokkos::parallel_for(
      "Initialize remap fields", cells, KOKKOS_LAMBDA(int k, int j, int i) {
        rho(k, j, i) = 1 + i - ib.s;
        mass_average(k, j, i) = 2 + j - jb.s;
        volume_average(k, j, i) = 5;
        integral(k, j, i) = 3 + k - kb.s;
      });

  auto totals = [&]() {
    auto h_px = px.GetHostMirrorAndCopy();
    auto h_rho = rho.GetHostMirrorAndCopy();
    auto h_mass_average = mass_average.GetHostMirrorAndCopy();
    auto h_volume_average = volume_average.GetHostMirrorAndCopy();
    auto h_integral = integral.GetHostMirrorAndCopy();
    Kokkos::Array<Real, 4> out{};
    for (int k = kb.s; k <= kb.e; ++k) {
      for (int j = jb.s; j <= jb.e; ++j) {
        for (int i = ib.s; i <= ib.e; ++i) {
          auto cell = LoadCell<3>(
              [&](int k, int j, int i) {
                return Point{h_px(0, k, j, i), h_px(1, k, j, i), h_px(2, k, j, i)};
              },
              k, j, i);
          const Real volume = MeasureCell(cell, view.handedness).measure;
          const Real mass = volume * h_rho(k, j, i);
          CHECK(h_volume_average(k, j, i) == Approx(5).epsilon(1e-6));
          CHECK(h_rho(k, j, i) > 0);
          out[0] += mass;
          out[1] += mass * h_mass_average(k, j, i);
          out[2] += volume * h_volume_average(k, j, i);
          out[3] += h_integral(k, j, i);
        }
      }
    }
    return out;
  };
  const auto initial = totals();
  ParArrayND<Real, VariableState> proposed("target px", 3, px.GetDim(3), px.GetDim(2),
                                           px.GetDim(1));
  proposed.DeepCopy(px);
  const int i = ib.s + 1, j = jb.s + 1, k = kb.s + 1;
  Kokkos::parallel_for(
      "Move interior vertex", Kokkos::RangePolicy<DevExecSpace>(0, 3),
      KOKKOS_LAMBDA(int d) {
        proposed(d, k, j, i) += Real{0.125} * (px(d, k, j, i + 1) - px(d, k, j, i));
      });
  REQUIRE(RezoneBlockInterior(state, proposed));
  const auto rezoned = totals();
  for (int n = 0; n < 4; ++n)
    CHECK(rezoned[n] == Approx(initial[n]).epsilon(1e-6));
  const auto target = proposed.GetHostMirrorAndCopy();
  const auto accepted = px.GetHostMirrorAndCopy();
  for (int d = 0; d < 3; ++d)
    CHECK(accepted(d, k, j, i) == target(d, k, j, i));

  Kokkos::parallel_for(
      "Propose invalid boundary motion", Kokkos::RangePolicy<DevExecSpace>(0, 1),
      KOKKOS_LAMBDA(int) { proposed(0, kb.s, jb.s, ib.s) += 1; });
  CHECK_FALSE(RezoneBlockInterior(state, proposed));
  const auto rejected = totals();
  for (int n = 0; n < 4; ++n)
    CHECK(rejected[n] == rezoned[n]);

  proposed.DeepCopy(px);
  Kokkos::parallel_for(
      "Propose an inverted interior cell", Kokkos::RangePolicy<DevExecSpace>(0, 3),
      KOKKOS_LAMBDA(int d) {
        proposed(d, k, j, i) += 8 * (px(d, k, j, i + 1) - px(d, k, j, i));
      });
  CHECK_FALSE(RezoneBlockInterior(state, proposed));
  const auto after_inversion = totals();
  for (int n = 0; n < 4; ++n)
    CHECK(after_inversion[n] == rezoned[n]);
}
