//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include <array>
#include <sstream>
#include <tuple>

#include <catch2/catch.hpp>

#include "application_input.hpp"
#include "coordinates/physical_coordinates.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_rezone.hpp"
#include "parameter_input.hpp"

namespace {
using namespace parthenon;
using namespace parthenon::geometry;

struct GhostCells {
  int previous = Globals::nghost;
  GhostCells() { Globals::nghost = 2; }
  ~GhostCells() { Globals::nghost = previous; }
};

void LoadInput(ParameterInput &pin, bool enable, std::array<int, 3> blocks = {1, 1, 1}) {
  std::stringstream input;
  input << "<parthenon/mesh>\n";
  for (int d = 0; d < 3; ++d)
    input << "nx" << d + 1 << " = " << 4 * blocks[d] << '\n';
  input << R"(x1min = 1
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
        << (enable ? "true\n" : "false\n") << R"(
<parthenon/meshblock>
nx1 = 4
nx2 = 4
nx3 = 4
)";
  pin.LoadFromStream(input);
}
} // namespace

TEST_CASE("Physical coordinates are enrolled and initialized on opt-in meshes",
          "[geometry][MPI]") {
  if (Globals::nranks != 1) return;
  const GhostCells ghosts;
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
          "[geometry][remap][MPI]") {
  if (Globals::nranks != 1) return;
  const GhostCells ghosts;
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

TEST_CASE("Mesh rezoning conserves across an owned block interface",
          "[geometry][remap][MPI][remap-seam]") {
  if (Globals::nranks > 2) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("seam_remap_test");
  pkg->AddField("rho", Metadata({Metadata::Cell, Metadata::RemapDensity}));
  pkg->AddField("tracer", Metadata({Metadata::Cell, Metadata::RemapMassWeighted}));
  pkg->AddField("uniform", Metadata({Metadata::Cell, Metadata::RemapVolumeWeighted}));
  pkg->AddField("integral", Metadata({Metadata::Cell, Metadata::RemapExtensive}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);

  std::vector<ParArrayND<Real, VariableState>> proposed;
  for (const auto &block : mesh.block_list) {
    auto &state = *block->meshblock_data.Get();
    auto px = GetPhysicalCoordinates(*block).nodes;
    auto &target = proposed.emplace_back("target seam px", 3, px.GetDim(3), px.GetDim(2),
                                         px.GetDim(1));
    target.DeepCopy(px);
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
    const bool left = block->boundary_flag[outer_x1] == BoundaryFlag::block;
    const int seam = left ? ib.e + 1 : ib.s;
    const int j = jb.s + 1, k = kb.s + 1;
    const auto rho = state.Get("rho").data;
    const auto tracer = state.Get("tracer").data;
    const auto uniform = state.Get("uniform").data;
    const auto integral = state.Get("integral").data;
    const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                       {kb.e + 1, jb.e + 1, ib.e + 1});
    Kokkos::parallel_for(
        "Initialize seam remap fields", cells, KOKKOS_LAMBDA(int k, int j, int i) {
          rho(k, j, i) = left ? 2 : 5;
          tracer(k, j, i) = left ? 1 : 4;
          uniform(k, j, i) = 3;
          integral(k, j, i) = left ? 7 : 9;
        });
    const auto moved = target;
    Kokkos::parallel_for(
        "Propose different copies of the seam vertex",
        Kokkos::RangePolicy<DevExecSpace>(0, 1),
        KOKKOS_LAMBDA(int) { moved(0, k, j, seam) += left ? Real{-0.01} : Real{0.02}; });
  }

  auto totals = [&]() {
    using Count = Kokkos::Array<Real, 5>;
    Count local{};
    for (const auto &block : mesh.block_list) {
      auto &state = *block->meshblock_data.Get();
      auto view = GetPhysicalCoordinates(*block);
      const auto px = view.nodes.GetHostMirrorAndCopy();
      const auto rho = state.Get("rho").data.GetHostMirrorAndCopy();
      const auto tracer = state.Get("tracer").data.GetHostMirrorAndCopy();
      const auto uniform = state.Get("uniform").data.GetHostMirrorAndCopy();
      const auto integral = state.Get("integral").data.GetHostMirrorAndCopy();
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      for (int k = kb.s; k <= kb.e; ++k) {
        for (int j = jb.s; j <= jb.e; ++j) {
          for (int i = ib.s; i <= ib.e; ++i) {
            const auto cell = LoadCell<3>(
                [&](int k, int j, int i) {
                  return Point{px(0, k, j, i), px(1, k, j, i), px(2, k, j, i)};
                },
                k, j, i);
            const Real volume = MeasureCell(cell, view.handedness).measure;
            const Real mass = volume * rho(k, j, i);
            CHECK(uniform(k, j, i) == Approx(3).epsilon(1e-6));
            local[0] += volume;
            local[1] += mass;
            local[2] += mass * tracer(k, j, i);
            local[3] += integral(k, j, i);
            if (block->boundary_flag[outer_x1] == BoundaryFlag::block) local[4] += mass;
          }
        }
      }
    }
#ifdef MPI_PARALLEL
    Count result{};
    PARTHENON_MPI_CHECK(MPI_Allreduce(local.data(), result.data(), local.size(),
                                      MPI_PARTHENON_REAL, MPI_SUM, MPI_COMM_WORLD));
    return result;
#else
    return local;
#endif
  };

  const auto initial = totals();
  Real expected = 0;
  for (int b = 0; b < mesh.block_list.size(); ++b) {
    const auto &block = *mesh.block_list[b];
    if (block.boundary_flag[inner_x1] != BoundaryFlag::block) continue;
    const auto target = proposed[b].GetHostMirrorAndCopy();
    const auto i = block.cellbounds.GetBoundsI(IndexDomain::interior).s;
    const auto j = block.cellbounds.GetBoundsJ(IndexDomain::interior).s + 1;
    const auto k = block.cellbounds.GetBoundsK(IndexDomain::interior).s + 1;
    expected = target(0, k, j, i);
  }
#ifdef MPI_PARALLEL
  PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &expected, 1, MPI_PARTHENON_REAL,
                                    MPI_SUM, MPI_COMM_WORLD));
#endif
  REQUIRE(RezoneMesh(mesh, proposed));
  const auto remapped = totals();
  for (int n = 0; n < 4; ++n)
    CHECK(remapped[n] == Approx(initial[n]).epsilon(1e-6));
  CHECK(remapped[4] > initial[4]);

  for (int b = 0; b < mesh.block_list.size(); ++b) {
    auto &block = *mesh.block_list[b];
    auto view = GetPhysicalCoordinates(block);
    const auto px = view.nodes.GetHostMirrorAndCopy();
    const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior);
    const bool left = block.boundary_flag[outer_x1] == BoundaryFlag::block;
    const auto j = block.cellbounds.GetBoundsJ(IndexDomain::interior).s + 1;
    const auto k = block.cellbounds.GetBoundsK(IndexDomain::interior).s + 1;
    CHECK(px(0, k, j, left ? ib.e + 1 : ib.s) == expected);
    proposed[b].DeepCopy(view.nodes);
    if (!left) {
      const auto target = proposed[b];
      Kokkos::parallel_for(
          "Invalidate one block proposal", Kokkos::RangePolicy<DevExecSpace>(0, 1),
          KOKKOS_LAMBDA(int) { target(0, k, j, ib.e + 1) += 1; });
    }
  }
  CHECK_FALSE(RezoneMesh(mesh, proposed));
  const auto rejected = totals();
  for (int n = 0; n < 5; ++n)
    CHECK(rejected[n] == Approx(remapped[n]));

  for (int b = 0; b < mesh.block_list.size(); ++b) {
    auto &block = *mesh.block_list[b];
    proposed[b].DeepCopy(GetPhysicalCoordinates(block).nodes);
    if (block.boundary_flag[inner_x1] == BoundaryFlag::block) {
      const auto i = block.cellbounds.GetBoundsI(IndexDomain::interior).s + 1;
      const auto j = block.cellbounds.GetBoundsJ(IndexDomain::interior).s + 1;
      const auto k = block.cellbounds.GetBoundsK(IndexDomain::interior).s + 1;
      const auto target = proposed[b];
      Kokkos::parallel_for(
          "Invert a cell on one block", Kokkos::RangePolicy<DevExecSpace>(0, 1),
          KOKKOS_LAMBDA(int) { target(0, k, j, i) += 8; });
    }
  }
  CHECK_FALSE(RezoneMesh(mesh, proposed));
  const auto after_inversion = totals();
  for (int n = 0; n < 5; ++n)
    CHECK(after_inversion[n] == Approx(remapped[n]));
}

TEST_CASE("Mesh rezoning uses one owner at an eight-block corner",
          "[geometry][remap][MPI][remap-seam]") {
  if (Globals::nranks > 8) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 2, 2});
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);

  auto corner = [](const MeshBlock &block) {
    const bool upper_i = block.boundary_flag[outer_x1] == BoundaryFlag::block;
    const bool upper_j = block.boundary_flag[outer_x2] == BoundaryFlag::block;
    const bool upper_k = block.boundary_flag[outer_x3] == BoundaryFlag::block;
    const auto &bounds = block.cellbounds;
    const auto ib = bounds.GetBoundsI(IndexDomain::interior);
    const auto jb = bounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = bounds.GetBoundsK(IndexDomain::interior);
    const bool owner =
        block.ownership(upper_i ? 1 : -1, upper_j ? 1 : -1, upper_k ? 1 : -1);
    return std::make_tuple(upper_k ? kb.e + 1 : kb.s, upper_j ? jb.e + 1 : jb.s,
                           upper_i ? ib.e + 1 : ib.s, owner);
  };
  std::vector<ParArrayND<Real, VariableState>> proposed;
  Real expected = 0;
  int owners = 0;
  for (const auto &ptr : mesh.block_list) {
    auto &block = *ptr;
    const auto [k, j, i, owner] = corner(block);
    auto px = GetPhysicalCoordinates(block).nodes;
    auto &target = proposed.emplace_back("target corner px", 3, px.GetDim(3),
                                         px.GetDim(2), px.GetDim(1));
    target.DeepCopy(px);
    const auto moved = target;
    const Real shift = Real{0.002} * (1 + block.gid);
    Kokkos::parallel_for(
        "Propose motion at the shared corner", Kokkos::RangePolicy<DevExecSpace>(0, 1),
        KOKKOS_LAMBDA(int) { moved(0, k, j, i) += shift; });
    if (owner) {
      ++owners;
      expected = target.GetHostMirrorAndCopy()(0, k, j, i);
    }
  }
#ifdef MPI_PARALLEL
  PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &expected, 1, MPI_PARTHENON_REAL,
                                    MPI_SUM, MPI_COMM_WORLD));
  PARTHENON_MPI_CHECK(
      MPI_Allreduce(MPI_IN_PLACE, &owners, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));
#endif
  REQUIRE(owners == 1);
  REQUIRE(RezoneMesh(mesh, proposed));
  for (const auto &ptr : mesh.block_list) {
    auto &block = *ptr;
    const auto [k, j, i, owner] = corner(block);
    auto px = GetPhysicalCoordinates(block).nodes;
    CHECK(px.GetHostMirrorAndCopy()(0, k, j, i) == expected);
  }
}

TEST_CASE("Fine corner remap conserves nodal integrals through repeated moves",
          "[geometry][remap][MPI][remap-nodal]") {
  const int transverse_blocks = GENERATE(1, 2);
  if (Globals::nranks > 2 * transverse_blocks * transverse_blocks) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, transverse_blocks, transverse_blocks});
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("nodal_remap_test");
  pkg->AddField("rho", Metadata({Metadata::Cell, Metadata::RemapDensity}));
  pkg->AddField("cell_integral", Metadata({Metadata::Cell, Metadata::RemapExtensive}));
  pkg->AddField("node_integral", Metadata({Metadata::Node, Metadata::RemapExtensive}));
  pkg->AddField("mass_average", Metadata({Metadata::Node, Metadata::RemapMassWeighted}));
  pkg->AddField("volume_average",
                Metadata({Metadata::Node, Metadata::RemapVolumeWeighted}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);

  using Fields = Kokkos::Array<Real, 5>;
  std::vector<ParArrayND<Real, VariableState>> proposed;
  for (const auto &block : mesh.block_list) {
    auto &state = *block->meshblock_data.Get();
    CHECK(state.Get(rezone_corner_mass_field).IsSet(Metadata::Fine));
    CHECK(state.Get(rezone_corner_mass_field).IsSet(Metadata::Restart));
    const auto px = GetPhysicalCoordinates(*block).nodes;
    auto &target = proposed.emplace_back("target nodal remap px", 3, px.GetDim(3),
                                         px.GetDim(2), px.GetDim(1));
    target.DeepCopy(px);
    const auto &bounds = block->cellbounds;
    const auto ib = bounds.GetBoundsI(IndexDomain::interior);
    const auto jb = bounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = bounds.GetBoundsK(IndexDomain::interior);
    const auto rho = state.Get("rho").data;
    const auto cell_integral = state.Get("cell_integral").data;
    const auto node_integral = state.Get("node_integral").data;
    const auto mass_average = state.Get("mass_average").data;
    const auto volume_average = state.Get("volume_average").data;
    const Real offset = block->boundary_flag[outer_x1] == BoundaryFlag::block ? 0 : 2;
    const Kokkos::MDRangePolicy<Kokkos::Rank<3>> nodes({kb.s, jb.s, ib.s},
                                                       {kb.e + 2, jb.e + 2, ib.e + 2});
    Kokkos::parallel_for(
        "Initialize corner remap fields", nodes, KOKKOS_LAMBDA(int k, int j, int i) {
          node_integral(k, j, i) = 1 + px(0, k, j, i);
          mass_average(k, j, i) = 2 + px(0, k, j, i) + px(1, k, j, i);
          volume_average(k, j, i) = 5;
          if (i <= ib.e && j <= jb.e && k <= kb.e) {
            rho(k, j, i) = 1 + offset + Real{0.125} * (j - jb.s);
            cell_integral(k, j, i) = 3 + i - ib.s;
          }
        });
  }

  // Seed the corner masses and capture the integrated cell and dual-node state.
  REQUIRE(RezoneMesh(mesh, proposed));
  auto totals = [&]() {
    Fields local{};
    for (const auto &block : mesh.block_list) {
      auto &state = *block->meshblock_data.Get();
      auto view = GetPhysicalCoordinates(*block);
      const auto px = view.nodes.GetHostMirrorAndCopy();
      const auto rho = state.Get("rho").data.GetHostMirrorAndCopy();
      const auto cell_integral = state.Get("cell_integral").data.GetHostMirrorAndCopy();
      const auto node_integral = state.Get("node_integral").data.GetHostMirrorAndCopy();
      const auto mass_average = state.Get("mass_average").data.GetHostMirrorAndCopy();
      const auto volume_average = state.Get("volume_average").data.GetHostMirrorAndCopy();
      const auto mass = state.Get(rezone_corner_mass_field).data.GetHostMirrorAndCopy();
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      const auto &fine = block->GetCellBounds(CellLevel::fine);
      const auto fi = fine.GetBoundsI(IndexDomain::interior).s;
      const auto fj = fine.GetBoundsJ(IndexDomain::interior).s;
      const auto fk = fine.GetBoundsK(IndexDomain::interior).s;
      auto node = [&](int k, int j, int i) {
        return Point{px(0, k, j, i), px(1, k, j, i), px(2, k, j, i)};
      };

      for (int k = kb.s; k <= kb.e + 1; ++k) {
        for (int j = jb.s; j <= jb.e + 1; ++j) {
          for (int i = ib.s; i <= ib.e + 1; ++i) {
            CHECK(volume_average(k, j, i) == Approx(5).epsilon(1e-6));
            if (block->ownership((i == ib.e + 1) - (i == ib.s),
                                 (j == jb.e + 1) - (j == jb.s),
                                 (k == kb.e + 1) - (k == kb.s))) {
              local[0] += node_integral(k, j, i);
            }
            if (i > ib.e || j > jb.e || k > kb.e) continue;
            const auto cell = LoadCell<3>(node, k, j, i);
            Real cell_mass = 0;
            for (int b = 0; b < 8; ++b) {
              const int di = b & 1, dj = (b >> 1) & 1, dk = b >> 2;
              const Real weight = mass(fk + 2 * (k - kb.s) + dk, fj + 2 * (j - jb.s) + dj,
                                       fi + 2 * (i - ib.s) + di);
              const auto child = CornerCell(cell, b);
              const auto centers = CornerFanCenters(child, b);
              const Real volume =
                  MeasureCell(child, centers.cell, centers.faces, view.handedness)
                      .measure;
              local[1] += weight * mass_average(k + dk, j + dj, i + di);
              local[2] += volume * volume_average(k + dk, j + dj, i + di);
              cell_mass += weight;
            }
            CHECK(cell_mass ==
                  Approx(MeasureCell(cell, view.handedness).measure * rho(k, j, i))
                      .epsilon(1e-6));
            local[3] += cell_mass;
            local[4] += cell_integral(k, j, i);
          }
        }
      }
    }
#ifdef MPI_PARALLEL
    Fields global{};
    PARTHENON_MPI_CHECK(MPI_Allreduce(local.data(), global.data(), local.size(),
                                      MPI_PARTHENON_REAL, MPI_SUM, MPI_COMM_WORLD));
    return global;
#else
    return local;
#endif
  };

  const auto initial = totals();
  for (const Real shift : {Real{0.017}, Real{-0.008}}) {
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      auto &block = *mesh.block_list[b];
      auto &target = proposed[b];
      target.DeepCopy(GetPhysicalCoordinates(block).nodes);
      const auto &bounds = block.cellbounds;
      const auto ib = bounds.GetBoundsI(IndexDomain::interior);
      const bool left = block.boundary_flag[outer_x1] == BoundaryFlag::block;
      const int seam = left ? ib.e + 1 : ib.s;
      const auto jb = bounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = bounds.GetBoundsK(IndexDomain::interior);
      const int j = transverse_blocks == 1                                 ? jb.s + 1
                    : block.boundary_flag[outer_x2] == BoundaryFlag::block ? jb.e + 1
                                                                           : jb.s;
      const int k = transverse_blocks == 1                                 ? kb.s + 1
                    : block.boundary_flag[outer_x3] == BoundaryFlag::block ? kb.e + 1
                                                                           : kb.s;
      const auto moved = target;
      Kokkos::parallel_for(
          "Move nodal-remap seam", Kokkos::RangePolicy<DevExecSpace>(0, 1),
          KOKKOS_LAMBDA(int) { moved(0, k, j, seam) += shift; });
    }
    REQUIRE(RezoneMesh(mesh, proposed));
    const auto remapped = totals();
    for (int n = 0; n < initial.size(); ++n)
      CHECK(remapped[n] == Approx(initial[n]).epsilon(1e-6));
  }
}
