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
#include "bvals/comms/bvals_in_one.hpp"
#include "coordinates/physical_coordinates.hpp"
#include "interface/swarm.hpp"
#include "interface/swarm_container.hpp"
#include "interface/update.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "mesh/mesh_rezone.hpp"
#include "mesh/mesh_rezone_corners.hpp"
#include "mesh/mesh_rezone_exchange.hpp"
#include "pack/default_names.hpp"

#include "parameter_input.hpp"
#include "tasks/tasks.hpp"

#ifdef ENABLE_HDF5
#include <chrono>
#include <filesystem>

#include "outputs/outputs.hpp"
#include "outputs/outputs_package.hpp"
#include "outputs/restart_hdf5.hpp"
#include "parthenon_manager.hpp"
#endif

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

void MoveMixedFace(const MeshBlock &block, const ParArrayND<Real, VariableState> &target,
                   int transverse_blocks, Real shift) {
  const auto coords = block.coords;
  const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior);
  const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior);
  const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior);
  const auto moved = target;
  Kokkos::parallel_for(
      "Move a coarse/fine face through its common simplex map",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                             {kb.e + 2, jb.e + 2, ib.e + 2}),
      KOKKOS_LAMBDA(int k, int j, int i) {
        const Point reference{8 * (coords.Xf<X1DIR>(i) - 1),
                              8 * transverse_blocks * (coords.Xf<X2DIR>(j) - Real{0.25}),
                              4 * transverse_blocks * (coords.Xf<X3DIR>(k) - Real{0.5})};
        const Point base{Kokkos::floor(reference[0]), Kokkos::floor(reference[1]),
                         Kokkos::floor(reference[2])};
        const auto displacement = LoadCell<3>(
            [&](int z, int y, int x) {
              const bool moved_corner = base[0] + x == 4 &&
                                        base[1] + y == 2 * transverse_blocks &&
                                        base[2] + z == 2 * transverse_blocks;
              return Point{moved_corner ? shift : Real{0}, 0, 0};
            },
            0, 0, 0);
        moved(0, k, j, i) += MapCellPoint(displacement, reference - base)[0];
      });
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

TEST_CASE("Swept faces transfer cell-centered fields across a moving AMR interface",
          "[geometry][remap][MPI][remap-nodal]") {
  if (Globals::nranks > 2 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetString("parthenon/mesh", "refinement", "static");
  constexpr char refined[] = "parthenon/static_refinement0";
  pin.SetInteger(refined, "level", 1);
  pin.SetReal(refined, "x1min", 1.01);
  pin.SetReal(refined, "x1max", 1.49);
  pin.SetReal(refined, "x2min", 0.25);
  pin.SetReal(refined, "x2max", 0.75);
  pin.SetReal(refined, "x3min", 0.5);
  pin.SetReal(refined, "x3max", 1.5);
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("cell_sweep_amr_test");
  const std::array<std::string, 4> names{"rho", "integral", "vol_avg", "mass_avg"};
  const std::array<MetadataFlag, 4> policies{
      Metadata::RemapDensity, Metadata::RemapExtensive, Metadata::RemapVolumeWeighted,
      Metadata::RemapMassWeighted};
  for (int f = 0; f < names.size(); ++f)
    pkg->AddField(names[f], Metadata({Metadata::Cell, policies[f]}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  auto totals = [&](bool initialize) {
    std::array<Real, 5> result{};
    for (const auto &block : mesh.block_list) {
      const auto state = block->meshblock_data.Get();
      const auto view = GetPhysicalCoordinates(*block);
      const bool fine = view.inherited_fan;
      const auto density = state->GetVarPtr(names[0])->data;
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      for (int f = 0; f < names.size(); ++f) {
        const auto field = state->GetVarPtr(names[f])->data;
        Real sum = 0;
        Kokkos::parallel_reduce(
            "Integrate cell fields on a moving AMR mesh", cells,
            KOKKOS_LAMBDA(int k, int j, int i, Real &value) {
              const Real volume = view.Cell<3>(k, j, i).measure;
              if (initialize) {
                field(k, j, i) =
                    f == 1 ? (fine ? 7 : 3) * volume : (fine ? 2 + f : 1 + f);
              }
              const Real weight = f == 1 ? 1 : (f == 3 ? density(k, j, i) : 1) * volume;
              value += field(k, j, i) * weight;
            },
            sum);
        result[f] += sum;
        if (f == 0 && !fine) result[4] += sum;
      }
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, result.data(), result.size(),
                                      MPI_PARTHENON_REAL, MPI_SUM, MPI_COMM_WORLD));
#endif
    return result;
  };
  const auto initial = totals(true);
  for (const Real shift : {Real{-0.02}, Real{0.01}}) {
    std::vector<ParArrayND<Real, VariableState>> proposed;
    for (const auto &block : mesh.block_list) {
      const auto src = GetPhysicalCoordinates(*block).nodes;
      auto &target = proposed.emplace_back("moving cell AMR geometry", 3, src.GetDim(3),
                                           src.GetDim(2), src.GetDim(1));
      target.DeepCopy(src);
      MoveMixedFace(*block, target, 1, shift);
    }
    REQUIRE(RezoneMesh(mesh, proposed));
    const auto result = totals(false);
    for (int f = 0; f < names.size(); ++f)
      CHECK(result[f] == Approx(initial[f]).epsilon(2e-6));
    CHECK(result[4] > initial[4]);
  }
}

TEST_CASE("Rezone embedded one- and two-dimensional AMR meshes",
          "[geometry][remap][MPI][remap-seam]") {
  if (Globals::nranks > 2) return;
  const int ndim = GENERATE(1, 2);
  const bool nodal = GENERATE(false, true);
  CAPTURE(ndim, nodal);
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  for (int d = ndim + 1; d <= 3; ++d) {
    pin.SetInteger("parthenon/mesh", "nx" + std::to_string(d), 1);
    pin.SetInteger("parthenon/meshblock", "nx" + std::to_string(d), 1);
  }
  pin.SetString("parthenon/mesh", "refinement", "static");
  constexpr char refined[] = "parthenon/static_refinement0";
  pin.SetInteger(refined, "level", 1);
  pin.SetReal(refined, "x1min", 1.01);
  pin.SetReal(refined, "x1max", 1.49);
  pin.SetReal(refined, "x2min", 0.25);
  pin.SetReal(refined, "x2max", 0.75);
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("embedded_rezone_test");
  pkg->AddField("rho", Metadata({Metadata::Cell, Metadata::RemapDensity}));
  pkg->AddField("integral", Metadata({Metadata::Cell, Metadata::RemapExtensive}));
  if (nodal)
    pkg->AddField("average", Metadata({Metadata::Node, Metadata::RemapMassWeighted}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  REQUIRE(mesh.nbtotal == (1 << ndim) + 1);
  std::vector<ParArrayND<Real, VariableState>> proposed;
  for (const auto &block : mesh.block_list) {
    const auto state = block->meshblock_data.Get();
    const auto view = GetPhysicalCoordinates(*block);
    const auto px = view.nodes;
    const auto coord = block->coords;
    const auto ni = block->cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
    const auto nj = block->cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
    auto &target = proposed.emplace_back("embedded px proposal", 3, px.GetDim(3),
                                         px.GetDim(2), px.GetDim(1));
    const Kokkos::MDRangePolicy<Kokkos::Rank<3>> all_nodes(
        {0, 0, 0}, {px.GetDim(3), px.GetDim(2), px.GetDim(1)});
    Kokkos::parallel_for(
        "Place mesh vertices in an embedded plane", all_nodes,
        KOKKOS_LAMBDA(int k, int j, int i) {
          const Real x = coord.Xf<X1DIR>(i);
          const Real y = ndim == 2 ? coord.Xf<X2DIR>(j) : 0;
          const Point point{x, y, x / 4 + y / 2};
          const Point ref{8 * (x - 1), ndim == 2 ? 8 * (y - Real{0.25}) : 0, 0};
          const Point base{Kokkos::floor(ref[0]), Kokkos::floor(ref[1]), 0};
          auto value = [&](int, int q, int p) {
            return Point{
                (base[0] + p == 4 && (ndim == 1 || base[1] + q == 2)) ? -Real{0.02} : 0,
                0, 0};
          };
          const bool active_x = i >= ni.s && i <= ni.e && x > 1 && x < 2;
          const bool active_y =
              j >= nj.s && j <= nj.e && (ndim == 1 || (y > Real{0.25} && y < Real{0.75}));
          Real displacement = 0;
          if (active_x && active_y) {
            displacement = ndim == 2
                               ? MapCellPoint(LoadCell<2>(value, 0, 0, 0), ref - base)[0]
                               : MapCellPoint(LoadCell<1>(value, 0, 0, 0), ref - base)[0];
          }
          for (int d = 0; d < 3; ++d)
            px(d, k, j, i) = point[d];
          target(0, k, j, i) = x + displacement;
          target(1, k, j, i) = y;
          target(2, k, j, i) = point[2] + displacement / 4;
        });
    if (nodal) Kokkos::deep_copy(state->Get("average").data.KokkosView(), Real{9});
  }

  auto totals = [&](bool initialize) {
    std::array<Real, 3> sum{};
    for (const auto &block : mesh.block_list) {
      const auto state = block->meshblock_data.Get();
      const auto view = GetPhysicalCoordinates(*block);
      const auto rho = state->Get("rho").data;
      const auto integral = state->Get("integral").data;
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      if (initialize) {
        Kokkos::parallel_for(
            "Initialize embedded remap fields", cells,
            KOKKOS_LAMBDA(int k, int j, int i) {
              const Real volume = ndim == 2 ? view.Cell<2>(k, j, i).measure
                                            : view.Cell<1>(k, j, i).measure;
              rho(k, j, i) = view.inherited_fan ? 2 : 1;
              integral(k, j, i) = 3 * rho(k, j, i) * volume;
            });
      }
      Real mass = 0, amount = 0;
      Kokkos::parallel_reduce(
          "Check conservation on embedded mesh", cells,
          KOKKOS_LAMBDA(int k, int j, int i, Real &m, Real &q) {
            const Real volume =
                ndim == 2 ? view.Cell<2>(k, j, i).measure : view.Cell<1>(k, j, i).measure;
            m += rho(k, j, i) * volume;
            q += integral(k, j, i);
          },
          mass, amount);
      sum[0] += mass;
      sum[1] += amount;
      if (!view.inherited_fan) sum[2] += mass;
      if (nodal && !initialize) {
        const auto average = state->Get("average").data.GetHostMirrorAndCopy();
        for (int j = jb.s; j <= jb.e + (ndim == 2); ++j)
          for (int i = ib.s; i <= ib.e + 1; ++i)
            CHECK(average(kb.s, j, i) == Approx(9));
      }
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, sum.data(), sum.size(),
                                      MPI_PARTHENON_REAL, MPI_SUM, MPI_COMM_WORLD));
#endif
    return sum;
  };
  const auto initial = totals(true);
  auto move_off_surface = [&](Real displacement) {
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      const auto &block = *mesh.block_list[b];
      if (block.gid != 0) continue;
      const auto &shape = block.cellbounds;
      const int i = shape.GetBoundsI(IndexDomain::interior).s + 1;
      const int j = shape.GetBoundsJ(IndexDomain::interior).s + (ndim == 2);
      const auto target = proposed[b];
      Kokkos::parallel_for(
          "Move a vertex out of the embedded surface", 1,
          KOKKOS_LAMBDA(int) { target(2, 0, j, i) += displacement; });
    }
  };
  move_off_surface(Real{0.01});
  REQUIRE_FALSE(RezoneMesh(mesh, proposed));
  move_off_surface(Real{-0.01});
  REQUIRE(RezoneMesh(mesh, proposed));
  const auto result = totals(false);
  CHECK(result[0] == Approx(initial[0]).epsilon(2e-6));
  CHECK(result[1] == Approx(initial[1]).epsilon(2e-6));
  CHECK(result[2] > initial[2]);
}

TEST_CASE("Fine corner remap conserves nodal integrals through repeated moves",
          "[geometry][remap][MPI][remap-nodal]") {
  const int transverse_blocks = GENERATE(1, 2);
  const int refinement_case = GENERATE(0, 1, 2, 3);
  const bool refined = refinement_case > 0;
  const bool mixed = refinement_case >= 2;
  const bool normal_motion = refinement_case == 3;
  CAPTURE(transverse_blocks, refinement_case);
  if (Globals::nranks > 2 * transverse_blocks * transverse_blocks) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, transverse_blocks, transverse_blocks});
  if (refined) {
    pin.SetString("parthenon/mesh", "refinement", "static");
    constexpr char region[] = "parthenon/static_refinement0";
    pin.SetInteger(region, "level", 1);
    pin.SetReal(region, "x1min", 1);
    pin.SetReal(region, "x1max", mixed ? Real{1.49} : Real{2});
    pin.SetReal(region, "x2min", 0.25);
    pin.SetReal(region, "x2max", 0.75);
    pin.SetReal(region, "x3min", 0.5);
    pin.SetReal(region, "x3max", 1.5);
  }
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
  REQUIRE(mesh.nbtotal == (mixed     ? 9
                           : refined ? 16
                                     : 2) *
                              transverse_blocks * transverse_blocks);
  if (refined) mesh.Initialize(false, &pin, &app);

  // Sum the cell and dual-node integrals in double precision on the host so
  // the verification measures remap error even for single-precision fields.
  using Fields = Kokkos::Array<double, 5>;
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

  auto move_coarse_face = [&](bool current, Real displacement) {
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      const auto &block = *mesh.block_list[b];
      if (block.loc.level() > mesh.GetRootLevel()) continue;
      const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior);
      const auto moved =
          current ? GetPhysicalCoordinates(*mesh.block_list[b]).nodes : proposed[b];
      Kokkos::parallel_for(
          "Propose a displacement at a coarse/fine interface", 1,
          KOKKOS_LAMBDA(int) { moved(0, kb.s + 1, jb.s + 1, ib.s) += displacement; });
    }
  };
  if (mixed) {
    auto copy_positions = [&]() {
      for (int b = 0; b < mesh.block_list.size(); ++b)
        proposed[b].DeepCopy(GetPhysicalCoordinates(*mesh.block_list[b]).nodes);
    };
    move_coarse_face(false, Real{0.01});
    REQUIRE_FALSE(RezoneMesh(mesh, proposed));
    move_coarse_face(true, Real{0.01});
    copy_positions();
    REQUIRE_FALSE(RezoneMesh(mesh, proposed));
    move_coarse_face(true, Real{-0.01});
    copy_positions();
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
            const int inherited = view.InheritedCorner<3>(k, j, i);
            double cell_mass = 0;
            for (int b = 0; b < 8; ++b) {
              const int di = b & 1, dj = (b >> 1) & 1, dk = b >> 2;
              const Real weight = mass(fk + 2 * (k - kb.s) + dk, fj + 2 * (j - jb.s) + dj,
                                       fi + 2 * (i - ib.s) + di);
              const auto child = CornerCell(cell, b, inherited);
              const auto centers = CornerFanCenters(child, b);
              const Real volume =
                  MeasureCell(child, centers.cell, centers.faces, view.handedness)
                      .measure;
              local[1] +=
                  static_cast<double>(weight) * mass_average(k + dk, j + dj, i + di);
              local[2] +=
                  static_cast<double>(volume) * volume_average(k + dk, j + dj, i + di);
              cell_mass += weight;
            }
            const Real cell_volume =
                inherited < 0
                    ? MeasureCell(cell, view.handedness).measure
                    : MeasureRefinedCell(cell, inherited, view.handedness).measure;
            CHECK(cell_mass == Approx(cell_volume * rho(k, j, i)).epsilon(1e-6));
            local[3] += cell_mass;
            local[4] += cell_integral(k, j, i);
          }
        }
      }
    }
#ifdef MPI_PARALLEL
    Fields global{};
    PARTHENON_MPI_CHECK(MPI_Allreduce(local.data(), global.data(), local.size(),
                                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
    return global;
#else
    return local;
#endif
  };

  const auto initial = totals();
  // The azimuthal cells in the spherical chart narrow toward the pole.
  constexpr Real step_scale = IsCoord<UniformSpherical>() ? Real{0.25} : Real{1};
  for (const Real shift : {step_scale * Real{0.017}, step_scale * Real{-0.008}}) {
    CAPTURE(shift);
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
      if (normal_motion) {
        MoveMixedFace(block, target, transverse_blocks, shift);
        const auto &box = block.block_size;
        if (block.loc.level() > mesh.GetRootLevel() && box.xmax(X1DIR) == Real{1.5} &&
            box.xmin(X2DIR) <= Real{0.5} && box.xmax(X2DIR) >= Real{0.5} &&
            box.xmin(X3DIR) <= Real{1} && box.xmax(X3DIR) >= Real{1}) {
          const auto moved = target;
          Kokkos::parallel_for(
              "Displace a proposed hanging vertex from the inherited face", 1,
              KOKKOS_LAMBDA(int) {
                moved(1, kb.s + 1, jb.s + 1, ib.e + 1) += Real{0.002};
              });
        }
        continue;
      }
      if (refined) {
        const auto coords = block.coords;
        const auto moved = target;
        const Real x = mixed ? Real{1.25} : Real{1.5};
        Kokkos::parallel_for(
            "Move refined nodal-remap seam",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                   {kb.e + 2, jb.e + 2, ib.e + 2}),
            KOKKOS_LAMBDA(int k, int j, int i) {
              if (coords.Xf<X1DIR>(i) == x && coords.Xf<X2DIR>(j) == Real{0.5} &&
                  coords.Xf<X3DIR>(k) == Real{1}) {
                moved(0, k, j, i) += shift;
              }
            });
        if (mixed && IsCoord<UniformCartesian>() &&
            block.loc.level() > mesh.GetRootLevel() &&
            block.block_size.xmax(X1DIR) == Real{1.5}) {
          Kokkos::parallel_for(
              "Slide a hanging vertex along its planar coarse/fine face", 1,
              KOKKOS_LAMBDA(int) { moved(1, kb.s + 1, jb.s + 1, ib.e + 1) += shift; });
        }
        continue;
      }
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
    if (mixed && IsCoord<UniformCartesian>()) {
      for (int b = 0; b < mesh.block_list.size(); ++b) {
        auto &block = *mesh.block_list[b];
        if (block.loc.level() == mesh.GetRootLevel() ||
            block.block_size.xmax(X1DIR) != Real{1.5})
          continue;
        auto view = GetPhysicalCoordinates(block);
        const auto [i, j, k] = view.interior_start;
        const int face = i + block.block_size.nx(X1DIR);
        const int component = normal_motion ? 0 : 1;
        CHECK(view.nodes.GetHostMirrorAndCopy()(component, k + 1, j + 1, face) ==
              Approx(proposed[b].GetHostMirrorAndCopy()(component, k + 1, j + 1, face)));
        if (normal_motion) {
          CHECK(view.nodes.GetHostMirrorAndCopy()(1, k + 1, j + 1, face) ==
                Approx(block.coords.Xf<X2DIR>(j + 1)));
        }
      }
    }
    const auto remapped = totals();
    for (int n = 0; n < initial.size(); ++n) {
      CAPTURE(n);
      CHECK(remapped[n] == Approx(initial[n]).epsilon(1e-6));
    }
  }
}

TEST_CASE("AMR transfers and synchronizes warped physical vertices",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetString("parthenon/mesh", "refinement", "adaptive");
  pin.SetInteger("parthenon/mesh", "numlevel", 3);
  pin.SetInteger("parthenon/mesh", "derefine_count", 1);
  // The second-level block starts on an odd parent-cell index in x2.
  pin.SetInteger("parthenon/mesh", "nx2", 6);
  pin.SetInteger("parthenon/meshblock", "nx2", 6);
  Packages_t packages;
  auto fluid = std::make_shared<StateDescriptor>("physical_amr_test");
  const std::array<std::string, 4> fields{"integral", "average", "rho", "tracer"};
  const std::array<MetadataFlag, 4> policies{
      Metadata::RemapExtensive, Metadata::RemapVolumeWeighted, Metadata::RemapDensity,
      Metadata::RemapMassWeighted};
  for (int f = 0; f < fields.size(); ++f) {
    std::vector<MetadataFlag> flags{Metadata::Cell, Metadata::Independent,
                                    Metadata::FillGhost, policies[f]};
    if (f == 1) {
      flags.push_back(Metadata::WithFluxes);
      flags.push_back(Metadata::PhysicalFlux);
    }
    fluid->AddField(fields[f], Metadata(flags));
  }
  fluid->AddField("corner_mass",
                  Metadata({Metadata::Cell, Metadata::Fine, Metadata::RemapExtensive}));
  const std::array<std::string, 3> nodal_fields{"node_integral", "node_average",
                                                "node_tracer"};
  const std::array<MetadataFlag, 3> nodal_policies{Metadata::RemapExtensive,
                                                   Metadata::RemapVolumeWeighted,
                                                   Metadata::RemapMassWeighted};
  for (int f = 0; f < nodal_fields.size(); ++f)
    fluid->AddField(nodal_fields[f], Metadata({Metadata::Node, Metadata::Independent,
                                               Metadata::FillGhost, nodal_policies[f]}));
  packages.Add(fluid);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  auto warp = KOKKOS_LAMBDA(Real x, Real y, Real z) {
    return Point{x + Real{0.25} * y * z, y + Real{0.125} * x * z,
                 z + Real{0.125} * x * y};
  };
  for (const auto &block : mesh.block_list) {
    auto px = GetPhysicalCoordinates(*block).nodes;
    const auto coords = block->coords;
    const Kokkos::MDRangePolicy<Kokkos::Rank<3>> vertices(
        {0, 0, 0}, {px.GetDim(3), px.GetDim(2), px.GetDim(1)});
    Kokkos::parallel_for(
        "Set warped root AMR vertices", vertices, KOKKOS_LAMBDA(int k, int j, int i) {
          const auto p =
              warp(coords.Xf<X1DIR>(i), coords.Xf<X2DIR>(j), coords.Xf<X3DIR>(k));
          for (int d = 0; d < 3; ++d)
            px(d, k, j, i) = p[d];
        });
  }
  auto set_fields = [&](bool varying) {
    for (const auto &block : mesh.block_list) {
      auto state = block->meshblock_data.Get();
      const auto view = GetPhysicalCoordinates(*block);
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      for (int f = 0; f < fields.size(); ++f) {
        const auto field = state->GetVarPtr(fields[f])->data;
        Kokkos::parallel_for(
            "Set physical AMR field", cells, KOKKOS_LAMBDA(int k, int j, int i) {
              const Real offset = varying ? Real{0.2} * (i + 2 * j + 3 * k) : 0;
              const Real volume = f == 0 ? view.Cell<3>(k, j, i).measure : 1;
              field(k, j, i) = (2 + f + offset) * volume;
            });
      }
    }
  };
  auto corner_mass = [&](bool initialize) {
    Real total = 0;
    for (const auto &block : mesh.block_list) {
      const auto state = block->meshblock_data.Get();
      const auto mass = state->GetVarPtr("corner_mass")->data;
      const auto view = GetPhysicalCoordinates(*block);
      const auto &fine = block->GetCellBounds(CellLevel::fine);
      const parthenon::geometry::detail::CornerIndex map(block->cellbounds, fine);
      const auto ib = fine.GetBoundsI(IndexDomain::interior);
      const auto jb = fine.GetBoundsJ(IndexDomain::interior);
      const auto kb = fine.GetBoundsK(IndexDomain::interior);
      Real error = 0;
      Kokkos::parallel_reduce(
          "Check transferred physical corner masses",
          Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                 {kb.e + 1, jb.e + 1, ib.e + 1}),
          KOKKOS_LAMBDA(int k, int j, int i, Real &sum) {
            const auto xyz = map.Parent({k, j, i});
            const int child = map.ChildBits({k, j, i});
            const auto parent = LoadCell<3>(view, xyz[0], xyz[1], xyz[2]);
            const int corner = view.InheritedCorner<3>(xyz[0], xyz[1], xyz[2]);
            const auto cell = CornerCell(parent, child, corner);
            const Real exact =
                6 * MeasureRefinedCell(cell, child, view.handedness).measure;
            if (initialize) {
              mass(k, j, i) = exact;
            } else {
              sum += Kokkos::abs(mass(k, j, i) - exact);
            }
          },
          error);
      total += error;
    }
    return total;
  };
  corner_mass(true);
  set_fields(false);
  for (const auto &block : mesh.block_list) {
    const auto state = block->meshblock_data.Get();
    const auto coords = block->coords;
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
    for (int f = 0; f < nodal_fields.size(); ++f) {
      const auto data = state->GetVarPtr(nodal_fields[f])->data;
      Kokkos::parallel_for(
          "Initialize nodal AMR test field",
          Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                 {kb.e + 1, jb.e + 1, ib.e + 1}),
          KOKKOS_LAMBDA(int k, int j, int i) {
            data(k, j, i) =
                1 + f + coords.Xf<X1DIR>(i) + coords.Xf<X2DIR>(j) + coords.Xf<X3DIR>(k);
          });
    }
  }
  mesh.Initialize(false, &pin, &app);

  auto expected = [&](Real x, Real y, Real z) {
    const Point reference{8 * (x - 1), 12 * (y - Real{0.25}), 4 * (z - Real{0.5})};
    const Point base{std::floor(reference[0]), std::floor(reference[1]),
                     std::floor(reference[2])};
    const auto parent = LoadCell<3>(
        [&](int k, int j, int i) {
          return warp(1 + Real{0.125} * (base[0] + i), Real{0.25} + (base[1] + j) / 12,
                      Real{0.5} + Real{0.25} * (base[2] + k));
        },
        0, 0, 0);
    return MapCellPoint(parent, reference - base);
  };

  auto verify = [&]() {
    Real volume = 0;
    for (const auto &block : mesh.block_list) {
      auto view = GetPhysicalCoordinates(*block);
      const auto px = view.nodes.GetHostMirrorAndCopy();
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      // Include the first x ghost plane on both sides as well as shared and hanging
      // nodes.
      for (int k = kb.s; k <= kb.e + 1; ++k) {
        for (int j = jb.s; j <= jb.e + 1; ++j) {
          for (int i = ib.s - 1; i <= ib.e + 2; ++i) {
            const auto point =
                expected(block->coords.Xf<X1DIR>(i), block->coords.Xf<X2DIR>(j),
                         block->coords.Xf<X3DIR>(k));
            // The physical boundary extension is linear from the last interior segment.
            // In the warped chart these particular boundary x segments are straight.
            for (int d = 0; d < 3; ++d)
              CHECK(px(d, k, j, i) == Approx(point[d]).margin(2e-6));
          }
        }
      }

      Kokkos::View<Real, DevMemSpace> block_volume("AMR physical volume");
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      Kokkos::parallel_reduce(
          "Measure px AMR volume", cells,
          KOKKOS_LAMBDA(int k, int j, int i, Real &sum) {
            sum += view.Cell<3>(k, j, i).measure;
          },
          block_volume);
      volume += Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), block_volume)();
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &volume, 1, MPI_PARTHENON_REAL,
                                      MPI_SUM, MPI_COMM_WORLD));
#endif
    return volume;
  };

  auto field_totals = [&](bool check_extensive) {
    std::array<Real, 4> totals{};
    for (const auto &block : mesh.block_list) {
      auto state = block->meshblock_data.Get();
      const auto density = state->GetVarPtr("rho")->data;
      const auto view = GetPhysicalCoordinates(*block);
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      for (int f = 0; f < fields.size(); ++f) {
        const auto field = state->GetVarPtr(fields[f])->data;
        Real sum = 0;
        Kokkos::parallel_reduce(
            "Integrate physical AMR field", cells,
            KOKKOS_LAMBDA(int k, int j, int i, Real &value) {
              const Real volume =
                  f > 0 || check_extensive ? view.Cell<3>(k, j, i).measure : 1;
              Real q = field(k, j, i);
              if (f > 0) q *= volume;
              if (f == 3) q *= density(k, j, i);
              if (f == 0 && check_extensive) q = Kokkos::abs(q - 2 * volume);
              value += q;
            },
            sum);
        if (f == 0 && check_extensive) {
          CHECK(sum == Approx(0).margin(2e-6));
        } else {
          totals[f] += sum;
        }
      }
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, totals.data(), 4, MPI_PARTHENON_REAL,
                                      MPI_SUM, MPI_COMM_WORLD));
#endif
    return totals;
  };
  auto check_totals = [&](const auto &before, bool check_extensive) {
    const auto after = field_totals(check_extensive);
    for (int f = 0; f < fields.size(); ++f)
      CHECK(after[f] == Approx(before[f]).epsilon(2e-6));
  };

  auto nodal_totals = [&](bool saved_mass) {
    using Exchange = parthenon::geometry::detail::RezoneExchange;
    using parthenon::geometry::detail::FieldArray;
    std::vector<FieldArray> copies;
    for (const auto &block : mesh.block_list) {
      const auto node = block->meshblock_data.Get()->GetVarPtr("node_integral")->data;
      auto &count = copies.emplace_back("Duplicate nodal copies", node.GetDim(3),
                                        node.GetDim(2), node.GetDim(1));
      Kokkos::deep_copy(count.KokkosView(), Real{1});
    }
    Exchange(mesh, Exchange::Interfaces::shared_nodes).SumSharedNodes(copies);
    std::array<Real, 3> totals{};
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      auto &block = *mesh.block_list[b];
      const auto state = block.meshblock_data.Get();
      const auto num_copies = copies[b];
      const auto field = state->GetVarPtr("node_integral")->data;
      const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
      const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
      const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
      Real nodal_integral = 0;
      Kokkos::parallel_reduce(
          "Sum unique physical AMR nodal integrals",
          Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                 {kb.e + 1, jb.e + 1, ib.e + 1}),
          KOKKOS_LAMBDA(int k, int j, int i, Real &sum) {
            sum += field(k, j, i) / num_copies(k, j, i);
          },
          nodal_integral);
      totals[0] += nodal_integral;

      const auto rho = state->GetVarPtr("rho")->data;
      const auto mass = state->GetVarPtr(rezone_corner_mass_field)->data;
      const auto &fine = block.GetCellBounds(CellLevel::fine);
      const parthenon::geometry::detail::CornerIndex map(block.cellbounds, fine);
      const auto view = GetPhysicalCoordinates(block);
      const auto fi = fine.GetBoundsI(IndexDomain::interior);
      const auto fj = fine.GetBoundsJ(IndexDomain::interior);
      const auto fk = fine.GetBoundsK(IndexDomain::interior);
      for (int f = 1; f < nodal_fields.size(); ++f) {
        const auto average = state->GetVarPtr(nodal_fields[f])->data;
        Real integral = 0;
        Kokkos::parallel_reduce(
            "Integrate physical AMR nodal average",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({fk.s, fj.s, fi.s},
                                                   {fk.e + 1, fj.e + 1, fi.e + 1}),
            KOKKOS_LAMBDA(int k, int j, int i, Real &sum) {
              const auto cell = map.Parent({k, j, i});
              const auto node = map.Node({k, j, i});
              const int c = map.ChildBits({k, j, i});
              const auto parent = LoadCell<3>(view, cell[0], cell[1], cell[2]);
              const auto inherited = view.InheritedCorner<3>(cell[0], cell[1], cell[2]);
              const auto geometry =
                  MeasureRefinedCell(CornerCell(parent, c, inherited), c, 1);
              Real weight = geometry.measure;
              if (f == 2) {
                weight =
                    saved_mass ? mass(k, j, i) : weight * rho(cell[0], cell[1], cell[2]);
              }
              sum += average(node[0], node[1], node[2]) * weight;
            },
            integral);
        totals[f] += integral;
      }
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, totals.data(), 3, MPI_PARTHENON_REAL,
                                      MPI_SUM, MPI_COMM_WORLD));
#endif
    return totals;
  };
  auto check_nodal = [&](const auto &before) {
    const auto after = nodal_totals(true);
    for (int f = 0; f < nodal_fields.size(); ++f)
      CHECK(after[f] == Approx(before[f]).epsilon(2e-6));
  };
  const Real initial_volume = verify();
  const auto initial_totals = field_totals(true);
  const auto initial_nodal = nodal_totals(false);
  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(block->block_size.xmin(X1DIR) < Real{1.5} ? AmrTag::refine
                                                                        : AmrTag::same);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  CHECK(verify() == Approx(initial_volume).epsilon(1e-6));
  CHECK(corner_mass(false) == Approx(0).margin(2e-6));
  check_totals(initial_totals, true);
  check_nodal(initial_nodal);

  for (const auto &block : mesh.block_list) {
    const bool coarse = block->loc.level() == mesh.GetRootLevel();
    if (!coarse && block->block_size.xmax(X1DIR) != Real{1.5}) continue;
    auto state = block->meshblock_data.Get();
    const auto integral = state->GetVarPtr("integral")->data;
    const auto view = GetPhysicalCoordinates(*block);
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
    const int i = coarse ? ib.s - 1 : ib.e + 1;
    Real error = 0;
    Kokkos::parallel_reduce(
        "Check coarse and fine extensive ghosts",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({kb.s, jb.s}, {kb.e + 1, jb.e + 1}),
        KOKKOS_LAMBDA(int k, int j, Real &sum) {
          sum += Kokkos::abs(integral(k, j, i) - 2 * view.Cell<3>(k, j, i).measure);
        },
        error);
    CHECK(error == Approx(0).margin(2e-6));
  }

  auto profile = KOKKOS_LAMBDA(Real y, Real z) { return 1 + 3 * y + 5 * z; };
  for (const auto &block : mesh.block_list) {
    const auto &state = block->meshblock_data.Get();
    const auto flux =
        state->GetVarPtr(state->Get("average").metadata().GetFluxName())->data;
    Kokkos::deep_copy(flux.KokkosView(), Real{-1});
    if (block->loc.level() == mesh.GetRootLevel() ||
        block->block_size.xmax(X1DIR) != Real{1.5})
      continue;
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
    const auto coords = block->coords;
    Kokkos::parallel_for(
        "Set physical fine flux densities",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({kb.s, jb.s}, {kb.e + 1, jb.e + 1}),
        KOKKOS_LAMBDA(int k, int j) {
          flux(0, 0, 0, 0, k, j, ib.e + 1) =
              profile(coords.Xc<X2DIR>(j), coords.Xc<X3DIR>(k));
        });
  }
  TaskCollection reflux;
  const auto partitions = mesh.GetDefaultBlockPartitions();
  auto &region = reflux.AddRegion(partitions.size());
  for (int p = 0; p < partitions.size(); ++p) {
    auto &state = mesh.mesh_data.Add("base", partitions[p]);
    AddFluxCorrectionTasks(TaskID(0), region[p], state, true);
  }
  REQUIRE(reflux.Execute() == TaskListStatus::complete);
  for (const auto &partition : partitions) {
    const auto state = mesh.mesh_data.Add("base", partition);
    const auto rate = mesh.mesh_data.Add("physical_flux_rate", state);
    REQUIRE(Update::FluxDivergence(state.get(), rate.get()) == TaskStatus::complete);
    const auto updated = mesh.mesh_data.Add("physical_flux_update", state);
    REQUIRE(Update::UpdateWithFluxDivergence(updated.get(), state.get(), 0, 0, 1) ==
            TaskStatus::complete);
  }
  for (const auto &block : mesh.block_list) {
    if (block->loc.level() != mesh.GetRootLevel()) continue;
    const auto &state = block->meshblock_data.Get();
    const auto flux = state->GetVarPtr(state->Get("average").metadata().GetFluxName())
                          ->data.GetHostMirrorAndCopy();
    const auto mesh_rate = block->meshblock_data.Get("physical_flux_rate")
                               ->GetVarPtr("average")
                               ->data.GetHostMirrorAndCopy();
    const auto mesh_update = block->meshblock_data.Get("physical_flux_update")
                                 ->GetVarPtr("average")
                                 ->data.GetHostMirrorAndCopy();
    const auto block_rate = block->meshblock_data.Add("physical_flux_block_rate", state);
    const auto block_update =
        block->meshblock_data.Add("physical_flux_block_update", state);
    REQUIRE(Update::FluxDivergence(state.get(), block_rate.get()) ==
            TaskStatus::complete);
    REQUIRE(Update::UpdateWithFluxDivergence(block_update.get(), state.get(), 0, 0, 1) ==
            TaskStatus::complete);
    const auto rate = block_rate->GetVarPtr("average")->data.GetHostMirrorAndCopy();
    const auto updated = block_update->GetVarPtr("average")->data.GetHostMirrorAndCopy();
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
    const auto &coords = block->coords;
    for (int k = kb.s; k <= kb.e; ++k) {
      for (int j = jb.s; j <= jb.e; ++j) {
        const int i = ib.s;
        const auto parent = LoadCell<3>(
            [&](int z, int y, int x) {
              return expected(coords.Xf<X1DIR>(x), coords.Xf<X2DIR>(y),
                              coords.Xf<X3DIR>(z));
            },
            k, j, i);
        Real integrated = 0, area = 0;
        for (int c : {0, 2, 4, 6}) {
          const Real y =
              coords.Xf<X2DIR>(j) + (c & 2 ? Real{0.75} : Real{0.25}) *
                                        (coords.Xf<X2DIR>(j + 1) - coords.Xf<X2DIR>(j));
          const Real z =
              coords.Xf<X3DIR>(k) + (c & 4 ? Real{0.75} : Real{0.25}) *
                                        (coords.Xf<X3DIR>(k + 1) - coords.Xf<X3DIR>(k));
          const Real weight = MeasureCellFace(CornerCell(parent, c), 0, false, c).measure;
          integrated += weight * profile(y, z);
          area += weight;
        }
        CHECK(flux(0, 0, 0, 0, k, j, i) == Approx(integrated / area).epsilon(2e-6));
        Real net = 0;
        for (int axis = 0; axis < 3; ++axis) {
          net +=
              MeasureCellFace(parent, axis, true).measure *
                  flux(axis, 0, 0, 0, k + (axis == 2), j + (axis == 1), i + (axis == 0)) -
              MeasureCellFace(parent, axis, false).measure * flux(axis, 0, 0, 0, k, j, i);
        }
        const Real exact_rate = -net / MeasureCell(parent).measure;
        CHECK(mesh_rate(k, j, i) == Approx(exact_rate).epsilon(2e-6));
        CHECK(mesh_update(k, j, i) == Approx(exact_rate).epsilon(2e-6));
        CHECK(rate(k, j, i) == Approx(exact_rate).epsilon(2e-6));
        CHECK(updated(k, j, i) == Approx(exact_rate).epsilon(2e-6));
      }
    }
  }

  for (auto &block : mesh.block_list) {
    const auto [x, y, z] = block->loc.GetLocationInParent();
    const bool selected =
        block->loc.level() > mesh.GetRootLevel() && x == 0 && y == 1 && z == 0;
    block->pmr->SetRefinement(selected ? AmrTag::refine : AmrTag::same);
  }
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 16);
  CHECK(verify() == Approx(initial_volume).epsilon(1e-6));
  CHECK(corner_mass(false) == Approx(0).margin(2e-6));
  check_totals(initial_totals, true);
  check_nodal(initial_nodal);

  set_fields(true);
  const auto varied_totals = field_totals(false);
  for (const auto &block : mesh.block_list) {
    const auto mass =
        block->meshblock_data.Get()->GetVarPtr(rezone_corner_mass_field)->data;
    Kokkos::deep_copy(mass.KokkosView(), Real{0});
  }
  const auto varied_nodal = nodal_totals(false);
  for (auto &block : mesh.block_list) {
    const bool deepest = block->loc.level() == mesh.GetRootLevel() + 2;
    block->pmr->SetRefinement(deepest ? AmrTag::derefine : AmrTag::same);
  }
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  CHECK(verify() == Approx(initial_volume).epsilon(1e-6));
  CHECK(corner_mass(false) == Approx(0).margin(2e-6));
  check_totals(varied_totals, false);
  check_nodal(varied_nodal);

  auto displace_hanging_vertex = [&](Real displacement) {
    for (const auto &block : mesh.block_list) {
      if (block->loc.level() != mesh.GetRootLevel() + 1 ||
          block->loc.GetLocationInParent() != std::array{0, 0, 0})
        continue;
      const auto view = GetPhysicalCoordinates(*block);
      const auto [i, j, k] = view.interior_start;
      const auto px = view.nodes;
      Kokkos::parallel_for(
          "Move a hanging face vertex", 1,
          KOKKOS_LAMBDA(int) { px(0, k, j + 1, i + 1) += displacement; });
    }
  };
  displace_hanging_vertex(Real{0.01});
  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(AmrTag::derefine);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  displace_hanging_vertex(Real{-0.01});

  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(AmrTag::derefine);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 2);
  CHECK(verify() == Approx(initial_volume).epsilon(1e-6));
  CHECK(corner_mass(false) == Approx(0).margin(2e-6));
  check_totals(varied_totals, false);
  check_nodal(varied_nodal);
}

TEST_CASE("Swarms can locate Cartesian particle positions on the physical mesh",
          "[geometry][MPI]") {
  if (Globals::nranks != 1) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true);
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  const auto block = mesh.block_list.front();
  Swarm swarm("physical particle lookup", Metadata({Metadata::Swarm}), 1);
  swarm.SetBlockPointer(block);
  const auto locator = swarm.GetPhysicalParticleLocator();
  Kokkos::View<Real, DevMemSpace> error("physical particle lookup error");
  Kokkos::parallel_for(
      "Locate a physical particle on the simplex mesh", 1, KOKKOS_LAMBDA(int) {
        const int i = locator.ib.s + 1;
        const int j = locator.jb.s + 1;
        const int k = locator.kb.s + 1;
        const Point reference{0.25, 0.6, 0.9};
        const auto position = locator.positions.PhysicalPoint<3>(k, j, i, reference);
        Kokkos::Array<int, 3> cell{-1, -1, -1};
        Point logical{};
        const bool found = locator.Locate(position, cell, logical);
        const bool correct_cell = cell[0] == i && cell[1] == j && cell[2] == k;
        const bool rejects_exterior = !locator.Locate({-100, -100, -100}, cell, logical);
        error() =
            found && correct_cell && rejects_exterior ? Norm(logical - reference) : 1;
      });
  CHECK(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), error)() ==
        Approx(0).margin(2e-6));
}

TEST_CASE("Multigrid inherits the current physical vertices from the leaf mesh",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetBoolean("parthenon/mesh", "multigrid", true);
  pin.SetString("parthenon/mesh", "refinement", "static");
  pin.SetInteger("parthenon/mesh", "numlevel", 2);
  pin.SetInteger("parthenon/mesh", "base_block_coarsenings", GENERATE(0, 1, 2));
  pin.SetInteger("parthenon/static_refinement0", "level", 1);
  pin.SetReal("parthenon/static_refinement0", "x1min", 1.05);
  pin.SetReal("parthenon/static_refinement0", "x1max", 1.45);
  pin.SetReal("parthenon/static_refinement0", "x2min", 0.26);
  pin.SetReal("parthenon/static_refinement0", "x2max", 0.74);
  pin.SetReal("parthenon/static_refinement0", "x3min", 0.51);
  pin.SetReal("parthenon/static_refinement0", "x3max", 1.49);
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  REQUIRE(mesh.nbtotal == 9);
  auto chart = KOKKOS_LAMBDA(Real x, Real y, Real z, Real shear) {
    return Point{x + shear * y, y + Real{0.125} * z, z};
  };
  for (const Real shear : {Real{0.15}, Real{0.32}}) {
    for (auto &block : mesh.block_list) {
      const auto coords = block->coords;
      const auto px = GetPhysicalCoordinates(*block).nodes;
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
      Kokkos::parallel_for(
          "Set the current leaf vertices for a multigrid solve",
          Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                 {kb.e + 1, jb.e + 1, ib.e + 1}),
          KOKKOS_LAMBDA(int k, int j, int i) {
            const auto point = chart(coords.Xf<X1DIR>(i), coords.Xf<X2DIR>(j),
                                     coords.Xf<X3DIR>(k), shear);
            for (int d = 0; d < 3; ++d)
              px(d, k, j, i) = point[d];
          });
    }
    if (shear == Real{0.15}) {
      mesh.Initialize(false, &pin, &app);
    } else {
      mesh.CommunicatePhysicalCoordinates();
    }
    for (int l = mesh.GetGMGMaxLevel(); l >= mesh.GetGMGMinLevel(); --l) {
      for (auto &partition : mesh.GetMultigridBlockPartitions(l)) {
        auto &md = mesh.mesh_data.Add("base", partition);
        for (int b = 0; b < md->NumBlocks(); ++b) {
          auto *block = md->GetBlockData(b)->GetBlockPointer();
          const auto geom = GetPhysicalCoordinates(*block);
          const auto coords = block->coords;
          const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
          const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
          const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
          Kokkos::Array<bool, BOUNDARY_NFACES> extrapolated{};
          const auto &neighbors = md->grid.type() == GridType::leaf
                                      ? block->GetNeighbors()
                                  : block->loc.level() == md->grid.logical_level()
                                      ? block->GetGMGSameNeighbors()
                                      : block->GetGMGCompositeFinerNeighbors();
          for (const auto &nb : neighbors) {
            if (nb.offsets.IsFace() && ExtrapolateMultigridPhysicalHalo(*block, nb))
              extrapolated[nb.offsets.Face()] = true;
          }
          Real error = 0;
          Kokkos::parallel_reduce(
              "Check current physical coordinates on a multigrid level",
              Kokkos::MDRangePolicy<Kokkos::Rank<3>>({kb.s, jb.s, ib.s},
                                                     {kb.e + 1, jb.e + 1, ib.e + 1}),
              KOKKOS_LAMBDA(int k, int j, int i, Real &max_error) {
                const auto expected = chart(coords.Xf<X1DIR>(i), coords.Xf<X2DIR>(j),
                                            coords.Xf<X3DIR>(k), shear);
                max_error = Kokkos::max(max_error, Norm(geom(k, j, i) - expected));
                const int index[] = {i, j, k};
                const IndexRange nodes[] = {ib, jb, kb};
                for (int d = 0; d < 3; ++d) {
                  for (int upper = 0; upper < 2; ++upper) {
                    const int wall = upper ? nodes[d].e : nodes[d].s;
                    if (!extrapolated[2 * d + upper] || index[d] != wall) continue;
                    const int offset = upper ? 1 : -1;
                    const int gi = i + (d == 0) * offset;
                    const int gj = j + (d == 1) * offset;
                    const int gk = k + (d == 2) * offset;
                    const auto ghost = chart(coords.Xf<X1DIR>(gi), coords.Xf<X2DIR>(gj),
                                             coords.Xf<X3DIR>(gk), shear);
                    max_error = Kokkos::max(max_error, Norm(geom(gk, gj, gi) - ghost));
                  }
                }
                if (i < ib.e && j < jb.e && k < kb.e) {
                  const Real volume =
                      coords.Dx<X1DIR>() * coords.Dx<X2DIR>() * coords.Dx<X3DIR>();
                  max_error = Kokkos::max(
                      max_error, Kokkos::abs(geom.Cell<3>(k, j, i).measure - volume));
                }
              },
              Kokkos::Max<Real>(error));
          CAPTURE(l, block->gid, block->block_coarsenings);
          CHECK(error == Approx(0).margin(3e-6));
        }
      }
    }
  }
}

TEST_CASE("Physical swarms migrate, sort, and follow AMR on a sheared mesh",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetString("parthenon/mesh", "refinement", "adaptive");
  pin.SetInteger("parthenon/mesh", "numlevel", 2);
  pin.SetInteger("parthenon/mesh", "derefine_count", 1);
  constexpr bool periodic = IsCoord<UniformCartesian>();
  if constexpr (periodic) {
    pin.SetString("parthenon/mesh", "ix1_bc", "periodic");
    pin.SetString("parthenon/mesh", "ox1_bc", "periodic");
  }
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("physical_swarm_test");
  pkg->AddSwarm("tracers", Metadata({Metadata::Swarm, Metadata::PhysicalParticles}));
  pkg->AddSwarmValue("marker", "tracers", Metadata({Metadata::Integer}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  constexpr Real shear = Real{0.75};
  auto chart = KOKKOS_LAMBDA(Real x, Real y, Real z) {
    if constexpr (IsCoord<UniformCylindrical>()) return Point{x + shear * y, z, y};
    return Point{x + shear * y, y, z};
  };
  for (auto &block : mesh.block_list) {
    const auto coords = block->coords;
    const auto px = GetPhysicalCoordinates(*block).nodes;
    Kokkos::parallel_for(
        "Shear physical swarm vertices",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
            {0, 0, 0}, {px.GetDim(3), px.GetDim(2), px.GetDim(1)}),
        KOKKOS_LAMBDA(int k, int j, int i) {
          const auto p =
              chart(coords.Xf<X1DIR>(i), coords.Xf<X2DIR>(j), coords.Xf<X3DIR>(k));
          for (int d = 0; d < 3; ++d)
            px(d, k, j, i) = p[d];
        });
  }
  mesh.CommunicatePhysicalCoordinates();
  auto get_swarm = [](const auto &block) {
    return block->meshblock_data.Get()->GetSwarmData()->Get("tracers");
  };
  constexpr int marker_offset = 123456789;
  auto add = [&](const auto &block, int id, Real x_logical, Real y, Real z) {
    auto swarm = get_swarm(block);
    auto slot = swarm->AddEmptyParticles(1);
    auto x = swarm->template Get<Real>(swarm_position::x::name()).Get();
    auto py = swarm->template Get<Real>(swarm_position::y::name()).Get();
    auto pz = swarm->template Get<Real>(swarm_position::z::name()).Get();
    auto marker = swarm->template Get<int>("marker").Get();
    Kokkos::parallel_for(
        "Add a test particle", 1, KOKKOS_LAMBDA(int) {
          const int n = slot.GetNewParticleIndex(0);
          const auto p = chart(x_logical, y, z);
          x(n) = p[0];
          py(n) = p[1];
          pz(n) = p[2];
          marker(n) = marker_offset + id;
        });
    Kokkos::fence();
  };
  auto migrate = [&]() {
    TaskCollection tc;
    auto partitions = mesh.GetDefaultBlockPartitions();
    auto &region = tc.AddRegion(partitions.size());
    for (int p = 0; p < partitions.size(); ++p) {
      auto &base = mesh.mesh_data.Add("base", partitions[p]);
      auto &tl = region[p];
      auto reset = tl.AddTask(TaskID(0), ResetSwarmsCommunicationMesh, base);
      auto sent = tl.AddTask(reset, SendSwarmsMesh, base);
      tl.AddTask(sent, ReceiveSwarmsMesh, base);
    }
    REQUIRE(tc.Execute(mesh.task_collection_timeout_in_seconds) ==
            TaskListStatus::complete);
  };
  const std::array<Real, 4> final_x{1.15, 1.93, 1.58, 1.40};
  auto verify = [&](int expected) {
    int total = 0;
    for (auto &block : mesh.block_list) {
      auto swarm = get_swarm(block);
      const auto nactive = swarm->GetNumActive();
      total += nactive;
      if (nactive == 0) continue;
      swarm->SortParticlesByCell();
      auto marker = swarm->Get<int>("marker").Get().GetHostMirrorAndCopy();
      auto x = swarm->Get<Real>(swarm_position::x::name()).Get().GetHostMirrorAndCopy();
      const auto transverse = IsCoord<UniformCylindrical>() ? swarm_position::z::name()
                                                            : swarm_position::y::name();
      const auto y = swarm->Get<Real>(transverse).Get().GetHostMirrorAndCopy();
      const auto mask = swarm->GetMask().GetHostMirrorAndCopy();
      for (int n = 0; n <= swarm->GetMaxActiveIndex(); ++n) {
        if (!mask(n)) continue;
        const int id = marker(n) - marker_offset;
        REQUIRE(id >= 0);
        REQUIRE(id < expected);
        CHECK(x(n) - shear * y(n) == Approx(final_x[id]).margin(2e-6));
        const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
        CHECK(final_x[id] >= block->coords.Xf<X1DIR>(ib.s));
        CHECK(final_x[id] <= block->coords.Xf<X1DIR>(ib.e + 1));
      }
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(
        MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));
#endif
    CHECK(total == expected);
  };
  for (auto &block : mesh.block_list) {
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    if (block->coords.Xf<X1DIR>(ib.s) == 1) {
      add(block, 0, final_x[0], Real{0.61}, Real{0.87});
      add(block, 1, final_x[1] - (periodic ? 1 : 0), Real{0.44}, Real{0.79});
      add(block, 4, Real{1.15}, Real{0.20}, Real{0.83});
    }
  }
  migrate();
  verify(2);

  for (auto &block : mesh.block_list) {
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    if (block->coords.Xf<X1DIR>(ib.s) == 1) block->pmr->SetRefinement(AmrTag::refine);
  }
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  verify(2);
  for (auto &block : mesh.block_list) {
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
    const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
    const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
    const auto xmin = block->coords.Xf<X1DIR>(ib.s);
    if (xmin == Real{1.25} && block->coords.Xf<X2DIR>(jb.s) == Real{0.25} &&
        block->coords.Xf<X3DIR>(kb.s) == Real{0.5})
      add(block, 2, final_x[2], Real{0.41}, Real{0.83});
    if (xmin == Real{1.5}) add(block, 3, final_x[3], Real{0.58}, Real{1.17});
  }
  migrate();
  verify(4);
  for (auto &block : mesh.block_list)
    if (block->loc.level() > mesh.GetRootLevel())
      block->pmr->SetRefinement(AmrTag::derefine);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 2);
  verify(4);
}

TEST_CASE("Nodal sums include only coincident vertices across AMR interfaces",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  const bool periodic = GENERATE(false, true);
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetString("parthenon/mesh", "refinement", "adaptive");
  pin.SetInteger("parthenon/mesh", "numlevel", 2);
  if (periodic) {
    pin.SetString("parthenon/mesh", "ix1_bc", "periodic");
    pin.SetString("parthenon/mesh", "ox1_bc", "periodic");
  }
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(block->block_size.xmin(X1DIR) < Real{1.5} ? AmrTag::refine
                                                                        : AmrTag::same);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);

  using Exchange = parthenon::geometry::detail::RezoneExchange;
  std::vector<parthenon::geometry::detail::FieldArray> contributions;
  for (const auto &block : mesh.block_list) {
    const auto &px = GetPhysicalCoordinates(*block).nodes;
    auto &array = contributions.emplace_back("AMR nodal contributions", 1, 1, 1,
                                             px.GetDim(3), px.GetDim(2), px.GetDim(1));
    Kokkos::deep_copy(array.KokkosView(), Real{1});
  }
  Exchange(mesh, Exchange::Interfaces::shared_nodes).SumSharedNodes(contributions);

  std::vector<RegionSize> regions;
  for (const auto &location : mesh.GetLocList())
    regions.push_back(mesh.GetBlockSize(location));
  auto copies = [&](Real x, Real y, Real z) {
    int count = 0;
    for (const auto &region : regions) {
      for (int wrap = periodic ? -1 : 0; wrap <= (periodic ? 1 : 0); ++wrap) {
        const Point point{x + wrap, y, z};
        bool exists = true;
        for (int d = 0; d < 3; ++d) {
          const auto dir = static_cast<CoordinateDirection>(d + 1);
          const int nx = region.nx(dir);
          const Real index =
              (point[d] - region.xmin(dir)) * nx / (region.xmax(dir) - region.xmin(dir));
          const Real nearest = std::round(index);
          exists &= nearest >= 0 && nearest <= nx && std::abs(nearest - index) < 1e-6;
        }
        count += exists;
      }
    }
    return count;
  };

  for (int b = 0; b < mesh.block_list.size(); ++b) {
    const auto &block = *mesh.block_list[b];
    const auto values = contributions[b].GetHostMirrorAndCopy();
    const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
    const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
    const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
    for (int k = kb.s; k <= kb.e; ++k)
      for (int j = jb.s; j <= jb.e; ++j)
        for (int i = ib.s; i <= ib.e; ++i) {
          const auto &coords = block.coords;
          CHECK(values(k, j, i) ==
                copies(coords.Xf<X1DIR>(i), coords.Xf<X2DIR>(j), coords.Xf<X3DIR>(k)));
        }
  }
}

TEST_CASE("AMR coarsens hanging vertices moved within a planar face",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  ParameterInput pin;
  LoadInput(pin, true, {2, 1, 1});
  pin.SetString("parthenon/mesh", "refinement", "adaptive");
  pin.SetInteger("parthenon/mesh", "numlevel", 2);
  pin.SetInteger("parthenon/mesh", "derefine_count", 1);
  Packages_t packages;
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(block->block_size.xmin(X1DIR) < Real{1.5} ? AmrTag::refine
                                                                        : AmrTag::same);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  REQUIRE(mesh.nbtotal == 9);
  for (auto &block : mesh.block_list) {
    if (block->loc.level() == mesh.GetRootLevel() ||
        block->loc.GetLocationInParent() != std::array{0, 0, 0})
      continue;
    const auto view = GetPhysicalCoordinates(*block);
    const auto [i, j, k] = view.interior_start;
    const auto px = view.nodes;
    const auto move = [&](Real delta_x, Real delta_z) {
      Kokkos::parallel_for(
          "Move a vertex in the physical boundary fan", 1, KOKKOS_LAMBDA(int) {
            px(0, k, j + 1, i + 1) += delta_x;
            px(2, k, j + 1, i + 1) += delta_z;
          });
    };
    move(Real{0.01}, 0);
    CHECK(CanCoarsenPhysicalCoordinates(*block));
    move(0, Real{0.01});
    CHECK_FALSE(CanCoarsenPhysicalCoordinates(*block));
    move(0, Real{-0.01});
  }
  for (auto &block : mesh.block_list)
    block->pmr->SetRefinement(AmrTag::derefine);
  mesh.LoadBalancingAndAdaptiveMeshRefinement(&pin, &app);
  CHECK(mesh.nbtotal == 2);
}

TEST_CASE("Static px refinement preserves root simplex geometry",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2) return;
  const GhostCells ghosts;
  const int ndim = GENERATE(1, 2, 3);
  ParameterInput base_pin, fine_pin;
  for (auto *pin : {&base_pin, &fine_pin}) {
    LoadInput(*pin, true, {2, 1, 1});
    for (int d = ndim + 1; d <= 3; ++d) {
      pin->SetInteger("parthenon/mesh", "nx" + std::to_string(d), 1);
      pin->SetInteger("parthenon/meshblock", "nx" + std::to_string(d), 1);
    }
    if constexpr (IsCoord<UniformCartesian>()) {
      pin->SetString("parthenon/mesh", "ix1_bc", "periodic");
      pin->SetString("parthenon/mesh", "ox1_bc", "periodic");
    } else if (ndim == 3) {
      pin->SetString("parthenon/mesh", "ix3_bc", "periodic");
      pin->SetString("parthenon/mesh", "ox3_bc", "periodic");
    }
  }
  fine_pin.SetString("parthenon/mesh", "refinement", "static");
  constexpr char region[] = "parthenon/static_refinement0";
  fine_pin.SetInteger(region, "level", 1);
  fine_pin.SetReal(region, "x1min", 1.01);
  fine_pin.SetReal(region, "x1max", 1.49);
  fine_pin.SetReal(region, "x2min", 0.25);
  fine_pin.SetReal(region, "x2max", 0.75);
  fine_pin.SetReal(region, "x3min", 0.5);
  fine_pin.SetReal(region, "x3max", 1.5);

  Packages_t packages;
  ApplicationInput app;
  Mesh root(&base_pin, &app, packages, 0);
  Mesh refined(&fine_pin, &app, packages, 0);
  REQUIRE(refined.nbtotal > root.nbtotal);
  refined.Initialize(false, &fine_pin, &app);

  auto measure = [ndim](const Mesh &mesh) {
    Real result = 0;
    for (const auto &block : mesh.block_list) {
      const auto view = GetPhysicalCoordinates(*block);
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior);
      Real block_measure = 0;
      const Kokkos::MDRangePolicy<Kokkos::Rank<3>> cells({kb.s, jb.s, ib.s},
                                                         {kb.e + 1, jb.e + 1, ib.e + 1});
      Kokkos::parallel_reduce(
          "Measure static px cells", cells,
          KOKKOS_LAMBDA(int k, int j, int i, Real &sum) {
            if (ndim == 3)
              sum += view.Cell<3>(k, j, i).measure;
            else if (ndim == 2)
              sum += view.Cell<2>(k, j, i).measure;
            else
              sum += view.Cell<1>(k, j, i).measure;
          },
          block_measure);
      result += block_measure;
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_PARTHENON_REAL,
                                      MPI_SUM, MPI_COMM_WORLD));
#endif
    return result;
  };
  CHECK(measure(refined) == Approx(measure(root)).epsilon(1e-6));
  if constexpr (IsCoord<UniformCartesian>()) {
    for (const auto &block : refined.block_list) {
      auto view = GetPhysicalCoordinates(*block);
      const auto px = view.nodes.GetHostMirrorAndCopy();
      const auto ib = block->cellbounds.GetBoundsI(IndexDomain::entire, TE::NN);
      const auto jb = block->cellbounds.GetBoundsJ(IndexDomain::interior, TE::NN);
      const auto kb = block->cellbounds.GetBoundsK(IndexDomain::interior, TE::NN);
      for (int i = ib.s; i <= ib.e; ++i)
        CHECK(px(0, kb.s, jb.s, i) == Approx(block->coords.Xf<X1DIR>(i)).margin(2e-6));
    }
  }
}

#ifdef ENABLE_HDF5
TEST_CASE("Physical vertices and Fine corner masses survive an HDF5 restart",
          "[geometry][restart][MPI]") {
  if (Globals::nranks != 1 || !IsCoord<UniformCartesian>()) return;
  const GhostCells ghosts;
  ParameterInput input;
  LoadInput(input, true, {2, 1, 1});
  input.SetString("parthenon/mesh", "refinement", "static");
  constexpr char refined[] = "parthenon/static_refinement0";
  input.SetInteger(refined, "level", 1);
  input.SetReal(refined, "x1min", 1.01);
  input.SetReal(refined, "x1max", 1.49);
  input.SetReal(refined, "x2min", 0.25);
  input.SetReal(refined, "x2max", 0.75);
  input.SetReal(refined, "x3min", 0.5);
  input.SetReal(refined, "x3min", 0.5);
  input.SetReal(refined, "x3max", 1.5);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto base =
      std::filesystem::current_path() / ("parthenon-px-restart-" + std::to_string(stamp));
  struct Checkpoint {
    std::string path;
    ~Checkpoint() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } checkpoint{base.string() + ".checkpoint.now.rhdf"};
  input.SetString("parthenon/job", "problem_id", base.string());
  input.SetString("parthenon/output0", "file_type", "rst");
  input.SetString("parthenon/output0", "id", "checkpoint");
  input.SetBoolean("parthenon/output0", "write_xdmf", false);
  input.SetReal("parthenon/output0", "dt", 1);

  Packages_t packages;
  auto fields = std::make_shared<StateDescriptor>("px_restart_test");
  fields->AddField("rho", Metadata({Metadata::Cell, Metadata::Independent,
                                    Metadata::FillGhost, Metadata::RemapDensity}));
  fields->AddField("average",
                   Metadata({Metadata::Node, Metadata::Independent, Metadata::FillGhost,
                             Metadata::RemapMassWeighted}));
  packages.Add(fields);
  packages.Add(OutputsPackage::Initialize(&input));
  ApplicationInput app;
  Mesh mesh(&input, &app, packages, 0);
  mesh.Initialize(false, &input, &app);
  REQUIRE(mesh.nbtotal == 9);
  for (const auto &block : mesh.block_list) {
    const auto state = block->meshblock_data.Get();
    const auto rho = state->Get("rho").data;
    const auto average = state->Get("average").data;
    const auto px = GetPhysicalCoordinates(*block).nodes;
    Kokkos::deep_copy(rho.KokkosView(), Real{2} + Real{0.125} * block->gid);
    Kokkos::parallel_for(
        "Initialize restart test nodal averages",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
            {0, 0, 0}, {px.GetDim(3), px.GetDim(2), px.GetDim(1)}),
        KOKKOS_LAMBDA(int k, int j, int i) { average(k, j, i) = 1 + px(0, k, j, i); });
  }
  auto move = [&](Mesh &target, Real shift) {
    std::vector<ParArrayND<Real, VariableState>> proposals;
    for (const auto &block : target.block_list) {
      const auto px = GetPhysicalCoordinates(*block).nodes;
      auto &proposal = proposals.emplace_back("restarted physical mesh proposal", 3,
                                              px.GetDim(3), px.GetDim(2), px.GetDim(1));
      proposal.DeepCopy(px);
      MoveMixedFace(*block, proposal, 1, shift);
    }
    REQUIRE(RezoneMesh(target, proposals));
  };
  move(mesh, Real{-0.01});
  SimTime time(0, 1, -1, 0, 1, 1);
  INFO("Construct checkpoint output");
  Outputs outputs(&mesh, &input, &app, &time);
  INFO("Write checkpoint output");
  outputs.MakeOutputs(&mesh, &input, &time, SignalHandler::OutputSignal::now);

  INFO("Open checkpoint");
  RestartReaderHDF5 reader(checkpoint.path.c_str());
  ParameterInput restored_input;
  std::istringstream saved_input(reader.GetInputString());
  restored_input.LoadFromStream(saved_input);
  INFO("Rebuild mesh from checkpoint");
  Mesh restored(&restored_input, &app, reader, packages, 0);
  ParthenonManager manager;
  INFO("Restore fields from checkpoint");
  manager.RestartPackages(restored, reader);
  INFO("Initialize restored geometry");
  restored.Initialize(false, &restored_input, &app);
  REQUIRE((restored.GetLocList() == mesh.GetLocList()));

  auto check = [&]() {
    for (const auto &block : mesh.block_list) {
      const auto original = block->meshblock_data.Get();
      const auto restart = restored.FindMeshBlock(block->gid)->meshblock_data.Get();
      for (const auto &label :
           {"rho", "average", physical_coordinates_field, rezone_corner_mass_field}) {
        const auto var = original->GetVarPtr(label);
        const auto a = var->data.GetHostMirrorAndCopy();
        const auto b = restart->GetVarPtr(label)->data.GetHostMirrorAndCopy();
        const auto &bounds = block->GetCellBounds(
            var->IsSet(Metadata::Fine) ? CellLevel::fine : CellLevel::same);
        const auto element = var->IsSet(Metadata::Node) ? TE::NN : TE::CC;
        const auto ib = bounds.GetBoundsI(IndexDomain::interior, element);
        const auto jb = bounds.GetBoundsJ(IndexDomain::interior, element);
        const auto kb = bounds.GetBoundsK(IndexDomain::interior, element);
        for (int n = 0; n < a.GetDim(4); ++n)
          for (int k = kb.s; k <= kb.e; ++k)
            for (int j = jb.s; j <= jb.e; ++j)
              for (int i = ib.s; i <= ib.e; ++i)
                CHECK(a(n, k, j, i) == Approx(b(n, k, j, i)).epsilon(2e-6));
      }
    }
  };
  check();
  move(mesh, Real{0.006});
  move(restored, Real{0.006});
  check();
}
#endif
