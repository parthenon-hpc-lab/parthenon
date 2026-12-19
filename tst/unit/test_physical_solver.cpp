//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include <limits>
#include <sstream>

#include <catch2/catch.hpp>

#include "application_input.hpp"
#include "coordinates/physical_coordinates.hpp"
#include "mesh/mesh.hpp"
#include "pack/default_names.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"
#include "solvers/mg_solver.hpp"

namespace {
using namespace parthenon;
using namespace parthenon::geometry;
PAR_VAR(physical_test, u);

struct PhysicalHelmholtz {
  using IndependentVars = TypeList<u>;

  TaskID Ax(TaskList &tl, TaskID dependency, std::shared_ptr<MeshData<Real>> &mesh,
            std::shared_ptr<MeshData<Real>> &in, std::shared_ptr<MeshData<Real>> &out) {
    return tl.AddTask(dependency, Apply<false>, mesh, in, out);
  }

  TaskStatus SetDiagonal(std::shared_ptr<MeshData<Real>> &mesh,
                         std::shared_ptr<MeshData<Real>> &out) {
    return Apply<true>(mesh, out, out);
  }

  template <bool Diagonal>
  static TaskStatus Apply(std::shared_ptr<MeshData<Real>> &mesh,
                          std::shared_ptr<MeshData<Real>> &in,
                          std::shared_ptr<MeshData<Real>> &out) {
    auto positions = PackPhysicalCoordinates(*mesh);
    auto x = MakePackDescriptor<u>(in.get()).GetPack(in.get());
    auto y = MakePackDescriptor<u>(out.get()).GetPack(out.get());
    constexpr auto interior = IndexDomain::interior;
    const auto ib = in->GetBoundsI(interior);
    const int j = in->GetBoundsJ(interior).s;
    const int k = in->GetBoundsK(interior).s;
    parthenon::par_for(
        "Physical Helmholtz operator", 0, in->NumBlocks() - 1, ib.s, ib.e,
        KOKKOS_LAMBDA(int b, int i) {
          const auto &px = positions(b);
          const auto current = px.Cell<1>(k, j, i);
          const auto left = px.Cell<1>(k, j, i - 1);
          const auto right = px.Cell<1>(k, j, i + 1);
          constexpr Real diffusion = Real{0.03};
          const Real a =
              diffusion / (current.measure * Norm(current.centroid - left.centroid));
          const Real c =
              diffusion / (current.measure * Norm(right.centroid - current.centroid));
          if constexpr (Diagonal) {
            y(b, u(), k, j, i) = 1 + a + c;
          } else {
            const Real center = x(b, u(), k, j, i);
            y(b, u(), k, j, i) = center + a * (center - x(b, u(), k, j, i - 1)) +
                                 c * (center - x(b, u(), k, j, i + 1));
          }
        });
    return TaskStatus::complete;
  }
};

TEST_CASE("Multigrid solves a Helmholtz equation on moved physical vertices",
          "[geometry][px-amr][MPI]") {
  if (Globals::nranks > 2) return;
  ParameterInput pin;
  std::stringstream input(R"(<parthenon/mesh>
nghost = 2
nx1 = 8
nx2 = 1
nx3 = 1
x1min = 1
x1max = 2
x2min = 0
x2max = 1
x3min = 0
x3max = 1
ix1_bc = outflow
ox1_bc = outflow
ix2_bc = outflow
ox2_bc = outflow
ix3_bc = outflow
ox3_bc = outflow
physical_coordinates = true
multigrid = true
base_block_coarsenings = 1
<parthenon/meshblock>
nx1 = 4
nx2 = 1
nx3 = 1
)");
  pin.LoadFromStream(input);
  const int old_ghosts = Globals::nghost;
  struct RestoreGhosts {
    int previous;
    ~RestoreGhosts() { Globals::nghost = previous; }
  } restore{old_ghosts};
  Globals::nghost = 2;
  Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("physical_helmholtz_test");
  pkg->AddField(u::name(),
                Metadata({Metadata::Independent, Metadata::Cell, Metadata::FillGhost,
                          Metadata::GMGRestrict, Metadata::GMGProlongate}));
  packages.Add(pkg);
  ApplicationInput app;
  Mesh mesh(&pin, &app, packages, 0);
  mesh.Initialize(false, &pin, &app);
  for (auto &block : mesh.block_list) {
    const auto coords = block->coords;
    const auto px = GetPhysicalCoordinates(*block).nodes;
    const auto ib = block->cellbounds.GetBoundsI(IndexDomain::interior, TE::NN);
    Kokkos::parallel_for(
        "Stretch the mesh for the physical solve",
        Kokkos::RangePolicy<DevExecSpace>(ib.s, ib.e + 1), KOKKOS_LAMBDA(int i) {
          const Real q = coords.Xf<X1DIR>(i) - 1;
          const Real factor = (1 + q * (Real{0.6} + Real{0.4} * q)) / (1 + q);
          for (int d = 0; d < 3; ++d)
            px(d, 0, 0, i) *= factor;
        });
  }
  mesh.CommunicatePhysicalCoordinates();

  solvers::MGParams parameters;
  parameters.max_iters = 100;
  const Real tolerance = 128 * std::numeric_limits<Real>::epsilon();
  parameters.residual_tolerance = tolerance;
  solvers::MGSolver<PhysicalHelmholtz> solver("base", "physical_solution", "physical_rhs",
                                              parameters);
  auto reference = KOKKOS_LAMBDA(const PhysicalCoordinatesView &px, int i) {
    return Kokkos::cos(3 * (Norm(px.Cell<1>(0, 0, i).centroid) - 1));
  };
  auto partitions = mesh.GetDefaultBlockPartitions();
  TaskCollection tasks;
  auto &region = tasks.AddRegion(partitions.size());
  for (int p = 0; p < partitions.size(); ++p) {
    auto &tl = region[p];
    auto &base = mesh.mesh_data.Add("base", partitions[p]);
    auto &solution = mesh.mesh_data.Add("physical_solution", base, {u::name()});
    auto &rhs = mesh.mesh_data.Add("physical_rhs", base, {u::name()});
    const auto pack = MakePackDescriptor<u>(solution.get()).GetPack(solution.get());
    const auto px = PackPhysicalCoordinates(*base);
    const auto ib = solution->GetBoundsI(IndexDomain::interior);
    parthenon::par_for(
        "Initialize the manufactured physical solution", 0, solution->NumBlocks() - 1,
        ib.s, ib.e,
        KOKKOS_LAMBDA(int b, int i) { pack(b, u(), 0, 0, i) = reference(px(b), i); });
    auto boundaries = AddBoundaryExchangeTasks(TaskID(0), tl, solution, true);
    auto make_rhs = solver.Ax(tl, boundaries, base, solution, rhs);
    auto zero = tl.AddTask(make_rhs, TF(solvers::utils::SetToZero<u>), solution);
    auto setup = solver.AddSetupTasks(tl, zero, p, &mesh);
    solver.AddTasks(tl, setup, p, &mesh);
  }
  REQUIRE(tasks.Execute(mesh.task_collection_timeout_in_seconds) ==
          TaskListStatus::complete);
  CHECK(solver.GetFinalResidual() < tolerance);
  for (auto &partition : partitions) {
    auto &solution = mesh.mesh_data.Get("physical_solution", partition);
    const auto pack = MakePackDescriptor<u>(solution.get()).GetPack(solution.get());
    const auto px = PackPhysicalCoordinates(*solution);
    const auto ib = solution->GetBoundsI(IndexDomain::interior);
    Real error = 0;
    Kokkos::parallel_reduce(
        "Check the computed physical solution",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, ib.s},
                                               {solution->NumBlocks(), ib.e + 1}),
        KOKKOS_LAMBDA(int b, int i, Real &max_error) {
          max_error = Kokkos::max(
              max_error, Kokkos::abs(pack(b, u(), 0, 0, i) - reference(px(b), i)));
        },
        Kokkos::Max<Real>(error));
    CHECK(error < 8 * tolerance);
  }
}
} // namespace
