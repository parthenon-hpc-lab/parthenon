//========================================================================================
// (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

// This file was made in part with generative AI.

#ifndef SOLVERS_MG_SOLVER_HPP_
#define SOLVERS_MG_SOLVER_HPP_

#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bvals/comms/bvals_in_one.hpp"
#include "interface/mesh_data.hpp"
#include "interface/meshblock_data.hpp"
#include "interface/state_descriptor.hpp"
#include "kokkos_abstraction.hpp"
#include "solvers/coupling_smoothers.hpp"
#include "solvers/internal_prolongation.hpp"
#include "solvers/solver_base.hpp"
#include "solvers/solver_utils.hpp"
#include "tasks/tasks.hpp"
#include "utils/reductions.hpp"
#include "utils/robust.hpp"
#include "utils/type_list.hpp"

namespace parthenon {

namespace solvers {

struct MGParams {
  int max_iters = 1000;
  Real residual_tolerance = 1.e-12;
  std::string presmoother = "SRJ2";
  std::string postsmoother = "SRJ2";
  int max_coarsenings = std::numeric_limits<int>::max();
  std::string prolongation = "OldLinear";
  // Store the couplings of A found by probing Ax and smooth with them where they exist
  bool use_couplings = false;
  int block_sweeps = 3;
  int block_overlap = 0;

  MGParams() = default;
  MGParams(ParameterInput *pin, const std::string &input_block) {
    max_iters = pin->GetOrAddInteger(input_block, "max_iterations", max_iters);
    residual_tolerance =
        pin->GetOrAddReal(input_block, "residual_tolerance", residual_tolerance);
    const std::vector<std::string> smoothers{"SRJ1", "SRJ2", "SRJ3", "BlockGS"};
    std::string smoother =
        pin->GetOrAddString(input_block, "smoother", "SRJ2", smoothers,
                            "Default value of the pre- and post-smoother in multigrid.");
    presmoother = pin->GetOrAddString(input_block, "presmoother", smoother, smoothers,
                                      "Pre-smoother used in multigrid.");
    postsmoother = pin->GetOrAddString(input_block, "postsmoother", smoother, smoothers,
                                       "Post-smoother used in multigrid.");
    const bool block_gs = presmoother == "BlockGS" || postsmoother == "BlockGS";
    use_couplings = pin->GetOrAddBoolean(
        input_block, "use_couplings", block_gs,
        "Store the couplings of the matrix, found by probing Ax, for the smoothers. "
        "Required by BlockGS.");
    PARTHENON_REQUIRE(use_couplings || !block_gs, "BlockGS requires use_couplings.");
    block_sweeps = pin->GetOrAddInteger(
        input_block, "block_sweeps", block_sweeps,
        "Number of red-black Gauss-Seidel sweeps of each block in BlockGS.");
    block_overlap = pin->GetOrAddInteger(
        input_block, "block_overlap", block_overlap,
        "Number of ghost layers shared with same-level neighbors that BlockGS also "
        "updates.");
    prolongation = pin->GetOrAddString(input_block, "prolongation", prolongation);
    max_coarsenings = pin->GetOrAddInteger(
        input_block, "max_coarsenings", max_coarsenings,
        "Maximum number of levels to include in the multigrid hierarchy.");
  }
};

// Used for checking if a given equations class says whether its Ax corrects fluxes
template <typename T, typename = void>
struct has_AxCorrectsFluxes : std::false_type {};

template <typename T>
struct has_AxCorrectsFluxes<T, std::void_t<decltype(std::declval<T>().AxCorrectsFluxes(
                                   std::declval<std::shared_ptr<MeshData<Real>> &>()))>>
    : std::true_type {};

struct MGSolverCounter {
  static inline std::size_t id{0};
};
// The equations_t class must include a template method
//
//   template <class x_t, class y_t, class TL_t>
//   TaskID Ax(TL_t &tl, TaskID depends_on, std::shared_ptr<MeshData<Real>> &md)
//
// that takes a field associated with x_t and applies
// the matrix A to it and stores the result in y_t. Additionally,
// it must include a template method
//
//  template <class diag_t>
//  TaskStatus SetDiagonal(std::shared_ptr<MeshData<Real>> &md)
//
// That stores the (possibly approximate) diagonal of matrix A in the field
// associated with the type diag_t. This is used for Jacobi iteration.
//
// With use_couplings, the solver instead stores the rows of A, found by applying Ax to
// 2 ndim + 1 probe vectors (see coupling_smoothers.hpp). This requires A to be a
// (2 ndim + 1)-point stencil that does not couple components, which is not the case on
// a multilevel leaf grid where Ax corrects the fluxes at fine-coarse boundaries. The
// smoothers fall back to Ax there. An equations class can say whether its Ax corrects
// fluxes on the grid of md with a method
//
//  bool AxCorrectsFluxes(std::shared_ptr<MeshData<Real>> &md)
//
// which is otherwise assumed true on a multilevel leaf grid.
template <class equations_t, class prolongator_t = ProlongationBlockInteriorDefault,
          class restrictor_t = RestrictionDefault>
class MGSolver : public SolverBase, MGSolverCounter {
  int pre_stages, post_stages;

 public:
  using FieldTL = typename equations_t::IndependentVars;

  // Internal containers for solver which create deep copies of sol_fields
  std::string container_res_err, container_temp, container_u0, container_diag;
  std::string container_inv_diag, container_off_diag;
  BValOnMDFunc_t BCFunc;

  bool initial_guess_is_zero;
  bool constant_prolongation;
  MGSolver(const std::string &container_base, const std::string &container_u,
           const std::string &container_rhs, ParameterInput *pin,
           const std::string &input_block, equations_t eq_in = equations_t())
      : MGSolver(container_base, container_u, container_rhs, MGParams(pin, input_block),
                 eq_in, prolongator_t(pin, input_block), restrictor_t(pin, input_block)) {
  }

  MGSolver(const std::string &container_base, const std::string &container_u,
           const std::string &container_rhs, MGParams params_in,
           equations_t eq_in = equations_t(), prolongator_t prol_in = prolongator_t(),
           restrictor_t rest_in = restrictor_t())
      : SolverBase(container_base, container_u, container_rhs), params_(params_in),
        iter_counter(0), eqs_(eq_in), prolongator_(prol_in), initial_guess_is_zero{false},
        constant_prolongation{false}, restrictor_(rest_in) {
    FieldTL::IterateTypes(
        [this](auto t) { this->sol_fields.push_back(decltype(t)::name()); });
    std::string solver_id = "mg" + std::to_string(id++);
    container_res_err = solver_id + "_res_err";
    container_temp = solver_id + "_temp";
    container_u0 = solver_id + "_u0";
    container_diag = solver_id + "_diag";
    container_inv_diag = solver_id + "_inv_diag_";
    container_off_diag = solver_id + "_off_diag";
    if constexpr (has_SetBoundary<equations_t>::value) {
      BCFunc = equations_t::SetBoundary;
    } else {
      BCFunc = ApplyBoundaryConditionsOnCoarseOrFineMD;
    }

    auto get_stages = [](const std::string &sm) {
      if (sm == "none") {
        return 0;
      } else if (sm == "SRJ1") {
        return 1;
      } else if (sm == "SRJ2") {
        return 2;
      } else if (sm == "SRJ3") {
        return 3;
      } else {
        PARTHENON_FAIL("Unknown smoother type.");
      }
      return 0;
    };

    pre_stages = params_.presmoother == "BlockGS" ? 0 : get_stages(params_.presmoother);
    post_stages =
        params_.postsmoother == "BlockGS" ? 0 : get_stages(params_.postsmoother);
    PARTHENON_REQUIRE(params_.block_overlap >= 0 &&
                          params_.block_overlap < Globals::nghost,
                      "block_overlap must be smaller than the number of ghost cells.");
  }

  void SetConstantProlongation(bool const_pro) { constant_prolongation = const_pro; }

  TaskID Ax(TaskList &tl, TaskID dependence, std::shared_ptr<MeshData<Real>> &md_mat,
            std::shared_ptr<MeshData<Real>> &md_in,
            std::shared_ptr<MeshData<Real>> &md_out) {
    return eqs_.Ax(tl, dependence, md_mat, md_in, md_out);
  }

  TaskID AddTasks(TaskList &tl, TaskID dependence, const int default_partition_idx,
                  Mesh *pmesh) {
    using namespace utils;
    TaskID none;
    auto partitions = pmesh->GetDefaultBlockPartitions();
    if (default_partition_idx >= partitions.size())
      PARTHENON_FAIL("Does not work with non-default partitioning.");
    auto partition = partitions[default_partition_idx];

    auto &md = pmesh->mesh_data.Add(container_base, partition,
                                    pmesh->mesh_data.GetCreationFields(container_base));
    auto count = GlobalElementCount<FieldTL>(dependence, tl, &nelements, md);
    auto [itl, solve_id] = tl.AddSublist(count, {1, this->params_.max_iters});
    iter_counter = -1;
    auto update_iter = itl.AddTask(
        TaskQualifier::local_sync | TaskQualifier::once_per_region, none, "print",
        [](int *iter_counter) {
          (*iter_counter)++;
          if (*iter_counter > 1 || Globals::my_rank != 0) return TaskStatus::complete;
          printf("# [0] v-cycle\n# [1] rms-residual\n# [2] rms-error\n");
          return TaskStatus::complete;
        },
        &iter_counter);
    auto mg_finest =
        AddLinearOperatorTasks(itl, update_iter, default_partition_idx, pmesh);

    auto timing_guard =
        TimingAccumulatorGuard(solver_timings.GetOrAddAndRegister("MG: Residual", tl));

    auto &md_u = pmesh->mesh_data.Add(container_u, partition, sol_fields);
    auto &md_res_err = pmesh->mesh_data.Add(container_res_err, partition, sol_fields);
    auto &md_rhs = pmesh->mesh_data.Add(container_rhs, partition, sol_fields);
    auto comm = AddBoundaryExchangeTasks<BoundaryType::any>(mg_finest, itl, md_u,
                                                            pmesh->multilevel, BCFunc);

    auto calc_pointwise_res = eqs_.Ax(itl, comm, md, md_u, md_res_err);
    calc_pointwise_res =
        itl.AddTask(calc_pointwise_res, TF(AddFieldsAndStoreInteriorSelect<FieldTL>),
                    md_rhs, md_res_err, md_res_err, 1.0, -1.0, false);
    auto get_res =
        DotProduct<FieldTL>(calc_pointwise_res, itl, &residual, md_res_err, md_res_err);

    auto check = itl.AddTask(
        TaskQualifier::completion, get_res, "Check residual",
        [default_partition_idx](MGSolver *solver, Mesh *pmesh) {
          Real rms_res = std::sqrt(solver->residual.val / solver->nelements.val);
          if (Globals::my_rank == 0 && default_partition_idx == 0)
            printf("%i %e\n", solver->iter_counter, rms_res);
          solver->final_residual = rms_res;
          solver->final_iteration = solver->iter_counter;
          if (rms_res > solver->params_.residual_tolerance) return TaskStatus::iterate;
          return TaskStatus::complete;
        },
        this, pmesh);

    return solve_id;
  }

  auto GetMinMaxLevel(Mesh *pmesh) const {
    int min_level = std::max(pmesh->GetGMGMaxLevel() - params_.max_coarsenings,
                             pmesh->GetGMGMinLevel());
    // Leaf blocks coarser than a two-level composite grid are not on that grid and send
    // their restricted data directly to a coarser grid, so the hierarchy has to reach the
    // logical level of the coarsest leaf for every restriction to have a receiver
    int coarsest_leaf = std::numeric_limits<int>::max();
    for (const auto &loc : pmesh->GetLocList())
      coarsest_leaf = std::min(coarsest_leaf, loc.level());
    while (min_level > pmesh->GetGMGMinLevel() &&
           pmesh->GetGMGGrid(min_level).logical_level() > coarsest_leaf)
      --min_level;
    int max_level = pmesh->GetGMGMaxLevel();
    return std::make_pair(min_level, max_level);
  }

  // FAS is only needed on grids that share blocks with the leaf grid, i.e. that hold leaf
  // blocks whose rhs is set on entry or that give the boundary values of the finer blocks
  // on a composite grid. Coarsened blocks get all of their rhs from restriction, so grids
  // of them use the cheaper correction scheme, and so do composite grids coarser than
  // every leaf. The schemes exchange the same restricted residual and prolongated error,
  // so the levels without FAS solve for the error of the same linear problem.
  bool UseFAS(int level, Mesh *pmesh) const {
    const auto grid = pmesh->GetGMGGrid(level);
    if (grid.block_coarsenings() > 0) return false;
    if (grid.type() != GridType::two_level_composite) return true;
    int coarsest_leaf = std::numeric_limits<int>::max();
    for (const auto &loc : pmesh->GetLocList())
      coarsest_leaf = std::min(coarsest_leaf, loc.level());
    return grid.logical_level() >= coarsest_leaf;
  }

  TaskID AddLinearOperatorTasks(TaskList &tl, TaskID dependence,
                                int default_partition_idx, Mesh *pmesh) {
    using namespace utils;
    iter_counter = 0;

    const auto [min_level, max_level] = GetMinMaxLevel(pmesh);

    // Shared faces, edges and nodes of the rhs that a block does not own are not part of
    // the solver vectors (e.g. a coarse face covered by a finer neighbor), but the
    // smoother reads them. Fill them from their owners so that the V-cycle is a linear
    // function of the owned rhs values. Cell-centered fields have no shared elements.
    // TODO(LFR): only the shared elements need to be communicated, as in flux correction,
    // rather than a full boundary exchange.
    auto partitions = pmesh->GetDefaultBlockPartitions();
    if (default_partition_idx < partitions.size()) {
      auto &md_rhs = pmesh->mesh_data.Add(container_rhs,
                                          partitions[default_partition_idx], sol_fields);
      static auto desc = parthenon::MakePackDescriptorFromTypeList<FieldTL>(md_rhs.get());
      static const auto tt = FieldsTopologicalType(md_rhs.get(), desc);
      if (tt != TopologicalType::Cell) {
        dependence = AddBoundaryExchangeTasks<BoundaryType::any>(
            dependence, tl, md_rhs, pmesh->multilevel,
            [](TaskID id, TaskList *, std::shared_ptr<MeshData<Real>>, bool) {
              return id;
            });
      }
    }

    // We require a local pre- and post-MG sync since multigrid iterations require
    // communication across blocks and partitions on the multigrid levels do not
    // necessarily contain the same blocks as partitions on the leaf grid. This
    // means that without the syncs, leaf partitions can receive messages erroneously
    // receive messages and/or update block data during a MG step.
    auto pre_sync = tl.AddTask(TaskQualifier::local_sync, dependence,
                               []() { return TaskStatus::complete; });
    auto mg = pre_sync;
    for (int level = max_level; level >= min_level; --level) {
      auto partitions = pmesh->GetMultigridBlockPartitions(level);
      if (default_partition_idx < partitions.size()) {
        mg = mg | AddMultiGridTasksPartitionLevel(
                      tl, dependence, partitions[default_partition_idx], pmesh);
      }
    }
    auto post_sync =
        tl.AddTask(TaskQualifier::local_sync, mg, []() { return TaskStatus::complete; });
    return post_sync;
  }

  TaskID AddSetupTasks(TaskList &tl, TaskID dependence, int default_partition_idx,
                       Mesh *pmesh) {
    using namespace utils;

    const auto [min_level, max_level] = GetMinMaxLevel(pmesh);

    auto mg_setup = dependence;
    for (int level = max_level; level >= min_level; --level) {
      auto partitions = pmesh->GetMultigridBlockPartitions(level);
      if (params_.use_couplings) {
        // Probing uses the res_err and temp containers, and the blocks of a level are
        // shared with the next coarser level, so set up one level at a time
        if (default_partition_idx < partitions.size())
          mg_setup = AddMultiGridSetupPartitionLevel(
              tl, mg_setup, partitions[default_partition_idx], pmesh);
        mg_setup = tl.AddTask(TaskQualifier::local_sync, mg_setup,
                              []() { return TaskStatus::complete; });
      } else if (default_partition_idx < partitions.size()) {
        mg_setup =
            mg_setup | AddMultiGridSetupPartitionLevel(
                           tl, dependence, partitions[default_partition_idx], pmesh);
      }
    }
    return mg_setup;
  }

  Real GetSquaredResidualSum() const { return residual.val; }
  int GetCurrentIterations() const { return iter_counter; }

 protected:
  MGParams params_;
  int iter_counter;
  AllReduce<Real> residual;
  // Number of elements on which the solution lives, which normalizes the rms residual
  AllReduce<Real> nelements;
  equations_t eqs_;
  prolongator_t prolongator_;
  restrictor_t restrictor_;
  std::string container_;

  // These functions apparently have to be public to compile with cuda since
  // they contain device side lambdas
 public:
  TaskStatus Jacobi(std::shared_ptr<MeshData<Real>> &md_rhs,
                    std::shared_ptr<MeshData<Real>> &md_Ax,
                    std::shared_ptr<MeshData<Real>> &md_diag,
                    std::shared_ptr<MeshData<Real>> &md_xold,
                    std::shared_ptr<MeshData<Real>> &md_xnew, double weight) {
    static auto desc = parthenon::MakePackDescriptorFromTypeList<FieldTL>(md_rhs.get());
    static const auto tt = utils::FieldsTopologicalType(md_rhs.get(), desc);
    auto pack_rhs = desc.GetPack(md_rhs.get());
    auto pack_Ax = desc.GetPack(md_Ax.get());
    auto pack_diag = desc.GetPack(md_diag.get());
    auto pack_xold = desc.GetPack(md_xold.get());
    auto pack_xnew = desc.GetPack(md_xnew.get());
    utils::ForEachElement(tt, [&](auto el) {
      JacobiElement<decltype(el)::value>(md_rhs, pack_rhs, pack_Ax, pack_diag, pack_xold,
                                         pack_xnew, weight);
    });
    return TaskStatus::complete;
  }

  template <TopologicalElement te, class pack_t>
  void JacobiElement(std::shared_ptr<MeshData<Real>> &md_rhs, const pack_t &pack_rhs,
                     const pack_t &pack_Ax, const pack_t &pack_diag,
                     const pack_t &pack_xold, const pack_t &pack_xnew, double weight) {
    using namespace parthenon;
    IndexRange ib = md_rhs->GetBoundsI(IndexDomain::interior, te);
    IndexRange jb = md_rhs->GetBoundsJ(IndexDomain::interior, te);
    IndexRange kb = md_rhs->GetBoundsK(IndexDomain::interior, te);

    const int scratch_size = 0;
    const int scratch_level = 0;
    parthenon::par_for_outer(
        DEFAULT_OUTER_LOOP_PATTERN, "Jacobi", DevExecSpace(), scratch_size, scratch_level,
        0, pack_rhs.GetNBlocks() - 1, kb.s, kb.e,
        KOKKOS_LAMBDA(parthenon::team_mbr_t member, const int b, const int k) {
          const int nvars = pack_rhs.GetUpperBound(b) - pack_rhs.GetLowerBound(b) + 1;
          for (int c = 0; c < nvars; ++c) {
            Real *Ax = &pack_Ax(b, te, c, k, jb.s, ib.s);
            Real *diag = &pack_diag(b, te, c, k, jb.s, ib.s);
            Real *prhs = &pack_rhs(b, te, c, k, jb.s, ib.s);
            Real *xo = &pack_xold(b, te, c, k, jb.s, ib.s);
            Real *xn = &pack_xnew(b, te, c, k, jb.s, ib.s);
            // Use ptr arithmetic to get the number of points we need to go over
            // (including ghost zones) to get from (k, jb.s, ib.s) to (k, jb.e, ib.e)
            const int npoints = &pack_Ax(b, te, c, k, jb.e, ib.e) - Ax + 1;
            parthenon::par_for_inner(
                DEFAULT_INNER_LOOP_PATTERN, member, 0, npoints - 1, [&](const int idx) {
                  const Real off_diag = Ax[idx] - diag[idx] * xo[idx];
                  const Real val = prhs[idx] - off_diag;
                  xn[idx] =
                      weight * robust::ratio(val, diag[idx]) + (1.0 - weight) * xo[idx];
                });
          }
        });
  }

  // Containers holding 1 / A_nn and the off-diagonal couplings of A on the multigrid
  // level of the partition. They are per level because a block is on up to two levels
  // and its couplings at boundaries differ between them.
  auto GetCouplingData(std::shared_ptr<BlockListPartition> partition, Mesh *pmesh) {
    const std::string level = std::to_string(partition->grid.multigrid_level());
    auto md_inv_diag =
        pmesh->mesh_data.Add(container_inv_diag + level, partition, sol_fields);
    std::vector<std::shared_ptr<MeshData<Real>>> md_off;
    for (int e = 0; e < 2 * pmesh->ndim; ++e)
      md_off.push_back(pmesh->mesh_data.Add(
          container_off_diag + std::to_string(e) + "_" + level, partition, sol_fields));
    return std::make_pair(md_inv_diag, md_off);
  }

  // Whether the couplings of A are stored on the grid of md
  bool HasCouplings(std::shared_ptr<MeshData<Real>> &md, Mesh *pmesh) {
    if (!params_.use_couplings) return false;
    if constexpr (has_AxCorrectsFluxes<equations_t>::value) {
      return !eqs_.AxCorrectsFluxes(md);
    } else {
      return !(pmesh->multilevel && md->grid.type() == GridType::leaf);
    }
  }

  // Exchange same-level ghosts of md without setting physical boundaries
  TaskID AddSameLevelExchange(TaskList &tl, TaskID dependence,
                              std::shared_ptr<MeshData<Real>> &md, Mesh *pmesh) {
    return AddBoundaryExchangeTasks<BoundaryType::gmg_same>(
        dependence, tl, md, pmesh->multilevel,
        [](TaskID id, TaskList *, std::shared_ptr<MeshData<Real>>, bool) { return id; });
  }

  TaskID AddCouplingSetup(TaskList &tl, TaskID dependence,
                          std::shared_ptr<BlockListPartition> partition, Mesh *pmesh) {
    using namespace utils;
    auto &md = pmesh->mesh_data.Add(container_base, partition,
                                    pmesh->mesh_data.GetCreationFields(container_base));
    auto &md_probe = pmesh->mesh_data.Add(container_res_err, partition, sol_fields);
    auto &md_ax = pmesh->mesh_data.Add(container_temp, partition, sol_fields);
    auto [md_inv_diag, md_off] = GetCouplingData(partition, pmesh);

    auto guard = TimingAccumulatorGuard(solver_timings.GetOrAddAndRegister(
        GetTimeLabel("Setup couplings", partition), tl));
    // The physical boundary conditions fold the coupling to a ghost into the diagonal
    auto task = dependence;
    for (int colour = 0; colour < 2 * pmesh->ndim + 1; ++colour) {
      task = tl.AddTask(task, TF(couplings::SetProbe<FieldTL>), md_probe, colour);
      task = tl.AddTask(task, TF(BCFunc), md_probe, false);
      task = eqs_.Ax(tl, task, md, md_probe, md_ax);
      task = tl.AddTask(task, TF(couplings::ExtractCouplings<FieldTL>), md_ax, colour,
                        md_inv_diag, md_off);
    }
    if (params_.block_overlap > 0) {
      task = AddSameLevelExchange(tl, task, md_inv_diag, pmesh);
      for (auto &md_e : md_off)
        task = AddSameLevelExchange(tl, task, md_e, pmesh);
      task = tl.AddTask(task, TF(couplings::FreezeOverlapGhosts<FieldTL>), md_inv_diag,
                        params_.block_overlap);
    }
    return task;
  }

  TaskID AddCouplingJacobiIteration(TaskList &tl, TaskID depends_on, Real omega,
                                    std::shared_ptr<BlockListPartition> partition,
                                    Mesh *pmesh, bool input_is_zero,
                                    bool ghosts_current) {
    using namespace utils;
    auto &md_rhs = pmesh->mesh_data.Add(container_rhs, partition, sol_fields);
    auto &md_temp = pmesh->mesh_data.Add(container_temp, partition, sol_fields);
    auto &md_u = pmesh->mesh_data.Add(container_u, partition, sol_fields);
    auto [md_inv_diag, md_off] = GetCouplingData(partition, pmesh);
    auto comm = depends_on;
    if (!input_is_zero && !ghosts_current) {
      auto time_comm =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Boundary", partition), tl);
      time_comm->StartCollectingTasks();
      comm = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(depends_on, tl, md_u,
                                                              pmesh->multilevel, BCFunc);
      time_comm->StopCollectingTasks();
    }
    auto guard = TimingAccumulatorGuard(
        solver_timings.GetOrAddAndRegister(GetTimeLabel("Jacobi", partition), tl));
    auto jacobi = tl.AddTask(comm, TF(couplings::CouplingJacobi<FieldTL>), md_inv_diag,
                             md_off, md_rhs, md_u, md_temp, omega, input_is_zero);
    return tl.AddTask(jacobi, TF(CopyData<FieldTL, true>), md_temp, md_u);
  }

  TaskID AddBlockGS(TaskList &tl, TaskID depends_on,
                    std::shared_ptr<BlockListPartition> partition, bool pre_smooth,
                    Mesh *pmesh, bool input_is_zero, bool ghosts_current) {
    using namespace utils;
    auto &md = pmesh->mesh_data.Add(container_base, partition,
                                    pmesh->mesh_data.GetCreationFields(container_base));
    auto &md_rhs = pmesh->mesh_data.Add(container_rhs, partition, sol_fields);
    auto &md_u = pmesh->mesh_data.Add(container_u, partition, sol_fields);
    const int sweeps = params_.block_sweeps;

    // BlockGS updates u in place, so the ghost layers beyond the first keep their values
    // from one V-cycle to the next unless they are exchanged. With CommunicateOne they
    // are not, and with base_block_coarsenings >= 1 that stalls multigrid on AMR grids
    // (SRJ is unaffected because it copies all of temp, ghosts included, into u). The
    // overlap also reads those layers.
    if (md_u->NumBlocks() > 0) {
      for (auto &v : md_u->GetBlockData(0)->GetVariableVector())
        PARTHENON_REQUIRE(!v->IsSet(Metadata::CommunicateOne),
                          "BlockGS needs all ghost layers of the solution fields to be "
                          "exchanged, which CommunicateOne prevents.");
    }
    auto guard = TimingAccumulatorGuard(
        solver_timings.GetOrAddAndRegister(GetTimeLabel("BlockGS", partition), tl));
    // A block reads its ghosts, so a zero input has to be zero there too
    auto task = depends_on;
    if (input_is_zero) {
      task = tl.AddTask(task, TF(couplings::SetToZeroWithGhosts<FieldTL>), md_u);
    } else if (!ghosts_current) {
      task = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(task, tl, md_u,
                                                              pmesh->multilevel, BCFunc);
    }

    if (!HasCouplings(md, pmesh)) {
      // Half sweeps through Ax, without overlap. The physical boundaries depend on u.
      auto &md_diag = pmesh->mesh_data.Add(container_diag, partition, sol_fields);
      auto &md_ax = pmesh->mesh_data.Add(container_temp, partition, sol_fields);
      for (int step = 0; step < 2 * sweeps; ++step) {
        if (step > 0) task = tl.AddTask(task, TF(BCFunc), md_u, false);
        task = eqs_.Ax(tl, task, md, md_u, md_ax);
        task = tl.AddTask(task, TF(couplings::ColourJacobiFromAx<FieldTL>), md_rhs, md_ax,
                          md_diag, md_u, step % 2);
      }
      return task;
    }

    auto [md_inv_diag, md_off] = GetCouplingData(partition, pmesh);
    const int overlap = params_.block_overlap;
    // The rhs of a level is fixed during a V-cycle, so the post-smoother reuses the
    // exchange. It is done after that of u rather than concurrently with it.
    if (overlap > 0 && pre_smooth) task = AddSameLevelExchange(tl, task, md_rhs, pmesh);
    return tl.AddTask(task, TF(couplings::BlockRBGS<FieldTL>), md_inv_diag, md_off,
                      md_rhs, md_u, sweeps, overlap);
  }

  std::string GetTimeLabel(const std::string &name, int level) {
    return "MG: " + name + " [level = " + std::to_string(level) + "]";
  }

  std::string GetTimeLabel(const std::string &name,
                           const std::shared_ptr<BlockListPartition> &partition) {
    return GetTimeLabel(name, partition->grid.multigrid_level());
  }

  TaskID AddJacobiIteration(TaskList &tl, TaskID depends_on, Real omega,
                            std::shared_ptr<BlockListPartition> partition, Mesh *pmesh,
                            bool input_is_zero, bool ghosts_current = false) {
    using namespace utils;

    auto &md_base = pmesh->mesh_data.Add(
        container_base, partition, pmesh->mesh_data.GetCreationFields(container_base));
    if (HasCouplings(md_base, pmesh))
      return AddCouplingJacobiIteration(tl, depends_on, omega, partition, pmesh,
                                        input_is_zero, ghosts_current);
    auto &md_rhs = pmesh->mesh_data.Add(container_rhs, partition, sol_fields);
    auto &md_diag = pmesh->mesh_data.Add(container_diag, partition, sol_fields);
    auto &md_ax = pmesh->mesh_data.Add(container_temp, partition, sol_fields);
    auto &md_u = pmesh->mesh_data.Add(container_u, partition, sol_fields);
    auto mat_mult = depends_on;
    if (input_is_zero) {
      mat_mult = tl.AddTask(depends_on, TF(SetToZero<FieldTL, true>), md_ax);
    } else {
      auto comm = depends_on;
      if (!ghosts_current) {
        auto time_comm =
            solver_timings.GetOrAddAndRegister(GetTimeLabel("Boundary", partition), tl);
        time_comm->StartCollectingTasks();
        comm = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(depends_on, tl, md_u,
                                                                pmesh->multilevel, BCFunc);
        time_comm->StopCollectingTasks();
      }

      auto time_ax =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Jacobi Ax", partition), tl);
      time_ax->StartCollectingTasks();
      mat_mult = eqs_.Ax(tl, comm, md_base, md_u, md_ax);
      time_ax->StopCollectingTasks();
    }

    auto guard = TimingAccumulatorGuard(
        solver_timings.GetOrAddAndRegister(GetTimeLabel("Jacobi", partition), tl));
    return tl.AddTask(mat_mult, TF(&MGSolver::Jacobi), this, md_rhs, md_ax, md_diag, md_u,
                      md_u, omega);
  }

  TaskID AddSRJIteration(TaskList &tl, TaskID depends_on,
                         std::shared_ptr<BlockListPartition> partition, bool pre_smooth,
                         Mesh *pmesh) {
    using namespace utils;

    const int level = partition->grid.multigrid_level();
    const auto [min_level, max_level] = GetMinMaxLevel(pmesh);

    auto timing_guard = TimingAccumulatorGuard(
        solver_timings.GetOrAddAndRegister(GetTimeLabel("Smooth", partition), tl));

    const int stages = pre_smooth ? pre_stages : post_stages;

    const int ndim = pmesh->ndim;
    // Without FAS, u on a coarser level is zeroed before the pre-smoother
    const bool do_FAS = UseFAS(level, pmesh);
    const bool in_is_zero =
        pre_smooth && (level == max_level ? initial_guess_is_zero : !do_FAS);
    // With FAS, the ghosts of u on a coarser level are exchanged to form the rhs just
    // before the pre-smoother, so its first step need not exchange them again
    const bool ghosts_current = pre_smooth && level < max_level && do_FAS;
    if ((pre_smooth ? params_.presmoother : params_.postsmoother) == "BlockGS")
      return AddBlockGS(tl, depends_on, partition, pre_smooth, pmesh, in_is_zero,
                        ghosts_current);
    if (stages == 0) {
      return depends_on;
    } else if (stages == 1) {
      return AddJacobiIteration(tl, depends_on, 0.666, partition, pmesh, in_is_zero,
                                ghosts_current);
    } else if (stages == 2) {
      // Damping factors from Yang & Mittal (2017)
      const std::array<std::array<Real, 2>, 3> omega{
          {{0.8723, 0.5395}, {1.3895, 0.5617}, {1.7319, 0.5695}}};
      auto jacobi1 = AddJacobiIteration(tl, depends_on, omega[ndim - 1][0], partition,
                                        pmesh, in_is_zero, ghosts_current);
      return AddJacobiIteration(tl, jacobi1, omega[ndim - 1][1], partition, pmesh, false);
    } else if (stages == 3) {
      // Damping factors from Yang & Mittal (2017)
      const std::array<std::array<Real, 3>, 3> omega{
          {{0.9372, 0.6667, 0.5173}, {1.6653, 0.8000, 0.5264}, {2.2473, 0.8571, 0.5296}}};
      auto jacobi1 = AddJacobiIteration(tl, depends_on, omega[ndim - 1][0], partition,
                                        pmesh, in_is_zero, ghosts_current);
      auto jacobi2 =
          AddJacobiIteration(tl, jacobi1, omega[ndim - 1][1], partition, pmesh, false);
      return AddJacobiIteration(tl, jacobi2, omega[ndim - 1][2], partition, pmesh, false);
    } else {
      PARTHENON_FAIL("More than three stages not implemented.");
      return depends_on;
    }
  }

  TaskID AddMultiGridSetupPartitionLevel(TaskList &tl, TaskID dependence,
                                         std::shared_ptr<BlockListPartition> partition,
                                         Mesh *pmesh) {
    using namespace utils;

    const int level = partition->grid.multigrid_level();
    const auto [min_level, max_level] = GetMinMaxLevel(pmesh);

    auto &md = pmesh->mesh_data.Add(container_base, partition,
                                    pmesh->mesh_data.GetCreationFields(container_base));
    auto &md_diag = pmesh->mesh_data.Add(container_diag, partition, sol_fields);

    auto task_out = dependence;
    if (level < max_level) {
      auto timing_guard = TimingAccumulatorGuard(solver_timings.GetOrAddAndRegister(
          GetTimeLabel("Setup restrict recv", partition), tl));
      task_out =
          tl.AddTask(task_out, TF(ReceiveBoundBufs<BoundaryType::gmg_restrict_recv>), md);
      task_out = tl.AddTask(task_out, TF(SetBounds<BoundaryType::gmg_restrict_recv>), md);
    }
    auto timer = solver_timings.GetOrAddAndRegister(
        GetTimeLabel("Setup restrict send", partition), tl);
    timer->StartCollectingTasks();
    task_out = tl.AddTask(task_out, TF(&equations_t::SetDiagonal), &eqs_, md, md_diag);
    timer->StopCollectingTasks();
    if (HasCouplings(md, pmesh))
      task_out = AddCouplingSetup(tl, task_out, partition, pmesh);

    // If we are finer than the coarsest level:
    if (level > min_level) {
      auto timing_guard = TimingAccumulatorGuard(solver_timings.GetOrAddAndRegister(
          GetTimeLabel("Setup restrict send", partition), tl));
      task_out =
          tl.AddTask(task_out, TF(SendBoundBufs<BoundaryType::gmg_restrict_send>), md);
    }

    // The boundaries are not up to date on return
    return task_out;
  }

  TaskID AddMultiGridTasksPartitionLevel(TaskList &tl, TaskID dependence,
                                         std::shared_ptr<BlockListPartition> partition,
                                         Mesh *pmesh) {
    using namespace utils;

    const int level = partition->grid.multigrid_level();
    const auto [min_level, max_level] = GetMinMaxLevel(pmesh);

    const bool do_FAS = UseFAS(level, pmesh);

    auto &md = pmesh->mesh_data.Add(container_base, partition,
                                    pmesh->mesh_data.GetCreationFields(container_base));
    auto &md_u = pmesh->mesh_data.Add(container_u, partition, sol_fields);
    auto &md_rhs = pmesh->mesh_data.Add(container_rhs, partition, sol_fields);
    auto &md_res_err = pmesh->mesh_data.Add(container_res_err, partition, sol_fields);
    auto &md_temp = pmesh->mesh_data.Add(container_temp, partition, sol_fields);
    auto &md_u0 = pmesh->mesh_data.Add(container_u0, partition, sol_fields);
    auto &md_diag = pmesh->mesh_data.Add(container_diag, partition, sol_fields);
    // Use a separate comm lane (i.e. set of communication buffers). This requires
    // gmg_restrict_* to have at least two lanes, which the Mesh constructor sets up
    // when multigrid is enabled (see SetNumberOfCommLanes in mesh.cpp)
    md_res_err->SetCommLane(BoundaryType::gmg_restrict_send, 1);
    md_res_err->SetCommLane(BoundaryType::gmg_restrict_recv, 1);
    auto timer_guard_total = TimingAccumulatorGuard(
        solver_timings.GetOrAddAndRegister(GetTimeLabel("Total", partition), tl));

    // 0. Receive residual from coarser level if there is one
    auto set_from_finer = dependence;
    if (level < max_level) {
      // Fill fields with restricted values
      // TODO(LFR): Need to make sure that this communication pattern is ok, since we are
      //            trying to concurrently communicate on two stages
      auto timer = solver_timings.GetOrAddAndRegister(
          GetTimeLabel("Restrict recv", partition), tl);
      timer->StartCollectingTasks();
      // Without FAS u is zeroed, so only the residual is restricted to this level
      if (do_FAS) {
        auto recv_u = tl.AddTask(
            dependence, TF(ReceiveBoundBufs<BoundaryType::gmg_restrict_recv>), md_u);
        set_from_finer = tl.AddTask(recv_u,
                                    TF(SetBounds<BoundaryType::gmg_restrict_recv>), md_u);
      }
      auto recv_from_finer =
          tl.AddTask(set_from_finer,
                     TF(ReceiveBoundBufs<BoundaryType::gmg_restrict_recv>), md_res_err);
      set_from_finer = tl.AddTask(
          recv_from_finer, TF(SetBounds<BoundaryType::gmg_restrict_recv>), md_res_err);
      timer->StopCollectingTasks();
      // 1. Copy residual from dual purpose communication field to the rhs, should be
      // actual RHS for finest level
      if (!do_FAS) {
        // The boundary blocks of a composite grid hold the error of the coarser grid, on
        // which they are fine blocks, so they are zero until it has been solved for. That
        // grid also has no FAS, so it does not need their u.
        auto zero_u = tl.AddTask(set_from_finer, TF(SetToZero<FieldTL, false>), md_u);
        auto copy_rhs =
            tl.AddTask(set_from_finer, TF(CopyData<FieldTL, true>), md_res_err, md_rhs);
        set_from_finer = zero_u | copy_rhs;
      } else {
        // TODO(LFR): Determine if this boundary exchange task is required, I think it is
        // to make sure that the boundaries of the restricted u are up to date before
        // calling Ax. That being said, at least in one case commenting this line out
        // didn't seem to impact the solution.
        auto timer_guard = TimingAccumulatorGuard(
            solver_timings.GetOrAddAndRegister(GetTimeLabel("Ax rhs", partition), tl));
        auto timer_comm =
            solver_timings.GetOrAddAndRegister(GetTimeLabel("Boundary", partition), tl);
        timer_comm->StartCollectingTasks();
        set_from_finer = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(
            set_from_finer, tl, md_u, pmesh->multilevel, BCFunc);
        timer_comm->StopCollectingTasks();
        set_from_finer =
            tl.AddTask(set_from_finer, TF(CopyData<FieldTL, true>), md_u, md_u0);
        // This should set the rhs only in blocks that correspond to interior nodes, the
        // RHS of leaf blocks that are on this GMG level should have already been set on
        // entry into multigrid
        set_from_finer = eqs_.Ax(tl, set_from_finer, md, md_u, md_temp);
        set_from_finer =
            tl.AddTask(set_from_finer, TF(AddFieldsAndStoreInteriorSelect<FieldTL, true>),
                       md_temp, md_res_err, md_rhs, 1.0, 1.0, true);
      }
    }

    // 2. Do pre-smooth and fill solution on this level
    auto pre_smooth = AddSRJIteration(tl, set_from_finer, partition, true, pmesh);
    // If we are finer than the coarsest level:
    auto post_smooth = pre_smooth;
    if (level > min_level) {
      auto timer_ax =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Ax residual", partition), tl);
      timer_ax->StartCollectingTasks();
      // 3. Communicate same level boundaries so that u is up to date everywhere
      auto timer_comm =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Boundary", partition), tl);
      timer_comm->StartCollectingTasks();
      auto comm_u = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(
          pre_smooth, tl, md_u, pmesh->multilevel, BCFunc);
      timer_comm->StopCollectingTasks();

      // 4. Caclulate residual and store in communication field
      auto residual = eqs_.Ax(tl, comm_u, md, md_u, md_temp);
      residual = tl.AddTask(residual, TF(AddFieldsAndStoreInteriorSelect<FieldTL, true>),
                            md_rhs, md_temp, md_res_err, 1.0, -1.0, false);
      timer_ax->StopCollectingTasks();

      // 5. Restrict communication field and send to next level
      // TODO(LFR): Other place where we are receiving two stage communication
      auto timer_res = solver_timings.GetOrAddAndRegister(
          GetTimeLabel("Restrict send", partition), tl);
      timer_res->StartCollectingTasks();
      auto communicate_to_coarse = residual;
      const bool coarser_FAS = UseFAS(level - 1, pmesh);
      if constexpr (has_Restrict<decltype(restrictor_), FieldTL>::value) {
        if (coarser_FAS) {
          communicate_to_coarse =
              restrictor_.template Restrict<FieldTL>(tl, communicate_to_coarse, md_u);
          communicate_to_coarse = tl.AddTask(
              communicate_to_coarse,
              TF(SendBoundBufsNoRestrict<BoundaryType::gmg_restrict_send>), md_u);
        }
        communicate_to_coarse =
            restrictor_.template Restrict<FieldTL>(tl, communicate_to_coarse, md_res_err);
        communicate_to_coarse = tl.AddTask(
            communicate_to_coarse,
            TF(SendBoundBufsNoRestrict<BoundaryType::gmg_restrict_send>), md_res_err);
      } else {
        if (coarser_FAS)
          communicate_to_coarse = tl.AddTask(
              residual, TF(SendBoundBufs<BoundaryType::gmg_restrict_send>), md_u);
        communicate_to_coarse =
            tl.AddTask(communicate_to_coarse,
                       TF(SendBoundBufs<BoundaryType::gmg_restrict_send>), md_res_err);
      }
      timer_res->StopCollectingTasks();

      // 6. Receive error field into communication field and prolongate
      auto timer_pro =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Prolong recv", partition), tl);
      timer_pro->StartCollectingTasks();
      auto recv_from_coarser =
          tl.AddTask(communicate_to_coarse,
                     TF(ReceiveBoundBufs<BoundaryType::gmg_prolongate_recv>), md_res_err);
      auto set_from_coarser =
          tl.AddTask(recv_from_coarser, TF(SetBounds<BoundaryType::gmg_prolongate_recv>),
                     md_res_err);
      auto prolongate =
          prolongator_.template Prolongate<FieldTL>(tl, set_from_coarser, md_res_err);
      timer_pro->StopCollectingTasks();

      // 7. Correct solution on this level with res_err field and store in
      //    communication field
      auto timer_u =
          solver_timings.GetOrAddAndRegister(GetTimeLabel("Update u", partition), tl);
      timer_u->StartCollectingTasks();
      auto update_sol = tl.AddTask(prolongate, TF(AddFieldsAndStore<FieldTL, true>), md_u,
                                   md_res_err, md_u, 1.0, 1.0);
      timer_u->StopCollectingTasks();

      // 8. Post smooth using communication field and stored RHS
      post_smooth = AddSRJIteration(tl, update_sol, partition, false, pmesh);

    } else {
      post_smooth = tl.AddTask(pre_smooth, TF(CopyData<FieldTL, true>), md_u, md_res_err);
    }

    // 9. Send communication field to next finer level (should be error field for that
    // level)
    TaskID last_task = post_smooth;
    if (level < max_level) {
      auto timer_guard = TimingAccumulatorGuard(solver_timings.GetOrAddAndRegister(
          GetTimeLabel("Prolong send", partition), tl));
      auto copy_over = post_smooth;
      if (!do_FAS) {
        copy_over =
            tl.AddTask(post_smooth, TF(CopyData<FieldTL, true>), md_u, md_res_err);
      } else {
        auto calc_err = tl.AddTask(post_smooth, TF(AddFieldsAndStore<FieldTL, true>),
                                   md_u, md_u0, md_res_err, 1.0, -1.0);
        copy_over = calc_err;
      }
      // This is required to make sure boundaries of res_err are up to date before
      // prolongation
      auto boundary = copy_over;
      if (!constant_prolongation) {
        auto timer_comm =
            solver_timings.GetOrAddAndRegister(GetTimeLabel("Boundary", partition), tl);
        timer_comm->StartCollectingTasks();
        boundary = AddBoundaryExchangeTasks<BoundaryType::gmg_same>(
            copy_over, tl, md_res_err, pmesh->multilevel, BCFunc);
        timer_comm->StopCollectingTasks();
      }
      last_task = tl.AddTask(
          boundary, TF(SendBoundBufs<BoundaryType::gmg_prolongate_send>), md_res_err);
    }
    // The boundaries are not up to date on return
    return last_task;
  }
};

} // namespace solvers

} // namespace parthenon

#endif // SOLVERS_MG_SOLVER_HPP_
