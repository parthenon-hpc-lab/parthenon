//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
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

// Solves (1 - alpha Laplacian) u = rhs for a face, edge or node field u with the linear
// solvers, where rhs = A.u_exact for a chosen u_exact with poisson/use_exact_rhs = true.
// This exercises the solver vector operations on these fields, including counting
// elements shared between blocks once in dot products and residual norms. Otherwise
// rhs = u_exact, which is not of the form A.u on non-owned shared elements, so the
// solution is not known but the solvers must still converge. With poisson/boundary =
// dirichlet, u vanishes on physical boundaries (FixedFace), which should be outflow in
// the input file.

#include <cmath>
#include <memory>
#include <string>

#include <bvals/boundary_conditions_generic.hpp>
#include <parthenon/package.hpp>
#include <solvers/bicgstab_solver.hpp>
#include <solvers/cg_solver.hpp>
#include <solvers/mg_solver.hpp>
#include <solvers/solver_utils.hpp>

#include "element_poisson_equation.hpp"
#include "element_poisson_package.hpp"
#include "poisson_package.hpp"

using namespace parthenon::package::prelude;
using namespace parthenon;

namespace poisson_package {

namespace {
template <CoordinateDirection DIR, BoundaryFunction::BCSide SIDE>
auto GetBC() {
  return [](std::shared_ptr<MeshBlockData<Real>> &rc, bool coarse) -> void {
    using namespace BoundaryFunction;
    GenericBC<DIR, SIDE, BCType::FixedFace, u>(rc, coarse, 0.0);
  };
}

template <class restrictor_t>
std::shared_ptr<solvers::SolverBase>
MakeSolver(const std::string &solver, ParameterInput *pin, const ElementEq &eq) {
  using prolongator_t = solvers::ProlongationBlockInteriorDefault;
  using preconditioner_t = solvers::MGSolver<ElementEq, prolongator_t, restrictor_t>;
  const std::string params = "poisson/solver_params";
  if (solver == "MG") {
    return std::make_shared<preconditioner_t>("base", "u", "rhs", pin, params, eq);
  } else if (solver == "CG") {
    return std::make_shared<solvers::CGSolver<ElementEq, preconditioner_t>>(
        "base", "u", "rhs", pin, params, eq);
  } else if (solver == "BiCGSTAB") {
    return std::make_shared<solvers::BiCGSTABSolver<ElementEq, preconditioner_t>>(
        "base", "u", "rhs", pin, params, eq);
  }
  PARTHENON_FAIL("Unknown solver type " + solver + ".");
  return nullptr;
}

// Set u = u_exact, a smooth field on [-1, 1]^ndim with different components that is
// periodic, or vanishes on the boundary if dirichlet
template <TopologicalElement te, class pack_t>
void SetExactElement(MeshData<Real> *md, const pack_t &pack, const Real phase,
                     const bool dirichlet) {
  const int ndim = md->GetMeshPointer()->ndim;
  IndexRange ib = md->GetBoundsI(IndexDomain::interior, te);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior, te);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior, te);
  parthenon::par_for(
      "ElementPoisson::ProblemGenerator", 0, pack.GetNBlocks() - 1, kb.s, kb.e, jb.s,
      jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const auto &coords = pack.GetCoordinates(b);
        const Real x = coords.template X<1, te>(k, j, i);
        const Real y = coords.template X<2, te>(k, j, i);
        const Real z = coords.template X<3, te>(k, j, i);
        Real val;
        if (dirichlet) {
          val = std::sin(M_PI * x) * (1.0 + 0.5 * std::sin(phase * x));
          if (ndim > 1) val *= std::sin(M_PI * y) * (1.0 + 0.5 * std::cos(phase * y));
          if (ndim > 2) val *= std::sin(M_PI * z);
        } else {
          val = std::sin(M_PI * x + phase);
          if (ndim > 1) val *= std::cos(M_PI * y + 2.0 * phase) + 0.5;
          if (ndim > 2) val *= std::sin(2.0 * M_PI * z + 3.0 * phase) + 2.0;
        }
        pack(b, te, exact(), k, j, i) = val;
        pack(b, te, u(), k, j, i) = val;
      });
}
} // namespace

std::shared_ptr<StateDescriptor> InitializeElement(ParameterInput *pin,
                                                   const std::string &element) {
  auto pkg = std::make_shared<StateDescriptor>("poisson_package");
  pkg->AddParam<>("element", element);

  std::string solver = pin->GetOrAddString("poisson", "solver", "MG");
  pkg->AddParam<>("solver", solver);
  bool use_exact_rhs = pin->GetOrAddBoolean("poisson", "use_exact_rhs", false);
  pkg->AddParam<>("use_exact_rhs", use_exact_rhs);

  ElementEq eq(pin, "poisson");
  pkg->AddParam<>("poisson_equation", eq, Params::Mutability::Mutable);
  pkg->AddParam<>("dirichlet", eq.dirichlet);
  if (eq.dirichlet) {
    using BF = BoundaryFace;
    using BoundaryFunction::BCSide;
    pkg->UserBoundaryFunctions[BF::inner_x1].push_back(GetBC<X1DIR, BCSide::Inner>());
    pkg->UserBoundaryFunctions[BF::inner_x2].push_back(GetBC<X2DIR, BCSide::Inner>());
    pkg->UserBoundaryFunctions[BF::inner_x3].push_back(GetBC<X3DIR, BCSide::Inner>());
    pkg->UserBoundaryFunctions[BF::outer_x1].push_back(GetBC<X1DIR, BCSide::Outer>());
    pkg->UserBoundaryFunctions[BF::outer_x2].push_back(GetBC<X2DIR, BCSide::Outer>());
    pkg->UserBoundaryFunctions[BF::outer_x3].push_back(GetBC<X3DIR, BCSide::Outer>());
  }

  // Multigrid restriction, either full weighting or the restriction operator registered
  // in the field metadata
  const std::string restriction =
      pin->GetOrAddString("poisson", "restriction", "FullWeighting");
  std::shared_ptr<solvers::SolverBase> psolver;
  if (restriction == "FullWeighting") {
    psolver = MakeSolver<solvers::RestrictionFullWeighting>(solver, pin, eq);
  } else if (restriction == "MetadataDefault") {
    psolver = MakeSolver<solvers::RestrictionDefault>(solver, pin, eq);
  } else {
    PARTHENON_FAIL("Unknown restriction " + restriction + ".");
  }
  pkg->AddParam<>("solver_pointer", psolver);

  const auto topo = element == "face"   ? Metadata::Face
                    : element == "edge" ? Metadata::Edge
                                        : Metadata::Node;
  using namespace refinement_ops;
  auto m = Metadata({topo, Metadata::Independent, Metadata::FillGhost,
                     Metadata::GMGRestrict, Metadata::GMGProlongate});
  const std::string internal =
      pin->GetOrAddString("poisson", "internal_prolongation", "Average");
  if (internal == "Average") {
    m.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage,
                            ProlongateInternalAverage>();
  } else if (internal == "TothAndRoe") {
    PARTHENON_REQUIRE(element == "face", "Toth & Roe prolongation is for face fields.");
    m.RegisterRefinementOps<ProlongateSharedLinear, RestrictAverage,
                            ProlongateInternalTothAndRoe>();
  } else {
    PARTHENON_FAIL("Unknown internal prolongation " + internal + ".");
  }
  pkg->AddField<u>(m);
  pkg->AddField<exact>(Metadata({topo, Metadata::Derived, Metadata::OneCopy}));
  return pkg;
}

void ElementProblemGenerator(MeshData<Real> *md) {
  auto desc = MakePackDescriptor<u, exact>(md);
  auto pack = desc.GetPack(md);
  using TE = TopologicalElement;
  auto pkg = md->GetMeshPointer()->packages.Get("poisson_package");
  const auto &element = pkg->Param<std::string>("element");
  const bool dirichlet = pkg->Param<bool>("dirichlet");
  if (element == "face") {
    SetExactElement<TE::F1>(md, pack, 0.3, dirichlet);
    SetExactElement<TE::F2>(md, pack, 1.1, dirichlet);
    SetExactElement<TE::F3>(md, pack, 2.0, dirichlet);
  } else if (element == "edge") {
    SetExactElement<TE::E1>(md, pack, 0.3, dirichlet);
    SetExactElement<TE::E2>(md, pack, 1.1, dirichlet);
    SetExactElement<TE::E3>(md, pack, 2.0, dirichlet);
  } else {
    SetExactElement<TE::NN>(md, pack, 0.3, dirichlet);
  }
}

template <TopologicalElement te, class pack_t>
void StoreElementErrorElement(MeshData<Real> *md, const pack_t &pack) {
  IndexRange ib = md->GetBoundsI(IndexDomain::interior, te);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior, te);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior, te);
  parthenon::par_for(
      "ElementPoisson::StoreError", 0, pack.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e,
      ib.s, ib.e, KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        pack(b, te, exact(), k, j, i) -= pack(b, te, u(), k, j, i);
      });
}

TaskStatus StoreElementError(std::shared_ptr<MeshData<Real>> &md) {
  static auto desc = MakePackDescriptor<u, exact>(md.get());
  static const auto tt = solvers::utils::FieldsTopologicalType(md.get(), desc);
  auto pack = desc.GetPack(md.get());
  solvers::utils::ForEachElement(tt, [&](auto el) {
    StoreElementErrorElement<decltype(el)::value>(md.get(), pack);
  });
  return TaskStatus::complete;
}

} // namespace poisson_package
