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

#ifndef EXAMPLE_POISSON_GMG_ELEMENT_POISSON_EQUATION_HPP_
#define EXAMPLE_POISSON_GMG_ELEMENT_POISSON_EQUATION_HPP_

#include <memory>
#include <string>

#include <kokkos_abstraction.hpp>
#include <parthenon/package.hpp>
#include <solvers/solver_utils.hpp>

namespace poisson_package {
using parthenon::Real;

// Implements A.x = x - alpha Laplacian(x) for a field x on faces, edges or nodes, where
// the Laplacian is applied to each component with the standard second order stencil on
// that component's (staggered) grid. For a face field on a uniform Cartesian grid this
// is the same as x + alpha (curl curl x - grad div x). Ghost elements must be up to date
// before calling Ax. Fine-coarse boundaries are treated by the ghost prolongation and
// restriction alone, so the operator is not symmetric there. With dirichlet set, the
// elements on a physical boundary hold the boundary value, so A is the identity there.
template <class var_t>
class ElementPoissonEquation {
 public:
  using IndependentVars = parthenon::TypeList<var_t>;

  Real alpha;
  bool dirichlet;

  ElementPoissonEquation(parthenon::ParameterInput *pin, const std::string &label) {
    alpha = pin->GetOrAddReal(label, "alpha", 1.0);
    dirichlet = pin->GetOrAddString(label, "boundary", "periodic",
                                    {"periodic", "dirichlet"}) == "dirichlet";
  }

  // The cells have equal volumes. The rows of the Dirichlet boundary elements do not
  // couple to their neighbors, but the rows of the neighbors couple to them.
  bool FluxesAreSymmetric() const { return !dirichlet; }

  parthenon::TaskID Ax(parthenon::TaskList &tl, parthenon::TaskID depends_on,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                       std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    return tl.AddTask(depends_on, &ElementPoissonEquation::Apply<false>, this, md_in,
                      md_out);
  }

  // The diagonal is exact, since there are no flux corrections
  parthenon::TaskStatus SetDiagonal(std::shared_ptr<parthenon::MeshData<Real>> &md_mat,
                                    std::shared_ptr<parthenon::MeshData<Real>> &md_diag) {
    return Apply<true>(md_diag, md_diag);
  }

  // Store A.in in out, or the diagonal of A in out if diagonal is true
  template <bool diagonal>
  parthenon::TaskStatus Apply(std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                              std::shared_ptr<parthenon::MeshData<Real>> &md_out) {
    static auto desc = parthenon::MakePackDescriptor<var_t>(md_in.get());
    static const auto tt =
        parthenon::solvers::utils::FieldsTopologicalType(md_in.get(), desc);
    auto pack_in = desc.GetPack(md_in.get());
    auto pack_out = desc.GetPack(md_out.get());
    parthenon::solvers::utils::ForEachElement(tt, [&](auto el) {
      ApplyElement<decltype(el)::value, diagonal>(md_in, pack_in, pack_out);
    });
    return parthenon::TaskStatus::complete;
  }

  template <parthenon::TopologicalElement te, bool diagonal, class pack_t>
  void ApplyElement(std::shared_ptr<parthenon::MeshData<Real>> &md_in,
                    const pack_t &pack_in, const pack_t &pack_out) {
    using namespace parthenon;
    const int ndim = md_in->GetMeshPointer()->ndim;
    IndexRange ib = md_in->GetBoundsI(IndexDomain::interior, te);
    IndexRange jb = md_in->GetBoundsJ(IndexDomain::interior, te);
    IndexRange kb = md_in->GetBoundsK(IndexDomain::interior, te);

    const Real a = alpha;
    const bool fixed_boundary = dirichlet;
    // Whether the element lies on the block faces normal to each direction
    constexpr bool offi = TopologicalOffsetI(te);
    constexpr bool offj = TopologicalOffsetJ(te);
    constexpr bool offk = TopologicalOffsetK(te);
    parthenon::par_for(
        "ElementPoissonAx", 0, pack_in.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s,
        ib.e, KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
          if (fixed_boundary) {
            // Offset of the neighbor across the block face that the element lies on in
            // a direction, if any
            auto off = [](const bool on, const IndexRange &nb, const int n) {
              return on ? ((n == nb.s) ? -1 : ((n == nb.e) ? 1 : 0)) : 0;
            };
            const int oi = off(offi, ib, i);
            const int oj = off(offj && ndim > 1, jb, j);
            const int ok = off(offk && ndim > 2, kb, k);
            if ((oi != 0 && pack_in.IsPhysicalBoundary(b, 0, 0, oi)) ||
                (oj != 0 && pack_in.IsPhysicalBoundary(b, 0, oj, 0)) ||
                (ok != 0 && pack_in.IsPhysicalBoundary(b, ok, 0, 0))) {
              pack_out(b, te, var_t(), k, j, i) =
                  diagonal ? 1.0 : pack_in(b, te, var_t(), k, j, i);
              return;
            }
          }
          const auto &coords = pack_in.GetCoordinates(b);
          const Real idx1 = 1.0 / coords.template Dxc<X1DIR>(k, j, i);
          const Real idx2 = 1.0 / coords.template Dxc<X2DIR>(k, j, i);
          const Real idx3 = 1.0 / coords.template Dxc<X3DIR>(k, j, i);
          if (diagonal) {
            Real d = 2.0 * idx1 * idx1;
            if (ndim > 1) d += 2.0 * idx2 * idx2;
            if (ndim > 2) d += 2.0 * idx3 * idx3;
            pack_out(b, te, var_t(), k, j, i) = 1.0 + a * d;
          } else {
            auto u = [&](const int kk, const int jj, const int ii) {
              return pack_in(b, te, var_t(), kk, jj, ii);
            };
            const Real u0 = u(k, j, i);
            Real lap = (u(k, j, i + 1) - 2.0 * u0 + u(k, j, i - 1)) * idx1 * idx1;
            if (ndim > 1)
              lap += (u(k, j + 1, i) - 2.0 * u0 + u(k, j - 1, i)) * idx2 * idx2;
            if (ndim > 2)
              lap += (u(k + 1, j, i) - 2.0 * u0 + u(k - 1, j, i)) * idx3 * idx3;
            pack_out(b, te, var_t(), k, j, i) = u0 - a * lap;
          }
        });
  }
};

} // namespace poisson_package

#endif // EXAMPLE_POISSON_GMG_ELEMENT_POISSON_EQUATION_HPP_
