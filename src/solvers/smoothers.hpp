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

#ifndef SOLVERS_SMOOTHERS_HPP_
#define SOLVERS_SMOOTHERS_HPP_

#include <algorithm>
#include <memory>
#include <vector>

#include "interface/mesh_data.hpp"
#include "kokkos_abstraction.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/meshblock.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "solvers/solver_utils.hpp"
#include "utils/robust.hpp"

// Kernels of the multigrid smoothers. Jacobi works with any operator, from Ax and the
// (possibly approximate) diagonal of A. The others are for cell-centered operators with
// a (2 ndim + 1)-point stencil,
//
//   (A x)_n = A_nn x_n + sum_m A_nm x_m,
//
// with m running over the lower and upper neighbor of cell n in each direction. The
// rows of A are stored in solver containers that hold the same fields as the unknown:
// one for 1 / A_nn and one for each off-diagonal coupling, numbered 2 d for the lower
// and 2 d + 1 for the upper neighbor in direction d. They are found by probing Ax (see
// SetProbe and ExtractCouplings), which assumes that Ax does not couple different
// components or fields.

namespace parthenon {
namespace solvers {
namespace smoothers {

// The damping factors of the Jacobi steps of scheduled relaxation Jacobi (SRJ) with the
// given number of steps, from Yang & Mittal (2017) for more than one step
inline std::vector<Real> SRJWeights(const int steps, const int ndim) {
  if (steps == 0) return {};
  if (steps == 1) return {0.666};
  if (steps == 2) {
    constexpr Real omega[3][2]{{0.8723, 0.5395}, {1.3895, 0.5617}, {1.7319, 0.5695}};
    return {omega[ndim - 1][0], omega[ndim - 1][1]};
  }
  PARTHENON_REQUIRE(steps == 3, "More than three stages not implemented.");
  constexpr Real omega[3][3]{
      {0.9372, 0.6667, 0.5173}, {1.6653, 0.8000, 0.5264}, {2.2473, 0.8571, 0.5296}};
  return {omega[ndim - 1][0], omega[ndim - 1][1], omega[ndim - 1][2]};
}

namespace impl {
template <TopologicalElement te, class pack_t>
void Jacobi(MeshData<Real> *md, const pack_t &pack_rhs, const pack_t &pack_Ax,
            const pack_t &pack_diag, const pack_t &pack_xold, const pack_t &pack_xnew,
            const Real weight) {
  IndexRange ib = md->GetBoundsI(IndexDomain::interior, te);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior, te);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior, te);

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
          parthenon::par_for_inner(DEFAULT_INNER_LOOP_PATTERN, member, 0, npoints - 1,
                                   [&](const int idx) {
                                     const Real off_diag = Ax[idx] - diag[idx] * xo[idx];
                                     const Real val = prhs[idx] - off_diag;
                                     xn[idx] = weight * robust::ratio(val, diag[idx]) +
                                               (1.0 - weight) * xo[idx];
                                   });
        }
      });
}
} // namespace impl

// One weighted Jacobi step from Ax = A xold and the diagonal of A,
//
//   xnew = (1 - weight) xold + weight (rhs - Ax + diag xold) / diag,
//
// on the interior. md_xnew may be md_xold.
template <class TL>
TaskStatus
Jacobi(std::shared_ptr<MeshData<Real>> &md_rhs, std::shared_ptr<MeshData<Real>> &md_Ax,
       std::shared_ptr<MeshData<Real>> &md_diag, std::shared_ptr<MeshData<Real>> &md_xold,
       std::shared_ptr<MeshData<Real>> &md_xnew, Real weight) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_rhs.get());
  static const auto tt = utils::FieldsTopologicalType(md_rhs.get(), desc);
  auto pack_rhs = desc.GetPack(md_rhs.get());
  auto pack_Ax = desc.GetPack(md_Ax.get());
  auto pack_diag = desc.GetPack(md_diag.get());
  auto pack_xold = desc.GetPack(md_xold.get());
  auto pack_xnew = desc.GetPack(md_xnew.get());
  utils::ForEachElement(tt, [&](auto el) {
    impl::Jacobi<decltype(el)::value>(md_rhs.get(), pack_rhs, pack_Ax, pack_diag,
                                      pack_xold, pack_xnew, weight);
  });
  return TaskStatus::complete;
}

namespace la = loop_abstraction;
// One team per block on the host and one thread per cell with Kokkos, as in Riot
constexpr la::loop_tag kLoopTag = la::default_loop_backend_v == la::loop_backend::kokkos
                                      ? la::loop_tag::boiv
                                      : la::loop_tag::bvoi;
using Space = la::IndexSpace<kLoopTag, la::inner_tag::logical_flat>;
using Range = Space::idx_range_t;
using Delta = la::MemoryOffset;
constexpr int kMaxOffDiagonals = 6;

// One pack of the solution fields for each off-diagonal coupling container
template <class pack_t>
using OffDiagonalPacks = Kokkos::Array<pack_t, kMaxOffDiagonals>;

template <class desc_t>
auto GetOffDiagonalPacks(const desc_t &desc,
                         const std::vector<std::shared_ptr<MeshData<Real>>> &md_off) {
  OffDiagonalPacks<decltype(desc.GetPack(md_off[0].get()))> packs;
  for (int e = 0; e < md_off.size(); ++e)
    packs[e] = desc.GetPack(md_off[e].get());
  return packs;
}

// The domain of the packed blocks of md, extended by halo ghost layers
inline Space MakeSpace(MeshData<Real> *md, const int nblocks, const IndexDomain domain,
                       const int halo) {
  TopologicalElement layout = TopologicalElement::CC;
  if (md->NumBlocks() > 0) {
    for (auto &v : md->GetBlockData(0)->GetVariableVector())
      if (v->IsSet(Metadata::NodeMemAligned)) layout = TopologicalElement::NN;
  }
  return Space(la::NInner(la::chunk_shape::ij_slab), domain, halo, nblocks, md,
               TopologicalElement::CC, layout);
}

inline Space InteriorSpace(MeshData<Real> *md, const int nblocks, const int halo) {
  return MakeSpace(md, nblocks, IndexDomain::interior, halo);
}

// The offsets of the neighbors in directions X1, X2 and X3
inline Kokkos::Array<Delta, 3> GetDeltas(Space &space) {
  return {space.GetDelta(X1DIR), space.GetDelta(X2DIR), space.GetDelta(X3DIR)};
}

// The index in the views of r of a cell (k, j, i) in the chunk of r. Make it before the
// inner loop and use its copy of the deltas in the loop. Captures are read through the
// this pointer of the outer lambda, which clang does not mark dereferenceable, so it
// cannot hoist reads that happen only under a branch of the loop body. In BlockRBGS, the
// deltas are then reloaded for every cell, and the loop loses its unit stride version,
// which makes it 20% slower on the CPU.
struct ViewIndexer {
  KOKKOS_FORCEINLINE_FUNCTION ViewIndexer(const Range &r,
                                          const Kokkos::Array<Delta, 3> &d)
      : ks(r.ks), js(r.js), is(r.is), d(d) {}
  KOKKOS_FORCEINLINE_FUNCTION Delta operator()(const int k, const int j,
                                               const int i) const {
    return (k - ks) * d[2] + (j - js) * d[1] + (i - is) * d[0];
  }
  int ks, js, is;
  Kokkos::Array<Delta, 3> d;
};

// The probing colour (i + 2 j + 3 k) mod (2 ndim + 1). The 2 ndim + 1 cells of a row of
// A all have different colours, and the offset from a cell to the one neighbor of a
// given colour is fixed by the difference of the colours.
KOKKOS_FORCEINLINE_FUNCTION int ProbeColour(const int k, const int j, const int i,
                                            const int ndim) {
  return (i + 2 * j + 3 * k) % (2 * ndim + 1);
}

// Set the fields of md to one on the cells of the given probing colour and to zero
// elsewhere, ghosts included
template <class TL>
TaskStatus SetProbe(std::shared_ptr<MeshData<Real>> &md, int colour) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  auto pack = desc.GetPack(md.get());
  const int ndim = md->GetMeshPointer()->ndim;
  const auto space = MakeSpace(md.get(), pack.GetNBlocks(), IndexDomain::entire, 0);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pack, c);
          la::inner(r, [&](const int k, const int j, const int i) {
            x(k, j, i) = ProbeColour(k, j, i, ndim) == colour ? 1.0 : 0.0;
          });
        }
      });
  return TaskStatus::complete;
}

// Store the entries of A that md_ax = A p holds for the probe p of the given colour. At
// a cell of that colour this is A_nn, of which md_inv_diag gets the inverse. At any
// other cell it is the coupling to the one neighbor of that colour.
template <class TL>
TaskStatus ExtractCouplings(std::shared_ptr<MeshData<Real>> &md_ax, int colour,
                            std::shared_ptr<MeshData<Real>> &md_inv_diag,
                            std::vector<std::shared_ptr<MeshData<Real>>> &md_off) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_ax.get());
  auto pax = desc.GetPack(md_ax.get());
  auto pinv = desc.GetPack(md_inv_diag.get());
  auto poff = GetOffDiagonalPacks(desc, md_off);
  const int ndim = md_ax->GetMeshPointer()->ndim;
  const int ncolours = 2 * ndim + 1;
  const auto space = InteriorSpace(md_ax.get(), pax.GetNBlocks(), 0);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pax.GetLowerBound(b); c <= pax.GetUpperBound(b); ++c) {
          auto ax = la::make_var_view(r, pax, c);
          auto inv = la::make_var_view(r, pinv, c);
          Kokkos::Array<decltype(ax), kMaxOffDiagonals> a;
          for (int e = 0; e < 2 * ndim; ++e)
            a[e] = la::make_var_view(r, poff[e], c);
          la::inner(r, [&](const int k, const int j, const int i) {
            // The neighbor of the probe colour is at offset +-delta in direction
            // (delta - 1), with the upper sign for delta <= ndim
            const int delta = (colour - ProbeColour(k, j, i, ndim) + ncolours) % ncolours;
            if (delta == 0) {
              inv(k, j, i) = robust::ratio(1.0, ax(k, j, i));
            } else {
              const int e = delta <= ndim ? 2 * delta - 1 : 2 * (ncolours - delta) - 2;
              a[e](k, j, i) = ax(k, j, i);
            }
          });
        }
      });
  return TaskStatus::complete;
}

// -1, 0 or 1 for n below, in or above r
KOKKOS_FORCEINLINE_FUNCTION int RegionOffset(const int n, const IndexRange &r) {
  return n < r.s ? -1 : (n > r.e ? 1 : 0);
}

// Set the inverse diagonal in the overlap ghost layers of md_inv_diag to zero, unless
// the cell belongs to a neighbor on the same level. A zero inverse diagonal marks the
// cells that BlockRBGS does not update. The other ghosts hold values the block filled
// itself, by prolongation from a coarser neighbor or from the physical boundary
// conditions, which are not unknowns of the grid. The inverse diagonal must have been
// exchanged.
template <class TL>
TaskStatus FreezeOverlapGhosts(std::shared_ptr<MeshData<Real>> &md_inv_diag,
                               int overlap) {
  using TE = TopologicalElement;
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_inv_diag.get());
  auto pack = desc.GetPack(md_inv_diag.get());
  const IndexRange ib = md_inv_diag->GetBoundsI(IndexDomain::interior, TE::CC);
  const IndexRange jb = md_inv_diag->GetBoundsJ(IndexDomain::interior, TE::CC);
  const IndexRange kb = md_inv_diag->GetBoundsK(IndexDomain::interior, TE::CC);
  // A neighbor only holds the overlap ghosts in a direction if it is at least overlap + 1
  // cells wide there. All blocks of a grid have the same size.
  const bool wide_i = ib.e - ib.s + 1 > overlap;
  const bool wide_j = jb.e - jb.s + 1 > overlap;
  const bool wide_k = kb.e - kb.s + 1 > overlap;
  const auto space = InteriorSpace(md_inv_diag.get(), pack.GetNBlocks(), overlap);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto inv = la::make_var_view(r, pack, c);
          la::inner(r, [&](const int k, const int j, const int i) {
            const int ok = RegionOffset(k, kb);
            const int oj = RegionOffset(j, jb);
            const int oi = RegionOffset(i, ib);
            if (ok == 0 && oj == 0 && oi == 0) return;
            if (pack.IsSameLevelNeighbor(b, ok, oj, oi) && (ok == 0 || wide_k) &&
                (oj == 0 || wide_j) && (oi == 0 || wide_i))
              return;
            inv(k, j, i) = 0.0;
          });
        }
      });
  return TaskStatus::complete;
}

namespace impl {
// rhs_n - sum_m A_nm x_m at the index n, with the neighbor offsets d
template <int NDIM, class view_t, class idx_t>
KOKKOS_FORCEINLINE_FUNCTION Real OffDiagonalResidual(
    const view_t &x, const view_t &rhs, const Kokkos::Array<view_t, kMaxOffDiagonals> &a,
    const Kokkos::Array<Delta, 3> &d, const idx_t &n) {
  Real r = rhs(n) - a[0](n) * x(n - d[0]) - a[1](n) * x(n + d[0]);
  if constexpr (NDIM > 1) r -= a[2](n) * x(n - d[1]) + a[3](n) * x(n + d[1]);
  if constexpr (NDIM > 2) r -= a[4](n) * x(n - d[2]) + a[5](n) * x(n + d[2]);
  return r;
}

template <int NDIM, class TL>
void CouplingJacobi(MeshData<Real> *md_inv_diag,
                    const std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
                    MeshData<Real> *md_rhs, MeshData<Real> *md_in, MeshData<Real> *md_out,
                    const Real omega, const bool input_is_zero) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_in);
  auto pinv = desc.GetPack(md_inv_diag);
  auto poff = GetOffDiagonalPacks(desc, md_off);
  auto prhs = desc.GetPack(md_rhs);
  auto pin = desc.GetPack(md_in);
  auto pout = desc.GetPack(md_out);
  auto space = InteriorSpace(md_in, pin.GetNBlocks(), 0);
  const auto d = GetDeltas(space);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pin.GetLowerBound(b); c <= pin.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pin, c);
          auto rhs = la::make_var_view(r, prhs, c);
          auto out = la::make_var_view(r, pout, c);
          auto inv = la::make_var_view(r, pinv, c);
          Kokkos::Array<decltype(x), kMaxOffDiagonals> a;
          for (int e = 0; e < 2 * NDIM; ++e)
            a[e] = la::make_var_view(r, poff[e], c);
          if (input_is_zero) {
            la::inner(
                r, [&](const Space::inner_idx_t n) { out(n) = omega * rhs(n) * inv(n); });
          } else {
            la::inner(r, [&](const Space::inner_idx_t n) {
              out(n) = (1.0 - omega) * x(n) +
                       omega * OffDiagonalResidual<NDIM>(x, rhs, a, d, n) * inv(n);
            });
          }
        }
      });
}

template <int NDIM, class TL>
void BlockRBGS(MeshData<Real> *md_inv_diag,
               const std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
               MeshData<Real> *md_rhs, MeshData<Real> *md_x, const int sweeps,
               const int overlap) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_x);
  auto pinv = desc.GetPack(md_inv_diag);
  auto poff = GetOffDiagonalPacks(desc, md_off);
  auto prhs = desc.GetPack(md_rhs);
  auto px = desc.GetPack(md_x);
  auto space = InteriorSpace(md_x, px.GetNBlocks(), overlap);
  const auto d = GetDeltas(space);
  // A half sweep only reads cells of the other colour, so it can be in place. With one
  // team per block all half sweeps run in one launch, separated by team barriers.
  // Otherwise each half sweep is its own launch.
  constexpr bool one_launch = Space::loop_tag_v == la::loop_tag::bvoi;
  const int nsteps = 2 * sweeps;
  const int steps_per_launch = one_launch ? nsteps : 1;
  for (int first = 0; first < nsteps; first += steps_per_launch) {
    const int last = first + steps_per_launch;
    la::outer(
        space, KOKKOS_LAMBDA(const Range &r, const int b) {
          for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c) {
            auto x = la::make_var_view(r, px, c);
            auto rhs = la::make_var_view(r, prhs, c);
            auto inv = la::make_var_view(r, pinv, c);
            Kokkos::Array<decltype(x), kMaxOffDiagonals> a;
            for (int e = 0; e < 2 * NDIM; ++e)
              a[e] = la::make_var_view(r, poff[e], c);
            const ViewIndexer index(r, d);
            for (int step = first; step < last; ++step) {
              const int colour = step % 2;
              // The branch skips the stencil of the cells that do not update, which is
              // about three times faster on the CPU than computing it everywhere and
              // selecting.
              la::inner(r, [&](const int k, const int j, const int i) {
                if (((k + j + i) & 1) != colour) return;
                const auto n = index(k, j, i);
                if (inv(n) != 0.0)
                  x(n) = OffDiagonalResidual<NDIM>(x, rhs, a, index.d, n) * inv(n);
              });
              r.TeamBarrier();
            }
          }
        });
  }
}
} // namespace impl

template <class F>
void DispatchNDim(const int ndim, const F &f) {
  if (ndim == 1) {
    f(std::integral_constant<int, 1>());
  } else if (ndim == 2) {
    f(std::integral_constant<int, 2>());
  } else {
    f(std::integral_constant<int, 3>());
  }
}

// One weighted Jacobi step on the interior,
//
//   out = (1 - omega) in + omega (rhs - sum_m A_nm in_m) / A_nn.
//
// If input_is_zero, in is taken to be zero and is not read. Otherwise md_out must differ
// from md_in and the ghosts of md_in must be up to date.
template <class TL>
TaskStatus CouplingJacobi(std::shared_ptr<MeshData<Real>> &md_inv_diag,
                          std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
                          std::shared_ptr<MeshData<Real>> &md_rhs,
                          std::shared_ptr<MeshData<Real>> &md_in,
                          std::shared_ptr<MeshData<Real>> &md_out, Real omega,
                          bool input_is_zero) {
  DispatchNDim(md_in->GetMeshPointer()->ndim, [&](auto nd) {
    impl::CouplingJacobi<decltype(nd)::value, TL>(md_inv_diag.get(), md_off, md_rhs.get(),
                                                  md_in.get(), md_out.get(), omega,
                                                  input_is_zero);
  });
  return TaskStatus::complete;
}

// sweeps red-black Gauss-Seidel sweeps on each block with its ghosts frozen. A sweep
// updates the cells with (i + j + k) even, then the odd ones. With overlap > 0, it also
// updates the first overlap ghost layers where the inverse diagonal is not zero (see
// FreezeOverlapGhosts), which needs the couplings and the rhs there and x in the next
// layer.
template <class TL>
TaskStatus BlockRBGS(std::shared_ptr<MeshData<Real>> &md_inv_diag,
                     std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
                     std::shared_ptr<MeshData<Real>> &md_rhs,
                     std::shared_ptr<MeshData<Real>> &md_x, int sweeps, int overlap) {
  DispatchNDim(md_x->GetMeshPointer()->ndim, [&](auto nd) {
    impl::BlockRBGS<decltype(nd)::value, TL>(md_inv_diag.get(), md_off, md_rhs.get(),
                                             md_x.get(), sweeps, overlap);
  });
  return TaskStatus::complete;
}

// x += (rhs - Ax) / diag on the interior cells with (i + j + k) % 2 == colour. With the
// physical boundary ghosts set from x before Ax, this is a half sweep of BlockRBGS
// without overlap, for grids where Ax couples blocks through flux correction.
template <class TL>
TaskStatus ColourJacobiFromAx(std::shared_ptr<MeshData<Real>> &md_rhs,
                              std::shared_ptr<MeshData<Real>> &md_ax,
                              std::shared_ptr<MeshData<Real>> &md_diag,
                              std::shared_ptr<MeshData<Real>> &md_x, int colour) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_x.get());
  auto prhs = desc.GetPack(md_rhs.get());
  auto pax = desc.GetPack(md_ax.get());
  auto pdiag = desc.GetPack(md_diag.get());
  auto px = desc.GetPack(md_x.get());
  auto space = InteriorSpace(md_x.get(), px.GetNBlocks(), 0);
  const auto d = GetDeltas(space);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, px, c);
          auto rhs = la::make_var_view(r, prhs, c);
          auto ax = la::make_var_view(r, pax, c);
          auto diag = la::make_var_view(r, pdiag, c);
          const ViewIndexer index(r, d);
          la::inner(r, [&](const int k, const int j, const int i) {
            if (((k + j + i) & 1) != colour) return;
            const auto n = index(k, j, i);
            x(n) += robust::ratio(rhs(n) - ax(n), diag(n));
          });
        }
      });
  return TaskStatus::complete;
}

// Set the fields of md to zero on the packed blocks, ghosts included
template <class TL>
TaskStatus SetToZeroWithGhosts(std::shared_ptr<MeshData<Real>> &md) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  auto pack = desc.GetPack(md.get());
  const auto space = MakeSpace(md.get(), pack.GetNBlocks(), IndexDomain::entire, 0);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pack, c);
          la::inner(r, [&](const Space::inner_idx_t n) { x(n) = 0.0; });
        }
      });
  return TaskStatus::complete;
}

} // namespace smoothers
} // namespace solvers
} // namespace parthenon

#endif // SOLVERS_SMOOTHERS_HPP_
