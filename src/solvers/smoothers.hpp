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
#include "utils/dispatch.hpp"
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
//
// If the fluxes are symmetric, i.e. A_nm = F_nm / V_n with F symmetric and V_n the
// volume of the cell of index n, the smoothers store F instead of A: 1 / F_nn and the
// upper couplings F_n(n + e_d). The coupling to the lower neighbor m = n - e_d is then
// the upper coupling stored at m, so only 1 + ndim fields are exchanged and read. This
// holds within a block and between blocks on the same level. The lower couplings are only
// kept for the first elements of a block in each direction, whose lower neighbor is a
// ghost that may belong to a block on another level, and are copied to the ghost's upper
// coupling after the exchange (see RestoreLowerCouplings).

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

// The domain of the elements te of the packed blocks of md, extended by halo ghost
// layers. The fields are cell sized unless they are node aligned, or are face, edge or
// node fields that are not cell aligned.
inline Space MakeSpace(MeshData<Real> *md, const int nblocks, const IndexDomain domain,
                       const int halo,
                       const TopologicalElement te = TopologicalElement::CC) {
  TopologicalElement layout = TopologicalElement::CC;
  if (md->NumBlocks() > 0) {
    for (auto &v : md->GetBlockData(0)->GetVariableVector())
      if (v->IsSet(Metadata::NodeMemAligned) ||
          ((v->IsSet(Metadata::Face) || v->IsSet(Metadata::Edge) ||
            v->IsSet(Metadata::Node)) &&
           !v->IsSet(Metadata::CellMemAligned)))
        layout = TopologicalElement::NN;
  }
  return Space(la::NInner(la::chunk_shape::ij_slab), domain, halo, nblocks, md, te,
               layout);
}

namespace impl {
template <TopologicalElement te, class pack_t>
void Jacobi(MeshData<Real> *md, const pack_t &prhs, const pack_t &pax,
            const pack_t &pdiag, const pack_t &pxold, const pack_t &pxnew,
            const Real weight) {
  const auto space = MakeSpace(md, prhs.GetNBlocks(), IndexDomain::interior, 0, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = prhs.GetLowerBound(b); c <= prhs.GetUpperBound(b); ++c) {
          auto rhs = la::make_var_view(r, prhs, te, c);
          auto ax = la::make_var_view(r, pax, te, c);
          auto diag = la::make_var_view(r, pdiag, te, c);
          auto xo = la::make_var_view(r, pxold, te, c);
          auto xn = la::make_var_view(r, pxnew, te, c);
          la::inner(r, [&](const Space::inner_idx_t n) {
            const Real off_diag = ax(n) - diag(n) * xo(n);
            xn(n) = weight * robust::ratio(rhs(n) - off_diag, diag(n)) +
                    (1.0 - weight) * xo(n);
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

// Call f(el, nd) for each topological element el of the fields of type tt, with nd the
// number of dimensions ndim, both as integral constants
template <class F>
void ForEachElementAndNDim(const TopologicalType tt, const int ndim, const F &f) {
  utils::ForEachElement(
      tt, [&](auto el) { DispatchNDim(ndim, [&](auto nd) { f(el, nd); }); });
}

// The probing colour (i + 2 j + 3 k) mod (2 ndim + 1). The 2 ndim + 1 elements of a row
// of A all have different colours, and the offset from an element to the one neighbor
// of a given colour is fixed by the difference of the colours.
KOKKOS_FORCEINLINE_FUNCTION int ProbeColour(const int k, const int j, const int i,
                                            const int ndim) {
  return (i + 2 * j + 3 * k) % (2 * ndim + 1);
}

// -1, 0 or 1 for n below, in or above r
KOKKOS_FORCEINLINE_FUNCTION int RegionOffset(const int n, const IndexRange &r) {
  return n < r.s ? -1 : (n > r.e ? 1 : 0);
}

// The interior elements te of the blocks of md, and whether te is on the nodes in each
// direction, in which case the first and last elements are on the faces of the block
struct ElementBounds {
  ElementBounds(MeshData<Real> *md, const TopologicalElement te) {
    using TE = TopologicalElement;
    ib = md->GetBoundsI(IndexDomain::interior, te);
    jb = md->GetBoundsJ(IndexDomain::interior, te);
    kb = md->GetBoundsK(IndexDomain::interior, te);
    on_faces_i = ib.e > md->GetBoundsI(IndexDomain::interior, TE::CC).e;
    on_faces_j = jb.e > md->GetBoundsJ(IndexDomain::interior, TE::CC).e;
    on_faces_k = kb.e > md->GetBoundsK(IndexDomain::interior, TE::CC).e;
  }
  IndexRange ib, jb, kb;
  bool on_faces_i, on_faces_j, on_faces_k;
};

// Whether block b shares the element at (k, j, i), in its interior or ghosts, with a
// finer block. The finer block owns the element and the exchange takes its value, which
// follows from its stencil and not from that of b, so b must not update its copy. An
// in-place smoother that did would read the copy in the same sweep, and its fixed point
// would not solve the equations.
template <class pack_t>
KOKKOS_FORCEINLINE_FUNCTION bool
SharedWithFinerBlock(const pack_t &pack, const int b, const ElementBounds &eb,
                     const int k, const int j, const int i) {
  // The offsets of the blocks that hold the element in each direction
  auto offsets = [](const int n, const IndexRange &r, const bool on_faces, int &lo,
                    int &hi) {
    lo = hi = RegionOffset(n, r);
    if (on_faces && n == r.s) lo = -1;
    if (on_faces && n == r.e) hi = 1;
  };
  int kl, kh, jl, jh, il, ih;
  offsets(k, eb.kb, eb.on_faces_k, kl, kh);
  offsets(j, eb.jb, eb.on_faces_j, jl, jh);
  offsets(i, eb.ib, eb.on_faces_i, il, ih);
  // Without a neighbor at an offset the level is that of b, and at a physical boundary
  // it is negative
  const int level = pack.GetLevel(b, 0, 0, 0);
  for (int ok = kl; ok <= kh; ++ok)
    for (int oj = jl; oj <= jh; ++oj)
      for (int oi = il; oi <= ih; ++oi)
        if (pack.GetLevel(b, ok, oj, oi) > level) return true;
  return false;
}

namespace impl {
// The kernels for the elements te of the fields, which the functions below call for
// each element. Each component of a face or edge field is on its own staggered grid,
// with the neighbors of an element at +-1 in each index, like a cell.
template <TopologicalElement te, class pack_t>
void SetProbe(MeshData<Real> *md, const pack_t &pack, const int colour) {
  const int ndim = md->GetMeshPointer()->ndim;
  const auto space = MakeSpace(md, pack.GetNBlocks(), IndexDomain::entire, 0, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pack, te, c);
          la::inner(r, [&](const int k, const int j, const int i) {
            x(k, j, i) = ProbeColour(k, j, i, ndim) == colour ? 1.0 : 0.0;
          });
        }
      });
}

template <TopologicalElement te, bool Symmetric, class pack_t>
void ExtractCouplings(MeshData<Real> *md, const pack_t &pax, const int colour,
                      const pack_t &pinv, const OffDiagonalPacks<pack_t> &poff) {
  const int ndim = md->GetMeshPointer()->ndim;
  const int ncolours = 2 * ndim + 1;
  const auto space = MakeSpace(md, pax.GetNBlocks(), IndexDomain::interior, 0, te);
  const Kokkos::Array<int, 3> first{md->GetBoundsI(IndexDomain::interior, te).s,
                                    md->GetBoundsJ(IndexDomain::interior, te).s,
                                    md->GetBoundsK(IndexDomain::interior, te).s};
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pax.GetLowerBound(b); c <= pax.GetUpperBound(b); ++c) {
          auto ax = la::make_var_view(r, pax, te, c);
          auto inv = la::make_var_view(r, pinv, te, c);
          Kokkos::Array<decltype(ax), kMaxOffDiagonals> a;
          for (int e = 0; e < 2 * ndim; ++e)
            a[e] = la::make_var_view(r, poff[e], te, c);
          const auto &coords = pax.GetCoordinates(b);
          la::inner(r, [&](const int k, const int j, const int i) {
            // The neighbor of the probe colour is at offset +-delta in direction
            // (delta - 1), with the upper sign for delta <= ndim
            const int delta = (colour - ProbeColour(k, j, i, ndim) + ncolours) % ncolours;
            const Real v = Symmetric ? coords.CellVolume(k, j, i) : 1.0;
            if (delta == 0) {
              inv(k, j, i) = robust::ratio(1.0, v * ax(k, j, i));
            } else {
              const int e = delta <= ndim ? 2 * delta - 1 : 2 * (ncolours - delta) - 2;
              if constexpr (Symmetric) {
                const int n[3]{i, j, k};
                if (e % 2 == 0 && n[e / 2] != first[e / 2]) return;
              }
              a[e](k, j, i) = v * ax(k, j, i);
            }
          });
        }
      });
}

template <TopologicalElement te, bool Symmetric, class pack_t>
void FreezeOverlapGhosts(MeshData<Real> *md, const pack_t &pack, const int overlap) {
  using TE = TopologicalElement;
  // The interior of the elements te, which includes the elements shared with the
  // neighbors. Every block updates its copy of these.
  const IndexRange ib = md->GetBoundsI(IndexDomain::interior, te);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::interior, te);
  const IndexRange kb = md->GetBoundsK(IndexDomain::interior, te);
  // A neighbor only holds the overlap ghosts in a direction if it is at least overlap + 1
  // cells wide there. This is not the case on the coarsest grids, where blocks can be
  // only one or two cells wide. All blocks of a grid have the same size.
  const IndexRange cib = md->GetBoundsI(IndexDomain::interior, TE::CC);
  const IndexRange cjb = md->GetBoundsJ(IndexDomain::interior, TE::CC);
  const IndexRange ckb = md->GetBoundsK(IndexDomain::interior, TE::CC);
  const bool wide_i = cib.e - cib.s + 1 > overlap;
  const bool wide_j = cjb.e - cjb.s + 1 > overlap;
  const bool wide_k = ckb.e - ckb.s + 1 > overlap;
  const int ndim = md->GetMeshPointer()->ndim;
  const auto space = MakeSpace(md, pack.GetNBlocks(), IndexDomain::interior, overlap, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        // Whether (k, j, i) is in the interior or held by a neighbor on the same level
        auto same_level = [&](const int k, const int j, const int i) {
          const int ok = RegionOffset(k, kb);
          const int oj = RegionOffset(j, jb);
          const int oi = RegionOffset(i, ib);
          if (ok == 0 && oj == 0 && oi == 0) return true;
          return pack.IsSameLevelNeighbor(b, ok, oj, oi) && (ok == 0 || wide_k) &&
                 (oj == 0 || wide_j) && (oi == 0 || wide_i);
        };
        // Whether the upper couplings at (k, j, i) are known. In the physical boundary
        // ghosts they are zero (see RestoreLowerCouplings).
        auto known = [&](const int k, const int j, const int i) {
          return same_level(k, j, i) ||
                 pack.IsPhysicalBoundary(b, RegionOffset(k, kb), RegionOffset(j, jb),
                                         RegionOffset(i, ib));
        };
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto inv = la::make_var_view(r, pack, te, c);
          la::inner(r, [&](const int k, const int j, const int i) {
            if (RegionOffset(k, kb) == 0 && RegionOffset(j, jb) == 0 &&
                RegionOffset(i, ib) == 0)
              return;
            bool update = same_level(k, j, i);
            // The coupling to the lower neighbor is stored there, so it must be known
            if constexpr (Symmetric) {
              update = update && known(k, j, i - 1);
              if (ndim > 1) update = update && known(k, j - 1, i);
              if (ndim > 2) update = update && known(k - 1, j, i);
            }
            if (!update) inv(k, j, i) = 0.0;
          });
        }
      });
}

template <TopologicalElement te, class pack_t>
void RestoreLowerCouplings(MeshData<Real> *md, const OffDiagonalPacks<pack_t> &poff) {
  const int ndim = md->GetMeshPointer()->ndim;
  const IndexRange ib = md->GetBoundsI(IndexDomain::interior, te);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::interior, te);
  const IndexRange kb = md->GetBoundsK(IndexDomain::interior, te);
  // The physical boundary conditions set the ghosts from the interior, so the coupling
  // to a physical boundary ghost is zero. The exchange does not fill these ghosts.
  const auto entire = MakeSpace(md, poff[0].GetNBlocks(), IndexDomain::entire, 0, te);
  la::outer(
      entire, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = poff[0].GetLowerBound(b); c <= poff[0].GetUpperBound(b); ++c) {
          for (int e = 1; e < 2 * ndim; e += 2) {
            auto a = la::make_var_view(r, poff[e], te, c);
            la::inner(r, [&](const int k, const int j, const int i) {
              if (poff[0].IsPhysicalBoundary(b, RegionOffset(k, kb), RegionOffset(j, jb),
                                             RegionOffset(i, ib)))
                a(k, j, i) = 0.0;
            });
          }
        }
      });
  const auto space = MakeSpace(md, poff[0].GetNBlocks(), IndexDomain::interior, 0, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = poff[0].GetLowerBound(b); c <= poff[0].GetUpperBound(b); ++c) {
          Kokkos::Array<decltype(la::make_var_view(r, poff[0], te, c)), kMaxOffDiagonals>
              a;
          for (int e = 0; e < 2 * ndim; ++e)
            a[e] = la::make_var_view(r, poff[e], te, c);
          la::inner(r, [&](const int k, const int j, const int i) {
            if (i == ib.s) a[1](k, j, i - 1) = a[0](k, j, i);
            if (ndim > 1 && j == jb.s) a[3](k, j - 1, i) = a[2](k, j, i);
            if (ndim > 2 && k == kb.s) a[5](k - 1, j, i) = a[4](k, j, i);
          });
        }
      });
}

// v rhs_n - sum_m A_nm x_m at the index n, with the neighbor offsets d. With Symmetric,
// A is F, v is V_n and the coupling to the lower neighbor is the upper coupling stored
// there. Otherwise v is 1.
template <int NDIM, bool Symmetric, class view_t, class idx_t>
KOKKOS_FORCEINLINE_FUNCTION Real OffDiagonalResidual(
    const view_t &x, const view_t &rhs, const Kokkos::Array<view_t, kMaxOffDiagonals> &a,
    const Kokkos::Array<Delta, 3> &d, const idx_t &n, const Real v) {
  auto lower = [&](const int dir) {
    if constexpr (Symmetric) {
      return a[2 * dir + 1](n - d[dir]);
    } else {
      return a[2 * dir](n);
    }
  };
  Real r = v * rhs(n) - lower(0) * x(n - d[0]) - a[1](n) * x(n + d[0]);
  if constexpr (NDIM > 1) r -= lower(1) * x(n - d[1]) + a[3](n) * x(n + d[1]);
  if constexpr (NDIM > 2) r -= lower(2) * x(n - d[2]) + a[5](n) * x(n + d[2]);
  return r;
}

template <TopologicalElement te, int NDIM, bool Symmetric, class pack_t>
void CouplingJacobi(MeshData<Real> *md, const pack_t &pinv,
                    const OffDiagonalPacks<pack_t> &poff, const pack_t &prhs,
                    const pack_t &pin, const pack_t &pout, const Real omega,
                    const bool input_is_zero) {
  auto space = MakeSpace(md, pin.GetNBlocks(), IndexDomain::interior, 0, te);
  const auto d = GetDeltas(space);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pin.GetLowerBound(b); c <= pin.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pin, te, c);
          auto rhs = la::make_var_view(r, prhs, te, c);
          auto out = la::make_var_view(r, pout, te, c);
          auto inv = la::make_var_view(r, pinv, te, c);
          Kokkos::Array<decltype(x), kMaxOffDiagonals> a;
          for (int e = Symmetric; e < 2 * NDIM; e += 1 + Symmetric)
            a[e] = la::make_var_view(r, poff[e], te, c);
          if constexpr (Symmetric) {
            const auto coords = pin.GetCoordinates(b);
            const ViewIndexer index(r, d);
            la::inner(r, [&](const int k, const int j, const int i) {
              const auto n = index(k, j, i);
              const Real v = coords.CellVolume(k, j, i);
              out(n) = input_is_zero
                           ? omega * v * rhs(n) * inv(n)
                           : (1.0 - omega) * x(n) + omega *
                                                        OffDiagonalResidual<NDIM, true>(
                                                            x, rhs, a, index.d, n, v) *
                                                        inv(n);
            });
          } else if (input_is_zero) {
            la::inner(
                r, [&](const Space::inner_idx_t n) { out(n) = omega * rhs(n) * inv(n); });
          } else {
            la::inner(r, [&](const Space::inner_idx_t n) {
              out(n) =
                  (1.0 - omega) * x(n) +
                  omega * OffDiagonalResidual<NDIM, false>(x, rhs, a, d, n, 1.0) * inv(n);
            });
          }
        }
      });
}

template <TopologicalElement te, int NDIM, bool Symmetric, class pack_t>
void BlockRBGS(MeshData<Real> *md, const pack_t &pinv,
               const OffDiagonalPacks<pack_t> &poff, const pack_t &prhs, const pack_t &px,
               const int sweeps, const int overlap) {
  auto space = MakeSpace(md, px.GetNBlocks(), IndexDomain::interior, overlap, te);
  const auto d = GetDeltas(space);
  const ElementBounds eb(md, te);
  // A half sweep only reads elements of the other colour, so it can be in place. With
  // one team per block all half sweeps run in one launch, separated by team barriers.
  // Otherwise each half sweep is its own launch.
  constexpr bool one_launch = Space::loop_tag_v == la::loop_tag::bvoi;
  const int nsteps = 2 * sweeps;
  const int steps_per_launch = one_launch ? nsteps : 1;
  for (int first = 0; first < nsteps; first += steps_per_launch) {
    const int last = first + steps_per_launch;
    la::outer(
        space, KOKKOS_LAMBDA(const Range &r, const int b) {
          for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c) {
            auto x = la::make_var_view(r, px, te, c);
            auto rhs = la::make_var_view(r, prhs, te, c);
            auto inv = la::make_var_view(r, pinv, te, c);
            Kokkos::Array<decltype(x), kMaxOffDiagonals> a;
            for (int e = Symmetric; e < 2 * NDIM; e += 1 + Symmetric)
              a[e] = la::make_var_view(r, poff[e], te, c);
            const auto coords = px.GetCoordinates(b);
            const ViewIndexer index(r, d);
            for (int step = first; step < last; ++step) {
              const int colour = step % 2;
              // The branch skips the stencil of the elements that do not update, which
              // is about three times faster on the CPU than computing it everywhere and
              // selecting.
              la::inner(r, [&](const int k, const int j, const int i) {
                if (((k + j + i) & 1) != colour) return;
                if constexpr (te != TopologicalElement::CC)
                  if (SharedWithFinerBlock(px, b, eb, k, j, i)) return;
                const auto n = index(k, j, i);
                const Real v = Symmetric ? coords.CellVolume(k, j, i) : 1.0;
                if (inv(n) != 0.0)
                  x(n) = OffDiagonalResidual<NDIM, Symmetric>(x, rhs, a, index.d, n, v) *
                         inv(n);
              });
              r.TeamBarrier();
            }
          }
        });
  }
}

template <TopologicalElement te, class pack_t>
void ColourJacobiFromAx(MeshData<Real> *md, const pack_t &prhs, const pack_t &pax,
                        const pack_t &pdiag, const pack_t &px, const int colour) {
  auto space = MakeSpace(md, px.GetNBlocks(), IndexDomain::interior, 0, te);
  const auto d = GetDeltas(space);
  const ElementBounds eb(md, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, px, te, c);
          auto rhs = la::make_var_view(r, prhs, te, c);
          auto ax = la::make_var_view(r, pax, te, c);
          auto diag = la::make_var_view(r, pdiag, te, c);
          const ViewIndexer index(r, d);
          la::inner(r, [&](const int k, const int j, const int i) {
            if (((k + j + i) & 1) != colour) return;
            if constexpr (te != TopologicalElement::CC)
              if (SharedWithFinerBlock(px, b, eb, k, j, i)) return;
            const auto n = index(k, j, i);
            x(n) += robust::ratio(rhs(n) - ax(n), diag(n));
          });
        }
      });
}

template <TopologicalElement te, class pack_t>
void SetToZeroWithGhosts(MeshData<Real> *md, const pack_t &pack) {
  const auto space = MakeSpace(md, pack.GetNBlocks(), IndexDomain::entire, 0, te);
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, pack, te, c);
          la::inner(r, [&](const Space::inner_idx_t n) { x(n) = 0.0; });
        }
      });
}
} // namespace impl

// Set the fields of md to one on the elements of the given probing colour and to zero
// elsewhere, ghosts included
template <class TL>
TaskStatus SetProbe(std::shared_ptr<MeshData<Real>> &md, int colour) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  static const auto tt = utils::FieldsTopologicalType(md.get(), desc);
  auto pack = desc.GetPack(md.get());
  utils::ForEachElement(
      tt, [&](auto el) { impl::SetProbe<decltype(el)::value>(md.get(), pack, colour); });
  return TaskStatus::complete;
}

// Store the entries of A that md_ax = A p holds for the probe p of the given colour. At
// an element of that colour this is A_nn, of which md_inv_diag gets the inverse. At any
// other element it is the coupling to the one neighbor of that colour. With symmetric,
// F is stored rather than A, with only the lower couplings of the first elements in
// each direction.
template <class TL>
TaskStatus ExtractCouplings(std::shared_ptr<MeshData<Real>> &md_ax, int colour,
                            std::shared_ptr<MeshData<Real>> &md_inv_diag,
                            std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
                            bool symmetric) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_ax.get());
  static const auto tt = utils::FieldsTopologicalType(md_ax.get(), desc);
  auto pax = desc.GetPack(md_ax.get());
  auto pinv = desc.GetPack(md_inv_diag.get());
  auto poff = GetOffDiagonalPacks(desc, md_off);
  utils::ForEachElement(tt, [&](auto el) {
    DispatchBool(symmetric, [&](auto sym) {
      impl::ExtractCouplings<decltype(el)::value, decltype(sym)::value>(
          md_ax.get(), pax, colour, pinv, poff);
    });
  });
  return TaskStatus::complete;
}

// Set the inverse diagonal in the overlap ghost layers of md_inv_diag to zero, unless
// the element belongs to a neighbor on the same level. A zero inverse diagonal marks the
// elements that BlockRBGS does not update. The other ghosts hold values the block filled
// itself, by prolongation from a coarser neighbor or from the physical boundary
// conditions, which are not unknowns of the grid. With symmetric, the lower neighbor
// must also be held by a neighbor on the same level, since the coupling to it is stored
// there. The inverse diagonal must have been exchanged.
template <class TL>
TaskStatus FreezeOverlapGhosts(std::shared_ptr<MeshData<Real>> &md_inv_diag, int overlap,
                               bool symmetric) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_inv_diag.get());
  static const auto tt = utils::FieldsTopologicalType(md_inv_diag.get(), desc);
  auto pack = desc.GetPack(md_inv_diag.get());
  utils::ForEachElement(tt, [&](auto el) {
    DispatchBool(symmetric, [&](auto sym) {
      impl::FreezeOverlapGhosts<decltype(el)::value, decltype(sym)::value>(
          md_inv_diag.get(), pack, overlap);
    });
  });
  return TaskStatus::complete;
}

// With symmetric couplings, set the upper couplings in the physical boundary ghosts to
// zero, then the upper coupling of the lower neighbor of the first elements of a block
// in each direction to the lower coupling of the element. This undoes the exchange of
// the upper couplings there, which fills these ghosts from the neighbor, by
// prolongation or restriction if it is on another level.
template <class TL>
TaskStatus RestoreLowerCouplings(std::vector<std::shared_ptr<MeshData<Real>>> &md_off) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_off[0].get());
  static const auto tt = utils::FieldsTopologicalType(md_off[0].get(), desc);
  auto poff = GetOffDiagonalPacks(desc, md_off);
  utils::ForEachElement(tt, [&](auto el) {
    impl::RestoreLowerCouplings<decltype(el)::value>(md_off[0].get(), poff);
  });
  return TaskStatus::complete;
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
                          bool input_is_zero, bool symmetric) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_in.get());
  static const auto tt = utils::FieldsTopologicalType(md_in.get(), desc);
  auto pinv = desc.GetPack(md_inv_diag.get());
  auto poff = GetOffDiagonalPacks(desc, md_off);
  auto prhs = desc.GetPack(md_rhs.get());
  auto pin = desc.GetPack(md_in.get());
  auto pout = desc.GetPack(md_out.get());
  ForEachElementAndNDim(tt, md_in->GetMeshPointer()->ndim, [&](auto el, auto nd) {
    DispatchBool(symmetric, [&](auto sym) {
      impl::CouplingJacobi<decltype(el)::value, decltype(nd)::value,
                           decltype(sym)::value>(md_in.get(), pinv, poff, prhs, pin, pout,
                                                 omega, input_is_zero);
    });
  });
  return TaskStatus::complete;
}

// sweeps red-black Gauss-Seidel sweeps on each block with its ghosts frozen. A sweep
// updates the elements with (i + j + k) even, then the odd ones. With overlap > 0, it
// also updates the first overlap ghost layers where the inverse diagonal is not zero
// (see FreezeOverlapGhosts), which needs the couplings and the rhs there and x in the
// next layer. The blocks sharing an element each update their copy, and the exchange
// that follows takes the owner's.
template <class TL>
TaskStatus BlockRBGS(std::shared_ptr<MeshData<Real>> &md_inv_diag,
                     std::vector<std::shared_ptr<MeshData<Real>>> &md_off,
                     std::shared_ptr<MeshData<Real>> &md_rhs,
                     std::shared_ptr<MeshData<Real>> &md_x, int sweeps, int overlap,
                     bool symmetric) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_x.get());
  static const auto tt = utils::FieldsTopologicalType(md_x.get(), desc);
  auto pinv = desc.GetPack(md_inv_diag.get());
  auto poff = GetOffDiagonalPacks(desc, md_off);
  auto prhs = desc.GetPack(md_rhs.get());
  auto px = desc.GetPack(md_x.get());
  ForEachElementAndNDim(tt, md_x->GetMeshPointer()->ndim, [&](auto el, auto nd) {
    DispatchBool(symmetric, [&](auto sym) {
      impl::BlockRBGS<decltype(el)::value, decltype(nd)::value, decltype(sym)::value>(
          md_x.get(), pinv, poff, prhs, px, sweeps, overlap);
    });
  });
  return TaskStatus::complete;
}

// x += (rhs - Ax) / diag on the interior elements with (i + j + k) % 2 == colour. With
// the physical boundary ghosts set from x before Ax, this is a half sweep of BlockRBGS
// without overlap, for grids where Ax couples blocks through flux correction.
template <class TL>
TaskStatus ColourJacobiFromAx(std::shared_ptr<MeshData<Real>> &md_rhs,
                              std::shared_ptr<MeshData<Real>> &md_ax,
                              std::shared_ptr<MeshData<Real>> &md_diag,
                              std::shared_ptr<MeshData<Real>> &md_x, int colour) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_x.get());
  static const auto tt = utils::FieldsTopologicalType(md_x.get(), desc);
  auto prhs = desc.GetPack(md_rhs.get());
  auto pax = desc.GetPack(md_ax.get());
  auto pdiag = desc.GetPack(md_diag.get());
  auto px = desc.GetPack(md_x.get());
  utils::ForEachElement(tt, [&](auto el) {
    impl::ColourJacobiFromAx<decltype(el)::value>(md_x.get(), prhs, pax, pdiag, px,
                                                  colour);
  });
  return TaskStatus::complete;
}

// Set the fields of md to zero on the packed blocks, ghosts included
template <class TL>
TaskStatus SetToZeroWithGhosts(std::shared_ptr<MeshData<Real>> &md) {
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  static const auto tt = utils::FieldsTopologicalType(md.get(), desc);
  auto pack = desc.GetPack(md.get());
  utils::ForEachElement(tt, [&](auto el) {
    impl::SetToZeroWithGhosts<decltype(el)::value>(md.get(), pack);
  });
  return TaskStatus::complete;
}

} // namespace smoothers
} // namespace solvers
} // namespace parthenon

#endif // SOLVERS_SMOOTHERS_HPP_
