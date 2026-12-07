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

#ifndef SOLVERS_COUPLING_SMOOTHERS_HPP_
#define SOLVERS_COUPLING_SMOOTHERS_HPP_

#include <algorithm>
#include <memory>
#include <vector>

#include "interface/mesh_data.hpp"
#include "kokkos_abstraction.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/meshblock.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "utils/robust.hpp"

// Smoothers for cell-centered operators with a (2 ndim + 1)-point stencil,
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
namespace couplings {

namespace la = loop_abstraction;
using Space = la::IndexSpace<la::loop_tag::bvoi, la::inner_tag::logical_flat>;
using Range = Space::idx_range_t;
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

// The interior of the packed blocks of md, extended by halo ghost layers
inline Space InteriorSpace(MeshData<Real> *md, const int nblocks, const int halo) {
  TopologicalElement layout = TopologicalElement::CC;
  if (md->NumBlocks() > 0) {
    for (auto &v : md->GetBlockData(0)->GetVariableVector())
      if (v->IsSet(Metadata::NodeMemAligned)) layout = TopologicalElement::NN;
  }
  return Space(la::NInner(la::chunk_shape::ij_slab), IndexDomain::interior, halo, nblocks,
               md, TopologicalElement::CC, layout);
}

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
  using TE = TopologicalElement;
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  auto pack = desc.GetPack(md.get());
  const int ndim = md->GetMeshPointer()->ndim;
  const IndexRange ib = md->GetBoundsI(IndexDomain::entire, TE::CC);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::entire, TE::CC);
  const IndexRange kb = md->GetBoundsK(IndexDomain::entire, TE::CC);
  par_for(
      "SetProbe", 0, pack.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const Real p = ProbeColour(k, j, i, ndim) == colour ? 1.0 : 0.0;
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c)
          pack(b, TE::CC, c, k, j, i) = p;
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
  using TE = TopologicalElement;
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_ax.get());
  auto pax = desc.GetPack(md_ax.get());
  auto pinv = desc.GetPack(md_inv_diag.get());
  auto poff = GetOffDiagonalPacks(desc, md_off);
  const int ndim = md_ax->GetMeshPointer()->ndim;
  const int ncolours = 2 * ndim + 1;
  const IndexRange ib = md_ax->GetBoundsI(IndexDomain::interior, TE::CC);
  const IndexRange jb = md_ax->GetBoundsJ(IndexDomain::interior, TE::CC);
  const IndexRange kb = md_ax->GetBoundsK(IndexDomain::interior, TE::CC);
  par_for(
      "ExtractCouplings", 0, pax.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        // The neighbor of the probe colour is at offset +-delta in direction
        // (delta - 1), with the upper sign for delta <= ndim
        const int delta = (colour - ProbeColour(k, j, i, ndim) + ncolours) % ncolours;
        const int e = delta <= ndim ? 2 * delta - 1 : 2 * (ncolours - delta) - 2;
        for (int c = pax.GetLowerBound(b); c <= pax.GetUpperBound(b); ++c) {
          const Real a = pax(b, TE::CC, c, k, j, i);
          if (delta == 0) {
            pinv(b, TE::CC, c, k, j, i) = robust::ratio(1.0, a);
          } else {
            poff[e](b, TE::CC, c, k, j, i) = a;
          }
        }
      });
  return TaskStatus::complete;
}

namespace impl {
// Whether each packed block of md has a neighbor on its own level at each of the 27
// offsets (ok, oj, oi), with index 9 (ok + 1) + 3 (oj + 1) + oi + 1, that is at least
// min_width cells wide in the directions of the offset. This uses the neighbor lists of
// the grid of md rather than the pack levels, which are the level of the block itself
// where there is no neighbor.
inline ParArray2D<int> SameLevelNeighbors(MeshData<Real> *md,
                                          const std::vector<bool> &include_block,
                                          const int nblocks, const int min_width) {
  ParArray2D<int> same("SameLevelNeighbors", std::max(nblocks, 1), 27);
  auto same_h = Kokkos::create_mirror_view(same);
  Kokkos::deep_copy(same_h, 0);
  int b = 0;
  for (int n = 0; n < md->NumBlocks(); ++n) {
    if (!include_block.empty() && !include_block[n]) continue;
    const auto *pmb = md->GetBlockData(n)->GetBlockPointer();
    const auto &neighbors = [&]() -> const std::vector<NeighborBlock> & {
      if (md->grid.type() == GridType::leaf) return pmb->GetNeighbors();
      return pmb->loc.level() == md->grid.logical_level()
                 ? pmb->GetGMGSameNeighbors()
                 : pmb->GetGMGCompositeFinerNeighbors();
    }();
    for (const auto &nb : neighbors) {
      if (nb.loc.level() != pmb->loc.level()) continue;
      bool wide = true;
      for (auto d : {X1DIR, X2DIR, X3DIR})
        wide = wide && (nb.offsets(d) == 0 || pmb->block_size.nx(d) >= min_width);
      if (wide)
        same_h(b, 9 * (nb.offsets(X3DIR) + 1) + 3 * (nb.offsets(X2DIR) + 1) +
                      nb.offsets(X1DIR) + 1) = 1;
    }
    ++b;
  }
  Kokkos::deep_copy(same, same_h);
  return same;
}
} // namespace impl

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
  std::vector<bool> include_block;
  auto pack = desc.GetPack(md_inv_diag.get(), include_block);
  const auto same = impl::SameLevelNeighbors(md_inv_diag.get(), include_block,
                                             pack.GetNBlocks(), overlap + 1);
  const int ndim = md_inv_diag->GetMeshPointer()->ndim;
  const IndexRange ib = md_inv_diag->GetBoundsI(IndexDomain::interior, TE::CC);
  const IndexRange jb = md_inv_diag->GetBoundsJ(IndexDomain::interior, TE::CC);
  const IndexRange kb = md_inv_diag->GetBoundsK(IndexDomain::interior, TE::CC);
  const int hj = ndim > 1 ? overlap : 0;
  const int hk = ndim > 2 ? overlap : 0;
  auto offset = KOKKOS_LAMBDA(const int n, const IndexRange &r) {
    return n < r.s ? -1 : (n > r.e ? 1 : 0);
  };
  par_for(
      "FreezeOverlapGhosts", 0, pack.GetNBlocks() - 1, kb.s - hk, kb.e + hk, jb.s - hj,
      jb.e + hj, ib.s - overlap, ib.e + overlap,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const int ok = offset(k, kb);
        const int oj = offset(j, jb);
        const int oi = offset(i, ib);
        if (ok == 0 && oj == 0 && oi == 0) return;
        if (same(b, 9 * (ok + 1) + 3 * (oj + 1) + oi + 1) == 1) return;
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c)
          pack(b, TE::CC, c, k, j, i) = 0.0;
      });
  return TaskStatus::complete;
}

namespace impl {
// rhs_n - sum_m A_nm x_m at the flat index n
template <int NDIM, class view_t>
KOKKOS_FORCEINLINE_FUNCTION Real OffDiagonalResidual(
    const view_t &x, const view_t &rhs, const Kokkos::Array<view_t, kMaxOffDiagonals> &a,
    const Kokkos::Array<int, 3> &stride, const int n) {
  Real r = rhs(n) - a[0](n) * x(n - stride[0]) - a[1](n) * x(n + stride[0]);
  if constexpr (NDIM > 1) r -= a[2](n) * x(n - stride[1]) + a[3](n) * x(n + stride[1]);
  if constexpr (NDIM > 2) r -= a[4](n) * x(n - stride[2]) + a[5](n) * x(n + stride[2]);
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
  const auto space = InteriorSpace(md_in, pin.GetNBlocks(), 0);
  const Kokkos::Array<int, 3> stride{space.GetMemoryOffset(0, 0, 1),
                                     space.GetMemoryOffset(0, 1, 0),
                                     space.GetMemoryOffset(1, 0, 0)};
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
            la::inner(r, [=](const int n) { out(n) = omega * rhs(n) * inv(n); });
          } else {
            la::inner(r, [=](const int n) {
              out(n) = (1.0 - omega) * x(n) +
                       omega * OffDiagonalResidual<NDIM>(x, rhs, a, stride, n) * inv(n);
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
  const auto space = InteriorSpace(md_x, px.GetNBlocks(), overlap);
  const Kokkos::Array<int, 3> stride{space.GetMemoryOffset(0, 0, 1),
                                     space.GetMemoryOffset(0, 1, 0),
                                     space.GetMemoryOffset(1, 0, 0)};
  la::outer(
      space, KOKKOS_LAMBDA(const Range &r, const int b) {
        for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c) {
          auto x = la::make_var_view(r, px, c);
          auto rhs = la::make_var_view(r, prhs, c);
          auto inv = la::make_var_view(r, pinv, c);
          Kokkos::Array<decltype(x), kMaxOffDiagonals> a;
          for (int e = 0; e < 2 * NDIM; ++e)
            a[e] = la::make_var_view(r, poff[e], c);
          // A half sweep only reads cells of the other colour, so it can be in place.
          // The branch skips the stencil of the cells that do not update, which is about
          // three times faster on the CPU than computing it everywhere and selecting.
          for (int step = 0; step < 2 * sweeps; ++step) {
            const int colour = step % 2;
            la::inner(r, [=](const int k, const int j, const int i) {
              const int n = (k - r.ks) * stride[2] + (j - r.js) * stride[1] + (i - r.is);
              if (((k + j + i) & 1) == colour && inv(n) != 0.0)
                x(n) = OffDiagonalResidual<NDIM>(x, rhs, a, stride, n) * inv(n);
            });
            r.TeamBarrier();
          }
        }
      });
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
  using TE = TopologicalElement;
  static auto desc = MakePackDescriptorFromTypeList<TL>(md_x.get());
  auto prhs = desc.GetPack(md_rhs.get());
  auto pax = desc.GetPack(md_ax.get());
  auto pdiag = desc.GetPack(md_diag.get());
  auto px = desc.GetPack(md_x.get());
  const IndexRange ib = md_x->GetBoundsI(IndexDomain::interior, TE::CC);
  const IndexRange jb = md_x->GetBoundsJ(IndexDomain::interior, TE::CC);
  const IndexRange kb = md_x->GetBoundsK(IndexDomain::interior, TE::CC);
  par_for(
      "ColourJacobiFromAx", 0, px.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        if (((i + j + k) & 1) != colour) return;
        for (int c = px.GetLowerBound(b); c <= px.GetUpperBound(b); ++c)
          px(b, TE::CC, c, k, j, i) +=
              robust::ratio(prhs(b, TE::CC, c, k, j, i) - pax(b, TE::CC, c, k, j, i),
                            pdiag(b, TE::CC, c, k, j, i));
      });
  return TaskStatus::complete;
}

// Set the fields of md to zero on the packed blocks, ghosts included
template <class TL>
TaskStatus SetToZeroWithGhosts(std::shared_ptr<MeshData<Real>> &md) {
  using TE = TopologicalElement;
  static auto desc = MakePackDescriptorFromTypeList<TL>(md.get());
  auto pack = desc.GetPack(md.get());
  const IndexRange ib = md->GetBoundsI(IndexDomain::entire, TE::CC);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::entire, TE::CC);
  const IndexRange kb = md->GetBoundsK(IndexDomain::entire, TE::CC);
  par_for(
      "SetToZeroWithGhosts", 0, pack.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        for (int c = pack.GetLowerBound(b); c <= pack.GetUpperBound(b); ++c)
          pack(b, TE::CC, c, k, j, i) = 0.0;
      });
  return TaskStatus::complete;
}

} // namespace couplings
} // namespace solvers
} // namespace parthenon

#endif // SOLVERS_COUPLING_SMOOTHERS_HPP_
