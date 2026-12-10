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
#ifndef LOOP_ABSTRACTION_FLUX_VIEW_HPP_
#define LOOP_ABSTRACTION_FLUX_VIEW_HPP_

// This file was made in part with generative AI.

// Flux-side counterparts of the state views in pack_view.hpp.
// flux_pack_view_t views the flux arrays of a set of pack variables for one sweep
// direction or all three; flux_view_t is the single-variable, one-direction analog. They
// mirror pack_view_t / var_view_t and reuse the shared check_* predicates from the
// pack-view header.

#include "pack/sparse_pack/sparse_pack.hpp"
#include "utils/type_list.hpp"

#include "loop_abstraction/base.hpp"
#include "loop_abstraction/pack_view.hpp"

namespace parthenon::loop_abstraction {

// A view over the *flux* arrays of a pack, mirroring pack_view_t (which views state).
// With NDIR == 1 it is constructed for a fixed direction and accessed without a
// topological element. With NDIR == 3 it holds all three directions and the element
// selects one, as in SparsePack::flux(b, te, ...): a face for the flux of a cell
// variable (TE::F1 is the X1DIR flux), an edge for that of a face variable (TE::E1 the
// X1DIR flux). Index contracts (int / MemoryOffset / Index3 / k,j,i) match pack_view_t.
//
// NOTE: not every variable in a with_fluxes pack has a flux array -- a variable
// present in the pack but without Metadata::WithFluxes leaves its flux slot
// default-constructed (null data, size 0). make_flux_pack_view detects this and stores
// nullptr for such variables; accessing one is a bug caught (debug builds only) by
// the DEBUG_REQUIRE below.
template <loop_tag LOOP_TAG, inner_tag INNER_TAG, int NDIR, class PackType, class... Ts>
struct flux_pack_view_t {
  static_assert(NDIR == 1 || NDIR == 3, "A flux view holds one or all three directions.");
  using TL = parthenon::TypeList<Ts...>;
  KOKKOS_DEFAULTED_FUNCTION
  flux_pack_view_t() = default;

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(var_t v, int idx) const {
    return Base(0, v)[idx];
  }

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(var_t v, MemoryOffset idx) const {
    return (*this)(v, idx.flat);
  }

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(var_t v, Index3 in) const {
    return Base(0, v)[memory_indexer->GetFlatIdx(in.k, in.j, in.i) - shift_];
  }

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(var_t v, int k, int j, int i) const {
    return (*this)(v, Index3{k, j, i});
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                     int idx) const {
    return Base(static_cast<int>(te) % 3, v)[idx];
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                     MemoryOffset idx) const {
    return (*this)(te, v, idx.flat);
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                     Index3 in) const {
    return Base(static_cast<int>(te) % 3,
                v)[memory_indexer->GetFlatIdx(in.k, in.j, in.i) - shift_];
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_INLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                     int k, int j, int i) const {
    return (*this)(te, v, Index3{k, j, i});
  }

  std::array<parthenon::Real *, NDIR * SumSizesBefore<TL>()> data_{};
  int shift_ = 0;
  const parthenon::Indexer3D *memory_indexer = nullptr;

 private:
  // Flux array of component v.idx of var_t along the d-th held direction
  template <class var_t>
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real *Base(const int d, var_t v) const {
    static_assert(TL::template IsIn<var_t>(), "Type must be in flux view type list.");
    parthenon::Real *base =
        data_[d * SumSizesBefore<TL>() + SumSizesBefore<TL, var_t>() + v.idx];
    PARTHENON_DEBUG_REQUIRE(base != nullptr,
                            "flux view accessed for a variable with no flux array");
    return base;
  }
};

// logical_coords specialization: forward straight to pack.flux() with coordinates,
// no cached pointers (mirrors pack_view_t's logical_coords specialization).
template <loop_tag LOOP_TAG, int NDIR, class PackType, class... Ts>
struct flux_pack_view_t<LOOP_TAG, inner_tag::logical_coords, NDIR, PackType, Ts...> {
  static_assert(NDIR == 1 || NDIR == 3, "A flux view holds one or all three directions.");
  const PackType *pack = nullptr;
  int b = 0;
  int s = 0;
  int dir = 0;

  KOKKOS_DEFAULTED_FUNCTION
  flux_pack_view_t() = default;

  KOKKOS_INLINE_FUNCTION
  flux_pack_view_t(const PackType *pack_in, int block, int sparse, int dir_in)
      : pack(pack_in), b(block), s(sparse), dir(dir_in) {}

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(var_t v, Index3 in) const {
    return (*this)(v, in.k, in.j, in.i);
  }

  template <class var_t>
    requires(NDIR == 1)
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(var_t v, int k, int j,
                                                          int i) const {
    static_assert(parthenon::TypeList<Ts...>::template IsIn<var_t>(),
                  "Type must be in flux view type list.");
    return pack->flux(b, dir, var_t(v.idx + s * var_t::size()), k, j, i);
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                          Index3 in) const {
    return (*this)(te, v, in.k, in.j, in.i);
  }

  template <class var_t>
    requires(NDIR == 3)
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(TopologicalElement te, var_t v,
                                                          int k, int j, int i) const {
    static_assert(parthenon::TypeList<Ts...>::template IsIn<var_t>(),
                  "Type must be in flux view type list.");
    return pack->flux(b, te, var_t(v.idx + s * var_t::size()), k, j, i);
  }
};

// dir is the direction of an NDIR == 1 view, and is ignored when NDIR == 3
template <int NDIR, class IndexSpaceType, class sparse_pack_t, class... Ts>
KOKKOS_INLINE_FUNCTION auto
make_flux_pack_view_impl(const InnerIndexRange<IndexSpaceType> &idx_range,
                         const sparse_pack_t &pack_in, const int dir, const int s,
                         parthenon::TypeList<Ts...>) {
  using TL = parthenon::TypeList<Ts...>;
  constexpr loop_tag LOOP_TAG = IndexSpaceType::loop_tag_v;
  constexpr inner_tag INNER_TAG = IndexSpaceType::inner_tag_v;
  if constexpr (INNER_TAG == inner_tag::logical_coords) {
    return flux_pack_view_t<LOOP_TAG, INNER_TAG, NDIR, sparse_pack_t, Ts...>{
        &pack_in, idx_range.block, s, dir};
  } else {
    flux_pack_view_t<LOOP_TAG, INNER_TAG, NDIR, sparse_pack_t, Ts...> out;
    const auto &memory_indexer = idx_range.pidx_space->GetMemoryIndexer();
    out.memory_indexer = &memory_indexer;
    out.shift_ = memory_indexer.GetFlatIdx(idx_range.ks, idx_range.js, idx_range.is);
    for (int d = 0; d < NDIR; ++d) {
      const int fdir = (NDIR == 1) ? dir : d + 1;
      (
          [&] {
            constexpr std::size_t vstart = SumSizesBefore<TL, Ts>();
            const std::size_t dstart = d * SumSizesBefore<TL>();
            const std::size_t sparse_offset = s * Ts::size();
            for (std::size_t v = 0; v < Ts::size(); ++v) {
              // Cache the flux base pointer only if this variable actually has a flux
              // array; a with_fluxes pack may contain non-WithFluxes variables whose
              // flux slot is empty (see note on flux_view_t).
              auto &ptr = out.data_[dstart + vstart + v];
              if (pack_in.GetSize(idx_range.block, Ts()) > 0) {
                const int vidx =
                    pack_in.GetLowerBound(idx_range.block, Ts()) + (v + sparse_offset);
                const auto &fvar = pack_in.flux(idx_range.block, fdir, vidx);
                RequireMemoryLayout(memory_indexer, fvar);
                ptr = fvar.size() > 0 ? fvar.data() + out.shift_ : nullptr;
              } else {
                ptr = nullptr;
              }
            }
          }(),
          ...);
    }
    return out;
  }
}

// Flux view over the dense (non-sparse) flux-carrying variables of `pack_in`, for
// sweep direction `dir` (X1DIR/X2DIR/X3DIR).
template <class IndexSpaceType, class... Ts>
KOKKOS_INLINE_FUNCTION auto
make_flux_pack_view(const InnerIndexRange<IndexSpaceType> &idx_range,
                    const parthenon::SparsePack<Ts...> &pack_in, const int dir) {
  using full_tl = parthenon::TypeList<Ts...>;
  using no_sparse_tl = parthenon::filter_type_list_t<full_tl, check_not_sparse_type>;
  using filtered_tl = parthenon::filter_type_list_t<no_sparse_tl, check_fixed_size>;
  return make_flux_pack_view_impl<1>(idx_range, pack_in, dir, 0, filtered_tl{});
}

// Flux view over the dense flux-carrying variables of `pack_in` in all three
// directions, selected by topological element: fv(TE::F2, var(), idx) is the X2DIR
// flux of a cell variable.
template <class IndexSpaceType, class... Ts>
KOKKOS_INLINE_FUNCTION auto
make_flux_pack_view(const InnerIndexRange<IndexSpaceType> &idx_range,
                    const parthenon::SparsePack<Ts...> &pack_in) {
  using full_tl = parthenon::TypeList<Ts...>;
  using no_sparse_tl = parthenon::filter_type_list_t<full_tl, check_not_sparse_type>;
  using filtered_tl = parthenon::filter_type_list_t<no_sparse_tl, check_fixed_size>;
  return make_flux_pack_view_impl<3>(idx_range, pack_in, 0, 0, filtered_tl{});
}

// Flux view over the sparse (material) flux-carrying variables, sparse index `s`.
template <class IndexSpaceType, class... Ts>
KOKKOS_INLINE_FUNCTION auto
make_sparse_flux_pack_view(const InnerIndexRange<IndexSpaceType> &idx_range,
                           const parthenon::SparsePack<Ts...> &pack_in, const int dir,
                           const int s) {
  using full_tl = parthenon::TypeList<Ts...>;
  using no_sparse_tl = parthenon::filter_type_list_t<full_tl, check_sparse_type>;
  using filtered_tl = parthenon::filter_type_list_t<no_sparse_tl, check_fixed_size>;
  return make_flux_pack_view_impl<1>(idx_range, pack_in, dir, s, filtered_tl{});
}

// A view over the *flux* array of a *single* (anonymous) variable of a pack, for one
// sweep direction -- the single-variable analog of flux_pack_view_t, and the flux-side
// counterpart of var_view_t. Constructed from either a raw int or a typed index; both
// collapse to one absolute variable index at construction. operator() takes no variable
// argument. Index contracts match var_view_t.
template <loop_tag LOOP_TAG, inner_tag INNER_TAG, class PackType>
struct flux_view_t {
  KOKKOS_DEFAULTED_FUNCTION
  flux_view_t() = default;

  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(int idx) const {
    return data_[idx];
  }
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(MemoryOffset idx) const {
    return data_[idx.flat];
  }
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(Index3 in) const {
    return data_[memory_indexer->GetFlatIdx(in.k, in.j, in.i) - shift_];
  }
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(int k, int j, int i) const {
    return (*this)(Index3{k, j, i});
  }

  parthenon::Real *data_ = nullptr;
  int shift_ = 0;
  const parthenon::Indexer3D *memory_indexer = nullptr;
};

// logical_coords specialization: forward straight to pack.flux(b, dir, vidx, k,j,i),
// no cached pointer (mirrors flux_pack_view_t's logical_coords specialization).
template <loop_tag LOOP_TAG, class PackType>
struct flux_view_t<LOOP_TAG, inner_tag::logical_coords, PackType> {
  const PackType *pack = nullptr;
  int b = 0;
  int vidx = 0;
  int dir = 0;

  KOKKOS_DEFAULTED_FUNCTION
  flux_view_t() = default;

  KOKKOS_INLINE_FUNCTION
  flux_view_t(const PackType *pack_in, int block, int var_in, int dir_in)
      : pack(pack_in), b(block), vidx(var_in), dir(dir_in) {}

  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(Index3 in) const {
    return pack->flux(b, dir, vidx, in.k, in.j, in.i);
  }
  KOKKOS_FORCEINLINE_FUNCTION parthenon::Real &operator()(int k, int j, int i) const {
    return pack->flux(b, dir, vidx, k, j, i);
  }
};

// Flux view over a single (anonymous) variable of `pack_in` for sweep direction `dir`
// (X1DIR/X2DIR/X3DIR), addressed by raw int or typed index. See flux_view_t.
template <class IndexSpaceType, class PackType, class IndexType>
KOKKOS_INLINE_FUNCTION auto
make_flux_view(const InnerIndexRange<IndexSpaceType> &idx_range, const PackType &pack_in,
               const int dir, const IndexType &var) {
  constexpr loop_tag LOOP_TAG = IndexSpaceType::loop_tag_v;
  constexpr inner_tag INNER_TAG = IndexSpaceType::inner_tag_v;
  const int vidx = pack_in.GetIndex(idx_range.block, var);
  if constexpr (INNER_TAG == inner_tag::logical_coords) {
    return flux_view_t<LOOP_TAG, INNER_TAG, PackType>{&pack_in, idx_range.block, vidx,
                                                      dir};
  } else {
    flux_view_t<LOOP_TAG, INNER_TAG, PackType> out;
    const auto &memory_indexer = idx_range.pidx_space->GetMemoryIndexer();
    out.memory_indexer = &memory_indexer;
    out.shift_ = memory_indexer.GetFlatIdx(idx_range.ks, idx_range.js, idx_range.is);
    RequireMemoryLayout(memory_indexer, pack_in.flux(idx_range.block, dir, vidx));
    out.data_ = pack_in.flux(idx_range.block, dir, vidx).data() + out.shift_;
    return out;
  }
}

} // namespace parthenon::loop_abstraction

#endif // LOOP_ABSTRACTION_FLUX_VIEW_HPP_
