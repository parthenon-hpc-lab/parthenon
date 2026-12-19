//========================================================================================
// (C) (or copyright) 2020-2024. Triad National Security, LLC. All rights reserved.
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

#include "interface/update.hpp"

#include <memory>
#include <vector>

#include "config.hpp"
#include "coordinates/coordinates.hpp"
#include "globals.hpp"
#include "interface/meshblock_data.hpp"
#include "interface/metadata.hpp"
#include "interface/variable_pack.hpp"
#include "kokkos_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "mesh/meshblock_pack.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "pack/sparse_pack/sparse_pack.hpp"
#include "sparse/sparse_management.hpp"

namespace parthenon {

namespace Update {

namespace {
Metadata::FlagCollection CoordinateFluxFlags([[maybe_unused]] const Mesh *mesh) {
  Metadata::FlagCollection flags({Metadata::WithFluxes, Metadata::Cell});
#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
  if (mesh && mesh->packages.AllPackages().count(geometry::physical_coordinates_package))
    flags.Exclude(Metadata::PhysicalFlux);
#endif
  return flags;
}

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
template <typename Pack>
KOKKOS_INLINE_FUNCTION Real
PhysicalFluxRate(int ndim, int l, int k, int j, int i,
                 const geometry::PhysicalCoordinatesView &coords, const Pack &pack) {
  if (ndim == 3) return PhysicalFluxDivHelper<3>(l, k, j, i, coords, pack);
  if (ndim == 2) return PhysicalFluxDivHelper<2>(l, k, j, i, coords, pack);
  return PhysicalFluxDivHelper<1>(l, k, j, i, coords, pack);
}

template <bool InPlace>
KOKKOS_INLINE_FUNCTION void StorePhysicalFlux(Real &value, Real old, Real rate, Real gam0,
                                              Real gam1, Real beta_dt) {
  if constexpr (InPlace) {
    value = gam0 * value + gam1 * old + beta_dt * rate;
  } else {
    value = rate;
  }
}

template <bool InPlace>
void UpdatePhysicalFlux(MeshBlockData<Real> *in, MeshBlockData<Real> *out, Real gam0 = 0,
                        Real gam1 = 0, Real beta_dt = 0) {
  auto *block = in->GetBlockPointer();
  if (!block->pmy_mesh->packages.AllPackages().count(
          geometry::physical_coordinates_package))
    return;
  const Metadata::FlagCollection flags(
      {Metadata::WithFluxes, Metadata::Cell, Metadata::PhysicalFlux});
  const auto vin = in->PackVariablesAndFluxes(flags);
  if (vin.GetDim(4) == 0) return;
  const auto vout = out->PackVariables(flags);
  const auto coords = geometry::GetPhysicalCoordinates(*block);
  constexpr auto interior = IndexDomain::interior;
  const auto ib = in->GetBoundsI(interior);
  const auto jb = in->GetBoundsJ(interior);
  const auto kb = in->GetBoundsK(interior);
  const int ndim = block->pmy_mesh->ndim;
  block->par_for(
      PARTHENON_AUTO_LABEL, 0, vin.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(int l, int k, int j, int i) {
        if (!vin.IsAllocated(l) || !vout.IsAllocated(l)) return;
        const Real rate = PhysicalFluxRate(ndim, l, k, j, i, coords, vin);
        if constexpr (InPlace) {
          StorePhysicalFlux<true>(vin(l, k, j, i), vout(l, k, j, i), rate, gam0, gam1,
                                  beta_dt);
        } else {
          StorePhysicalFlux<false>(vout(l, k, j, i), 0, rate, gam0, gam1, beta_dt);
        }
      });
}

template <bool InPlace>
void UpdatePhysicalFlux(MeshData<Real> *in, MeshData<Real> *out, Real gam0 = 0,
                        Real gam1 = 0, Real beta_dt = 0) {
  const auto *mesh = in->GetMeshPointer();
  if (!mesh ||
      !mesh->packages.AllPackages().count(geometry::physical_coordinates_package))
    return;
  const Metadata::FlagCollection flags(
      {Metadata::WithFluxes, Metadata::Cell, Metadata::PhysicalFlux});
  const auto vin = in->PackVariablesAndFluxes(flags);
  if (vin.GetDim(4) == 0) return;
  const auto vout = out->PackVariables(flags);
  const int blocks = in->NumBlocks();
  ParArray1DRaw<geometry::PhysicalCoordinatesView> coords(
      ViewOfViewAlloc("flux geometry"), blocks);
  auto host = create_view_of_view_mirror(coords);
  for (int b = 0; b < blocks; ++b)
    host(b) = geometry::GetPhysicalCoordinates(*in->GetBlockData(b)->GetBlockPointer());
  Kokkos::deep_copy(coords, host);

  constexpr auto interior = IndexDomain::interior;
  const auto ib = in->GetBoundsI(interior);
  const auto jb = in->GetBoundsJ(interior);
  const auto kb = in->GetBoundsK(interior);
  const int ndim = mesh->ndim;
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, PARTHENON_AUTO_LABEL, DevExecSpace(), 0, blocks - 1, 0,
      vin.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(int b, int l, int k, int j, int i) {
        if (!vin.IsAllocated(b, l) || !vout.IsAllocated(b, l)) return;
        const Real rate = PhysicalFluxRate(ndim, l, k, j, i, coords(b), vin(b));
        if constexpr (InPlace) {
          StorePhysicalFlux<true>(vin(b, l, k, j, i), vout(b, l, k, j, i), rate, gam0,
                                  gam1, beta_dt);
        } else {
          StorePhysicalFlux<false>(vout(b, l, k, j, i), 0, rate, gam0, gam1, beta_dt);
        }
      });
}
#endif
} // namespace

template <>
TaskStatus FluxDivergence(MeshBlockData<Real> *in, MeshBlockData<Real> *dudt_cont) {
  MeshBlock *pmb = in->GetBlockPointer();

  const IndexDomain interior = IndexDomain::interior;
  const IndexRange ib = in->GetBoundsI(interior);
  const IndexRange jb = in->GetBoundsJ(interior);
  const IndexRange kb = in->GetBoundsK(interior);

  const auto flags = CoordinateFluxFlags(pmb->pmy_mesh);
  const auto &vin = in->PackVariablesAndFluxes(flags);
  auto dudt = dudt_cont->PackVariables(flags);

  const auto &coords = pmb->coords;
  const int ndim = pmb->pmy_mesh->ndim;
  pmb->par_for(
      PARTHENON_AUTO_LABEL, 0, vin.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int l, const int k, const int j, const int i) {
        if (dudt.IsAllocated(l) && vin.IsAllocated(l)) {
          dudt(l, k, j, i) = FluxDivHelper(l, k, j, i, ndim, coords, vin);
        }
      });

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
  UpdatePhysicalFlux<false>(in, dudt_cont);
#endif
  return TaskStatus::complete;
}

template <>
TaskStatus FluxDivergence(MeshData<Real> *in_obj, MeshData<Real> *dudt_obj) {
  const IndexDomain interior = IndexDomain::interior;

  const auto flags = CoordinateFluxFlags(in_obj->GetMeshPointer());
  const auto &vin = in_obj->PackVariablesAndFluxes(flags);
  auto dudt = dudt_obj->PackVariables(flags);
  const IndexRange ib = in_obj->GetBoundsI(interior);
  const IndexRange jb = in_obj->GetBoundsJ(interior);
  const IndexRange kb = in_obj->GetBoundsK(interior);

  const int ndim = vin.GetNdim();
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, PARTHENON_AUTO_LABEL, DevExecSpace(), 0, vin.GetDim(5) - 1, 0,
      vin.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int m, const int l, const int k, const int j, const int i) {
        if (dudt.IsAllocated(m, l) && vin.IsAllocated(m, l)) {
          const auto &coords = vin.GetCoords(m);
          const auto &v = vin(m);
          dudt(m, l, k, j, i) = FluxDivHelper(l, k, j, i, ndim, coords, v);
        }
      });
#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
  UpdatePhysicalFlux<false>(in_obj, dudt_obj);
#endif
  return TaskStatus::complete;
}

template <>
TaskStatus UpdateWithFluxDivergence(MeshBlockData<Real> *u0_data,
                                    MeshBlockData<Real> *u1_data, const Real gam0,
                                    const Real gam1, const Real beta_dt) {
  MeshBlock *pmb = u0_data->GetBlockPointer();

  const IndexDomain interior = IndexDomain::interior;
  const IndexRange ib = u0_data->GetBoundsI(interior);
  const IndexRange jb = u0_data->GetBoundsJ(interior);
  const IndexRange kb = u0_data->GetBoundsK(interior);

  const auto flags = CoordinateFluxFlags(pmb->pmy_mesh);
  auto u0 = u0_data->PackVariablesAndFluxes(flags);
  const auto &u1 = u1_data->PackVariables(flags);

  const auto &coords = pmb->coords;
  const int ndim = pmb->pmy_mesh->ndim;
  pmb->par_for(
      PARTHENON_AUTO_LABEL, 0, u0.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int l, const int k, const int j, const int i) {
        if (u0.IsAllocated(l) && u1.IsAllocated(l)) {
          u0(l, k, j, i) = gam0 * u0(l, k, j, i) + gam1 * u1(l, k, j, i) +
                           beta_dt * FluxDivHelper(l, k, j, i, ndim, coords, u0);
        }
      });

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
  UpdatePhysicalFlux<true>(u0_data, u1_data, gam0, gam1, beta_dt);
#endif
  return TaskStatus::complete;
}

template <>
TaskStatus UpdateWithFluxDivergence(MeshData<Real> *u0_data, MeshData<Real> *u1_data,
                                    const Real gam0, const Real gam1,
                                    const Real beta_dt) {
  const IndexDomain interior = IndexDomain::interior;

  const auto flags = CoordinateFluxFlags(u0_data->GetMeshPointer());
  auto u0_pack = u0_data->PackVariablesAndFluxes(flags);
  const auto &u1_pack = u1_data->PackVariables(flags);
  const IndexRange ib = u0_data->GetBoundsI(interior);
  const IndexRange jb = u0_data->GetBoundsJ(interior);
  const IndexRange kb = u0_data->GetBoundsK(interior);

  const int ndim = u0_pack.GetNdim();
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, PARTHENON_AUTO_LABEL, DevExecSpace(), 0,
      u0_pack.GetDim(5) - 1, 0, u0_pack.GetDim(4) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int m, const int l, const int k, const int j, const int i) {
        if (u0_pack.IsAllocated(m, l) && u1_pack.IsAllocated(m, l)) {
          const auto &coords = u0_pack.GetCoords(m);
          const auto &u0 = u0_pack(m);
          u0_pack(m, l, k, j, i) = gam0 * u0(l, k, j, i) + gam1 * u1_pack(m, l, k, j, i) +
                                   beta_dt * FluxDivHelper(l, k, j, i, ndim, coords, u0);
        }
      });
#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
  UpdatePhysicalFlux<true>(u0_data, u1_data, gam0, gam1, beta_dt);
#endif
  return TaskStatus::complete;
}

} // namespace Update

} // namespace parthenon
