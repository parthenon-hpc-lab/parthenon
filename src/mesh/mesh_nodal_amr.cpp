//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <array>

#include "mesh/mesh.hpp"
#include "mesh/mesh_rezone_corners.hpp"
#include "mesh/mesh_rezone_exchange.hpp"

namespace parthenon::geometry {
namespace {
using detail::CornerIndex;
using detail::FieldArray;
std::array<IndexRange, 3> Elements(const IndexShape &shape, TopologicalElement element) {
  constexpr auto interior = IndexDomain::interior;
  return {shape.GetBoundsK(interior, element), shape.GetBoundsJ(interior, element),
          shape.GetBoundsI(interior, element)};
}

template <int Dim>
void MeasureCorners(const CornerIndex &map, const IndexShape &fine,
                    const PhysicalCoordinatesView &px, const FieldArray &volume) {
  const auto [kb, jb, ib] = Elements(fine, TE::CC);
  par_for(
      "Measure nodal AMR corners", kb, jb, ib, KOKKOS_LAMBDA(int k, int j, int i) {
        const auto cell = map.Parent({k, j, i});
        const int corner = map.ChildBits({k, j, i});
        const auto parent = LoadCell<Dim>(px, cell[0], cell[1], cell[2]);
        const int inherited = px.InheritedCorner<Dim>(cell[0], cell[1], cell[2]);
        volume(k, j, i) = MeasureRefinedCell(CornerCell(parent, corner, inherited),
                                             corner, px.handedness)
                              .measure;
      });
}

struct CornerWeights {
  CornerIndex map;
  FieldArray volume, mass, nodes;
};

CornerWeights GetCornerWeights(MeshBlock &block, const std::string &density_label,
                               bool gather) {
  const auto &base = block.cellbounds;
  const auto &fine = block.GetCellBounds(CellLevel::fine);
  const auto coords = GetPhysicalCoordinates(block);
  const auto &px = coords.nodes;
  constexpr auto entire = IndexDomain::entire;
  const auto state = block.meshblock_data.Get();
  const bool use_mass = state->HasVariable(rezone_corner_mass_field);
  CornerWeights weights{
      CornerIndex(base, fine),
      FieldArray("nodal AMR corner volumes", fine.GetBoundsK(entire).e + 1,
                 fine.GetBoundsJ(entire).e + 1, fine.GetBoundsI(entire).e + 1),
      use_mass ? state->GetVarPtr(rezone_corner_mass_field)->data : FieldArray{},
      FieldArray("nodal AMR weights", 2, px.GetDim(3), px.GetDim(2), px.GetDim(1))};
  const auto [map, volume, mass, nodes] = weights;
  switch (block.pmy_mesh->ndim) {
  case 1:
    MeasureCorners<1>(map, fine, coords, volume);
    break;
  case 2:
    MeasureCorners<2>(map, fine, coords, volume);
    break;
  case 3:
    MeasureCorners<3>(map, fine, coords, volume);
    break;
  }
  if (use_mass) {
    const auto density = state->GetVarPtr(density_label)->data;
    const auto [kb, jb, ib] = Elements(base, TE::CC);
    par_for(
        "Reconcile physical AMR corner mass and density", kb, jb, ib,
        KOKKOS_LAMBDA(int k, int j, int i) {
          const CornerIndex::Indices cell{k, j, i};
          const Real total_volume =
              map.Sum(cell, false, [&](int z, int y, int x) { return volume(z, y, x); });
          const Real total_mass =
              map.Sum(cell, false, [&](int z, int y, int x) { return mass(z, y, x); });
          if (gather) {
            density(k, j, i) = total_volume > 0 ? total_mass / total_volume : 0;
          } else {
            const Real rho = density(k, j, i);
            const Real new_mass = rho * total_volume;
            map.ForEachCorner(cell, false, [&](int z, int y, int x) {
              mass(z, y, x) = total_mass > 0 ? new_mass * mass(z, y, x) / total_mass
                                             : rho * volume(z, y, x);
            });
          }
        });
  }
  const auto [kb, jb, ib] = Elements(base, TE::NN);
  par_for(
      "Gather physical AMR node weights", kb, jb, ib, KOKKOS_LAMBDA(int k, int j, int i) {
        const CornerIndex::Indices node{k, j, i};
        nodes(0, k, j, i) =
            map.Sum(node, true, [&](int z, int y, int x) { return volume(z, y, x); });
        if (use_mass)
          nodes(1, k, j, i) =
              map.Sum(node, true, [&](int z, int y, int x) { return mass(z, y, x); });
      });
  return weights;
}
} // namespace

void TransferNodalAMR(Mesh &mesh, bool gather) {
  const auto &labels =
      mesh.resolved_packages->Param<std::vector<std::string>>(physical_amr_nodal_param);
  const auto &density =
      mesh.resolved_packages->Param<std::string>(physical_amr_density_param);
  detail::RezoneExchange exchange(mesh, detail::RezoneExchange::Interfaces::shared_nodes);
  std::vector<CornerWeights> weights;
  std::vector<FieldArray> dual_weights;
  for (const auto &block : mesh.block_list) {
    weights.push_back(GetCornerWeights(*block, density, gather));
    dual_weights.push_back(weights.back().nodes);
  }
  exchange.SumSharedNodes(dual_weights);

  for (const auto &label : labels) {
    const auto &md = mesh.resolved_packages->GetFieldMetadata(label);
    const bool extensive = md.IsSet(Metadata::RemapExtensive);
    const bool by_mass = md.IsSet(Metadata::RemapMassWeighted);
    const auto fine_label = NodalCornerField(label);
    std::vector<FieldArray> nodal;
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      const auto &block = *mesh.block_list[b];
      const auto state = block.meshblock_data.Get();
      const auto values = state->GetVarPtr(label)->data;
      const auto integrals = state->GetVarPtr(fine_label)->data;
      const auto [map, volume, mass, dual] = weights[b];
      if (gather) {
        const auto [kb, jb, ib] = Elements(block.cellbounds, TE::NN);
        par_for(
            "Gather physical AMR nodal integrals", 0, values.GetDim(6) - 1, 0,
            values.GetDim(5) - 1, 0, values.GetDim(4) - 1, kb, jb, ib,
            KOKKOS_LAMBDA(int l, int m, int n, int k, int j, int i) {
              values(l, m, n, k, j, i) =
                  map.Sum({k, j, i}, true, [&](int z, int y, int x) {
                    return integrals(l, m, n, z, y, x);
                  });
            });
        nodal.push_back(values);
      } else {
        const auto weight = by_mass ? mass : volume;
        const auto &fine = block.GetCellBounds(CellLevel::fine);
        const auto [kb, jb, ib] = Elements(fine, TE::CC);
        par_for(
            "Distribute physical AMR nodal integrals", 0, integrals.GetDim(6) - 1, 0,
            integrals.GetDim(5) - 1, 0, integrals.GetDim(4) - 1, kb, jb, ib,
            KOKKOS_LAMBDA(int l, int m, int n, int k, int j, int i) {
              const auto node = map.Node({k, j, i});
              Real q = values(l, m, n, node[0], node[1], node[2]);
              if (extensive) {
                const Real denom = dual(0, node[0], node[1], node[2]);
                q = denom > 0 ? q / denom : 0;
              }
              integrals(l, m, n, k, j, i) = q * weight(k, j, i);
            });
      }
    }
    if (!gather) continue;
    exchange.SumSharedNodes(nodal);
    if (extensive) continue;
    for (int b = 0; b < mesh.block_list.size(); ++b) {
      const auto &block = *mesh.block_list[b];
      const auto values = nodal[b];
      const auto dual = dual_weights[b];
      const int component = by_mass ? 1 : 0;
      const auto [kb, jb, ib] = Elements(block.cellbounds, TE::NN);
      par_for(
          "Normalize physical AMR nodal averages", 0, values.GetDim(6) - 1, 0,
          values.GetDim(5) - 1, 0, values.GetDim(4) - 1, kb, jb, ib,
          KOKKOS_LAMBDA(int l, int m, int n, int k, int j, int i) {
            const Real weight = dual(component, k, j, i);
            auto &value = values(l, m, n, k, j, i);
            value = weight > 0 ? value / weight : 0;
          });
    }
  }
}

} // namespace parthenon::geometry

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
