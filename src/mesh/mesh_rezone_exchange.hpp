//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef MESH_MESH_REZONE_EXCHANGE_HPP_
#define MESH_MESH_REZONE_EXCHANGE_HPP_

#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <array>
#include <vector>

#include "bvals/comms/tag_map.hpp"
#include "defs.hpp"

namespace parthenon::geometry::detail {

using FieldArray = ParArrayND<Real, VariableState>;
using OpenFaces = Kokkos::Array<bool, BOUNDARY_NFACES>;
using NodeBounds = std::array<IndexRange, 3>; // i, j, k

class RezoneExchange {
 public:
  enum class Interfaces { swept_faces, shared_nodes };
  explicit RezoneExchange(Mesh &mesh, Interfaces interfaces = Interfaces::swept_faces);

  bool AllRanksAccept(bool accepted) const;
  const OpenFaces &Faces(int block) const { return faces_[block]; }
  const std::vector<NodeBounds> &FixedNodes(int block) const {
    return fixed_nodes_[block];
  }
  void Exchange(const std::vector<FieldArray> &arrays, TopologicalElement element,
                CellLevel level = CellLevel::same);
  void SumSharedNodes(const std::vector<FieldArray> &arrays);

 private:
  struct Link {
    int block;
    const NeighborBlock *neighbor;
    bool same_level;
    int reverse = -1;
  };
  Mesh &mesh_;
  Interfaces interfaces_;
  std::vector<OpenFaces> faces_;
  std::vector<std::vector<NodeBounds>> fixed_nodes_;
  std::vector<Link> links_;
  TagMap tags_;
  void Transfer(const std::vector<FieldArray> &arrays, TopologicalElement element,
                CellLevel level, bool sum);
};

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // MESH_MESH_REZONE_EXCHANGE_HPP_
