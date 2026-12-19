//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef MESH_MESH_REZONE_HPP_
#define MESH_MESH_REZONE_HPP_

#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <string>
#include <vector>

namespace parthenon {
template <typename T>
class MeshBlockData;

namespace geometry {

// Conservatively rezone tagged cell fields inside a 3D mesh block with fixed boundary
// vertices. Supply independent storage initialized from the current px, then edit its
// interior nodes. Invalid geometry or donor outflow returns false before commit.
bool RezoneBlockInterior(MeshBlockData<Real> &state,
                         const ParArrayND<Real, VariableState> &proposed_nodes);

// Collective over all ranks of mesh. Proposals follow mesh.block_list order.
// The owner of a shared vertex supplies its position. Exterior and periodic
// boundary vertices are held fixed. Commit only after all ranks accept the move.
// Tagged nodal fields use the Fine corner cells to form their dual volumes.
bool RezoneMesh(Mesh &mesh,
                const std::vector<ParArrayND<Real, VariableState>> &proposed_nodes,
                const std::string &stage = "base");

} // namespace geometry
} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // MESH_MESH_REZONE_HPP_
