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
#include "coordinates/swept_geometry.hpp"
#include "defs.hpp"

namespace parthenon::geometry::detail {

using FieldArray = ParArrayND<Real, VariableState>;
using SweepArray = ParArray4DRaw<FaceSweep>;
using OpenFaces = Kokkos::Array<bool, BOUNDARY_NFACES>;
using NodeBounds = std::array<IndexRange, 3>; // i, j, k
class RezoneExchange {
 public:
  enum class Interfaces { swept_faces, shared_nodes };
  explicit RezoneExchange(Mesh &mesh, Interfaces interfaces = Interfaces::swept_faces);

  bool AllRanksAccept(bool accepted) const;
  const OpenFaces &Faces(int block) const { return faces_[block]; }
  void Exchange(const std::vector<FieldArray> &arrays, TopologicalElement element,
                CellLevel level = CellLevel::same);
  void ShareSweptFaces(const std::vector<SweepArray> &sweeps, CellLevel level);
  void SumSharedNodes(const std::vector<FieldArray> &arrays);
  void ExchangeSweptDonors(const std::vector<FieldArray> &donors,
                           const std::vector<SweepArray> &sweeps, CellLevel level);
  bool ValidAMRInterfaces(const std::vector<FieldArray> &positions);
  bool AlignMovingAMRInterfaces(const std::vector<FieldArray> &positions,
                                const std::vector<FieldArray> &previous);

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
  std::vector<Link> links_;
  TagMap tags_;
  bool CheckAMRInterfaces(const std::vector<FieldArray> &positions,
                          const std::vector<FieldArray> *previous);
  enum class TransferOp { copy, sum, compare, share_sweeps };
  bool Transfer(const std::vector<FieldArray> &arrays, TopologicalElement element,
                CellLevel level, TransferOp op,
                const std::vector<SweepArray> *sweeps = nullptr);
};

} // namespace parthenon::geometry::detail

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // MESH_MESH_REZONE_EXCHANGE_HPP_
