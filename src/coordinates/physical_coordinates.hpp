//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_PHYSICAL_COORDINATES_HPP_
#define COORDINATES_PHYSICAL_COORDINATES_HPP_

#include "config.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <string>

#include "coordinates/simplex_geometry.hpp"
#include "interface/variable_state.hpp"
#include "parthenon_arrays.hpp"

namespace parthenon {
class Mesh;
class MeshBlock;
template <typename T>
class MeshData;
class NeighborBlock;
class Packages_t;
class ParameterInput;

namespace geometry {

inline constexpr char physical_coordinates_field[] = "px";
inline constexpr char rezone_corner_mass_field[] = "parthenon_rezone_corner_mass";
inline constexpr char physical_amr_nodal_param[] = "physical_amr_nodal";
inline constexpr char physical_amr_density_param[] = "physical_amr_density";
inline constexpr char physical_coordinates_package[] = "ParthenonPhysicalCoordinates";

struct PhysicalCoordinatesView {
  ParArrayND<Real, VariableState> nodes;
  Real handedness;
  Kokkos::Array<int, 3> interior_start{};
  bool inherited_fan = false;

  KOKKOS_INLINE_FUNCTION Point operator()(int k, int j, int i) const {
    return {nodes(0, k, j, i), nodes(1, k, j, i), nodes(2, k, j, i)};
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION int InheritedCorner(int k, int j, int i) const {
    if (!inherited_fan) return -1;
    int corner = (i - interior_start[0]) & 1;
    if constexpr (Dim >= 2) corner |= ((j - interior_start[1]) & 1) << 1;
    if constexpr (Dim == 3) corner |= ((k - interior_start[2]) & 1) << 2;
    return corner;
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION CellGeometry Cell(int k, int j, int i) const {
    const auto cell = LoadCell<Dim>(*this, k, j, i);
    const int corner = InheritedCorner<Dim>(k, j, i);
    return corner < 0 ? MeasureCell(cell, handedness)
                      : MeasureRefinedCell(cell, corner, handedness);
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION Point PhysicalPoint(int k, int j, int i,
                                             const Point &logical) const {
    return MapCellPoint(LoadCell<Dim>(*this, k, j, i), logical,
                        InheritedCorner<Dim>(k, j, i));
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION bool LogicalPoint(int k, int j, int i, const Point &position,
                                           Point &logical) const {
    return LocateCellPoint(LoadCell<Dim>(*this, k, j, i), position, logical,
                           InheritedCorner<Dim>(k, j, i));
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION FaceGeometry Face(CoordinateDirection dir, bool upper, int k,
                                           int j, int i) const {
    KOKKOS_ASSERT(dir >= X1DIR && dir < X1DIR + Dim);
    return MeasureCellFace(LoadCell<Dim>(*this, k, j, i), dir - X1DIR, upper,
                           InheritedCorner<Dim>(k, j, i), handedness);
  }

  KOKKOS_INLINE_FUNCTION ElementGeometry Edge(CoordinateDirection dir, int k, int j,
                                              int i) const {
    KOKKOS_ASSERT(dir >= X1DIR && dir <= X3DIR);
    return MeasureEdge((*this)(k, j, i), (*this)(k + (dir == X3DIR), j + (dir == X2DIR),
                                                 i + (dir == X1DIR)));
  }
};

struct PhysicalPeriodicImage {
  Point shift{};
  Real cosine = 1, sine = 0;
  bool wrapped = false;

  KOKKOS_INLINE_FUNCTION Point operator()(const Point &p) const {
    return {cosine * p[0] - sine * p[1] + shift[0],
            sine * p[0] + cosine * p[1] + shift[1], p[2] + shift[2]};
  }
};

inline std::string NodalCornerField(const std::string &node) {
  return "parthenon_amr_corner." + node;
}

void TransferNodalAMR(Mesh &mesh, bool gather);
Packages_t WithPhysicalCoordinates(const Packages_t &packages, ParameterInput *pin,
                                   bool multilevel, bool multigrid);
PhysicalCoordinatesView GetPhysicalCoordinates(MeshBlock &block);
// Device views indexed in the same block order as MeshData and its variable packs.
ParArray1DRaw<PhysicalCoordinatesView>
PackPhysicalCoordinates(const MeshData<Real> &mesh_data);
bool CanCoarsenPhysicalCoordinates(MeshBlock &block);
void InitializePhysicalCoordinates(MeshBlock &block, ParameterInput *pin);
void SetPhysicalCoordinateParentCorner(MeshBlock &block);
void FillPhysicalCoordinateBoundary(MeshBlock &block, BoundaryFace face, bool coarse);
bool ExtrapolateMultigridPhysicalHalo(const MeshBlock &block,
                                      const NeighborBlock &neighbor);
PhysicalPeriodicImage GetPhysicalPeriodicImage(const MeshBlock &block,
                                               const NeighborBlock &neighbor);

} // namespace geometry
} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // COORDINATES_PHYSICAL_COORDINATES_HPP_
