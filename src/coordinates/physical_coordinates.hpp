//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#ifndef COORDINATES_PHYSICAL_COORDINATES_HPP_
#define COORDINATES_PHYSICAL_COORDINATES_HPP_

#include "config.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include "coordinates/simplex_geometry.hpp"
#include "interface/variable_state.hpp"
#include "parthenon_arrays.hpp"

namespace parthenon {
class Mesh;
class MeshBlock;
class NeighborBlock;
class Packages_t;
class ParameterInput;

namespace geometry {

inline constexpr char physical_coordinates_field[] = "px";
inline constexpr char rezone_corner_mass_field[] = "parthenon_rezone_corner_mass";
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
  KOKKOS_INLINE_FUNCTION CellGeometry Cell(int k, int j, int i) const {
    const auto cell = LoadCell<Dim>(*this, k, j, i);
    if constexpr (Dim >= 2) {
      if (inherited_fan) {
        int corner = ((i - interior_start[0]) & 1) | (((j - interior_start[1]) & 1) << 1);
        if constexpr (Dim == 3) {
          corner |= ((k - interior_start[2]) & 1) << 2;
          const auto centers = CornerFanCenters(cell, corner);
          return MeasureCell(cell, centers.cell, centers.faces, handedness);
        } else {
          const int lo = Kokkos::min(corner, corner ^ 3);
          const int hi = lo ^ 3;
          const auto center =
              cell.vertices[lo] + Real{0.5} * (cell.vertices[hi] - cell.vertices[lo]);
          return MeasureCell(cell, center, {}, handedness);
        }
      }
    }
    return MeasureCell(cell, handedness);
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

Packages_t WithPhysicalCoordinates(const Packages_t &packages, ParameterInput *pin,
                                   bool multilevel, bool multigrid);
PhysicalCoordinatesView GetPhysicalCoordinates(MeshBlock &block);
bool CanCoarsenPhysicalCoordinates(MeshBlock &block);
void InitializePhysicalCoordinates(MeshBlock &block, ParameterInput *pin);
void FillPhysicalCoordinateBoundary(MeshBlock &block, BoundaryFace face, bool coarse);
PhysicalPeriodicImage GetPhysicalPeriodicImage(const MeshBlock &block,
                                               const NeighborBlock &neighbor);

} // namespace geometry
} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // COORDINATES_PHYSICAL_COORDINATES_HPP_
