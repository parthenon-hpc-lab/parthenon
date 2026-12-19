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
class Packages_t;
class ParameterInput;

namespace geometry {

inline constexpr char physical_coordinates_field[] = "px";
inline constexpr char rezone_corner_mass_field[] = "parthenon_rezone_corner_mass";
inline constexpr char physical_coordinates_package[] = "ParthenonPhysicalCoordinates";

struct PhysicalCoordinatesView {
  ParArrayND<Real, VariableState> nodes;
  Real handedness;

  KOKKOS_INLINE_FUNCTION Point operator()(int k, int j, int i) const {
    return {nodes(0, k, j, i), nodes(1, k, j, i), nodes(2, k, j, i)};
  }

  template <int Dim>
  KOKKOS_INLINE_FUNCTION CellGeometry Cell(int k, int j, int i) const {
    return MeasureCell(LoadCell<Dim>(*this, k, j, i), handedness);
  }
};

Packages_t WithPhysicalCoordinates(const Packages_t &packages, ParameterInput *pin,
                                   bool multilevel);
PhysicalCoordinatesView GetPhysicalCoordinates(MeshBlock &block);
void InitializePhysicalCoordinates(MeshBlock &block);

} // namespace geometry
} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
#endif // COORDINATES_PHYSICAL_COORDINATES_HPP_
