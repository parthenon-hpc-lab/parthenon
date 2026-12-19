//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <memory>
#include <type_traits>
#include <vector>

#include <Kokkos_MathematicalFunctions.hpp>

#include "coordinates/coordinates.hpp"
#include "interface/packages.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/meshblock.hpp"
#include "parameter_input.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry {

Packages_t WithPhysicalCoordinates(const Packages_t &packages, ParameterInput *pin,
                                   bool multilevel) {
  constexpr char block[] = "parthenon/mesh";
  constexpr char parameter[] = "physical_coordinates";
  if (!pin->DoesParameterExist(block, parameter) || !pin->GetBoolean(block, parameter))
    return packages;

  PARTHENON_REQUIRE_THROWS(!multilevel,
                           "physical_coordinates currently requires a single mesh level");
  auto pkg = std::make_shared<StateDescriptor>(physical_coordinates_package);
  pkg->AddField(
      physical_coordinates_field,
      Metadata({Metadata::Node, Metadata::Derived, Metadata::OneCopy, Metadata::Restart,
                Metadata::CoordinatesVec, Metadata::ForceRemeshComm},
               std::vector<int>{3}));
  bool save_corner_mass = false;
  for (const auto &[name, package] : packages.AllPackages()) {
    for (const auto &[id, md] : package->AllFields()) {
      save_corner_mass |= md.AllFlagsSet(Metadata::Node, Metadata::RemapMassWeighted);
    }
  }
  if (save_corner_mass) {
    pkg->AddField(rezone_corner_mass_field,
                  Metadata({Metadata::Cell, Metadata::Fine, Metadata::Derived,
                            Metadata::OneCopy, Metadata::Restart}));
  }
  auto result = packages;
  result.Add(pkg);
  return result;
}

PhysicalCoordinatesView GetPhysicalCoordinates(MeshBlock &block) {
  // The cylindrical chart orders its axes (r, z, phi).
  constexpr Real handedness = IsCoord<UniformCylindrical>() ? -1 : 1;
  return {block.meshblock_data.Get()->GetVarPtr(physical_coordinates_field)->data,
          handedness};
}

namespace {
template <typename Coordinates>
KOKKOS_INLINE_FUNCTION Point CartesianNode(const Coordinates &coords, int k, int j,
                                           int i) {
  const Real x1 = coords.template X<X1DIR, TopologicalElement::NN>(k, j, i);
  const Real x2 = coords.template X<X2DIR, TopologicalElement::NN>(k, j, i);
  const Real x3 = coords.template X<X3DIR, TopologicalElement::NN>(k, j, i);
  if constexpr (std::is_same_v<Coordinates, UniformCylindrical>) {
    return {x1 * Kokkos::cos(x3), x1 * Kokkos::sin(x3), x2};
  } else if constexpr (std::is_same_v<Coordinates, UniformSpherical>) {
    const Real radius_xy = x1 * Kokkos::sin(x2);
    return {radius_xy * Kokkos::cos(x3), radius_xy * Kokkos::sin(x3),
            x1 * Kokkos::cos(x2)};
  } else {
    return {x1, x2, x3};
  }
}
} // namespace

void InitializePhysicalCoordinates(MeshBlock &block) {
  const auto px = GetPhysicalCoordinates(block).nodes;
  const auto coords = block.coords;
  const auto ib =
      block.cellbounds.GetBoundsI(IndexDomain::entire, TopologicalElement::NN);
  const auto jb =
      block.cellbounds.GetBoundsJ(IndexDomain::entire, TopologicalElement::NN);
  const auto kb =
      block.cellbounds.GetBoundsK(IndexDomain::entire, TopologicalElement::NN);
  par_for(
      DEFAULT_LOOP_PATTERN, "Initialize physical vertices", DevExecSpace(), kb.s, kb.e,
      jb.s, jb.e, ib.s, ib.e, KOKKOS_LAMBDA(int k, int j, int i) {
        const auto point = CartesianNode(coords, k, j, i);
        for (int d = 0; d < 3; ++d)
          px(d, k, j, i) = point[d];
      });
  Kokkos::fence("Make physical vertices available to initialization callbacks");
}

} // namespace parthenon::geometry

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
