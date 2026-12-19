//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "coordinates/physical_coordinates.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <Kokkos_MathematicalFunctions.hpp>

#include "bvals/neighbor_block.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/physical_cell_refinement.hpp"
#include "coordinates/physical_coordinate_refinement.hpp"
#include "interface/packages.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "parameter_input.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry {

Packages_t WithPhysicalCoordinates(const Packages_t &packages, ParameterInput *pin,
                                   bool multilevel, bool multigrid) {
  constexpr char block[] = "parthenon/mesh";
  constexpr char parameter[] = "physical_coordinates";
  if (!pin->DoesParameterExist(block, parameter) || !pin->GetBoolean(block, parameter))
    return packages;

  PARTHENON_REQUIRE_THROWS(
      !multigrid, "Multigrid geometry transfer for physical coordinates is pending");
  auto pkg = std::make_shared<StateDescriptor>(physical_coordinates_package);
  Metadata position({Metadata::Node, Metadata::Derived, Metadata::OneCopy,
                     Metadata::Restart, Metadata::CoordinatesVec,
                     Metadata::ForceRemeshComm, Metadata::PhysicalCoordinates},
                    std::vector<int>{3});
  if (multilevel) {
    position.Set(Metadata::FillGhost);
    position.RegisterRefinementOps<detail::CopyCoincidentVertex<false>,
                                   detail::CopyCoincidentVertex<true>,
                                   detail::ProlongatePhysicalVertex>();
  }
  pkg->AddField(physical_coordinates_field, position);
  bool save_corner_mass = false;
  for (const auto &[name, package] : packages.AllPackages()) {
    for (const auto &[id, md] : package->AllFields()) {
      save_corner_mass |= md.AllFlagsSet(Metadata::Node, Metadata::RemapMassWeighted);
    }
  }
  if (save_corner_mass && !multilevel) {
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
  const auto &bounds = block.cellbounds;
  return {block.meshblock_data.Get()->GetVarPtr(physical_coordinates_field)->data,
          handedness,
          {bounds.GetBoundsI(IndexDomain::interior).s,
           bounds.GetBoundsJ(IndexDomain::interior).s,
           bounds.GetBoundsK(IndexDomain::interior).s},
          block.loc.level() > block.pmy_mesh->GetRootLevel()};
}

namespace {
// A hanging vertex can move tangentially without changing a parent segment or
// planar fan. For a warped face, keep the inherited fan center to preserve its
// triangles and the volume they enclose.
template <typename Vertex>
KOKKOS_INLINE_FUNCTION bool SamePlanarSurface(const Vertex &vertex, int varying,
                                              const Point &p, Real tolerance) {
  const auto a = vertex(0);
  const auto ap = p - a;
  const int first = varying & -varying;
  const auto b = vertex(first);
  if (first == varying) {
    const auto ab = b - a;
    const Real length = Norm(ab);
    if (!(length > 0)) return false;
    const auto tangent = (Real{1} / length) * ab;
    const Real along = Dot(ap, tangent);
    return along >= -tolerance && along <= length + tolerance &&
           Norm(ap - along * tangent) <= tolerance;
  }

  const auto c = vertex(varying);
  const auto d = vertex(varying ^ first);
  const auto normal = Cross(b - a, d - a);
  const Real area = Norm(normal);
  if (!(area > 0)) return false;
  const auto unit = (Real{1} / area) * normal;
  if (!(Kokkos::abs(Dot(unit, c - a)) <= tolerance &&
        Kokkos::abs(Dot(unit, ap)) <= tolerance))
    return false;
  const Kokkos::Array<Point, 4> face{a, b, c, d};
  for (int e = 0; e < 4; ++e) {
    const auto edge = face[(e + 1) % 4] - face[e];
    if (!(Dot(Cross(edge, p - face[e]), unit) >= -tolerance * Norm(edge))) return false;
  }
  return true;
}
} // namespace

bool CanCoarsenPhysicalCoordinates(MeshBlock &block) {
  auto &position = *block.meshblock_data.Get()->GetVarPtr(physical_coordinates_field);
  const auto geometry = GetPhysicalCoordinates(block);
  const int ndim = block.pmy_mesh->ndim;
  const auto &bounds = block.cellbounds;
  const auto ib = bounds.GetBoundsI(IndexDomain::interior, TE::NN);
  const auto jb = bounds.GetBoundsJ(IndexDomain::interior, TE::NN);
  const auto kb = bounds.GetBoundsK(IndexDomain::interior, TE::NN);
  const int parent_corner = position.coarse_s.coordinate_parent_corner;
  constexpr Real tolerance = 32 * std::numeric_limits<Real>::epsilon();
  int incompatible = 0;
  Kokkos::parallel_reduce(
      "Check physical AMR coarsening",
      Kokkos::MDRangePolicy<DevExecSpace, Kokkos::Rank<3>>(
          {kb.s, jb.s, ib.s}, {kb.e + 1, jb.e + 1, ib.e + 1}),
      KOKKOS_LAMBDA(int k, int j, int i, int &bad) {
        const int di = (i - ib.s) & 1;
        const int dj = ndim >= 2 ? (j - jb.s) & 1 : 0;
        const int dk = ndim == 3 ? (k - kb.s) & 1 : 0;
        const int varying = di + 2 * dj + 4 * dk;
        // Coincident nodes are retained. In 3D a parent cell's interior node
        // can move without changing the surface or volume of the parent.
        if (varying == 0 || varying == 7) return;
        const int local = (((i - ib.s) / 2) & 1) | ((((j - jb.s) / 2) & 1) << 1) |
                          ((((k - kb.s) / 2) & 1) << 2);
        const auto vertex = [&](int b) {
          return geometry(k - dk + 2 * ((b >> 2) & 1), j - dj + 2 * ((b >> 1) & 1),
                          i - di + 2 * (b & 1));
        };
        const auto expected =
            detail::SubdivisionVertex(vertex, varying, parent_corner, local);
        const auto actual = geometry(k, j, i);
        const auto origin = vertex(0);
        Real scale = 0;
        for (int d = 0; d < 3; ++d)
          scale = Kokkos::max(scale, Kokkos::abs(origin[d]));
        for (int b = varying; b != 0; b = (b - 1) & varying) {
          const auto p = vertex(b);
          for (int d = 0; d < 3; ++d)
            scale = Kokkos::max(scale, Kokkos::abs(p[d]));
        }
        const Real threshold = tolerance * scale;
        bool same = true;
        for (int d = 0; d < 3; ++d)
          same &= Kokkos::abs(actual[d] - expected[d]) <= threshold;
        if (!same && !SamePlanarSurface(vertex, varying, actual, threshold)) bad = 1;
      },
      Kokkos::Max<int>(incompatible));
  return incompatible <= 0;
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

void InitializePhysicalCoordinates(MeshBlock &block, ParameterInput *pin) {
  auto &position = *block.meshblock_data.Get()->GetVarPtr(physical_coordinates_field);
  const auto px = position.data;
  const auto &mesh = *block.pmy_mesh;
  const int level = block.loc.level() - mesh.GetRootLevel();
  if (level > 1) {
    int corner = 0;
    for (int d = 0; d < mesh.ndim; ++d) {
      const auto dir = static_cast<CoordinateDirection>(d + 1);
      const int offset = (block.loc.l(d) & 1) * (block.block_size.nx(dir) / 2);
      corner |= (offset & 1) << d;
    }
    position.coarse_s.coordinate_parent_corner = corner;
  }
  const auto ancestor = level > 0 ? block.loc.GetParent(level) : block.loc;
  const Coordinates_t coords =
      level > 0 ? Coordinates_t(mesh.GetBlockSize(ancestor), pin) : block.coords;
  const int ndim = mesh.ndim;
  // A static fine leaf starts in the same piecewise-affine chart it would inherit
  // if its root-level ancestor were refined during a run.
  const Real scale = std::ldexp(Real{1}, -level);
  const auto bits = level < 64 ? (std::uint64_t{1} << level) - 1 : ~std::uint64_t{0};
  Point offset{};
  for (int d = 0; d < ndim; ++d) {
    const auto dir = static_cast<CoordinateDirection>(d + 1);
    const auto child = static_cast<std::uint64_t>(block.loc.l(d)) & bits;
    offset[d] = scale * static_cast<Real>(child) * block.block_size.nx(dir);
  }
  const auto start = block.coords.GetStartIndex();
  const auto ib =
      block.cellbounds.GetBoundsI(IndexDomain::entire, TopologicalElement::NN);
  const auto jb =
      block.cellbounds.GetBoundsJ(IndexDomain::entire, TopologicalElement::NN);
  const auto kb =
      block.cellbounds.GetBoundsK(IndexDomain::entire, TopologicalElement::NN);
  par_for(
      DEFAULT_LOOP_PATTERN, "Initialize physical vertices", DevExecSpace(), kb.s, kb.e,
      jb.s, jb.e, ib.s, ib.e, KOKKOS_LAMBDA(int k, int j, int i) {
        Point point;
        if (level == 0) {
          point = CartesianNode(coords, k, j, i);
        } else {
          const int idx[]{i, j, k};
          int base[3]{};
          Point local{};
          for (int d = 0; d < ndim; ++d) {
            const Real x = offset[d] + scale * (idx[d] - start[d]);
            const Real whole = Kokkos::floor(x);
            base[d] = start[d] + static_cast<int>(whole);
            local[d] = x - whole;
          }
          auto node = [&](int ak, int aj, int ai) {
            return CartesianNode(coords, ak, aj, ai);
          };
          if (ndim == 3) {
            point = MapCellPoint(LoadCell<3>(node, base[2], base[1], base[0]), local);
          } else if (ndim == 2) {
            point = MapCellPoint(LoadCell<2>(node, base[2], base[1], base[0]), local);
          } else {
            point = MapCellPoint(LoadCell<1>(node, base[2], base[1], base[0]), local);
          }
        }
        for (int d = 0; d < 3; ++d)
          px(d, k, j, i) = point[d];
      });
  Kokkos::fence("Make physical vertices available to initialization callbacks");
}

PhysicalPeriodicImage GetPhysicalPeriodicImage(const MeshBlock &block,
                                               const NeighborBlock &neighbor) {
  PhysicalPeriodicImage image;
  Point shift{};
  const auto &domain = block.pmy_mesh->mesh_size;
  const auto offsets = static_cast<std::array<int, 3>>(neighbor.offsets);
  for (int d = 0; d < 3; ++d) {
    if (offsets[d] == 0 ||
        block.boundary_flag[2 * d + (offsets[d] > 0)] != BoundaryFlag::periodic)
      continue;
    const auto dir = static_cast<CoordinateDirection>(d + 1);
    shift[d] = -offsets[d] * (domain.xmax(dir) - domain.xmin(dir));
    image.wrapped = true;
  }
  if constexpr (IsCoord<UniformCartesian>()) {
    image.shift = shift;
  } else {
    PARTHENON_REQUIRE_THROWS(shift[0] == 0,
                             "The radial chart direction has no periodic image");
    if constexpr (IsCoord<UniformCylindrical>()) {
      image.shift[2] = shift[1];
    } else {
      PARTHENON_REQUIRE_THROWS(shift[1] == 0,
                               "The spherical polar direction has no periodic image");
    }
    image.cosine = std::cos(shift[2]);
    image.sine = std::sin(shift[2]);
  }
  return image;
}

void FillPhysicalCoordinateBoundary(MeshBlock &block, BoundaryFace face, bool coarse) {
  const auto var = block.meshblock_data.Get()->GetVarPtr(physical_coordinates_field);
  const auto px = coarse ? var->coarse_s : var->data;
  const auto &bounds = coarse ? block.c_cellbounds : block.cellbounds;
  constexpr auto node = TopologicalElement::NN;
  const int axis = static_cast<int>(face) / 2;
  const bool upper = static_cast<int>(face) % 2 != 0;
  const int inward = upper ? -1 : 1;
  const auto interior = axis == 0   ? bounds.GetBoundsI(IndexDomain::interior, node)
                        : axis == 1 ? bounds.GetBoundsJ(IndexDomain::interior, node)
                                    : bounds.GetBoundsK(IndexDomain::interior, node);
  const int wall = upper ? interior.e : interior.s;
  const IndexDomain domain =
      axis == 0   ? (upper ? IndexDomain::outer_x1 : IndexDomain::inner_x1)
      : axis == 1 ? (upper ? IndexDomain::outer_x2 : IndexDomain::inner_x2)
                  : (upper ? IndexDomain::outer_x3 : IndexDomain::inner_x3);
  block.par_for_bndry(
      "Extend the physical mesh boundary", IndexRange{0, 2}, domain, node, coarse, false,
      KOKKOS_LAMBDA(int n, int k, int j, int i) {
        const int di = axis == 0, dj = axis == 1, dk = axis == 2;
        const int offset = di * i + dj * j + dk * k - wall;
        const int wk = k - dk * offset, wj = j - dj * offset, wi = i - di * offset;
        const Real at_wall = px(n, wk, wj, wi);
        const Real inside = px(n, wk + dk * inward, wj + dj * inward, wi + di * inward);
        px(n, k, j, i) = at_wall + (offset * inward) * (inside - at_wall);
      });
}

} // namespace parthenon::geometry

namespace parthenon {

void StateDescriptor::ConfigurePhysicalCellAMR() {
  if (!FieldPresent(geometry::physical_coordinates_field) ||
      !GetFieldMetadata(geometry::physical_coordinates_field)
           .AllFlagsSet(Metadata::PhysicalCoordinates, Metadata::FillGhost))
    return;
  std::string density;
  std::vector<std::string> nodal;
  bool needs_density = false;
  bool needs_density_ghosts = false;
  bool needs_corner_mass = false;
  for (auto &[id, md] : metadataMap_) {
    if (md.AllFlagsSet(Metadata::Flux, Metadata::PhysicalFlux)) {
      PARTHENON_REQUIRE_THROWS(
          md.IsSet(Metadata::Face) && !md.IsSet(Metadata::Fine),
          "Physical flux correction requires base-resolution face fluxes");
      md.RegisterRefinementOps<refinement_ops::ProlongateSharedMinMod,
                               geometry::detail::RestrictPhysicalFlux>();
      refinementFuncMaps_.Register(md, id.label());
    }
    const int policies =
        md.IsSet(Metadata::RemapExtensive) + md.IsSet(Metadata::RemapVolumeWeighted) +
        md.IsSet(Metadata::RemapMassWeighted) + md.IsSet(Metadata::RemapDensity);
    if (policies == 0) continue;
    const auto label = id.label();
    PARTHENON_REQUIRE_THROWS(
        policies == 1 && md.IsSet(Metadata::Real) && !md.IsSet(Metadata::Sparse),
        "Physical AMR requires one remap policy on a dense real field: " + label);
    if (md.IsSet(Metadata::Node)) {
      PARTHENON_REQUIRE_THROWS(
          !md.AnyFlagsSet(Metadata::Fine, Metadata::CellMemAligned,
                          Metadata::RemapDensity),
          "Physical AMR requires a complete base-resolution nodal field: " + label);
      if (md.IsSet(Metadata::RemapMassWeighted)) {
        needs_density = needs_corner_mass = true;
      }
      nodal.push_back(label);
      md.Set(Metadata::ForceRemeshComm);
      md.RegisterRefinementOps<geometry::detail::ProlongateNodalGhost<true>,
                               geometry::detail::CopyCoincidentVertex<true>,
                               geometry::detail::ProlongateNodalGhost<false>>(false);
      refinementFuncMaps_.Register(md, label);
      continue;
    }
    PARTHENON_REQUIRE_THROWS(md.IsSet(Metadata::Cell),
                             "Physical AMR requires a cell or nodal field: " + label);
    if (md.IsSet(Metadata::Fine)) {
      PARTHENON_REQUIRE_THROWS(
          md.IsSet(Metadata::RemapExtensive) && !md.IsSet(Metadata::FillGhost),
          "Physical AMR supports extensive Fine corner fields without FillGhost: " +
              label);
      md.Set(Metadata::ForceRemeshComm);
      md.RegisterRefinementOps<geometry::detail::TransferPhysicalCell<false, true>,
                               geometry::detail::TransferPhysicalCell<true, true>>(false);
      refinementFuncMaps_.Register(md, label);
      continue;
    }
    if (md.IsSet(Metadata::RemapDensity)) {
      PARTHENON_REQUIRE_THROWS(
          density.empty() && std::all_of(md.Shape().begin(), md.Shape().end(),
                                         [](int n) { return n == 1; }),
          "Physical AMR requires a unique scalar cell mass density: " + label);
      density = label;
    }
    if (md.IsSet(Metadata::RemapMassWeighted)) {
      needs_density = true;
      needs_density_ghosts |= md.IsSet(Metadata::FillGhost);
    }
    md.Set(Metadata::ForceRemeshComm);
    md.RegisterRefinementOps<geometry::detail::TransferPhysicalCell<false>,
                             geometry::detail::TransferPhysicalCell<true>>(false);
    refinementFuncMaps_.Register(md, label);
  }
  PARTHENON_REQUIRE_THROWS(!needs_density || !density.empty(),
                           "Mass-weighted AMR requires a field tagged RemapDensity");
  PARTHENON_REQUIRE_THROWS(
      !needs_density_ghosts || GetFieldMetadata(density).IsSet(Metadata::FillGhost),
      "Mass-weighted AMR ghost exchange requires FillGhost on the tagged density");
  auto add_corner_field = [&](const std::string &label, const auto &shape, bool restart) {
    Metadata md({Metadata::Cell, Metadata::Fine, Metadata::Derived, Metadata::OneCopy,
                 Metadata::ForceRemeshComm, Metadata::RemapExtensive},
                shape);
    if (restart) md.Set(Metadata::Restart);
    md.RegisterRefinementOps<geometry::detail::TransferPhysicalCell<false, true>,
                             geometry::detail::TransferPhysicalCell<true, true>>();
    PARTHENON_REQUIRE_THROWS(AddField(label, md),
                             "Duplicate physical AMR corner field: " + label);
  };
  std::sort(nodal.begin(), nodal.end());
  for (const auto &label : nodal) {
    const auto shape = GetFieldMetadata(label).Shape();
    add_corner_field(geometry::NodalCornerField(label), shape, false);
  }
  if (needs_corner_mass)
    add_corner_field(geometry::rezone_corner_mass_field, std::vector<int>{1}, true);
  AddParam(geometry::physical_amr_nodal_param, nodal);
  AddParam(geometry::physical_amr_density_param, density);
}

} // namespace parthenon

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
