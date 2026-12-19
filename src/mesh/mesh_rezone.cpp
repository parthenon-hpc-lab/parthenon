//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "mesh/mesh_rezone.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <limits>
#include <utility>
#include <vector>

#include "coordinates/swept_geometry.hpp"
#include "interface/meshblock_data.hpp"
#include "mesh/mesh.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry {
namespace {

using Array = ParArrayND<Real, VariableState>;
using BoxPolicy = Kokkos::MDRangePolicy<DevExecSpace, Kokkos::Rank<3>>;

enum class RemapKind { integral, volume_average, mass_average, density };

KOKKOS_INLINE_FUNCTION bool PositiveTetPath(const Kokkos::Array<Point, 3> &old_edges,
                                            const Kokkos::Array<Point, 3> &new_edges,
                                            Real handedness) {
  auto det = [&](const Point &a, const Point &b, const Point &c) {
    return handedness * Dot(a, Cross(b, c));
  };
  const auto &a = old_edges;
  const auto &b = new_edges;
  // The signed volume is a cubic in time. Nonnegative Bernstein coefficients
  // certify orientation throughout the move; the endpoint tests are handled below.
  return det(b[0], a[1], a[2]) + det(a[0], b[1], a[2]) + det(a[0], a[1], b[2]) >= 0 &&
         det(a[0], b[1], b[2]) + det(b[0], a[1], b[2]) + det(b[0], b[1], a[2]) >= 0;
}

KOKKOS_INLINE_FUNCTION bool PositiveCellPath(const CellVertices<3> &a,
                                             const CellVertices<3> &b, Real handedness) {
  const auto center0 = Mean(a.vertices);
  const auto center1 = Mean(b.vertices);
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      const auto f0 = a.Face(axis, side);
      const auto f1 = b.Face(axis, side);
      const auto c0 = Mean(f0);
      const auto c1 = Mean(f1);
      for (int e = 0; e < 4; ++e) {
        const int next = (e + 1) % 4;
        if (!PositiveTetPath({c0 - center0, f0[e] - c0, f0[next] - c0},
                             {c1 - center1, f1[e] - c1, f1[next] - c1}, handedness))
          return false;
      }
    }
  }
  return true;
}

struct BlockSweeps {
  ParArray3DRaw<Real> old_volume, new_volume;
  // Entry (axis, k, j, i) is oriented outward through the upper face of cell (k, j, i).
  ParArray4DRaw<FaceSweep> positive_faces;
  IndexRange ib, jb, kb;

  template <typename Sample>
  KOKKOS_INLINE_FUNCTION Real Inflow(int k, int j, int i, const Sample &sample) const {
    Real gain = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const int di = axis == 0;
      const int dj = axis == 1;
      const int dk = axis == 2;
      const int idx = di * i + dj * j + dk * k;
      const auto bounds = di ? ib : (dj ? jb : kb);
      if (idx < bounds.e) {
        const auto sweep = positive_faces(axis, k, j, i);
        gain += sweep.gained * sample(k + dk, j + dj, i + di);
      }
      if (idx > bounds.s) {
        const auto sweep = positive_faces(axis, k - dk, j - dj, i - di);
        gain += sweep.lost * sample(k - dk, j - dj, i - di);
      }
    }
    return gain;
  }

  KOKKOS_INLINE_FUNCTION Real Outflow(int k, int j, int i) const {
    Real outflow = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const int di = axis == 0;
      const int dj = axis == 1;
      const int dk = axis == 2;
      const int idx = di * i + dj * j + dk * k;
      const auto bounds = di ? ib : (dj ? jb : kb);
      if (idx < bounds.e) outflow += positive_faces(axis, k, j, i).lost;
      if (idx > bounds.s) outflow += positive_faces(axis, k - dk, j - dj, i - di).gained;
    }
    return outflow;
  }
};

using RemapField = std::pair<std::shared_ptr<Variable<Real>>, RemapKind>;

std::vector<RemapField> GetRemapFields(const MeshBlockData<Real> &state, Array &density) {
  std::vector<RemapField> fields;
  bool uses_mass = false;
  for (const auto &var : state.GetVariableVector()) {
    const auto &md = std::as_const(*var).metadata();
    const int policies =
        md.IsSet(Metadata::RemapExtensive) + md.IsSet(Metadata::RemapVolumeWeighted) +
        md.IsSet(Metadata::RemapMassWeighted) + md.IsSet(Metadata::RemapDensity);
    if (policies == 0) continue;
    PARTHENON_REQUIRE_THROWS(policies == 1, "A field must select one remap policy");
    PARTHENON_REQUIRE_THROWS(
        md.IsSet(Metadata::Cell) && !md.IsSet(Metadata::Fine) &&
            !md.IsSet(Metadata::Sparse) && md.IsSet(Metadata::Real),
        "Interior rezoning requires dense, base-resolution cell fields");
    auto kind = RemapKind::integral;
    if (md.IsSet(Metadata::RemapDensity)) {
      PARTHENON_REQUIRE_THROWS(!density.IsAllocated() && var->NumComponents() == 1,
                               "Interior rezoning supports one scalar mass density");
      density = var->data;
      kind = RemapKind::density;
    } else if (md.IsSet(Metadata::RemapMassWeighted)) {
      uses_mass = true;
      kind = RemapKind::mass_average;
    } else if (md.IsSet(Metadata::RemapVolumeWeighted)) {
      kind = RemapKind::volume_average;
    }
    fields.emplace_back(var, kind);
  }
  PARTHENON_REQUIRE_THROWS(!uses_mass || density.IsAllocated(),
                           "Mass-weighted remap requires a field tagged RemapDensity");
  return fields;
}

} // namespace

bool RezoneBlockInterior(MeshBlockData<Real> &state, const Array &proposed_nodes) {
  auto &block = *state.GetBlockPointer();
  PARTHENON_REQUIRE_THROWS(block.pmy_mesh->ndim == 3,
                           "Interior rezoning requires 3D cells");
  const auto old = GetPhysicalCoordinates(block);
  PARTHENON_REQUIRE_THROWS(proposed_nodes.IsAllocated() &&
                               proposed_nodes.KokkosView().data() !=
                                   old.nodes.KokkosView().data(),
                           "Proposed vertices require storage independent of px");
  for (int d = 1; d <= 7; ++d) {
    PARTHENON_REQUIRE_THROWS(proposed_nodes.GetDim(d) == old.nodes.GetDim(d),
                             "Proposed vertices must have the same layout as px");
  }
  const PhysicalCoordinatesView proposed{proposed_nodes, old.handedness};
  Array density;
  const auto fields = GetRemapFields(state, density);

  const auto ib = block.cellbounds.GetBoundsI(IndexDomain::interior);
  const auto jb = block.cellbounds.GetBoundsJ(IndexDomain::interior);
  const auto kb = block.cellbounds.GetBoundsK(IndexDomain::interior);
  const auto cells = BoxPolicy({kb.s, jb.s, ib.s}, {kb.e + 1, jb.e + 1, ib.e + 1});
  const auto nodes =
      BoxPolicy({0, 0, 0}, {proposed_nodes.GetDim(3), proposed_nodes.GetDim(2),
                            proposed_nodes.GetDim(1)});
  int invalid = 0;
  Kokkos::parallel_reduce(
      "Validate proposed vertex bounds", nodes,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        if (k > kb.s && k <= kb.e && j > jb.s && j <= jb.e && i > ib.s && i <= ib.e)
          return;
        const auto a = old(k, j, i);
        const auto b = proposed(k, j, i);
        for (int d = 0; d < 3; ++d)
          if (a[d] != b[d]) ++count;
      },
      invalid);
  if (invalid) return false;

  const int ni = ib.e + 1;
  const int nj = jb.e + 1;
  const int nk = kb.e + 1;
  const BlockSweeps sweeps{ParArray3DRaw<Real>("old cell volume", nk, nj, ni),
                           ParArray3DRaw<Real>("new cell volume", nk, nj, ni),
                           ParArray4DRaw<FaceSweep>("upper face sweep", 3, nk, nj, ni),
                           ib,
                           jb,
                           kb};
  Kokkos::parallel_reduce(
      "Measure rezoned cells and swept faces", cells,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const auto a = LoadCell<3>(old, k, j, i);
        const auto b = LoadCell<3>(proposed, k, j, i);
        const auto before = MeasureCell(a, old.handedness);
        const auto after = MeasureCell(b, old.handedness);
        if (!(before.measure > 0 && after.measure > 0 &&
              Kokkos::isfinite(before.measure) && Kokkos::isfinite(after.measure) &&
              before.min_signed_simplex_measure >= 0 &&
              after.min_signed_simplex_measure >= 0 &&
              PositiveCellPath(a, b, old.handedness))) {
          ++count;
          return;
        }
        sweeps.old_volume(k, j, i) = before.measure;
        sweeps.new_volume(k, j, i) = after.measure;
        for (int axis = 0; axis < 3; ++axis) {
          const auto f0 = a.Face(axis, 1);
          const auto f1 = b.Face(axis, 1);
          sweeps.positive_faces(axis, k, j, i) =
              SweepFace(f0, f1, Mean(f0), Mean(f1), old.handedness);
        }
      },
      invalid);
  if (invalid) return false;

  const bool have_density = density.IsAllocated();
  ParArray3DRaw<Real> new_mass;
  if (have_density) new_mass = ParArray3DRaw<Real>("remapped mass", nk, nj, ni);
  constexpr Real tolerance = 128 * std::numeric_limits<Real>::epsilon();
  Kokkos::parallel_reduce(
      "Validate remap transfers", cells,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const Real old_volume = sweeps.old_volume(k, j, i);
        const Real new_volume = sweeps.new_volume(k, j, i);
        const Real outflow = sweeps.Outflow(k, j, i);
        const Real net =
            sweeps.Inflow(k, j, i, [](int, int, int) { return Real{1}; }) - outflow;
        if (!(outflow <= old_volume &&
              Kokkos::abs((new_volume - old_volume) - net) <=
                  tolerance * Kokkos::fmax(old_volume, new_volume))) {
          ++count;
        }
        if (have_density) {
          const Real rho = density(k, j, i);
          const Real mass = rho * (old_volume - outflow) +
                            sweeps.Inflow(k, j, i, [&](int sk, int sj, int si) {
                              return density(sk, sj, si);
                            });
          if (!(rho >= 0 && mass >= 0 && Kokkos::isfinite(mass))) ++count;
          new_mass(k, j, i) = mass;
        }
      },
      invalid);
  if (invalid) return false;

  std::vector<Array> staged;
  staged.reserve(fields.size());
  for (const auto &[var, kind] : fields) {
    const Array values = var->data;
    const int n6 = values.GetDim(6), n5 = values.GetDim(5), n4 = values.GetDim(4);
    Array result("rezoned field", n6, n5, n4, values.GetDim(3), values.GetDim(2),
                 values.GetDim(1));
    result.DeepCopy(values);
    const auto mode = kind;
    Kokkos::parallel_for(
        "Rezone cell-centered field", cells, KOKKOS_LAMBDA(int k, int j, int i) {
          const Real volume = sweeps.new_volume(k, j, i);
          if (mode == RemapKind::density) {
            result(k, j, i) = new_mass(k, j, i) / volume;
            return;
          }
          const Real retained_volume =
              sweeps.old_volume(k, j, i) - sweeps.Outflow(k, j, i);
          for (int l = 0; l < n6; ++l) {
            for (int m = 0; m < n5; ++m) {
              for (int n = 0; n < n4; ++n) {
                auto sample = [&](int sk, int sj, int si) {
                  const Real value = values(l, m, n, sk, sj, si);
                  if (mode == RemapKind::integral)
                    return value / sweeps.old_volume(sk, sj, si);
                  if (mode == RemapKind::mass_average) return value * density(sk, sj, si);
                  return value;
                };
                const Real integral =
                    sample(k, j, i) * retained_volume + sweeps.Inflow(k, j, i, sample);
                if (mode == RemapKind::integral) {
                  result(l, m, n, k, j, i) = integral;
                } else {
                  const Real weight =
                      mode == RemapKind::mass_average ? new_mass(k, j, i) : volume;
                  result(l, m, n, k, j, i) = weight > 0 ? integral / weight : 0;
                }
              }
            }
          }
        });
    staged.push_back(std::move(result));
  }

  auto px = old.nodes;
  for (std::size_t n = 0; n < fields.size(); ++n)
    fields[n].first->data.DeepCopy(staged[n]);
  px.DeepCopy(proposed_nodes);
  return true;
}

} // namespace parthenon::geometry

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
