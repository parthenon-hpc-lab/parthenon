//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "mesh/mesh_rezone.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#include "coordinates/swept_geometry.hpp"
#include "interface/meshblock_data.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_rezone_corners.hpp"
#include "mesh/mesh_rezone_exchange.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry {
namespace {

using Array = ParArrayND<Real, VariableState>;
using detail::CornerIndex;
using detail::OpenFaces;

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
                                             const CellVertices<3> &b,
                                             const HexFanCenters &old,
                                             const HexFanCenters &proposed,
                                             Real handedness) {
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      const auto f0 = a.Face(axis, side);
      const auto f1 = b.Face(axis, side);
      const auto &c0 = old.faces[2 * axis + side];
      const auto &c1 = proposed.faces[2 * axis + side];
      for (int e = 0; e < 4; ++e) {
        const int next = (e + 1) % 4;
        if (!PositiveTetPath({c0 - old.cell, f0[e] - c0, f0[next] - c0},
                             {c1 - proposed.cell, f1[e] - c1, f1[next] - c1}, handedness))
          return false;
      }
    }
  }
  return true;
}

struct BlockSweeps {
  Array old_volume;
  ParArray3DRaw<Real> new_volume;
  // Entry (axis, k, j, i) is the upper face of (k, j, i), oriented along +axis.
  ParArray4DRaw<FaceSweep> positive_faces;
  IndexRange ib, jb, kb;
  OpenFaces open;
  int ndim;

  template <typename Visit>
  KOKKOS_INLINE_FUNCTION void ForEachSweep(int k, int j, int i,
                                           const Visit &visit) const {
    for (int axis = 0; axis < ndim; ++axis) {
      const int di = axis == 0;
      const int dj = axis == 1;
      const int dk = axis == 2;
      const int idx = di * i + dj * j + dk * k;
      const auto bounds = di ? ib : (dj ? jb : kb);
      if (idx < bounds.e || open[2 * axis + 1]) {
        const auto sweep = positive_faces(axis, k, j, i);
        visit(k + dk, j + dj, i + di, sweep.gained, sweep.lost);
      }
      if (idx > bounds.s || open[2 * axis]) {
        const auto sweep = positive_faces(axis, k - dk, j - dj, i - di);
        visit(k - dk, j - dj, i - di, sweep.lost, sweep.gained);
      }
    }
  }

  template <typename Sample>
  KOKKOS_INLINE_FUNCTION Real Inflow(int k, int j, int i, const Sample &sample) const {
    Real gain = 0;
    ForEachSweep(k, j, i, [&](int sk, int sj, int si, Real incoming, Real) {
      if (incoming > 0) gain += incoming * sample(sk, sj, si);
    });
    return gain;
  }

  KOKKOS_INLINE_FUNCTION Real Outflow(int k, int j, int i) const {
    Real outflow = 0;
    ForEachSweep(k, j, i,
                 [&](int, int, int, Real, Real outgoing) { outflow += outgoing; });
    return outflow;
  }
};

using RemapField = std::pair<std::shared_ptr<Variable<Real>>, RemapKind>;

int RemapPolicyCount(const Metadata &md) {
  return md.IsSet(Metadata::RemapExtensive) + md.IsSet(Metadata::RemapVolumeWeighted) +
         md.IsSet(Metadata::RemapMassWeighted) + md.IsSet(Metadata::RemapDensity);
}

bool IsAMRCornerStorage(const std::string &label, const Metadata &md) {
  return md.IsSet(Metadata::Fine) &&
         (label == rezone_corner_mass_field || label.starts_with(NodalCornerField("")));
}

PhysicalCoordinatesView WithPositions(PhysicalCoordinatesView view,
                                      const Array &positions) {
  view.nodes = positions;
  return view;
}

std::vector<RemapField> GetRemapFields(const MeshBlockData<Real> &state, Array &density,
                                       bool allow_nodes) {
  std::vector<RemapField> fields;
  bool uses_mass = false;
  for (const auto &var : state.GetVariableVector()) {
    const auto &md = std::as_const(*var).metadata();
    if (IsAMRCornerStorage(var->label(), md)) continue;
    const int policies = RemapPolicyCount(md);
    if (policies == 0) continue;
    PARTHENON_REQUIRE_THROWS(policies == 1, "A field must select one remap policy");
    PARTHENON_REQUIRE_THROWS(
        (md.IsSet(Metadata::Cell) || (allow_nodes && md.IsSet(Metadata::Node) &&
                                      !md.IsSet(Metadata::CellMemAligned))) &&
            !md.IsSet(Metadata::Fine) && !md.IsSet(Metadata::Sparse) &&
            md.IsSet(Metadata::Real),
        "Rezoning requires dense base-resolution cell fields or complete nodal fields "
        "through RezoneMesh");
    auto kind = RemapKind::integral;
    if (md.IsSet(Metadata::RemapDensity)) {
      PARTHENON_REQUIRE_THROWS(md.IsSet(Metadata::Cell) && !density.IsAllocated() &&
                                   var->NumComponents() == 1,
                               "Rezoning supports one scalar cell mass density");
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
  std::sort(fields.begin(), fields.end(), [](const auto &a, const auto &b) {
    return a.first->label() < b.first->label();
  });
  return fields;
}

Array Clone(const Array &source, const char *label) {
  Array result(label, source.GetDim(6), source.GetDim(5), source.GetDim(4),
               source.GetDim(3), source.GetDim(2), source.GetDim(1));
  result.DeepCopy(source);
  return result;
}

bool IndependentLayout(const Array &old, const Array &proposed) {
  if (!proposed.IsAllocated() || proposed.KokkosView().data() == old.KokkosView().data())
    return false;
  for (int d = 1; d <= 7; ++d)
    if (proposed.GetDim(d) != old.GetDim(d)) return false;
  return true;
}

BlockSweeps AllocateSweeps(const IndexShape &bounds, const OpenFaces &open, int ndim) {
  const auto ni = bounds.ncellsi(IndexDomain::entire);
  const auto nj = bounds.ncellsj(IndexDomain::entire);
  const auto nk = bounds.ncellsk(IndexDomain::entire);
  return {Array("old cell volume", nk, nj, ni),
          ParArray3DRaw<Real>("new cell volume", nk, nj, ni),
          ParArray4DRaw<FaceSweep>("upper face sweep", 3, nk, nj, ni),
          bounds.GetBoundsI(IndexDomain::interior),
          bounds.GetBoundsJ(IndexDomain::interior),
          bounds.GetBoundsK(IndexDomain::interior),
          open,
          ndim};
}

bool FixedVerticesValid(const PhysicalCoordinatesView &old,
                        const PhysicalCoordinatesView &proposed,
                        const BlockSweeps &sweeps, bool check_ghosts = true) {
  const auto &px = proposed.nodes;
  const IndexRange kb = check_ghosts
                            ? IndexRange{0, px.GetDim(3) - 1}
                            : IndexRange{sweeps.kb.s, sweeps.kb.e + (sweeps.ndim == 3)};
  const IndexRange jb = check_ghosts
                            ? IndexRange{0, px.GetDim(2) - 1}
                            : IndexRange{sweeps.jb.s, sweeps.jb.e + (sweeps.ndim >= 2)};
  const IndexRange ib = check_ghosts ? IndexRange{0, px.GetDim(1) - 1}
                                     : IndexRange{sweeps.ib.s, sweeps.ib.e + 1};
  int invalid = 0;
  par_reduce(
      loop_pattern_mdrange_tag, "Check fixed rezone vertices", DevExecSpace(), kb, jb, ib,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const int idx[] = {i, j, k};
        const IndexRange bounds[] = {sweeps.ib, sweeps.jb, sweeps.kb};
        bool fixed = false;
        for (int axis = 0; axis < sweeps.ndim; ++axis) {
          const int low = bounds[axis].s;
          const int high = bounds[axis].e + 1;
          fixed |= idx[axis] < low || idx[axis] > high ||
                   (idx[axis] == low && !sweeps.open[2 * axis]) ||
                   (idx[axis] == high && !sweeps.open[2 * axis + 1]);
        }
        if (!fixed) return;
        const auto a = old(k, j, i);
        const auto b = proposed(k, j, i);
        for (int d = 0; d < 3; ++d)
          if (a[d] != b[d]) ++count;
      },
      invalid);
  return invalid == 0;
}

bool OldVerticesAgree(const PhysicalCoordinatesView &old,
                      const PhysicalCoordinatesView &shared, const BlockSweeps &sweeps) {
  const auto &ib = sweeps.ib;
  const auto &jb = sweeps.jb;
  const auto &kb = sweeps.kb;
  const int kn = kb.e + (sweeps.ndim == 3);
  const int jn = jb.e + (sweeps.ndim >= 2);
  constexpr Real eps = 64 * std::numeric_limits<Real>::epsilon();
  int invalid = 0;
  par_reduce(
      loop_pattern_mdrange_tag, "Check coincident old rezone vertices", DevExecSpace(),
      kb.s, kn, jb.s, jn, ib.s, ib.e + 1,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const auto a = old(k, j, i);
        const auto b = shared(k, j, i);
        const Real block_scale = Norm(old(kn, jn, ib.e + 1) - old(kb.s, jb.s, ib.s));
        if (!(Norm(a - b) <= eps * Kokkos::fmax(block_scale, Norm(a)))) ++count;
      },
      invalid);
  return invalid == 0;
}

KOKKOS_INLINE_FUNCTION Kokkos::Array<Point, 4> PositiveFace(const CellVertices<3> &cell,
                                                            int axis, int side) {
  auto face = cell.Face(axis, side);
  if (side == 0) {
    // Use the same winding and starting vertex for both copies of a shared face.
    const auto vertex = face[1];
    face[1] = face[3];
    face[3] = vertex;
  }
  return face;
}

template <int Dim, bool Split>
bool MeasureEmbeddedMotion(const PhysicalCoordinatesView &old,
                           const PhysicalCoordinatesView &proposed,
                           const BlockSweeps &sweeps, const CornerIndex &mapping) {
  int invalid = 0;
  par_reduce(
      loop_pattern_mdrange_tag, "Measure embedded rezoned cells and swept faces",
      DevExecSpace(), sweeps.kb, sweeps.jb, sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const CornerIndex::Indices index{k, j, i};
        const auto parent = Split ? mapping.Parent(index) : index;
        const int inherited = old.InheritedCorner<Dim>(parent[0], parent[1], parent[2]);
        auto a = LoadCell<Dim>(old, parent[0], parent[1], parent[2]);
        auto b = LoadCell<Dim>(proposed, parent[0], parent[1], parent[2]);
        int corner = inherited;
        if constexpr (Split) {
          corner = mapping.ChildBits(index);
          a = CornerCell(a, corner, inherited);
          b = CornerCell(b, corner, inherited);
        }
        const auto result = SweepEmbeddedCell(a, b, corner);
        if (!result.valid) {
          ++count;
          return;
        }
        sweeps.old_volume(k, j, i) = result.before;
        sweeps.new_volume(k, j, i) = result.after;
        for (int axis = 0; axis < Dim; ++axis) {
          const bool at_lower = axis == 0 ? i == sweeps.ib.s : j == sweeps.jb.s;
          if (at_lower && sweeps.open[2 * axis])
            sweeps.positive_faces(axis, k, j - (axis == 1), i - (axis == 0)) =
                result.faces[2 * axis];
          sweeps.positive_faces(axis, k, j, i) = result.faces[2 * axis + 1];
        }
      },
      invalid);
  return invalid == 0;
}

template <bool Split = false>
bool MeasureMotion(const PhysicalCoordinatesView &old,
                   const PhysicalCoordinatesView &proposed, const BlockSweeps &sweeps,
                   const CornerIndex &mapping = {}) {
  if (sweeps.ndim == 1)
    return MeasureEmbeddedMotion<1, Split>(old, proposed, sweeps, mapping);
  if (sweeps.ndim == 2)
    return MeasureEmbeddedMotion<2, Split>(old, proposed, sweeps, mapping);
  int invalid = 0;
  par_reduce(
      loop_pattern_mdrange_tag, "Measure rezoned cells and swept faces", DevExecSpace(),
      sweeps.kb, sweeps.jb, sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        Kokkos::Array<int, 3> parent{k, j, i};
        int corner = 0;
        if constexpr (Split) {
          parent = mapping.Parent({k, j, i});
          corner = mapping.ChildBits({k, j, i});
        }
        const int inherited = old.InheritedCorner<3>(parent[0], parent[1], parent[2]);
        auto a = LoadCell<3>(old, parent[0], parent[1], parent[2]);
        auto b = LoadCell<3>(proposed, parent[0], parent[1], parent[2]);
        if constexpr (Split) {
          a = CornerCell(a, corner, inherited);
          b = CornerCell(b, corner, inherited);
        } else {
          corner = inherited;
        }
        const auto ca = corner < 0 ? FanCenters(a) : CornerFanCenters(a, corner);
        const auto cb = corner < 0 ? FanCenters(b) : CornerFanCenters(b, corner);
        const auto before = MeasureCell(a, ca.cell, ca.faces, old.handedness);
        const auto after = MeasureCell(b, cb.cell, cb.faces, old.handedness);
        if (!(before.measure > 0 && after.measure > 0 &&
              Kokkos::isfinite(before.measure) && Kokkos::isfinite(after.measure) &&
              before.min_signed_simplex_measure >= 0 &&
              after.min_signed_simplex_measure >= 0 &&
              PositiveCellPath(a, b, ca, cb, old.handedness))) {
          ++count;
          return;
        }
        sweeps.old_volume(k, j, i) = before.measure;
        sweeps.new_volume(k, j, i) = after.measure;
        for (int axis = 0; axis < 3; ++axis) {
          const int di = axis == 0;
          const int dj = axis == 1;
          const int dk = axis == 2;
          const bool at_lower =
              di * (i - sweeps.ib.s) + dj * (j - sweeps.jb.s) + dk * (k - sweeps.kb.s) ==
              0;
          if (at_lower && sweeps.open[2 * axis]) {
            const auto f0 = PositiveFace(a, axis, 0);
            const auto f1 = PositiveFace(b, axis, 0);
            sweeps.positive_faces(axis, k - dk, j - dj, i - di) =
                SweepFace(f0, f1, corner >= 0 ? ca.faces[2 * axis] : Mean(f0),
                          corner >= 0 ? cb.faces[2 * axis] : Mean(f1), old.handedness);
          }
          const auto f0 = PositiveFace(a, axis, 1);
          const auto f1 = PositiveFace(b, axis, 1);
          sweeps.positive_faces(axis, k, j, i) =
              SweepFace(f0, f1, corner >= 0 ? ca.faces[2 * axis + 1] : Mean(f0),
                        corner >= 0 ? cb.faces[2 * axis + 1] : Mean(f1), old.handedness);
        }
      },
      invalid);
  return invalid == 0;
}

bool ValidateTransfers(const BlockSweeps &sweeps, const Array &density,
                       ParArray3DRaw<Real> &new_mass) {
  const bool have_density = density.IsAllocated();
  if (have_density) {
    new_mass =
        ParArray3DRaw<Real>("remapped mass", sweeps.old_volume.GetDim(3),
                            sweeps.old_volume.GetDim(2), sweeps.old_volume.GetDim(1));
  }
  int invalid = 0;
  constexpr Real tolerance = 128 * std::numeric_limits<Real>::epsilon();
  par_reduce(
      loop_pattern_mdrange_tag, "Validate remap transfers", DevExecSpace(), sweeps.kb,
      sweeps.jb, sweeps.ib,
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
  return invalid == 0;
}

template <bool DonorsPerVolume = false>
Array StageField(const Array &values, const Array &original, RemapKind mode,
                 const BlockSweeps &sweeps, const Array &density,
                 const ParArray3DRaw<Real> &new_mass) {
  const int n6 = values.GetDim(6), n5 = values.GetDim(5), n4 = values.GetDim(4);
  const Array result = Clone(original, "rezoned field");
  par_for(
      "Rezone cell-centered field", sweeps.kb, sweeps.jb, sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const Real volume = sweeps.new_volume(k, j, i);
        if (mode == RemapKind::density) {
          result(k, j, i) = new_mass(k, j, i) / volume;
          return;
        }
        const Real retained_volume = sweeps.old_volume(k, j, i) - sweeps.Outflow(k, j, i);
        for (int l = 0; l < n6; ++l) {
          for (int m = 0; m < n5; ++m) {
            for (int n = 0; n < n4; ++n) {
              auto sample = [&](int sk, int sj, int si) {
                const Real value = values(l, m, n, sk, sj, si);
                if constexpr (!DonorsPerVolume) {
                  if (mode == RemapKind::integral)
                    return value / sweeps.old_volume(sk, sj, si);
                  if (mode == RemapKind::mass_average) return value * density(sk, sj, si);
                }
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
  return result;
}

struct BlockRezone {
  PhysicalCoordinatesView old;
  PhysicalCoordinatesView proposed;
  BlockSweeps sweeps;
  std::vector<RemapField> fields;
  Array density;
  ParArray3DRaw<Real> mass;
  std::vector<Array> staged;
};

Array CellDonorDensity(const BlockRezone &block, const Array &field, RemapKind mode) {
  auto donors = Clone(field, "rezone cell donors");
  if (mode == RemapKind::integral || mode == RemapKind::mass_average) {
    const auto &sweeps = block.sweeps;
    const auto density = block.density;
    const auto volume = sweeps.old_volume;
    const int n6 = field.GetDim(6), n5 = field.GetDim(5), n4 = field.GetDim(4);
    par_for(
        "Convert cell donors to integrals per volume", sweeps.kb, sweeps.jb, sweeps.ib,
        KOKKOS_LAMBDA(int k, int j, int i) {
          const Real factor =
              mode == RemapKind::integral ? 1 / volume(k, j, i) : density(k, j, i);
          for (int l = 0; l < n6; ++l)
            for (int m = 0; m < n5; ++m)
              for (int n = 0; n < n4; ++n)
                donors(l, m, n, k, j, i) *= factor;
        });
  }
  return donors;
}

struct CornerRezone {
  CornerIndex map;
  BlockSweeps sweeps;
  Array saved_mass, density;
  ParArray3DRaw<Real> new_mass;
  Array cell_weights, node_weights;
};

std::array<IndexRange, 3> BaseElements(const BlockSweeps &base, bool nodal) {
  return {IndexRange{base.kb.s, base.kb.e + (nodal && base.ndim == 3)},
          IndexRange{base.jb.s, base.jb.e + (nodal && base.ndim >= 2)},
          IndexRange{base.ib.s, base.ib.e + nodal}};
}

void PrepareCornerDensity(CornerRezone &corners, const BlockRezone &base) {
  const auto density = base.density;
  if (!density.IsAllocated()) return;
  const auto map = corners.map;
  const auto saved = corners.saved_mass;
  const bool has_saved = saved.IsAllocated();
  const auto volume = corners.sweeps.old_volume;
  corners.density = Array("rezone corner density", volume.GetDim(3), volume.GetDim(2),
                          volume.GetDim(1));
  const auto result = corners.density;
  par_for(
      "Distribute mass to rezone corners", base.sweeps.kb, base.sweeps.jb, base.sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const CornerIndex::Indices cell{k, j, i};
        const Real rho = density(k, j, i);
        const Real saved_total =
            has_saved ? map.Sum(cell, false,
                                [&](int fk, int fj, int fi) { return saved(fk, fj, fi); })
                      : 0;
        if (saved_total > 0) {
          // Reconcile changes to the primal density since the last rezone while
          // preserving the distribution of mass among the cell's corners.
          const Real base_volume = map.Sum(
              cell, false, [&](int fk, int fj, int fi) { return volume(fk, fj, fi); });
          const Real base_mass = rho * base_volume;
          map.ForEachCorner(cell, false, [&](int fk, int fj, int fi) {
            result(fk, fj, fi) =
                base_mass * (saved(fk, fj, fi) / saved_total) / volume(fk, fj, fi);
          });
        } else {
          map.ForEachCorner(cell, false,
                            [&](int fk, int fj, int fi) { result(fk, fj, fi) = rho; });
        }
      });
}

void GatherWeights(const BlockRezone &base, CornerRezone &corners) {
  const auto map = corners.map;
  const auto old_volume = corners.sweeps.old_volume;
  const auto new_volume = corners.sweeps.new_volume;
  const auto mass = corners.new_mass;
  const bool have_mass = mass.is_allocated();
  const auto &nodes = base.old.nodes;
  const auto &cells = base.sweeps.old_volume;
  corners.cell_weights =
      Array("rezone cell weights", 3, cells.GetDim(3), cells.GetDim(2), cells.GetDim(1));
  corners.node_weights =
      Array("rezone nodal weights", 3, nodes.GetDim(3), nodes.GetDim(2), nodes.GetDim(1));
  for (bool nodal : {false, true}) {
    const auto weights = nodal ? corners.node_weights : corners.cell_weights;
    const auto [kb, jb, ib] = BaseElements(base.sweeps, nodal);
    par_for(
        "Gather rezone corner weights", kb, jb, ib, KOKKOS_LAMBDA(int k, int j, int i) {
          Real v0 = 0, v1 = 0, m1 = 0;
          map.ForEachCorner({k, j, i}, nodal, [&](int fk, int fj, int fi) {
            v0 += old_volume(fk, fj, fi);
            v1 += new_volume(fk, fj, fi);
            if (have_mass) m1 += mass(fk, fj, fi);
          });
          weights(0, k, j, i) = v0;
          weights(1, k, j, i) = v1;
          weights(2, k, j, i) = m1;
        });
  }
}

Array ExpandCornerDonors(const CornerRezone &corners, const Array &values, RemapKind mode,
                         bool nodal) {
  const int n6 = values.GetDim(6), n5 = values.GetDim(5), n4 = values.GetDim(4);
  const auto map = corners.map;
  const auto sweeps = corners.sweeps;
  const auto &volume = sweeps.old_volume;
  const auto weights = nodal ? corners.node_weights : corners.cell_weights;
  const auto density = corners.density;
  const Array donors("rezone corner donors", n6, n5, n4, volume.GetDim(3),
                     volume.GetDim(2), volume.GetDim(1));
  par_for(
      "Expand old values to rezone corners", sweeps.kb, sweeps.jb, sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const auto p = nodal ? map.Node({k, j, i}) : map.Parent({k, j, i});
        Real factor = 1;
        if (mode == RemapKind::integral) factor = 1 / weights(0, p[0], p[1], p[2]);
        if (mode == RemapKind::mass_average) factor = density(k, j, i);
        for (int l = 0; l < n6; ++l)
          for (int m = 0; m < n5; ++m)
            for (int n = 0; n < n4; ++n)
              donors(l, m, n, k, j, i) =
                  factor == 0 ? 0 : values(l, m, n, p[0], p[1], p[2]) * factor;
      });
  return donors;
}

Array AdvectCornerIntegrals(const CornerRezone &corners, const Array &donors) {
  const int n6 = donors.GetDim(6), n5 = donors.GetDim(5), n4 = donors.GetDim(4);
  const Array integrals("rezone corner integrals", n6, n5, n4, donors.GetDim(3),
                        donors.GetDim(2), donors.GetDim(1));
  const auto sweeps = corners.sweeps;
  par_for(
      "Remap corner integrals", sweeps.kb, sweeps.jb, sweeps.ib,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const Real retained = sweeps.old_volume(k, j, i) - sweeps.Outflow(k, j, i);
        for (int l = 0; l < n6; ++l) {
          for (int m = 0; m < n5; ++m) {
            for (int n = 0; n < n4; ++n) {
              auto sample = [&](int fk, int fj, int fi) {
                return donors(l, m, n, fk, fj, fi);
              };
              integrals(l, m, n, k, j, i) =
                  retained * sample(k, j, i) + sweeps.Inflow(k, j, i, sample);
            }
          }
        }
      });
  return integrals;
}

Array GatherCornerField(const BlockRezone &base, const CornerRezone &corners,
                        const Array &integrals, const RemapField &field, bool nodal) {
  const auto &[var, mode] = field;
  const auto result = Clone(var->data, "rezoned corner field");
  const auto map = corners.map;
  const int n6 = result.GetDim(6), n5 = result.GetDim(5), n4 = result.GetDim(4);
  const auto cell_weights = corners.cell_weights;
  const bool density = mode == RemapKind::density;
  const auto [kb, jb, ib] = BaseElements(base.sweeps, nodal);
  par_for(
      "Gather remapped corners", kb, jb, ib, KOKKOS_LAMBDA(int k, int j, int i) {
        if (density) {
          result(k, j, i) = cell_weights(2, k, j, i);
          return;
        }
        for (int l = 0; l < n6; ++l)
          for (int m = 0; m < n5; ++m)
            for (int n = 0; n < n4; ++n)
              result(l, m, n, k, j, i) =
                  map.Sum({k, j, i}, nodal, [&](int fk, int fj, int fi) {
                    return integrals(l, m, n, fk, fj, fi);
                  });
      });
  return result;
}

void NormalizeGatheredField(const BlockRezone &base, const CornerRezone &corners,
                            const Array &values, RemapKind mode, bool nodal) {
  if (mode == RemapKind::integral) return;
  const int n6 = values.GetDim(6), n5 = values.GetDim(5), n4 = values.GetDim(4);
  const auto weights = nodal ? corners.node_weights : corners.cell_weights;
  const int component = mode == RemapKind::mass_average ? 2 : 1;
  const auto [kb, jb, ib] = BaseElements(base.sweeps, nodal);
  par_for(
      "Normalize remapped corner measures", kb, jb, ib,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const Real weight = weights(component, k, j, i);
        for (int l = 0; l < n6; ++l)
          for (int m = 0; m < n5; ++m)
            for (int n = 0; n < n4; ++n)
              values(l, m, n, k, j, i) =
                  weight > 0 ? values(l, m, n, k, j, i) / weight : 0;
      });
}

bool StageCornerRemap(const Mesh &mesh, detail::RezoneExchange &exchange,
                      std::vector<BlockRezone> &blocks,
                      const std::vector<Array> &old_halo) {
  std::vector<CornerRezone> corners;
  std::vector<Array> density;
  std::vector<detail::SweepArray> sweeps;
  bool accepted = true;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const auto &block = *mesh.block_list[b];
    auto &base = blocks[b];
    const auto &fine = block.GetCellBounds(CellLevel::fine);
    auto &corner = corners.emplace_back(
        CornerRezone{CornerIndex(block.cellbounds, fine),
                     AllocateSweeps(fine, exchange.Faces(b), mesh.ndim)});
    const auto &data = block.meshblock_data.Get();
    if (data->HasVariable(rezone_corner_mass_field))
      corner.saved_mass = data->GetVarPtr(rezone_corner_mass_field)->data;
    const auto old = WithPositions(base.old, old_halo[b]);
    accepted &= MeasureMotion<true>(old, base.proposed, corner.sweeps, corner.map);
  }
  if (!exchange.AllRanksAccept(accepted)) return false;

  for (std::size_t b = 0; b < blocks.size(); ++b) {
    PrepareCornerDensity(corners[b], blocks[b]);
    density.push_back(corners[b].density);
    sweeps.push_back(corners[b].sweeps.positive_faces);
  }
  if (mesh.multilevel) exchange.ShareSweptFaces(sweeps, CellLevel::fine);
  if (!density.empty() && density.front().IsAllocated())
    exchange.ExchangeSweptDonors(density, sweeps, CellLevel::fine);

  for (auto &corner : corners)
    accepted &= ValidateTransfers(corner.sweeps, corner.density, corner.new_mass);
  if (!exchange.AllRanksAccept(accepted)) return false;

  std::vector<Array> nodal_weights;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    GatherWeights(blocks[b], corners[b]);
    nodal_weights.push_back(corners[b].node_weights);
  }
  exchange.SumSharedNodes(nodal_weights);

  const std::size_t count = blocks.empty() ? 0 : blocks.front().fields.size();
  for (std::size_t f = 0; f < count; ++f) {
    const auto mode = blocks.front().fields[f].second;
    const bool nodal = blocks.front().fields[f].first->IsSet(Metadata::Node);
    std::vector<Array> old_nodal;
    if (nodal) {
      for (const auto &base : blocks)
        old_nodal.push_back(Clone(base.fields[f].first->data, "old nodal rezone values"));
      exchange.Exchange(old_nodal, TopologicalElement::NN);
    }
    std::vector<Array> donors;
    if (mode != RemapKind::density) {
      for (std::size_t b = 0; b < blocks.size(); ++b) {
        const auto &values = nodal ? old_nodal[b] : blocks[b].fields[f].first->data;
        donors.push_back(ExpandCornerDonors(corners[b], values, mode, nodal));
      }
      exchange.ExchangeSweptDonors(donors, sweeps, CellLevel::fine);
    }
    std::vector<Array> staged;
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      const auto integrals = mode == RemapKind::density
                                 ? Array{}
                                 : AdvectCornerIntegrals(corners[b], donors[b]);
      staged.push_back(GatherCornerField(blocks[b], corners[b], integrals,
                                         blocks[b].fields[f], nodal));
    }
    if (nodal) exchange.SumSharedNodes(staged);
    for (std::size_t b = 0; b < blocks.size(); ++b)
      NormalizeGatheredField(blocks[b], corners[b], staged[b], mode, nodal);
    if (nodal) exchange.Exchange(staged, TopologicalElement::NN);
    for (std::size_t b = 0; b < blocks.size(); ++b)
      blocks[b].staged.push_back(staged[b]);
  }

  // A subsequent move must see the same dual masses just used to normalize nodal
  // averages. Save the transported corner masses with the cell density and px.
  for (const auto &corner : corners) {
    if (!corner.saved_mass.IsAllocated() || !corner.new_mass.is_allocated()) continue;
    const auto saved = corner.saved_mass;
    const auto mass = corner.new_mass;
    par_for(
        "Save rezoned corner masses", corner.sweeps.kb, corner.sweeps.jb,
        corner.sweeps.ib,
        KOKKOS_LAMBDA(int k, int j, int i) { saved(k, j, i) = mass(k, j, i); });
  }
  return true;
}

void Commit(BlockRezone &block) {
  for (std::size_t n = 0; n < block.fields.size(); ++n)
    block.fields[n].first->data.DeepCopy(block.staged[n]);
  block.old.nodes.DeepCopy(block.proposed.nodes);
}

} // namespace

bool RezoneBlockInterior(MeshBlockData<Real> &state, const Array &proposed_nodes) {
  auto &block = *state.GetBlockPointer();
  const auto old = GetPhysicalCoordinates(block);
  PARTHENON_REQUIRE_THROWS(IndependentLayout(old.nodes, proposed_nodes),
                           "Proposed vertices require independent storage matching px");
  BlockRezone rezone{old, WithPositions(old, proposed_nodes),
                     AllocateSweeps(block.cellbounds, {}, block.pmy_mesh->ndim)};
  rezone.fields = GetRemapFields(state, rezone.density, false);
  if (!FixedVerticesValid(rezone.old, rezone.proposed, rezone.sweeps) ||
      !MeasureMotion(rezone.old, rezone.proposed, rezone.sweeps) ||
      !ValidateTransfers(rezone.sweeps, rezone.density, rezone.mass))
    return false;
  for (const auto &[field, mode] : rezone.fields)
    rezone.staged.push_back(StageField(field->data, field->data, mode, rezone.sweeps,
                                       rezone.density, rezone.mass));
  Commit(rezone);
  return true;
}

bool RezoneMesh(Mesh &mesh, const std::vector<Array> &proposed_nodes,
                const std::string &stage) {
  PARTHENON_REQUIRE_THROWS(Globals::nghost >= 1 && mesh.packages.AllPackages().count(
                                                       physical_coordinates_package) != 0,
                           "Mesh rezoning requires px and ghost cells");
  detail::RezoneExchange exchange(mesh);
  if (!exchange.AllRanksAccept(proposed_nodes.size() == mesh.block_list.size()))
    return false;

  std::vector<BlockRezone> blocks;
  std::vector<Array> old_halo, new_halo;
  std::vector<std::string> remap_labels;
  bool remap_nodes = false;
  for (const auto &[id, md] : mesh.resolved_packages->AllFields()) {
    if (RemapPolicyCount(md) > 0 && !IsAMRCornerStorage(id.label(), md)) {
      remap_labels.push_back(id.label());
      remap_nodes |= md.IsSet(Metadata::Node);
    }
  }
  std::sort(remap_labels.begin(), remap_labels.end());
  bool accepted = true;
  std::exception_ptr invalid_schema;
  for (int b = 0; b < mesh.block_list.size(); ++b) {
    auto &block = *mesh.block_list[b];
    const auto old = GetPhysicalCoordinates(block);
    if (!IndependentLayout(old.nodes, proposed_nodes[b]) ||
        block.meshblock_data.Stages().count(stage) == 0) {
      accepted = false;
      continue;
    }
    old_halo.push_back(Clone(old.nodes, "old rezone vertices"));
    new_halo.push_back(Clone(proposed_nodes[b], "proposed rezone vertices"));
    auto &rezone = blocks.emplace_back(
        BlockRezone{old, WithPositions(old, new_halo.back()),
                    AllocateSweeps(block.cellbounds, exchange.Faces(b), mesh.ndim)});
    try {
      rezone.fields =
          GetRemapFields(*block.meshblock_data.Get(stage), rezone.density, true);
      PARTHENON_REQUIRE_THROWS(
          std::equal(rezone.fields.begin(), rezone.fields.end(), remap_labels.begin(),
                     remap_labels.end(),
                     [](const auto &field, const auto &label) {
                       return field.first->label() == label;
                     }),
          "Mesh rezoning requires all registered remap fields in the selected stage");
    } catch (...) {
      invalid_schema = std::current_exception();
    }
    accepted &= FixedVerticesValid(rezone.old, rezone.proposed, rezone.sweeps);
  }
  if (!exchange.AllRanksAccept(!invalid_schema)) {
    if (invalid_schema) std::rethrow_exception(invalid_schema);
    PARTHENON_THROW("Invalid mesh rezoning fields on another rank");
  }
  if (!exchange.AllRanksAccept(accepted)) return false;

  if (mesh.multilevel && !exchange.ValidAMRInterfaces(old_halo)) return false;

  exchange.Exchange(old_halo, TopologicalElement::NN);
  exchange.Exchange(new_halo, TopologicalElement::NN);
  if (mesh.multilevel) {
    if (!exchange.AlignMovingAMRInterfaces(new_halo, old_halo)) return false;
    exchange.Exchange(new_halo, TopologicalElement::NN);
    for (const auto &block : blocks)
      accepted &= FixedVerticesValid(block.old, block.proposed, block.sweeps, false);
  }
  std::vector<detail::SweepArray> sweeps;
  for (int b = 0; b < blocks.size(); ++b) {
    auto &block = blocks[b];
    const auto shared_old = WithPositions(block.old, old_halo[b]);
    accepted &= OldVerticesAgree(block.old, shared_old, block.sweeps);
    if (!remap_nodes) accepted &= MeasureMotion(shared_old, block.proposed, block.sweeps);
    sweeps.push_back(block.sweeps.positive_faces);
  }
  if (!exchange.AllRanksAccept(accepted)) return false;

  if (remap_nodes) {
    if (!StageCornerRemap(mesh, exchange, blocks, old_halo)) return false;
    for (auto &block : blocks)
      Commit(block);
    mesh.CommunicatePhysicalCoordinates();
    return true;
  }

  if (mesh.multilevel) exchange.ShareSweptFaces(sweeps, CellLevel::same);
  const auto field_count = remap_labels.size();
  std::vector<std::vector<Array>> donors(field_count);
  for (std::size_t f = 0; f < field_count; ++f) {
    for (auto &block : blocks) {
      const auto &[var, mode] = block.fields[f];
      auto &copy = donors[f].emplace_back(CellDonorDensity(block, var->data, mode));
      if (mode == RemapKind::density) block.density = copy;
    }
    exchange.ExchangeSweptDonors(donors[f], sweeps, CellLevel::same);
  }

  for (auto &block : blocks)
    accepted &= ValidateTransfers(block.sweeps, block.density, block.mass);
  if (!exchange.AllRanksAccept(accepted)) return false;

  for (int b = 0; b < blocks.size(); ++b) {
    auto &block = blocks[b];
    for (std::size_t f = 0; f < field_count; ++f)
      block.staged.push_back(StageField<true>(donors[f][b], block.fields[f].first->data,
                                              block.fields[f].second, block.sweeps,
                                              block.density, block.mass));
  }
  for (auto &block : blocks)
    Commit(block);
  mesh.CommunicatePhysicalCoordinates();
  return true;
}

} // namespace parthenon::geometry

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
