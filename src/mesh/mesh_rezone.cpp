//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
#include "mesh/mesh_rezone.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES

#include <algorithm>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#include "coordinates/swept_geometry.hpp"
#include "interface/meshblock_data.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_rezone_exchange.hpp"
#include "utils/error_checking.hpp"

namespace parthenon::geometry {
namespace {

using Array = ParArrayND<Real, VariableState>;
using detail::OpenFaces;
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
  Array old_volume;
  ParArray3DRaw<Real> new_volume;
  // Entry (axis, k, j, i) is the upper face of (k, j, i), oriented along +axis.
  ParArray4DRaw<FaceSweep> positive_faces;
  IndexRange ib, jb, kb;
  OpenFaces open;

  BoxPolicy Cells() const { return {{kb.s, jb.s, ib.s}, {kb.e + 1, jb.e + 1, ib.e + 1}}; }

  template <typename Visit>
  KOKKOS_INLINE_FUNCTION void ForEachSweep(int k, int j, int i,
                                           const Visit &visit) const {
    for (int axis = 0; axis < 3; ++axis) {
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

std::vector<RemapField> GetRemapFields(const MeshBlockData<Real> &state, Array &density) {
  std::vector<RemapField> fields;
  bool uses_mass = false;
  for (const auto &var : state.GetVariableVector()) {
    const auto &md = std::as_const(*var).metadata();
    const int policies = RemapPolicyCount(md);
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

BlockSweeps AllocateSweeps(const MeshBlock &block, const OpenFaces &open) {
  const auto &bounds = block.cellbounds;
  const auto ni = bounds.ncellsi(IndexDomain::entire);
  const auto nj = bounds.ncellsj(IndexDomain::entire);
  const auto nk = bounds.ncellsk(IndexDomain::entire);
  return {Array("old cell volume", nk, nj, ni),
          ParArray3DRaw<Real>("new cell volume", nk, nj, ni),
          ParArray4DRaw<FaceSweep>("upper face sweep", 3, nk, nj, ni),
          bounds.GetBoundsI(IndexDomain::interior),
          bounds.GetBoundsJ(IndexDomain::interior),
          bounds.GetBoundsK(IndexDomain::interior),
          open};
}

bool FixedVerticesValid(const PhysicalCoordinatesView &old,
                        const PhysicalCoordinatesView &proposed,
                        const BlockSweeps &sweeps) {
  const auto &px = proposed.nodes;
  const auto nodes = BoxPolicy({0, 0, 0}, {px.GetDim(3), px.GetDim(2), px.GetDim(1)});
  int invalid = 0;
  Kokkos::parallel_reduce(
      "Check fixed rezone vertices", nodes,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const int idx[] = {i, j, k};
        const IndexRange bounds[] = {sweeps.ib, sweeps.jb, sweeps.kb};
        bool fixed = false;
        for (int axis = 0; axis < 3; ++axis) {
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
  const auto vertices = BoxPolicy({kb.s, jb.s, ib.s}, {kb.e + 2, jb.e + 2, ib.e + 2});
  constexpr Real eps = 64 * std::numeric_limits<Real>::epsilon();
  int invalid = 0;
  Kokkos::parallel_reduce(
      "Check coincident old rezone vertices", vertices,
      KOKKOS_LAMBDA(int k, int j, int i, int &count) {
        const auto a = old(k, j, i);
        const auto b = shared(k, j, i);
        const Real block_scale =
            Norm(old(kb.e + 1, jb.e + 1, ib.e + 1) - old(kb.s, jb.s, ib.s));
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

bool MeasureMotion(const PhysicalCoordinatesView &old,
                   const PhysicalCoordinatesView &proposed, const BlockSweeps &sweeps) {
  int invalid = 0;
  Kokkos::parallel_reduce(
      "Measure rezoned cells and swept faces", sweeps.Cells(),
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
                SweepFace(f0, f1, Mean(f0), Mean(f1), old.handedness);
          }
          const auto f0 = PositiveFace(a, axis, 1);
          const auto f1 = PositiveFace(b, axis, 1);
          sweeps.positive_faces(axis, k, j, i) =
              SweepFace(f0, f1, Mean(f0), Mean(f1), old.handedness);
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
  Kokkos::parallel_reduce(
      "Validate remap transfers", sweeps.Cells(),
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

Array StageField(const Array &values, const Array &original, RemapKind mode,
                 const BlockSweeps &sweeps, const Array &density,
                 const ParArray3DRaw<Real> &new_mass) {
  const int n6 = values.GetDim(6), n5 = values.GetDim(5), n4 = values.GetDim(4);
  const Array result = Clone(original, "rezoned field");
  Kokkos::parallel_for(
      "Rezone cell-centered field", sweeps.Cells(), KOKKOS_LAMBDA(int k, int j, int i) {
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

void Commit(BlockRezone &block) {
  for (std::size_t n = 0; n < block.fields.size(); ++n)
    block.fields[n].first->data.DeepCopy(block.staged[n]);
  block.old.nodes.DeepCopy(block.proposed.nodes);
}

} // namespace

bool RezoneBlockInterior(MeshBlockData<Real> &state, const Array &proposed_nodes) {
  auto &block = *state.GetBlockPointer();
  PARTHENON_REQUIRE_THROWS(block.pmy_mesh->ndim == 3,
                           "Interior rezoning requires 3D cells");
  const auto old = GetPhysicalCoordinates(block);
  PARTHENON_REQUIRE_THROWS(IndependentLayout(old.nodes, proposed_nodes),
                           "Proposed vertices require independent storage matching px");
  BlockRezone rezone{old, {proposed_nodes, old.handedness}, AllocateSweeps(block, {})};
  rezone.fields = GetRemapFields(state, rezone.density);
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
  PARTHENON_REQUIRE_THROWS(
      mesh.ndim == 3 && !mesh.multilevel && Globals::nghost >= 1 &&
          mesh.packages.AllPackages().count(physical_coordinates_package) != 0,
      "Mesh rezoning requires px on a single 3D level with ghost cells");
  detail::RezoneExchange exchange(mesh);
  if (!exchange.AllRanksAccept(proposed_nodes.size() == mesh.block_list.size()))
    return false;

  std::vector<BlockRezone> blocks;
  std::vector<Array> old_halo, new_halo;
  std::vector<std::string> remap_labels;
  for (const auto &[id, md] : mesh.resolved_packages->AllFields()) {
    if (RemapPolicyCount(md) > 0) remap_labels.push_back(id.label());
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
    auto &rezone =
        blocks.emplace_back(BlockRezone{old,
                                        {new_halo.back(), old.handedness},
                                        AllocateSweeps(block, exchange.Faces(b))});
    try {
      rezone.fields = GetRemapFields(*block.meshblock_data.Get(stage), rezone.density);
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

  exchange.Exchange(old_halo, TopologicalElement::NN);
  exchange.Exchange(new_halo, TopologicalElement::NN);
  std::vector<Array> volumes;
  for (int b = 0; b < blocks.size(); ++b) {
    auto &block = blocks[b];
    const PhysicalCoordinatesView shared_old{old_halo[b], block.old.handedness};
    accepted &= OldVerticesAgree(block.old, shared_old, block.sweeps);
    accepted &= MeasureMotion(shared_old, block.proposed, block.sweeps);
    volumes.push_back(block.sweeps.old_volume);
  }
  if (!exchange.AllRanksAccept(accepted)) return false;

  exchange.Exchange(volumes, TopologicalElement::CC);
  const auto field_count = remap_labels.size();
  std::vector<std::vector<Array>> donors(field_count);
  for (std::size_t f = 0; f < field_count; ++f) {
    for (auto &block : blocks) {
      const auto &[var, mode] = block.fields[f];
      auto &copy = donors[f].emplace_back(Clone(var->data, "rezone donors"));
      if (mode == RemapKind::density) block.density = copy;
    }
    exchange.Exchange(donors[f], TopologicalElement::CC);
  }

  for (auto &block : blocks)
    accepted &= ValidateTransfers(block.sweeps, block.density, block.mass);
  if (!exchange.AllRanksAccept(accepted)) return false;

  for (int b = 0; b < blocks.size(); ++b) {
    auto &block = blocks[b];
    for (std::size_t f = 0; f < field_count; ++f)
      block.staged.push_back(StageField(donors[f][b], block.fields[f].first->data,
                                        block.fields[f].second, block.sweeps,
                                        block.density, block.mass));
  }
  for (auto &block : blocks)
    Commit(block);
  return true;
}

} // namespace parthenon::geometry

#endif // PARTHENON_ENABLE_PHYSICAL_COORDINATES
