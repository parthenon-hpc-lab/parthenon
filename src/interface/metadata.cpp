//========================================================================================
// (C) (or copyright) 2020-2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

// This file was made in part with generative AI.

#include "interface/metadata.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mesh/meshblock.hpp"
#include "parthenon_arrays.hpp"
#include "utils/error_checking.hpp"

using parthenon::Metadata;
using parthenon::MetadataFlag;

namespace parthenon {

// Must declare the flag values for ODR-uses
#define PARTHENON_INTERNAL_FOR_FLAG(name) constexpr MetadataFlag Metadata::name;

PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG
#undef PARTHENON_INTERNAL_FOR_FLAG

int Metadata::num_flags = static_cast<int>(internal::MetadataInternal::Max);

namespace internal {

class UserMetadataState {
 public:
  UserMetadataState() {
#define PARTHENON_INTERNAL_FOR_FLAG(name)                                                \
  flag_name_map_.push_back(#name);                                                       \
  flag_names_.insert(#name);

    PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG

#undef PARTHENON_INTERNAL_FOR_FLAG
  }

  MetadataFlag AllocateNewFlag(const std::string &name) {
    if (flag_names_.find(name) != flag_names_.end()) {
      std::stringstream ss;
      ss << "MetadataFlag with name '" << name << "' already exists.";
      throw std::runtime_error(ss.str());
    }

    auto const flag = flag_name_map_.size();
    flag_names_.insert(name);
    flag_name_map_.push_back(name);

    auto flag_obj = MetadataFlag(static_cast<int>(flag));
    names_to_flags_.emplace(name, flag_obj);

    return flag_obj;
  }

  std::string const &FlagName(MetadataFlag flag) { return flag_name_map_.at(flag.flag_); }

  const auto &AllFlags() { return flag_name_map_; }
  const auto &NamesToFlags() { return names_to_flags_; }

 private:
  std::unordered_map<std::string, MetadataFlag> names_to_flags_;
  std::vector<std::string> flag_name_map_;
  std::unordered_set<std::string> flag_names_;
};

} // namespace internal
} // namespace parthenon

parthenon::internal::UserMetadataState metadata_state;

MetadataFlag Metadata::AddUserFlag(const std::string &name) {
  num_flags++;
  return metadata_state.AllocateNewFlag(name);
}

std::string const &MetadataFlag::Name() const { return metadata_state.FlagName(*this); }

bool Metadata::FlagNameExists(const std::string &flagname) {
  return (metadata_state.NamesToFlags().count(flagname) > 0);
}
MetadataFlag Metadata::GetUserFlag(const std::string &flagname) {
  return (metadata_state.NamesToFlags().at(flagname));
}

namespace parthenon {
Metadata::Metadata(const std::vector<MetadataFlag> &bits,
                   const std::vector<MetadataFlag> &flux_bits,
                   const std::vector<int> &shape,
                   const std::vector<std::string> &component_labels,
                   const std::string &associated,
                   const refinement::RefinementFunctions_t ref_funcs_,
                   const refinement::RefinementFunctions_t flux_ref_funcs_)
    : shape_(shape), component_labels_(component_labels), associated_(associated) {
  // set flags
  for (const auto f : bits) {
    DoBit(f, true);
  }

  // set defaults
  if (CountSet({None, Node, Edge, Face, Cell}) == 0) {
    DoBit(None, true);
  }
  if (CountSet({Private, Provides, Requires, Overridable}) == 0) {
    DoBit(Provides, true);
  }
  if (CountSet({Boolean, Integer, Real}) == 0) {
    DoBit(Real, true);
  }
  if (CountSet({Independent, Derived}) == 0) {
    DoBit(Derived, true);
  }
  // If variable is refined, set a default prolongation/restriction op
  // TODO(JMM): This is dangerous. See Issue #844.
  if (HasRefinementOps()) {
    refinement_funcs_ = ref_funcs_;
  }

  // check if all flag constraints are satisfied, throw if not
  IsValid(true);

  // check shape is valid
  // TODO(JL) Should we be extra pedantic and check that shape matches Vector/Tensor
  // flags?
  if (IsMeshTied()) {
    PARTHENON_REQUIRE_THROWS(
        shape_.size() <= 3,
        "Variables tied to mesh entities can only have a shape of rank <= 3");

    int num_comp = 1;
    for (auto s : shape) {
      num_comp *= s;
    }

    PARTHENON_REQUIRE_THROWS(component_labels.size() == 0 ||
                                 component_labels.size() ==
                                     static_cast<std::size_t>(num_comp),
                             "Must provide either 0 component labels or the same "
                             "number as the number of components");
  }

  // Set the allocation and deallocation thresholds
  // TODO(JMM): This is dangerous. See Issue #844.
  if (IsSet(Sparse)) {
    allocation_threshold_ = Globals::sparse_config.allocation_threshold;
    deallocation_threshold_ = Globals::sparse_config.deallocation_threshold;
    default_value_ = 0.0;
  } else {
    // Not sparse, so set to zero so we are guaranteed never to deallocate
    allocation_threshold_ = 0.0;
    deallocation_threshold_ = 0.0;
    default_value_ = 0.0;
  }

  // Now create the flux metadata if required
  if (IsSet(WithFluxes)) {
    std::set<MetadataFlag> flux_flags;
    for (const auto f : flux_bits)
      flux_flags.insert(f);

    // Set some standard defaults for the flux metadata if no
    // flags were provided
    if (flux_flags.size() == 0) {
      flux_flags.insert(OneCopy);
      if (IsSet(Fine)) flux_flags.insert(Fine);
      if (IsSet(Cell)) flux_flags.insert(CellMemAligned);
      if (IsSet(Sparse)) flux_flags.insert(Sparse);
    }

    // These flags are automatically propagated for fluxes
    flux_flags.insert(Flux);
    if (IsSet(Cell)) {
      flux_flags.insert(Face);
    } else if (IsSet(Face)) {
      flux_flags.insert(Edge);
    } else if (IsSet(Edge)) {
      flux_flags.insert(Node);
    }

    if (IsSet(Tensor)) flux_flags.insert(Tensor);
    if (IsSet(Vector)) flux_flags.insert(Vector);

    std::vector<MetadataFlag> flux_flags_vec(flux_flags.begin(), flux_flags.end());
    flux_metadata = std::make_shared<Metadata>(flux_flags_vec, shape, component_labels,
                                               std::string(), flux_ref_funcs_);
    // A flux has a different physical dimension than its parent field. Only a
    // downstream code knows the conventions used to compute its stored values.
    flux_metadata->units_ = {UnitSpec::Ignore()};
  }
}

Metadata Metadata::WithUnits(std::vector<UnitSpec> units) const {
  Metadata result = *this;
  result.units_ = std::move(units);
  return result;
}

Metadata Metadata::WithOutputComponents(std::vector<OutputComponent> components) const {
  Metadata result = *this;
  result.output_components_ = std::move(components);
  return result;
}

int Metadata::OutputComponentCount() const {
  // Variables not tied to the mesh use the first three dimensions as array
  // extents. Only the remaining dimensions are flattened into output components.
  const auto begin = IsMeshTied() || IsSet(Particle)
                         ? shape_.begin()
                         : shape_.begin() + std::min<std::size_t>(3, shape_.size());
  return std::accumulate(begin, shape_.end(), 1, std::multiplies<int>{});
}

Metadata::OutputComponent Metadata::GetOutputComponent(int index, int count) const {
  const auto label = [&]() {
    return component_labels_.size() == static_cast<std::size_t>(count)
               ? component_labels_[index]
               : std::to_string(index);
  };
  if (!output_components_.empty()) {
    const auto &entry = output_components_.at(index);
    if (entry.record_suffix.empty() && entry.component.empty() && count > 1) {
      return {label(), ""};
    }
    return entry;
  }
  if (count == 1) return {};
  if ((IsSet(Vector) || IsCoordinateField()) && count <= 3) {
    constexpr std::array<const char *, 3> axes{"x", "y", "z"};
    return {"", axes[index]};
  }
  if (IsSet(Vector) || IsSet(Tensor)) return {"", label()};
  return {label(), ""};
}

void Metadata::ValidateOutputMetadata(const std::string &label) const {
  if (units_.size() > 1 || !output_components_.empty()) {
    const auto count = static_cast<std::size_t>(OutputComponentCount());
    PARTHENON_REQUIRE_THROWS(units_.size() <= 1 || units_.size() == count,
                             "Expected one unit specification or one per component of " +
                                 label);
    PARTHENON_REQUIRE_THROWS(output_components_.empty() ||
                                 output_components_.size() == count,
                             "Expected one output name per component of " + label);
  }
  for (const auto &unit : units_) {
    if (unit.dimensions) {
      PARTHENON_REQUIRE_THROWS(
          std::ranges::all_of(*unit.dimensions,
                              [](double d) { return std::isfinite(d); }),
          "Non-finite unit dimension for " + label);
    }
    PARTHENON_REQUIRE_THROWS(
        !unit.unit_si ||
            (unit.dimensions && std::isfinite(*unit.unit_si) && *unit.unit_si > 0),
        "Expected a physical unit with a finite positive SI scale for " + label);
  }
}

void Metadata::ResolveUnits(const std::optional<UnitSystem> &system,
                            const std::string &label) {
  PARTHENON_REQUIRE_THROWS(!units_.empty(), "Missing units for " + label +
                                                " (specify units or UnitSpec::Ignore())");
  for (std::size_t i = 0; i < units_.size(); ++i) {
    auto &unit = units_[i];
    if (!unit.dimensions || unit.unit_si) continue;
    const auto context = label + " component " + std::to_string(i);
    long double scale = 1.;
    for (std::size_t axis = 0; axis < unit.dimensions->size(); ++axis) {
      const auto exponent = (*unit.dimensions)[axis];
      if (exponent == 0.) continue;
      PARTHENON_REQUIRE_THROWS(system && system->GetScales()[axis],
                               "Missing SI base scale " + std::to_string(axis) + " for " +
                                   context);
      scale *= std::pow(static_cast<long double>(*system->GetScales()[axis]), exponent);
    }
    const auto unit_si = static_cast<double>(scale);
    PARTHENON_REQUIRE_THROWS(std::isfinite(unit_si) && unit_si > 0,
                             "Invalid SI scale for " + context);
    unit.unit_si = unit_si;
  }

  // openPMD puts dimensions on records, so Ignore and physical units must also
  // occupy separate records. The grouping is fixed at registration for restart.
  if (units_.size() == 1) return;
  std::unordered_map<std::string, std::optional<UnitDimensions>> record_dimensions;
  const auto count = OutputComponentCount();
  for (int i = 0; i < count; ++i) {
    const auto record = GetOutputComponent(i, count).record_suffix;
    const auto &dimensions = GetUnit(i)->dimensions;
    const auto [it, inserted] = record_dimensions.try_emplace(record, dimensions);
    PARTHENON_REQUIRE_THROWS(inserted || it->second == dimensions,
                             "Incompatible units in shared output record for " + label +
                                 " component " + std::to_string(i));
  }
}

std::ostream &operator<<(std::ostream &os, const parthenon::Metadata &m) {
  bool first = true;
  auto &flags = metadata_state.AllFlags();
  for (std::size_t i = 0; i < flags.size(); ++i) {
    auto flag = MetadataFlag(i);
    if (m.IsSet(flag)) {
      if (!first) {
        os << ",";
      } else {
        first = false;
      }
      auto &flag_name = flags[i];
      os << flag_name;
    }
  }
  return os;
}

// Return true if the flags constraints are satisfied, false otherwise. If throw_on_fail
// is true, throw a descriptive exception when invalid
bool Metadata::IsValid(bool throw_on_fail) const {
  bool valid = true;

  // Topology
  if (CountSet({None, Node, Edge, Face, Cell}) != 1) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW("Exactly one topology flag must be set");
    }
  }

  // Role
  if (CountSet({Private, Provides, Requires, Overridable}) != 1) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW("Exactly one role flag must be set");
    }
  }

  // Shape
  if (CountSet({Vector, Tensor}) > 1) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW("At most one shape flag can be set");
    }
  }

  // Coordinates
  if (IsSet(CoordinatesVec)) {
    if (Where() != Node) {
      valid = false;
      if (throw_on_fail) {
        PARTHENON_THROW("Coordinate field must be node-centered");
      }
    }
    if (shape_.size() != 1) {
      valid = false;
      if (throw_on_fail) {
        PARTHENON_THROW("Coordinate field must be tensor rank 1");
      }
    }
    if (shape_[0] != 3) {
      valid = false;
      if (throw_on_fail) {
        PARTHENON_THROW(
            "Coordinate field must be 3-vector. (Does not need Vector metadata flag).");
      }
    }
  }

  // Datatype
  if (CountSet({Boolean, Integer, Real}) != 1) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW("Exactly one data type flag must be set");
    }
  }

  // Independent
  if (CountSet({Independent, Derived}) != 1) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW("Either the Independent or Derived flag must be set");
    }
  }

  if (IsSet(FillGhost) && IsSet(CellMemAligned) && (!IsSet(Cell))) {
    valid = false;
    if (throw_on_fail) {
      PARTHENON_THROW(
          "Cannot communicate ghosts of non-cell fields that have cell aligned memory.");
    }
  }

  // Prolongation/restriction
  if (HasRefinementOps()) {
    if (refinement_funcs_.label().size() == 0) {
      valid = false;
      if (throw_on_fail) {
        PARTHENON_THROW(
            "Registered for refinment but no prolongation/restriction ops found");
      }
    }
  }

  return valid;
}

std::vector<MetadataFlag> Metadata::Flags() const {
  std::vector<MetadataFlag> set_flags;
  const auto &flags = metadata_state.AllFlags();
  for (std::size_t i = 0; i < flags.size(); ++i) {
    const auto flag = MetadataFlag(i);
    if (IsSet(flag)) {
      set_flags.push_back(flag);
    }
  }

  return set_flags;
}

bool Metadata::HasSameFlags(const Metadata &b) const {
  auto const &a = *this;

  // Check extra bits are unset
  auto const min_bits = std::min(a.bits_.size(), b.bits_.size());
  auto const &longer = a.bits_.size() > b.bits_.size() ? a.bits_ : b.bits_;
  for (auto i = min_bits; i < longer.size(); i++) {
    if (longer[i]) {
      // Bits are default false, so if any bit in the extraneous portion of the longer
      // bit list is set, then it cannot be equal to a.
      return false;
    }
  }

  for (std::size_t i = 0; i < min_bits; i++) {
    if (a.bits_[i] != b.bits_[i]) {
      return false;
    }
  }
  return true;
}
std::array<int, MAX_VARIABLE_DIMENSION>
Metadata::GetArrayDims(std::weak_ptr<MeshBlock> wpmb, bool coarse) const {
  if (IsMeshTied()) {
    PARTHENON_REQUIRE_THROWS(!wpmb.expired(),
                             "Cannot determine array dimensions for mesh-tied entity "
                             "without a valid meshblock");
    return GetArrayDims(wpmb.lock().get(), coarse);
  } else {
    return GetArrayDims(nullptr, coarse);
  }
}
std::array<int, MAX_VARIABLE_DIMENSION> Metadata::GetArrayDims(MeshBlock *pmb,
                                                               bool coarse) const {
  std::array<int, MAX_VARIABLE_DIMENSION> arrDims;
  const auto &shape = shape_;
  const std::size_t N = shape.size();

  if (IsMeshTied()) {
    // Let the FaceVariable, EdgeVariable, and NodeVariable
    // classes add the +1's where needed.  They all expect
    // these dimensions to be the number of cells in each
    // direction, NOT the size of the arrays
    assert(N <= 3);

    auto bnds = coarse ? pmb->c_cellbounds : pmb->cellbounds;
    if (IsSet(Fine)) bnds = coarse ? pmb->cellbounds : pmb->f_cellbounds;
    arrDims[0] = bnds.ncellsi(IndexDomain::entire);
    arrDims[1] = bnds.ncellsj(IndexDomain::entire);
    arrDims[2] = bnds.ncellsk(IndexDomain::entire);
    for (std::size_t i = 0; i < N; i++)
      arrDims[i + 3] = shape[i];
    for (int i = N; i < 3; i++)
      arrDims[i + 3] = 1;
    if (IsSet(Cell)) {
      arrDims[MAX_VARIABLE_DIMENSION - 1] = 1; // Only one cell center per cell
    } else if (IsSet(Face) || IsSet(Edge)) {
      arrDims[MAX_VARIABLE_DIMENSION - 1] = 3; // Three faces and edges per cell
    } else if (IsSet(Node)) {
      arrDims[MAX_VARIABLE_DIMENSION - 1] = 1; // Only one lower left node per cell
    }
    if (!IsSet(CellMemAligned) && !IsSet(Cell)) {
      arrDims[0]++;
      if (arrDims[1] > 1) arrDims[1]++;
      if (arrDims[2] > 1) arrDims[2]++;
    }
  } else if (IsSet(Particle)) {
    assert(N <= MAX_VARIABLE_DIMENSION - 1);
    arrDims[0] = 1; // To be updated by swarm based on pool size before allocation
    for (std::size_t i = 0; i < N; i++)
      arrDims[i + 1] = shape[i];
    for (std::size_t i = N; i < MAX_VARIABLE_DIMENSION - 1; i++)
      arrDims[i + 1] = 1;
  } else if (IsSet(Swarm)) {
    // No dimensions
    // TODO(BRR) This will be replaced in the swarm packing PR, but is currently required
    // since swarms carry metadata but do not have an array size.
  } else {
    // This variable is not necessarily tied to any specific
    // mesh element, so dims will be used as the actual array
    // size in each dimension
    assert(N >= 1 && N < MAX_VARIABLE_DIMENSION);
    for (std::size_t i = 0; i < N; i++)
      arrDims[i] = shape[i];
    for (std::size_t i = N; i < MAX_VARIABLE_DIMENSION; i++)
      arrDims[i] = 1;
    if (IsSet(Flux)) arrDims[MAX_VARIABLE_DIMENSION - 1] = 3;
  }

  return arrDims;
}

namespace MetadataUtils {
bool MatchFlags(const Metadata::FlagCollection &flags, Metadata m) {
  const auto &intersections = flags.GetIntersections();
  const auto &unions = flags.GetUnions();
  const auto &exclusions = flags.GetExclusions();

  return m.AllFlagsSet(intersections) && (unions.empty() || m.AnyFlagsSet(unions)) &&
         m.NoFlagsSet(exclusions);
}
} // namespace MetadataUtils

} // namespace parthenon
