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
#ifndef INTERFACE_METADATA_HPP_
#define INTERFACE_METADATA_HPP_

// This file was made in part with generative AI.

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "basic_types.hpp"
#include "prolong_restrict/pr_ops.hpp"
#include "prolong_restrict/prolong_restrict.hpp"
#include "utils/error_checking.hpp"

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
#define PARTHENON_INTERNAL_FOREACH_REMAP_FLAG                                           \
  /** remap the stored integral using donors reconstructed per unit volume */           \
  PARTHENON_INTERNAL_FOR_FLAG(RemapExtensive)                                            \
  /** remap the variable's volume-weighted average */                                    \
  PARTHENON_INTERNAL_FOR_FLAG(RemapVolumeWeighted)                                       \
  /** remap the variable's mass-weighted average */                                      \
  PARTHENON_INTERNAL_FOR_FLAG(RemapMassWeighted)                                         \
  /** remap a mass density and use it as the weight for mass-weighted variables */        \
  PARTHENON_INTERNAL_FOR_FLAG(RemapDensity)                                              \
  /** flux densities averaged over physical faces */                                   \
  PARTHENON_INTERNAL_FOR_FLAG(PhysicalFlux)                                              \
  /** swarm positions stored as Cartesian coordinates in the physical mesh */            \
  PARTHENON_INTERNAL_FOR_FLAG(PhysicalParticles)                                         \
  /** mesh-owned positions with geometric boundary conditions */                         \
  PARTHENON_INTERNAL_FOR_FLAG(PhysicalCoordinates)
#else
#define PARTHENON_INTERNAL_FOREACH_REMAP_FLAG
#endif

/// The point of this macro is to generate code for each built-in flag using the
/// `PARTHENON_INTERNAL_FOR_FLAG` macro. This is to accomplish the following goals:
/// - Generate a unique value for each flag using an enum
/// - Wrap each value in a `MetadataFlag` type that can only be instantiated within
///   parthenon
/// - Make it possible to return a user-friendly string for each flag.
///
/// Having this macro means you only need to add a new flag in one place and have each of
/// these properties automatically be updated.
#define PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG                                          \
  /**  bit 0 is ignored */                                                               \
  PARTHENON_INTERNAL_FOR_FLAG(Ignore)                                                    \
  /************************************************/                                     \
  /** TOPOLOGY: Exactly one must be specified (default is None) */                       \
  /** no topology specified */                                                           \
  PARTHENON_INTERNAL_FOR_FLAG(None)                                                      \
  /** cell variable */                                                                   \
  PARTHENON_INTERNAL_FOR_FLAG(Cell)                                                      \
  /** face variable */                                                                   \
  PARTHENON_INTERNAL_FOR_FLAG(Face)                                                      \
  /** edge variable */                                                                   \
  PARTHENON_INTERNAL_FOR_FLAG(Edge)                                                      \
  /** node variable */                                                                   \
  PARTHENON_INTERNAL_FOR_FLAG(Node)                                                      \
  /** particle variable */                                                               \
  PARTHENON_INTERNAL_FOR_FLAG(Particle)                                                  \
  /** swarm */                                                                           \
  PARTHENON_INTERNAL_FOR_FLAG(Swarm)                                                     \
  /************************************************/                                     \
  /** ROLE: Exactly one must be specified (default is Provides) */                       \
  /** Private to a package */                                                            \
  PARTHENON_INTERNAL_FOR_FLAG(Private)                                                   \
  /** Provided by a package */                                                           \
  PARTHENON_INTERNAL_FOR_FLAG(Provides)                                                  \
  /** Not created by a package, assumes available from another package */                \
  PARTHENON_INTERNAL_FOR_FLAG(Requires)                                                  \
  /** does nothing if another package provides the variable */                           \
  PARTHENON_INTERNAL_FOR_FLAG(Overridable)                                               \
  /************************************************/                                     \
  /** SHAPE: Neither or one (but not both) can be specified */                           \
  /** a vector quantity, i.e. a rank 1 contravariant tensor */                           \
  PARTHENON_INTERNAL_FOR_FLAG(Vector)                                                    \
  /** a rank-2 tensor */                                                                 \
  PARTHENON_INTERNAL_FOR_FLAG(Tensor)                                                    \
  /************************************************/                                     \
  /** DATATYPE: Exactly one must be specified (default is Real) */                       \
  /** Boolean-valued quantity */                                                         \
  PARTHENON_INTERNAL_FOR_FLAG(Boolean)                                                   \
  /** Integer-valued quantity */                                                         \
  PARTHENON_INTERNAL_FOR_FLAG(Integer)                                                   \
  /** uint64-t-valued quantity */                                                        \
  PARTHENON_INTERNAL_FOR_FLAG(UInt64)                                                    \
  /** Real-valued quantity */                                                            \
  PARTHENON_INTERNAL_FOR_FLAG(Real)                                                      \
  /************************************************/                                     \
  /** INDEPENDENT: Exactly one must be specified (default is Derived) */                 \
  /** is an independent, evolved variable */                                             \
  PARTHENON_INTERNAL_FOR_FLAG(Independent)                                               \
  /** is a derived quantity (ignored) */                                                 \
  PARTHENON_INTERNAL_FOR_FLAG(Derived)                                                   \
  /************************************************/                                     \
  /** OTHER: All the following flags can be turned on or off independently */            \
  /** advected variable */                                                               \
  PARTHENON_INTERNAL_FOR_FLAG(Advected)                                                  \
  /** conserved variable */                                                              \
  PARTHENON_INTERNAL_FOR_FLAG(Conserved)                                                 \
  /** intensive variable */                                                              \
  PARTHENON_INTERNAL_FOR_FLAG(Intensive)                                                 \
  /** added to restart dump */                                                           \
  PARTHENON_INTERNAL_FOR_FLAG(Restart)                                                   \
  /** is a sparse variable */                                                            \
  PARTHENON_INTERNAL_FOR_FLAG(Sparse)                                                    \
  /** should this variable minimize buffer use during communication */                   \
  PARTHENON_INTERNAL_FOR_FLAG(SparseCommunication)                                       \
  /** only one copy even if multiple stages */                                           \
  PARTHENON_INTERNAL_FOR_FLAG(OneCopy)                                                   \
  /** Do boundary communication */                                                       \
  PARTHENON_INTERNAL_FOR_FLAG(FillGhost)                                                 \
  /** does variable have fluxes */                                                       \
  PARTHENON_INTERNAL_FOR_FLAG(WithFluxes)                                                \
  /** the variable needs to be communicated across ranks during remeshing */             \
  PARTHENON_INTERNAL_FOR_FLAG(ForceRemeshComm)                                           \
  /** the variable participate in GMG calculations */                                    \
  PARTHENON_INTERNAL_FOR_FLAG(GMGProlongate)                                             \
  /** the variable participate in GMG calculations */                                    \
  PARTHENON_INTERNAL_FOR_FLAG(GMGRestrict)                                               \
  /** the variable must always be allocated for new blocks **/                           \
  PARTHENON_INTERNAL_FOR_FLAG(ForceAllocOnNewBlocks)                                     \
  /** the variable will have twice as many active zones in each direction **/            \
  PARTHENON_INTERNAL_FOR_FLAG(Fine)                                                      \
  /** this variable is the flux for another variable **/                                 \
  PARTHENON_INTERNAL_FOR_FLAG(Flux)                                                      \
  /** Align memory of fields to cell centered memory                                     \
      (Field will be missing one layer of ghosts if it is not cell centered) **/         \
  PARTHENON_INTERNAL_FOR_FLAG(CellMemAligned)                                            \
  /** Particles in a Swarm will not contain a persistent, unique id field **/            \
  PARTHENON_INTERNAL_FOR_FLAG(NoPersistentParticleIds)                                   \
  /** Only communicate one layer of ghosts at same-to-same boundaries **/                \
  PARTHENON_INTERNAL_FOR_FLAG(CommunicateOne)                                            \
  /************************************************/                                     \
  /** Vars specifying coordinates for visualization purposes **/                         \
  /** You can specify a single 3D var **/                                                \
  PARTHENON_INTERNAL_FOR_FLAG(CoordinatesVec)                                             \
  PARTHENON_INTERNAL_FOREACH_REMAP_FLAG
namespace parthenon {

namespace internal {
enum class MetadataInternal {
// declare all the internal flags in an enum so that their values are unique and kept
// up to date
#define PARTHENON_INTERNAL_FOR_FLAG(name) name,
  PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG Max
#undef PARTHENON_INTERNAL_FOR_FLAG
};

class UserMetadataState;

} // namespace internal

class MeshBlock;
class Metadata;

class TensorShape {
 public:
  TensorShape() {}
  explicit TensorShape(int scalar) {}
  TensorShape(int rank, int *size) { shape_.insert(shape_.end(), size, size + rank); }
  std::vector<int> shape_;
};

class MetadataFlag {
  // This allows `Metadata` and `UserMetadataState` to instantiate `MetadataFlag`.
  friend class Metadata;
  friend class internal::UserMetadataState;

 public:
  constexpr bool operator==(MetadataFlag const &other) const {
    return flag_ == other.flag_;
  }

  constexpr bool operator!=(MetadataFlag const &other) const {
    return flag_ != other.flag_;
  }

  constexpr bool operator<(const MetadataFlag &other) const {
    return flag_ < other.flag_;
  }

  std::string const &Name() const;

  int Flag() const { return flag_; }
#ifdef CATCH_VERSION_MAJOR
  // Should never be used for application code - only exposed for testing.
  constexpr int InternalFlagValue() const { return flag_; }
#endif

  friend std::ostream &operator<<(std::ostream &os, const Metadata &m);
  friend std::ostream &operator<<(std::ostream &os, const MetadataFlag &flag) {
    os << flag.Name();
    return os;
  }

 private:
  // MetadataFlag can only be instantiated by Metadata
  constexpr explicit MetadataFlag(int flag) : flag_(flag) {}

  int flag_;
};

/// @brief
///
/// The metadata class is a descriptor for variables in the
/// simulation.
///
///  Can set or query attributes specifed in flags.
///
class Metadata {
 public:
  /// The flags refer to the different attributes that a variable can
  /// have.  These include the topology, IO, advection, conservation,
  /// whether it sparse, etc.  This is designed to be easily extensible.

  // this wraps all the built-in flags in the `MetadataFlag` type so that using these
  // flags is type-safe.
#define PARTHENON_INTERNAL_FOR_FLAG(name)                                                \
  constexpr static MetadataFlag name =                                                   \
      MetadataFlag(static_cast<int>(::parthenon::internal::MetadataInternal::name));

  PARTHENON_INTERNAL_FOREACH_BUILTIN_FLAG
#undef PARTHENON_INTERNAL_FOR_FLAG

  // TODO(JMM): Kind of treating Metadata as a namespace here
  using FlagVec = std::vector<MetadataFlag>;

  // FlagCollection is a collection object that encapsulates the desire for
  // target variables/swarms with:
  // - At least ONE of the "unions" flags,
  // - ALL of the "intersections" flags,
  // - and NONE of the "exclusions" flags
  class FlagCollection {
   public:
    FlagCollection() = default;
    template <typename T>
      requires(std::is_same<typename T::value_type, MetadataFlag>::value)
    explicit FlagCollection(const T &flags, bool take_union = false) {
      if (take_union) {
        unions_.insert(flags.begin(), flags.end());
      } else { // intersection
        intersections_.insert(flags.begin(), flags.end());
      }
    }
    // Constructor that takes a brace-enclosed initializer list
    // Required since the type of {...} cannot be deduced since it
    // could be the type of any object that could be initialized by
    // an initializer list
    // TODO(JMM): The cast to to a vector here implies some extra
    // copies which aren't great. Don't do this too much I guess.
    FlagCollection(std::initializer_list<MetadataFlag> flags, bool take_union = false)
        : FlagCollection(FlagVec(std::move(flags)), take_union) {}
    // Constructor from a comma-separated list. Default is union.
    // Force correct type inferrence by making the first arg a flag
    template <typename... Args>
    FlagCollection(MetadataFlag first, Args... args)
        : FlagCollection({first, std::forward<Args>(args)...}, false) {}
    // Check if set empty
    bool Empty() const {
      return (unions_.empty() && intersections_.empty() && exclusions_.empty());
    }
    // Union
    template <template <class...> class Container_t, class... extra>
    void TakeUnion(const Container_t<MetadataFlag, extra...> &flags) {
      unions_.insert(flags.begin(), flags.end());
    }
    template <typename... Args>
    void TakeUnion(MetadataFlag first, Args... args) {
      TakeUnion(FlagVec({first, std::forward<Args>(args)...}));
    }
    void TakeUnion(const FlagCollection &other) {
      unions_.insert(other.unions_.begin(), other.unions_.end());
      exclusions_.insert(other.exclusions_.begin(), other.exclusions_.end());
    }
    FlagCollection operator+(const FlagCollection &other) {
      FlagCollection s(*this);
      s.TakeUnion(other);
      return s;
    }
    FlagCollection operator||(const FlagCollection &other) { return (*this) + other; }
    // Intersection
    template <template <class...> class Container_t, class... extra>
    void TakeIntersection(const Container_t<MetadataFlag, extra...> &flags) {
      intersections_.insert(flags.begin(), flags.end());
    }
    template <typename... Args>
    void TakeIntersection(MetadataFlag first, Args... args) {
      TakeIntersection(FlagVec({first, std::forward<Args>(args)...}));
    }
    void TakeIntersection(const FlagCollection &other) {
      intersections_.insert(other.intersections_.begin(), other.intersections_.end());
      exclusions_.insert(other.exclusions_.begin(), other.exclusions_.end());
    }
    FlagCollection operator*(const FlagCollection &other) {
      FlagCollection s(*this);
      s.TakeIntersection(other);
      return s;
    }
    FlagCollection operator&&(const FlagCollection &other) { return (*this) * other; }
    // Set Difference
    template <template <class...> class Container_t, class... extra>
    void Exclude(const Container_t<MetadataFlag, extra...> &&flags) {
      exclusions_.insert(flags.begin(), flags.end());
    }
    template <typename... Args>
    void Exclude(MetadataFlag first, Args... args) {
      Exclude(FlagVec({first, std::forward<Args>(args)...}));
    }
    void Exclude(const FlagCollection &other) {
      exclusions_.insert(other.unions_.begin(), other.unions_.end());
      exclusions_.insert(other.intersections_.begin(), other.intersections_.end());
      exclusions_.insert(other.exclusions_.begin(), other.exclusions_.end());
    }
    FlagCollection operator-(const FlagCollection &other) {
      FlagCollection s(*this);
      s.Exclude(other);
      return s;
    }
    // Accessors
    const std::set<MetadataFlag> &GetUnions() const { return unions_; }
    const std::set<MetadataFlag> &GetIntersections() const { return intersections_; }
    const std::set<MetadataFlag> &GetExclusions() const { return exclusions_; }

   private:
    std::set<MetadataFlag> unions_, intersections_, exclusions_;
  };

  Metadata() = default;
  // Include explicit destructor to get rid of CUDA __host__ __device__ warning
  ~Metadata() {}

  // There are 3 optional arguments: shape, component_labels, and associated, so we'll
  // need 8 constructors to provide all possible variants

  // By default shape is empty; this corresponds to scalar data on the mesh

  // 4 constructors, this is the general constructor called by all other constructors, so
  // we do some sanity checks here
  Metadata(const std::vector<MetadataFlag> &bits,
           const std::vector<MetadataFlag> &flux_bits, const std::vector<int> &shape = {},
           const std::vector<std::string> &component_labels = {},
           const std::string &associated = "",
           const refinement::RefinementFunctions_t ref_funcs_ =
               refinement::DefaultRefinementFunctions(),
           const refinement::RefinementFunctions_t flux_ref_funcs_ =
               refinement::DefaultRefinementFunctions());

  Metadata(const std::vector<MetadataFlag> &bits, const std::vector<int> &shape = {},
           const std::vector<std::string> &component_labels = {},
           const std::string &associated = "",
           const refinement::RefinementFunctions_t ref_funcs_ =
               refinement::DefaultRefinementFunctions())
      : Metadata(bits, {}, shape, component_labels, associated, ref_funcs_, ref_funcs_) {}

  Metadata(const std::vector<MetadataFlag> &bits, const std::vector<int> &shape,
           const std::string &associated)
      : Metadata(bits, shape, {}, associated) {}

  Metadata(const std::vector<MetadataFlag> &bits,
           const std::vector<std::string> component_labels,
           const std::string &associated = "")
      : Metadata(bits, {1}, component_labels, associated) {}

  Metadata(const std::vector<MetadataFlag> &bits, const std::string &associated)
      : Metadata(bits, {1}, {}, associated) {}

  std::shared_ptr<Metadata> GetSPtrFluxMetadata() {
    PARTHENON_REQUIRE(IsSet(WithFluxes),
                      "Asking for flux metadata from metadata that doesn't have it.");
    return flux_metadata;
  }

 private:
  std::shared_ptr<Metadata> flux_metadata;

 public:
  // TODO(JMM): I'm not sure where this should go...
  static constexpr const std::size_t SWARM_DEFAULT_NMAX_POOL = 3;

  // Static routines
  static MetadataFlag AddUserFlag(const std::string &name);
  static bool FlagNameExists(const std::string &flagname);
  static MetadataFlag GetUserFlag(const std::string &flagname);
  static MetadataFlag GetOrAddFlag(const std::string &name) {
    return FlagNameExists(name) ? GetUserFlag(name) : AddUserFlag(name);
  }
  static int num_flags;

  static std::string LocationToString(MetadataFlag flag) {
    if (flag == Cell) {
      return "Cell";
    } else if (flag == Face) {
      return "Face";
    } else if (flag == Edge) {
      return "Edge";
    } else if (flag == Node) {
      return "Node";
    } else if (flag == None) {
      return "None";
    }
    PARTHENON_THROW("Unknown topology flag");
  }

  // Sparse threshold routines
  void SetSparseThresholds(parthenon::Real alloc, parthenon::Real dealloc,
                           parthenon::Real default_val = 0.0) {
    allocation_threshold_ = alloc;
    deallocation_threshold_ = dealloc;
    default_value_ = default_val;
  }

  parthenon::Real GetDeallocationThreshold() const { return deallocation_threshold_; }
  parthenon::Real GetAllocationThreshold() const { return allocation_threshold_; }
  parthenon::Real GetDefaultValue() const { return default_value_; }

  // Individual flag setters, using these could result in an invalid set of flags, use
  // IsValid to check if the flags are valid
  // TODO(JMM): This is dangerous. See Issue #844.
  void Set(MetadataFlag f) { DoBit(f, true); }    ///< Set specific bit
  void Unset(MetadataFlag f) { DoBit(f, false); } ///< Unset specific bit

  // Return true if the flags constraints are satisfied, false otherwise. If throw_on_fail
  // is true, throw a descriptive exception when invalid
  bool IsValid(bool throw_on_fail = false) const;

  /*--------------------------------------------------------*/
  // Getters for attributes
  /*--------------------------------------------------------*/
  // returns all set flags
  std::vector<MetadataFlag> Flags() const;

  /// returns the topological location of variable
  MetadataFlag Where() const {
    if (IsSet(Cell)) {
      return Cell;
    } else if (IsSet(Face)) {
      return Face;
    } else if (IsSet(Edge)) {
      return Edge;
    } else if (IsSet(Node)) {
      return Node;
    } else if (IsSet(None)) {
      return None;
    }

    PARTHENON_THROW("No topology flag set");
  }
  std::string WhereAsString() const { return LocationToString(Where()); }

  bool IsMeshTied() const { return (Where() != None); }

  /// returns the type of the variable
  MetadataFlag Type() const {
    if (IsSet(Boolean)) {
      return Boolean;
    } else if (IsSet(Integer)) {
      return Integer;
    } else if (IsSet(UInt64)) {
      return UInt64;
    } else if (IsSet(Real)) {
      return Real;
    }

    PARTHENON_THROW("No data type flag set");
  }

  MetadataFlag Role() const {
    if (IsSet(Private)) {
      return Private;
    } else if (IsSet(Provides)) {
      return Provides;
    } else if (IsSet(Requires)) {
      return Requires;
    } else if (IsSet(Overridable)) {
      return Overridable;
    }

    PARTHENON_THROW("No role flag set");
  }

  // Returns true if this variable should do prolongation/restriction
  // and false otherwise.
  bool HasRefinementOps() const {
    return (IsSet(Independent) || IsSet(FillGhost) || IsSet(ForceRemeshComm) ||
            IsSet(GMGProlongate) || IsSet(GMGRestrict) || IsSet(Flux) ||
            IsSet(WithFluxes));
  }

  // Returns true if this variable is a coords var
  bool IsCoordinateField() const { return IsSet(CoordinatesVec); }

  const std::vector<int> &Shape() const { return shape_; }

  /*--------------------------------------------------------*/
  // Utility functions
  /*--------------------------------------------------------*/

  // get the dims of the 6D array
  std::array<int, MAX_VARIABLE_DIMENSION> GetArrayDims(std::weak_ptr<MeshBlock> wpmb,
                                                       bool coarse) const;
  std::array<int, MAX_VARIABLE_DIMENSION> GetArrayDims(MeshBlock *pmb, bool coarse) const;

  /// Returns the attribute flags as a string of 1/0
  std::string MaskAsString() const {
    std::string str;
    for (auto const bit : bits_) {
      str += bit ? '1' : '0';
    }
    return str;
  }
  friend std::ostream &operator<<(std::ostream &os, const parthenon::Metadata &m);

  /**
   * @brief Returns true if any flag is set
   */
  template <class Container_t>
    requires(std::is_same<typename Container_t::value_type, MetadataFlag>::value)
  bool AnyFlagsSet(const Container_t &flags) const {
    return std::any_of(flags.begin(), flags.end(),
                       [this](MetadataFlag const &f) { return IsSet(f); });
  }
  template <typename... Args>
  bool AnyFlagsSet(const MetadataFlag &flag, Args... args) const {
    return AnyFlagsSet(FlagVec{flag, std::forward<Args>(args)...});
  }

  template <class Container_t>
    requires(std::is_same<typename Container_t::value_type, MetadataFlag>::value)
  bool AllFlagsSet(const Container_t &flags) const {
    return std::all_of(flags.begin(), flags.end(),
                       [this](MetadataFlag const &f) { return IsSet(f); });
  }
  template <typename... Args>
  bool AllFlagsSet(const MetadataFlag &flag, Args... args) const {
    return AllFlagsSet(FlagVec{flag, std::forward<Args>(args)...});
  }
  template <class Container_t>
    requires(std::is_same<typename Container_t::value_type, MetadataFlag>::value)
  bool NoFlagsSet(const Container_t &flags) const {
    return std::none_of(flags.begin(), flags.end(),
                        [this](MetadataFlag const &f) { return IsSet(f); });
  }
  template <typename... Args>
  bool NoFlagsSet(const MetadataFlag &flag, Args... args) const {
    return NoFlagsSet(FlagVec{flag, std::forward<Args>(args)...});
  }

  template <template <class...> class Container_t, class... extra>
  bool FlagsSet(const Container_t<MetadataFlag, extra...> &flags,
                bool matchAny = false) const {
    return ((matchAny && AnyFlagsSet(flags)) || ((!matchAny) && AllFlagsSet(flags)));
  }

  /// returns true if bit is set, false otherwise
  bool IsSet(MetadataFlag bit) const {
    const auto index = static_cast<std::size_t>(bit.flag_);
    return index < bits_.size() && bits_[index];
  }

  // Refinement stuff
  const refinement::RefinementFunctions_t &GetRefinementFunctions() const {
    return refinement_funcs_;
  }
  template <class ProlongationOp, class RestrictionOp,
            class InternalProlongationOp = refinement_ops::ProlongateInternalAverage>
  void RegisterRefinementOps(bool propagate_to_fluxes = true) {
    PARTHENON_REQUIRE_THROWS(
        HasRefinementOps(),
        "Variable must be registered for refinement to accept custom refinement ops");
    refinement_funcs_ =
        refinement::RefinementFunctions_t::RegisterOps<ProlongationOp, RestrictionOp,
                                                       InternalProlongationOp>();
    // Propagate refinement operations to flux metadata for backward compatibility
    if (propagate_to_fluxes && IsSet(WithFluxes)) {
      flux_metadata->refinement_funcs_ =
          refinement::RefinementFunctions_t::RegisterOps<ProlongationOp, RestrictionOp,
                                                         InternalProlongationOp>();
    }
  }

  // Operators
  bool HasSameFlags(const Metadata &b) const;

  bool operator==(const Metadata &b) const {
    return HasSameFlags(b) && (shape_ == b.shape_);

    // associated_ can be used by downstream codes to associate some variables with
    // others, and component_labels_ are used in output files to label components of
    // vectors/tensors. Both are not true metadata of a variable for the purposes of the
    // infrastructure and hence are not checked here
  }

  bool operator!=(const Metadata &b) const { return !(*this == b); }

  void Associate(const std::string &name) { associated_ = name; }
  const std::string &getAssociated() const { return associated_; }

  void SetFluxName(const std::string &name) { flux_var_ = name; }
  const std::string &GetFluxName() const {
    PARTHENON_DEBUG_REQUIRE(IsSet(WithFluxes), "Variable has a flux.");
    return flux_var_;
  }

  const std::vector<std::string> getComponentLabels() const noexcept {
    return component_labels_;
  }

  void SetSparseLabel(const std::optional<std::string> &sparse_label) {
    sparse_label_ = sparse_label;
  }

  std::string GetSparseLabel(const int sparse_id) const {
    return (sparse_label_) ? *sparse_label_ : std::to_string(sparse_id);
  }

  void SetInitialSwarmPoolReservation(const std::size_t s) { swarm_nmax_pool_ = s; }
  std::size_t InitialSwarmPoolReservation() const noexcept { return swarm_nmax_pool_; }

 private:
  /// the attribute flags that are set for the class
  refinement::RefinementFunctions_t refinement_funcs_;
  std::vector<bool> bits_;
  std::vector<int> shape_ = {1};
  std::vector<std::string> component_labels_ = {};
  std::string associated_ = "";
  std::string flux_var_ = "";
  std::optional<std::string> sparse_label_ = std::nullopt;

  parthenon::Real allocation_threshold_;
  parthenon::Real deallocation_threshold_;
  parthenon::Real default_value_;
  std::size_t swarm_nmax_pool_ = SWARM_DEFAULT_NMAX_POOL;

  /// if flag is true set bit, clears otherwise
  void DoBit(MetadataFlag bit, bool flag) {
    const auto index = static_cast<std::size_t>(bit.flag_);
    if (index >= bits_.size()) {
      bits_.resize(index + 1);
    }
    bits_[index] = flag;
  }

  /// count the number of set flags from the given list
  int CountSet(const std::vector<MetadataFlag> &flags) const {
    int num = 0;
    for (const auto f : flags) {
      if (IsSet(f)) {
        ++num;
      }
    }
    return num;
  }
};

inline TopologicalType GetTopologicalType(const Metadata &md) {
  using TT = TopologicalType;
  if (md.IsSet(Metadata::Face)) return TT::Face;
  if (md.IsSet(Metadata::Edge)) return TT::Edge;
  if (md.IsSet(Metadata::Node)) return TT::Node;
  return TT::Cell; // Default case
}

namespace MetadataUtils {
bool MatchFlags(const Metadata::FlagCollection &flags, Metadata m);
// From a given container, extract all variables whose Metadata matchs the all of the
// given flags (if the list of flags is empty, extract all variables), optionally only
// extracting sparse fields with an index from the given list of sparse indices
//
// JMM: This algorithm uses the map from metadata flags to variables
// to accelerate performance.
//
// The cost of this loop scales as O(Nflags * Nvars/flag) In worst
// case, this is linear in number of variables. However, on average,
// the number of vars with a desired flag will be much smaller than
// all vars. So average performance is much better than linear.
template <typename Set_t, typename NameMap_t, typename MetadataMap_t>
Set_t GetByFlag(const Metadata::FlagCollection &flags, NameMap_t &nameMap,
                MetadataMap_t &metadataMap) {
  // JMM: I'd like to make all inputs const, but apparently for (const
  // auto &thing : container) violates const correctness
  Set_t out;
  if (flags.Empty()) {
    for (const auto &p : nameMap) {
      out.insert(p.second);
    }
    return out;
  }
  const auto &intersections = flags.GetIntersections();
  const auto &unions = flags.GetUnions();
  const auto &exclusions = flags.GetExclusions();
  const bool check_excludes = exclusions.size() > 0;

  if (intersections.size() > 0) {
    // Dirty trick to get literally any flag from the intersections set
    MetadataFlag first_required = *(intersections.begin());

    for (const auto &v : metadataMap[first_required]) {
      const auto &m = v->metadata();
      // TODO(JMM): Note that AnyFlagsSet returns FALSE if the set of flags
      // it's asked about is empty.  Not sure that's desired
      // behaviour, but whatever, let's just guard against edge cases
      // here.
      if (m.AllFlagsSet(intersections) &&
          !(check_excludes && m.AnyFlagsSet(exclusions)) &&
          (unions.empty() || m.AnyFlagsSet(unions))) {
        // TODO(JMM): When dense sparse packing is moved to Parthenon
        // develop we need an extra check for IsAllocated here.
        out.insert(v);
      }
    }
  } else { // unions.size() > 0.
    for (const auto &f : unions) {
      for (const auto &v : metadataMap[f]) {
        // we know intersections.size == 0
        if (!(check_excludes && (v->metadata()).AnyFlagsSet(exclusions))) {
          // TODO(JMM): see above regarding IsAllocated()
          out.insert(v);
        }
      }
    }
  }
  return out;
}
} // namespace MetadataUtils

KOKKOS_INLINE_FUNCTION constexpr auto TopologicalTypeToMetaData(TopologicalType tt) {
  using TT = TopologicalType;
  if (tt == TT::Face) {
    return Metadata::Face;
  } else if (tt == TT::Edge) {
    return Metadata::Edge;
  } else if (tt == TT::Node) {
    return Metadata::Node;
  }
  return Metadata::Cell;
}
} // namespace parthenon

template <>
struct std::hash<parthenon::MetadataFlag> {
  std::size_t operator()(const parthenon::MetadataFlag &flag) const {
    return flag.Flag();
  }
};

#endif // INTERFACE_METADATA_HPP_
