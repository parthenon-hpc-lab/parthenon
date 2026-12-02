//========================================================================================
// (C) (or copyright) 2021-2026. Triad National Security, LLC. All rights reserved.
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

#ifndef BASIC_TYPES_HPP_
#define BASIC_TYPES_HPP_

#include <limits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "config.hpp"

namespace parthenon {

// primitive type alias that allows code to run with either floats or doubles
#if SINGLE_PRECISION_ENABLED
using Real = float;
#ifdef MPI_PARALLEL
#define MPI_PARTHENON_REAL MPI_FLOAT
#endif
#else
using Real = double;
#ifdef MPI_PARALLEL
#define MPI_PARTHENON_REAL MPI_DOUBLE
#endif
#endif

using LocReal = double; // precision for location related variables

struct IndexRange {
  int s = 0; /// Starting Index (inclusive)
  int e = 0; /// Ending Index (inclusive)
  int size() const { return e - s + 1; }
  operator std::pair<int, int>() const { return {s, e}; }
};

// Enum speficying whether or not you requested a flux variable in
// GetVariablesByFlag type methods
// TODO(JMM): Is this the right place for this?
enum class FluxRequest { NoFlux, OnlyFlux, Any };

// needed for arrays dimensioned over grid directions
// enumerator type only used in Mesh::EnrollUserMeshGenerator()
// X0DIR time-like direction
// X1DIR x, r, etc...
// X2DIR y, theta, etc...
// X3DIR z, phi, etc...
enum CoordinateDirection { NODIR = -1, X0DIR = 0, X1DIR = 1, X2DIR = 2, X3DIR = 3 };
enum class BlockLocation { Left = 0, Center = 1, Right = 2 };
enum class TaskStatus { complete, incomplete, iterate, fail };

enum class AmrTag : int { derefine = -1, same = 0, refine = 1 };
enum class RefinementOp_t { Prolongation, Restriction, None };
enum class CellLevel : int { coarse = -1, same = 0, fine = 1 };
// JMM: Not clear this is the best place for this but it minimizes
// circular dependency nonsense.
constexpr int NUM_BNDRY_TYPES = 12;
enum class BoundaryType : int {
  local,
  nonlocal,
  any,
  flxcor_send,
  flxcor_recv,
  gmg_same,
  gmg_restrict_send,
  gmg_restrict_recv,
  gmg_prolongate_send,
  gmg_prolongate_recv,
  // Remesh channels connect blocks of the pre-remesh mesh (senders) to blocks of the
  // post-remesh mesh (receivers) that overlap them in space
  remesh_send,
  remesh_recv
};

inline constexpr bool IsRemeshTransfer(BoundaryType btype) {
  return btype == BoundaryType::remesh_send || btype == BoundaryType::remesh_recv;
}

// Number of values at the front of each communication buffer of btype that are sent
// even by a null send. Remesh transfers carry the derefinement count of the block and the
// sparse deallocation count of the variable.
inline constexpr int BufferMetadataSize(BoundaryType btype) {
  return IsRemeshTransfer(btype) ? 2 : 0;
}

// Largest BufferMetadataSize over all boundary types
inline constexpr int MaxBufferMetadataSize() {
  int max_size = 0;
  for (int b = 0; b < NUM_BNDRY_TYPES; ++b) {
    const int size = BufferMetadataSize(static_cast<BoundaryType>(b));
    if (size > max_size) max_size = size;
  }
  return max_size;
}

inline constexpr bool IsSender(BoundaryType btype) {
  if (btype == BoundaryType::flxcor_recv) return false;
  if (btype == BoundaryType::gmg_restrict_recv) return false;
  if (btype == BoundaryType::gmg_prolongate_recv) return false;
  if (btype == BoundaryType::remesh_recv) return false;
  return true;
}

inline constexpr bool IsReceiver(BoundaryType btype) {
  if (btype == BoundaryType::flxcor_send) return false;
  if (btype == BoundaryType::gmg_restrict_send) return false;
  if (btype == BoundaryType::gmg_prolongate_send) return false;
  if (btype == BoundaryType::remesh_send) return false;
  return true;
}

inline constexpr BoundaryType GetAssociatedReceiver(BoundaryType btype) {
  if (btype == BoundaryType::flxcor_send) return BoundaryType::flxcor_recv;
  if (btype == BoundaryType::gmg_restrict_send) return BoundaryType::gmg_restrict_recv;
  if (btype == BoundaryType::gmg_prolongate_send)
    return BoundaryType::gmg_prolongate_recv;
  if (btype == BoundaryType::remesh_send) return BoundaryType::remesh_recv;
  return btype;
}

inline constexpr BoundaryType GetAssociatedSender(BoundaryType btype) {
  if (btype == BoundaryType::flxcor_recv) return BoundaryType::flxcor_send;
  if (btype == BoundaryType::gmg_restrict_recv) return BoundaryType::gmg_restrict_send;
  if (btype == BoundaryType::gmg_prolongate_recv)
    return BoundaryType::gmg_prolongate_send;
  if (btype == BoundaryType::remesh_recv) return BoundaryType::remesh_send;
  return btype;
}

enum class GridType : int { none, leaf, two_level_composite };
class GridIdentifier {
  GridType type_ = GridType::none;
  int logical_level_ = 0; // Only meaningful for two_level_composite
  bool is_multigrid_ = false;
  int multigrid_level_ = 0; // Not always meaningful
  std::size_t block_coarsenings_ = 0;

 public:
  auto type() const { return type_; }
  auto logical_level() const { return logical_level_; }
  auto multigrid_level() const { return multigrid_level_; }
  auto block_coarsenings() const { return block_coarsenings_; }
  auto IsMultigrid() const { return is_multigrid_; }

  static GridIdentifier leaf() {
    auto out = GridIdentifier::leaf(-1, 0);
    out.is_multigrid_ = false;
    return out;
  }

  static GridIdentifier leaf(int multigrid_level, std::size_t block_coarsenings) {
    GridIdentifier out;
    out.type_ = GridType::leaf;
    out.logical_level_ = -1111;
    out.multigrid_level_ = multigrid_level;
    out.block_coarsenings_ = block_coarsenings;
    out.is_multigrid_ = true;
    return out;
  }

  static GridIdentifier none() {
    GridIdentifier out;
    return out;
  }

  static GridIdentifier two_level_composite(int multigrid_level, int logical_level,
                                            std::size_t block_coarsenings) {
    GridIdentifier out;
    out.type_ = GridType::two_level_composite;
    out.logical_level_ = logical_level;
    out.multigrid_level_ = multigrid_level;
    out.is_multigrid_ = true;
    out.block_coarsenings_ = block_coarsenings;
    return out;
  }

  std::string label() const {
    if (type_ == GridType::leaf) {
      return "GridType::leaf[" + std::to_string(block_coarsenings_) + "]";
    } else if (type_ == GridType::two_level_composite) {
      return "GridType::two_level_composite[" + std::to_string(logical_level_) + ", " +
             std::to_string(block_coarsenings_) + "]";
    }
    return "GridType::none";
  }
};
// Add a comparator so we can store in std::map
inline bool operator<(const GridIdentifier &lhs, const GridIdentifier &rhs) {
  if (lhs.type() != rhs.type()) return lhs.type() < rhs.type();
  if (lhs.block_coarsenings() != rhs.block_coarsenings())
    return lhs.block_coarsenings() < rhs.block_coarsenings();
  return lhs.logical_level() < rhs.logical_level();
}

// Enumeration for accessing spatial axes of a meshblock
enum class Axis { I = 0, J = 1, K = 2 };

// Enumeration for accessing a field on different locations of the grid:
// CC = cell center of (i, j, k)
// F1 = x-normal face at (i - 1/2, j, k)
// F2 = y-normal face at (i, j - 1/2, k)
// F3 = z-normal face at (i, j, k - 1/2)
// E1 = x-aligned edge at (i, j - 1/2, k - 1/2)
// E2 = y-aligned edge at (i - 1/2, j, k - 1/2)
// E3 = z-aligned edge at (i - 1/2, j - 1/2, k)
// NN = node at (i - 1/2, j - 1/2, k - 1/2)
//
// Some select topological elements around cell (i,j,k) with o corresponding
// to faces, x corresponding to edges, and + corresponding to nodes (the indices
// denote the array index of each element):
// clang-format off
//
//                      E1(i,j+1,k+1)
//              NN_+---------x---------+_NN(i+1,j+1,k+1)
//     (i,j+1,k+1)/|  F3(i,j,k+1)     /|
//               / |      |          / |
//           E2_x  |      o         x__|_E2(i+1,j,k+1)
//    (i,j,k+1)/   x         o     /   x___E3(i+1,j+1,k)
//            /    |         |___ /____|_F2(i,j+1,k)
//        NN_+---------x---------+_____|_NN(i+1,j,k+1)
// (i,j,k+1) |  o  |  E1         |  o__|____F1(i+1,j,k)
//        F1_|__|  +-(i,j,k+1)---|-----+______NN(i+1,j+1,k)
//   (i,j,k) |    /     F3(i,j,k)|    /
//        E3_x   /     o  |      x___/___E3(i+1,j,k)
//   (i,j,k) |  x      |  o      |  x______E2(i+1,j,k)
//        E2_|_/|    F2(i,j,k)   | /
//   (i,j,k) |/                  |/
//           +---------x---------+
//           NN        E1        NN
//           (i,j,k)   (i,j,k)   (i+1,j,k)
//
// clang-format on
// The values of the enumeration are chosen so we can do te % 3 to get
// the correct index for each type of element in Variable::data
enum class TopologicalElement : std::size_t {
  CC = 0,
  F1 = 3,
  F2 = 4,
  F3 = 5,
  E1 = 6,
  E2 = 7,
  E3 = 8,
  NN = 9
};
enum class TopologicalType { Cell, Face, Edge, Node };

KOKKOS_FORCEINLINE_FUNCTION
constexpr TopologicalType GetTopologicalType(TopologicalElement el) {
  using TE = TopologicalElement;
  using TT = TopologicalType;
  if (el == TE::CC) {
    return TT::Cell;
  } else if (el == TE::NN) {
    return TT::Node;
  } else if (el == TE::F1 || el == TE::F2 || el == TE::F3) {
    return TT::Face;
  } else {
    return TT::Edge;
  }
}

inline std::string TopologicalTypeToString(TopologicalType tt) {
  using TT = TopologicalType;
  if (tt == TT::Face) {
    return "face";
  } else if (tt == TT::Edge) {
    return "edge";
  } else if (tt == TT::Node) {
    return "node";
  }
  return "cell";
}

KOKKOS_INLINE_FUNCTION
constexpr std::size_t NumberOfTopologicalElements(TopologicalType tt) {
  using TT = TopologicalType;
  if (tt == TT::Face || tt == TT::Edge) {
    return 3;
  }
  return 1;
}

inline std::vector<TopologicalElement> GetTopologicalElements(TopologicalType tt) {
  using TE = TopologicalElement;
  using TT = TopologicalType;
  if (tt == TT::Node) return {TE::NN};
  if (tt == TT::Edge) return {TE::E1, TE::E2, TE::E3};
  if (tt == TT::Face) return {TE::F1, TE::F2, TE::F3};
  return {TE::CC};
}

KOKKOS_FORCEINLINE_FUNCTION
constexpr TopologicalElement GetTopologicalElementInDir(const TopologicalType tt,
                                                        const std::size_t d) {
  using TE = TopologicalElement;
  using TT = TopologicalType;
  if (tt == TT::Cell) return TE::CC;
  if (tt == TT::Node) return TE::NN;
  const std::size_t start = static_cast<std::size_t>((tt == TT::Face) ? TE::F1 : TE::E1);
  return static_cast<TE>(start + d);
}
KOKKOS_FORCEINLINE_FUNCTION
TopologicalElement GetTopologicalElementInDir(const TopologicalType tt,
                                              const CoordinateDirection DIR) {
  return GetTopologicalElementInDir(tt, static_cast<std::size_t>(DIR - 1));
}

using TE = TopologicalElement;
// Returns one if the I coordinate of el is offset from the zone center coordinates,
// and zero otherwise
inline constexpr int TopologicalOffsetI(TE el) {
  return (el == TE::F1 || el == TE::E2 || el == TE::E3 || el == TE::NN);
}
inline constexpr int TopologicalOffsetJ(TE el) {
  return (el == TE::F2 || el == TE::E3 || el == TE::E1 || el == TE::NN);
}
inline constexpr int TopologicalOffsetK(TE el) {
  return (el == TE::F3 || el == TE::E2 || el == TE::E1 || el == TE::NN);
}

// Returns wether or not topological element containee is a boundary of
// topological element container
inline constexpr bool IsSubmanifold(TopologicalElement containee,
                                    TopologicalElement container) {
  if (container == TE::CC) {
    return containee != TE::CC;
  } else if (container == TE::F1) {
    return containee == TE::E2 || containee == TE::E3 || containee == TE::NN;
  } else if (container == TE::F2) {
    return containee == TE::E3 || containee == TE::E1 || containee == TE::NN;
  } else if (container == TE::F3) {
    return containee == TE::E1 || containee == TE::E2 || containee == TE::NN;
  } else if (container == TE::E3) {
    return containee == TE::NN;
  } else if (container == TE::E2) {
    return containee == TE::NN;
  } else if (container == TE::E1) {
    return containee == TE::NN;
  } else if (container == TE::NN) {
    return false;
  } else {
    return false;
  }
}
struct SimTime {
  SimTime() = default;
  SimTime(const Real tstart, const Real tstop, const int nmax, const int ncurr,
          const int nout, const int nout_mesh,
          const Real dt_in = std::numeric_limits<Real>::max())
      : start_time(tstart), time(tstart), tlim(tstop), dt(dt_in), ncycle(ncurr),
        nlim(nmax), ncycle_out(nout), ncycle_out_mesh(nout_mesh) {}
  // beginning time, current time, maximum time, time step
  Real start_time, time, tlim, dt;
  // current cycle number, maximum number of cycles, cycles between diagnostic output
  int ncycle, nlim, ncycle_out, ncycle_out_mesh;

  bool KeepGoing() { return ((time < tlim) && (nlim < 0 || ncycle < nlim)); }
};

template <typename T>
using Dictionary = std::unordered_map<std::string, T>;

template <typename T>
using Triple_t = std::tuple<T, T, T>;
} // namespace parthenon

namespace Kokkos {
// this specialization is needed for AmrTags to be used as the type in a
// Kokkos::ScatterView
template <>
struct reduction_identity<parthenon::AmrTag> {
  using AmrTag = parthenon::AmrTag;
  KOKKOS_FORCEINLINE_FUNCTION constexpr static AmrTag max() { return AmrTag::derefine; }
  KOKKOS_FORCEINLINE_FUNCTION constexpr static AmrTag min() { return AmrTag::refine; }
};
} // namespace Kokkos

#endif // BASIC_TYPES_HPP_
