//========================================================================================
// (C) (or copyright) 2021-2024. Triad National Security, LLC. All rights reserved.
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
#ifndef INTERFACE_SWARM_DEVICE_CONTEXT_HPP_
#define INTERFACE_SWARM_DEVICE_CONTEXT_HPP_

#include <cstdio>

#include "coordinates/coordinates.hpp"
#include "coordinates/physical_coordinates.hpp"
#include "utils/utils.hpp"

namespace parthenon {

struct SwarmKey {
  KOKKOS_INLINE_FUNCTION
  SwarmKey() {}
  KOKKOS_INLINE_FUNCTION
  SwarmKey(const int cell_idx_1d, const int swarm_idx_1d)
      : sort_idx_(cell_idx_1d), swarm_idx_(swarm_idx_1d) {}

  int sort_idx_;
  int swarm_idx_;
};

struct SwarmKeyComparator {
  KOKKOS_INLINE_FUNCTION
  bool operator()(const SwarmKey &s1, const SwarmKey &s2) {
    return s1.sort_idx_ < s2.sort_idx_;
  }
};

#ifdef PARTHENON_ENABLE_PHYSICAL_COORDINATES
struct PhysicalParticleLocator {
  geometry::PhysicalCoordinatesView positions;
  IndexRange ib, jb, kb;
  int ndim;

  // The input cell is a hint in (i,j,k) order. On success it identifies a containing
  // interior cell and logical holds coordinates in that cell's unit cube.
  KOKKOS_INLINE_FUNCTION bool Locate(const geometry::Point &position,
                                     Kokkos::Array<int, 3> &cell,
                                     geometry::Point &logical) const {
    if (ndim == 3) return Locate<3>(position, cell, logical);
    if (ndim == 2) return Locate<2>(position, cell, logical);
    return Locate<1>(position, cell, logical);
  }

  KOKKOS_INLINE_FUNCTION int Daughter(const geometry::Point &position) const {
    Kokkos::Array<int, 3> cell{-1, -1, -1};
    geometry::Point logical;
    if (!Locate(position, cell, logical)) return -1;
    const auto [i, j, k] = cell;
    const int x = (i - ib.s) + logical[0] > Real{0.5} * (ib.e - ib.s + 1);
    const int y = ndim >= 2 && (j - jb.s) + logical[1] > Real{0.5} * (jb.e - jb.s + 1);
    const int z = ndim == 3 && (k - kb.s) + logical[2] > Real{0.5} * (kb.e - kb.s + 1);
    return x + 2 * y + 4 * z;
  }

 private:
  template <int Dim>
  KOKKOS_INLINE_FUNCTION bool Locate(const geometry::Point &position,
                                     Kokkos::Array<int, 3> &cell,
                                     geometry::Point &logical) const {
    const auto [i0, j0, k0] = cell;
    if (i0 >= ib.s && i0 <= ib.e && j0 >= jb.s && j0 <= jb.e && k0 >= kb.s &&
        k0 <= kb.e && positions.LogicalPoint<Dim>(k0, j0, i0, position, logical))
      return true;
    for (int k = kb.s; k <= kb.e; ++k)
      for (int j = jb.s; j <= jb.e; ++j)
        for (int i = ib.s; i <= ib.e; ++i)
          if (positions.LogicalPoint<Dim>(k, j, i, position, logical)) {
            cell = {i, j, k};
            return true;
          }
    return false;
  }
};

struct PhysicalParticleNeighbor {
  PhysicalParticleLocator locator;
  geometry::PhysicalPeriodicImage image;
};
#endif

// TODO(BRR) Template this class on coordinates/pass appropriate additional args to e.g.
// coords_.CellWidthFA()
class SwarmDeviceContext {
 public:
  KOKKOS_FUNCTION
  bool IsActive(int n) const { return mask_(n); }

  KOKKOS_FUNCTION
  bool IsOnCurrentMeshBlock(int n) const { return block_index_(n) == this_block_; }

  KOKKOS_FUNCTION
  void MarkParticleForRemoval(int n) const { marked_for_removal_(n) = true; }

  KOKKOS_FUNCTION
  bool IsMarkedForRemoval(const int n) const { return marked_for_removal_(n); }

  // TODO(BRR) This logic will change for non-uniform cartesian meshes
  KOKKOS_INLINE_FUNCTION
  int GetNeighborBlockIndex(const int &n, const double &x, const double &y,
                            const double &z, bool &is_on_current_mesh_block) const {
    int i = static_cast<int>(std::floor((x - x_min_) / ((x_max_ - x_min_) / 2.))) + 1;
    int j = static_cast<int>(std::floor((y - y_min_) / ((y_max_ - y_min_) / 2.))) + 1;
    int k = static_cast<int>(std::floor((z - z_min_) / ((z_max_ - z_min_) / 2.))) + 1;

    // Particle is on neither this block nor a neighboring block
    if (i < 0 || i > 3 || ((j < 0 || j > 3) && ndim_ > 1) ||
        ((k < 0 || k > 3) && ndim_ > 2)) {
      Kokkos::printf("[%i] k = %i j = %i i = %i\n", n, k, j, i);
      Kokkos::printf("x = %e [%e %e]\n", x, x_min_, x_max_);
      Kokkos::printf("y = %e [%e %e]\n", y, y_min_, y_max_);
      Kokkos::printf("z = %e [%e %e]\n", z, z_min_, z_max_);
      PARTHENON_FAIL("Particle neighbor indices out of bounds; particle has somehow "
                     "moved beyond the halo of adjacent blocks which is not permitted.");
    }

    // Ignore k,j indices as necessary based on problem dimension
    if (ndim_ == 1) {
      block_index_(n) = neighbor_indices_(1, 1, i);
    } else if (ndim_ == 2) {
      block_index_(n) = neighbor_indices_(1, j, i);
    } else {
      block_index_(n) = neighbor_indices_(k, j, i);
    }

    is_on_current_mesh_block = (block_index_(n) == this_block_);

    return block_index_(n);
  }

  KOKKOS_INLINE_FUNCTION
  int GetMyRank() const { return my_rank_; }

  // TODO(BRR) This logic will change for non-uniform cartesian meshes
  KOKKOS_INLINE_FUNCTION
  void Xtoijk(const Real &x, const Real &y, const Real &z, int &i, int &j, int &k) const {
    i = static_cast<int>(
            std::floor((x - x_min_) / coords_.Dx<CoordinateDirection::X1DIR>())) +
        ib_s_;
    j = (ndim_ > 1) ? static_cast<int>(std::floor(
                          (y - y_min_) / coords_.Dx<CoordinateDirection::X2DIR>())) +
                          jb_s_
                    : jb_s_;
    k = (ndim_ > 2) ? static_cast<int>(std::floor(
                          (z - z_min_) / coords_.Dx<CoordinateDirection::X3DIR>())) +
                          kb_s_
                    : kb_s_;
  }

  KOKKOS_INLINE_FUNCTION
  int GetParticleCountPerCell(const int k, const int j, const int i) const {
    return cell_sorted_number_(k, j, i);
  }

  KOKKOS_INLINE_FUNCTION
  int GetFullIndex(const int k, const int j, const int i, const int n) const {
    PARTHENON_DEBUG_REQUIRE(n < cell_sorted_number_(k, j, i),
                            "Particle index out of range!");
    return cell_sorted_(cell_sorted_begin_(k, j, i) + n).swarm_idx_;
  }

  KOKKOS_INLINE_FUNCTION
  const auto &GetCoords() const { return coords_; }

  // private:
  int ib_s_;
  int jb_s_;
  int kb_s_;
  Real x_min_;
  Real x_max_;
  Real y_min_;
  Real y_max_;
  Real z_min_;
  Real z_max_;
  Real x_min_global_;
  Real x_max_global_;
  Real y_min_global_;
  Real y_max_global_;
  Real z_min_global_;
  Real z_max_global_;
  ParArray1D<bool> mask_;
  ParArray1D<bool> marked_for_removal_;
  ParArrayND<int> block_index_;
  ParArrayND<int> neighbor_indices_; // 4x4x4 array of possible block AMR regions
  ParArray1D<SwarmKey> cell_sorted_;
  ParArray1D<SwarmKey> buffer_sorted_;
  ParArrayND<int> cell_sorted_begin_;
  ParArrayND<int> cell_sorted_number_;
  int ndim_;
  friend class Swarm;
  constexpr static int this_block_ = -1; // Mirrors definition in Swarm class
  constexpr static int no_block_ = -2;   // Mirrors definition in Swarm class
  int my_rank_;
  Coordinates_t coords_;
};

} // namespace parthenon

#endif // INTERFACE_SWARM_DEVICE_CONTEXT_HPP_
