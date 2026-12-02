//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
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

#include <functional>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "mesh/forest/logical_location.hpp"
#include "mesh/mesh_layout.hpp"

using parthenon::GidRange;
using parthenon::LogicalLocation;
using parthenon::MeshLayoutOverlap;

namespace {
// Replace the block at index i of locs by its (2D) daughters, keeping forest order
std::vector<LogicalLocation> Refine(std::vector<LogicalLocation> locs, int i) {
  const auto daughters = locs[i].GetDaughters(2);
  locs.erase(locs.begin() + i);
  locs.insert(locs.begin() + i, daughters.begin(), daughters.end());
  return locs;
}

bool Equal(const GidRange &range, int first, int count) {
  return range.first == first && range.count == count;
}
} // namespace

TEST_CASE("MeshLayoutOverlap relates old and new blocks", "[MeshLayout]") {
  // A single tree refined once: gids 0-3 are the daughters of the root
  const std::vector<LogicalLocation> base = Refine({LogicalLocation(0, 0, 0, 0, 0)}, 0);

  GIVEN("an unchanged mesh") {
    const MeshLayoutOverlap overlap(base, base);
    for (int gid = 0; gid < 4; ++gid) {
      REQUIRE(Equal(overlap.OldGids(gid), gid, 1));
      REQUIRE(Equal(overlap.NewGids(gid), gid, 1));
      REQUIRE(overlap.SameOldGid(gid) == gid);
      REQUIRE(overlap.SameNewGid(gid) == gid);
      REQUIRE(!overlap.IsRefined(gid));
    }
  }

  // Old gid 1 is refined into new gids 1-4, so old gids 2 and 3 become new gids 5 and 6
  const auto refined = Refine(base, 1);

  GIVEN("a mesh with one block refined") {
    const MeshLayoutOverlap overlap(base, refined);
    REQUIRE(Equal(overlap.NewGids(0), 0, 1));
    REQUIRE(Equal(overlap.NewGids(1), 1, 4));
    REQUIRE(Equal(overlap.NewGids(2), 5, 1));
    REQUIRE(Equal(overlap.NewGids(3), 6, 1));
    REQUIRE(overlap.SameNewGid(1) == -1);
    REQUIRE(overlap.SameNewGid(2) == 5);
    for (int nn = 1; nn < 5; ++nn) {
      REQUIRE(Equal(overlap.OldGids(nn), 1, 1));
      REQUIRE(overlap.SameOldGid(nn) == -1);
      REQUIRE(overlap.IsRefined(nn));
    }
    REQUIRE(overlap.SameOldGid(6) == 3);
    REQUIRE(!overlap.IsRefined(6));
  }

  GIVEN("a mesh with a full set of siblings derefined") {
    const MeshLayoutOverlap overlap(refined, base);
    REQUIRE(Equal(overlap.OldGids(1), 1, 4));
    REQUIRE(overlap.SameOldGid(1) == -1);
    REQUIRE(!overlap.IsRefined(1));
    for (int on = 1; on < 5; ++on) {
      REQUIRE(Equal(overlap.NewGids(on), 1, 1));
      REQUIRE(overlap.SameNewGid(on) == -1);
    }
    REQUIRE(Equal(overlap.OldGids(2), 5, 1));
    REQUIRE(overlap.SameOldGid(3) == 6);
  }

  GIVEN("a two-tree forest, refining one tree and derefining the other") {
    const LogicalLocation root0(0, 0, 0, 0, 0), root1(1, 0, 0, 0, 0);
    // Old: tree 0 unrefined, then the four daughters of tree 1 (gids 1-4)
    const auto old_locs = Refine({root0, root1}, 1);
    // New: the four daughters of tree 0 (gids 0-3), then tree 1 unrefined
    const auto new_locs = Refine({root0, root1}, 0);
    const MeshLayoutOverlap overlap(old_locs, new_locs);
    REQUIRE(Equal(overlap.NewGids(0), 0, 4));
    for (int nn = 0; nn < 4; ++nn) {
      REQUIRE(Equal(overlap.OldGids(nn), 0, 1));
      REQUIRE(overlap.IsRefined(nn));
    }
    REQUIRE(Equal(overlap.OldGids(4), 1, 4));
    REQUIRE(!overlap.IsRefined(4));
    for (int on = 1; on < 5; ++on)
      REQUIRE(Equal(overlap.NewGids(on), 4, 1));
  }

  GIVEN("invalid inputs") {
    THEN("blocks out of forest order are rejected") {
      auto swapped = base;
      std::swap(swapped[1], swapped[2]);
      REQUIRE_THROWS(MeshLayoutOverlap(base, swapped));
    }
    THEN("refining a block by two levels at once is rejected") {
      REQUIRE_THROWS(MeshLayoutOverlap(base, Refine(refined, 1)));
    }
    THEN("meshes that don't cover the same domain are rejected") {
      const std::vector<LogicalLocation> partial(base.begin(), base.begin() + 3);
      REQUIRE_THROWS(MeshLayoutOverlap(base, partial));
    }
  }
}

TEST_CASE("LogicalLocation hash includes the tree and level", "[MeshLayout]") {
  const std::hash<LogicalLocation> hash;
  const LogicalLocation loc(0, 1, 1, 0, 0);
  REQUIRE(hash(loc) == hash(LogicalLocation(0, 1, 1, 0, 0)));
  // A block shares its Morton number with its first daughter
  REQUIRE(hash(loc) != hash(loc.GetDaughter(0, 0, 0)));
  // The same Morton number on a different tree
  REQUIRE(hash(loc) != hash(LogicalLocation(1, 1, 1, 0, 0)));
}
