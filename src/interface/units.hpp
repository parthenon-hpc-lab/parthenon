// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details.

#ifndef INTERFACE_UNITS_HPP_
#define INTERFACE_UNITS_HPP_

#include <array>
#include <cmath>
#include <optional>
#include <utility>

#include "utils/error_checking.hpp"

namespace parthenon {

// SI base exponents in openPMD unitDimension order (L, M, T, I, theta, N, J).
// https://github.com/openPMD/openPMD-standard/blob/1.1.0/STANDARD.md#unit-systems-and-dimensionality
using UnitDimensions = std::array<double, 7>;

struct UnitSpec {
  static UnitSpec Physical(UnitDimensions dimensions,
                           std::optional<double> unit_si = std::nullopt) {
    return {dimensions, unit_si};
  }
  static UnitSpec Ignore() { return {}; }

  std::optional<UnitDimensions> dimensions; // empty for an explicit Ignore
  std::optional<double> unit_si;            // SI units per stored code unit
};

class UnitSystem {
 public:
  using Scales = std::array<std::optional<double>, UnitDimensions{}.size()>;

  explicit UnitSystem(Scales to_si) : to_si_(std::move(to_si)) {
    for (const auto &scale : to_si_) {
      PARTHENON_REQUIRE_THROWS(!scale || (std::isfinite(*scale) && *scale > 0),
                               "Unit system base scales must be finite and positive");
    }
  }

  static UnitSystem SI() { return UnitSystem({1., 1., 1., 1., 1., 1., 1.}); }

  const Scales &GetScales() const { return to_si_; }

 private:
  Scales to_si_;
};

} // namespace parthenon

#endif // INTERFACE_UNITS_HPP_
