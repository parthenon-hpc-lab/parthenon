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

#ifndef UTILS_DISPATCH_HPP_
#define UTILS_DISPATCH_HPP_

#include <type_traits>

namespace parthenon {

// Call f with std::integral_constant<int, ndim>, so that f can use the number of
// dimensions as a template parameter. ndim is 1, 2 or 3.
template <class F>
void DispatchNDim(const int ndim, const F &f) {
  if (ndim == 1) {
    f(std::integral_constant<int, 1>());
  } else if (ndim == 2) {
    f(std::integral_constant<int, 2>());
  } else {
    f(std::integral_constant<int, 3>());
  }
}

// Call f with std::true_type or std::false_type, so that f can use the flag as a template
// parameter
template <class F>
void DispatchBool(const bool flag, const F &f) {
  if (flag) {
    f(std::true_type());
  } else {
    f(std::false_type());
  }
}

} // namespace parthenon

#endif // UTILS_DISPATCH_HPP_
