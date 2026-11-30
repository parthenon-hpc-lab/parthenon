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
// [This code was generated with the help of generative AI]
#ifndef EXAMPLE_POISSON_GMG_ELEMENT_POISSON_PACKAGE_HPP_
#define EXAMPLE_POISSON_GMG_ELEMENT_POISSON_PACKAGE_HPP_

#include <memory>
#include <string>

#include <parthenon/package.hpp>

#include "element_poisson_equation.hpp"
#include "poisson_package.hpp"

namespace poisson_package {
using namespace parthenon::package::prelude;

using ElementEq = ElementPoissonEquation<u>;

// Set up the poisson package for u on faces, edges or nodes (poisson/element = face,
// edge or node), which solves ElementEq rather than PoissonEquation
std::shared_ptr<StateDescriptor> InitializeElement(ParameterInput *pin,
                                                   const std::string &element);

// Set u and exact to u_exact
void ElementProblemGenerator(MeshData<Real> *md);

// Store exact - u in exact on the interior elements
TaskStatus StoreElementError(std::shared_ptr<MeshData<Real>> &md);

} // namespace poisson_package

#endif // EXAMPLE_POISSON_GMG_ELEMENT_POISSON_PACKAGE_HPP_
