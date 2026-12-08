# ========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2020 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2021-2026. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================

# This file was made in part with generative AI.

import os
import re
import sys

import utils.test_case

sys.dont_write_bytecode = True


_ELEMENT_INPUT = "parthinput.element_poisson"
_RES128 = [
    "parthenon/mesh/nx1=128",
    "parthenon/mesh/nx2=128",
    "parthenon/meshblock/nx1=32",
    "parthenon/meshblock/nx2=32",
]
_RES3D = [
    "parthenon/mesh/nx1=32",
    "parthenon/mesh/nx2=32",
    "parthenon/mesh/nx3=32",
    "parthenon/meshblock/nx3=16",
]
# Pure MG does not converge on AMR grids without base block coarsening, since the
# composite levels then have no fine-coarse correction
_AMR = [
    "parthenon/mesh/refinement=static",
    "parthenon/static_refinement0/x1min=-0.6",
    "parthenon/static_refinement0/x1max=0.1",
    "parthenon/static_refinement0/x2min=-0.4",
    "parthenon/static_refinement0/x2max=0.3",
    "parthenon/static_refinement0/level=2",
    "parthenon/mesh/base_block_coarsenings=1",
]
# rhs = u_exact on non-owned shared elements covered by a finer neighbor is not
# consistent with the owned elements, which must not stall the solver. The solution is
# not known, so the error is not checked.
_AMR_INCONSISTENT_RHS = (
    ["poisson/use_exact_rhs=false"]
    + _AMR[:-1]
    + ["parthenon/mesh/base_block_coarsenings=0"]
)

# u = 0 on the boundary, held by FixedFace on the elements on it
_DIRICHLET = ["poisson/boundary=dirichlet"] + [
    f"parthenon/mesh/{side}x{d}_bc=outflow" for d in (1, 2) for side in ("i", "o")
]
_DIRICHLET3D = _DIRICHLET + [
    f"parthenon/mesh/{side}x3_bc=outflow" for side in ("i", "o")
]

# Owned elements on the 2D AMR grid, which has 25600 cells. With V nodes, E edges of the
# 2D cells (x1 and x2 faces or x1 and x2 edges) and C cells, faces = E + C and
# edges = E + V, and V - E + C is 0 for periodic and 1 for Dirichlet boundaries.
_AMR_OWNED = {"face": 76992, "edge": 77184, "node": 25792}
_AMR_DIRICHLET_OWNED = {"face": 77168, "edge": 77537, "node": 25969}


def _element_cases(element):
    # Owned elements per cell of a periodic uniform grid, and on uniform Dirichlet grids
    per_cell = 1 if element == "node" else 3
    if element == "face":
        dirichlet64 = 65 * 64 + 64 * 65 + 64**2
        dirichlet32 = 3 * 33 * 32**2
    elif element == "edge":
        dirichlet64 = 64 * 65 + 65 * 64 + 65**2
        dirichlet32 = 3 * 32 * 33**2
    else:
        dirichlet64 = 65**2
        dirichlet32 = 33**3

    def case(name, args, max_iterations, owned, max_final_error=1.0e-10):
        return dict(
            name=f"{element}, {name}",
            input=_ELEMENT_INPUT,
            args=[f"poisson/element={element}"] + args,
            max_iterations=max_iterations,
            owned_elements=owned,
            max_final_error=max_final_error,
        )

    cases = [
        case("MG, uniform 64^2", ["poisson/solver=MG"], 16, per_cell * 64**2),
        case(
            "MG-BiCGSTAB, uniform 32^3",
            ["poisson/solver=BiCGSTAB"] + _RES3D,
            13,
            per_cell * 32**3,
        ),
        case(
            "MG-BiCGSTAB, AMR, base block coarsening",
            ["poisson/solver=BiCGSTAB"] + _AMR,
            22,
            _AMR_OWNED[element],
        ),
        case(
            "MG-BiCGSTAB, AMR, no base block coarsening, rhs = u_exact",
            ["poisson/solver=BiCGSTAB"] + _AMR_INCONSISTENT_RHS,
            25,
            _AMR_OWNED[element],
            max_final_error=float("inf"),
        ),
        case(
            "MG, AMR, base block coarsening, Dirichlet",
            ["poisson/solver=MG"] + _AMR + _DIRICHLET,
            20,
            _AMR_DIRICHLET_OWNED[element],
        ),
        case(
            "MG-BiCGSTAB, uniform 32^3, Dirichlet",
            ["poisson/solver=BiCGSTAB"] + _RES3D + _DIRICHLET3D,
            13,
            dirichlet32,
        ),
    ]
    # Block Gauss-Seidel with the couplings. The blocks sharing an element each update
    # their copy, except where a finer block shares it.
    bgs = [
        "poisson/solver_params/presmoother=BlockGS",
        "poisson/solver_params/postsmoother=BlockGS",
    ]
    ol1 = ["poisson/solver_params/block_overlap=1"]
    sym = ["poisson/solver_params/symmetric_couplings=true"]
    bgs_its = {
        "face": (23, 11, 23),
        "edge": (14, 9, 18),
        "node": (10, 8, 18),
    }[element]
    cases += [
        case(
            "MG, couplings, AMR, base block coarsening",
            ["poisson/solver=MG", "poisson/solver_params/use_couplings=true"] + _AMR,
            15,
            _AMR_OWNED[element],
        ),
        case(
            "MG, BlockGS, uniform 64^2",
            ["poisson/solver=MG"] + bgs,
            bgs_its[0],
            per_cell * 64**2,
        ),
        case(
            "MG, BlockGS, overlap 1, uniform 64^2",
            ["poisson/solver=MG"] + bgs + ol1,
            bgs_its[1],
            per_cell * 64**2,
        ),
        case(
            "MG, BlockGS, overlap 1, symmetric couplings, uniform 64^2",
            ["poisson/solver=MG"] + bgs + ol1 + sym,
            bgs_its[1],
            per_cell * 64**2,
        ),
        case(
            "MG, BlockGS, overlap 1, AMR, base block coarsening, Dirichlet",
            ["poisson/solver=MG"] + _AMR + _DIRICHLET + bgs + ol1,
            bgs_its[2],
            _AMR_DIRICHLET_OWNED[element],
        ),
        case(
            "MG-BiCGSTAB, BlockGS, overlap 1, uniform 32^3, Dirichlet",
            ["poisson/solver=BiCGSTAB"] + _RES3D + _DIRICHLET3D + bgs + ol1,
            9,
            dirichlet32,
        ),
    ]
    if element == "face":
        # The iteration counts of the 64^2 and 128^2 cases should be the same
        cases += [
            case("MG, uniform 128^2", ["poisson/solver=MG"] + _RES128, 16, 3 * 128**2),
            case("MG-CG, uniform 64^2", ["poisson/solver=CG"], 12, 3 * 64**2),
            case(
                "MG-BiCGSTAB, uniform 64^2", ["poisson/solver=BiCGSTAB"], 13, 3 * 64**2
            ),
            case(
                "MG, uniform 64^2, Dirichlet",
                ["poisson/solver=MG"] + _DIRICHLET,
                16,
                dirichlet64,
            ),
        ]
    else:
        cases.append(
            case(
                "MG, uniform 64^2, Dirichlet",
                ["poisson/solver=MG"] + _DIRICHLET,
                16,
                dirichlet64,
            )
        )
    return cases


class TestCase(utils.test_case.TestCaseAbs):
    def __init__(self):
        # Add new input files here as needed. Cell-centered cases solve the variable
        # coefficient Poisson equation. Face, edge and node cases solve
        # (1 - Laplacian) u = rhs and also check the iteration count and the number of
        # owned elements, which counts each element shared between blocks once.
        #
        # The first input should also be the default --driver_input passed from
        # CMake, since the harness validates that path before Prepare() runs.
        self.cases = [
            {
                "name": "GMG, No Flux Correction, AMR, no base block coarsening, D_all=1",
                "input": "parthinput.poisson",
                "max_final_error": 1.0e-12,
                "min_final_error": 0.0,
            },
            {
                "name": "GMG, Flux Correction, AMR, base block coarsening, D_all=1",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=1",
                    "poisson/flux_correct=true",
                ],
                "max_final_error": 1.0e-12,
                "min_final_error": 0.0,
            },
            {
                "name": "MG-BiCSTAB, Flux Correction, AMR, base block coarsening, D_all=1",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=1",
                    "poisson/flux_correct=true",
                    "poisson/solver=BiCGSTAB",
                ],
                "max_final_error": 1.0e-10,
                "min_final_error": 0.0,
            },
            {
                "name": "MG-BiCSTAB, Flux Correction, AMR, base block coarsening, D_interior=1e5",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=1",
                    "poisson/flux_correct=true",
                    "poisson/solver=BiCGSTAB",
                    "poisson/interior_D=1e5",
                ],
                "max_final_error": 1.0e-10,
                "min_final_error": 0.0,
            },
            {
                "name": "GMG, Flux Correction, AMR, base block coarsening, D_all=1, coalesced comms",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=1",
                    "poisson/flux_correct=true",
                    "parthenon/mesh/do_coalesced_comms=true",
                ],
                "max_final_error": 1.0e-12,
                "min_final_error": 0.0,
            },
            {
                "name": "MG-BiCSTAB, Flux Correction, AMR, base block coarsening, D_all=1, coalesced comms",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=1",
                    "poisson/flux_correct=true",
                    "poisson/solver=BiCGSTAB",
                    "parthenon/mesh/do_coalesced_comms=true",
                ],
                "max_final_error": 1.0e-10,
                "min_final_error": 0.0,
            },
            {
                # Flux corrections are communicated between ranks on GMG levels
                "name": "GMG, Flux Correction, AMR, 2 base block coarsenings, D_all=1, coalesced comms",
                "input": "parthinput.poisson",
                "args": [
                    "parthenon/mesh/base_block_coarsenings=2",
                    "poisson/flux_correct=true",
                    "parthenon/mesh/do_coalesced_comms=true",
                ],
                "max_final_error": 1.0e-12,
                "min_final_error": 0.0,
            },
        ]
        # Smoothers on the rows of A found by probing Ax. The flux corrected leaf grid
        # can not be probed, so BlockGS sweeps through Ax there.
        bgs = [
            "poisson/solver_params/presmoother=BlockGS",
            "poisson/solver_params/postsmoother=BlockGS",
        ]
        ol1 = ["poisson/solver_params/block_overlap=1"]
        # Only the upper couplings stored. Ghosts whose lower neighbor is held by a block
        # on another level are not updated, which can cost an iteration on AMR grids.
        sym = ["poisson/solver_params/symmetric_couplings=true"]

        def bbc(n):
            return [f"parthenon/mesh/base_block_coarsenings={n}"]

        fc = ["poisson/flux_correct=true"]
        bicg = ["poisson/solver=BiCGSTAB"]
        for name, args, max_iterations, max_final_error in [
            (
                "GMG, coupling SRJ1 pre / SRJ2 post, AMR, base block coarsening",
                bbc(1) + ["poisson/solver_params/use_couplings=true"],
                25,
                1.0e-12,
            ),
            ("GMG, BlockGS, AMR, base block coarsening", bbc(1) + bgs, 20, 1.0e-12),
            (
                "GMG, BlockGS overlap 1, AMR, no base block coarsening",
                bgs + ol1,
                10,
                1.0e-12,
            ),
            (
                "GMG, BlockGS overlap 1, AMR, base block coarsening",
                bbc(1) + bgs + ol1,
                17,
                1.0e-12,
            ),
            (
                "GMG, BlockGS overlap 1, symmetric couplings, AMR, no base block coarsening",
                bgs + ol1 + sym,
                10,
                1.0e-12,
            ),
            (
                "GMG, BlockGS overlap 1, symmetric couplings, AMR, base block coarsening",
                bbc(1) + bgs + ol1 + sym,
                17,
                1.0e-12,
            ),
            (
                "GMG, BlockGS overlap 1, AMR, 2 base block coarsenings, coalesced comms",
                bbc(2) + bgs + ol1 + ["parthenon/mesh/do_coalesced_comms=true"],
                18,
                1.0e-12,
            ),
            (
                "GMG, BlockGS, Flux Correction, AMR, base block coarsening",
                bbc(1) + fc + bgs,
                22,
                1.0e-12,
            ),
            (
                "MG-BiCGSTAB, BlockGS, Flux Correction, AMR, base block coarsening",
                bbc(1) + fc + bicg + bgs,
                11,
                1.0e-10,
            ),
            (
                "MG-BiCGSTAB, BlockGS overlap 1, Flux Correction, AMR, base block coarsening",
                bbc(1) + fc + bicg + bgs + ol1,
                11,
                1.0e-10,
            ),
        ]:
            self.cases.append(
                {
                    "name": name,
                    "input": "parthinput.poisson",
                    "args": args,
                    "max_iterations": max_iterations,
                    "max_final_error": max_final_error,
                    "min_final_error": 0.0,
                }
            )
        for element in ("face", "edge", "node"):
            self.cases += _element_cases(element)

    def Prepare(self, parameters, step):
        case = self.cases[step - 1]
        parameters.driver_input_path = os.path.join(parameters.test_path, case["input"])
        parameters.driver_cmd_line_args = list(case.get("args", []))
        return parameters

    def Analyse(self, parameters):
        success = True

        cycle_line_re = re.compile(
            r"^\s*\d+\s+[0-9.eE+\-]+(?:\s+[0-9.eE+\-]+)?\s*$", re.MULTILINE
        )
        owned_re = re.compile(r"Owned elements:\s*([0-9]+)")
        final_error_re = re.compile(r"Final rms error:\s*([0-9.eE+\-]+)")

        for case, stdout in zip(self.cases, parameters.stdouts):
            case_success = True
            name = case["name"]
            text = stdout.decode("utf-8", errors="replace")

            # Check that at least one, and at most max_iterations, cycle / iteration
            # lines were printed.
            iterations = len(cycle_line_re.findall(text))
            max_iterations = case.get("max_iterations", float("inf"))
            if iterations == 0 or iterations > max_iterations:
                print(
                    f"[{name}] Took {iterations} iterations, expected between 1 and "
                    f"{max_iterations}."
                )
                case_success = False

            if "owned_elements" in case:
                m = owned_re.search(text)
                if m is None or int(m.group(1)) != case["owned_elements"]:
                    found = m.group(1) if m else "none"
                    print(
                        f"[{name}] Owned elements {found}, expected "
                        f"{case['owned_elements']}."
                    )
                    case_success = False

            # Check that final rms error was reported.
            m = final_error_re.search(text)
            if m is None:
                print(f"[{name}] Could not find 'Final rms error' in output.")
                case_success = False
            else:
                final_error = float(m.group(1))

                if not final_error <= case["max_final_error"]:
                    print(
                        f"[{name}] Final rms error too large: "
                        f"{final_error:.6e} > {case['max_final_error']:.6e}"
                    )
                    case_success = False

                if final_error <= case.get("min_final_error", -1.0):
                    print(
                        f"[{name}] Final rms error suspiciously small: "
                        f"{final_error:.6e} <= {case['min_final_error']:.6e}"
                    )
                    case_success = False

                if case_success:
                    print(
                        f"[{name}] PASS: {iterations} iterations, "
                        f"final rms error = {final_error:.6e}"
                    )

            success = success and case_success

        return success
