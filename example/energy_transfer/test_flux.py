#!/usr/bin/env python3
"""Check direct fluxes against shell sums and an independent NumPy reference.

Requires numpy, adios2, and openpmd_api. Runs small, smooth compressible fields
with a nonzero mean and varying density, avoiding Nyquist derivative ambiguity.
Use --ranks 2 (or 4) for MPI and --single for a Real=float executable.
"""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import adios2
import numpy as np
import openpmd_api as io


def shell_reference(velocity, field, edges, length):
    """Construct transfer matrices with full complex FFTs, then sum quadrants."""
    n = velocity.shape[-1]
    wave = np.fft.fftfreq(n) * n
    kz, ky, kx = np.meshgrid(wave, wave, wave, indexing="ij")
    kvec = (kx, ky, kz)
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)
    ft = np.fft.fftn(field, axes=(-3, -2, -1))
    ft_u = np.fft.fftn(velocity, axes=(-3, -2, -1))
    scale = 2 * np.pi / length
    div_u = np.fft.ifftn(sum(1j * scale * kvec[d] * ft_u[d] for d in range(3))).real
    masks = [(kmag > lo) & (kmag <= hi) for lo, hi in zip(edges[:-1], edges[1:])]
    shells = [np.fft.ifftn(ft * mask, axes=(-3, -2, -1)).real for mask in masks]
    ns = len(shells)
    adv = np.zeros((ns, ns))
    comp = np.zeros_like(adv)
    for q, mask in enumerate(masks):
        u_grad = sum(
            velocity[d]
            * np.fft.ifftn(1j * scale * kvec[d] * ft * mask, axes=(-3, -2, -1)).real
            for d in range(3)
        )
        for k, shell in enumerate(shells):
            adv[k, q] = -np.sum(shell * u_grad)
            comp[k, q] = -0.5 * np.sum(shell * shells[q] * div_u)
    return {"advection": adv, "compression": comp, "total": adv + comp}


def cross_sum(matrix):
    return np.array([matrix[s:, :s].sum() for s in range(len(matrix) + 1)])


def read_output(path):
    series = io.Series(str(path), io.Access.read_only)
    iteration = series.iterations[0]
    edges = np.asarray(iteration.get_attribute("shell_edges"))
    np.testing.assert_array_equal(edges, iteration.get_attribute("flux_cutoffs"))
    assert iteration.get_attribute("flux_normalization") == "spatial sum"
    data = {}
    for name, mesh in iteration.meshes.items():
        for component, record in mesh.items():
            key = (
                name
                if component == io.Mesh_Record_Component.SCALAR
                else f"{name}/{component}"
            )
            chunks = record.available_chunks()
            assert len(chunks) == 1, f"{key} was written as {len(chunks)} chunks"
            data[key] = record.load_chunk()
    series.flush()
    series.close()
    return edges, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    executable = args.executable.resolve()
    deck = Path(__file__).with_name("parthinput.example")
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    n = 16
    # L != 2*pi also checks the conversion from mode number to physical derivative.
    length = 3.0
    z, y, x = np.meshgrid(
        *(np.arange(n) * 2 * np.pi / n for _ in range(3)), indexing="ij"
    )
    rng = np.random.default_rng(2718)
    wave = np.fft.fftfreq(n) * n
    kz, ky, kx = np.meshgrid(wave, wave, wave, indexing="ij")
    mask = kx**2 + ky**2 + kz**2 <= 4**2
    velocity = np.fft.ifftn(
        np.fft.fftn(rng.normal(size=(3, n, n, n)), axes=(-3, -2, -1)) * mask,
        axes=(-3, -2, -1),
    ).real
    velocity += np.array([0.3, -0.2, 0.1])[:, None, None, None]
    rho_variable = (1 + 0.2 * np.sin(x) + 0.15 * np.cos(y + z)) ** 2
    tolerance = 3e-5 if args.single else 2e-11

    def check(actual, expected):
        # A common absolute scale protects zeros without hiding small-component errors.
        atol = tolerance * max(1.0, np.max(np.abs(expected)))
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=atol)

    with tempfile.TemporaryDirectory(prefix="energy-transfer-flux-") as tmp:
        root = Path(tmp)

        def run(
            name,
            rho,
            *,
            binning="lin",
            shells=6,
            matrices=False,
            flux_u=True,
            flux_w=True,
            conserved=False,
        ):
            input_path = root / f"{name}.bp"
            with adios2.Stream(str(input_path), "w") as stream:
                stream.write(
                    "rho", np.ascontiguousarray(rho), [n] * 3, [0] * 3, [n] * 3
                )
                for d, component in enumerate("xyz"):
                    field = velocity[d] * rho if conserved else velocity[d]
                    prefix = "mom" if conserved else "vel"
                    stream.write(
                        f"{prefix}_{component}",
                        np.ascontiguousarray(field),
                        [n] * 3,
                        [0] * 3,
                        [n] * 3,
                    )
            options = {
                "energy_transfer/input_file": str(input_path),
                "energy_transfer/input_quantity_type": (
                    "conserved" if conserved else "primitive"
                ),
                "energy_transfer/output_file": str(root / f"{name}_out"),
                "energy_transfer/binning": binning,
                "energy_transfer/num_shells": shells,
                "energy_transfer/compute_UU": str(matrices).lower(),
                "energy_transfer/compute_flux_U": str(flux_u).lower(),
                "energy_transfer/compute_flux_W": str(flux_w).lower(),
            }
            for field in ("U", "rho", "W", "B"):
                options[f"energy_transfer/compute_spec_{field}"] = "false"
            for d in (1, 2, 3):
                options[f"parthenon/mesh/nx{d}"] = n
                options[f"parthenon/mesh/x{d}max"] = length
                options[f"parthenon/meshblock/nx{d}"] = n // 2
            command = [str(executable), "-i", str(deck)]
            command.extend(f"{key}={value}" for key, value in options.items())
            if args.ranks > 1:
                command = ["mpiexec", "-n", str(args.ranks)] + command
            result = subprocess.run(
                command,
                cwd=root,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise RuntimeError(f"{name} failed:\n{result.stdout}")
            if not matrices:
                assert "Processing Q shell" not in result.stdout
            edges, data = read_output(root / f"{name}_out.00000.bp")
            expected_names = {"UUA", "UUC", "UU"} if matrices else set()
            for field, enabled in (("u", flux_u), ("w", flux_w)):
                if not enabled:
                    continue
                reference = shell_reference(
                    velocity,
                    velocity if field == "u" else velocity * np.sqrt(rho),
                    edges,
                    length,
                )
                for term, matrix in reference.items():
                    key = f"flux_{field}/{term}"
                    expected_names.add(key)
                    assert data[key].dtype == np.float64
                    check(data[key], cross_sum(matrix))
                    np.testing.assert_array_equal(data[key][[0, -1]], 0.0)
                    if matrices and field == "w":
                        matrix_name = {
                            "advection": "UUA",
                            "compression": "UUC",
                            "total": "UU",
                        }[term]
                        check(data[key], cross_sum(data[matrix_name]))
                check(
                    data[f"flux_{field}/total"],
                    data[f"flux_{field}/advection"] + data[f"flux_{field}/compression"],
                )
            assert set(data) == expected_names, set(data)
            print(f"PASS: {name} ({args.ranks} rank(s))", flush=True)
            return data

        variable = run("variable", rho_variable, matrices=True)
        # Ensure the fixture exercises compression and the distinction between u and w.
        assert np.max(np.abs(variable["flux_w/compression"])) > 1e-2
        assert (
            np.max(np.abs(variable["flux_w/total"] - variable["flux_u/total"])) > 1e-2
        )
        constant = run("constant", np.full_like(rho_variable, 4.0), matrices=True)
        for term in ("advection", "compression", "total"):
            check(constant[f"flux_w/{term}"], 4 * constant[f"flux_u/{term}"])
        run("u_only", rho_variable, flux_w=False)
        run("w_only_conserved", rho_variable, flux_u=False, conserved=True)
        run("log", rho_variable, binning="log")
        run("test", rho_variable, binning="test")
        run("one_shell", rho_variable, shells=1)


if __name__ == "__main__":
    main()
