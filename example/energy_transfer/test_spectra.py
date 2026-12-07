#!/usr/bin/env python3
"""Check the BP5 spectrum layout and its values against a full-complex FFT."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import openpmd_api as opmd

from test_mhd import deck, manufactured, run, write_input

SPECTRA = {
    "U": ("spec_u_pow_sum", [2, 0, -2, 0, 0, 0, 0]),
    "rho": ("spec_rho_pow_sum", [-6, 2, 0, 0, 0, 0, 0]),
    "W": ("spec_w_pow_sum", [-1, 1, -2, 0, 0, 0, 0]),
    "B": ("spec_b_pow_sum", [-1, 1, -2, 0, 0, 0, 0]),
}


def check_spectra(path, fields, enabled, tolerance, stride):
    rho, velocity, magnetic = fields
    n = rho.shape[0]
    wave = np.fft.fftfreq(n) * n
    k = np.sqrt(
        wave[:, None, None] ** 2 + wave[None, :, None] ** 2 + wave[None, None, :] ** 2
    )
    bins = k.astype(int).ravel()
    num_bins = int(np.ceil(k.max())) + 1
    expected = {
        "spec_count_sum": np.bincount(bins, minlength=num_bins),
        "spec_k_sum": np.bincount(bins, weights=k.ravel(), minlength=num_bins),
    }
    inputs = {
        "U": velocity,
        "rho": rho[None],
        "W": np.sqrt(rho) * velocity,
        "B": magnetic,
    }
    dimensions = {name: [0] * 7 for name in expected}
    for field in enabled:
        name, dimension = SPECTRA[field]
        dimensions[name] = dimension
        transformed = np.fft.fftn(inputs[field], axes=(-3, -2, -1)) / n**3
        expected[name] = np.bincount(
            bins,
            weights=np.sum(np.abs(transformed) ** 2, axis=0).ravel(),
            minlength=num_bins,
        )

    series = opmd.Series(str(path), opmd.Access.read_only)
    iteration = series.iterations[0]
    assert iteration.get_attribute("input_stride") == stride
    assert iteration.get_attribute("input_shape") == [n * stride] * 3
    assert iteration.get_attribute("analysis_shape") == [n] * 3
    assert set(iteration.meshes) == set(expected)
    actual = {}
    for name in expected:
        mesh = iteration.meshes[name]
        assert mesh.axis_labels == ["shell"], name
        assert mesh.grid_spacing == [1.0], name
        assert mesh.grid_global_offset == [0.0], name
        assert mesh.get_attribute("bin_set") == "spec_integer_mode_shells", name
        np.testing.assert_array_equal(
            mesh.unit_dimension, dimensions[name], err_msg=name
        )
        component = mesh[opmd.Mesh_Record_Component.SCALAR]
        assert len(component.available_chunks()) == 1, name
        actual[name] = component.load_chunk()
    series.flush()
    series.close()
    np.testing.assert_array_equal(
        actual.pop("spec_count_sum"), expected.pop("spec_count_sum")
    )
    for name, values in actual.items():
        np.testing.assert_allclose(
            values, expected[name], rtol=tolerance, atol=tolerance, err_msg=name
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tolerance = 3e-6 if args.single else 2e-11
    with tempfile.TemporaryDirectory(prefix="energy-transfer-spectra-") as directory:
        root = Path(directory)
        n = 16
        rho, velocity, magnetic, pressure, _ = manufactured(n)
        # A distinct even/odd density contrast on each axis makes the DC power
        # sensitive to the sampling origin.
        z, y, x = np.indices(rho.shape)
        rho += 0.05 * ((-1.0) ** x + 0.5 * (-1.0) ** y + 0.25 * (-1.0) ** z)
        source = root / "primitive.bp"
        write_input(source, rho, velocity, magnetic, pressure)
        for label, enabled, stride in (
            ("all", set(SPECTRA), 1),
            ("magnetic_only", {"B"}, 1),
            ("first_cell_per_subblock", set(SPECTRA), 2),
        ):
            case = root / label
            resolution = n // stride
            settings = deck(
                resolution,
                (resolution, resolution // 2, resolution // 2),
                input_file=source,
                input_stride=stride,
                mhd_mode="none",
                binning="log",
                **{
                    f"compute_spec_{field}": str(field in enabled).lower()
                    for field in SPECTRA
                },
            )
            run(args.executable, case, args.ranks, settings)
            sample = (slice(None, None, stride),) * 3
            check_spectra(
                case / "transfer.%05T.bp",
                (
                    rho[sample],
                    velocity[(slice(None), *sample)],
                    magnetic[(slice(None), *sample)],
                ),
                enabled,
                tolerance,
                stride,
            )
            print(
                f"PASS {label}: spectra and shared bins ({args.ranks} rank(s))",
                flush=True,
            )


if __name__ == "__main__":
    main()
