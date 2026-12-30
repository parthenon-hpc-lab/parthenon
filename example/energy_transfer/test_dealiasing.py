#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Check zero-padding of the input against trigonometric interpolation in NumPy."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from test_mhd import deck, read_output, run, write_input


def interpolate(field, pad):
    """Refine a periodic field, with each Nyquist mode split between both signs."""
    n = field.shape[-1]
    for axis in (-3, -2, -1):
        ft = np.moveaxis(np.fft.fft(field, axis=axis), axis, -1)
        fine = np.zeros((*ft.shape[:-1], pad * n), complex)
        half = n // 2
        fine[..., :half] = ft[..., :half]
        fine[..., 1 - half :] = ft[..., 1 - half :]
        fine[..., half] = fine[..., -half] = ft[..., half] / 2
        field = np.moveaxis(pad * np.fft.ifft(fine, axis=-1), -1, axis)
    return field.real


def compare(actual, expected, tolerance):
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        scale = max(1.0, np.max(np.abs(values)))
        np.testing.assert_allclose(
            actual[key], values, rtol=0, atol=tolerance * scale, err_msg=key
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 2e-5 if args.single else 1e-11

    def analyze(root, label, n, shells=6, **options):
        blocks = (n // 2 if args.ranks > 1 else n, n, n // 2)
        settings = deck(n, blocks, binning="lin", num_shells=shells, **options)
        run(args.executable, root / label, args.ranks, settings)
        return read_output(root / label / "transfer.%05T.bp")

    with tempfile.TemporaryDirectory(prefix="mhd-dealiasing-") as directory:
        root = Path(directory)

        # White noise covers all modes, including the Nyquist planes.
        n, pad = 8, 2
        random = np.random.default_rng(3)
        noise = [random.normal(size=(c, n, n, n)) for c in (1, 3, 3, 1, 3)]
        fields = [1 + 0.05 * noise[0][0], 0.3 * noise[1], noise[2]]
        fields += [1 + 0.05 * noise[3][0], noise[4]]
        write_input(root / "fine.bp", *[interpolate(f, pad) for f in fields])
        _, expected = analyze(
            root, "fine", pad * n, input_file=root / "fine.bp", mhd_forcing="true"
        )
        for kind in ("primitive", "conserved"):
            source = root / f"{kind}.bp"
            write_input(source, *fields, conserved=kind == "conserved")
            _, data = analyze(
                root,
                "padded_" + kind,
                pad * n,
                input_file=source,
                input_quantity_type=kind,
                mhd_forcing="true",
                input_pad=pad,
            )
            compare(data, expected, tol)
        # Sampling precedes padding.
        strided = root / "strided.bp"
        write_input(strided, *[f.repeat(2, -1).repeat(2, -2).repeat(2, -3) for f in fields])
        _, data = analyze(
            root,
            "strided",
            pad * n,
            input_file=strided,
            input_stride=2,
            input_pad=pad,
            mhd_forcing="true",
        )
        compare(data, expected, tol)
        print("PASS zero-padded input equals trigonometric interpolation", flush=True)

        # The modes (0,6), (5,6) and (-5,4) sum to (0,16), so they only interact by
        # aliasing on 16 cells. There, <cos(5x-4y) cos(6y) d/dx sin(5x+6y)> = 5/4.
        n = 16
        z, y, x = np.indices((n,) * 3) * 2 * np.pi / n
        one = np.ones_like(x)
        u = np.array([np.cos(6 * y), 0 * x, np.sin(5 * x + 6 * y) + np.cos(5 * x - 4 * y)])
        source = root / "aliased.bp"
        write_input(source, one, u, 0 * u, one)
        flux = {}
        for pad in (1, 2):
            attrs, data = analyze(
                root, f"alias_{pad}", pad * n, 10, input_file=source, input_pad=pad
            )
            edges = np.asarray(attrs["mhd_shell_edges"])
            low, high = np.searchsorted(edges, (np.sqrt(41), np.sqrt(61))) - 1
            assert low != high
            flux[pad] = abs(data["UU"][high, low]) / (pad * n) ** 3
        np.testing.assert_allclose(flux[1], 1.25, rtol=tol)
        assert flux[2] < tol, flux
        print("PASS padding removes a purely aliased interaction", flush=True)


if __name__ == "__main__":
    main()
