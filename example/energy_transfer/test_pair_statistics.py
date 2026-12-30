#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Check local-frame pair moments against NumPy and the parallel length inversion."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

from test_mhd import deck, read_output, run, write_input

sys.path.insert(0, str(Path(__file__).resolve().parent / "verification"))
from theory_report import critical_balance  # noqa: E402

P = "mhd_theory_"
SEPARATIONS = (2, 6)
POLAR_BINS = 9


def shift(field, offset):
    """Trigonometric interpolation with real Nyquist modes at an offset in cells."""
    n = field.shape[-1]
    k = np.fft.fftfreq(n) * n
    factor = np.ones((1, 1, 1), complex)
    for d, cells in enumerate(offset):
        phase = np.exp(2j * np.pi * k * cells / n)
        phase[n // 2] = phase[n // 2].real
        shape = [1, 1, 1]
        shape[2 - d] = n
        factor = factor * phase.reshape(shape)
    axes = (-3, -2, -1)
    return np.fft.ifftn(np.fft.fftn(field, axes=axes) * factor, axes=axes).real


def pairs(density, velocity, magnetic, direction, separation):
    """Endpoint increments and unit guide of the two-point mean, all as [xyz, cell]."""
    offset = 0.5 * separation * np.asarray(direction)
    left, right = (
        [shift(f, sign * offset).reshape(3, -1) for f in (velocity, magnetic)]
        for sign in (-1, 1)
    )
    guide = (left[1] + right[1]) / 2
    strength = np.linalg.norm(guide, axis=0)
    increments = right[0] - left[0], (right[1] - left[1]) / np.sqrt(density)
    return increments, guide / strength, strength


def reference(density, velocity, magnetic, direction, separation):
    (du, db), unit, strength = pairs(
        density, velocity, magnetic, direction, separation
    )
    cosine = np.abs(np.asarray(direction) @ unit)
    angle = np.degrees(np.arccos(np.minimum(cosine, 1)))
    rows = np.minimum(POLAR_BINS - 1, (angle / 90 * POLAR_BINS).astype(int))

    def binned(values):
        return np.bincount(rows, values, minlength=POLAR_BINS)

    def perpendicular(v):
        return v - unit * (v * unit).sum(axis=0)

    zp, zm = perpendicular(du + db), perpendicular(du - db)
    return {
        "count": binned(np.ones(rows.size)),
        "guide_speed_sum": binned(strength / np.sqrt(density)),
        "parallel_length_sum": binned(cosine) * separation,
        "delta_u_squared": binned((du**2).sum(axis=0)),
        "perpendicular_zplus_squared": binned((zp**2).sum(axis=0)),
        "perpendicular_zminus_squared": binned((zm**2).sum(axis=0)),
        "zz_cross_sum": binned(np.linalg.norm(np.cross(zp, zm, axis=0), axis=0)),
    }


def check_inversion():
    """Recover l_par = l_perp^(2/3) and chi from power-law structure functions."""
    separation = np.array([2.0, 4.0, 8.0, 16.0, 32.0])
    edges = np.linspace(0, 90, 19)
    labels = [
        "valid_guide_count",
        "guide_speed_sum",
        "perpendicular_zplus_squared",
        "perpendicular_zminus_squared",
        "zz_cross_sum",
        "zz_product_sum",
    ]
    moments = np.ones((separation.size, 1, 1, edges.size, 1, len(labels)))
    speed, sine = 2.0, 0.5
    moments[..., 1] = speed
    moments[..., 4] = sine
    # S2 = A l_perp^(2/3) across and A l_par along the guide.
    amplitude = {2: 0.04, 3: 0.01}
    for column, a in amplitude.items():
        s2 = a * separation ** (2 / 3)
        moments[..., column] = s2[:, None, None, None, None]
        moments[:, :, :, :2, :, column] = (a * separation)[:, None, None, None, None]
    result = critical_balance(
        {
            P + "pair_polar_angle_edges_degrees": edges,
            P + "pair_separation_cells": separation,
            P + "pair_moments": labels,
        },
        {"theory_pair_moments": moments},
    )
    expected = separation ** (2 / 3)
    expected[expected < separation[0]] = np.nan  # below the measured parallel range
    for sign, other in (("plus", 3), ("minus", 2)):
        np.testing.assert_allclose(
            result[sign]["parallel_length_cells"][:, 0], expected, rtol=1e-12
        )
        np.testing.assert_allclose(
            result[sign]["parallel_length_slope"], 2 / 3, rtol=1e-12
        )
        # chi = l_par dz/(l_perp v_A) does not depend on scale for this case.
        chi = np.where(np.isfinite(expected), np.sqrt(amplitude[other]) / speed, np.nan)
        np.testing.assert_allclose(result[sign]["chi"][:, 0], chi, rtol=1e-12)
        np.testing.assert_allclose(
            result[sign]["aligned_chi"][:, 0], sine * chi, rtol=1e-12
        )
    print("PASS parallel length and chi from structure functions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 2e-3 if args.single else 1e-10
    check_inversion()

    n, density = 16, 1.5
    random = np.random.default_rng(7)
    velocity = random.normal(size=(3, n, n, n))
    magnetic = random.normal(size=(3, n, n, n)) + np.array([1, 2, 0.5])[
        :, None, None, None
    ]
    ones = np.ones((n,) * 3)
    with tempfile.TemporaryDirectory(prefix="mhd-pair-statistics-") as directory:
        root = Path(directory)
        source = root / "input.bp"
        write_input(source, density * ones, velocity, magnetic, ones)
        settings = deck(
            n,
            (n, n // 2, n // 2),
            input_file=source,
            mhd_theory="true",
            mhd_theory_only="true",
            mhd_theory_octaves="",
            mhd_theory_guide_ratios="2",
            mhd_theory_pair_separations=",".join(map(str, SEPARATIONS)),
        )
        settings += f"<theory/pairs>\npolar_bins = {POLAR_BINS}\n"
        run(args.executable, root / "lattice", args.ranks, settings)
        attrs, data = read_output(root / "lattice" / "transfer.%05T.bp")
        directions = np.reshape(attrs[P + "pair_direction_vectors_xyz"], (-1, 3))
        assert len(directions) == len(attrs[P + "pair_directions"]) == 13
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        # Every pair of lattice neighbors defines one of the axes.
        overlap = np.abs(directions @ directions.T) - np.eye(13)
        assert overlap.max() < 1 - 1e-6
        labels = attrs[P + "pair_moments"]
        frame = attrs[P + "pair_frames"].index("two_point")
        actual = data["theory_pair_moments"][:, frame].sum(axis=-2)
        assert actual.shape[2] == POLAR_BINS + 1
        np.testing.assert_array_equal(actual[:, :, -1, 0], 0)
        for i, separation in enumerate(SEPARATIONS):
            for j, direction in enumerate(directions):
                expected = reference(
                    density, velocity, magnetic, direction, separation
                )
                for name, values in expected.items():
                    if name.endswith("length_sum"):
                        values = values * 2 * np.pi / n
                    np.testing.assert_allclose(
                        actual[i, j, :-1, labels.index(name)],
                        values,
                        rtol=tol,
                        atol=tol * n**3,
                        err_msg=f"{name}, {separation} cells, {direction}",
                    )
        print("PASS pair moments along axes and diagonals", flush=True)

        axes = settings + "diagonals = false\n"
        run(args.executable, root / "axes", args.ranks, axes)
        attrs, reduced = read_output(root / "axes" / "transfer.%05T.bp")
        assert list(attrs[P + "pair_directions"]) == ["x", "y", "z"]
        regular = labels.index("delta_u_squared")
        np.testing.assert_allclose(
            reduced["theory_pair_moments"][:, frame, ..., regular],
            data["theory_pair_moments"][:, frame, :3, ..., regular],
            rtol=tol,
            atol=tol,
        )
        print("PASS restriction to the grid axes", flush=True)


if __name__ == "__main__":
    main()
