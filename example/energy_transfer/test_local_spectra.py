#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Verify local-frame window FFTs with a full-complex NumPy reference."""

import argparse
from itertools import product
from pathlib import Path
import tempfile

import numpy as np

from test_checkpoint import interrupt
from test_mhd import deck, read_output, run, write_input


def moment_power(u, b, w, rho0):
    b0 = b / np.sqrt(rho0)
    u2, B2, w2, b02, zplus2, zminus2 = [
        (np.abs(f) ** 2).sum(axis=0) for f in (u, b, w, b0, u + b0, u - b0)
    ]
    cross = (u.conj() * b0).real.sum(axis=0)
    return np.stack(
        [
            u2,
            0.5 * w2,
            0.5 * B2,
            0.25 * zplus2,
            0.25 * zminus2,
            0.5 * (u2 - b02),
            cross,
        ],
        axis=-1,
    )


def oracle(rho, velocity, magnetic, side, edges, minimum, floor):
    n = rho.shape[0]
    bins = len(edges) - 1
    width = edges[1]
    result = np.zeros((bins, bins, 7))
    unassigned, nyquist = np.zeros((2, bins, 7))
    counts = np.zeros(7)
    mean_power = np.zeros(7)

    taper_1d = np.sin(np.pi * (np.arange(side) + 0.5) / side)
    taper = taper_1d[:, None, None] * taper_1d[None, :, None] * taper_1d[None, None, :]
    weight = taper**2
    rho0 = rho.mean()
    kz, ky, kx = np.meshgrid(*(np.fft.fftfreq(side) * n,) * 3, indexing="ij")
    wave = np.stack((kx, ky, kz))
    radius2 = (wave**2).sum(axis=0)
    aliased = np.any(np.abs(wave) == n / 2, axis=0)

    # Modes on a bin edge belong to the upper bin despite roundoff in the projection.
    roundoff = 16 * np.finfo(float).eps * np.maximum(1, np.sqrt(radius2) / width)

    def bin_index(k):
        return np.minimum(bins - 1, (k / width + roundoff).astype(int))

    radius = bin_index(np.sqrt(radius2))
    w = velocity * np.sqrt(rho)
    for start in product(range(0, n, side // 2), repeat=3):
        indices = [(i + np.arange(side)) % n for i in start]
        patch = (slice(None), *np.ix_(*indices))
        u, b, weighted = velocity[patch], magnetic[patch], w[patch]
        means = [
            (f * weight).sum(axis=(1, 2, 3)) / weight.sum() for f in (u, b, weighted)
        ]
        mean = means[1]
        b2 = (b**2 * weight).sum() / weight.sum()
        strength = np.linalg.norm(mean)
        coherence = strength**2 / b2 if b2 > 0 else 0
        strong = strength > floor
        usable = strong and coherence >= minimum
        counts += [
            1,
            usable,
            not strong,
            strong and not usable,
            strength,
            b2,
            coherence,
        ]

        transformed = [
            np.fft.fftn((field - avg[:, None, None, None]) * taper, axes=(-3, -2, -1))
            / side**3
            for field, avg in zip((u, b, weighted), means)
        ]
        values = (side / n) ** 3 * moment_power(*transformed, rho0)
        mean_power += weight.sum() / n**3 * moment_power(*means, rho0)
        np.add.at(nyquist, radius[aliased], values[aliased])
        if usable:
            axis = mean / strength
            par = np.abs(np.einsum("i,ijkl->jkl", axis, wave))
            perp = np.linalg.norm(np.cross(axis, wave, axisb=0), axis=-1)
            np.add.at(
                result,
                (bin_index(par)[~aliased], bin_index(perp)[~aliased]),
                values[~aliased],
            )
        else:
            np.add.at(unassigned, radius[~aliased], values[~aliased])

    return {
        "local_frame_spectra": result,
        "local_unassigned_spectra": unassigned,
        "local_nyquist_spectra": nyquist,
        "local_mean_power": mean_power,
        "local_window_moments": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 2e-6 if args.single else 3e-12
    n = 24
    z, y, x = np.indices((n,) * 3)
    phase = 2 * np.pi / n
    rho = 1.1 + 0.22 * np.cos(phase * (z + y))
    pressure = np.ones_like(rho)
    zeros = np.zeros_like(rho)
    # Divergence-free, zero-net-flux guides that rotate across x. A patch
    # crossing a polarity reversal may have a weak or incoherent vector mean.
    guide_y = np.where(x < 6, 1.0, np.where(x < 12, -1.0, 0.0))
    guide_z = np.where(x < 12, 0.0, np.where(x < 18, 1.0, -1.0))
    magnetic = np.array([zeros, guide_y, guide_z])
    velocity = np.array(
        [
            np.where(x < 12, np.cos(phase * 6 * y), np.cos(phase * 6 * z)),
            0.25 * np.sin(phase * 3 * x),
            0.2 * np.sin(phase * (y + 3 * z)),
        ]
    )
    with tempfile.TemporaryDirectory(prefix="mhd-local-spectra-") as directory:
        root = Path(directory)
        for label, field in (
            ("rotating_fold", magnetic),
            ("zero_field", np.zeros_like(magnetic)),
        ):
            source = root / (label + ".bp")
            write_input(source, rho, velocity, field, pressure)
            check = root / label
            settings = deck(
                n,
                (n // 2, n, n // 2),
                input_file=source,
                mhd_theory="true",
                mhd_theory_only="true",
                mhd_theory_mean_frame="true",
                mhd_theory_octaves="",
                mhd_theory_local_windows="8,16",
                mhd_theory_local_min_coherence=0.25,
                mhd_theory_field_floor=1e-5,
            )
            run(args.executable, check, args.ranks, settings)
            attrs, data = read_output(check / "transfer.%05T.bp")
            assert attrs["mhd_theory_mean_frame_available"] == 0
            edges = attrs["mhd_theory_local_mode_edges"]
            for i, size in enumerate(attrs["mhd_theory_local_window_cells"]):
                expected = oracle(rho, velocity, field, int(size), edges, 0.25, 1e-5)
                for key, values in expected.items():
                    np.testing.assert_allclose(
                        data["theory_" + key][i],
                        values,
                        atol=tol,
                        rtol=tol,
                        err_msg=f"{label}, {size} cells, {key}",
                    )
                frame = data["theory_local_frame_spectra"][i].sum(axis=(0, 1))
                unassigned = data["theory_local_unassigned_spectra"][i].sum(axis=0)
                nyquist = data["theory_local_nyquist_spectra"][i].sum(axis=0)
                spectrum = data["theory_spectra"].sum(axis=0)[2:9]
                np.testing.assert_allclose(
                    frame + unassigned + nyquist + data["theory_local_mean_power"][i],
                    spectrum,
                    rtol=tol,
                    atol=tol,
                )
                if label == "rotating_fold":
                    assert frame[0] > 0
                    energy = data["theory_local_frame_spectra"][i, ..., 0]
                    if size == 8:
                        # The short windows resolve the waves along either guide.
                        assert energy[2:, :2].sum() > 2 * energy[:2, 2:].sum()
                    else:
                        # Larger windows span reversals and lose a directional axis.
                        assert data["theory_local_window_moments"][i, 3] > 0
                else:
                    np.testing.assert_array_equal(frame, 0)
                    assert unassigned[0] > 0
            print(
                f"PASS {label}: Parseval, window FFT binning and MPI halos ({args.ranks} rank(s))"
            )
            if label == "rotating_fold":
                resumed = root / "resumed_local"
                restart_settings = settings + "checkpoint_interval = 1e-9\n"
                interrupt(args.executable, resumed, args.ranks, restart_settings, 4)
                run(args.executable, resumed, args.ranks, restart_settings)
                restart_log = (resumed / "run.log").read_text()
                assert "Restored " in restart_log
                assert "Computing local spectra with 8-cell windows" not in restart_log
                _, restored = read_output(resumed / "transfer.%05T.bp")
                for key in data:
                    if key.startswith("theory_local_"):
                        np.testing.assert_allclose(
                            restored[key], data[key], rtol=tol, atol=tol
                        )

        # A constant oblique guide and flow contain no fluctuations. All seven
        # moments, including signed cross helicity, belong to the removed mean.
        u0, b0, density = np.array([0.75, -0.5, 0.25]), np.array([1.0, 2.0, -1.0]), 1.25
        constant = root / "uniform.bp"
        write_input(
            constant,
            np.full_like(rho, density),
            u0[:, None, None, None] + zeros,
            b0[:, None, None, None] + zeros,
            pressure,
        )
        check = root / "uniform"
        run(
            args.executable,
            check,
            args.ranks,
            settings.replace(str(source), str(constant)),
        )
        _, uniform = read_output(check / "transfer.%05T.bp")
        for key in ("frame_spectra", "unassigned_spectra", "nyquist_spectra"):
            np.testing.assert_allclose(
                uniform["theory_local_" + key], 0, atol=tol**2, rtol=0
            )
        expected = moment_power(u0, b0, np.sqrt(density) * u0, density)
        for row in uniform["theory_local_mean_power"]:
            np.testing.assert_allclose(row, expected, rtol=tol, atol=tol)
        assert np.all(uniform["theory_local_window_moments"][:, 1] > 0)
        print("PASS uniform oblique fields: no taper leakage and analytic mean power")


if __name__ == "__main__":
    main()
