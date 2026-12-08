#!/usr/bin/env python3
"""Verify local-frame window FFTs with a full-complex NumPy reference."""

import argparse
from itertools import product
from pathlib import Path
import tempfile

import numpy as np

from test_mhd import deck, read_output, run, write_input


def oracle(rho, velocity, magnetic, side, edges, minimum, floor):
    n = rho.shape[0]
    bins = len(edges) - 1
    width = edges[1]
    result = np.zeros((bins, bins, 7))
    unassigned, nyquist = np.zeros((2, bins, 7))
    counts = np.zeros(7)

    taper_1d = np.sin(np.pi * (np.arange(side) + 0.5) / side)
    taper = taper_1d[:, None, None] * taper_1d[None, :, None] * taper_1d[None, None, :]
    kz, ky, kx = np.meshgrid(*(np.fft.fftfreq(side) * n,) * 3, indexing="ij")
    wave = np.stack((kx, ky, kz))
    radius2 = (wave**2).sum(axis=0)
    aliased = np.any(np.abs(wave) == n / 2, axis=0)

    def bin_index(k):
        q = k / width
        return np.minimum(
            bins - 1, (q + 16 * np.finfo(float).eps * np.maximum(q, 1)).astype(int)
        )

    radius = bin_index(np.sqrt(radius2))
    w = velocity * np.sqrt(rho)
    for start in product(range(0, n, side // 2), repeat=3):
        indices = [(i + np.arange(side)) % n for i in start]
        patch = (slice(None), *np.ix_(*indices))
        b = magnetic[patch]
        mean = (b * taper**2).sum(axis=(1, 2, 3)) / (taper**2).sum()
        b2 = (b**2 * taper**2).sum() / (taper**2).sum()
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

        u_fft, b_fft, w_fft = (
            np.fft.fftn(field * taper, axes=(-3, -2, -1)) / side**3
            for field in (velocity[patch], b, w[patch])
        )
        b0 = b_fft / np.sqrt(rho.mean())
        u2, B2, w2, b02, zplus2, zminus2 = [
            (np.abs(f) ** 2).sum(axis=0)
            for f in (u_fft, b_fft, w_fft, b0, u_fft + b0, u_fft - b0)
        ]
        cross = (u_fft.conj() * b0).real.sum(axis=0)
        values = (side / n) ** 3 * np.stack(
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
        np.add.at(nyquist, radius[aliased], values[aliased])
        if usable:
            par = np.abs(np.einsum("i,ijkl->jkl", mean / strength, wave))
            perp = np.sqrt(np.maximum(0, radius2 - par**2))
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
                (n, n // 2, n // 2),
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
                    frame + unassigned + nyquist, spectrum, rtol=tol, atol=tol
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


if __name__ == "__main__":
    main()
