#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Check MHD theory reductions against manufactured periodic snapshots."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from test_checkpoint import interrupt
from test_mhd import Fourier, deck, manufactured, read_output, run, write_input


def moments(attrs, data, record, labels):
    return dict(
        zip(attrs["mhd_theory_" + labels], np.moveaxis(data["theory_" + record], -1, 0))
    )


def close(actual, expected, tolerance, err_msg=""):
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance, atol=tolerance, err_msg=err_msg
    )


def consistency(attrs, data, rho, velocity, magnetic, pressure, force, tolerance):
    points = rho.size
    dims = (1, 2, 3)
    state = moments(attrs, data, "state_moments", "state_moments")
    close(state["weight"], [points, rho.sum()], tolerance)
    close(state["rho"], [rho.sum(), (rho**2).sum()], tolerance)
    kinetic = 0.5 * (velocity**2).sum(axis=0) * rho
    magnetic_energy = 0.5 * (magnetic**2).sum(axis=0)
    close(state["kinetic_energy"][0], kinetic.sum(), tolerance)
    close(state["magnetic_energy"][0], magnetic_energy.sum(), tolerance)
    close(state["internal_energy"][0], 1.5 * pressure.sum(), tolerance)
    spectra = moments(attrs, data, "spectra", "spectrum_moments")
    close(spectra["mode_count"].sum(), points, tolerance)
    close(spectra["weighted_kinetic_energy"].sum(), kinetic.mean(), tolerance)
    close(spectra["magnetic_energy"].sum(), magnetic_energy.mean(), tolerance)
    close(spectra["velocity_power"].sum(), (velocity**2).sum(axis=0).mean(), tolerance)
    for sign, value in (("plus", 1), ("minus", -1)):
        z = velocity + value * magnetic / np.sqrt(rho.mean())
        close(
            spectra[f"z0_{sign}_energy"].sum(), 0.25 * np.sum(z**2) / points, tolerance
        )
    if force is not None:
        direct = np.sum(rho * np.sum(velocity * force, axis=0))
        close(state["forcing_power"][0], direct, tolerance)
        close(data["FU"].sum(), direct, tolerance)
        close(
            spectra["acceleration_power"].sum(),
            (force**2).sum(axis=0).mean(),
            tolerance,
        )
    fourier = Fourier(rho.shape[0])
    dilatation = fourier.div(velocity)
    compressive = np.sum(np.abs(fourier.fft(dilatation)) ** 2) / points**2
    k2 = np.sum(fourier.wave**2, axis=0)
    longitudinal = {
        label: np.sum(
            np.abs((fourier.wave * fourier.fft(v)).sum(axis=0)) ** 2
            / np.maximum(k2, 1)
        )
        / points**2
        for label, v in (("velocity", velocity), ("weighted", velocity * np.sqrt(rho)))
    }
    close(spectra["velocity_compressive_power"].sum(), longitudinal["velocity"], tolerance)
    close(
        spectra["weighted_compressive_energy"].sum(),
        0.5 * longitudinal["weighted"],
        tolerance,
    )
    assert spectra["velocity_compressive_power"].sum() <= compressive + tolerance
    for total, prefix, unit in (
        ("velocity_power", "velocity", "power"),
        ("weighted_kinetic_energy", "weighted", "energy"),
    ):
        parts = [spectra[f"{prefix}_{part}_{unit}"] for part in ("solenoidal", "compressive")]
        close(sum(parts), spectra[total], tolerance)
    curl = lambda v: np.array(
        [
            fourier.derivative(v[(d + 2) % 3], (d + 1) % 3)
            - fourier.derivative(v[(d + 1) % 3], (d + 2) % 3)
            for d in range(3)
        ]
    )
    vorticity = curl(velocity)
    gradient = sum(np.sum(fourier.grad(component) ** 2) for component in velocity)
    close(spectra["vorticity_power"].sum(), np.sum(vorticity**2) / points, tolerance)
    close(spectra["velocity_gradient_power"].sum(), gradient / points, tolerance)
    close(
        spectra["kinetic_helicity"].sum(), np.sum(velocity * vorticity) / points, tolerance
    )
    close(spectra["current_power"].sum(), np.sum(curl(magnetic) ** 2) / points, tolerance)
    fluctuation = np.sum((velocity - velocity.mean(axis=dims, keepdims=True)) ** 2)
    close(
        attrs["mhd_theory_velocity_taylor_length"] ** 2,
        5 * fluctuation / gradient if gradient > 0 else np.nan,
        tolerance,
    )
    if attrs["mhd_density_fraction"] == 1:
        close(spectra["density_power"].sum(), np.mean(rho**2), tolerance)
        close(spectra["density_dilatation"].sum(), np.mean(rho * dilatation), tolerance)
    if "theory_mean_frame_spectra" in data:
        frame = data["theory_mean_frame_spectra"]
        close(frame.sum(axis=(0, 1)), data["theory_spectra"].sum(axis=0), tolerance)
    k = attrs["mhd_theory_octave_lower_mode"]
    W = velocity * np.sqrt(rho)
    e_u = 0.5 * np.sum(np.abs(np.fft.fftn(W, axes=dims) / points) ** 2, axis=0)
    e_b = 0.5 * np.sum(np.abs(np.fft.fftn(magnetic, axes=dims) / points) ** 2, axis=0)
    for index, edge in enumerate(k):
        band = (fourier.radius >= edge) & (fourier.radius < 2 * edge)
        power = data["theory_octave_power"][index]
        close(
            power[[0, 1, 3, 4]],
            [
                e_u[band].sum(),
                e_b[band].sum(),
                e_b[fourier.radius < edge].sum(),
                e_b[fourier.radius < edge / 2].sum(),
            ],
            tolerance,
        )
    mach = moments(attrs, data, "octave_mach", "mach_moments")
    close(mach["count"].sum(axis=-1), points, tolerance)
    np.testing.assert_array_equal(mach["count"][..., -1], 0)
    close(
        data["theory_octave_speed_joint"].sum(axis=(-3, -2))[..., 0], points, tolerance
    )

    receivers = attrs.get("mhd_theory_condition_receivers")
    if receivers is not None:
        ks = np.atleast_1d(receivers).astype(int)
        qs = np.atleast_1d(attrs["mhd_theory_condition_donors"]).astype(int)
        for term in ("BUT", "UU", "BUPbb", "PU"):
            work = moments(attrs, data, "condition_" + term, "condition_moments")
            close(work["count"][:, :, 0].sum(axis=-1), points, tolerance)
            close(
                work["signed_work"],
                work["positive_work"] + work["negative_work"],
                tolerance,
            )
            unconditioned = data[term][np.ix_(ks, qs)].T
            for cutoff in (0, 1):
                close(
                    work["signed_work"][:, :, 0, cutoff].sum(axis=-1),
                    unconditioned,
                    tolerance,
                    term,
                )
                close(
                    work["signed_work"][:, 0, 1, cutoff].sum(axis=-1),
                    unconditioned[:, 0],
                    tolerance,
                    term,
                )
        close(data["BUT"], -data["UBTb"].T, tolerance)
        if "theory_condition_mediator_BUT" in data:
            cp = np.atleast_1d(attrs["mhd_theory_condition_mediators"]).astype(int)
            cq = np.atleast_1d(attrs["mhd_theory_condition_mediator_donors"]).astype(
                int
            )
            mp = np.atleast_1d(attrs["mhd_mediator_shells"])
            mq = np.atleast_1d(attrs["mhd_mediator_donor_shells"])
            expected = data["triad_BUT"][
                np.ix_(np.searchsorted(mp, cp), ks, np.searchsorted(mq, cq))
            ]
            conditioned = moments(
                attrs, data, "condition_mediator_BUT", "condition_moments"
            )
            close(
                conditioned["signed_work"][:, :, :, 0, 0].sum(axis=-1),
                expected.transpose(0, 2, 1),
                tolerance,
            )
        for channel in (
            "z_plus_cascade",
            "z_minus_cascade",
            "z_plus_coupling",
            "z_minus_coupling",
        ):
            if "triad_" + channel in data:
                close(
                    data["triad_" + channel].sum(axis=0),
                    data[channel],
                    tolerance,
                    channel,
                )


def analyze(exe, root, label, fields, ranks, **options):
    source = root / (label + ".bp")
    write_input(source, *fields)
    n = fields[0].shape[0]
    settings = dict(
        input_file=source,
        mhd_theory="true",
        mhd_theory_geometry="true",
        mhd_theory_mean_frame="true",
        mhd_theory_octaves="2,4",
        mhd_theory_pair_separations="2,4",
        mhd_theory_guide_ratios="2,4",
        mhd_theory_field_floor="1e-5",
    )
    settings.update(options)
    settings = {key: value for key, value in settings.items() if value is not None}
    run(exe, root / label, ranks, deck(n, (n, n // 2, n // 2), **settings))
    return read_output(root / label / "transfer.%05T.bp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 3e-3 if args.single else 3e-10
    n = 16
    with tempfile.TemporaryDirectory(prefix="mhd-snapshot-diagnostics-") as directory:
        root = Path(directory)
        fields = manufactured(n)
        attrs, data = analyze(
            args.executable,
            root,
            "variable",
            fields,
            args.ranks,
            mhd_forcing="true",
            mhd_condition_receivers="1,2",
            mhd_condition_donors="0,1,2,3",
            mhd_mediators="all",
            mhd_mediator_donors="all",
            mhd_elsasser_mediators="true",
            mhd_condition_mediators="0,1",
        )
        consistency(attrs, data, *fields, tol)
        resumed = root / "resumed"
        settings = (
            root / "variable" / "input"
        ).read_text() + "checkpoint_interval = 1e-9\n"
        interrupt(args.executable, resumed, args.ranks, settings, 33)
        run(args.executable, resumed, args.ranks, settings)
        assert "Restored " in (resumed / "run.log").read_text()
        _, restored = read_output(resumed / "transfer.%05T.bp")
        assert restored.keys() == data.keys()
        for key in data:
            close(restored[key], data[key], tol, key)
        print("PASS restart of conditioned work and MHD theory products", flush=True)
        print(
            "PASS volume/mass moments, Parseval, FU and conditioned work partitions",
            flush=True,
        )

        shape = (n,) * 3
        z, y, x = np.indices(shape) * 2 * np.pi / n
        zeros, ones = np.zeros(shape), np.ones(shape)
        rho, pressure = np.full(shape, 4.0), ones
        u = 0.25 * np.array([np.cos(2 * z), np.sin(2 * z), np.zeros(shape)])
        guide = np.zeros_like(u)
        guide[2] = 1
        for label, b in (("wave", guide - 2 * u), ("zero_field", np.zeros_like(u))):
            fields = (rho, u, b, pressure, None)
            attrs, data = analyze(
                args.executable,
                root,
                label,
                fields,
                args.ranks,
                mhd_theory_only="true",
            )
            consistency(attrs, data, *fields, tol)
            mach = moments(attrs, data, "octave_mach", "mach_moments")
            pair = moments(attrs, data, "pair_moments", "pair_moments")
            for name in ("count", "valid_guide_count"):
                sums = pair[name].sum(axis=(-1, -2))
                close(sums, rho.size if name == "count" or label == "wave" else 0, tol)
            if label == "wave":
                close(mach["mach_sum"][0].sum(axis=-1) / rho.size, 0.5, tol)
                close(mach["sub_alfvenic_count"][0].sum(axis=-1), rho.size, tol)
                # For the sharp guide and axial separation, delta b0 = -delta u.
                strength = pair["ub_product_sum"][0, 0, 2].sum()
                assert strength > 0
                close(pair["ub_cosine_sum"][0, 0, 2].sum() / rho.size, -1, tol)
                close(pair["ub_cross_sum"][0, 0, 2].sum(), 0, tol)
                prop = moments(attrs, data, "propagation", "propagation_labels")
                close(prop["guide_propagation_squared"][0] / rho.size, [0, 0.25], tol)
                close(prop["same_band_strain_squared"][0] / rho.size, [0, 0], tol)
                spectrum_labels = attrs["mhd_theory_spectrum_moments"]
                wave_power = data["theory_mean_frame_spectra"][
                    ..., spectrum_labels.index("z0_minus_energy")
                ]
                close(wave_power[2, 0], 0.0625, tol)
                close(wave_power[2, :].sum(), wave_power[2, 0], tol)
                control = attrs["mhd_theory_pair_frames"].index(
                    "strength_matched_shuffled_heat"
                )
                heat = attrs["mhd_theory_pair_frames"].index("heat_2")
                close(
                    pair["valid_guide_count"][:, control].sum(axis=(-1, -2)),
                    pair["valid_guide_count"][:, heat].sum(axis=(-1, -2)),
                    tol,
                )

            else:
                close(mach["count"][..., -2], rho.size, tol)
            print(
                f"PASS {label}: midpoint geometry, Mach ratio and exceptional counts",
                flush=True,
            )

        # The normalized axis differs from (1, 0, 0) by roundoff for these strengths.
        u = np.array([np.zeros(shape), np.cos(3 * x), np.sin(5 * x)])
        for strength in (0.077, 0.977, 1.628):
            b = np.zeros_like(u)
            b[0] = strength
            attrs, data = analyze(
                args.executable,
                root,
                f"axis_{strength}",
                (rho, u, b, pressure, None),
                args.ranks,
                mhd_theory_only="true",
                mhd_theory_geometry="false",
                mhd_theory_octaves="",
                mhd_theory_pair_separations="",
            )
            power = moments(attrs, data, "mean_frame_spectra", "spectrum_moments")
            close(power["velocity_power"][[3, 5], 0], 0.5, tol)
        print("PASS modes on bin edges of the mean-field frame", flush=True)

        # A residual mean far below the fluctuations does not define a frame.
        fluctuations = np.array([zeros, np.sin(2 * x), zeros])
        for ratio, minimum in ((1e-3, None), (0.02, None), (0.02, 0.05)):
            b = fluctuations.copy()
            b[0] = ratio / np.sqrt(2)
            source = root / f"residual_{ratio}.bp"
            write_input(source, rho, u, b, pressure, None)
            settings = deck(
                n,
                (n, n // 2, n // 2),
                input_file=source,
                mhd_theory="true",
                mhd_theory_only="true",
                mhd_theory_octaves="",
                mhd_theory_mean_frame="true",
            )
            if minimum:
                settings += f"<theory/spectra>\nmean_frame_min_ratio = {minimum}\n"
            check = root / f"residual_{ratio}_{minimum}"
            run(args.executable, check, args.ranks, settings)
            attrs, data = read_output(check / "transfer.%05T.bp")
            np.testing.assert_allclose(
                attrs["mhd_theory_mean_field_ratio"], ratio, rtol=1e-3
            )
            available = ratio > (minimum or 0.01)
            assert attrs["mhd_theory_mean_frame_available"] == available
            assert ("theory_mean_frame_spectra" in data) == available
        print("PASS relative threshold of the mean-field frame", flush=True)

        # Superpose eigenvectors of the linearized equations for a uniform state.
        b = np.zeros((3, *shape))
        b[0] = 1.5
        alfven, sound_squared = np.array([1.5, 0, 0]), 5 / 3
        u = np.zeros_like(b)
        expected = {}
        for wave, amplitudes in {
            (1, 2, 0): (0.1, 0.2, 0.3),
            (3, -1, 1): (0.3, 0.1, 0.2),
            (0, 0, 4): (0.2, 0.3, 0.1),
            (5, 0, 0): (0.1, 0.1, 0.2),
        }.items():
            k = np.array(wave, dtype=float)
            ka = k @ alfven
            operator = (
                (sound_squared + alfven @ alfven) * np.outer(k, k)
                + ka**2 * np.eye(3)
                - ka * (np.outer(k, alfven) + np.outer(alfven, k))
            )
            modes = {}
            if not any(wave[1:]):
                # Both transverse polarizations are Alfven waves. The sound speed
                # is below the Alfven speed, so the sound wave is the slow mode.
                modes = {"alfven": np.array([0, 0.6, 0.8]), "slow": np.array([1.0, 0, 0])}
            else:
                normal = np.cross(alfven, k) / np.linalg.norm(np.cross(alfven, k))
                # Shift the Alfven wave behind the other modes, which are in order.
                _, vectors = np.linalg.eigh(operator + 1e3 * np.outer(normal, normal))
                modes = dict(zip(("slow", "fast", "alfven"), vectors.T))
            phase = wave[0] * x + wave[1] * y + wave[2] * z
            cell = abs(wave[0]), int(np.hypot(*wave[1:]))
            for name, amplitude in zip(("alfven", "slow", "fast"), amplitudes):
                if name in modes:
                    u += amplitude * modes[name][:, None, None, None] * np.cos(phase)
                    expected[(name, *cell)] = amplitude**2 / 2
        attrs, data = analyze(
            args.executable,
            root,
            "wave_modes",
            (ones, u, b, ones, None),
            args.ranks,
            mhd_theory_only="true",
            mhd_theory_geometry="false",
            mhd_theory_octaves="",
            mhd_theory_pair_separations="",
        )
        waves = moments(attrs, data, "wave_mode_spectra", "wave_moments")
        for name in ("alfven", "slow", "fast"):
            reference = np.zeros_like(waves[name + "_power"])
            for (mode, *cell), power in expected.items():
                if mode == name:
                    reference[tuple(cell)] = power
            close(waves[name + "_power"], reference, tol, name)
        close(attrs["mhd_theory_wave_sound_speed"] ** 2, sound_squared, tol)
        close(attrs["mhd_theory_wave_alfven_speed"], 1.5, tol)
        print("PASS linear mode decomposition", flush=True)

        u = 0.25 * np.array([np.cos(2 * z), np.sin(2 * z), np.zeros(shape)])
        # Counterpropagating waves of amplitude a on B0 e_z with modes (p,0,m) and
        # (0,p,m): the strain is a^2 p/2 rms and the propagation a B0 m/sqrt(2) rms,
        # so chi = a p/(sqrt(2) B0 m) follows the elongation p/m of the eddies.
        amplitude, p = 1e-3, 4
        for m in (1, 2):
            plus = np.array([zeros, np.cos(p * x + m * z), zeros])
            minus = np.array([np.cos(p * y + m * z), zeros, zeros])
            b = amplitude * (plus - minus) / 2
            b[2] = 1
            fields = (ones, amplitude * (plus + minus) / 2, b, ones, None)
            attrs, data = analyze(
                args.executable,
                root,
                f"elongation_{m}",
                fields,
                args.ranks,
                mhd_theory_only="true",
                mhd_theory_octaves="4",
                mhd_theory_pair_separations="",
                mhd_theory_field_floor="1e-12",
            )
            rate = moments(attrs, data, "propagation", "propagation_labels")
            chi = np.sqrt(
                rate["same_band_strain_squared"] / rate["guide_propagation_squared"]
            )
            np.testing.assert_allclose(chi, amplitude * p / m / np.sqrt(2), rtol=1e-2)
            np.testing.assert_array_equal(
                data["theory_interaction_ratio"].sum(axis=-1), n**3
            )
        print("PASS strain to propagation ratio follows the elongation", flush=True)

        # The default floor scales with the field and exceeds the roundoff that is left
        # if only the vanishing mean passes the guide filter.
        noise = np.random.default_rng(1).normal(size=(3, *shape))
        noise -= noise.mean(axis=(1, 2, 3), keepdims=True)
        for amplitude in (1.0, 1e-14):
            attrs, data = analyze(
                args.executable,
                root,
                f"floor_{amplitude}",
                (ones, u, amplitude * noise, ones, None),
                args.ranks,
                mhd_theory_only="true",
                mhd_theory_geometry="false",
                mhd_theory_octaves="1,8",
                mhd_theory_pair_separations="",
                mhd_theory_field_floor=None,
            )
            rms = amplitude * np.sqrt(np.mean(np.sum(noise**2, axis=0)))
            ratio = 1e-6 if args.single else 1e-12
            close(attrs["mhd_theory_field_floor"] / rms / ratio, 1, tol)
            mach = moments(attrs, data, "octave_mach", "mach_moments")
            weak = mach["count"][..., -2]
            np.testing.assert_array_equal(weak, [[n**3, n**3], [0, 0]])
        print("PASS relative field floor", flush=True)

        fold = np.array([np.zeros(shape), np.sin(2 * x), np.zeros(shape)])
        fields = (rho, u, fold, pressure, None)
        attrs, data = analyze(
            args.executable, root, "fold", fields, args.ranks, mhd_theory_only="true"
        )
        geometry = moments(attrs, data, "geometry_moments", "geometry_labels")
        close(geometry["stretch_squared"], 0, tol)
        assert geometry["B_cross_J_squared"] > 0
        pair = moments(attrs, data, "pair_moments", "pair_moments")
        frame = attrs["mhd_theory_pair_frames"].index("two_point")
        count = pair["polarity_valid_count"][1, frame, 0].sum()
        assert count > 0
        close(pair["polarity_reversals"][1, frame, 0].sum() / count, 1, tol)
        close(pair["polarity_P2_sum"][1, frame, 0].sum() / count, 1, tol)
        bad = fold.copy()
        bad[0] = 0.5 * np.cos(2 * x)
        attrs, projected = analyze(
            args.executable,
            root,
            "projected",
            (rho, u, bad, pressure, None),
            args.ranks,
            mhd_theory_only="true",
            mhd_project_magnetic="true",
        )
        close(projected["theory_spectra"], data["theory_spectra"], tol)
        print(
            "PASS solenoidal fold, polarity versus orientation and magnetic projection",
            flush=True,
        )


if __name__ == "__main__":
    main()
