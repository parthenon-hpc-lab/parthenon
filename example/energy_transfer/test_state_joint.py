#!/usr/bin/env python3
"""Check joint histograms and the hydro reduction of the spectral analysis."""

import argparse
from pathlib import Path
import sys
import tempfile

import adios2
import numpy as np

from analysis_output import read_analysis
from test_checkpoint import expect_failure, interrupt
from test_mhd import Fourier, deck, manufactured, read_output, run, write_input

sys.path.insert(0, str(Path(__file__).resolve().parent / "verification"))
from theory_report import conditional_pdf, summarize


def check_grouped(executable, root, ranks, n):
    mesh = deck(n, (n, n // 2, n // 2)).split("<energy_transfer>")[0]
    common = (
        mesh
        + f"""\
<analysis/input>
physics = hydro
file = {root / 'hydro.bp'}

<analysis/output>
file = transfer

<theory/joint_histograms>
pairs = rho:sonic_mach
"""
    )
    only = root / "grouped_joint"
    run(executable, only, ranks, common)
    attrs, groups = read_analysis(only / "transfer.%05T.bp")
    assert attrs["analysis_schema_version"] == 2 and attrs["input_physics"] == "hydro"
    assert attrs["theory_formulation"] == "compressible"
    assert list(groups) == ["theory/joint_histograms"]
    assert groups["theory/joint_histograms"]["counts"][..., 0].sum() == n**3
    attrs, matrices = read_output(only / "transfer.%05T.bp")
    summarize(attrs, matrices, upper_mode=24)

    transfer = root / "grouped_transfers"
    run(
        executable,
        transfer,
        ranks,
        common
        + """
<theory>
num_shells = 4

<theory/transfers>
enabled = true

<theory/mediators>
shells = 0,1
donors = 1,2
""",
    )
    _, groups = read_analysis(transfer / "transfer.%05T.bp")
    matrix = groups["theory/transfers"]["matrix"]
    assert {"UU", "PU", "SUP", "USP", "SS"} <= matrix.keys()
    assert (
        groups["theory/transfers"]["density_matrix"]["RR"].shape == matrix["UU"].shape
    )
    assert groups["theory/mediators"]["triad"]["UU"].shape[0] == 2
    for terms, message in (
        ("BB", "'BB' is unknown or not available"),
        ("", "selects no transfer"),
        ("UU\nelsasser = true", "Hydro analysis cannot use"),
    ):
        expect_failure(
            executable,
            root / "terms",
            ranks,
            common + f"\n<theory/transfers>\nterms = {terms}\n",
            message,
        )
    expect_failure(
        executable,
        root / "conflict",
        ranks,
        common
        + """
<energy_transfer>
mhd_mode = compressible
""",
        "Conflicting settings for energy_transfer/mhd_mode and analysis/input/physics",
    )
    print("PASS grouped unit selection, BP5 mesh components, and input alias conflicts")


def histogram_reference(attrs, data, rho, u, b, p, tolerance):
    u2 = np.sum(u**2, axis=0)
    gamma = attrs["mhd_gamma"]
    quantities = {
        "rho": rho,
        "pressure": p,
        "speed": np.sqrt(u2),
        "sound_speed": np.sqrt(gamma * p / rho),
        "sonic_mach": np.sqrt(u2 * rho / (gamma * p)),
        "kinetic_energy": 0.5 * rho * u2,
        "internal_energy": p / (gamma - 1),
    }
    weak_fields = {}
    if b is not None:
        b2 = np.sum(b**2, axis=0)
        weak = b2 <= attrs["mhd_theory_field_floor"] ** 2
        safe_b2 = np.where(weak, 1, b2)
        quantities.update(
            magnetic_strength=np.sqrt(b2),
            alfven_speed=np.sqrt(b2 / rho),
            alfven_mach=np.sqrt(u2 * rho / safe_b2),
            plasma_beta=2 * p / safe_b2,
            magnetic_energy=b2 / 2,
        )
        weak_fields = {"alfven_mach": weak, "plasma_beta": weak}

    edges = np.asarray(attrs["mhd_theory_log10_bin_edges"])
    count = edges.size - 1

    def assign(name):
        with np.errstate(divide="ignore"):
            log = np.log10(quantities[name])
        indices = np.searchsorted(edges, log, side="right") - 1
        indices = np.where(indices < 0, count, indices)
        indices = np.where(log >= edges[-1], count + 1, indices)
        return np.where(weak_fields.get(name, False), count + 2, indices)

    hist = data["theory_state_joint"]
    pairs = np.atleast_1d(attrs["mhd_theory_joint_pairs"])
    assert hist.shape == (len(pairs), count + 4, count + 4, 2)
    for pair, actual in zip(pairs, hist, strict=True):
        x, y = pair.split(":")
        expected = np.zeros_like(actual)
        idx = assign(x), assign(y)
        np.add.at(expected[..., 0], idx, 1)
        np.add.at(expected[..., 1], idx, rho)
        np.testing.assert_array_equal(actual[..., 0], expected[..., 0], err_msg=pair)
        np.testing.assert_allclose(actual[..., 1], expected[..., 1], rtol=tolerance)
        for weight in attrs["mhd_theory_joint_weights"]:
            _, pdf = conditional_pdf(attrs, data, pair, weight)
            occupied = np.isfinite(pdf).any(axis=1)
            np.testing.assert_allclose(pdf[occupied] @ np.diff(edges), 1.0)
    summarize(attrs, data, upper_mode=24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 5e-6 if args.single else 3e-11
    n = 16
    rho, velocity, magnetic, pressure, force = manufactured(n)
    options = dict(
        mhd_theory="true",
        mhd_theory_log_bins=8,
        mhd_theory_log_min=-1,
        mhd_theory_log_max=1,
        mhd_forcing="true",
    )

    def analyze(root, name, fields, conserved=False, **settings):
        source = root / (name + ".bp")
        write_input(source, *fields, conserved=conserved)
        case = root / name
        quantity = "conserved" if conserved else "primitive"
        run(
            args.executable,
            case,
            args.ranks,
            deck(
                n,
                (n, n // 2, n // 2),
                input_file=source,
                input_quantity_type=quantity,
                **(options | settings),
            ),
        )
        return read_output(case / "transfer.%05T.bp")

    with tempfile.TemporaryDirectory(prefix="snapshot-joint-") as directory:
        root = Path(directory)
        # Exercise zero-speed underflow, weak field, and upper-tail overflow.
        u, b = velocity.copy(), magnetic.copy()
        u[:, :2] = 0
        b[:, 2:4] = 0
        b[:, 4:6] = 0.01
        attrs, data = analyze(
            root,
            "mhd_joint",
            (rho, u, b, pressure, force),
            mhd_theory_only="true",
            mhd_theory_joint_pairs="rho:sonic_mach,alfven_mach:plasma_beta,magnetic_strength:alfven_speed",
        )
        histogram_reference(attrs, data, rho, u, b, pressure, tol)
        hist = data["theory_state_joint"]
        assert hist[0, :, 8, 0].sum() > 0
        assert hist[1, 10, 10, 0].sum() > 0
        assert hist[1, :, 9, 0].sum() > 0
        print("PASS MHD histogram axes, cell and mass weights, and exceptional bins")

        resume = root / "resumed_joint"
        settings = deck(
            n,
            (n, n // 2, n // 2),
            input_file=root / "mhd_joint.bp",
            mhd_theory_only="true",
            mhd_theory_joint_pairs="all",
            checkpoint_interval=1e-9,
            **options,
        )
        interrupt(args.executable, resume, args.ranks, settings, 3)
        run(args.executable, resume, args.ranks, settings)
        log = (resume / "run.log").read_text()
        assert (
            "Restored " in log and "Computing joint histogram rho:pressure" not in log
        )
        resumed_attrs, resumed_data = read_output(resume / "transfer.%05T.bp")
        assert len(resumed_attrs["mhd_theory_joint_pairs"]) == 66
        histogram_reference(resumed_attrs, resumed_data, rho, u, b, pressure, tol)
        print("PASS completed joint histograms are reused on restart")

        mediator = dict(mhd_mediators="all", mhd_mediator_donors="1,2")
        fields = rho, velocity, None, pressure, force
        attrs, hydro = analyze(
            root,
            "hydro",
            fields,
            mhd_mode="hydro",
            mhd_theory_joint_pairs="all",
            **mediator,
        )
        assert attrs["mhd_mode"] == "hydro"
        assert len(attrs["mhd_theory_joint_pairs"]) == 21
        assert {"energy_b", "BB", "z_plus_total", "theory_octave_mach"}.isdisjoint(
            hydro
        )
        histogram_reference(attrs, hydro, rho, velocity, None, pressure, tol)

        _, conserved = analyze(
            root,
            "hydro_conserved",
            fields,
            conserved=True,
            mhd_mode="hydro",
            **mediator,
        )
        _, zero_field = analyze(
            root,
            "mhd_zero",
            (rho, velocity, np.zeros_like(magnetic), pressure, force),
            **mediator,
        )
        for key in (
            "UU",
            "PU",
            "SUP",
            "USP",
            "SS",
            "RR",
            "FU",
            "mechanical_total",
            "triad_UU",
            "triad_SUP",
            "energy_u",
            "energy_internal",
            "mass_spectrum",
        ):
            np.testing.assert_allclose(
                hydro[key], zero_field[key], rtol=tol, atol=tol, err_msg=key
            )
            # Reconstructing primitive fields adds input-precision roundoff,
            # which is amplified in nearly cancelling shell entries.
            scale = max(1, np.max(np.abs(hydro[key])))
            np.testing.assert_allclose(
                hydro[key],
                conserved[key],
                rtol=tol,
                atol=2 * tol * scale,
                err_msg=key,
            )

        # Check physical units and the transpose relation independently of MHD.
        expected = np.sum(pressure * Fourier(n).div(velocity))
        np.testing.assert_allclose(hydro["PU"].sum(), expected, rtol=tol, atol=tol * n)
        exchange_scale = max(1, np.max(np.abs(hydro["SUP"])))
        np.testing.assert_allclose(
            hydro["SUP"], -hydro["USP"].T, rtol=0, atol=2 * tol * exchange_scale
        )
        np.testing.assert_allclose(
            hydro["energy_u"].sum(),
            0.5 * (rho * np.sum(velocity**2, axis=0)).sum(),
            rtol=tol,
        )
        print(
            "PASS hydro primitive and conserved inputs, transfers, mediators, and spectra"
        )

        coarse = root / "coarse.bp"
        restrict = deck(
            n,
            (n, n // 2, n // 2),
            input_file=root / "hydro.bp",
            mhd_mode="hydro",
            low_pass_only="true",
            low_pass_resolution=8,
            low_pass_output=coarse,
        )
        for _ in range(2):
            run(args.executable, root / "restrict", args.ranks, restrict)
        assert (
            "Analysis already complete" in (root / "restrict" / "run.log").read_text()
        )
        with adios2.FileReader(str(coarse)) as reader:
            assert set(reader.available_variables()) == {
                "rho",
                "pres",
                "vel_x",
                "vel_y",
                "vel_z",
            }
        print("PASS hydro low-pass export and restart without magnetic fields")
        check_grouped(args.executable, root, args.ranks, n)


if __name__ == "__main__":
    main()
