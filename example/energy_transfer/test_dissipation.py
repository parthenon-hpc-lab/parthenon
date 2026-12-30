#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Check viscous, resistive and cleaning rates per shell, and the budget report."""

import argparse
from pathlib import Path
import sys
import tempfile

import adios2
import numpy as np

from test_mhd import Fourier, deck, manufactured, read_output, run, write_input

sys.path.insert(0, str(Path(__file__).resolve().parent / "verification"))
import theory_report  # noqa: E402

VISCOSITY, RESISTIVITY = 0.03, 0.05


def reference(rho, velocity, magnetic, psi, edges):
    f = Fourier(rho.shape[0])
    gradient = np.array([f.grad(component) for component in velocity])
    stress = gradient + gradient.swapaxes(0, 1)
    for i in range(3):
        stress[i, i] -= 2 / 3 * np.trace(gradient)
    stress = VISCOSITY * rho * stress
    force = np.array([f.div(row) for row in stress]) / np.sqrt(rho)

    def curl(v):
        g = np.array([f.grad(component) for component in v])
        return np.array([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]])

    sources = {
        "viscous": (np.sqrt(rho) * velocity, force),
        "resistive": (magnetic, -RESISTIVITY * curl(curl(magnetic))),
        "cleaning": (magnetic, -f.grad(psi)),
    }
    return {
        name: np.array(
            [np.sum(f.cut(x, lo, hi) * rhs) for lo, hi in zip(edges, edges[1:])]
        )
        for name, (x, rhs) in sources.items()
    }


def append(path, psi):
    """Add the cleaning field to a snapshot, since write_input covers ideal fields."""
    with adios2.FileReader(str(path)) as reader:
        data = {name: reader.read(name) for name in reader.available_variables()}
    data["psi"] = psi
    target = path.with_name("psi_" + path.name)
    with adios2.Stream(str(target), "w") as stream:
        for _ in stream.steps(1):
            for name, value in data.items():
                a = np.ascontiguousarray(value, dtype=np.float64)
                stream.write(name, a, a.shape, (0, 0, 0), a.shape)
    return target


def check_effective_dissipation():
    """Recover the coefficients and lengths of losses that contain numerical ones."""
    nu, eta, box, n, rho = 0.02, 0.005, 2.0, 8, 1.5
    unit = {
        "viscous": np.array([0.0, 1.0, 4.0, 0.5]),
        "resistive": np.array([0.0, 2.0, 3.0, 0.5]),
    }
    forced = np.array([0, 0, 0, 1])
    exports = {}
    for i in range(3):
        attrs = {
            "mhd_mode": "compressible",
            "mhd_resolution": n,
            "mhd_box_length": box,
            "mhd_rho_mean": rho,
            "input_time": 0.1 * i,
        }
        data = {
            # The error of the forced shell must not enter the total.
            "energy_u": 5
            + 0.1 * i * (100 * forced - nu * unit["viscous"]) * n**3,
            "energy_b": 5 - 0.1 * i * eta * unit["resistive"] * n**3,
            "rate_viscous_unit": -unit["viscous"] * n**3,
            "rate_resistive_unit": -unit["resistive"] * n**3,
            # Only a part of the viscous loss is explicit.
            "rate_viscous": -nu / 4 * unit["viscous"] * n**3,
            "FU": np.ones((4, 4)),
            "rate_FU": 101 * forced * n**3,
        }
        for name in ("UU", "BUT", "BUPbb", "PU", "BB", "UBTb", "UBPbb"):
            data["rate_" + name] = np.zeros(4)
        exports[i] = attrs, data
    scales = dict(
        velocity_rms=3.0, velocity_integral_length=0.5, velocity_taylor_length=0.2
    )
    load, theory_report.load = theory_report.load, exports.get
    try:
        result = theory_report.budget(*exports[1], 0, 2, scales)["effective_dissipation"]
    finally:
        theory_report.load = load
    for name, value in (("viscosity", nu), ("resistivity", eta)):
        np.testing.assert_allclose(result[name]["total"], value)
        np.testing.assert_allclose(result[name]["by_shell"][1:3], value)
        assert np.isnan(result[name]["by_shell"][0])
    np.testing.assert_array_equal(result["viscosity"]["shells_in_total"], forced == 0)
    viscous, resistive = 5.5 * nu, 5.5 * eta
    for name, rate in (("total_rate", viscous + resistive), ("own_rate", viscous)):
        lengths = result["kolmogorov"][name]
        expected = (nu**3 * rho / rate) ** 0.25
        np.testing.assert_allclose(lengths["viscous"]["length"], expected)
        np.testing.assert_allclose(lengths["viscous"]["cells"], expected * n / box)
        # Pm = 4
        np.testing.assert_allclose(
            lengths["resistive_high_prandtl"]["length"], expected / 2
        )
        rate = resistive if name == "own_rate" else rate
        np.testing.assert_allclose(
            lengths["resistive"]["length"], (eta**3 * rho / rate) ** 0.25
        )
    # The estimate for Pm > 1 is absent for Pm < 1.
    swapped = theory_report.dissipation_lengths(attrs, eta, nu, resistive, viscous)
    np.testing.assert_allclose(
        swapped["own_rate"]["resistive"]["length"], (nu**3 * rho / viscous) ** 0.25
    )
    assert set(swapped["own_rate"]) == {"viscous", "resistive"}
    np.testing.assert_allclose(result["scales"]["reynolds_number"], 3 * 0.5 / nu)
    np.testing.assert_allclose(result["scales"]["magnetic_prandtl_number"], 4)
    print("PASS effective dissipation from the budget", flush=True)


def check_budget():
    """Exact cancellation for energies that follow fluctuating rates."""
    times = np.array([0.0, 0.1, 0.4])
    forcing = np.array([1.0, 3.0, -2.0])  # piecewise linear in time
    other = -0.5
    steps = np.diff(times) * ((forcing[1:] + forcing[:-1]) / 2 + 2 * other)
    energy = np.concatenate(([5.0], 5 + np.cumsum(steps)))
    exports = {}
    for i, t in enumerate(times):
        attrs = {"mhd_mode": "hydro", "mhd_resolution": 1, "input_time": t}
        data = {
            "energy_u": energy[i : i + 1],
            "FU": np.ones((1, 1)),
            "rate_FU": forcing[i : i + 1],
            "rate_UU": np.array([other]),
            "rate_PU": np.array([0.0]),
            "rate_viscous": np.array([other]),
        }
        exports[i] = attrs, data
    load, theory_report.load = theory_report.load, exports.get
    try:
        result = theory_report.budget(*exports[1], 0, 2)
    finally:
        theory_report.load = load
    kinetic = result["energy_u"]
    np.testing.assert_allclose(kinetic["residual_per_cell"], 0, atol=1e-14)
    np.testing.assert_allclose(kinetic["dissipation_per_cell"], other)
    assert result["explicit_terms"] == ["viscous"]
    print("PASS budget with rates that vary within the bracket", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    tol = 2e-4 if args.single else 1e-11
    check_budget()
    check_effective_dissipation()

    n = 16
    rho, velocity, magnetic, pressure, _ = manufactured(n)
    # The longitudinal part of B is subject to cleaning, but not to resistivity.
    x = np.arange(n) * 2 * np.pi / n
    magnetic = magnetic + np.array([1, 0, 0])[:, None, None, None] * np.sin(2 * x)
    psi = 0.3 * np.cos(2 * x) + 0.1 * np.sin(x)[:, None, None] * np.ones((n,) * 3)
    with tempfile.TemporaryDirectory(prefix="mhd-dissipation-") as directory:
        root = Path(directory)
        for label, field in (("mhd", magnetic), ("hydro", None)):
            source = root / (label + ".bp")
            write_input(source, rho, velocity, field, pressure)
            options = dict(viscosity=VISCOSITY)
            if field is not None:
                source = append(source, psi)
                options.update(resistivity=RESISTIVITY, read_psi="true")
            settings = deck(
                n,
                (n, n // 2, n // 2),
                input_file=source,
                mhd_mode="compressible" if field is not None else "hydro",
            )
            settings += "<analysis/input>\n"
            settings += "".join(f"{key} = {value}\n" for key, value in options.items())
            run(args.executable, root / label, args.ranks, settings)
            attrs, data = read_output(root / label / "transfer.%05T.bp")
            expected = reference(
                rho,
                velocity,
                np.zeros_like(velocity) if field is None else field,
                psi,
                attrs["mhd_shell_edges"],
            )
            if field is None:
                expected = {"viscous": expected["viscous"]}
                assert "rate_resistive" not in data and "rate_cleaning" not in data
            for name, values in expected.items():
                np.testing.assert_allclose(
                    data["rate_" + name],
                    values,
                    rtol=0,
                    atol=tol * max(1, np.max(np.abs(values))),
                    err_msg=f"{label} {name}",
                )
                assert np.max(np.abs(values)) > 1e-3
                if name == "cleaning":
                    assert "rate_cleaning_unit" not in data
                    continue
                coefficient = VISCOSITY if name == "viscous" else RESISTIVITY
                np.testing.assert_allclose(
                    data[f"rate_{name}_unit"] * coefficient, data["rate_" + name]
                )
            report = theory_report.dissipation(attrs, data)
            epsilon = -sum(
                expected[name].sum()
                for name in ("viscous", "resistive")
                if name in expected
            ) / rho.sum()
            np.testing.assert_allclose(
                report["kolmogorov"]["total_rate"]["viscous"]["length"],
                (VISCOSITY**3 / epsilon) ** 0.25,
                rtol=100 * tol,
            )
            print(f"PASS explicit terms, {label}", flush=True)


if __name__ == "__main__":
    main()
