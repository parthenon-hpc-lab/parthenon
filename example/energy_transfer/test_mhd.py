#!/usr/bin/env python3
"""Check MHD transfer operators against full-complex FFTs of manufactured fields."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import adios2
import numpy as np

from analysis_output import read_output


def deck(resolution, blocks, length=2 * np.pi, **options):
    lines = [
        "<parthenon/job>",
        "problem_id = energy_transfer",
        "<parthenon/mesh>",
        "refinement = none",
        "num_packs = 1",
        "nghost = 2",
    ]
    for axis in "123":
        lines.extend(
            [
                f"nx{axis} = {resolution}",
                f"x{axis}min = 0",
                f"x{axis}max = {length:.17g}",
                f"ix{axis}_bc = periodic",
                f"ox{axis}_bc = periodic",
            ]
        )
    lines.append("<parthenon/meshblock>")
    lines.extend(f"nx{axis} = {size}" for axis, size in zip("123", blocks))
    lines.append("<energy_transfer>")
    settings = dict(
        binning="lin",
        num_shells=4,
        compute_UU="false",
        compute_spec_U="false",
        mhd_mode="compressible",
        output_file="transfer",
    )
    settings.update(options)
    lines.extend(f"{key} = {value}" for key, value in settings.items())
    return "\n".join(lines) + "\n"


def run(executable, directory, ranks, settings, launcher="mpiexec"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input").write_text(settings)
    command = [str(executable), "-i", "input"]
    if ranks > 1:
        command = [*launcher.split(), "-n", str(ranks), *command]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    log_path = directory / "run.log"
    try:
        with log_path.open("w") as log:
            subprocess.run(
                command,
                cwd=directory,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    except subprocess.CalledProcessError:
        print(
            f"Failure in {log_path}\n"
            + "\n".join(log_path.read_text().splitlines()[-60:]),
            flush=True,
        )
        raise


def write_input(
    path, density, u, b, pressure, acceleration=None, conserved=False, single=()
):
    """Write the fields in double precision, except for the names in single."""
    data = {"rho": density}
    vel_name = "mom" if conserved else "vel"
    magnetic_squared = np.sum(b**2, axis=0) if b is not None and conserved else 0
    data["total_energy" if conserved else "pres"] = (
        pressure / (5 / 3 - 1) + (density * np.sum(u**2, axis=0) + magnetic_squared) / 2
        if conserved
        else pressure
    )
    for i, d in enumerate("xyz"):
        data[f"{vel_name}_{d}"] = u[i] * density if conserved else u[i]
        if b is not None:
            data[f"mag_{d}"] = b[i]
        if acceleration is not None:
            data[f"acc_{d}"] = acceleration[i]
    with adios2.Stream(str(path), "w") as stream:
        for _ in stream.steps(1):
            for name, value in data.items():
                dtype = np.float32 if name in single else np.float64
                a = np.ascontiguousarray(value, dtype=dtype)
                stream.write(name, a, a.shape, (0, 0, 0), a.shape)


class Fourier:
    """Full-complex reference, using the same real Nyquist differentiation rule."""

    def __init__(self, n):
        k = np.fft.fftfreq(n) * n
        kz, ky, kx = np.meshgrid(k, k, k, indexing="ij")
        self.wave = np.array([kx, ky, kz])
        self.radius = np.linalg.norm(self.wave, axis=0)
        self.wave[np.abs(self.wave) == n // 2] = 0

    @staticmethod
    def fft(field):
        return np.fft.fftn(field, axes=(-3, -2, -1))

    @staticmethod
    def real(ft):
        return np.fft.ifftn(ft, axes=(-3, -2, -1)).real

    def derivative(self, field, d):
        return self.real(1j * self.wave[d] * self.fft(field))

    def grad(self, field):
        return np.array([self.derivative(field, d) for d in range(3)])

    def div(self, v):
        return sum(self.derivative(v[d], d) for d in range(3))

    def projection(self, v):
        k2 = (self.wave**2).sum(axis=0)
        v_ft = self.fft(v)
        longitudinal = np.divide(
            (self.wave * v_ft).sum(axis=0), k2, out=np.zeros_like(v_ft[0]), where=k2 > 0
        )
        return self.real(v_ft - self.wave * longitudinal)

    def cut(self, field, low, high):
        return self.real(
            self.fft(field) * ((self.radius > low) & (self.radius <= high))
        )

    def advect(self, v, field):
        return sum(v[d] * self.derivative(field, d) for d in range(3))

    def conservative(self, v, field):
        return sum(self.derivative(v[d] * field, d) for d in range(3))

    def skew(self, v, field):
        return 0.5 * (self.advect(v, field) + self.conservative(v, field))


def reference(fields, edges, mode, magnetic_projection=False, inverse_density=False):
    rho, u, b, pressure, force = fields
    f = Fourier(rho.shape[0])
    if mode in ("frozen", "incompressible"):
        rho = np.full_like(rho, rho.mean())
    if mode == "incompressible":
        u = f.projection(u)
    if mode == "incompressible" or magnetic_projection:
        b = f.projection(b)
    r = np.sqrt(rho)
    w, alfven, thermal = r * u, b / r, np.sqrt(3 * pressure)
    inverse_correction = (1 / r - 1 / np.sqrt(rho.mean())) if inverse_density else None
    spectra = [w, b, thermal, r, pressure, force]
    shells = [
        [f.cut(x, low, high) for low, high in zip(edges, edges[1:])] for x in spectra
    ]
    wks, bks, sks, rks, pks, aks = shells
    n = len(wks)
    matrices = {}

    def add(name, q, values):
        matrices.setdefault(name, np.zeros((n, n)))[:, q] += values

    def against(receivers, rhs):
        return np.array([np.sum(x * rhs) for x in receivers])

    for q, (wq, bq, sq, rq, pq, aq) in enumerate(zip(*shells)):
        rhs_w = {
            "UU": -f.skew(u, wq),
            "BUT": f.advect(alfven, bq),
            "BUPbb": -f.grad(np.sum(b * bq, axis=0)) / (2 * r),
            "PU": -f.grad(pq) / r,
            "FU": r * aq,
        }
        rhs_b = {
            "BB": -f.skew(u, bq),
            "UBTb": f.conservative(alfven, wq),
            "UBPbb": -b * f.div(wq / (2 * r)),
        }
        for term, rhs in rhs_w.items():
            add(term, q, against(wks, rhs))
        for term, rhs in rhs_b.items():
            add(term, q, against(bks, rhs))
        rw = sum(rhs_w.values())
        rb = sum(rhs_b.values())
        add("mechanical_total", q, against(wks, rw) + against(bks, rb))
        add("SUP", q, against(wks, -f.grad(thermal * sq / 3) / r))
        add("USP", q, against(sks, -thermal * f.div(wq / r) / 3))
        add("SS", q, against(sks, -f.skew(u, sq)))
        add("RR", q, against(rks, -f.skew(u, rq)))
        if inverse_density:
            correction = inverse_correction
            mediation = b * correction
            donor_div = f.div(wq * correction)
            add("BUT_inverse_density", q, against(wks, f.advect(mediation, bq)))
            add("UBTb_inverse_density", q, against(bks, f.conservative(mediation, wq)))
            add(
                "BUPbb_inverse_density",
                q,
                against(wks, -0.5 * correction * f.grad(np.sum(b * bq, axis=0))),
            )
            add("UBPbb_inverse_density", q, against(bks, -0.5 * b * donor_div))
            add("PU_inverse_density", q, against(wks, -correction * f.grad(pq)))
            add(
                "SUP_inverse_density",
                q,
                against(wks, -correction * f.grad(thermal * sq / 3)),
            )
            add("USP_inverse_density", q, against(sks, -thermal * donor_div / 3))
        add("UU_legacy", q, against(wks, -f.advect(u, wq) - 0.5 * wq * f.div(u)))
        add("BB_legacy", q, against(bks, -f.advect(u, bq) - 0.5 * bq * f.div(u)))
        add("UBTb_split", q, against(bks, f.advect(alfven, wq) + wq * f.div(alfven)))
        for s, label in ((1, "plus"), (-1, "minus")):
            zq, other = wq + s * bq, wq - s * bq
            zs = [(wk + s * bk) / 2 for wk, bk in zip(wks, bks)]
            opposite = [(wk - s * bk) / 2 for wk, bk in zip(wks, bks)]
            channels = {
                "cascade": -f.skew(u - s * alfven, zq),
                "coupling": s
                * (f.conservative(alfven, other) - f.advect(alfven, other))
                / 2,
                "magnetic_pressure": rhs_w["BUPbb"] + s * rhs_b["UBPbb"],
                "thermal_pressure": rhs_w["PU"],
                "forcing": rhs_w["FU"],
            }
            for term, rhs in channels.items():
                add(f"z_{label}_{term}", q, against(zs, rhs))
            add(f"z_{label}_total", q, against(zs, sum(channels.values())))
            add(f"z_{label}_transformed", q, against(zs, rw + s * rb))
            add(f"z_{label}_mixed", q, against(opposite, sum(channels.values())))
            for t, donor in ((1, "plus"), (-1, "minus")):
                zt = (wq + t * bq) / 2
                cu = -t * f.grad(np.sum(b * zt, axis=0)) / (2 * r)
                cb = -b * f.div(zt / (2 * r))
                add(
                    f"z_{label}_magnetic_pressure_from_{donor}",
                    q,
                    against(zs, cu + s * cb),
                )

    energies = {
        "energy_u": np.array([np.sum(wk**2) / 2 for wk in wks]),
        "energy_b": np.array([np.sum(bk**2) / 2 for bk in bks]),
    }
    energies["energy_internal"] = np.array([np.sum(sk**2) / 2 for sk in sks])
    energies["mass_spectrum"] = np.array([np.sum(rk**2) for rk in rks])
    energies["weighted_cross_helicity"] = np.array(
        [np.sum(wk * bk) for wk, bk in zip(wks, bks)]
    )
    b_ft = f.fft(b)
    k2 = (f.wave**2).sum(axis=0)
    curl_b = np.cross(f.wave, b_ft, axisa=0, axisb=0, axisc=0)
    a_vector = f.real(np.divide(1j * curl_b, k2, out=np.zeros_like(b_ft), where=k2 > 0))
    energies["cross_helicity"] = np.array(
        [np.sum(f.cut(u, lo, hi) * bk) for lo, hi, bk in zip(edges, edges[1:], bks)]
    )
    energies["magnetic_helicity"] = np.array(
        [
            np.sum(f.cut(a_vector, lo, hi) * bk)
            for lo, hi, bk in zip(edges, edges[1:], bks)
        ]
    )
    return matrices, energies


def check_run(attrs, data, fields, mode, tolerance):
    edges = np.asarray(attrs["mhd_shell_edges"])
    n = len(edges) - 1
    ref, energy = reference(
        fields, edges, mode, inverse_density="PU_inverse_density" in data
    )

    def equal(actual, expected, label, scale=None):
        scale = max(1.0, np.max(np.abs(expected))) if scale is None else scale
        np.testing.assert_allclose(
            actual, expected, atol=tolerance * scale, rtol=tolerance, err_msg=label
        )

    for name, expected in ref.items():
        equal(data[name], expected, name)
        equal(data["rate_" + name], expected.sum(axis=1), f"{name} rate")
        flux = [expected[s:, :s].sum() for s in range(n + 1)]
        equal(data["flux_" + name], flux, f"{name} flux")
    for name, expected in energy.items():
        equal(data[name], expected, name)
    equal(
        data["energy_plus"] + data["energy_minus"],
        data["energy_u"] + data["energy_b"],
        "mechanical energy in both bases",
    )
    equal(
        data["energy_plus"] - data["energy_minus"],
        data["weighted_cross_helicity"],
        "Elsasser imbalance",
    )
    equal(
        data["z_plus_total"] + data["z_minus_total"],
        data["mechanical_total"],
        "mechanical transfer in both bases",
    )
    equal(
        (
            data["z_plus_total"]
            + data["z_minus_total"]
            + data["z_plus_mixed"]
            + data["z_minus_mixed"]
        )
        / 2,
        sum(data[k] for k in ("UU", "BUT", "BUPbb", "PU", "FU")),
        "recover the standard kinetic reservoir",
    )
    transfer_scale = max(1.0, *(np.max(np.abs(matrix)) for matrix in ref.values()))
    for left, right in (
        ("UU", "UU"),
        ("BB", "BB"),
        ("BUT", "UBTb"),
        ("BUPbb", "UBPbb"),
        ("SS", "SS"),
        ("RR", "RR"),
        ("SUP", "USP"),
    ):
        equal(data[left], -data[right].T, f"{left}, {right} pair", transfer_scale)
    equal(
        data["SUP"].sum(axis=1), data["PU"].sum(axis=1), "complete pressure donor sum"
    )
    if "mhd_pressure_dilatation" in attrs:
        equal(
            data["PU"].sum(),
            attrs["mhd_pressure_dilatation"],
            "direct pressure dilatation",
            transfer_scale,
        )
    for name, values in data.items():
        if name.startswith("triad_"):
            equal(
                values.sum(axis=0),
                data[name.removeprefix("triad_")],
                name,
                transfer_scale,
            )
    if mode == "incompressible":
        for name in ("PU", "BUPbb", "UBPbb", "z_plus_coupling", "z_minus_coupling"):
            equal(data[name], np.zeros((n, n)), f"incompressible {name}")
        for sign in ("plus", "minus"):
            cascade = data[f"z_{sign}_cascade"]
            equal(cascade, -cascade.T, f"incompressible {sign} cascade")
            equal(
                data[f"z_{sign}_classical"],
                cascade,
                f"incompressible {sign} classical cascade",
            )
    return max(
        float(np.max(np.abs(data[name] - expected))) for name, expected in ref.items()
    )


def manufactured(n):
    rng = np.random.default_rng(42)
    f = Fourier(n)
    smooth = lambda field: f.cut(field, -1.0, 3.0)
    u, b, a = (smooth(rng.normal(size=(3, n, n, n))) for _ in range(3))
    u += np.array([0.24, -0.07, 0.13])[:, None, None, None]
    b += np.array([0.15, 0.07, 0.0])[:, None, None, None]
    density = (1.2 + 0.25 * smooth(rng.normal(size=(n, n, n)))) ** 2
    pressure = 1.05 + 0.3 * smooth(rng.normal(size=(n, n, n)))
    return density, u, b, pressure, a


def check_low_pass(executable, root, ranks, fields, blocks, atol):
    source = root / "primitive.bp"
    coarse = root / "restricted.bp"
    cutoff = 3.4
    run(
        executable,
        root / "restrict",
        ranks,
        deck(
            16,
            blocks,
            input_file=source,
            low_pass_resolution=8,
            low_pass_cutoff=cutoff,
            low_pass_output=coarse,
            low_pass_only="true",
            mhd_mode="none",
        ),
    )
    fine = Fourier(16)
    phase = np.exp(1j * np.pi / 16 * fine.wave.sum(axis=0))
    with adios2.FileReader(str(coarse)) as reader:
        assert reader.available_variables()["rho"]["Shape"] == "8, 8, 8"
        for name, field in (
            ("rho", fields[0]),
            ("vel_x", fields[1][0]),
            ("mag_z", fields[2][2]),
            ("pres", fields[3]),
        ):
            expected = fine.real(fine.fft(field) * (fine.radius < cutoff) * phase)[
                ::2, ::2, ::2
            ]
            np.testing.assert_allclose(reader.read(name), expected, atol=atol)
    print(
        "PASS distributed low-pass filtering and coarse cell-center sampling",
        flush=True,
    )


def check_primitive_elsasser(executable, root, ranks, blocks, tolerance):
    n = 16
    axis = 2 * np.pi * np.arange(n) / n
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    r = 1.2 + 0.01 * np.cos(x)
    u = np.array([np.sin(x) + 0.3 * np.cos(y), np.cos(z), np.sin(y)])
    b = np.array([0.3 + np.cos(y), np.sin(z), np.cos(x)])
    p = 1.05 + 0.3 * np.cos(z)
    source = root / "primitive-elsasser.bp"
    write_input(source, r**2, u, b, p)
    case = root / "primitive-elsasser"
    length = 3.0
    run(executable, case, ranks, deck(n, blocks, length=length, input_file=source))
    attrs, data = read_output(case / "transfer.%05T.bp")
    f = Fourier(n)
    alfven = b / r
    divergence = f.div(u)
    dr = -f.advect(u, r) - 0.5 * r * divergence
    du = (
        -f.advect(u, u)
        + f.advect(alfven, alfven)
        - alfven * f.div(alfven)
        - f.grad(p + 0.5 * (b**2).sum(axis=0)) / (r**2)
    )
    db = -f.advect(u, alfven) + f.advect(alfven, u) - 0.5 * alfven * divergence
    for sign, label in ((1, "plus"), (-1, "minus")):
        primitive = u + sign * alfven
        rate = (dr * primitive + r * (du + sign * db)) * (2 * np.pi / length)
        edges = attrs["mhd_shell_edges"]
        expected = [
            0.5 * np.sum(rate * f.cut(r * primitive, a, b))
            for a, b in zip(edges, edges[1:])
        ]
        scale = max(1.0, np.max(np.abs(expected)))
        np.testing.assert_allclose(
            data[f"rate_z_{label}_total"],
            expected,
            rtol=tolerance,
            atol=tolerance * scale,
        )
    print(
        "PASS primitive compressible Elsasser equations on a resolved fixture",
        flush=True,
    )


def check_log_edge(executable, root, ranks, blocks, tolerance):
    n = 16
    axis = 2 * np.pi * np.arange(n) / n
    _, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    density = 1 + 0.1 * np.cos(4 * (x + y))
    zero = np.zeros((3, n, n, n))
    source = root / "log-edge.bp"
    write_input(source, density, zero, zero, np.ones_like(density))
    case = root / "log-edge"
    run(executable, case, ranks, deck(n, blocks, input_file=source, binning="log"))
    attrs, data = read_output(case / "transfer.%05T.bp")
    edges = np.asarray(attrs["mhd_shell_edges"])
    receiving_bin = np.flatnonzero(edges == np.sqrt(32.0))[0] - 1
    expected = np.zeros(len(edges) - 1)
    expected[0] = n**3
    expected[receiving_bin] = n**3 * 0.1**2 / 2
    np.testing.assert_allclose(
        data["density_power"], expected, rtol=tolerance, atol=tolerance
    )
    print(
        "PASS precision-independent assignment of a mode on a logarithmic shell edge",
        flush=True,
    )


def check_nyquist(executable, root, ranks, blocks, tolerance):
    n = 16
    wave = np.broadcast_to((-1.0) ** np.arange(n), (n, n, n))
    zero = np.zeros_like(wave)
    source = root / "nyquist.bp"
    write_input(
        source,
        np.ones_like(wave),
        np.array([0.1 * wave, zero, zero]),
        np.zeros((3, n, n, n)),
        1.0 + 0.1 * wave,
    )
    case = root / "nyquist"
    run(executable, case, ranks, deck(n, blocks, input_file=source))
    _, data = read_output(case / "transfer.%05T.bp")
    assert data["energy_u"].sum() > 0
    for channel in ("UU", "SUP", "USP", "PU", "z_plus_total", "z_minus_total"):
        np.testing.assert_allclose(data[channel], 0, atol=tolerance)
    print("PASS real Nyquist differentiation convention", flush=True)


def check_sparse_mediators(executable, root, ranks, blocks, tolerance):
    case = root / "sparse-mediators"
    run(
        executable,
        case,
        ranks,
        deck(
            16,
            blocks,
            input_file=root / "primitive.bp",
            mhd_mediators="1,3",
            mhd_mediator_donors="0,2",
        ),
    )
    attrs, data = read_output(case / "transfer.%05T.bp")
    _, full = read_output(root / "compressible-primitive" / "transfer.%05T.bp")
    assert attrs["mhd_mediator_shells"] == [1, 3]
    assert attrs["mhd_mediator_donor_shells"] == [0, 2]
    for name, value in data.items():
        if name.startswith("triad_"):
            np.testing.assert_allclose(
                value, full[name][[1, 3]][:, :, [0, 2]], atol=tolerance, rtol=tolerance
            )
    print("PASS indexed partial mediator and donor coverage", flush=True)


def check_input_precision(executable, root, ranks, blocks, tolerance):
    """The precision of each input field may differ and does not affect the result."""
    fields = [
        None if field is None else np.float32(field).astype(np.float64)
        for field in manufactured(16)
    ]
    results = []
    for label, single in (("double", ()), ("mixed", ("rho", "vel_y", "mag_x", "mag_z"))):
        source = root / f"precision-{label}.bp"
        write_input(source, *fields, single=single)
        case = root / f"precision-{label}"
        run(executable, case, ranks, deck(16, blocks, input_file=source))
        results.append(read_output(case / "transfer.%05T.bp")[1])
    double, mixed = results
    assert double.keys() == mixed.keys()
    for name, value in mixed.items():
        scale = max(1.0, np.max(np.abs(double[name])))
        np.testing.assert_allclose(
            value, double[name], rtol=0, atol=tolerance * scale, err_msg=name
        )
    print("PASS input fields of different precision", flush=True)


def check_selection(executable, root, ranks, blocks, tolerance):
    """Selected terms equal those of the complete run, and no others are computed."""
    # The report imports this module, so it cannot be imported at the top.
    sys.path.insert(0, str(Path(__file__).parent / "verification"))
    from theory_report import summarize

    _, full = read_output(root / "compressible-primitive" / "transfer.%05T.bp")
    kinetic, magnetic = {"energy_u"}, {"energy_b", "magnetic_helicity", "cross_helicity"}
    both = {"energy_plus", "energy_minus", "residual_energy", "weighted_cross_helicity"}
    incompressible = {"UU", "BB", "BUT", "UBTb"}
    channels = {
        f"z_{sign}_{name}" for sign in ("plus", "minus") for name in ("cascade", "coupling")
    }
    rates = {"rate_viscous_unit", "rate_resistive_unit"}
    pairs, triads = "\n<theory/transfers>\n", "\n<theory/mediators>\n"
    for label, settings, transfers, others in (
        (
            "incompressible",
            pairs + "terms = incompressible\n",
            incompressible,
            kinetic | magnetic | both,
        ),
        (
            "elsasser",
            pairs + "terms = incompressible\nelsasser = true\n",
            incompressible | channels,
            kinetic | magnetic | both,
        ),
        (
            "gas",
            pairs + "terms = UU, USP\ndissipation = true\n",
            {"UU", "USP"},
            kinetic | {"energy_internal"} | rates,
        ),
        (
            "splits",
            pairs + "terms = UBTb,RR\nlegacy_split = true\ninverse_density = true\n",
            {"UBTb", "UBTb_split", "UBTb_inverse_density", "RR"},
            kinetic | magnetic | both | {"mass_spectrum", "density_power"},
        ),
        (
            "triads",
            pairs
            + "terms = BUT\n"
            + triads
            + "terms = UBTb,SUP\nshells = 1,3\ndonors = 0,2\n",
            {"BUT"},
            kinetic
            | magnetic
            | both
            | {"energy_internal", "triad_UBTb", "triad_SUP"},
        ),
    ):
        case = root / f"selection-{label}"
        run(
            executable,
            case,
            ranks,
            deck(16, blocks, input_file=root / "primitive.bp") + settings,
        )
        attrs, data = read_output(case / "transfer.%05T.bp")
        summarize(attrs, data, 24, 10)
        expected = others | {
            prefix + name for name in transfers for prefix in ("", "rate_", "flux_")
        }
        assert data.keys() == expected, (label, data.keys() ^ expected)
        for name, value in data.items():
            reference = full[name]
            if name.startswith("triad_"):
                reference = reference[[1, 3]][:, :, [0, 2]]
            scale = max(1.0, np.max(np.abs(reference)))
            np.testing.assert_allclose(
                value,
                reference,
                rtol=tolerance,
                atol=tolerance * scale,
                err_msg=f"{label}: {name}",
            )
    print("PASS selected terms without the products of the others", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="retain the verification artifacts here"
    )
    args = parser.parse_args()
    temporary = (
        tempfile.TemporaryDirectory(prefix="energy-transfer-mhd-")
        if args.output is None
        else None
    )
    root = Path(temporary.name if temporary else args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    fields = manufactured(16)
    primitive, conserved = root / "primitive.bp", root / "conserved.bp"
    write_input(primitive, *fields)
    write_input(conserved, *fields, conserved=True)
    blocks = (16, 8, 8)
    tolerance = 7e-6 if args.single else 4e-11
    for mode in ("compressible", "incompressible", "frozen"):
        for input_kind in (
            ("primitive", "conserved") if mode == "compressible" else ("primitive",)
        ):
            case = root / f"{mode}-{input_kind}"
            triads = (
                "all" if mode == "compressible" and input_kind == "primitive" else ""
            )
            run(
                args.executable,
                case,
                args.ranks,
                deck(
                    16,
                    blocks,
                    input_file=root / f"{input_kind}.bp",
                    input_quantity_type=input_kind,
                    mhd_mode=mode,
                    mhd_forcing="true",
                    mhd_pressure_donors="true",
                    **(
                        {"mhd_mediators": triads, "mhd_inverse_density": "true"}
                        if triads
                        else {}
                    ),
                ),
            )
            attrs, data = read_output(case / "transfer.%05T.bp")
            error = check_run(attrs, data, fields, mode, tolerance)
            print(
                f"PASS {mode}, {input_kind}, {args.ranks} rank(s), max transfer absolute error {error:.3g}",
                flush=True,
            )
    rho, u, _, pressure, acceleration = fields
    u = Fourier(16).projection(u)
    aligned = (np.ones_like(rho) * 4, u, 2 * u, pressure, np.zeros_like(acceleration))
    write_input(root / "aligned.bp", *aligned)
    case = root / "aligned"
    run(
        args.executable,
        case,
        args.ranks,
        deck(16, blocks, input_file=root / "aligned.bp", mhd_mode="incompressible"),
    )
    _, data = read_output(case / "transfer.%05T.bp")
    for s in ("plus", "minus"):
        np.testing.assert_allclose(data[f"z_{s}_cascade"], 0, atol=tolerance * 10)
    print("PASS single-polarity incompressible Alfvénic state", flush=True)
    check_low_pass(args.executable, root, args.ranks, fields, blocks, tolerance)
    check_primitive_elsasser(args.executable, root, args.ranks, blocks, tolerance)
    check_log_edge(args.executable, root, args.ranks, blocks, tolerance)
    check_nyquist(args.executable, root, args.ranks, blocks, tolerance)
    check_sparse_mediators(args.executable, root, args.ranks, blocks, tolerance)
    check_input_precision(args.executable, root, args.ranks, blocks, tolerance)
    check_selection(args.executable, root, args.ranks, blocks, tolerance)
    if temporary:
        temporary.cleanup()


if __name__ == "__main__":
    main()
