#!/usr/bin/env python3
"""Check reduced BP5 results and plot verification diagnostics."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_mhd import read_output


def relative_error(a, b, scale=None):
    if scale is None:
        scale = max(np.max(np.abs(a)), np.max(np.abs(b)), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b)) / scale)


def has_all_terms(data):
    """Whether an export has the transfers of both bases that the checks compare."""
    totals = {"mechanical_total", "z_plus_total", "z_minus_total"}
    return totals | {"SUP", "USP", "SS", "RR"} <= data.keys()


def check(attrs, data):
    if not has_all_terms(data):
        raise ValueError("The checks need an MHD export with all transfer terms")
    scale = max(
        np.max(np.abs(data[term])) for term in ("UU", "BB", "BUT", "UBTb", "PU")
    )
    scale = max(scale, np.finfo(float).tiny)
    tol = 1e-5 if attrs["mhd_real_bits"] == 32 else 2e-10
    residual = {}
    required = {}

    def record(name, actual, expect, verify=True, normalization=scale):
        value = relative_error(actual, expect, normalization)
        residual[name] = value
        if verify:
            required[name] = value

    energy = data["energy_u"] + data["energy_b"]
    energy_scale = max(np.max(np.abs(energy)), np.finfo(float).tiny)
    record(
        "mechanical_energy_basis",
        data["energy_plus"] + data["energy_minus"],
        energy,
        normalization=energy_scale,
    )
    record(
        "weighted_cross_helicity_basis",
        data["energy_plus"] - data["energy_minus"],
        data["weighted_cross_helicity"],
        normalization=energy_scale,
    )
    if attrs.get("mhd_density_fraction") == 0:
        record(
            "constant_density_cross_helicity",
            data["weighted_cross_helicity"],
            np.sqrt(attrs["mhd_rho_mean"]) * data["cross_helicity"],
            normalization=energy_scale,
        )
    for sign in ("plus", "minus"):
        record(f"{sign}_basis", data[f"z_{sign}_total"], data[f"z_{sign}_transformed"])
        record(
            f"{sign}_flux_basis",
            data[f"flux_z_{sign}_total"],
            data[f"flux_z_{sign}_transformed"],
        )
    record(
        "mechanical_basis",
        data["z_plus_total"] + data["z_minus_total"],
        data["mechanical_total"],
    )
    record(
        "mechanical_flux_basis",
        data["flux_z_plus_total"] + data["flux_z_minus_total"],
        data["flux_mechanical_total"],
    )
    kinetic = sum(data[k] for k in ("UU", "BUT", "BUPbb", "PU"))
    if "FU" in data:
        kinetic += data["FU"]
    record(
        "kinetic_mixed_basis",
        (data["mechanical_total"] + data["z_plus_mixed"] + data["z_minus_mixed"]) / 2,
        kinetic,
    )
    for left, right in (
        ("UU", "UU"),
        ("BB", "BB"),
        ("BUT", "UBTb"),
        ("BUPbb", "UBPbb"),
        ("SS", "SS"),
        ("RR", "RR"),
        ("SUP", "USP"),
    ):
        record(f"pair_{left}_{right}", data[left], -data[right].T)
    if "PU_inverse_density" in data:
        for left, right in (("BUT", "UBTb"), ("BUPbb", "UBPbb"), ("SUP", "USP")):
            record(
                f"inverse_density_pair_{left}_{right}",
                data[f"{left}_inverse_density"],
                -data[f"{right}_inverse_density"].T,
            )
        if attrs.get("mhd_include_mean") and attrs.get("mhd_include_overflow"):
            record(
                "inverse_density_pressure_work_sum",
                data["SUP_inverse_density"].sum(axis=1),
                data["PU_inverse_density"].sum(axis=1),
            )
        for term in ("BUT", "UBTb", "BUPbb", "UBPbb", "PU", "SUP", "USP"):
            record(
                f"inverse_density_magnitude_{term}",
                data[f"{term}_inverse_density"],
                0.0,
                verify=False,
            )
    if attrs.get("mhd_include_mean") and attrs.get("mhd_include_overflow"):
        record("pressure_work_sum", data["SUP"].sum(axis=1), data["PU"].sum(axis=1))
        if "mhd_pressure_dilatation" in attrs:
            record(
                "pressure_dilatation",
                data["PU"].sum(),
                attrs["mhd_pressure_dilatation"],
            )
        ideal = sum(
            data[name].sum()
            for name in (
                "UU",
                "BB",
                "BUT",
                "UBTb",
                "BUPbb",
                "UBPbb",
                "SUP",
                "USP",
                "SS",
            )
        )
        record("adiabatic_ideal_exchange", ideal, 0.0)
    if attrs["mhd_mode"] == "incompressible":
        for term in ("BUPbb", "UBPbb", "PU"):
            record(f"incompressible_{term}", data[term], 0.0)
        # Products of two grid-resolved fields can alias. Check and report how
        # large the discrete coupling is on this snapshot, independently of
        # the exact discrete change-of-basis checks above.
        for term in ("z_plus_coupling", "z_minus_coupling"):
            record(f"incompressible_{term}", data[term], 0.0, verify=False)
        for sign in ("plus", "minus"):
            classical = f"z_{sign}_classical"
            if classical in data:
                record(
                    f"{classical}_defect",
                    data[classical],
                    data[f"z_{sign}_cascade"],
                    verify=False,
                )
    for exact, split in (
        ("UU", "UU_legacy"),
        ("BB", "BB_legacy"),
        ("UBTb", "UBTb_split"),
    ):
        if split in data:
            record(f"product_rule_{exact}", data[exact], data[split], verify=False)
    if attrs.get("mhd_mediator_shells") == list(
        range(len(attrs["mhd_shell_edges"]) - 1)
    ):
        donor = attrs["mhd_mediator_donor_shells"]
        for label, item in data.items():
            if label.startswith("triad_"):
                record(
                    label,
                    item.sum(axis=0),
                    data[label.removeprefix("triad_")][:, donor],
                )
    failures = {
        name: value
        for name, value in required.items()
        if not np.isfinite(value) or value > tol
    }
    return {
        "tolerance": tol,
        "transfer_scale": float(scale),
        "residuals": residual,
        "max_required_residual": max(required.values()),
        "failures": failures,
    }


def compare(first, second, data1, data2):
    # Compare per-cell spatial sums only at common physical cutoffs.
    k1 = np.asarray(first["mhd_shell_edges"]) * (2 * np.pi / first["mhd_box_length"])
    k2 = np.asarray(second["mhd_shell_edges"]) * (2 * np.pi / second["mhd_box_length"])
    i, j = np.nonzero(np.isclose(k1[:, None], k2[None, :], rtol=2e-6, atol=1e-12))
    internal = (i > 0) & (j > 0) & (i < len(k1) - 1) & (j < len(k2) - 1) & (k1[i] > 0)
    i, j = i[internal], j[internal]
    fluxes = {}
    for term in ("mechanical_total", "UU", "BB", "PU", "z_plus_total", "z_minus_total"):
        a = data1[f"flux_{term}"][i] / first["mhd_resolution"] ** 3
        b = data2[f"flux_{term}"][j] / second["mhd_resolution"] ** 3
        fluxes[term] = {"first": a.tolist(), "second": b.tolist()}
    return {"wavenumbers": k1[i].tolist(), "fluxes": fluxes}


def plot_case(attrs, data, report, destination):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    cells = attrs["mhd_resolution"] ** 3
    cutoff = np.asarray(attrs["mhd_shell_edges"]) * (
        2 * np.pi / attrs["mhd_box_length"]
    )
    select = cutoff > 0
    for term in ("mechanical_total", "UU", "BB", "PU", "z_plus_total", "z_minus_total"):
        axes[0, 0].plot(
            cutoff[select], data[f"flux_{term}"][select] / cells, "o-", label=term
        )
    axes[0, 0].axhline(0, color="0.5")
    axes[0, 0].set(
        xscale="log", xlabel="Physical cutoff wavenumber", ylabel="Flux per cell"
    )
    axes[0, 0].legend(fontsize="small", ncol=2)
    for ax, term in zip((axes[0, 1], axes[1, 0]), ("mechanical_total", "PU")):
        matrix = data[term] / cells
        lim = max(np.max(np.abs(matrix)), np.finfo(float).eps)
        im = ax.imshow(matrix, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set(title=term, xlabel="Donor shell", ylabel="Receiver shell")
        fig.colorbar(im, ax=ax, label="Transfer per cell")
    residual = report["residuals"]
    names = [
        name
        for name in residual
        if name.endswith("_basis") or name.startswith("product_rule_")
    ]
    axes[1, 1].barh(names, [max(residual[name], 1e-18) for name in names])
    axes[1, 1].axvline(report["tolerance"], color="C1")
    axes[1, 1].set(xscale="log", xlabel="Residual / transfer scale")
    fig.suptitle(
        f"{attrs['mhd_mode']} · {attrs['mhd_resolution']}³ · {attrs['mhd_execution_space']}"
    )
    fig.savefig(destination, dpi=145)
    plt.close(fig)
    if "triad_UU" in data:
        fig, ax = plt.subplots(layout="constrained")
        for term in ("UU", "BB", "BUT", "BUPbb", "SUP"):
            magnitude = np.abs(data[f"triad_{term}"]).sum(axis=(1, 2)) / cells
            ax.plot(attrs["mhd_mediator_shells"], magnitude, "o-", label=term)
        ax.set(xlabel="Mediator shell", ylabel="Sum of absolute transfers per cell")
        ax.legend()
        fig.savefig(destination.with_name("mediators.png"), dpi=145)
        plt.close(fig)
    if "PU_inverse_density" in data:
        fig, ax = plt.subplots(layout="constrained")
        for term in ("BUT", "UBTb", "BUPbb", "UBPbb", "PU"):
            ax.plot(
                cutoff[select],
                data[f"flux_{term}_inverse_density"][select] / cells,
                "o-",
                label=term,
            )
        ax.axhline(0, color="0.5")
        ax.set(
            xscale="log",
            xlabel="Physical cutoff wavenumber",
            ylabel="Inverse-density flux contribution per cell",
        )
        ax.legend()
        fig.savefig(destination.with_name("inverse-density.png"), dpi=145)
        plt.close(fig)


def plot_comparison(result, title, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    k = result["wavenumbers"]
    for ax, terms in zip(
        axes,
        (("mechanical_total", "UU", "BB"), ("PU", "z_plus_total", "z_minus_total")),
    ):
        ax.axhline(0, color="0.5")
        for term in terms:
            values = result["fluxes"][term]
            (line,) = ax.plot(k, values["first"], "o-", label=term)
            ax.plot(k, values["second"], "x--", color=line.get_color())
        ax.set(
            xscale="log",
            xlabel="Common physical cutoff wavenumber",
            ylabel="Flux per cell",
        )
        ax.legend()
    fig.suptitle(
        title + "\nSolid circles mark the first run, dashed crosses mark the second"
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run_report(root, plots, additional):
    output, cases, locations = {}, {}, {}
    manifests = [
        json.loads((directory / "runs.json").read_text())
        for directory in (root, *additional)
    ]
    if len({manifest["snapshot"] for manifest in manifests}) != 1:
        raise ValueError(
            "Combine runs from one snapshot. Use --other to compare snapshots."
        )
    entries = {}
    for directory, manifest in zip((root, *additional), manifests):
        for name, entry in manifest["cases"].items():
            if name in entries:
                raise ValueError(f"Duplicate verification case {name}")
            entries[name] = entry
            locations[name] = directory / name
    for name, entry in entries.items():
        if name.startswith("restrict-"):
            continue
        path = locations[name] / "transfer.%05T.bp"
        attrs, data = read_output(path)
        case = check(attrs, data)
        case["attributes"] = attrs
        case["invocation"] = entry
        output[name] = case
        cases[name] = attrs, data
        if plots:
            plot_case(attrs, data, case, locations[name] / "verification.png")
    comparisons = {}
    native = max((attrs["mhd_resolution"] for attrs, _ in cases.values()), default=0)
    for name, (attrs, data) in cases.items():
        if name.endswith("-cpu"):
            gpu = name.removesuffix("-cpu") + "-gpu"
            if gpu in cases:
                other_attrs, other = cases[gpu]
                np.testing.assert_array_equal(
                    attrs["mhd_shell_edges"], other_attrs["mhd_shell_edges"]
                )
                scale = output[gpu]["transfer_scale"]
                differences = {
                    term: relative_error(actual, other[term], scale)
                    for term, actual in data.items()
                    if term in other
                    and actual.ndim == 2
                    and not term.startswith("triad_")
                }
                maximum = max(differences.values())
                output[name]["gpu_agreement"] = differences
                if maximum > 1e-5:
                    output[name]["failures"]["gpu_agreement"] = maximum
        if name.endswith("-compressible-gpu"):
            token = name.split("-")[0]
            alternatives = [
                f"{token}-{mode}-gpu" for mode in ("frozen", "incompressible", "raw")
            ]
            if int(token) != native:
                alternatives.append(f"{native}-compressible-gpu")
            for alternative in alternatives:
                if alternative in cases:
                    a, b = cases[alternative]
                    key = f"{name} vs {alternative}"
                    comparisons[key] = compare(attrs, a, data, b)
                    if plots and comparisons[key]["wavenumbers"]:
                        plot_comparison(
                            comparisons[key],
                            key,
                            locations[name] / f"compare-{alternative}.png",
                        )
    report = {"cases": output, "comparisons": comparisons}
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, result in output.items():
        if result["failures"]:
            print(f"FAIL {name}: {result['failures']}")
        else:
            print(
                f"PASS {name}: largest normalized required residual "
                f"{result['max_required_residual']:.3g}"
            )
    return bool([name for name, result in output.items() if result["failures"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="directory with runs.json from snapshot.py"
    )
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--additional",
        type=Path,
        nargs="*",
        default=[],
        help="additional run directories for the same snapshot",
    )
    parser.add_argument(
        "--other", type=Path, help="second snapshot runner output to compare"
    )
    parser.add_argument("--case", help="first run label to compare")
    parser.add_argument("--other-case", help="second run label to compare")
    args = parser.parse_args()
    if args.other:

        def case_path(root, case):
            manifest = json.loads((root / "runs.json").read_text())
            if case is None:
                case = max(
                    (
                        name
                        for name in manifest["cases"]
                        if name.endswith("-compressible-gpu")
                    ),
                    key=lambda name: int(name.split("-")[0]),
                )
            return root / case / "transfer.%05T.bp"

        first, data1 = read_output(case_path(args.output, args.case))
        second, data2 = read_output(case_path(args.other, args.other_case))
        result = compare(first, second, data1, data2)
        print(json.dumps(result, indent=2))
        if args.plots and result["wavenumbers"]:
            plot_comparison(
                result, "Snapshot comparison", args.output / "snapshot-comparison.png"
            )
    else:
        sys.exit(run_report(args.output, args.plots, args.additional))


if __name__ == "__main__":
    main()
