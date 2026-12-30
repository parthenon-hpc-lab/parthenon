#!/usr/bin/env python3
# This file was made in part with generative AI.
"""Verify compact MHD theory products and plot their measured scale ranges."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify import check, has_all_terms, read_output

P = "mhd_theory_"
D = "theory_"


def load(path):
    return read_output(path, include_provenance=True)


def divide(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(
        num, den, out=np.full(num.shape, np.nan, dtype=float), where=den != 0
    )


def named(attrs, data, record, labels):
    return dict(
        zip(attrs[P + labels], np.moveaxis(data[D + record], -1, 0), strict=True)
    )


def conditional_pdf(attrs, data, pair, weight="volume_cells"):
    """Return log10 bin edges and p(log10(second) | first bin) for regular bins."""
    edges = np.asarray(attrs[P + "log10_bin_edges"])
    index = np.atleast_1d(attrs[P + "joint_pairs"]).tolist().index(pair)
    column = attrs[P + "joint_weights"].index(weight)
    bins = edges.size - 1
    counts = data[D + "state_joint"][index, :bins, :bins, column]
    return edges, divide(counts, counts.sum(axis=1, keepdims=True) * np.diff(edges))


def histogram_quantiles(edges, counts, levels=(0.25, 0.5, 0.75)):
    """Quantiles from log10 bins, where counts end with underflow and overflow."""
    result = []
    for row in counts.reshape(-1, counts.shape[-1]):
        cdf = np.cumsum([row[-2], *row[:-2]])
        target = np.asarray(levels) * row.sum()
        inside = 10.0 ** np.interp(target, cdf, edges)
        inside[target < cdf[0]] = 0
        inside[target > cdf[-1]] = np.inf
        result.append(inside)
    return np.reshape(result, (*counts.shape[:-1], len(levels)))


def invert_scales(separation, parallel, perpendicular):
    """Parallel length with the perpendicular amplitude at each separation.

    Interpolates in log-log space where the parallel structure function grows.
    Amplitudes outside of the measured parallel range give NaN.
    """
    x = np.log(separation)
    good = np.isfinite(parallel) & (parallel > 0)
    rising = np.flatnonzero(good)
    for i in range(1, separation.size):
        if not good[i] or parallel[i] <= parallel[i - 1]:
            rising = rising[rising < i]
            break
    if rising.size < 2:
        return np.full(separation.shape, np.nan)
    target = np.log(np.where(perpendicular > 0, perpendicular, np.nan))
    return np.exp(
        np.interp(
            target, np.log(parallel[rising]), x[rising], left=np.nan, right=np.nan
        )
    )


def critical_balance(attrs, data, cone=10.0):
    """Eddy shape and chi from structure functions in the local field frame.

    The parallel length l_par at each perpendicular separation l_perp follows from
    S2(l_par, angle < cone) = S2(l_perp, angle > 90 - cone), and
    chi(s) = (l_par(s)/v_A) (dz(-s)/l_perp) compares Alfven and nonlinear times.
    """
    edges = np.asarray(attrs[P + "pair_polar_angle_edges_degrees"])
    cone = max(cone, edges[1])  # at least one bin
    tolerance = 1e-9
    near = np.flatnonzero(edges[1:] <= cone + tolerance)
    far = np.flatnonzero(edges[:-1] >= 90 - cone - tolerance)
    pair = named(attrs, data, "pair_moments", "pair_moments")
    # Sum over directions and azimuth. The remaining axes are separation, frame, angle.
    m = {key: value.sum(axis=(2, 4)) for key, value in pair.items()}

    def mean(name, bins, count="valid_guide_count"):
        return divide(m[name][..., bins].sum(axis=-1), m[count][..., bins].sum(axis=-1))

    separation = np.atleast_1d(attrs[P + "pair_separation_cells"]).astype(float)
    order = np.argsort(separation)
    result = {
        "cone_degrees": cone,
        "separation_cells": separation,
        "guide_speed": mean("guide_speed_sum", far),
        "parallel_pairs": m["valid_guide_count"][..., near].sum(axis=-1),
        "perpendicular_pairs": m["valid_guide_count"][..., far].sum(axis=-1),
    }
    sine = mean("zz_cross_sum", far, "zz_product_sum")
    for sign in ("plus", "minus"):
        name = f"perpendicular_z{sign}_squared"
        parallel, perpendicular = mean(name, near), mean(name, far)
        length = np.full(parallel.shape, np.nan)
        slope = np.full(parallel.shape[1], np.nan)
        for frame in range(parallel.shape[1]):
            length[order, frame] = invert_scales(
                separation[order], parallel[order, frame], perpendicular[order, frame]
            )
            valid = np.isfinite(length[:, frame])
            if valid.sum() > 1:
                slope[frame] = np.polyfit(
                    np.log(separation[valid]), np.log(length[valid, frame]), 1
                )[0]
        result[sign] = {
            "S2_parallel": parallel,
            "S2_perpendicular": perpendicular,
            "parallel_length_cells": length,
            "parallel_length_slope": slope,
        }
    for sign, other in (("plus", "minus"), ("minus", "plus")):
        chi = divide(
            result[sign]["parallel_length_cells"]
            * np.sqrt(result[other]["S2_perpendicular"]),
            separation[:, None] * result["guide_speed"],
        )
        result[sign]["chi"] = chi
        result[sign]["aligned_chi"] = chi * sine
    return result


def intermittency(attrs, data, cone=10.0, minimum_samples=100):
    """Structure functions, relative exponents and flatness of the increments.

    An order p is marked as resolved if the bin with the largest contribution to
    <|x|^p> holds enough samples. Otherwise rare events outside of the sample would
    dominate the moment.
    """
    moments = data[D + "pair_structure"]
    counts = data[D + "pair_increments"].sum(axis=-2)  # both signs
    edges = np.asarray(attrs[P + "pair_increment_log10_edges"])
    orders = np.arange(1, moments.shape[-1] - 1)
    separation = np.atleast_1d(attrs[P + "pair_separation_cells"]).astype(float)
    order = np.argsort(separation)
    angle = np.asarray(attrs[P + "pair_polar_angle_edges_degrees"])
    cone = max(cone, angle[1])
    tolerance = 1e-9
    selections = {
        "all_angles": np.arange(moments.shape[2]),
        "parallel": np.flatnonzero(angle[1:] <= cone + tolerance),
        "perpendicular": np.flatnonzero(angle[:-1] >= 90 - cone - tolerance),
    }
    centers = 10 ** ((edges[1:] + edges[:-1]) / 2)
    result = {
        "separation_cells": separation,
        "guides": attrs[P + "pair_frames"],
        "increments": attrs[P + "pair_increments"],
        "orders": orders,
    }
    for name, bins in selections.items():
        m = moments[:, :, bins].sum(axis=2)
        h = counts[:, :, bins].sum(axis=2)[..., : centers.size]
        s = divide(m[..., 1:-1], m[..., :1])
        contribution = h[..., None] * centers[:, None] ** orders
        peak = contribution.argmax(axis=-2)
        samples = np.take_along_axis(h, peak, axis=-1)
        entry = {
            "structure_functions": s,
            "resolved": samples >= minimum_samples,
        }
        if orders[-1] >= 4:
            entry["flatness"] = divide(s[..., 3], s[..., 1] ** 2)
        if orders[-1] >= 3:
            entry["skewness"] = divide(
                divide(m[..., -1], m[..., 0]), s[..., 1] ** 1.5
            )
            # Local slopes with respect to the third order (extended self-similarity)
            with np.errstate(divide="ignore", invalid="ignore"):
                logs = np.log(s[order])
            entry["relative_exponents"] = divide(
                np.diff(logs, axis=0), np.diff(logs[..., 2:3], axis=0)
            )
        result[name] = entry
    return result


def flux_summary(attrs, data, points, upper_mode):
    hydro = attrs.get("mhd_mode") == "hydro"
    if not {"UU"}.union(() if hydro else ("BB", "BUT", "BUPbb")) <= data.keys():
        return {}
    edges = np.asarray(attrs["mhd_shell_edges"])
    upper = edges[1:]
    selected = (upper > 0) & (upper <= upper_mode)
    kept = np.flatnonzero(selected)
    cuts = upper[kept][:-1]
    if cuts.size == 0:
        return {}
    if hydro:
        uu = data["UU"][np.ix_(kept, kept)] / points
        return {
            "cutoffs_mode": cuts,
            "flux_per_cell": {
                "kinetic": [uu[s:, :s].sum() for s in range(1, kept.size)]
            },
            "shell_upper_mode": upper[kept],
        }
    uu, bb, but, bup = (
        data[key][np.ix_(kept, kept)] / points for key in ("UU", "BB", "BUT", "BUPbb")
    )
    tension = but - but.T
    pressure = bup - bup.T
    total = uu + bb + tension + pressure
    i = np.arange(kept.size)
    local = np.abs(i[:, None] - i[None, :]) <= 4
    first = (i[:, None] == 0) | (i[None, :] == 0)
    fluxes = {}
    for key, matrix in (
        ("kinetic", uu),
        ("magnetic", bb),
        ("mechanical", total),
        ("pressure", pressure),
        ("tension", tension),
        ("tension_local", np.where(local, tension, 0)),
        ("tension_first_nonlocal", np.where(~local & first, tension, 0)),
        ("tension_other_nonlocal", np.where(~local & ~first, tension, 0)),
    ):
        fluxes[key] = [float(matrix[s:, :s].sum()) for s in range(1, kept.size)]
    index = np.flatnonzero(np.isclose(cuts, 8, atol=1e-10, rtol=0))
    return {
        "cutoffs_mode": cuts,
        "flux_per_cell": fluxes,
        "signed_mechanical_flux_at_8": (
            fluxes["mechanical"][index[0]] if index.size else None
        ),
        "first_kinetic_to_magnetic_per_cell": -but[0],
        "first_magnetic_to_kinetic_per_cell": but[:, 0],
        "kinetic_receiver_tension_per_cell": but.sum(axis=1),
        "kinetic_receiver_advection_per_cell": uu.sum(axis=1),
        "shell_upper_mode": upper[kept],
    }


def local_spectrum_summary(attrs, data, spectrum, tolerance):
    directional = data[D + "local_frame_spectra"].sum(axis=(1, 2))
    unassigned = data[D + "local_unassigned_spectra"].sum(axis=1)
    nyquist = data[D + "local_nyquist_spectra"].sum(axis=1)
    labels = attrs[P + "local_spectrum_moments"]

    actual = directional + unassigned + nyquist
    mean_power = data.get(D + "local_mean_power")
    if mean_power is not None:
        actual += mean_power
    if spectrum:
        expected = np.array([spectrum[name].sum() for name in labels])
        scale = np.maximum(1.0, np.abs(expected))
        error = np.abs(actual - expected) / scale
        if np.max(error) >= tolerance:
            raise AssertionError(
                f"Local spectrum Parseval residual {np.max(error):.3g}"
            )
    windows = named(attrs, data, "local_window_moments", "local_window_moment_labels")
    side = np.atleast_1d(attrs[P + "local_window_cells"])
    np.testing.assert_array_equal(
        windows["count"], (2 * attrs["mhd_resolution"] / side) ** 3
    )
    np.testing.assert_array_equal(
        windows["assigned_count"]
        + windows["weak_count"]
        + windows["low_coherence_count"],
        windows["count"],
    )
    summary = {
        "window_cells": side,
        "mode_edges": attrs[P + "local_mode_edges"],
        "native_mode_spacing": np.atleast_1d(attrs[P + "local_native_mode_spacing"]),
        "moment_labels": labels,
        "window_moments": windows,
        "assigned_fraction": divide(windows["assigned_count"], windows["count"]),
        "directional_power_fraction": divide(directional, actual),
        "unassigned_power_fraction": divide(unassigned, actual),
        "nyquist_power_fraction": divide(nyquist, actual),
    }
    if spectrum:
        summary["max_scaled_parseval_residual"] = error.max(axis=1)
    if mean_power is not None:
        summary["mean_power_fraction"] = divide(mean_power, actual)
    return summary


def summarize(attrs, data, upper_mode, cone=10.0):
    state = (
        named(attrs, data, "state_moments", "state_moments")
        if D + "state_moments" in data
        else {}
    )
    spectra = (
        named(attrs, data, "spectra", "spectrum_moments")
        if D + "spectra" in data
        else {}
    )
    points = attrs["mhd_resolution"] ** 3
    if spectra:
        assert spectra["mode_count"].sum() == points
    check_precision = 5e-6 if attrs["mhd_real_bits"] == 32 else 2e-10
    hydro = attrs.get("mhd_mode") == "hydro"
    for term in ("kinetic_energy", "magnetic_energy"):
        if (
            not spectra
            or term not in state
            or (term == "kinetic_energy" and attrs.get("mhd_density_fraction") != 1)
        ):
            continue  # The physical state moments retain source density.
        spectrum = "weighted_kinetic_energy" if term == "kinetic_energy" else term
        np.testing.assert_allclose(
            spectra[spectrum].sum(), state[term][0] / points, rtol=check_precision
        )
    table = {}
    for i, weight in enumerate(("volume", "mass") if state else ()):
        values = {key: value[i] / state["weight"][i] for key, value in state.items()}
        for quantity in ("alfven_mach", "alfven_mach_squared", "plasma_beta"):
            if quantity in state:
                values[quantity] = float(
                    divide(state[quantity][i], state["valid_magnetic_weight"][i])
                )
        for speed in ("alfven_speed", "sound_speed", "alfven_mach", "sonic_mach"):
            if speed in values:
                values[speed + "_rms"] = np.sqrt(values[speed + "_squared"])
        if not attrs[P + "forcing_available"]:
            values["forcing_power"] = None
        table[weight] = values
    result = {
        "provenance": {
            key: value
            for key, value in attrs.items()
            if key
            in (
                "input_file",
                "input_parent_snapshot",
                "input_iteration_path",
                "input_time",
                "mhd_input_time",
                "input_cycle",
                "input_solver_revision",
                "analysis_shape",
                "input_low_pass_cutoff_mode",
                "mhd_magnetic_projection",
                "mhd_mode",
            )
        },
        "state": table,
        "signed_shell_fluxes": flux_summary(attrs, data, points, upper_mode),
        "sampling": "spatial samples in one snapshot, with overlapping pairs",
    }
    if "velocity_compressive_power" in spectra:
        result["compressibility"] = {
            **{
                f"{name}_compressive_fraction": divide(
                    spectra[f"{name}_compressive_{unit}"][1:].sum(),
                    spectra[total][1:].sum(),
                )
                for name, unit, total in (
                    ("velocity", "power", "velocity_power"),
                    ("weighted", "energy", "weighted_kinetic_energy"),
                )
            },
            "velocity_compressive_fraction_by_mode_bin": divide(
                spectra["velocity_compressive_power"], spectra["velocity_power"]
            ),
            "density_fluctuation_rms": np.sqrt(spectra["density_power"][1:].sum())
            / attrs[P + "reference_density"],
            "density_dilatation_by_mode_bin": spectra["density_dilatation"],
        }
        result["scales"] = characteristic_scales(attrs, spectra)
    if D + "wave_mode_spectra" in data:
        waves = named(attrs, data, "wave_mode_spectra", "wave_moments")
        powers = {name: waves[name + "_power"] for name in ("alfven", "slow", "fast")}
        total = sum(powers.values())
        result["linear_modes"] = {
            "sound_speed": attrs[P + "wave_sound_speed"],
            "alfven_speed": attrs[P + "wave_alfven_speed"],
            "velocity_power_fraction": {
                name: divide(power.sum(), total.sum()) for name, power in powers.items()
            },
            "velocity_power_fraction_by_perpendicular_bin": {
                name: divide(power.sum(axis=0), total.sum(axis=0))
                for name, power in powers.items()
            },
        }
    if "z0_plus_energy" in spectra:
        plus, minus = spectra["z0_plus_energy"], spectra["z0_minus_energy"]
        result.update(
            box_rms_speed_ratio=attrs.get(P + "box_rms_speed_ratio"),
            box_energy_ratio_sqrt=attrs.get(P + "energy_ratio_sqrt"),
            magnetic_integral_length=attrs[P + "magnetic_integral_length"],
            magnetic_power_peak_bin=attrs[P + "magnetic_power_peak_bin"],
            log_magnetic_power_peak_bin=attrs[P + "log_magnetic_power_peak_bin"],
            reference_density_elsasser={
                "sigma_c_by_mode_bin": divide(plus - minus, plus + minus),
                "sigma_r_by_mode_bin": divide(
                    spectra["z0_residual_energy"], plus + minus
                ),
                "energy_plus_over_minus": divide(plus, minus),
            },
        )
    if explicit := dissipation(attrs, data):
        result["dissipation"] = explicit
    if D + "state_joint" in data:
        hist = data[D + "state_joint"]
        totals = hist.sum(axis=(1, 2))
        np.testing.assert_array_equal(totals[:, 0], points)
        density_sum = state["weight"][1] if state else attrs["mhd_rho_mean"] * points
        np.testing.assert_allclose(totals[:, 1], density_sum, rtol=check_precision)
        bins = len(attrs[P + "log10_bin_edges"]) - 1
        result["joint_histograms"] = {
            "pairs": attrs[P + "joint_pairs"],
            "weights": attrs[P + "joint_weights"],
            "totals": totals,
            "regular_bin_fractions": divide(
                hist[:, :bins, :bins, :].sum(axis=(1, 2)), totals
            ),
        }
    if D + "mean_frame_spectra" in data:
        frame = named(attrs, data, "mean_frame_spectra", "spectrum_moments")
        result["mean_field_frame"] = {
            "mode_edges": attrs[P + "mean_frame_mode_edges"],
            "unit_axis": attrs[P + "mean_frame_axis"],
            "near_parallel_zero_zplus_fraction": divide(
                frame["z0_plus_energy"][0], frame["z0_plus_energy"].sum(axis=0)
            ),
            "near_parallel_zero_zminus_fraction": divide(
                frame["z0_minus_energy"][0], frame["z0_minus_energy"].sum(axis=0)
            ),
        }
    if D + "local_frame_spectra" in data:
        result["local_spectra"] = local_spectrum_summary(
            attrs, data, spectra, check_precision
        )
    if has_all_terms(data):
        basis = check(attrs, data)
        assert not basis["failures"], basis["failures"]
        result["mhd_max_required_residual"] = basis["max_required_residual"]
    if hydro and D + "octave_power" in data:
        result["octaves"] = {
            "lower_mode": attrs[P + "octave_lower_mode"],
            **named(attrs, data, "octave_power", "octave_power_labels"),
        }
    if D + "octave_mach" in data:
        m = named(attrs, data, "octave_mach", "mach_moments")
        bins = len(attrs[P + "log10_bin_edges"]) - 1
        counts = m["count"].sum(axis=-1)
        np.testing.assert_array_equal(counts, points)
        assert np.all(m["count"][..., bins + 3] == 0)
        power = data[D + "octave_power"].T
        result["octaves"] = {
            "lower_mode": attrs[P + "octave_lower_mode"],
            "cells": counts,
            "sub_alfvenic_volume_fraction": m["sub_alfvenic_count"].sum(axis=-1)
            / counts,
            "sub_alfvenic_mass_fraction": divide(
                m["sub_alfvenic_density_sum"].sum(axis=-1),
                m["density_sum"].sum(axis=-1),
            ),
            "weak_field_fraction": m["count"][..., bins + 2] / counts,
            "same_band_sqrt_energy_ratio": np.sqrt(divide(power[0], power[1])),
            "low_pass_sqrt_energy_ratio": np.sqrt(divide(power[0, None], power[3:])),
        }
        if D + "coarse_moments" in data:
            c = named(attrs, data, "coarse_moments", "coarse_labels")
            result["octaves"]["vector_coherence"] = divide(
                c["vector_coherence_sum"], c["valid_tensor_count"]
            )
            result["octaves"]["tensor_anisotropy"] = divide(
                c["tensor_anisotropy_sum"], c["valid_tensor_count"]
            )
            result["octaves"]["turbulent_emf_rms"] = np.sqrt(
                divide(c["turbulent_emf_squared"], c["count"])
            )
            rates = np.sqrt(data[D + "propagation"] / points)
            result["octaves"]["propagation_strain_sweeping_rms"] = rates
            # Order-unity chi at each scale is the critical balance condition.
            result["octaves"]["chi_rms"] = divide(rates[..., 1], rates[..., 0])
            if D + "interaction_ratio" in data:
                result["octaves"]["chi_quartiles"] = histogram_quantiles(
                    np.asarray(attrs[P + "log10_bin_edges"]),
                    data[D + "interaction_ratio"],
                )
    if D + "pair_moments" in data:
        pair = named(attrs, data, "pair_moments", "pair_moments")
        p = {key: item.sum(axis=(-1, -2, -3)) for key, item in pair.items()}
        result["pairs"] = {
            "separation_cells": attrs[P + "pair_separation_cells"],
            "separation_over_L": np.asarray(attrs[P + "pair_separation_cells"])
            / attrs["mhd_resolution"],
            "frames": attrs[P + "pair_frames"],
            "valid_guide_fraction": divide(p["valid_guide_count"], p["count"]),
            "polarity_cosine": divide(
                p["polarity_cosine_sum"], p["polarity_valid_count"]
            ),
            "polarity_P2": divide(p["polarity_P2_sum"], p["polarity_valid_count"]),
            "ub_alignment_unweighted_sine": divide(
                p["ub_sine_sum"], p["valid_ub_angle_count"]
            ),
            "ub_alignment_weighted_sine": divide(
                p["ub_cross_sum"], p["ub_product_sum"]
            ),
        }
        if P + "pair_polar_angle_edges_degrees" in attrs:
            result["pairs"]["local_frame_eddies"] = critical_balance(attrs, data, cone)
        if D + "pair_structure" in data:
            result["pairs"]["intermittency"] = intermittency(attrs, data, cone)
    if P + "condition_receivers" in attrs:
        ks = np.atleast_1d(attrs[P + "condition_receivers"]).astype(int)
        qs = np.atleast_1d(attrs[P + "condition_donors"]).astype(int)
        max_residual = {}
        profiles = {}
        for term in ("UU", "BUT", "BUPbb", "PU"):
            if D + "condition_" + term not in data:
                continue
            work = named(attrs, data, "condition_" + term, "condition_moments")
            matrix = data[term][np.ix_(ks, qs)].T
            actual = work["signed_work"][:, :, 0].sum(axis=-1)
            scale = max(np.max(np.abs(matrix)), 1.0)
            max_residual[term] = float(
                np.max(np.abs(actual - matrix[..., None])) / scale
            )
            assert max_residual[term] < 2 * check_precision, max_residual
            np.testing.assert_array_equal(work["count"][:, :, 0].sum(axis=-1), points)
            profiles[term] = {
                "count": work["count"],
                "signed_work": work["signed_work"],
                "absolute_work": work["positive_work"] - work["negative_work"],
                "mean_work_per_cell": divide(work["signed_work"], work["count"]),
            }
        result["conditioned_work_max_scaled_residuals"] = max_residual
        result["conditioned_work"] = {
            "receiver_shells": ks,
            "donor_shells": qs,
            "reference_labels": attrs[P + "condition_references"],
            "log10_bin_edges": attrs[P + "log10_bin_edges"],
            "terms": profiles,
        }
    return result


def budget(attrs, data, previous, following, scales=None):
    a0, d0 = load(previous)
    a2, d2 = load(following)
    for name in (
        "analysis_shape",
        "input_stride",
        "input_pad",
        "analysis_box_length_xyz",
        "input_low_pass_cutoff_mode",
        "mhd_shell_edges",
        "mhd_gamma",
        "mhd_mode",
        "mhd_magnetic_projection",
        "mhd_density_fraction",
        "mhd_longitudinal_fraction",
        "mhd_viscosity",
        "mhd_resistivity",
    ):
        if not (a0.get(name) == attrs.get(name) == a2.get(name)):
            raise ValueError(f"Incompatible budget outputs for {name}")
    t0, t1, t2 = (
        index.get("input_time", index.get("mhd_input_time"))
        for index in (a0, attrs, a2)
    )
    if not (t0 is not None and t1 is not None and t2 is not None and t0 < t1 < t2):
        raise ValueError("Budget outputs require three strictly ordered source times")
    hl, hr = t1 - t0, t2 - t1
    points = attrs["mhd_resolution"] ** 3

    def average(name):
        """Rate over the bracket with the weights of the difference quotient.

        The quotient combines the mean rates of both intervals, so variations of
        the rates between the snapshots, e.g., of random forcing, do not enter the
        residual to leading order.
        """
        if name in d0 and name in d2:
            left, right = (d0[name] + data[name]) / 2, (data[name] + d2[name]) / 2
            return (hl * right + hr * left) / (hl + hr)
        return data[name]

    result = {
        "times": [t0, t1, t2],
        "forcing_available": "FU" in data,
        "explicit_terms": [
            term
            for term in ("viscous", "resistive", "cleaning")
            if "rate_" + term in data
        ],
        "residual": "time difference minus all listed terms: numerical losses, "
        "terms without data, and errors of the bracket",
    }
    hydro = attrs.get("mhd_mode") == "hydro"
    channels = {
        "energy_u": {
            "ideal": ("UU", "PU") if hydro else ("UU", "BUT", "BUPbb", "PU"),
            "forcing": ("FU",),
            "dissipation": ("viscous",),
        }
    }
    unit_rates = {"energy_u": "viscous", "energy_b": "resistive"}
    if not hydro:
        channels["energy_b"] = {
            "ideal": ("BB", "UBTb", "UBPbb"),
            "cleaning": ("cleaning",),
            "dissipation": ("resistive",),
        }
    for energy, groups in channels.items():
        missing = [term for term in groups["ideal"] if "rate_" + term not in data]
        if missing:
            raise ValueError(f"The budget of {energy} needs the transfers {missing}")
        derivative = (
            (hl / hr) * (d2[energy] - data[energy])
            + (hr / hl) * (data[energy] - d0[energy])
        ) / (hl + hr)
        rates = {}
        for group, terms in groups.items():
            terms = [term for term in terms if "rate_" + term in data]
            if terms:
                rates[group] = sum(average("rate_" + term) for term in terms) / points
        residual = derivative / points - sum(rates.values())
        largest = np.max([np.abs(value) for value in rates.values()], axis=0)
        result[energy] = {
            "time_difference_per_cell": derivative / points,
            **{f"{group}_per_cell": value for group, value in rates.items()},
            "residual_per_cell": residual,
            "residual_over_largest_term": divide(np.abs(residual), largest),
            "loss_per_cell": -(residual + rates.get("dissipation", 0)),
        }
        unit = f"rate_{unit_rates[energy]}_unit"
        if unit in data:
            result[energy]["unit_dissipation_per_cell"] = -average(unit) / points
    if effective := effective_dissipation(attrs, result, scales):
        result["effective_dissipation"] = effective
    return result


def characteristic_scales(attrs, spectra):
    """Integral and Taylor lengths, helicity, and Reynolds numbers if known."""
    velocity = np.sqrt(spectra["velocity_power"][1:].sum())
    vorticity = np.sqrt(spectra["vorticity_power"][1:].sum())
    names = ["velocity_integral_length", "velocity_taylor_length"]
    if "current_power" in spectra:
        names += ["magnetic_integral_length", "magnetic_taylor_length"]
    result = {name: attrs[P + name] for name in names}
    result["velocity_rms"] = velocity
    result["relative_kinetic_helicity"] = float(
        divide(spectra["kinetic_helicity"].sum(), velocity * vorticity)
    )
    result.update(
        reynolds_numbers(
            result, *(attrs.get("mhd_" + key, 0) for key in ("viscosity", "resistivity"))
        )
    )
    return result


def reynolds_numbers(scales, viscosity, resistivity):
    """Integral and Taylor-scale Reynolds numbers for positive coefficients."""
    result = {}
    velocity = scales["velocity_rms"]
    # The Taylor-scale numbers use the RMS of one velocity component.
    for value, prefix in ((viscosity, ""), (resistivity, "magnetic_")):
        if value > 0:
            result[prefix + "reynolds_number"] = (
                velocity * scales["velocity_integral_length"] / value
            )
            result[prefix + "taylor_reynolds_number"] = (
                velocity / np.sqrt(3) * scales["velocity_taylor_length"] / value
            )
    if viscosity > 0 and resistivity > 0:
        result["magnetic_prandtl_number"] = viscosity / resistivity
    return result


def dissipation_lengths(attrs, viscosity, resistivity, viscous_rate, resistive_rate):
    """Kolmogorov lengths for losses per volume, with both conventions for epsilon.

    `total_rate` uses the sum of both losses and `own_rate` only the loss of the
    respective channel. The resistive length (eta^3/epsilon)^(1/4) assumes that the
    field dissipates within the inertial range of the flow, i.e., Pm <= 1. For Pm > 1
    the eddies at the viscous length stretch the field down to viscous / sqrt(Pm),
    stored as `resistive_high_prandtl`.
    """
    density = attrs["mhd_rho_mean"]
    total = viscous_rate + resistive_rate
    result = {}
    for name, rates in (
        ("total_rate", (total, total)),
        ("own_rate", (viscous_rate, resistive_rate)),
    ):
        lengths = {}
        for label, coefficient, rate in zip(
            ("viscous", "resistive"), (viscosity, resistivity), rates, strict=True
        ):
            if coefficient > 0 and rate > 0:
                lengths[label] = (coefficient**3 * density / rate) ** 0.25
        if "viscous" in lengths and viscosity > resistivity > 0:
            lengths["resistive_high_prandtl"] = lengths["viscous"] * np.sqrt(
                resistivity / viscosity
            )
        result[name] = {
            label: {
                "length": length,
                "mode": attrs["mhd_box_length"] / (2 * np.pi * length),
                "cells": length * attrs["mhd_resolution"] / attrs["mhd_box_length"],
            }
            for label, length in lengths.items()
        }
    return result


def dissipation(attrs, data):
    """Dissipation rates and scales for known viscosity and resistivity."""
    points = attrs["mhd_resolution"] ** 3
    coefficients = {
        name: attrs.get("mhd_" + name, 0) for name in ("viscosity", "resistivity")
    }
    rates = {
        name: -data["rate_" + name].sum() / points
        for name in ("viscous", "resistive")
        if "rate_" + name in data
    }
    if not rates:
        return {}
    return {
        "coefficients": coefficients,
        "rate_per_volume": rates,
        "spectrum_per_cell": {name: -data["rate_" + name] / points for name in rates},
        "kolmogorov": dissipation_lengths(
            attrs,
            *coefficients.values(),
            *(rates.get(name, 0) for name in ("viscous", "resistive")),
        ),
    }


def effective_dissipation(attrs, channels, scales=None):
    """Viscosity and resistivity that explain the measured loss of the budget.

    The loss of a shell is the part of the budget that neither ideal terms, forcing,
    nor cleaning explain, i.e., explicit plus numerical dissipation. Dividing it by the
    rate for a unit coefficient gives the coefficient of a Laplacian operator with the
    same loss. Numerical dissipation need not follow this operator, so compare the
    values of the shells before using the total.

    In shells with more forcing than loss, the loss is a small difference of large
    terms. The total excludes them and assigns them its coefficient.
    """
    result, totals, losses = {}, [], []
    for energy, name in (("energy_u", "viscosity"), ("energy_b", "resistivity")):
        unit = channels.get(energy, {}).get("unit_dissipation_per_cell")
        if unit is None:
            totals.append(0.0)
            losses.append(0.0)
            continue
        loss = channels[energy]["loss_per_cell"]
        forcing = channels[energy].get("forcing_per_cell", np.zeros_like(loss))
        used = np.abs(forcing) <= np.abs(loss)
        totals.append(float(divide(loss[used].sum(), unit[used].sum())))
        losses.append(totals[-1] * unit.sum())
        result[name] = {
            "total": totals[-1],
            "by_shell": divide(loss, unit),
            "share_of_unit_rate_by_shell": divide(unit, unit.sum()),
            "shells_in_total": used,
            "loss_per_volume": losses[-1],
        }
    if not result:
        return {}
    result["kolmogorov"] = dissipation_lengths(attrs, *totals, *losses)
    if scales:
        result["scales"] = reynolds_numbers(scales, *totals)
    elif min(totals) > 0:
        result["scales"] = {"magnetic_prandtl_number": totals[0] / totals[1]}
    return result


def plot(attrs, data, report, path):
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    ax = grid[0, 0]
    spectra = (
        named(attrs, data, "spectra", "spectrum_moments")
        if D + "spectra" in data
        else {}
    )
    if spectra:
        radius = divide(spectra["mode_radius_sum"], spectra["mode_count"])
    for key, label in (
        ("weighted_kinetic_energy", "Kinetic"),
        ("magnetic_energy", "Magnetic"),
    ):
        if key not in spectra:
            continue
        select = (radius > 0) & (spectra[key] > 0)
        ax.loglog(radius[select], spectra[key][select], label=label)
    cutoff = attrs.get("input_low_pass_cutoff_mode")
    if cutoff is not None:
        ax.axvline(cutoff, color="0.5", linestyle=":", label="Input cutoff")
    ax.set(xlabel="Fourier mode radius", ylabel="Energy per cell per bin")
    if spectra:
        ax.legend()

    ax = grid[0, 1]
    flux = report["signed_shell_fluxes"]
    if flux:
        for key in ("mechanical", "kinetic", "magnetic", "tension"):
            if key in flux["flux_per_cell"]:
                ax.plot(flux["cutoffs_mode"], flux["flux_per_cell"][key], label=key)
        ax.axvline(8, color="0.5", linestyle=":")
        ax.legend()
    ax.set(xscale="log", xlabel="Cutoff mode radius", ylabel="Signed flux per cell")

    ax = grid[1, 0]
    octaves = report.get("octaves", {})
    if "sub_alfvenic_volume_fraction" in octaves:
        for j, label in enumerate(("Guide modes < k", "Guide modes < k/2")):
            ax.plot(
                octaves["lower_mode"],
                octaves["sub_alfvenic_volume_fraction"][:, j],
                "o-",
                label=label,
            )
        ax.legend()
        ax.set(ylabel="Volume fraction with local Mach < 1", ylim=(-0.03, 1.03))
    elif "kinetic_energy" in octaves:
        ax.plot(octaves["lower_mode"], octaves["kinetic_energy"], "o-")
        ax.set(ylabel="Kinetic energy per cell")
    ax.set(xscale="log", xlabel="Octave lower mode k")

    ax = grid[1, 1]
    if pairs := report.get("pairs"):
        for key, label in (
            ("polarity_cosine", "Signed cosine"),
            ("polarity_P2", "Even orientation"),
            ("ub_alignment_unweighted_sine", "Unweighted alignment"),
            ("ub_alignment_weighted_sine", "Weighted alignment"),
        ):
            ax.plot(pairs["separation_over_L"], pairs[key][:, 0], "o-", label=label)
        ax.legend(fontsize="small")
    ax.set(xscale="log", xlabel="Separation / box length", ylabel="Pair averages")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_local_spectra(attrs, data, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    side = np.atleast_1d(attrs[P + "local_window_cells"])
    edges = np.asarray(attrs[P + "local_mode_edges"]) * (
        2 * np.pi / attrs["mhd_box_length"]
    )
    spectra = named(attrs, data, "local_frame_spectra", "local_spectrum_moments")
    weights = named(attrs, data, "local_window_moments", "local_window_moment_labels")
    fig, grid = plt.subplots(
        len(side), 2, figsize=(8, 3.2 * len(side)), layout="constrained", squeeze=False
    )
    for col, (key, title) in enumerate(
        (
            ("weighted_kinetic_energy", "Kinetic energy"),
            ("magnetic_energy", "Magnetic energy"),
        )
    ):
        energy = spectra[key]
        positive = energy[energy > 0]
        if positive.size:
            high = positive.max()
            low = min(max(high * 1e-8, positive.min()), high / 2)
            norm = LogNorm(vmin=low, vmax=high)
        for row, window in enumerate(side):
            ax = grid[row, col]
            assigned = weights["assigned_count"][row] / weights["count"][row]
            ax.set(
                xlabel=r"$k_\perp$",
                ylabel=r"$|k_\parallel|$",
                title=f"{title}\n{int(window)}³ window · {assigned:.0%} assigned",
                aspect="equal",
            )
            if positive.size:
                image = ax.pcolormesh(
                    edges,
                    edges,
                    np.ma.masked_less_equal(energy[row], 0),
                    norm=norm,
                    shading="flat",
                )
        if positive.size:
            kind = "Fluctuation energy" if D + "local_mean_power" in data else "Energy"
            fig.colorbar(image, ax=grid[:, col], label=f"{kind} per cell per bin")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, list):
        return [json_value(element) for element in value]
    if isinstance(value, dict):
        return {key: json_value(element) for key, element in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--upper-mode",
        type=float,
        default=24,
        help="include complete shell intervals with upper edge at or below this mode",
    )
    parser.add_argument(
        "--cone",
        type=float,
        default=10,
        help="half opening angle in degrees for parallel and perpendicular pairs",
    )
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--local-spectrum-plot", type=Path)
    parser.add_argument(
        "--bracket", type=Path, nargs=2, metavar=("PREVIOUS", "FOLLOWING")
    )
    args = parser.parse_args()
    attrs, data = load(args.export)
    report = summarize(attrs, data, args.upper_mode, args.cone)
    if args.bracket:
        report["time_bracket_budget"] = budget(
            attrs, data, *args.bracket, report.get("scales")
        )
    args.report.write_text(
        json.dumps(json_value(report), indent=2, allow_nan=False) + "\n"
    )
    if args.plot:
        plot(attrs, data, report, args.plot)
    if args.local_spectrum_plot:
        if D + "local_frame_spectra" not in data:
            parser.error("--local-spectrum-plot requires a local spectrum export")
        plot_local_spectra(attrs, data, args.local_spectrum_plot)


if __name__ == "__main__":
    main()
