# This file was made in part with generative AI.
"""Read the grouped energy-transfer BP5 schema and its original flat exports."""

from contextlib import closing

import openpmd_api as opmd


_SNAPSHOT_RECORDS = {
    "state_moments": ("state", "moments"),
    "state_joint": ("joint_histograms", "counts"),
    "spectra": ("spectra", "isotropic"),
    "mean_frame_spectra": ("spectra", "mean_frame"),
    "wave_mode_spectra": ("spectra", "wave_modes"),
    "local_frame_spectra": ("local_spectra", "directional"),
    "local_unassigned_spectra": ("local_spectra", "unassigned"),
    "local_nyquist_spectra": ("local_spectra", "nyquist"),
    "local_mean_power": ("local_spectra", "mean_power"),
    "local_window_moments": ("local_spectra", "window_moments"),
    "octave_power": ("octaves", "power"),
    "octave_mach": ("octaves", "mach"),
    "octave_speed_joint": ("octaves", "speed_joint"),
    "geometry_moments": ("geometry", "moments"),
    "curvature_joint": ("geometry", "curvature_joint"),
    "band_force": ("geometry", "band_force"),
    "coarse_moments": ("geometry", "coarse_moments"),
    "propagation": ("geometry", "propagation"),
    "interaction_ratio": ("geometry", "interaction_ratio"),
    "pair_moments": ("pairs", "moments"),
    "pair_structure": ("pairs", "structure_functions"),
    "pair_increments": ("pairs", "increments"),
    "pair_ratios": ("pairs", "ratios"),
    "pair_alignment_joint": ("pairs", "alignment_joint"),
}
_SHELL_RECORDS = {
    "energy_u": "kinetic_energy",
    "energy_b": "magnetic_energy",
    "energy_internal": "internal_energy",
    "energy_plus": "elsasser_plus_energy",
    "energy_minus": "elsasser_minus_energy",
    **{
        key: key
        for key in (
            "mass_spectrum",
            "density_power",
            "residual_energy",
            "cross_helicity",
            "weighted_cross_helicity",
            "magnetic_helicity",
        )
    },
}
_META_PREFIX = {
    "theory/state": "state_",
    "theory/joint_histograms": "joint_",
    "theory/local_spectra": "local_",
    "theory/conditioned_work": "condition_",
    "theory/pairs": "pair_",
}


def _flat_location(name):
    if not name.startswith("mhd_"):
        return "analysis/legacy", name, None
    key = name[4:]
    if key.startswith("theory_"):
        quantity = key[7:]
        if quantity.startswith("condition_"):
            return "theory/conditioned_work", quantity[10:], None
        unit, record = _SNAPSHOT_RECORDS[quantity]
        return "theory/" + unit, record, None
    if key in _SHELL_RECORDS:
        return "theory/transfers", _SHELL_RECORDS[key], None
    for prefix in ("rate", "flux", "triad"):
        if key.startswith(prefix + "_"):
            channel = key[len(prefix) + 1 :]
            unit = "mediators" if prefix == "triad" else "transfers"
            return (
                "theory/" + unit,
                ("density_" if channel == "RR" else "") + prefix,
                channel,
            )
    return "theory/transfers", "density_matrix" if key == "RR" else "matrix", key


def _compat_metadata(attrs, group, mesh):
    if group == "theory/mediators":
        for key in ("shells", "donors"):
            if key in mesh.attributes:
                alias = (
                    "mhd_mediator_shells"
                    if key == "shells"
                    else "mhd_mediator_donor_shells"
                )
                attrs[alias] = mesh.get_attribute(key)
        return
    if group == "theory/transfers":
        attrs["mhd_pressure_donors"] = mesh.get_attribute("pressure_donors")
        return
    for key in mesh.attributes:
        if key.startswith("analysis_") or key in {
            "axisLabels",
            "dataOrder",
            "geometry",
            "gridGlobalOffset",
            "gridSpacing",
            "gridUnitSI",
            "timeOffset",
            "unitDimension",
            "unitSI",
            "position",
        }:
            continue
        if key == "log10_bin_edges":
            attrs["mhd_theory_log10_bin_edges"] = mesh.get_attribute(key)
            continue
        prefix = _META_PREFIX.get(group, "")
        if group == "theory/octaves" and key in ("lower_mode", "power_labels"):
            prefix = "octave_"
        if group == "theory/geometry" and key == "labels":
            prefix = "geometry_"
        if group == "theory/pairs" and key in (
            "guide_ratios",
            "direction_cos_edges",
            "alignment_sine_edges",
        ):
            prefix = ""
        attrs.setdefault("mhd_theory_" + prefix + key, mesh.get_attribute(key))


def _read(path, grouped, include_provenance=False):
    with closing(opmd.Series(str(path), opmd.Access.read_only)) as series:
        iteration = series.iterations[next(iter(series.iterations))]
        attrs = {key: iteration.get_attribute(key) for key in iteration.attributes}
        version = attrs.get("analysis_schema_version", 1)
        if version not in (1, 2):
            raise ValueError(f"Unsupported energy-transfer schema version {version}")
        modern = version == 2
        data = {}
        for name, mesh in iteration.meshes.items():
            if modern:
                group = mesh.get_attribute("analysis_group")
                if group == "analysis/legacy":
                    if not grouped:
                        continue
                    product = name
                else:
                    product = mesh.get_attribute("analysis_product")
                if not grouped:
                    _compat_metadata(attrs, group, mesh)
                channel = None
            else:
                if not grouped and not name.startswith("mhd_"):
                    continue
                group, product, channel = _flat_location(name)
            for label, field in mesh.items():
                scalar = label == opmd.Mesh_Record_Component.SCALAR
                component = channel if scalar else label
                chunk = field.load_chunk()
                if grouped:
                    products = data.setdefault(group, {})
                    if component is None:
                        products[product] = chunk
                    else:
                        products.setdefault(product, {})[component] = chunk
                elif not modern:
                    data[name[4:]] = chunk
                elif scalar:
                    data[mesh.get_attribute("analysis_quantity")] = chunk
                else:
                    kind = product.removeprefix("density_")
                    key = component if kind == "matrix" else f"{kind}_{component}"
                    data[key] = chunk
        series.flush()

    if modern and not grouped and "theory_formulation" in attrs:
        for key, value in list(attrs.items()):
            if key.startswith("theory_"):
                attrs.setdefault("mhd_" + key[7:], value)
                attrs.setdefault("mhd_" + key, value)
            if key.startswith("analysis_"):
                attrs.setdefault("mhd_" + key[9:], value)
        formulation = attrs["theory_formulation"]
        attrs["mhd_mode"] = (
            "hydro"
            if attrs["input_physics"] == "hydro"
            else "frozen" if formulation == "frozen_density" else formulation
        )
        attrs["mhd_input_file"] = attrs.get("input_file", "mesh fields")
        if "input_time" in attrs:
            attrs["mhd_input_time"] = attrs["input_time"]
    if grouped and not modern and "mhd_mode" in attrs:
        mode = attrs["mhd_mode"]
        attrs["input_physics"] = "hydro" if mode == "hydro" else "mhd"
        attrs["theory_formulation"] = {
            "hydro": "compressible",
            "frozen": "frozen_density",
        }.get(mode, mode)
    if not grouped:
        prefixes = ("mhd_", "input_", "analysis_") if include_provenance else ("mhd_",)
        attrs = {key: value for key, value in attrs.items() if key.startswith(prefixes)}
    return attrs, data


def read_analysis(path):
    """Return iteration attributes and arrays indexed by unit, product, and component."""
    return _read(path, grouped=True)


def read_output(path, *, include_provenance=False):
    """Return the flat compatibility view used by existing verification scripts."""
    return _read(path, grouped=False, include_provenance=include_provenance)
