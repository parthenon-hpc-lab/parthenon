#!/usr/bin/env python3
"""Run the C++ energy-transfer analysis on the reference snapshot and its reductions."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_mhd import deck, read_output, run


def snapshot_options(path, iteration, gamma):
    settings = dict(
        input_file=path,
        input_quantity_type="conserved",
        gamma=gamma,
        input_variable_prefix=f"/data/{iteration}/meshes/cons_lvl0",
        input_rho_field="density",
        input_total_energy_field="total_energy_density",
        output_number=iteration,
    )
    for i, d in enumerate("xyz", start=1):
        settings[f"input_momentum_{d}_field"] = f"momentum_density_{i}"
        settings[f"input_magnetic_{d}_field"] = f"magnetic_field_{i}"
    return settings


def input_deck(size, length, blocks=None, **settings):
    return deck(size, blocks or (size // 2,) * 3, length=length, **settings)


def gpu_info():
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv",
            ],
            text=True,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_executable", type=lambda p: Path(p).resolve())
    parser.add_argument("snapshot", type=lambda p: Path(p).resolve())
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--gpu-ranks", type=int, default=4)
    parser.add_argument("--cpu-executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--cpu-ranks", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--native-size", type=int, default=512)
    parser.add_argument("--native-blocks", type=int, nargs=3)
    parser.add_argument("--iteration", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=1.6666666667)
    parser.add_argument("--length", type=float, default=1)
    parser.add_argument(
        "--fields", type=Path, help="JSON overrides for native BP5 field names"
    )
    parser.add_argument(
        "--modes",
        choices=("compressible", "incompressible", "frozen", "raw"),
        nargs="+",
        default=["compressible", "incompressible", "frozen", "raw"],
    )
    parser.add_argument("--shell-stride", type=int, default=8)
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument(
        "--reuse", action="store_true", help="reuse completed case exports"
    )
    parser.add_argument(
        "--mediators",
        default="",
        help="mediator shell indices or all, for small projected compressible cases",
    )
    parser.add_argument(
        "--inverse-density",
        action="store_true",
        help="isolate the inverse-density coefficient on small projected cases",
    )
    args = parser.parse_args()
    sizes = args.sizes or [
        size
        for size in (64, 128)
        if size < args.native_size and args.native_size % size == 0
    ] + [args.native_size]
    if any(size < 8 or args.native_size % size for size in sizes):
        parser.error("analysis sizes must divide the native size and be at least 8")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "gpu_executable": str(args.gpu_executable),
        "cpu_executable": str(args.cpu_executable) if args.cpu_executable else None,
        "snapshot": str(args.snapshot),
        "gpu_ranks": args.gpu_ranks,
        "cpu_ranks": args.cpu_ranks,
        "launcher": args.launcher,
        "gpu_info": gpu_info(),
        "cases": {},
        "revision": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
    }
    manifest = args.output / "runs.json"
    hashes = {}

    if args.reuse and manifest.exists():
        old_cases = json.loads(manifest.read_text())["cases"]
        metadata["cases"].update(old_cases)

    def record(label, executable, path, ranks, settings):
        started = time.monotonic()
        saved = args.output / label / "input"
        if executable not in hashes:
            digest = hashlib.sha256()
            with executable.open("rb") as binary:
                for chunk in iter(lambda: binary.read(1 << 20), b""):
                    digest.update(chunk)
            hashes[executable] = digest.hexdigest()
        previous = metadata["cases"].get(label, {})
        reuse = (
            args.reuse
            and path.exists()
            and saved.exists()
            and saved.read_text() == settings
            and previous.get("executable_sha256") == hashes[executable]
        )
        if not reuse:
            run(
                executable, args.output / label, ranks, settings, launcher=args.launcher
            )
        if not reuse or label not in metadata["cases"]:
            metadata["cases"][label] = {
                "executable": str(executable),
                "executable_sha256": hashes[executable],
                "input": f"{label}/input",
                "output": str(path),
                "ranks": ranks,
                "invocation_seconds": None if reuse else time.monotonic() - started,
            }
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")

    source = snapshot_options(args.snapshot, args.iteration, args.gamma)
    if args.fields:
        source.update(json.loads(args.fields.read_text()))
    for size in sizes:
        if size == args.native_size:
            settings = source
        else:
            reduction = args.output / f"lowpass-{size}.bp"
            label = f"restrict-{size}"
            record(
                label,
                args.gpu_executable,
                reduction,
                args.gpu_ranks,
                input_deck(
                    args.native_size,
                    args.length,
                    args.native_blocks,
                    **source,
                    mhd_mode="none",
                    binning="log",
                    low_pass_resolution=size,
                    low_pass_output=reduction,
                    low_pass_only="true",
                ),
            )
            settings = dict(
                input_file=reduction, gamma=args.gamma, output_number=args.iteration
            )
        options = dict(binning="log", mhd_shell_stride=args.shell_stride)
        for label in args.modes:
            mode = "compressible" if label == "raw" else label
            for backend, executable, ranks in (
                ("gpu", args.gpu_executable, args.gpu_ranks),
                ("cpu", args.cpu_executable, args.cpu_ranks),
            ):
                if executable is None or (
                    backend == "cpu" and (size == args.native_size or size > 128)
                ):
                    continue
                case = f"{size}-{label}-{backend}"
                path = args.output / case / f"transfer.{args.iteration:05d}.bp"
                mode_options = dict(
                    mhd_mode=mode, mhd_project_magnetic=str(label != "raw").lower()
                )
                if (
                    args.mediators
                    and size <= 128
                    and size < args.native_size
                    and label == "compressible"
                ):
                    mode_options["mhd_mediators"] = args.mediators
                if args.inverse_density and size <= 128 and label == "compressible":
                    mode_options["mhd_inverse_density"] = "true"
                blocks = args.native_blocks if size == args.native_size else None
                record(
                    case,
                    executable,
                    path,
                    ranks,
                    input_deck(
                        size, args.length, blocks, **settings, **options, **mode_options
                    ),
                )
                attrs, _ = read_output(path.parent / "transfer.%05T.bp")
                if backend == "gpu" and attrs["mhd_execution_space"] not in (
                    "Cuda",
                    "HIP",
                    "SYCL",
                ):
                    raise RuntimeError(
                        f"{case} used {attrs['mhd_execution_space']}, expected GPU"
                    )
                print(
                    f"{case}: {attrs['mhd_execution_space']}, "
                    f"{attrs['mhd_transfer_seconds']:.2f} s transfers",
                    flush=True,
                )


if __name__ == "__main__":
    main()
