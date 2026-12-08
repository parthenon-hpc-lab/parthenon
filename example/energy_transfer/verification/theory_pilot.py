#!/usr/bin/env python3
"""Run the GPU C++ theory diagnostics on a controlled restriction of snapshot 00020."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from snapshot import gpu_info, input_deck, run, snapshot_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("snapshot", type=lambda p: Path(p).resolve())
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--cutoff", type=float, default=24)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--project", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reduced = args.output / f"lowpass-{args.size}.bp"
    source = snapshot_options(args.snapshot, 20, 5 / 3)
    source.update(
        mhd_mode="none",
        binning="log",
        low_pass_resolution=args.size,
        low_pass_cutoff=args.cutoff,
        low_pass_output=reduced,
        low_pass_only="true",
    )
    target = args.output / "analysis" / "transfer.00020.bp"
    settings = dict(
        input_file=reduced,
        output_number=20,
        gamma=5 / 3,
        binning="log",
        mhd_mode="compressible",
        mhd_project_magnetic=str(args.project).lower(),
        mhd_forcing="false",
        mhd_mediators="0,1,5",
        mhd_mediator_donors="1,5,9",
        mhd_elsasser_mediators="true",
        mhd_theory="true",
        mhd_theory_geometry="true",
        mhd_theory_mean_frame="true",
        mhd_theory_octaves="2,4,8,16",
        mhd_theory_pair_separations=",".join(str(args.size // d) for d in (32, 16, 8)),
        mhd_condition_receivers="1,5,9",
        mhd_condition_donors="1,5,9,13",
        mhd_condition_mediators="0,1,5",
    )
    meta = {
        "input_snapshot": str(args.snapshot),
        "iteration": 20,
        "executable": str(args.executable),
        "executable_sha256": hashlib.sha256(args.executable.read_bytes()).hexdigest(),
        "revision": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "gpu_info": gpu_info(),
        "ranks": args.ranks,
        "launcher": args.launcher,
        "cutoff_mode_exclusive": args.cutoff,
        "runs": {},
    }
    for phase, size, parameters, export in (
        ("restriction", 512, source, reduced),
        ("analysis", args.size, settings, target),
    ):
        case = args.output / phase
        started = time.monotonic()
        run(
            args.executable,
            case,
            args.ranks,
            input_deck(size, 1, **parameters),
            args.launcher,
        )
        meta["runs"][phase] = {
            "input": str(case / "input"),
            "log": str(case / "run.log"),
            "output": str(export),
            "seconds": time.monotonic() - started,
        }
        (args.output / "runs.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Completed {phase} of {args.size}³ case", flush=True)


if __name__ == "__main__":
    main()
