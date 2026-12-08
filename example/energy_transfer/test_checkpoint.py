#!/usr/bin/env python3
"""Interrupt MPI analysis after checkpoint publication and verify the resumed output."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile

import numpy as np
import openpmd_api as opmd

from test_mhd import deck, manufactured, run, write_input


def interrupt(executable, directory, ranks, settings, minimum_units):
    directory.mkdir(exist_ok=True)
    (directory / "input").write_text(settings)
    command = [str(executable), "-i", "input"]
    if ranks > 1:
        command = [
            "mpiexec",
            "-n",
            str(ranks),
            "sh",
            "-c",
            'echo "$$" > "rank-$$.pid"; exec "$@"',
            "sh",
            *command,
        ]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    log = []
    with subprocess.Popen(
        command,
        cwd=directory,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            for line in process.stdout:
                log.append(line)
                match = re.search(r"Checkpoint saved (\d+) work units", line)
                if match and int(match[1]) >= minimum_units:
                    # Terminate ranks directly. Launchers may take time to
                    # forward a signal while small fixtures keep computing.
                    pids = (
                        [int(path.read_text()) for path in directory.glob("rank-*.pid")]
                        if ranks > 1
                        else [process.pid]
                    )
                    for pid in pids:
                        os.kill(pid, signal.SIGKILL)
                    process.communicate(timeout=30)
                    break
            else:
                raise AssertionError("Analysis exited before the expected checkpoint")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
            for path in directory.glob("rank-*.pid"):
                path.unlink()
            (directory / f"interrupted-{minimum_units}.log").write_text("".join(log))
    assert process.returncode != 0, "".join(log)
    assert (directory / "transfer.00000.bp.checkpoint").is_file()
    assert not (directory / "transfer.00000.bp").exists()
    return "".join(log)


def read(path):
    series = opmd.Series(str(path), opmd.Access.read_only)
    iteration = series.iterations[0]
    arrays = {}
    for name, mesh in iteration.meshes.items():
        for label, component in mesh.items():
            arrays[(name, label)] = component.load_chunk()
    series.flush()
    series.close()
    return arrays


def expect_failure(executable, directory, ranks, settings, message):
    directory.mkdir(exist_ok=True)
    (directory / "input").write_text(settings)
    command = [str(executable), "-i", "input"]
    if ranks > 1:
        command = ["mpiexec", "-n", str(ranks), *command]
    result = subprocess.run(
        command,
        cwd=directory,
        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    assert result.returncode != 0 and message in result.stdout, result.stdout


def check_low_pass(executable, root, ranks, source, n):
    directory = root / "restrict"
    output = directory / "coarse.bp"
    settings = deck(
        n,
        (n, n // 2, n // 2),
        input_file=source,
        low_pass_only="true",
        low_pass_resolution=n // 2,
        low_pass_cutoff=6,
        low_pass_output=output,
        checkpoint_interval=0,
    )
    run(executable, directory, ranks, settings)
    times = {path: path.stat().st_mtime_ns for path in output.iterdir()}
    run(executable, directory, ranks, settings)
    assert "Analysis already complete" in (directory / "run.log").read_text()
    assert times == {path: path.stat().st_mtime_ns for path in output.iterdir()}
    assert not output.with_suffix(".bp.checkpoint").exists()

    changed = settings.replace("low_pass_cutoff = 6", "low_pass_cutoff = 7")
    expect_failure(
        executable, directory, ranks, changed, "does not match this restriction"
    )
    assert times == {path: path.stat().st_mtime_ns for path in output.iterdir()}
    run(executable, directory, ranks, changed + "resume = false\n")
    run(executable, directory, ranks, changed)
    assert "Analysis already complete" in (directory / "run.log").read_text()

    # A combined job can reuse the same restricted snapshot. If it disappears
    # later, regenerate it while preserving the completed transfer result.
    combined = changed.replace("low_pass_only = true", "low_pass_only = false")
    run(executable, directory, ranks, combined)
    log = (directory / "run.log").read_text()
    assert f"Analysis already complete in {output}" in log
    assert "Writing low-pass input" not in log
    final = directory / "transfer.00000.bp"
    final_times = {path: path.stat().st_mtime_ns for path in final.iterdir()}
    output.rename(directory / "coarse-original.bp")
    run(executable, directory, ranks, combined)
    assert output.exists()
    assert "Writing low-pass input" in (directory / "run.log").read_text()
    assert final_times == {path: path.stat().st_mtime_ns for path in final.iterdir()}
    print("PASS signed low-pass reuse with checkpoints disabled, and mismatch handling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda p: Path(p).resolve())
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="energy-transfer-checkpoint-") as directory:
        root = Path(directory)
        n = 32
        source = root / "primitive.bp"
        rho, velocity, magnetic, pressure, _ = manufactured(n)
        write_input(source, rho, velocity, magnetic, pressure)
        settings = deck(
            n,
            (n, n // 2, n // 2),
            input_file=source,
            checkpoint_interval=1e-9,
            progress_interval=1e-9,
            mhd_mode="compressible",
            mhd_mediators="0,1",
            mhd_mediator_donors="1,2",
            compute_UU="true",
            compute_BB="true",
            compute_PU="true",
            compute_flux_U="true",
            compute_flux_W="true",
            compute_spec_U="true",
            compute_spec_W="true",
            compute_spec_B="true",
            compute_spec_rho="true",
        )
        reference = root / "reference"
        run(args.executable, reference, args.ranks, settings)
        resumed = root / "resumed"
        checkpoint = resumed / "transfer.00000.bp.checkpoint"
        # Interrupt within MHD donor work, mediator work, legacy donor work,
        # and after the first spectrum of the last phase.
        for minimum_units in (3, 7, 18, 21):
            ranks = 1 if minimum_units == 3 else args.ranks
            log = interrupt(args.executable, resumed, ranks, settings, minimum_units)
            if minimum_units == 3:
                saved = checkpoint.read_bytes()
                expect_failure(
                    args.executable,
                    resumed,
                    args.ranks,
                    settings.replace("num_shells = 4", "num_shells = 5"),
                    "does not match this analysis",
                )
                checkpoint.write_bytes(saved[:-1])
                expect_failure(
                    args.executable,
                    resumed,
                    args.ranks,
                    settings,
                    "Invalid or truncated energy-transfer checkpoint",
                )
                checkpoint.write_bytes(saved)
                # Block the temporary write on rank 0 while preserving the previous file.
                blocked = checkpoint.with_suffix(".checkpoint.tmp")
                blocked.unlink(missing_ok=True)
                blocked.mkdir()
                expect_failure(
                    args.executable,
                    resumed,
                    args.ranks,
                    settings,
                    "Cannot write energy-transfer checkpoint",
                )
                assert checkpoint.read_bytes() == saved
                blocked.rmdir()
            if minimum_units != 3:
                assert "Restored " in log, log
            if minimum_units >= 7:
                assert "Computing MHD shell energies" not in log, log
        run(args.executable, resumed, args.ranks, settings)
        log = (resumed / "run.log").read_text()
        assert "Restored " in log, log
        for phase in (
            "Preparing MHD spectral fields",
            "Computing MHD mediator transfers",
            "Preparing legacy transfer FFTs",
            "Computing U spectrum",
        ):
            assert phase not in log, log
        output = resumed / "transfer.00000.bp"
        assert not output.with_suffix(".bp.checkpoint").exists()
        actual, expected = read(output), read(reference / output.name)
        assert actual.keys() == expected.keys()
        tol = 2e-6 if args.single else 2e-12
        for key in expected:
            np.testing.assert_allclose(
                actual[key], expected[key], rtol=tol, atol=tol, err_msg=str(key)
            )
        print(
            f"PASS resumed transfer, triad, flux and spectrum outputs ({args.ranks} rank(s))"
        )

        times = {path: path.stat().st_mtime_ns for path in output.iterdir()}
        run(args.executable, resumed, args.ranks, settings.replace("1e-09", "0"))
        assert "Analysis already complete" in (resumed / "run.log").read_text()
        assert times == {path: path.stat().st_mtime_ns for path in output.iterdir()}
        print("PASS completed result is reused and untouched")
        check_low_pass(args.executable, root, args.ranks, source, n)


if __name__ == "__main__":
    main()
