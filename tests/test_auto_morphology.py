"""Missing continuum fits are prepared once, without changing existing runs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dingo.imaging import pysersic as pw


def write_morph(directory, source=9000002, status="ok"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"PaA_{source}.csv"
    path.write_text(
        f"line,ID,status,morph_band,inclination,r_e_fit,n_fit\nPaA,{source},{status},F150W,60,0.126,1.2\n"
    )
    return path


@pytest.mark.parametrize("status", ["ok", "failed"])
def test_existing_morphology_is_reused_even_without_pysersic_python(tmp_path, status):
    path = write_morph(tmp_path, status=status)
    before = path.read_bytes()
    actual = pw.ensure_morphology(9000002, morph_dir=tmp_path, python_executable=tmp_path / "missing-python")
    assert actual == path and path.read_bytes() == before


def test_missing_morphology_uses_isolated_process_and_preserves_device_choice(tmp_path, monkeypatch):
    import subprocess as sp

    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def run(command, **kwargs):
        calls.append((command, kwargs))
        write_morph(Path(command[command.index("--morph-dir") + 1]))
        return sp.CompletedProcess(command, 0)

    monkeypatch.setattr(sp, "run", run)
    actual = pw.ensure_morphology(
        9000002,
        data_dir=tmp_path / "data",
        morph_dir=tmp_path / "morph",
        output_root=tmp_path / "fits",
        python_executable=sys.executable,
    )
    command, options = calls[0]
    assert command[:4] == [sys.executable, "-u", "-m", "dingo.imaging.pysersic"]
    assert command[command.index("--source") + 1] == "9000002"
    assert command[command.index("--output-root") + 1] == str(tmp_path / "fits")
    assert options["check"] is True and Path(options["cwd"]) == pw.REPO
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert options["env"]["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert actual.is_file()
    # Repeating the preparation does not run a second fit.
    assert pw.ensure_morphology(9000002, morph_dir=tmp_path / "morph") == actual
    assert len(calls) == 1


def test_morphology_created_by_another_worker_is_reused_after_lock(tmp_path, monkeypatch):
    import fcntl

    def lock(fd, operation):
        if operation == fcntl.LOCK_EX:
            write_morph(tmp_path)

    monkeypatch.setattr(fcntl, "flock", lock)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("duplicate morphology fit"))
    assert pw.ensure_morphology(9000002, morph_dir=tmp_path, python_executable=sys.executable).is_file()


@pytest.mark.parametrize("exit_success", [False, True])
def test_failed_or_incomplete_child_never_counts_as_saved_fit(tmp_path, monkeypatch, exit_success):
    def run(command, **kwargs):
        if not exit_success:
            raise subprocess.CalledProcessError(7, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError):
        pw.ensure_morphology(9000002, morph_dir=tmp_path, python_executable=sys.executable)
    assert not (tmp_path / "PaA_9000002.csv").exists()


def test_importing_workflow_does_not_initialize_jax():
    code = "import sys; import dingo.imaging.pysersic; assert 'jax' not in sys.modules; assert 'pysersic' not in sys.modules"
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=pw.REPO,
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(pw.__file__).resolve().parents[2])},
    )


def test_worker_uses_notebook_defaults_and_reuses_completed_fit(tmp_path, monkeypatch):
    prepared, result = object(), object()
    calls = []

    def prepare(source_id, **kwargs):
        calls.append(("prepare", source_id, kwargs))
        return prepared

    def fit(actual, **kwargs):
        assert actual is prepared
        calls.append(("fit", kwargs))
        return result

    def save(actual, fitted, **kwargs):
        assert actual is prepared and fitted is result
        calls.append(("save", kwargs))
        return {"morphology": write_morph(kwargs["morph_dir"])}

    monkeypatch.setattr(pw, "prepare_source", prepare)
    monkeypatch.setattr(pw, "fit_source", fit)
    monkeypatch.setattr(pw, "save_result", save)
    args = [
        "--source",
        "9000002",
        "--data-dir",
        str(tmp_path / "data"),
        "--morph-dir",
        str(tmp_path / "morph"),
        "--output-root",
        str(tmp_path / "fits"),
    ]
    pw.main(args)
    assert calls == [
        ("prepare", 9000002, {"data_dir": tmp_path / "data", "cutout_size": 101}),
        ("fit", {"method": "laplace", "seed": 0, "num_warmup": 1000, "num_samples": 1000, "num_chains": 4}),
        (
            "save",
            {
                "morph_dir": tmp_path / "morph",
                "output_root": tmp_path / "fits",
                "q0": 0.2,
                "method": "laplace",
                "seed": 0,
            },
        ),
    ]
    pw.main(args)
    assert len(calls) == 3
