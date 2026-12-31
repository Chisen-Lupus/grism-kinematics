"""A new fit can start in its own project, with no saved fit or repository links."""

from pathlib import Path

from dingo.cli import _parser
from dingo.config import data_directory


def test_configuration_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DINGO_CONFIG", raising=False)
    nested = Path("configs/dingo.yaml")
    nested.parent.mkdir()
    nested.touch()
    assert _parser().parse_args(["status"]).config == nested
    Path("dingo.yaml").touch()
    assert _parser().parse_args(["status"]).config == Path("dingo.yaml")
    monkeypatch.setenv("DINGO_CONFIG", "external.yaml")
    assert _parser().parse_args(["status"]).config == Path("external.yaml")
    assert _parser().parse_args(["status", "--config", "selected.yaml"]).config == Path("selected.yaml")


def test_input_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("DINGO_DATA_DIR", raising=False)
    workspace = tmp_path / "checkout"
    shared = tmp_path / "data/grism"
    shared.mkdir(parents=True)
    assert data_directory(workspace) == shared
    (workspace / "data").mkdir(parents=True)
    assert data_directory(workspace) == workspace / "data"
    monkeypatch.setenv("DINGO_DATA_DIR", str(tmp_path / "custom"))
    assert data_directory(workspace) == tmp_path / "custom"


def test_incompatible_run_is_rejected_before_any_writes(tmp_path):
    import json

    import pytest

    from dingo.cli import main

    source = tmp_path / "sources/1/fit"
    source.mkdir(parents=True)
    (source / "profile_recovery.json").write_text(json.dumps({"identity": {"code_sha256": {"old.py": "ab"}}}))
    (tmp_path / "run.yaml").write_text("previous run")
    config = Path(__file__).resolve().parents[1] / "examples/dingo.yaml"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as exc:
        main(["fit", "--all", "--config", str(config), "--output", str(tmp_path)])
    assert exc.value.code == 2
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_example_notebooks_are_clean():
    """Keep rendered outputs, execution history and attachments out of the examples."""
    import nbformat

    examples = Path(__file__).resolve().parents[1] / "examples"
    notebooks = sorted(examples.glob("*.ipynb"))
    assert [path.name for path in notebooks] == ["real_data.ipynb", "simulations.ipynb"]
    for path in notebooks:
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        assert "widgets" not in book.metadata, path
        for cell in book.cells:
            assert not cell.get("attachments"), path
            assert not cell.get("outputs"), path
            assert cell.get("execution_count") is None, path


def test_real_example_cutouts():
    import numpy as np
    from astropy.io import fits

    from dingo.data import estimate_background_sigma, masked_input

    folder = Path(__file__).resolve().parents[1] / "examples/data/ID15665"
    for stem in ("R", "C", "image"):
        pixels = fits.getdata(folder / f"{stem}.fits")
        assert pixels.shape == (81, 81)
        assert np.isfinite(pixels).any()
        if stem != "image":
            usable, _ = masked_input(folder, stem, "current")
            assert estimate_background_sigma(usable) > 0
