"""Source configuration provenance and compatibility, without running a fit."""

import numpy as np
import pytest
import yaml
from astropy.io import fits

from dingo.imaging import catalogs
from dingo.imaging.source_config import ensure_source_config


@pytest.fixture
def source(tmp_path, monkeypatch):
    folder = tmp_path / "ID9000002"
    folder.mkdir()
    for pupil in ("R", "C"):
        header = fits.Header(dict(ID=9000002, ZSPEC=1.4, LINEWAVE=4.5, R_FIT=5, MODULE="B"))
        fits.writeto(folder / f"{pupil}.fits", np.ones((11, 11)), header)
    monkeypatch.setattr(catalogs, "lookup_source", lambda *a, **k: dict(ra=120.0, dec=-30.0, zspec=1.4))
    monkeypatch.setattr(catalogs, "lookup_module", lambda *a, **k: "B")
    return folder


def test_new_config_uses_own_catalogue_and_cutout_metadata(source):
    path = ensure_source_config(9000002, source.parent)
    config = yaml.safe_load(path.read_text())
    assert path == source / "config_kinematics.yaml"
    assert config["summary"] == dict(
        name="ID9000002",
        ra=120.0,
        dec=-30.0,
        z=1.4,
        lambda_rest=1.875,
        filter="F444W",
        mode="kinematics",
        r_fit=5,
    )
    for pupil in ("R", "C"):
        assert config["image"][pupil]["module"] == "B"
        assert config["image"][pupil]["path"] == [f"ID9000002/{pupil}.fits", 0]
        assert "cutout" not in config["image"][pupil]
    assert config["velocity"]["x0_v"] == config["velocity"]["y0_v"] == 5
    assert not list(source.glob(".source-config-*"))


def test_existing_config_is_preserved_byte_for_byte_even_without_catalogues(source, monkeypatch):
    path = ensure_source_config(9000002, source.parent)
    original = path.read_bytes() + b"\n# hand-set fitting settings stay intact\n"
    path.write_bytes(original)
    monkeypatch.setattr(
        catalogs,
        "lookup_source",
        lambda *a, **k: pytest.fail("Existing config must not require a catalogue lookup"),
    )
    assert ensure_source_config(9000002, source.parent) == path
    assert path.read_bytes() == original


@pytest.mark.parametrize("replacement,match", [("ID1234", "source ID"), ("r_fit: 4", "cutout size")])
def test_wrong_existing_identity_or_size_is_rejected(source, replacement, match):
    path = ensure_source_config(9000002, source.parent)
    text = (
        path.read_text().replace("ID9000002", replacement)
        if replacement.startswith("ID")
        else path.read_text().replace("r_fit: 5", replacement)
    )
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        ensure_source_config(9000002, source.parent)
    assert path.read_text() == text


def test_explicit_overwrite_regenerates_but_default_preserves(source):
    path = ensure_source_config(9000002, source.parent)
    path.write_text(path.read_text() + "\n# custom\n")
    ensure_source_config(9000002, source.parent, overwrite=True)
    assert "# custom" not in path.read_text()


@pytest.mark.parametrize("shape", [(10, 10), (11, 9), (9, 9), (3, 3, 3)])
def test_bad_or_mismatched_cutout_shape(source, shape):
    fits.writeto(source / "C.fits", np.ones(shape), overwrite=True)
    with pytest.raises(ValueError, match="shape|square"):
        ensure_source_config(9000002, source.parent)
    assert not (source / "config_kinematics.yaml").exists()


@pytest.mark.parametrize(
    "keyword,value,match",
    [("ID", 999, "header ID"), ("R_FIT", 3, "R_FIT"), ("ZSPEC", 1.1, "ZSPEC"), ("LINEWAVE", 4.0, "LINEWAVE")],
)
def test_conflicting_header_metadata_is_rejected(source, keyword, value, match):
    fits.setval(source / "R.fits", keyword, value=value)
    with pytest.raises(ValueError, match=match):
        ensure_source_config(9000002, source.parent)
    assert not (source / "config_kinematics.yaml").exists()


def test_modules_use_headers_or_spectra_and_never_guess(source, monkeypatch):
    monkeypatch.setattr(catalogs, "lookup_module", lambda *a, **k: None)
    assert (
        yaml.safe_load(ensure_source_config(9000002, source.parent).read_text())["image"]["R"]["module"]
        == "B"
    )
    (source / "config_kinematics.yaml").unlink()
    fits.delval(source / "R.fits", "MODULE")
    with pytest.raises(ValueError, match="Cannot determine NIRCam module"):
        ensure_source_config(9000002, source.parent)
    path = ensure_source_config(9000002, source.parent, module_R="A")
    assert yaml.safe_load(path.read_text())["image"]["R"]["module"] == "A"


def test_header_catalogue_module_disagreement_requires_explicit_override(source, monkeypatch):
    monkeypatch.setattr(catalogs, "lookup_module", lambda *a, **k: "A")
    with pytest.raises(ValueError, match="disagrees"):
        ensure_source_config(9000002, source.parent)
    path = ensure_source_config(9000002, source.parent, module_R="B", module_C="B")
    assert yaml.safe_load(path.read_text())["image"]["C"]["module"] == "B"


@pytest.mark.parametrize("field,value", [("ra", np.nan), ("dec", 100.0), ("zspec", None), ("zspec", -2.0)])
def test_invalid_catalogue_values_do_not_create_config(source, monkeypatch, field, value):
    record = dict(ra=120.0, dec=-30.0, zspec=1.4)
    record[field] = value
    monkeypatch.setattr(catalogs, "lookup_source", lambda *a, **k: record)
    with pytest.raises(ValueError):
        ensure_source_config(9000002, source.parent)
    assert not (source / "config_kinematics.yaml").exists()


def test_existing_explicit_origins_are_preserved_and_size_checked(source):
    path = ensure_source_config(9000002, source.parent)
    config = yaml.safe_load(path.read_text())
    config["image"]["R"]["cutout"] = [-142, 38, 11, 11]
    path.write_text(yaml.safe_dump(config))
    original = path.read_bytes()
    ensure_source_config(9000002, source.parent)
    assert path.read_bytes() == original
    config["image"]["R"]["cutout"][2] = 9
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cutout"):
        ensure_source_config(9000002, source.parent)
