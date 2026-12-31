"""FITS exports preserve the experiment and remain usable after relocation."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from dingo import simulation
from dingo.validation import workflow as workflow


def export_package(*args, **kwargs):
    return workflow.export_mock(*args, images_only=False, **kwargs)


def settings(**overrides):
    return (
        dict(
            size=17,
            center=(8.3, 8.7),
            effective_radius=1.5,
            velocity=200.0,
            turnover=2.0,
            inclination=60.0,
            pa=35.0,
            noise_sigma=0.02,
            seed=701,
        )
        | overrides
    )


def snapshot(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(directory).rglob("*")
        if path.is_file()
    }


@pytest.fixture
def small_mock(tmp_path, grism_cal):
    return workflow.create_experiment(tmp_path / "workspace", settings())


def test_export_preserves_all_source_pixels_metadata_and_hashes(small_mock, tmp_path, monkeypatch):
    original = snapshot(small_mock)

    def forbidden(*args, **kwargs):
        raise AssertionError("Export must not regenerate, optimize, or sample")

    monkeypatch.setattr(simulation, "make_mock", forbidden)
    monkeypatch.setattr(simulation, "_noise_images", forbidden)
    monkeypatch.setattr(workflow, "fit_experiment", forbidden)
    monkeypatch.setattr(workflow, "sample_experiment", forbidden)
    exported = export_package(small_mock, tmp_path / "mock_fits")
    assert exported.name == f"disk_v200_i60_seed701_{small_mock.name[:8]}"
    source = small_mock / "inputs/ID9000001"
    target = exported / "inputs/ID9000001"
    for name in ("image.fits", "R.fits", "C.fits"):
        assert (source / name).read_bytes() == (target / name).read_bytes()
    for name in ("truth.npz", "workflow_mock.json"):
        assert (small_mock / name).read_bytes() == (exported / name).read_bytes()

    config = yaml.safe_load((target / "config_kinematics.yaml").read_text())
    for pupil in ("R", "C"):
        assert config["image"][pupil]["path"] == [f"{pupil}.fits", 0]
    with np.load(small_mock / "truth.npz", allow_pickle=False) as arrays:
        for filename, key, unit in (
            ("R_clean.fits", "noiseless_R", "arbitrary"),
            ("C_clean.fits", "noiseless_C", "arbitrary"),
            ("emission.fits", "image", "arbitrary"),
            ("velocity_los.fits", "velocity_los", "km/s"),
        ):
            with fits.open(exported / "truth" / filename) as hdus:
                np.testing.assert_array_equal(hdus[0].data, arrays[key])
                assert hdus[0].header["BUNIT"] == unit

    loaded = simulation.load_mock(exported)
    original_metadata = json.loads((small_mock / "truth.json").read_text())
    assert loaded.truth == original_metadata["truth"]
    assert loaded.metadata["generation_provenance"] == original_metadata["generation_provenance"]
    assert loaded.metadata["seed"] == 701
    for name, checksum in loaded.metadata["input_sha256"].items():
        assert checksum == hashlib.sha256((target / name).read_bytes()).hexdigest()

    manifest = json.loads((exported / "export_manifest.json").read_text())
    assert manifest["schema"] == "dingo-mock-fits-export-v1"
    assert manifest["identity"]["generation_key"] == small_mock.name
    exported_hashes = snapshot(exported)
    exported_hashes.pop("export_manifest.json")
    assert manifest["exported_sha256"] == exported_hashes
    assert snapshot(small_mock) == original


def test_repeated_export_is_verified_and_not_rewritten(small_mock, tmp_path):
    root = tmp_path / "mock_fits"
    first = export_package(small_mock, root)
    original = snapshot(first)
    timestamps = {str(p.relative_to(first)): p.stat().st_mtime_ns for p in first.rglob("*") if p.is_file()}
    second = export_package(small_mock, root)
    assert second == first
    assert snapshot(second) == original
    assert {
        str(p.relative_to(first)): p.stat().st_mtime_ns for p in first.rglob("*") if p.is_file()
    } == timestamps


@pytest.mark.parametrize(
    "filename", ["inputs/ID9000001/R.fits", "truth/R_clean.fits", "truth.json", "export_manifest.json"]
)
def test_changed_exports_are_rejected_without_replacing_them(small_mock, tmp_path, filename):
    original = snapshot(small_mock)
    root = tmp_path / "mock_fits"
    exported = export_package(small_mock, root)
    (exported / filename).write_bytes(b"changed export: must not be silently repaired")
    changed = snapshot(exported)
    with pytest.raises((ValueError, OSError)):
        export_package(small_mock, root)
    assert snapshot(exported) == changed
    assert snapshot(small_mock) == original


def test_unmarked_destination_is_never_overwritten(small_mock, tmp_path):
    root = tmp_path / "mock_fits"
    conflict = root / f"disk_v200_i60_seed701_{small_mock.name[:8]}"
    conflict.mkdir(parents=True)
    (conflict / "keep.txt").write_text("unrelated files")
    before = snapshot(conflict)
    with pytest.raises((ValueError, OSError)):
        export_package(small_mock, root)
    assert snapshot(conflict) == before


def test_modified_manifest_provenance_is_rejected_without_replacing_it(small_mock, tmp_path):
    root = tmp_path / "mock_fits"
    exported = export_package(small_mock, root)
    path = exported / "export_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["original_generation_provenance"]["numpy"] = "incorrect recorded version"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    changed = snapshot(exported)
    with pytest.raises(ValueError):
        export_package(small_mock, root)
    assert snapshot(exported) == changed


def test_distinct_noise_and_geometry_and_custom_labels_have_distinct_exports(small_mock, tmp_path):
    root = tmp_path / "mock_fits"
    original = export_package(small_mock, root)
    before = snapshot(original)
    other_seed = workflow.create_experiment(tmp_path / "workspace", settings(seed=702))
    other_geometry = workflow.create_experiment(tmp_path / "workspace", settings(pa=42.0))
    seeded = export_package(other_seed, root)
    geometric = export_package(other_geometry, root)
    labeled = export_package(small_mock, root, label="clump-test")
    assert len({original, seeded, geometric, labeled}) == 4
    assert labeled.name == f"clump-test_seed701_{small_mock.name[:8]}"
    # PA is intentionally omitted from the readable prefix; the key distinguishes it.
    assert geometric.name.startswith("disk_v200_i60_seed701_")
    assert snapshot(original) == before
    for export in (original, seeded, geometric, labeled):
        simulation.load_mock(export)


@pytest.mark.parametrize("label", ["", "../escape", "/absolute", "a/b", "a\\b", ".", ".."])
def test_invalid_labels_cannot_escape_export_root(small_mock, tmp_path, label):
    original = snapshot(small_mock)
    with pytest.raises((TypeError, ValueError)):
        export_package(small_mock, tmp_path / "mock_fits", label=label)
    assert snapshot(small_mock) == original


def test_export_cannot_add_files_inside_original_mock(small_mock):
    original = snapshot(small_mock)
    with pytest.raises(ValueError):
        export_package(small_mock, small_mock / "exports")
    assert snapshot(small_mock) == original


def test_plain_saved_mock_can_export_without_workflow_cache_marker(tmp_path, grism_cal):
    mock = simulation.make_mock(tmp_path / "plain_mock", **settings())
    original = snapshot(mock.directory)
    assert not (mock.directory / "workflow_mock.json").exists()
    exported = export_package(mock.directory, tmp_path / "mock_fits")
    assert exported.name.startswith("disk_v200_i60_seed701_")
    assert (exported / "workflow_mock.json").is_file()
    assert simulation.load_mock(exported).truth == mock.truth
    assert snapshot(mock.directory) == original


def test_relocated_export_loads_through_source_model_without_original(small_mock, tmp_path):
    from dingo.model import SourceModel

    exported = export_package(small_mock, tmp_path / "mock_fits")
    moved = tmp_path / "different_location" / exported.name
    moved.parent.mkdir()
    shutil.move(str(exported), moved)
    small_mock.rename(small_mock.with_name("original_unavailable"))
    assert not small_mock.exists()
    loaded = simulation.load_mock(moved)
    model = SourceModel(
        loaded.source_id,
        data_dir=loaded.data_dir,
        center=(8.0, 8.0),
        free_center=True,
        center_bounds=((2.0, 14.0), (2.0, 14.0)),
        noise_sigma=0.02,
        device="cpu",
    )
    for pupil in ("R", "C"):
        image = fits.getdata(loaded.data_dir / f"ID{loaded.source_id}/{pupil}.fits")
        np.testing.assert_array_equal(model.data[pupil].cpu().numpy(), image)


def test_default_export_is_only_three_images_and_preserves_originals(small_mock, tmp_path):
    before = snapshot(small_mock)
    root = tmp_path / "mock_data"
    destination = workflow.export_mock(small_mock, root)
    assert {p.name for p in destination.iterdir()} == {"R.fits", "C.fits", "image.fits"}
    for name in ("R.fits", "C.fits", "image.fits"):
        assert (destination / name).read_bytes() == (small_mock / "inputs/ID9000001" / name).read_bytes()
    timestamps = {p.name: p.stat().st_mtime_ns for p in destination.iterdir()}
    assert workflow.export_mock(small_mock, root) == destination
    assert timestamps == {p.name: p.stat().st_mtime_ns for p in destination.iterdir()}
    (destination / "R.fits").write_bytes(b"changed")
    changed = snapshot(destination)
    with pytest.raises(ValueError, match="Conflicting"):
        workflow.export_mock(small_mock, root)
    assert snapshot(destination) == changed
    assert snapshot(small_mock) == before
