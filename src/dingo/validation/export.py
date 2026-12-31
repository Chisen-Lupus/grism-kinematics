"""Portable FITS copies of saved mocks; no rendering or inference is run."""

import hashlib
import json
import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

SCHEMA = "dingo-mock-fits-export-v1"
PRODUCTS = {
    "R_clean.fits": ("noiseless_R", "arbitrary", "Noiseless dispersed R detector image"),
    "C_clean.fits": ("noiseless_C", "arbitrary", "Noiseless dispersed C detector image"),
    "emission.fits": ("image", "arbitrary", "Intrinsic noiseless emission-line source map"),
    "velocity_los.fits": ("velocity_los", "km/s", "Injected line-of-sight velocity on the source grid"),
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _generation_identity(mock):
    marker = mock.directory / "workflow_mock.json"
    if marker.exists():
        identity = json.loads(marker.read_text())
        if (
            not isinstance(identity, dict)
            or "settings" not in identity
            or identity.get("generation_provenance") != mock.metadata.get("generation_provenance")
        ):
            raise ValueError("Mock workflow identity disagrees with its saved generation provenance.")
    else:
        # Older make_mock outputs predate the notebook cache marker.
        identity = dict(
            settings=mock.metadata["generation_settings"],
            generation_provenance=mock.metadata["generation_provenance"],
        )
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    return identity, hashlib.sha256(encoded).hexdigest()[:24]


def _verify_export(directory, expected):
    """Compare the requested payload with both its manifest and actual bytes."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Conflicting export destination: {directory}")
    marker = directory / "export_manifest.json"
    try:
        saved = json.loads(marker.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Refusing an unmarked or invalid export: {directory}") from error
    for name in (
        "schema",
        "identity",
        "exported_sha256",
        "original_generation_provenance",
        "config_path_base",
        "imaging",
        "diagnostic_products",
    ):
        if saved.get(name) != expected[name]:
            raise ValueError(f"Conflicting export {name}: {directory}; use a different label or root.")
    if marker.is_symlink():
        raise ValueError("The export manifest must not be a symlink.")
    for name, checksum in expected["exported_sha256"].items():
        path = directory / name
        if (
            any((directory / parent).is_symlink() for parent in Path(name).parents)
            or path.is_symlink()
            or not path.is_file()
            or _sha(path) != checksum
        ):
            raise ValueError(f"Export file changed or is missing: {path}")


def _export_images(mock, destination):
    """Save only the three images, directly inside the galaxy folder."""
    from ..simulation import load_mock

    source = mock.data_dir / f"ID{mock.source_id}"
    names = ("R.fits", "C.fits", "image.fits")
    expected = {name: _sha(source / name) for name in names}
    if destination.exists():
        if (
            not destination.is_dir()
            or {p.name for p in destination.iterdir()} != set(names)
            or any(
                (destination / name).is_symlink()
                or not (destination / name).is_file()
                or _sha(destination / name) != checksum
                for name, checksum in expected.items()
            )
        ):
            raise ValueError(f"Conflicting mock images: {destination}; use a different label or root.")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mock-images-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "images"
        stage.mkdir()
        for name in names:
            shutil.copy2(source / name, stage / name)
        if load_mock(mock.directory).metadata != mock.metadata:
            raise ValueError("Original mock changed during export.")
        if any(_sha(stage / name) != checksum for name, checksum in expected.items()):
            raise ValueError("Original mock images changed during export.")
        destination.mkdir()
        try:
            stage.replace(destination)
        except BaseException:
            try:
                destination.rmdir()
            except OSError:
                pass
            raise
    return destination


def export_mock(mock_directory, export_root, *, label=None, images_only=True):
    """Save R.fits, C.fits, and image.fits directly in a readable galaxy folder.

    Returns the readable package directory. An optional safe filename label
    replaces ``disk_v<km/s>_i<degrees>``; seed and generation-key suffix remain.
    Existing images are verified and reused, never silently overwritten.
    ``images_only=False`` retains the earlier full diagnostic-package export.
    """
    from astropy.io import fits

    from ..simulation import load_mock

    mock = load_mock(mock_directory)
    workflow, generation_key = _generation_identity(mock)
    if label is None:
        velocity = mock.truth["velocity.V_rot"]
        inclination = mock.metadata["generation_settings"]["inclination"]
        label = f"disk_v{velocity:g}_i{inclination:g}"
    if (
        not isinstance(label, str)
        or len(label) > 120
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label) is None
    ):
        raise ValueError(
            "label must be 1–120 filename characters: letters, digits, '_', '-', or '.', starting with a letter or digit."
        )
    root = Path(export_root).expanduser().resolve()
    destination = root / f"{label}_seed{mock.metadata['seed']}_{generation_key[:8]}"
    if (
        root == mock.directory
        or mock.directory in root.parents
        or destination == mock.directory
        or destination in mock.directory.parents
    ):
        raise ValueError("Use a nonnested export directory separate from the original mock.")
    if destination.is_symlink():
        raise ValueError(f"Conflicting export destination is a symlink: {destination}")
    if not isinstance(images_only, bool):
        raise ValueError("images_only must be True or False.")
    if images_only:
        return _export_images(mock, destination)

    source_relative = Path("inputs") / f"ID{mock.source_id}"
    source_files = [source_relative / name for name in mock.metadata["input_sha256"]]
    source_files += [Path("truth.json"), Path("truth.npz")]
    if (mock.directory / "workflow_mock.json").exists():
        source_files.append(Path("workflow_mock.json"))
    source_hashes = {str(name): _sha(mock.directory / name) for name in sorted(source_files)}
    identity = dict(generation_key=generation_key, label=label, source_sha256=source_hashes)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dingo-mock-export-", dir=root) as temporary:
        stage = Path(temporary) / "package"
        source = stage / source_relative
        source.mkdir(parents=True)
        for name in mock.metadata["input_sha256"]:
            shutil.copy2(mock.directory / source_relative / name, source / name)
        config_path = source / "config_kinematics.yaml"
        config = yaml.safe_load(config_path.read_text())
        for pupil in ("R", "C"):
            config["image"][pupil]["path"] = [f"{pupil}.fits", 0]
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        shutil.copy2(mock.directory / "truth.npz", stage / "truth.npz")
        if (mock.directory / "workflow_mock.json").exists():
            shutil.copy2(mock.directory / "workflow_mock.json", stage / "workflow_mock.json")
        else:
            _write_json(stage / "workflow_mock.json", workflow)
        metadata = deepcopy(mock.metadata)
        metadata["input_sha256"] = {name: _sha(source / name) for name in metadata["input_sha256"]}
        _write_json(stage / "truth.json", metadata)
        truth_folder = stage / "truth"
        truth_folder.mkdir()
        with np.load(stage / "truth.npz", allow_pickle=False) as arrays:
            for filename, (key, unit, description) in PRODUCTS.items():
                array = arrays[key]
                header = fits.Header()
                header["BUNIT"] = (unit, "Array units; flux is arbitrary")
                header["CONTENT"] = description
                header["MOCKKEY"] = generation_key
                header["SEED"] = mock.metadata["seed"]
                header["TRUTH"] = (True, "Diagnostic product; not a fitting input")
                fits.writeto(truth_folder / filename, array, header=header)
                np.testing.assert_array_equal(fits.getdata(truth_folder / filename), array)
        payload = {str(p.relative_to(stage)): _sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = dict(
            schema=SCHEMA,
            identity=identity,
            original_directory=str(mock.directory),
            original_generation_provenance=mock.metadata["generation_provenance"],
            exported_sha256=payload,
            config_path_base="Directory containing config_kinematics.yaml",
            imaging="Intrinsic noiseless line-emission map; no broadband/direct-image observation.",
            diagnostic_products={
                name: dict(array=key, unit=unit, description=description)
                for name, (key, unit, description) in PRODUCTS.items()
            },
        )
        _write_json(stage / "export_manifest.json", manifest)
        load_mock(stage)
        if load_mock(mock.directory).metadata != mock.metadata or source_hashes != {
            str(name): _sha(mock.directory / name) for name in sorted(source_files)
        }:
            raise ValueError("Original mock changed during export; no package was published.")
        if destination.exists():
            _verify_export(destination, manifest)
            print(f"Using saved FITS export: {destination}", flush=True)
            return destination
        # Reserve without replacing even an empty pre-existing directory.
        destination.mkdir()
        try:
            stage.replace(destination)
        except BaseException:
            # Remove only our empty reservation; never delete another writer's files.
            try:
                destination.rmdir()
            except OSError:
                pass
            raise
    print(f"Exported mock FITS: {destination}", flush=True)
    return destination
