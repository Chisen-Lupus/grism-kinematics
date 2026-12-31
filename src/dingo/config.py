"""Locations for the project configuration and notebook defaults."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE.parent
_checkout = (
    SOURCE.parent if SOURCE.name == "src" and (SOURCE.parent / "pyproject.toml").is_file() else Path.cwd()
)
WORKSPACE = Path(os.environ.get("DINGO_WORKSPACE", _checkout)).expanduser().resolve()


def data_directory(workspace=WORKSPACE):
    """Use explicitly configured cutouts, local data or a shared data/grism tree."""
    if os.getenv("DINGO_DATA_DIR"):
        return Path(os.environ["DINGO_DATA_DIR"]).expanduser().resolve()
    local = workspace / "data"
    shared = workspace.parent / "data" / "grism"
    return shared if not local.exists() and shared.is_dir() else local


DATA_DIR = data_directory()
_mock_project = WORKSPACE.parent / "projects" / "mock_validation"
MOCK_DIR = _mock_project if _mock_project.is_dir() and "DINGO_WORKSPACE" not in os.environ else WORKSPACE

INPUT_MODES = ("auto", "current", "original")


def grism_choice(value):
    token = str(value).strip().upper()
    if token in ("RC", "R+C", "BOTH"):
        return "RC"
    if token in ("R", "C"):
        return token
    raise ValueError("Choose R, C or RC.")


def fit_choices(fit):
    emission = str(fit.get("emission", "free")).lower()
    if emission not in ("free", "sersic"):
        raise ValueError("Choose free or sersic emission.")
    return emission, grism_choice(fit.get("grisms", "RC"))


def finite_number(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def validate_spacing(spacing):
    if spacing is not None and not 1 <= finite_number(spacing, "map_spacing") <= 10:
        raise ValueError("map_spacing must be None or a node spacing from 1 to 10 pixels.")


def pa_width(value):
    sigma = finite_number(value, "pa_sigma")
    if sigma <= 0:
        raise ValueError("pa_sigma must be positive, in degrees.")
    return sigma


def read_pa_table(path):
    """Keep only the source IDs and cutout angles so a run can move without its CSV."""
    angles = {}
    with Path(path).expanduser().open(newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                sid = int(row["source_id"])
                angle = float(row["pa_cutout_deg"])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError("PA table needs numeric source_id and pa_cutout_deg columns.") from exc
            if sid <= 0 or str(sid) in angles or not np.isfinite(angle):
                raise ValueError(f"Invalid or duplicate imaging PA for ID{sid}.")
            angles[str(sid)] = angle % 180
    if not angles:
        raise ValueError("Empty imaging PA table.")
    return angles


def load_config(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    for name in ("data", "calibration", "morphology", "output"):
        config[name] = (path.parent / Path(config[name]).expanduser()).resolve()
    if config.get("reference"):
        config["reference"] = (path.parent / Path(config["reference"]).expanduser()).resolve()
    if not config.get("prepared_only") and os.getenv("GRISM_CAL_DIR"):
        config["calibration"] = Path(os.environ["GRISM_CAL_DIR"]).expanduser().resolve()
    if config["inputs"] not in INPUT_MODES:
        raise ValueError(f"inputs must be one of {INPUT_MODES}")
    config["fit"] = dict(config["fit"], noise_sigma=None, use_inclination_prior=True, fast_nnls=True)
    fit = config["fit"]
    table = fit.pop("pa_table", None)
    if table is not None:
        if fit.get("pa_mean") is not None:
            raise ValueError("Choose either fit.pa_table or fit.pa_mean.")
        fit["pa_mean"] = read_pa_table(path.parent / Path(table).expanduser())
    elif isinstance(fit.get("pa_mean"), dict):
        fit["pa_mean"] = {str(k): finite_number(v, "pa_mean") % 180 for k, v in fit["pa_mean"].items()}
    sample = config["sampling"]
    if (
        type(sample["walkers"]) is not int
        or sample["walkers"] < 12
        or sample["walkers"] % 2
        or type(sample["warmup"]) is not int
        or sample["warmup"] < 0
        or not sample["draws"]
        or any(type(n) is not int or n <= 0 for n in sample["draws"])
        or sample["draws"] != sorted(set(sample["draws"]))
    ):
        raise ValueError("Use even walkers >= 12, nonnegative warmup and increasing positive draw counts.")
    return config


def _sha(path):
    """Hash an input without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_plain(record), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
