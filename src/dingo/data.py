"""Validate raw cutouts and morphology, mask edits and stage a portable run."""

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from .config import INPUT_MODES, _json, _sha, finite_number, pa_width
from .grism import _calibration_hashes, empirical_response, validate_response

GRISM_PIXEL_ARCSEC = 0.063  # NIRCam grism (LW) source-frame pixel
FILL_REPEATS = 20  # an exact value in at least this many pixels is a ds9 fill
MIN_USABLE_PIXELS = 200  # usable grism pixels needed to estimate the noise: at least this many,
MIN_USABLE_FRACTION = 0.25  # and at least this fraction of the cutout
FOOTPRINT_LIGHT = 0.99  # the footprint holds this fraction of the Sersic light


class SkipSource(Exception):
    """A source that cannot be fitted as it is; the message says why."""


def estimate_background_sigma(image, source_mask=None, sigma=3.0, maxiters=10):
    """
    Sigma-clipped rms of the off-source background of a 2D image.

    In a DINGO grism cutout the emission line covers a small minority of pixels, so
    iterative sigma clipping rejects the trace on its own and no explicit mask is
    needed. Pass `source_mask` (True = exclude) when the trace fills a larger
    fraction of the cutout.

    Accepts a torch.Tensor or an ndarray; returns a float.
    """
    from astropy.stats import sigma_clipped_stats

    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image, dtype=np.float64)
    good = np.isfinite(image)
    if source_mask is not None:
        if isinstance(source_mask, torch.Tensor):
            source_mask = source_mask.detach().cpu().numpy()
        good &= ~np.asarray(source_mask, dtype=bool)
    _, _, std = sigma_clipped_stats(image[good], sigma=sigma, maxiters=maxiters)
    return float(std)


def edited_pixels(current, original):
    """Pixels changed by hand: where the cleaned array differs from the original."""
    current, original = np.asarray(current, dtype=float), np.asarray(original, dtype=float)
    if current.shape != original.shape:
        raise ValueError(f"Cleaned and original images differ in shape: {current.shape} vs {original.shape}.")
    return ~(np.isnan(current) & np.isnan(original)) & ~(current == original)


def fill_pixels(image, repeats=FILL_REPEATS):
    """Pixels holding an exact value that occurs at least ``repeats`` times (a ds9 fill)."""
    values = np.asarray(image, dtype=float)
    finite = np.isfinite(values)
    mask = np.zeros(values.shape, bool)
    if finite.any():
        _, inverse, counts = np.unique(values[finite], return_inverse=True, return_counts=True)
        mask[finite] = counts[inverse] >= repeats
    return mask


def masked_input(folder, stem, mode="auto"):
    """Pixels of ``<stem>.fits`` to use, with hand-edited pixels set to NaN, and a record."""
    from astropy.io import fits

    if mode not in INPUT_MODES:
        raise ValueError(f"inputs must be one of {INPUT_MODES}.")
    current_path, original_path = Path(folder) / f"{stem}.fits", Path(folder) / f"{stem}_original.fits"
    current = np.asarray(fits.getdata(current_path), dtype=float)
    if mode == "original" or (mode == "auto" and original_path.is_file()):
        if not original_path.is_file():
            raise SkipSource(f"{original_path.name} is missing (--inputs original)")
        original = np.asarray(fits.getdata(original_path), dtype=float)
        if mode == "original":
            return original, dict(version="original, unmasked", masked_pixels=0)
        masked = edited_pixels(current, original)
        return np.where(masked, np.nan, original), dict(
            version="original, ds9 edits masked", masked_pixels=int(masked.sum())
        )
    masked = fill_pixels(current)
    return np.where(masked, np.nan, current), dict(
        version="cleaned, ds9 fills masked", masked_pixels=int(masked.sum())
    )


def morphology(source_id, morph_dir, line="PaA"):
    """pysersic inclination (deg), r_e (arcsec) and n for one source, or (None, reason)."""
    path = Path(morph_dir) / f"{line}_{source_id}.csv"
    if not path.is_file():
        return None, f"no morphology fit ({path.name} not in {Path(morph_dir)})"
    with path.open() as handle:
        row = next(csv.DictReader(handle), {})
    if row.get("status") != "ok":
        return None, f"morphology fit in {path.name} has status '{row.get('status')}'"
    try:
        values = dict(
            inclination=float(row["inclination"]),
            r_e_arcsec=float(row["r_e_fit"]),
            n=float(row.get("n_fit") or 1.0),
            band=row.get("morph_band", ""),
            file=str(path),
        )
    except (KeyError, ValueError) as error:
        return None, f"morphology fit in {path.name} lacks a usable value ({error})"
    if not 0 < values["inclination"] < 90 or not values["r_e_arcsec"] > 0 or not 0.2 <= values["n"] <= 8:
        return None, f"morphology fit in {path.name} is outside the usable range ({values})"
    # The folded PA_morph and raw PySersic theta do not encode a cutout-frame axis.
    if row.get("pa_cutout_deg"):
        try:
            angle = float(row["pa_cutout_deg"])
            if np.isfinite(angle):
                values["pa_cutout_deg"] = angle % 180
        except ValueError:
            pass  # Only required if a PA prior is requested without an external angle.
    return values, None


def footprint_radius(r50, shape):
    """Radius (px) holding FOOTPRINT_LIGHT of an exponential disk with half-light radius r50, + 1 px.

    This is the validated mocks' rule (their emission is an exponential disk; the map
    holds the light before the PSF blur). The pysersic n is not used: n > 1 tails would
    stretch the footprint over the whole cutout for little Pa-alpha signal.
    """
    from scipy.special import gammaincinv

    radius = r50 * gammaincinv(2, FOOTPRINT_LIGHT) / gammaincinv(2, 0.5) + 1
    return float(min(radius, (min(shape) - 1) / 2 - 1))


def _box(centre, half, shape):
    """Hard centre limits: ``half`` px either side of ``centre``, kept on the cutout."""
    height, width = shape
    return [
        [float(np.clip(c - half, 0.0, size - 1)), float(np.clip(c + half, 0.0, size - 1))]
        for c, size in zip(centre, (width, height))
    ]


def fit_settings_for(morph, validated, shape):
    """Base fit settings for one source: the validated settings with its own imaging geometry.

    The centre prior here sits on the cutout centre; ``point_fit`` moves it to the
    light centre of the fitted brightness map for the final pass.
    """
    height, width = shape
    centre = [(width - 1) / 2, (height - 1) / 2]  # the cutout places the catalog position here
    r50 = morph["r_e_arcsec"] / GRISM_PIXEL_ARCSEC
    settings = dict(
        validated["fit"],
        inclination_mean=morph["inclination"],
        inclination_sigma=validated["inclination_sigma"],
        support_light_fraction=None,
        support_radius=footprint_radius(r50, shape),
    )
    if settings.get("velocity_prior") is not None:
        settings["prior_radius"] = r50
    if settings.get("pa_sigma") is not None:
        settings["pa_sigma"] = pa_width(settings["pa_sigma"])
        angle = settings.get("pa_mean")
        if angle is None:
            angle = morph.get("pa_cutout_deg")
        if angle is None:
            raise ValueError(
                "Missing imaging axis. Supply pa_cutout_deg in the morphology CSV, --pa-table or --pa-mean."
            )
        settings["pa_mean"] = finite_number(angle, "pa_mean") % 180
    elif settings.get("pa_mean") is not None:
        raise ValueError("An imaging position angle needs --pa-sigma or fit.pa_sigma in degrees.")
    half, prior = validated.get("center_box"), validated.get("center_prior")
    if half is not None:
        settings["center_bounds"] = _box(centre, half, shape)
    if prior is not None:
        settings.update(center_prior_mean=centre, center_prior_sigma=float(prior["sigma"]))
    return settings


def _stage_source(run_dir, source_id, *, data_dir, morph_dir, inputs, validated):
    """Construct staged inputs without modifying any raw files."""
    from astropy.io import fits

    name = f"ID{int(source_id)}"
    source = Path(data_dir) / name
    folder = Path(run_dir) / "sources" / str(int(source_id))
    record = dict(
        source_id=int(source_id),
        data=str(source),
        inputs=inputs,
        ready=False,
        settings_from=validated["source"],
    )
    try:
        if not source.is_dir():
            raise SkipSource(f"no input folder {source}")
        for filename in ("R.fits", "C.fits", "image.fits"):
            if not (source / filename).is_file():
                raise SkipSource(f"missing {source / filename}")
        # Check grism usability before spending time on a new imaging fit.
        arrays = {}
        for pupil in ("R", "C"):
            pixels, info = masked_input(source, pupil, inputs)
            usable = int(np.isfinite(pixels).sum())
            enough = usable >= max(MIN_USABLE_PIXELS, MIN_USABLE_FRACTION * pixels.size)
            sigma = estimate_background_sigma(pixels) if enough else np.nan
            if not (np.isfinite(sigma) and sigma > 0):
                raise SkipSource(
                    f"too few usable {pupil} pixels to estimate the noise ({usable} left after "
                    f"masking {info['masked_pixels']} hand-edited ones)"
                )
            arrays[pupil] = pixels
            record[pupil] = dict(info, usable_pixels=usable, noise_estimate=float(sigma))
            shape = pixels.shape
        csv_path = Path(morph_dir) / f"PaA_{int(source_id)}.csv"
        record["morphology_action"] = "reused" if csv_path.exists() else "missing"
        morph, reason = morphology(source_id, morph_dir)
        if reason:
            raise SkipSource(reason)
        target = folder / "inputs" / name
        target.mkdir(parents=True, exist_ok=True)
        for pupil, pixels in arrays.items():
            fits.writeto(target / f"{pupil}.fits", pixels, overwrite=True)
        shutil.copy2(source / "image.fits", target / "image.fits")  # display only: not on the R/C grid
        shutil.copy2(source / "config_kinematics.yaml", target / "config_kinematics.yaml")
        settings = fit_settings_for(morph, validated, shape)
        record.update(
            morphology=morph,
            R50_px=morph["r_e_arcsec"] / GRISM_PIXEL_ARCSEC,
            shape=list(shape),
            footprint_radius_px=settings["support_radius"],
            fit_settings=settings,
            ready=True,
        )
    except SkipSource as reason:
        record["skip_reason"] = str(reason)
    return record


def _raw_files(config, sid):
    source = config["data"] / f"ID{sid}"
    names = ["R.fits", "C.fits", "image.fits", "config_kinematics.yaml"]
    if config["inputs"] != "current":
        names.extend(f"{p}_original.fits" for p in "RC" if (source / f"{p}_original.fits").exists())
    files = [source / name for name in names] + [config["morphology"] / f"PaA_{sid}.csv"]
    return {file.name: _sha(file) for file in files}


def prepare(config, sid):
    """Stage once, validate on reuse. The raw cutouts and morphology stay read-only."""
    root = config["output"]
    folder = root / "sources" / str(sid)
    folder.parent.mkdir(parents=True, exist_ok=True)
    calibration = root / "calibration"
    validated = {k: config[k] for k in ("fit", "inclination_sigma", "center_box", "center_prior")}
    fit = config["fit"]
    angles = fit.get("pa_mean")
    if isinstance(angles, dict):
        if str(sid) not in angles:
            raise ValueError(f"No imaging PA for ID{sid} in the supplied table.")
        validated["fit"] = dict(fit, pa_mean=angles[str(sid)])
    response = fit.get("instrumental_response", "gaussian")
    scales = fit.get("response_scales", [1.0, 1.0])
    validate_response(response, fit.get("psf_sigma_pixels", 0.0), scales)
    validated["source"] = "v6" if response == "gaussian" else response
    if not folder.exists():
        if config.get("prepared_only"):
            raise FileNotFoundError(f"No prepared inputs for ID{sid} under {root}")
        raw = _raw_files(config, sid)
        os.environ["GRISM_CAL_DIR"] = str(config["calibration"])
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            prep = _stage_source(
                tmp,
                sid,
                data_dir=config["data"],
                morph_dir=config["morphology"],
                validated=validated,
                inputs=config["inputs"],
            )
            if not prep["ready"]:
                raise ValueError(prep["skip_reason"])
            staged = Path(tmp) / "sources" / str(sid)
            hashes = {str(p.relative_to(staged)): _sha(p) for p in staged.glob("inputs/ID*/*")}
            if response == "empirical":
                import yaml

                source_config = staged / "inputs" / f"ID{sid}" / "config_kinematics.yaml"
                prep["response"] = empirical_response(yaml.safe_load(source_config.read_text()), scales)
            for filename, digest in _calibration_hashes(staged / "inputs", sid, response).items():
                relative = Path(filename).relative_to(config["calibration"])
                target = calibration / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    temporary = Path(tmp) / target.name
                    shutil.copyfile(filename, temporary)
                    temporary.replace(target)
                if _sha(target) != digest:
                    raise ValueError(f"Conflicting calibration file {relative}")
                hashes[str(Path("../../calibration") / relative)] = digest
            prep["data"] = f"inputs/ID{sid}"
            prep["morphology"]["file"] = Path(prep["morphology"]["file"]).name
            prep.update(input_hashes=hashes, raw_hashes=raw, settings=validated)
            _json(staged / "prep.json", prep)
            staged.rename(folder)
    prep = json.loads((folder / "prep.json").read_text())
    if prep.get("settings") != validated or prep["inputs"] != config["inputs"] or prep["source_id"] != sid:
        raise ValueError("Different input or fit configuration. Choose a fresh output directory.")
    if (
        not config.get("prepared_only")
        and (config["data"] / f"ID{sid}").exists()
        and config["morphology"].exists()
    ):
        if _raw_files(config, sid) != prep["raw_hashes"]:
            raise ValueError("Raw inputs changed. Choose a fresh output directory.")
    for name, digest in prep["input_hashes"].items():
        if _sha(folder / name) != digest:
            raise ValueError(f"Staged input changed: {name}")
        if name.startswith("../../calibration/") and config["calibration"].is_dir():
            if _sha(config["calibration"] / Path(*Path(name).parts[-2:])) != digest:
                raise ValueError(f"Calibration changed: {name}")
    os.environ["GRISM_CAL_DIR"] = str(calibration)
    return folder, prep
