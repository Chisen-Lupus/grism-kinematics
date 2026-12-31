"""Create a source's DINGO YAML from its own cutouts and EDR catalogue entry.

This prepares inputs only; it never fits a galaxy. Existing configurations are
checked and reused without rewriting their hand-set fitting settings.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

from ..config import DATA_DIR as DEFAULT_DATA_DIR
from . import catalogs


def _finite(value, label):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite.") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite.")
    return value


def _read_cutouts(source, source_id):
    headers, shapes = {}, {}
    for pupil in ("R", "C"):
        path = source / f"{pupil}.fits"
        with fits.open(path, memmap=True) as hdul:
            header = hdul[0].header.copy()
            shape = hdul[0].shape
        if shape is None or len(shape) != 2 or shape[0] != shape[1] or shape[0] < 3 or shape[0] % 2 != 1:
            raise ValueError(f"{path}: R/C cutouts must be square, odd-sized, two-dimensional images.")
        if "ID" in header and _finite(header["ID"], f"{path} ID") != source_id:
            raise ValueError(f"{path}: header ID disagrees with requested ID{source_id}.")
        radius = (shape[0] - 1) // 2
        if "R_FIT" in header and _finite(header["R_FIT"], f"{path} R_FIT") != radius:
            raise ValueError(f"{path}: header R_FIT disagrees with the cutout size.")
        headers[pupil], shapes[pupil] = header, shape
    if shapes["R"] != shapes["C"]:
        raise ValueError("R and C cutouts must have the same shape.")
    return headers, shapes["R"]


def _existing_config(path, source_id, shape):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("summary"), dict):
        raise ValueError(f"{path}: missing source summary.")
    summary = config["summary"]
    if summary.get("name") != f"ID{source_id}":
        raise ValueError(f"{path}: source ID disagrees with requested ID{source_id}.")
    radius = _finite(summary.get("r_fit", (shape[0] - 1) // 2), "summary.r_fit")
    if 2 * radius + 1 != shape[0]:
        raise ValueError(f"{path}: summary.r_fit disagrees with the cutout size.")
    for pupil in ("R", "C"):
        image = config.get("image", {}).get(pupil, {})
        if image.get("module") not in ("A", "B"):
            raise ValueError(f"{path}: image.{pupil}.module must be A or B.")
        if "cutout" in image:
            cutout = np.asarray(image["cutout"], dtype=float)
            if (
                cutout.shape != (4,)
                or not np.isfinite(cutout).all()
                or tuple(cutout[2:]) != (shape[1], shape[0])
            ):
                raise ValueError(
                    f"{path}: image.{pupil}.cutout must contain x, y, width, height matching the images."
                )
    return path


def _module(source_id, pupil, header, override, filter, cat_dir):
    if override is not None:
        value = str(override).strip().upper()
        if value not in ("A", "B"):
            raise ValueError(f"module_{pupil} must be A or B.")
        return value
    recorded = header.get("MODULE")
    if recorded is not None:
        recorded = str(recorded).strip().upper()
        if recorded not in ("A", "B"):
            raise ValueError(
                f"ID{source_id} {pupil}: ambiguous FITS MODULE={recorded!r}; supply module_{pupil} explicitly."
            )
    found = catalogs.lookup_module(source_id, grism=pupil, filter=filter, cat_dir=cat_dir)
    if recorded is not None and found is not None and recorded != found:
        raise ValueError(
            f"ID{source_id} {pupil}: FITS module {recorded} disagrees with catalogue spectra module {found}; "
            f"resolve the mismatch or supply module_{pupil} explicitly."
        )
    value = recorded or found
    if value not in ("A", "B"):
        raise ValueError(
            f"Cannot determine NIRCam module for ID{source_id} {pupil}; "
            f"supply module_{pupil}='A' or 'B' from the observation metadata."
        )
    return value


def ensure_source_config(
    source_id,
    data_dir=DEFAULT_DATA_DIR,
    *,
    cat_dir=None,
    filter="F444W",
    lambda_rest=1.875,
    module_R=None,
    module_C=None,
    overwrite=False,
):
    """Return ``data_dir/ID<source_id>/config_kinematics.yaml``, creating if absent.

    New configs use the source's catalogue position and spectroscopic redshift.
    R/C FITS headers supply their modules when available, checked against the
    catalogue spectra. Explicit ``module_R``/``module_C`` override that lookup
    when independently known. Wavelengths are in microns; cutout coordinates
    and ``r_fit`` are in native grism pixels.

    Existing YAML is preserved byte-for-byte unless ``overwrite=True``; its ID,
    modules and cutout dimensions are checked, without replacing custom
    redshifts, starts or priors. For newly generated EDR configs, origins follow
    DINGO's wavelength-dependent ``r_fit`` convention. No detector origin is
    invented from the separate direct-image grid.
    """
    numeric_id = _finite(source_id, "source_id")
    if numeric_id < 0 or numeric_id != int(numeric_id):
        raise ValueError("source_id must be a nonnegative integer.")
    source_id = int(numeric_id)
    source = Path(data_dir).expanduser().resolve() / f"ID{source_id}"
    headers, shape = _read_cutouts(source, source_id)
    path = source / "config_kinematics.yaml"
    if path.exists() and not overwrite:
        return _existing_config(path, source_id, shape)

    lambda_rest = _finite(lambda_rest, "lambda_rest")
    if lambda_rest <= 0:
        raise ValueError("lambda_rest must be positive, in microns.")
    if filter not in ("F322W2", "F444W"):
        raise ValueError("filter must be F322W2 or F444W.")
    record = catalogs.lookup_source(source_id, cat_dir=cat_dir)
    ra = _finite(record["ra"], "catalogue RA")
    dec = _finite(record["dec"], "catalogue Dec")
    redshift = _finite(record["zspec"], "catalogue redshift")
    if not 0 <= ra < 360 or not -90 <= dec <= 90 or redshift <= -1:
        raise ValueError("Catalogue RA, Dec or redshift is outside its valid range.")
    for pupil, header in headers.items():
        if "ZSPEC" in header and abs(_finite(header["ZSPEC"], f"{pupil} ZSPEC") - redshift) > 1e-4:
            raise ValueError(f"ID{source_id} {pupil}: FITS ZSPEC disagrees with the catalogue redshift.")
        if "LINEWAVE" in header and not np.isclose(
            _finite(header["LINEWAVE"], f"{pupil} LINEWAVE"), lambda_rest * (1 + redshift), rtol=0, atol=2e-4
        ):
            raise ValueError(
                f"ID{source_id} {pupil}: FITS LINEWAVE disagrees with the requested line and catalogue redshift."
            )
    modules = {
        p: _module(source_id, p, headers[p], override, filter, cat_dir)
        for p, override in (("R", module_R), ("C", module_C))
    }
    radius = (shape[0] - 1) // 2
    # Publish only a complete, checked config. link() preserves an existing
    # file if another notebook creates it concurrently.
    with tempfile.TemporaryDirectory(prefix=".source-config-", dir=source) as temporary:
        generated = Path(temporary) / path.name
        config = dict(
            summary=dict(
                name=source.name,
                ra=ra,
                dec=dec,
                z=redshift,
                lambda_rest=lambda_rest,
                filter=filter,
                mode="kinematics",
                r_fit=radius,
            ),
            image={
                p: dict(module=modules[p], path=[f"{source.name}/{p}.fits", 0], dx=0.0, dy=0.0)
                for p in ("R", "C")
            },
            velocity=dict(x0_v=radius, y0_v=radius),
        )
        generated.write_text(yaml.safe_dump(config, sort_keys=False))
        _existing_config(generated, source_id, shape)
        if overwrite:
            os.replace(generated, path)
        else:
            try:
                os.link(generated, path)
            except FileExistsError:
                _existing_config(path, source_id, shape)
    return path
