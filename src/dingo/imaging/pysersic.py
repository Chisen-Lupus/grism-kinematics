"""F150W morphology preparation, PySersic fitting, and inputs for DINGO.

The notebook calls these functions; importing this module does not initialize JAX.
The Sérsic fit describes the continuum image, not DINGO's emission-line map.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from dingo.config import DATA_DIR
from dingo.config import WORKSPACE as REPO

from .source_config import ensure_source_config

DEFAULT_DATA_DIR = DATA_DIR
EDR_DIR = Path(os.getenv("SAPPHIRES_EDR_DIR", REPO / "data")).expanduser()
DEFAULT_SCIENCE_PATH = EDR_DIR / "sapphires_edr_nircam_sci/4750_F150W_v05_sci.fits"
DEFAULT_ERROR_PATH = EDR_DIR / "sapphires_edr_nircam_err/4750_F150W_v05_err.fits"
DEFAULT_PSF_PATH = Path(os.getenv("SAPPHIRES_PSF_PATH", EDR_DIR / "SAP-EDR-PSF.tar.gz")).expanduser()
DEFAULT_PSF_MEMBER = "SAP-EDR-PSF/4750_f150w_ePSF.fits"
DEFAULT_MORPH_DIR = Path.cwd() / "morphology"
DEFAULT_SAVE_DIR = Path.cwd() / "results" / "imaging"
DEFAULT_PYSERSIC_PYTHON = sys.executable
POSTERIOR_PARAMETERS = ("xc", "yc", "r_eff", "n", "ellip", "theta")


def ensure_morphology(
    source_id,
    *,
    data_dir=DEFAULT_DATA_DIR,
    morph_dir=DEFAULT_MORPH_DIR,
    output_root=DEFAULT_SAVE_DIR,
    python_executable=None,
):
    """Return the saved CSV, fitting missing F150W morphology in a subprocess.

    Existing records are preserved, including failed/invalid records: the caller
    decides whether their measurements can be used. Missing fits use the notebook's
    101-pixel, single-Sérsic plus flat-sky Laplace setup. JAX stays out of the DINGO
    process, and a shared lock serializes automatic morphology jobs.

    Set ``DINGO_PYSERSIC_PYTHON`` (or ``python_executable``) to choose an environment
    containing PySersic. CUDA visibility is inherited from the invoking command.
    """
    numeric_id = float(source_id)
    if (
        isinstance(source_id, (bool, np.bool_))
        or not np.isfinite(numeric_id)
        or numeric_id < 0
        or numeric_id != int(numeric_id)
    ):
        raise ValueError("source_id must be a nonnegative integer")
    source_id = int(numeric_id)
    morph_dir = Path(morph_dir).expanduser().resolve()
    csv_path = morph_dir / f"PaA_{source_id}.csv"
    if csv_path.exists():
        return csv_path

    requested = python_executable or os.environ.get("DINGO_PYSERSIC_PYTHON") or DEFAULT_PYSERSIC_PYTHON
    executable = shutil.which(str(Path(requested).expanduser()))
    if executable is None:
        raise FileNotFoundError(
            f"PySersic Python interpreter not found: {requested}. Set DINGO_PYSERSIC_PYTHON "
            "to an environment containing PySersic."
        )
    command = [
        executable,
        "-u",
        "-m",
        "dingo.imaging.pysersic",
        "--source",
        str(source_id),
        "--data-dir",
        str(Path(data_dir).expanduser().resolve()),
        "--morph-dir",
        str(morph_dir),
        "--output-root",
        str(Path(output_root).expanduser().resolve()),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("MPLBACKEND", "Agg")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")

    import fcntl

    morph_dir.mkdir(parents=True, exist_ok=True)
    with (morph_dir / ".pysersic.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if csv_path.exists():
            return csv_path
        print(f"ID{source_id}: no saved morphology; running notebook-style F150W PySersic fit.", flush=True)
        try:
            # Inherit the lock so a surviving child retains it if its parent dies.
            subprocess.run(command, cwd=REPO, env=env, check=True, pass_fds=(lock.fileno(),))
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"ID{source_id}: automatic PySersic fit exited with code {error.returncode}; "
                "see the PySersic output above. No usable morphology was supplied."
            ) from error
        if not csv_path.is_file():
            raise RuntimeError(f"ID{source_id}: PySersic finished without creating {csv_path}")
    return csv_path


def _image_hdu(hdus, preferred):
    if preferred in hdus and hdus[preferred].data is not None:
        return hdus[preferred]
    for hdu in hdus:
        if hdu.data is not None and hdu.data.ndim == 2:
            return hdu
    raise ValueError(f"No two-dimensional {preferred} image in FITS file")


def _load_psf(path, member=DEFAULT_PSF_MEMBER):
    """Use the original notebook's centered 2x ePSF sampling, without extracting a tar."""
    path = Path(path).expanduser()
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"PSF archive member is not a file: {member}")
            with stream, fits.open(io.BytesIO(stream.read()), memmap=False) as hdus:
                epsf = np.array(_image_hdu(hdus, "SCI").data, dtype=float, copy=True)
    else:
        with fits.open(path, memmap=True) as hdus:
            epsf = np.array(_image_hdu(hdus, "SCI").data, dtype=float, copy=True)
    if not np.isfinite(epsf).all():
        raise ValueError("PSF contains nonfinite pixels")
    psf = np.clip(epsf[1::2, 1::2], 0, None)
    total = psf.sum()
    if psf.size == 0 or not np.isfinite(total) or total <= 0:
        raise ValueError("PSF must have positive finite flux after 2x sampling")
    return psf / total


def prepare_source(
    source_id,
    *,
    data_dir=DEFAULT_DATA_DIR,
    science_path=DEFAULT_SCIENCE_PATH,
    error_path=DEFAULT_ERROR_PATH,
    psf_path=DEFAULT_PSF_PATH,
    cutout_size=101,
    cat_dir=None,
    module_R=None,
    module_C=None,
    psf_member=DEFAULT_PSF_MEMBER,
):
    """Create a missing kinematics YAML and extract aligned F150W fitting inputs.

    SCI supplies the WCS for both mosaics: the released ERR WCS is unreliable.
    Invalid science/error pixels are marked True in ``mask``. Existing input
    FITS, YAML, and morphology results are preserved.
    """
    if isinstance(cutout_size, bool) or int(cutout_size) != cutout_size or cutout_size < 5:
        raise ValueError("cutout_size must be an integer of at least 5 pixels")
    config_path = Path(
        ensure_source_config(
            source_id, data_dir=data_dir, cat_dir=cat_dir, module_R=module_R, module_C=module_C
        )
    )
    source_id = int(source_id)
    config = yaml.safe_load(config_path.read_text())
    summary = config["summary"]
    position = SkyCoord(float(summary["ra"]), float(summary["dec"]), unit="deg")
    science_path, error_path, psf_path = (
        Path(p).expanduser().resolve() for p in (science_path, error_path, psf_path)
    )
    with fits.open(science_path, memmap=True) as hdus:
        science = _image_hdu(hdus, "SCI")
        science_shape = science.data.shape
        wcs = WCS(science.header).celestial
        cutout = Cutout2D(science.data, position, int(cutout_size), wcs=wcs, mode="strict")
        image = np.array(cutout.data, dtype=float, copy=True)
    with fits.open(error_path, memmap=True) as hdus:
        error = _image_hdu(hdus, "ERR")
        if error.data.shape != science_shape:
            raise ValueError(f"ERR shape {error.data.shape} differs from SCI shape {science_shape}")
        rms = np.array(error.data[cutout.slices_original], dtype=float, copy=True)
    scales = np.asarray(proj_plane_pixel_scales(wcs), dtype=float) * 3600
    if not (np.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError("SCI WCS has no usable angular pixel scale")
    if not np.isclose(scales[0], scales[1], rtol=1e-3):
        raise ValueError("PySersic radius conversion requires square imaging pixels")
    mask = ~np.isfinite(image) | ~np.isfinite(rms) | (rms <= 0)
    if np.count_nonzero(~mask) < 25:
        raise ValueError("Too few valid science/error pixels for a morphology fit")
    return dict(
        source_id=source_id,
        image=image,
        rms=rms,
        mask=mask,
        psf=_load_psf(psf_path, psf_member),
        pixel_scale=float(scales.mean()),
        pixel_scale_arcsec=float(scales.mean()),
        wcs=cutout.wcs,
        cutout_origin=list(map(int, cutout.origin_original)),
        config_path=config_path,
        science_path=science_path,
        error_path=error_path,
        psf_path=psf_path,
        psf_member=psf_member,
        band="F150W",
        ra=float(summary["ra"]),
        dec=float(summary["dec"]),
        z=float(summary["z"]),
    )


def fit_source(prepared, *, method="laplace", seed=0, num_warmup=1000, num_samples=1000, num_chains=4):
    """Fit one Sérsic component and flat sky using the current JAX device.

    ``laplace`` retains the original notebook's approximate posterior. Set
    ``method='nuts'`` for PySersic's NUTS sampler. This function does not hide GPUs.
    """
    if method not in ("laplace", "svi-mvn", "svi-flow", "nuts"):
        raise ValueError("method must be laplace, svi-mvn, svi-flow, or nuts")
    for name, value in (("num_samples", num_samples), ("num_warmup", num_warmup), ("num_chains", num_chains)):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    import jax
    from pysersic import FitSingle
    from pysersic.priors import autoprior

    mask = np.asarray(prepared["mask"], dtype=bool)
    # Masked entries must still be finite for JAX's model/gradient evaluations.
    image = np.where(mask, 0.0, prepared["image"])
    rms = np.where(mask, 1.0, prepared["rms"])
    prior = autoprior(image=image, mask=mask, profile_type="sersic", sky_type="flat")
    fitter = FitSingle(data=image, rms=rms, psf=prepared["psf"], mask=mask, prior=prior)
    print("PySersic devices:", jax.devices())
    key = jax.random.PRNGKey(seed)
    if method == "nuts":
        result = fitter.sample(
            rkey=key, num_warmup=int(num_warmup), num_samples=int(num_samples), num_chains=int(num_chains)
        )
    else:
        result = fitter.estimate_posterior(rkey=key, method=method, num_sample=int(num_samples))
    result.dingo_settings = dict(
        method=method,
        seed=int(seed),
        num_samples=int(num_samples),
        num_warmup=int(num_warmup),
        num_chains=int(num_chains),
    )
    return result


def _posterior(result):
    posterior = result.idata.posterior
    arrays = {key: np.asarray(posterior[key].values, dtype=float).ravel() for key in POSTERIOR_PARAMETERS}
    sizes = {value.size for value in arrays.values()}
    if len(sizes) != 1 or not next(iter(sizes)) or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Morphology posterior must contain matching, nonempty finite draws")
    if (
        np.any(arrays["r_eff"] <= 0)
        or np.any(arrays["n"] <= 0)
        or np.any((arrays["ellip"] < 0) | (arrays["ellip"] >= 1))
    ):
        raise ValueError("Morphology posterior has invalid radius, Sérsic index, or ellipticity")
    for key in ("flux", "sky_back"):
        if key in posterior:
            values = np.asarray(posterior[key].values, dtype=float).ravel()
            if values.size == arrays["n"].size and np.isfinite(values).all():
                arrays[key] = values
    return arrays


def _inclination(q, q0):
    if not np.isfinite(q0) or not 0 <= q0 < 1:
        raise ValueError("q0 must lie in [0, 1)")
    return np.degrees(np.arccos(np.sqrt(np.clip((q * q - q0 * q0) / (1 - q0 * q0), 0, 1))))


def summarize_result(prepared, result, *, q0=0.2):
    """Median and central 68% intervals; radius is the continuum semi-major R_e."""
    arrays = _posterior(result)
    q = 1 - arrays["ellip"]
    values = dict(
        inclination=_inclination(q, q0),
        r_e_arcsec=arrays["r_eff"] * prepared["pixel_scale"],
        r_e_pixels=arrays["r_eff"],
        axis_ratio=q,
        n=arrays["n"],
    )
    summary = {}
    for name, samples in values.items():
        lo, med, hi = np.percentile(samples, [16, 50, 84])
        summary[name] = dict(median=float(med), low68=float(lo), high68=float(hi))
    return summary


def show_input(prepared):
    """Display the image, its uncertainty, and the PSF supplied to PySersic."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    mask = prepared["mask"]
    for ax, data, title in zip(
        axes,
        (np.ma.array(prepared["image"], mask=mask), np.ma.array(prepared["rms"], mask=mask), prepared["psf"]),
        ("F150W", "RMS", "PSF"),
    ):
        im = ax.imshow(data, origin="lower", cmap="magma")
        ax.set_title(title)
        figure.colorbar(im, ax=ax, shrink=0.8)
    figure.suptitle(f"ID{prepared['source_id']}")
    return figure


def show_fit(prepared, result):
    """Observed image, posterior median model image, and noise-scaled residual."""
    import matplotlib.pyplot as plt

    if not hasattr(result, "models"):
        raise ValueError("PySersic result has no model images; fit with return_model=True")
    models = np.asarray(result.models)
    shape = prepared["image"].shape
    if models.shape[-2:] != shape:
        raise ValueError("PySersic model image shape does not match prepared image")
    model = np.median(models.reshape((-1,) + shape), axis=0)
    mask = prepared["mask"]
    image = np.ma.array(prepared["image"], mask=mask)
    residual = (image - model) / np.ma.array(prepared["rms"], mask=mask)
    low, high = np.percentile(image.compressed(), [1, 99.5])
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, data, title, cmap, limits in zip(
        axes,
        (image, model, residual),
        ("Observed", "Posterior median model", "(Observed − model) / RMS"),
        ("magma", "magma", "RdBu_r"),
        ((low, high), (low, high), (-5.0, 5.0)),
    ):
        im = ax.imshow(data, origin="lower", cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_title(title)
        figure.colorbar(im, ax=ax, shrink=0.8)
    figure.suptitle(f"ID{prepared['source_id']} F150W")
    return figure


def _backup(path):
    if path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = path.with_name(f"{path.name}.{stamp}.bak")
        shutil.copy2(path, backup)
        return backup
    return None


def save_result(
    prepared,
    result,
    *,
    morph_dir=DEFAULT_MORPH_DIR,
    output_root=DEFAULT_SAVE_DIR,
    q0=0.2,
    method="laplace",
    seed=0,
):
    """Save draws and the morphology CSV used by ``dingo.data``.

    Existing changed morphology files and fit products are backed up. The
    kinematics YAML is never rewritten here. Its inclination prior is supplied
    by this CSV when DINGO runs.
    """
    arrays = _posterior(result)
    summary = summarize_result(prepared, result, q0=q0)
    inc, radius, n = (summary[k]["median"] for k in ("inclination", "r_e_arcsec", "n"))
    if not (0 < inc < 90 and radius > 0 and 0.2 <= n <= 8):
        raise ValueError("Fit cannot supply the usable inclination, radius, and n required by DINGO")
    settings = dict(getattr(result, "dingo_settings", dict(method=method, seed=int(seed))))
    method = settings["method"]
    if method not in ("laplace", "svi-mvn", "svi-flow", "nuts"):
        raise ValueError("Unrecognized saved PySersic method")
    source_id = int(prepared["source_id"])
    output = Path(output_root) / str(source_id) / "morph_fits" / f"pysersic_{method}_F150W"
    output.mkdir(parents=True, exist_ok=True)
    fit_path, metadata_path = output / "fit.npz", output / "morphology.json"
    csv_path = Path(morph_dir) / f"PaA_{source_id}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(
        line="PaA",
        ID=source_id,
        requested_band="F150W",
        status="ok",
        morph_band="F150W",
        box_px=int(prepared["image"].shape[0]),
        inclination=inc,
        r_e_fit=radius,
        n_fit=n,
        ellip_fit=float(np.median(arrays["ellip"])),
        xc_fit=float(np.median(arrays["xc"])),
        yc_fit=float(np.median(arrays["yc"])),
        q0=float(q0),
        pixel_scale_arcsec=prepared["pixel_scale"],
        method=method,
        seed=settings["seed"],
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
    csv_text = stream.getvalue()
    backup = _backup(csv_path) if csv_path.exists() and csv_path.read_text() != csv_text else None
    metadata = dict(
        source_id=source_id,
        config_path=str(prepared["config_path"]),
        band="F150W",
        method=settings,
        q0=float(q0),
        summary=summary,
        radius_definition="Continuum semi-major half-light radius, r_eff from PySersic",
        theta_convention="Unmodified PySersic radians in saved draws; not a sky PA or kinematic PA",
        pixel_scale_arcsec=float(prepared["pixel_scale"]),
        cutout_origin=prepared["cutout_origin"],
        masked_pixels=int(np.count_nonzero(prepared["mask"])),
        inputs={key: str(prepared[key]) for key in ("science_path", "error_path", "psf_path")},
        psf_member=prepared["psf_member"],
        psf_sampling="Original 2x ePSF sampled with [1::2, 1::2]",
        morphology_csv=str(csv_path),
    )
    _backup(fit_path)
    _backup(metadata_path)
    with fit_path.with_suffix(".npz.partial").open("wb") as handle:
        np.savez_compressed(
            handle,
            image=prepared["image"],
            rms=prepared["rms"],
            mask=prepared["mask"],
            psf=prepared["psf"],
            pixel_scale=prepared["pixel_scale"],
            inclination=_inclination(1 - arrays["ellip"], q0),
            **arrays,
        )
    fit_path.with_suffix(".npz.partial").replace(fit_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temporary = csv_path.with_suffix(".csv.partial")
    temporary.write_text(csv_text)
    temporary.replace(csv_path)
    return dict(
        config=Path(prepared["config_path"]),
        morphology=csv_path,
        fit=fit_path,
        metadata=metadata_path,
        morphology_backup=backup,
    )


def main(argv=None):
    """Subprocess entry point; use ensure_morphology for serialized cache handling."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Fit missing F150W morphology using the PySersic notebook defaults."
    )
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--morph-dir", type=Path, default=DEFAULT_MORPH_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_SAVE_DIR)
    args = parser.parse_args(argv)
    csv_path = args.morph_dir / f"PaA_{args.source}.csv"
    if csv_path.exists():
        print(f"Using saved morphology: {csv_path}", flush=True)
        return
    prepared = prepare_source(args.source, data_dir=args.data_dir, cutout_size=101)
    result = fit_source(prepared, method="laplace", seed=0, num_warmup=1000, num_samples=1000, num_chains=4)
    # A notebook may have published a result while the subprocess was fitting.
    if csv_path.exists():
        print(f"Morphology was published during fitting; keeping {csv_path}", flush=True)
        return
    saved = save_result(
        prepared,
        result,
        morph_dir=args.morph_dir,
        output_root=args.output_root,
        q0=0.2,
        method="laplace",
        seed=0,
    )
    print(f"Saved morphology: {saved['morphology']}", flush=True)


if __name__ == "__main__":
    main()
