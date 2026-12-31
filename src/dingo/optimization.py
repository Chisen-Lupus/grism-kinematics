"""Multistart fits of a free emission map or single Sérsic component to selected grism pixels."""

import json
import os
import platform
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import torch

from . import grism
from .config import _json, _plain, _sha
from .data import _box
from .likelihood import fit
from .model import SourceModel

FIT_MODULES = (
    "optimization.py",
    "model.py",
    "data.py",
    "config.py",
    "likelihood.py",
    "kinematics.py",
    "grism.py",
    "nnls.py",
)


SCHEMA = "dingo-free-center-profile-v1"
DEFAULT_STARTS = [
    dict(
        start_velocity=75.0,
        start_turnover=3.0,
        start_pa=20.0,
        start_center=[38.0, 42.0],
        start_inclination=55.0,
        start_offset=[0.2, -0.2],
    ),
    dict(
        start_velocity=350.0,
        start_turnover=8.0,
        start_pa=140.0,
        start_center=[40.0, 40.0],
        start_inclination=65.0,
        start_offset=[-0.2, 0.2],
    ),
    dict(
        start_velocity=800.0,
        start_turnover=15.0,
        start_pa=260.0,
        start_center=[42.0, 38.0],
        start_inclination=70.0,
        start_offset=[0.5, -0.5],
    ),
]


def _save_fit(directory, result, names):
    arrays = {
        key: np.asarray(result[key])
        for key in ("theta", "start_theta", "emission", "predicted_R", "predicted_C")
    }
    arrays["param_names"] = np.asarray(names, dtype=str)
    temporary = directory / "fit.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(directory / "fit.npz")
    summary = {k: v for k, v in result.items() if k not in arrays}
    summary["parameters"] = dict(zip(names, result["theta"]))
    summary["fit_sha256"] = _sha(directory / "fit.npz")
    _json(directory / "fit.json", summary)
    return _plain(summary)


def resolved_settings(record, directory):
    """Return runtime paths without changing the saved identity or its hash."""
    settings = record["identity"]["settings"]
    if record.get("portable"):
        return dict(settings, data_dir=str((Path(directory) / settings["data_dir"]).resolve()))
    return settings


def input_identity(model, portable):
    if not portable:
        return model.input_records
    return {name: {"sha256": item["sha256"]} for name, item in model.input_records.items()}


def calibration_identity(hashes, portable):
    if not portable:
        return hashes
    # Calibration filenames are unique within their table family.
    return {str(Path(*Path(path).parts[-2:])): value for path, value in hashes.items()}


def model_identity(model, portable):
    configuration = dict(model.configuration["direct_model"])
    if portable:
        configuration.pop("calibration_directory", None)
    return _plain(configuration)


def run_profile_recovery(
    source_id,
    *,
    data_dir,
    output_dir,
    starts=None,
    noise_sigma=0.02,
    inclination_mean=60.0,
    inclination_sigma=5.0,
    use_inclination_prior=True,
    center_bounds=((10.0, 70.0), (10.0, 70.0)),
    max_velocity=2000.0,
    max_evaluations=400,
    dtype="float64",
    map_tolerance=1e-9,
    map_max_iterations=200,
    map_max_linear_iterations=2000,
    progress=False,
    psf_sigma_pixels=0.0,
    instrumental_response="gaussian",
    response_scales=(1.0, 1.0),
    support_radius=None,
    r_offset_limit=None,
    fast_nnls=False,
    subpixel=1,
    support_light_fraction=None,
    map_treatment="profile",
    center_prior_mean=None,
    center_prior_sigma=None,
    map_spacing=None,
    velocity_prior=None,
    prior_radius=None,
    portable=False,
    emission="free",
    grisms="RC",
    pa_mean=None,
    pa_sigma=None,
):
    """Fit paths plus explicit settings, without accepting or loading truth.

    An interrupted start is rerun from its declared initial point; completed
    attempts are reused only with identical inputs, settings and code. A finite
    best point is retained even if its outer optimizer has not converged.
    ``psf_sigma_pixels``, ``support_radius``, ``support_light_fraction``,
    ``subpixel`` and ``r_offset_limit`` are passed to SourceModel; ``fast_nnls``
    selects the certified sparse map solver. The center prior settings
    add a Gaussian prior on the free center; ``map_spacing`` fits the map on a
    coarser node grid; ``velocity_prior``/``prior_radius`` replace the flat
    (V_inf, R_t) prior (see ``SourceModel``). Each is recorded only when it
    differs from the historical fit.
    """

    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if map_treatment != "profile":
        raise ValueError("Only nonnegative profile fits are supported.")
    if emission == "sersic":
        map_spacing = None
        fast_nnls = False
    start_list = deepcopy(DEFAULT_STARTS if starts is None else starts)
    if not start_list or any("start_center" not in s for s in start_list):
        raise ValueError("Supply at least one explicit free-center start.")
    data_dir = Path(data_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if destination == data_dir or data_dir in destination.parents or destination in data_dir.parents:
        raise ValueError("Keep recovery outputs separate from the input directory.")
    model = SourceModel(
        source_id,
        data_dir=data_dir,
        center=start_list[0]["start_center"],
        free_center=True,
        center_bounds=center_bounds,
        inclination_mean=inclination_mean,
        inclination_sigma=inclination_sigma,
        use_inclination_prior=use_inclination_prior,
        noise_sigma=noise_sigma,
        max_velocity=max_velocity,
        device="cpu",
        dtype=getattr(torch, dtype),
        psf_sigma_pixels=psf_sigma_pixels,
        instrumental_response=instrumental_response,
        response_scales=response_scales,
        support_radius=support_radius,
        r_offset_limit=10.0 if r_offset_limit is None else r_offset_limit,
        subpixel=subpixel,
        support_light_fraction=support_light_fraction,
        center_prior_mean=center_prior_mean,
        center_prior_sigma=center_prior_sigma,
        pa_mean=pa_mean,
        pa_sigma=pa_sigma,
        map_spacing=map_spacing,
        velocity_prior=velocity_prior,
        prior_radius=prior_radius,
        **({"emission": emission, "grisms": grisms} if emission != "free" or grisms != "RC" else {}),
    )
    code_files = [Path(__file__).with_name(name) for name in FIT_MODULES]
    stored_data = os.path.relpath(data_dir, destination) if portable else str(data_dir)
    settings = _plain(
        dict(
            source_id=int(source_id),
            data_dir=stored_data,
            starts=start_list,
            noise_sigma=noise_sigma,
            inclination_mean=inclination_mean,
            inclination_sigma=inclination_sigma,
            use_inclination_prior=use_inclination_prior,
            center_bounds=center_bounds,
            max_velocity=max_velocity,
            max_evaluations=max_evaluations,
            dtype=dtype,
            map_tolerance=map_tolerance,
            map_max_iterations=map_max_iterations,
            map_max_linear_iterations=map_max_linear_iterations,
        )
    )
    if emission != "free" or grisms != "RC":
        settings.update(emission=emission, grisms=grisms)
    if instrumental_response != "gaussian":
        settings.update(instrumental_response=instrumental_response, response_scales=list(response_scales))
    if psf_sigma_pixels:
        settings["psf_sigma_pixels"] = float(psf_sigma_pixels)
    if support_radius is not None:
        settings["support_radius"] = float(support_radius)
    if r_offset_limit is not None:
        settings["r_offset_limit"] = float(r_offset_limit)
    if fast_nnls:
        settings["fast_nnls"] = True
    if int(subpixel) != 1:
        settings["subpixel"] = int(subpixel)
    if support_light_fraction is not None:
        settings["support_light_fraction"] = float(support_light_fraction)
    if center_prior_sigma is not None:
        settings["center_prior_mean"] = [float(v) for v in center_prior_mean]
        settings["center_prior_sigma"] = float(center_prior_sigma)
    if pa_sigma is not None:
        settings.update(pa_mean=model.pa_mean, pa_sigma=model.pa_sigma)
    if map_spacing is not None:
        settings["map_spacing"] = float(map_spacing)
    if velocity_prior is not None:
        settings["velocity_prior"] = str(velocity_prior)
        if prior_radius is not None:
            settings["prior_radius"] = float(prior_radius)
    identity = dict(
        settings=settings,
        inputs=input_identity(model, portable),
        code_sha256={p.name: _sha(p) for p in code_files},
        calibration_sha256=calibration_identity(
            grism._calibration_hashes(data_dir, source_id, instrumental_response), portable
        ),
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            torch=torch.__version__,
            cpu_threads=torch.get_num_threads(),
        ),
    )
    path = destination / "profile_recovery.json"
    if path.exists():
        record = json.loads(path.read_text())
        if (
            record.get("schema") != SCHEMA
            or record.get("identity") != identity
            or bool(record.get("portable")) != portable
        ):
            raise ValueError(
                "Existing profile run has different settings, code or inputs; use a new directory."
            )
        for attempt in record["attempts"]:
            if attempt.get("fit_sha256"):
                if _sha(destination / f"start_{attempt['index']}" / "fit.npz") != attempt["fit_sha256"]:
                    raise ValueError("A saved fit artifact changed.")
        if portable and record["status"] == "finished":
            # Do not update elapsed time or invalidate dependent sampler checkpoints.
            return record
    else:
        if destination.exists() and any(destination.iterdir()):
            raise ValueError("Refusing a nonempty unmarked output directory.")
        destination.mkdir(parents=True, exist_ok=True)
        record = dict(
            schema=SCHEMA,
            identity=identity,
            status="running",
            attempts=[],
            created_utc=datetime.now(timezone.utc).isoformat(),
            emission_constraints=(
                "Single elliptical Sersic component with nonnegative flux"
                if emission == "sersic"
                else "Independent nonnegative pixels without regularization"
            ),
            uncertainty="No posterior samples or confidence intervals.",
            model_configuration=model_identity(model, portable),
        )
        if portable:
            record["portable"] = True
        _json(path, record)
    started = time.monotonic()
    for index, start in enumerate(start_list):
        if any(a["index"] == index and a.get("finished") for a in record["attempts"]):
            continue
        directory = destination / f"start_{index}"
        directory.mkdir(exist_ok=True)
        attempt = dict(
            index=index, start=start, finished=False, directory=directory.name if portable else str(directory)
        )
        record["attempts"] = [a for a in record["attempts"] if a["index"] != index] + [attempt]
        _json(path, record)
        print(f"Starting {destination.name} start {index}: {start}", flush=True)

        def checkpoint(result):
            summary = _save_fit(directory, result, model.param_names)
            attempt.update(summary)
            attempt["finished"] = False
            _json(path, record)

        try:
            result = fit(
                model,
                **start,
                noisy=True,
                max_evaluations=max_evaluations,
                progress=progress,
                callback=checkpoint,
                map_tolerance=map_tolerance,
                map_max_iterations=map_max_iterations,
                map_max_linear_iterations=map_max_linear_iterations,
                fast_nnls=bool(fast_nnls),
                map_treatment=map_treatment,
            )
            attempt.update(_save_fit(directory, result, model.param_names))
            attempt["finished"] = True
        except Exception as exc:
            attempt.update(finished=True, error=f"{type(exc).__name__}: {exc}")
        model.validate_inputs()
        for p in code_files:
            if _sha(p) != identity["code_sha256"][p.name]:
                raise RuntimeError("Inference code changed while fitting; use a new output root.")
        _json(path, record)
        print(
            f"Finished start {index}: score={attempt.get('profile_score')}, "
            f"gradient={attempt.get('projected_gradient_max')}, error={attempt.get('error')}",
            flush=True,
        )
    candidates = [
        a
        for a in record["attempts"]
        if a.get("inner_success") and np.isfinite(a.get("profile_score", np.nan))
    ]
    chosen = min(candidates, key=lambda a: a["profile_score"]) if candidates else None
    record.update(
        status="finished" if chosen else "failed",
        selected_start=None if chosen is None else chosen["index"],
        selected_gradient_converged=False if chosen is None else chosen.get("gradient_converged", False),
        selected_optimizer_error=None if chosen is None else chosen.get("error"),
        elapsed_this_call_seconds=time.monotonic() - started,
    )
    _json(path, record)
    return record


SEARCH_PAS = tuple(range(0, 360, 45))  # search starts: PA every 45 degrees ...
SEARCH_CURVES = ((150.0, 3.0), (450.0, 8.0))  # ... each with a slow and a fast curve (V_inf km/s, R_t px)
SEARCH_CENTER_SIGMA = 2.0  # loose centre prior (px) around the cutout centre while searching
FINAL_MAX_EVALUATIONS = 1000  # and may take more optimizer steps than the search


def search_starts(centre, inclination, pa_mean=None):
    """Cover the full circle, including both directions of any supplied imaging axis."""
    origin = 0.0 if pa_mean is None else pa_mean % 180.0
    return [
        dict(
            start_velocity=velocity,
            start_turnover=turnover,
            start_pa=float((pa + origin) % 360.0),
            start_center=[float(c) for c in centre],
            start_inclination=float(np.clip(inclination, 6.0, 84.0)),
            start_offset=[0.0, 0.0],
        )
        for velocity, turnover in SEARCH_CURVES
        for pa in SEARCH_PAS
    ]


def map_light_centre(emission):
    """Light-weighted (x, y) centre of the positive part of a fitted brightness map."""
    light = np.clip(np.nan_to_num(np.asarray(emission, dtype=float)), 0.0, None)
    if not light.sum() > 0:
        raise ValueError("The fitted brightness map has no positive light.")
    yy, xx = np.indices(light.shape, dtype=float)
    return [float((xx * light).sum() / light.sum()), float((yy * light).sum() / light.sum())]


def best_search_fits(fit_dir, count=8):
    """(score, theta) of the ``count`` best distinct successful starts of a saved point fit."""
    fit_dir = Path(fit_dir)
    record = json.loads((fit_dir / "profile_recovery.json").read_text())
    found = []
    for attempt in record.get("attempts", []):
        if attempt.get("inner_success") and np.isfinite(attempt.get("profile_score", np.nan)):
            with np.load(fit_dir / f"start_{attempt['index']}" / "fit.npz") as saved:
                found.append((float(attempt["profile_score"]), np.asarray(saved["theta"], dtype=float)))
    found.sort(key=lambda item: item[0])
    from .sampling import distinct

    kept = distinct([dict(profile_score=score, theta=theta) for score, theta in found])
    return [(c["profile_score"], c["theta"]) for c in kept[:count]]


def start_from(theta, bounds, center=None):
    """Translate a saved solution to the optimizer's degrees/pixels interface."""
    xy = np.clip(theta[6:8] if center is None else center, *np.asarray(bounds).T)
    return dict(
        start_velocity=float(theta[0]),
        start_turnover=float(theta[1]),
        start_pa=float(np.rad2deg(theta[2]) % 360),
        start_offset=theta[3:5].tolist(),
        start_inclination=float(np.clip(np.rad2deg(theta[5]), 5.0, 85.0)),
        start_center=xy.tolist(),
        **({"start_light": theta[8:].tolist()} if len(theta) > 8 else {}),
    )


def point_fit(folder, prep):
    """Use the fitted light center for the prior, keeping displaced kinematic starts."""
    sid = prep["source_id"]
    base, validated = prep["fit_settings"], prep["settings"]
    shape = prep["shape"]
    half = validated["center_box"]
    midpoint = [(n - 1) / 2 for n in reversed(shape)]
    starts = search_starts(midpoint, base["inclination_mean"], base.get("pa_mean"))
    search = dict(
        base,
        starts=starts,
        center_prior_mean=midpoint,
        center_prior_sigma=SEARCH_CENTER_SIGMA,
        center_bounds=_box(midpoint, half, shape),
    )
    first = run_profile_recovery(
        sid, data_dir=folder / "inputs", output_dir=folder / "search", portable=True, **search
    )
    if first["selected_start"] is None:
        raise RuntimeError("No usable search result.")
    with np.load(folder / "search" / f"start_{first['selected_start']}" / "fit.npz") as saved:
        center = map_light_centre(saved["emission"])
    bounds = _box(center, half, shape)
    solutions = best_search_fits(folder / "search", count=8)
    final = []
    for _, theta in solutions:
        for xy in (None, center):
            start = start_from(theta, bounds, xy)
            if start not in final:
                final.append(start)
    # If search modes coalesced, retain angular coverage for the stricter prior.
    for start in starts:
        if len(final) >= 8:
            break
        start = dict(start, start_center=center)
        if start not in final:
            final.append(start)
    settings = dict(
        base,
        starts=final[:8],
        center_prior_mean=center,
        center_prior_sigma=validated["center_prior"]["sigma"],
        center_bounds=bounds,
        max_evaluations=FINAL_MAX_EVALUATIONS,
    )
    record = run_profile_recovery(
        sid, data_dir=folder / "inputs", output_dir=folder / "fit", portable=True, **settings
    )
    if record["selected_start"] is None:
        raise RuntimeError("No usable final fit.")
    return record
