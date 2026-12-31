"""Editable-mock notebook helpers for the free-center forward profile fit.

Generation, input-only inference, and post-fit truth assessment are separate.
The fitter profiles nonnegative pixels without an emission-map probability prior.
"""

import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..config import PACKAGE, _json, _plain, _sha
from ..config import WORKSPACE as REPO
from ..plotting import _VIEW_PARAMETER_NAMES

FIT_DEFAULTS = dict(
    noise_sigma=0.02,
    starts=None,
    inclination_mean=60.0,
    inclination_sigma=5.0,
    pa_mean=None,
    pa_sigma=None,
    use_inclination_prior=True,
    center_bounds=None,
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
    fast_nnls=True,
    subpixel=1,
    support_light_fraction=None,
    map_treatment="profile",
    center_prior_mean=None,
    center_prior_sigma=None,
    map_spacing=None,
    velocity_prior=None,
    prior_radius=None,
)


def _key(value):
    encoded = json.dumps(_plain(value), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


def _options(function, supplied, excluded=()):
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
        if name not in excluded and parameter.default is not inspect.Parameter.empty
    }
    unknown = set(supplied) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    return deepcopy(defaults | dict(supplied))


def _without_git_head(identity):
    trimmed = deepcopy(identity)
    trimmed.get("generation_provenance", {}).pop("git_head", None)
    return trimmed


def create_experiment(root, mock_settings):
    """Generate or verify a mock; changed settings get a separate directory."""
    from ..simulation import _provenance, load_mock, make_mock

    settings = _options(make_mock, mock_settings, excluded=("directory", "overwrite"))
    settings = _plain(settings)
    provenance = _provenance(settings["module"], settings["filter_name"])
    identity = dict(settings=settings, generation_provenance=provenance)
    mocks = Path(root).expanduser().resolve() / "mocks"
    directory = mocks / _key(identity)
    if not directory.exists():
        # The git commit is recorded, but it does not decide reuse: the generation
        # code and calibration files are hashed directly, so a commit that leaves
        # them unchanged (e.g. to docs or other modules) must not regenerate mocks.
        wanted = _without_git_head(identity)
        for saved_marker in sorted(mocks.glob("*/workflow_mock.json")):
            saved = json.loads(saved_marker.read_text())
            if _without_git_head(saved) == wanted:
                directory, identity = saved_marker.parent, saved
                provenance = saved["generation_provenance"]
                break
    marker = directory / "workflow_mock.json"
    if directory.exists() and not marker.is_file() and directory.parent == mocks:
        # The marker is written only after the mock is complete, so a folder
        # without it is a render that was interrupted (e.g. a crashed process).
        import shutil

        print(f"Removing an interrupted mock render: {directory.name}", flush=True)
        shutil.rmtree(directory)
    if directory.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError(f"Existing mock cache does not match its request: {directory}")
        mock = load_mock(directory)
        if mock.metadata["generation_provenance"] != provenance:
            raise ValueError("Cached mock generation provenance changed.")
        print(f"Using saved mock: {directory.name}", flush=True)
        return directory
    make_mock(directory, **settings)
    _json(marker, identity)
    print(f"Created mock: {directory.name}", flush=True)
    return directory


def export_mock(mock_directory, export_root, *, label=None, images_only=True):
    """Save three FITS images in one galaxy folder, without rendering or fitting.

    ``image.fits`` remains the intrinsic emission-line map. Clean detector images
    and velocity truth are included only when images_only=False is requested.
    """
    from .export import export_mock as export

    return export(mock_directory, export_root, label=label, images_only=images_only)


def _input_source(mock_directory):
    """Find the input contract without reading simulation truth or metadata."""
    directory = Path(mock_directory).expanduser().resolve()
    data_dir = directory / "inputs"
    sources = [path for path in data_dir.glob("ID*") if path.is_dir() and path.name[2:].isdigit()]
    if len(sources) != 1:
        raise ValueError("Expected exactly one inputs/ID<number> source directory.")
    source = sources[0]
    paths = {name: source / name for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml")}
    if any(not path.is_file() for path in paths.values()):
        raise FileNotFoundError(
            "The input source needs image.fits, R.fits, C.fits and config_kinematics.yaml."
        )
    return data_dir, int(source.name[2:]), paths


def _default_starts(shape, bounds, max_velocity=2000.0, r_offset_limit=None):
    """Predetermined starts depend only on detector shape and fitting bounds."""
    height, width = shape
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("center_bounds must contain ordered finite x/y pairs.")
    midpoint = np.array([(width - 1) / 2, (height - 1) / 2])
    midpoint = np.clip(
        midpoint,
        bounds[:, 0] + 0.1 * np.diff(bounds, axis=1).ravel(),
        bounds[:, 1] - 0.1 * np.diff(bounds, axis=1).ravel(),
    )
    offset = np.minimum([2.0, 2.0], 0.025 * np.array([width - 1, height - 1]))
    offset = np.minimum(offset, 0.1 * np.diff(bounds, axis=1).ravel())
    scale = min(1.0, float(max_velocity) / 1000.0)
    specifications = [
        (75.0, 3.0, 20.0, [-1.0, 1.0], 55.0, [0.2, -0.2]),
        (350.0, 8.0, 140.0, [0.0, 0.0], 65.0, [-0.2, 0.2]),
        (800.0, 15.0, 260.0, [1.0, -1.0], 70.0, [0.5, -0.5]),
    ]
    # Starting R shifts stay well inside a tighter shift limit, if one is set.
    shift = np.inf if r_offset_limit is None else 0.5 * float(r_offset_limit)
    return [
        dict(
            start_velocity=v * scale,
            start_turnover=turnover,
            start_pa=pa,
            start_center=(midpoint + offset * np.asarray(direction)).tolist(),
            start_inclination=inc,
            start_offset=np.clip(registration, -shift, shift).tolist(),
        )
        for v, turnover, pa, direction, inc, registration in specifications
    ]


def _fit_request(mock_directory, fit_settings):
    """Build an inference request from detector inputs and explicit settings."""
    import scipy
    import torch
    from astropy.io import fits

    from ..grism import _calibration_hashes

    if "noise_sigma" not in fit_settings:
        raise ValueError("Set FIT['noise_sigma'] explicitly; it is never read from injected truth.")
    unknown = set(fit_settings) - set(FIT_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown fit settings: {', '.join(sorted(unknown))}")
    settings = deepcopy(FIT_DEFAULTS | dict(fit_settings))
    settings.pop("progress")  # Display verbosity does not define a new fit.
    # The historical no-PSF, full-canvas fit keeps its old request shape.
    if settings["instrumental_response"] == "gaussian" and tuple(settings["response_scales"]) == (1.0, 1.0):
        settings.pop("instrumental_response")
        settings.pop("response_scales")
    if not settings["psf_sigma_pixels"]:
        settings.pop("psf_sigma_pixels")
    if settings["support_radius"] is None:
        settings.pop("support_radius")
    if settings["r_offset_limit"] is None:
        settings.pop("r_offset_limit")
    if not settings["fast_nnls"]:
        settings.pop("fast_nnls")
    if settings["subpixel"] == 1:
        settings.pop("subpixel")
    if settings["support_light_fraction"] is None:
        settings.pop("support_light_fraction")
    if settings["map_treatment"] == "profile":
        settings.pop("map_treatment")
    if settings["center_prior_sigma"] is None:
        settings.pop("center_prior_sigma")
        settings.pop("center_prior_mean")
    if settings["map_spacing"] is None:
        settings.pop("map_spacing")
    if settings["pa_mean"] is None and settings["pa_sigma"] is None:
        settings.pop("pa_mean")
        settings.pop("pa_sigma")
    if settings["velocity_prior"] is None:
        settings.pop("velocity_prior")
    if settings["prior_radius"] is None:
        settings.pop("prior_radius")
    data_dir, source_id, paths = _input_source(mock_directory)
    shape = fits.getdata(paths["R.fits"]).shape
    if len(shape) != 2 or fits.getdata(paths["C.fits"]).shape != shape:
        raise ValueError("R and C inputs must have matching two-dimensional shapes.")
    # None means infer geometric bounds from the observed canvas, never truth.
    if fit_settings.get("center_bounds") is None:
        height, width = shape
        settings["center_bounds"] = [
            [0.125 * (width - 1), 0.875 * (width - 1)],
            [0.125 * (height - 1), 0.875 * (height - 1)],
        ]
    if settings["starts"] is None:
        settings["starts"] = _default_starts(
            shape, settings["center_bounds"], settings["max_velocity"], settings.get("r_offset_limit")
        )
    if settings["noise_sigma"] is not None:
        sigmas = np.asarray(settings["noise_sigma"], dtype=float)
        if sigmas.shape not in ((), (2,)) or not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
            raise ValueError(
                "FIT noise_sigma must be positive (or None to estimate observed-pixel noise). For a noiseless mock, supply a positive scoring scale."
            )
    from ..optimization import FIT_MODULES as files

    if settings.get("map_treatment", "profile") != "profile":
        raise ValueError("Only nonnegative profile fits are supported.")
    return _plain(
        dict(
            source_id=source_id,
            data_dir=str(data_dir),
            settings=settings,
            inputs={name: dict(path=str(path), sha256=_sha(path)) for name, path in paths.items()},
            code_sha256={name: _sha(PACKAGE / name) for name in files},
            calibration_sha256=_calibration_hashes(
                data_dir, source_id, settings.get("instrumental_response", "gaussian")
            ),
            runtime=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                torch=torch.__version__,
                cpu_threads=1,
            ),
        )
    )


@contextmanager
def _single_threaded():
    import torch
    from threadpoolctl import threadpool_limits

    previous = torch.get_num_threads()
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def _workspace_root(directory, stage):
    directory = Path(directory).expanduser().resolve()
    return directory.parent.parent if directory.parent.name == stage else directory.parent


def fit_experiment(mock_directory, fit_settings):
    """Fit input files only; return a separate, provenance-keyed fit directory."""
    from ..optimization import run_profile_recovery

    request = _fit_request(mock_directory, fit_settings)
    # Mocks live in <root>/mocks/<key>; real sources (dingo.data) in <root>/sources/<ID>.
    parent = Path(mock_directory).expanduser().resolve().parent.name
    root = _workspace_root(mock_directory, "sources" if parent == "sources" else "mocks")
    destination = root / "fits" / _key(request)
    marker = destination / "workflow_fit.json"
    manifest = destination / "profile_recovery.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["request"] != request:
            raise ValueError("Cached fit request changed.")
        if saved.get("manifest_sha256"):
            if not manifest.is_file() or _sha(manifest) != saved["manifest_sha256"]:
                raise ValueError("Cached fit manifest changed.")
            record = json.loads(manifest.read_text())
            for attempt in record.get("attempts", []):
                if attempt.get("fit_sha256"):
                    path = destination / f"start_{attempt['index']}" / "fit.npz"
                    if not path.is_file() or _sha(path) != attempt["fit_sha256"]:
                        raise ValueError("Cached fitted arrays changed.")
            print(f"Using saved fit: {destination.name} ({record['status']})", flush=True)
            return destination
    # The existing fitter refuses unmarked nonempty outputs, so write our
    # wrapper marker only after its own profile_recovery.json exists.
    with _single_threaded():
        record = run_profile_recovery(
            request["source_id"],
            data_dir=request["data_dir"],
            output_dir=destination,
            progress=fit_settings.get("progress", False),
            **request["settings"],
        )
    _json(marker, dict(request=request, manifest_sha256=_sha(manifest)))
    print(f"Fit status: {record['status']}; selected start: {record.get('selected_start')}", flush=True)
    return destination


def sample_experiment(fit_directory, sampling_settings):
    """Run two independently seeded ensembles in subprocesses; never load truth.

    Set enabled=False for point fits only. Increasing draws extends the same
    saved chains. Every numerical failure remains in profile_sampling.json.
    initialization='best_fit' perturbs only the best score-selected solution;
    'balanced' mixes the two best. Changing it or jitter_scale starts new chains.
    ``ensembles=1`` runs only ensemble 0 (half the time). The second ensemble only
    checks the first, and setting ``ensembles=2`` later adds it without redoing
    ensemble 0; the standard assessment (``compare_truth``) needs both.
    """
    defaults = dict(
        enabled=True,
        walkers=64,
        warmup=1000,
        draws=4000,
        seed=20261105,
        workers=4,
        chunk_steps=20,
        max_steps_this_call=None,
        initialization="balanced",
        jitter_scale=0.02,
        ensembles=2,
    )
    unknown = set(sampling_settings) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown sampling settings: {', '.join(sorted(unknown))}")
    settings = defaults | dict(sampling_settings)
    if not isinstance(settings["enabled"], (bool, np.bool_)):
        raise ValueError("Sampling enabled must be True or False.")
    if not settings["enabled"]:
        return []
    if settings["initialization"] not in ("balanced", "best_fit"):
        raise ValueError("initialization must be 'balanced' or 'best_fit'.")
    jitter = settings["jitter_scale"]
    if isinstance(jitter, (bool, np.bool_)) or not np.isfinite(jitter) or jitter <= 0:
        raise ValueError("jitter_scale must be positive and finite.")
    settings["jitter_scale"] = float(jitter)
    for name, minimum in (
        ("walkers", 16),
        ("warmup", 0),
        ("draws", 1),
        ("seed", 0),
        ("workers", 1),
        ("chunk_steps", 1),
        ("ensembles", 1),
    ):
        value = settings[name]
        if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        settings[name] = int(value)
    if settings["walkers"] % 2:
        raise ValueError("Use an even number of walkers.")
    if settings["ensembles"] > 2:
        raise ValueError("ensembles must be 1 or 2.")
    cap = settings["max_steps_this_call"]
    if cap is not None and (isinstance(cap, (bool, np.bool_)) or int(cap) != cap or cap < 0):
        raise ValueError("max_steps_this_call must be None or a nonnegative integer.")
    directory = Path(fit_directory).expanduser().resolve()
    manifest = directory / "profile_recovery.json"
    record = json.loads(manifest.read_text())
    if record.get("status") != "finished" or record.get("selected_start") is None:
        raise ValueError("Sampling requires a finished fit with a finite selected candidate.")
    # This input-only validator also checks calibration, code, saved fit arrays,
    # and score-based initialization before starting an expensive subprocess.
    import emcee
    import scipy
    import torch

    from ..sampling import _load_recovery

    _load_recovery(directory)
    files = ("sampling.py", "nnls.py")
    identity = dict(
        recovery_manifest=str(manifest),
        recovery_manifest_sha256=_sha(manifest),
        sampling={k: settings[k] for k in ("walkers", "warmup", "seed", "initialization", "jitter_scale")},
        code_sha256={name: _sha(PACKAGE / name) for name in files},
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            torch=torch.__version__,
            emcee=emcee.__version__,
        ),
        proposal=None,
    )
    root = _workspace_root(directory, "fits") / "samples" / _key(identity)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "workflow_sampling.json"
    if marker.exists() and json.loads(marker.read_text())["identity"] != identity:
        raise ValueError("Cached sampling request changed.")
    _json(marker, dict(identity=identity, requested_settings=settings))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    paths = [root / f"ensemble_{index}" for index in range(settings["ensembles"])]
    errors = []
    for index, output in enumerate(paths):
        command = [
            sys.executable,
            "-m",
            "dingo.validation",
            "--recovery",
            str(directory),
            "--output",
            str(output),
            "--ensemble-index",
            str(index),
        ]
        for key in (
            "seed",
            "walkers",
            "warmup",
            "draws",
            "workers",
            "chunk_steps",
            "initialization",
            "jitter_scale",
        ):
            command += ["--" + key.replace("_", "-"), str(settings[key])]
        if cap is not None:
            command += ["--max-steps-this-call", str(int(cap))]
        print(
            f"Sampling ensemble {index}: {settings['walkers']} walkers, {settings['warmup']} warmup, "
            f"{settings['draws']} retained steps; initialization={settings['initialization']}",
            flush=True,
        )
        result = subprocess.run(command, cwd=REPO, env=env, check=False)
        if result.returncode:
            failure_path = output / "profile_sampling.json"
            failure = json.loads(failure_path.read_text()) if failure_path.is_file() else {}
            if failure.get("status") != "failed" or not failure.get("error", "").startswith(
                "ProfileSolveError:"
            ):
                raise subprocess.CalledProcessError(result.returncode, command)
            errors.append(dict(ensemble=index, returncode=result.returncode))
            print(
                f"Ensemble {index} stopped; its saved failure and committed samples are preserved.",
                flush=True,
            )
    _json(marker, dict(identity=identity, requested_settings=settings, failures=errors))
    return paths


# Reporting functions below read injected truth only after generation/fitting.

_VIEW_QUANTITIES = (
    ("V80_sin_i", "V(R80) sin(i)", "km/s"),
    ("velocity.V_rot", "V_infinity", "km/s"),
    ("velocity.R_v", "Turnover radius", "pixels"),
    ("velocity.theta_v", "Orientation", "degrees"),
    ("velocity.inc_v", "Inclination", "degrees"),
    ("velocity.x0_v", "Center x", "pixels"),
    ("velocity.y0_v", "Center y", "pixels"),
    ("image.R.dx", "R offset x", "pixels"),
    ("image.R.dy", "R offset y", "pixels"),
)


def _view_hash(path):
    import hashlib
    from pathlib import Path

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _view_selected_fit(mock_directory, fit_directory):
    """Validate matched inputs and the score-selected artifact before reporting."""
    import json
    from pathlib import Path

    import numpy as np

    from dingo.simulation import load_mock

    mock = load_mock(mock_directory)
    directory = Path(fit_directory).expanduser().resolve()
    record = json.loads((directory / "profile_recovery.json").read_text())
    for name, checksum in mock.metadata["input_sha256"].items():
        item = record["identity"]["inputs"].get(name)
        if item is None or item["sha256"] != checksum or _view_hash(item["path"]) != checksum:
            raise ValueError("This fit does not match the current mock inputs.")
    selected = record.get("selected_start")
    if selected is None:
        return mock, record, None, None
    attempt = next((a for a in record["attempts"] if a["index"] == selected), None)
    if attempt is None or not attempt.get("fit_sha256"):
        raise ValueError("The selected fit artifact is missing from its manifest.")
    path = directory / f"start_{selected}" / "fit.npz"
    if _view_hash(path) != attempt["fit_sha256"]:
        raise ValueError("The selected fit artifact has changed.")
    with np.load(path, allow_pickle=False) as saved:
        if saved["param_names"].astype(str).tolist() != list(_VIEW_PARAMETER_NAMES):
            raise ValueError("Unexpected selected-fit parameter names/order.")
        arrays = {name: saved[name].copy() for name in ("theta", "emission", "predicted_R", "predicted_C")}
    if arrays["theta"].shape != (8,) or not np.isfinite(arrays["theta"]).all():
        raise ValueError("The selected fit parameters must be eight finite values.")
    return mock, record, attempt, arrays


def _view_fit_status(record, attempt):
    if attempt is None:
        return "No finite fit selected"
    if record.get("selected_gradient_converged", False):
        return "Point estimate; no uncertainty interval"
    return "Point estimate; optimizer convergence not established"


def display_mock(mock_directory):
    """Show injected source/velocity, noisy R/C, and their clean detector images."""
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.io import fits
    from matplotlib.patches import Ellipse

    from dingo.simulation import load_mock
    from dingo.validation.assessment import light_radius

    mock = load_mock(mock_directory)
    with np.load(mock.directory / "truth.npz", allow_pickle=False) as saved:
        data = {name: saved[name].copy() for name in ("image", "velocity_los", "noiseless_R", "noiseless_C")}
    source = mock.data_dir / f"ID{mock.source_id}"
    observed = {p: fits.getdata(source / f"{p}.fits") for p in ("R", "C")}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    lo = min(float(np.nanpercentile(observed[p], 1)) for p in ("R", "C"))
    hi = max(float(np.nanmax(data[f"noiseless_{p}"])) for p in ("R", "C"))
    panels = [
        (data["image"], "Injected emission", "viridis", None, None),
        (observed["R"], "Observed R", "viridis", lo, hi),
        (observed["C"], "Observed C", "viridis", lo, hi),
        (data["velocity_los"], "Injected LOS velocity [km/s]", "RdBu_r", None, None),
        (data["noiseless_R"], "Clean R", "viridis", lo, hi),
        (data["noiseless_C"], "Clean C", "viridis", lo, hi),
    ]
    speed = max(float(np.max(np.abs(data["velocity_los"]))), 1.0)
    for ax, (pixels, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        if "LOS" in title:
            vmin, vmax = -speed, speed
        art = ax.imshow(pixels, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set(xlabel="x [pixels]", ylabel="y [pixels]")
        fig.colorbar(art, ax=ax, shrink=0.8)
    r80 = light_radius(mock)
    angle = np.rad2deg(mock.truth["velocity.theta_v"])
    inc = mock.truth["velocity.inc_v"]
    ellipse = Ellipse(
        mock.metadata["emission_center"],
        2 * r80,
        2 * r80 * np.cos(inc),
        angle=angle,
        fill=False,
        edgecolor="white",
        lw=1.5,
        label="R80",
    )
    axes[0, 0].add_patch(ellipse)
    axes[0, 0].plot(
        mock.truth["velocity.x0_v"],
        mock.truth["velocity.y0_v"],
        "+",
        color="red",
        ms=8,
        label="Kinematic center",
    )
    axes[0, 0].legend(fontsize=8, loc="upper right")
    renderer = mock.metadata.get("renderer", "legacy")
    fig.suptitle(f"Mock seed {mock.metadata['seed']} | {renderer} renderer | R80 = {r80:.2f} pixels")
    plt.close(fig)
    return fig


def display_fit(mock_directory, fit_directory):
    """Show the saved score-selected detector predictions and residuals."""
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.io import fits

    mock, record, attempt, arrays = _view_selected_fit(mock_directory, fit_directory)
    status = _view_fit_status(record, attempt)
    if arrays is None:
        fig, ax = plt.subplots(figsize=(9, 2.5))
        ax.axis("off")
        messages = [a.get("error") for a in record.get("attempts", []) if a.get("error")]
        ax.text(0.02, 0.8, "No finite fit was selected.", transform=ax.transAxes, fontsize=13)
        ax.text(
            0.02,
            0.5,
            "\n".join(messages[:3]) or record.get("status", "incomplete"),
            transform=ax.transAxes,
            fontsize=9,
            wrap=True,
        )
        plt.close(fig)
        return fig
    source = mock.data_dir / f"ID{mock.source_id}"
    noise_value = record.get("model_configuration", {}).get("noise_sigma")
    if noise_value is None:
        noise_value = record["identity"]["settings"]["noise_sigma"]
    if isinstance(noise_value, dict):
        noise_value = [noise_value["R"], noise_value["C"]]
    sigma = np.asarray(noise_value, dtype=float)
    if sigma.ndim == 0:
        sigma = np.repeat(sigma, 2)
    if sigma.shape != (2,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Saved fitting noise must be a positive scalar or R/C pair.")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for index, pupil in enumerate(("R", "C")):
        observed = np.asarray(fits.getdata(source / f"{pupil}.fits"), dtype=float)
        predicted = np.asarray(arrays[f"predicted_{pupil}"], dtype=float)
        if predicted.shape != observed.shape or not np.isfinite(predicted).all():
            raise ValueError("Saved detector prediction has invalid shape or values.")
        residual = (observed - predicted) / sigma[index]
        lo = min(float(np.nanpercentile(observed, 1)), float(predicted.min()))
        hi = max(float(np.nanmax(observed)), float(predicted.max()))
        for ax, image, title in zip(
            axes[index],
            (observed, predicted, residual),
            (f"Observed {pupil}", f"Fitted {pupil}", "Residual / fitting sigma"),
        ):
            residual_panel = "Residual" in title
            art = ax.imshow(
                image,
                origin="lower",
                cmap="RdBu_r" if residual_panel else "viridis",
                vmin=-5 if residual_panel else lo,
                vmax=5 if residual_panel else hi,
            )
            ax.set_title(title)
            ax.set(xlabel="x [pixels]", ylabel="y [pixels]")
            fig.colorbar(art, ax=ax, shrink=0.8)
    fig.suptitle(f"Selected start {record['selected_start']} | {status}")
    plt.close(fig)
    return fig


def _view_posterior_report(
    mock_directory, ensemble_directories, *, output_directory=None, plots=False, corner_parameters=None
):
    """Assess two nonempty saved ensembles, preserving numerical failures."""
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from dingo.simulation import load_mock

    from . import assessment as profile_mcmc_check

    directories = [Path(p).expanduser().resolve() for p in ensemble_directories]
    unavailable = []
    statuses = []
    for directory in directories:
        metadata = directory / "profile_sampling.json"
        record = json.loads(metadata.read_text()) if metadata.exists() else {}
        path = directory / "samples.npz"
        status = dict(
            directory=str(directory),
            status=record.get("status", "not started"),
            error=record.get("error"),
            retained_steps=0,
        )
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                status["retained_steps"] = len(saved["chain"])
        if not status["retained_steps"]:
            unavailable.append(str(directory))
        statuses.append(status)
    if len(directories) != 2 or unavailable:
        return dict(
            status="Two ensembles with retained samples are required for assessment.",
            report=None,
            intervals=pd.DataFrame(),
            diagnostics=pd.DataFrame(statuses),
            images={},
            output_directory=None,
        )
    mock = load_mock(mock_directory)
    for directory in directories:
        identity_record = json.loads((directory / "profile_sampling.json").read_text())["identity"]
        fit_manifest = Path(identity_record["recovery_manifest"])
        if _view_hash(fit_manifest) != identity_record["recovery_manifest_sha256"]:
            raise ValueError("The sampled fit manifest has changed.")
        fit_record = json.loads(fit_manifest.read_text())
        for name, checksum in mock.metadata["input_sha256"].items():
            item = fit_record["identity"]["inputs"].get(name)
            if item is None or item["sha256"] != checksum or _view_hash(item["path"]) != checksum:
                raise ValueError("These samples do not match the current mock inputs.")
    identity = dict(
        truth_json=_view_hash(mock.directory / "truth.json"),
        assessment_code=_view_hash(profile_mcmc_check.__file__),
        ensembles=[
            dict(
                directory=str(p),
                samples=_view_hash(p / "samples.npz"),
                manifest=_view_hash(p / "profile_sampling.json"),
            )
            for p in directories
        ],
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else directories[0].parent / "reports" / f"truth_{digest}"
    )
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "workflow_assessment_identity.json"
    assessment = output / "assessment.json"
    existing = json.loads(marker.read_text()) if marker.exists() else None
    if existing is not None and existing != identity:
        raise ValueError(
            "Assessment destination belongs to different inputs or samples; choose another directory."
        )
    if existing == identity and assessment.exists():
        report = json.loads(assessment.read_text())
        # Saved input artifacts are checked by load_mock above; verify sample
        # records against this identity even if the assessment is reused.
        for artifact, item in zip(report["artifacts"], identity["ensembles"]):
            if (
                artifact["samples_sha256"] != item["samples"]
                or artifact["manifest_sha256"] != item["manifest"]
            ):
                raise ValueError("Saved assessment does not match its sample exports.")
        required = [
            output / "v80_sini.png",
            output / "corner_ensemble_0.png",
            output / "corner_ensemble_1.png",
        ]
        if plots and not all(p.exists() for p in required):
            report = profile_mcmc_check.assess(mock.directory, directories, output, plots=True)
    else:
        if existing is None and any(output.iterdir()):
            raise ValueError("Refusing an unmarked nonempty assessment directory.")
        marker.write_text(json.dumps(identity, indent=2) + "\n")
        report = profile_mcmc_check.assess(mock.directory, directories, output, plots=plots)
    # A failed evaluation with committed samples remains visible in the report.
    primary = report["primary_quantity"]
    images = {}
    if plots:
        from dingo.validation.corner import plot_primary_corner

        focused_corner = plot_primary_corner(output, parameters=corner_parameters)
        images = {
            name: output / filename
            for name, filename in (
                ("primary_intervals", "v80_sini.png"),
                ("corner_ensemble_0", "corner_ensemble_0.png"),
                ("corner_ensemble_1", "corner_ensemble_1.png"),
            )
        }
        images["focused_corner"] = focused_corner
    return dict(
        status="Primary sampling checks passed"
        if primary["sampling_usable"]
        else "Exploratory: primary sampling checks not passed",
        report=report,
        intervals=pd.DataFrame(primary["intervals"]),
        diagnostics=pd.DataFrame(primary["diagnostics"]),
        images=images,
        output_directory=output,
    )


def compare_truth(mock_directory, fit_directory, ensemble_directories=None):
    """Return truth and saved point estimates; optionally append MCMC q intervals."""
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from dingo.validation.assessment import light_radius, summaries

    mock, record, attempt, arrays = _view_selected_fit(mock_directory, fit_directory)
    r80 = light_radius(mock)
    theta_truth = np.asarray([mock.truth[p] for p in _VIEW_PARAMETER_NAMES])
    truth = {k: float(v.item()) for k, v in summaries(theta_truth[None, None], r80).items()}
    values = (
        {}
        if arrays is None
        else {k: float(v.item()) for k, v in summaries(arrays["theta"][None, None], r80).items()}
    )
    status = _view_fit_status(record, attempt)
    rows = []
    for parameter, label, unit in _VIEW_QUANTITIES:
        estimate = values.get(parameter, np.nan)
        error = estimate - truth[parameter]
        if parameter == "velocity.theta_v" and np.isfinite(error):
            error = (error + 180) % 360 - 180
        rows.append(
            dict(
                quantity=label,
                method="Point fit",
                units=unit,
                truth=truth[parameter],
                estimate=estimate,
                error=error,
                low68=np.nan,
                high68=np.nan,
                low95=np.nan,
                high95=np.nan,
                status=status,
            )
        )
    rows.append(
        dict(
            quantity="R80 (fixed light aperture)",
            method="Assessment only",
            units="pixels",
            truth=r80,
            estimate=np.nan,
            error=np.nan,
            low68=np.nan,
            high68=np.nan,
            low95=np.nan,
            high95=np.nan,
            status="Radius uncertainty not included",
        )
    )
    if ensemble_directories:
        target_fit = Path(fit_directory).expanduser().resolve() / "profile_recovery.json"
        for directory in ensemble_directories:
            manifest = Path(directory) / "profile_sampling.json"
            if manifest.exists():
                identity = json.loads(manifest.read_text())["identity"]
                if identity["recovery_manifest_sha256"] != _view_hash(target_fit):
                    raise ValueError("Sampling exports belong to a different point-fit run.")
        result = _view_posterior_report(mock.directory, ensemble_directories, plots=False)
        if result["report"] is not None:
            for row in result["report"]["primary_quantity"]["intervals"]:
                rows.append(
                    dict(
                        quantity="V(R80) sin(i)",
                        method=f"MCMC ensemble {row['ensemble']}",
                        units="km/s",
                        truth=row["truth"],
                        estimate=row["median"],
                        error=row["median"] - row["truth"],
                        low68=row["low68"],
                        high68=row["high68"],
                        low95=row["low95"],
                        high95=row["high95"],
                        status=result["status"] + "; profile-score intervals",
                    )
                )
        else:
            rows.append(
                dict(
                    quantity="V(R80) sin(i)",
                    method="MCMC",
                    units="km/s",
                    truth=truth["V80_sin_i"],
                    estimate=np.nan,
                    error=np.nan,
                    low68=np.nan,
                    high68=np.nan,
                    low95=np.nan,
                    high95=np.nan,
                    status=result["status"],
                )
            )
    frame = pd.DataFrame(rows)
    frame.attrs.update(
        r80_pixels=r80,
        primary_quantity="V(R80) sin(i)",
        fit_status=status,
        emission_prior="none; nonnegative nuisance map",
        interval_interpretation="Profile-score percentiles, not calibrated coverage or emission-marginalized Bayesian intervals.",
    )
    return frame


def display_posteriors(
    mock_directory, ensemble_directories, output_directory=None, *, corner_parameters=None
):
    """Assess saved samples and plot q with selected quantities, without sampling.

    ``corner_parameters`` selects columns for the ensemble overlay. Defaults
    are V80_sin_i, velocity.V_rot, velocity.R_v, velocity.x0_v, and velocity.y0_v.
    Inclination enters V80_sin_i per draw without a separate default panel.
    """
    return _view_posterior_report(
        mock_directory,
        ensemble_directories,
        output_directory=output_directory,
        plots=True,
        corner_parameters=corner_parameters,
    )


def display_results(result, show_full_corners=False):
    """Display the posterior result table and figures from one short notebook call."""
    from IPython.display import Image, display

    print(result["status"])
    if result["report"] is not None:
        print("Profile-score intervals; repeated-noise coverage has not been established.")
    if not result["intervals"].empty:
        columns = ["ensemble", "truth", "median", "low68", "high68", "low95", "high95"]
        display(result["intervals"][columns])
    if not result["diagnostics"].empty:
        columns = [
            name
            for name in (
                "ensemble",
                "tau",
                "relative_tau_change",
                "steps_per_tau",
                "reasons",
                "status",
                "error",
            )
            if name in result["diagnostics"].columns
        ]
        display(result["diagnostics"][columns])
    names = ["focused_corner", "primary_intervals"]
    if show_full_corners:
        names += ["corner_ensemble_0", "corner_ensemble_1"]
    for name in names:
        path = result["images"].get(name)
        if path is not None and path.exists():
            display(Image(filename=str(path)))
