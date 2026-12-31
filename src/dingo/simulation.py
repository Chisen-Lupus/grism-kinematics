"""Create isolated R/C recovery experiments.

The exponential profile is only a way to invent emission. The recovery fitter
does not receive its morphology parameters or fit a Sérsic model. The default
legacy renderer preserves earlier experiments; the independent quadrature
renderer integrates a continuous source and supports instrumental stress tests.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .config import WORKSPACE as REPO
from .config import _sha, data_directory

SCHEMA = "dingo-simple-simulation-v1"
SOURCE_ID = 9000001


def _noise_pair(value):
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("noise_sigma must be a nonnegative finite scalar or R/C pair.")
    return values


def _noise_value(values):
    return float(values[0]) if values[0] == values[1] else values.tolist()


def _reassess_rendering_noise(rendering, sigmas):
    """Conservatively recheck cached quadrature errors at another noise level.

    Stored refinement scores sum R/C squared errors in reference-noise units.
    Without separate R/C contributions, the largest variance ratio supplies a
    rigorous upper bound. The original history/reference stay unmodified.
    """
    result = deepcopy(rendering)
    convergence = result.get("convergence", {})
    if "noise_sigma_reference" not in convergence:
        return result
    reference = _noise_pair(convergence["noise_sigma_reference"])
    flags = {
        name: convergence.get(name, False)
        for name in ("converged", "spatial_converged", "detector_converged", "spectral_converged")
    }
    original = convergence.get("reference_flags", flags)
    if np.array_equal(reference, sigmas):
        if "reference_flags" in convergence:
            convergence.update(original)
            convergence.pop("noise_reassessment", None)
        return result
    convergence["reference_flags"] = original
    factor = float(np.max((reference / sigmas) ** 2)) if np.all(sigmas > 0) else None
    bounds = {}
    for axis in ("spatial", "detector", "spectral"):
        scores = [
            item["delta_noise_squared"]
            for item in convergence.get("history", [])
            if item.get("axis") in (axis, f"{axis}_recheck") and item.get("delta_noise_squared") is not None
        ]
        bound = float(scores[-1]) * factor if scores and factor is not None else None
        bounds[axis] = bound
        # An inactive PSF/linewidth integration has no numerical error in that
        # dimension. A spatial integration always needs a refinement estimate.
        inactive = (
            axis == "detector"
            and (
                result.get("psf", {}).get("sigma_pixels") == 0 or result.get("psf", {}).get("analytic_pixels")
            )
        ) or (axis == "spectral" and result.get("intrinsic_dispersion_kms") == 0)
        convergence[f"{axis}_converged"] = bool(
            factor is not None
            and (
                (bound is not None and np.isfinite(bound) and bound < convergence["tolerance"])
                or (inactive and original.get(f"{axis}_converged", False))
            )
        )
    convergence["converged"] = all(convergence[f"{axis}_converged"] for axis in bounds)
    convergence["noise_reassessment"] = dict(
        noise_sigma=sigmas.tolist(),
        maximum_variance_ratio=factor,
        final_squared_error_upper_bounds=bounds,
        method="Original refinement sums times maximum reference/new variance ratio; no rerender.",
        reason="zero noise has no finite noise-relative convergence scale" if factor is None else None,
    )
    return result


def _validate_seed(seed):
    if (
        isinstance(seed, (bool, np.bool_))
        or not np.isfinite(seed)
        or int(seed) != seed
        or not 0 <= seed < 2**63
    ):
        raise ValueError("seed must be a nonnegative integer smaller than 2**63.")
    return int(seed)


def _noise_images(clean, sigmas, seed, correlation_sigma):
    """Add independent R/C fields with known marginal RMS, without conditioning RMS.

    White-noise draws and float32 arithmetic match historical make_mock_data.
    Correlated noise is a finite separable Gaussian convolution of a padded
    white field. L2 normalization sets its ensemble variance, not each draw's
    sample variance; padding makes the covariance stationary at image edges.
    """
    import torch
    from scipy.ndimage import convolve1d

    if not np.isfinite(correlation_sigma) or correlation_sigma < 0:
        raise ValueError("noise_correlation_sigma_pixels must be nonnegative and finite.")
    rng = torch.Generator().manual_seed(seed)
    half = int(4 * correlation_sigma + 0.5) if correlation_sigma else 0
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / correlation_sigma) ** 2) if half else np.ones(1)
    kernel /= kernel.sum()
    output = []
    for image, sigma in zip(clean, sigmas):
        image = np.asarray(image)
        if not sigma:
            output.append(image.copy())
        elif half:
            shape = tuple(n + 2 * half for n in image.shape)
            white = torch.randn(shape, generator=rng).numpy().astype(float)
            noise = convolve1d(
                convolve1d(white, kernel, axis=0, mode="constant"), kernel, axis=1, mode="constant"
            )
            noise = noise[half:-half, half:-half] / np.sum(kernel**2)
            output.append(image + float(sigma) * noise)
        else:
            # Torch keeps historical float32 rounding when clean is float32.
            tensor = torch.as_tensor(np.array(image, copy=True))
            output.append((tensor + float(sigma) * torch.randn(image.shape, generator=rng)).numpy())
    metadata = dict(
        model="independent Gaussian" if not half else "stationary correlated Gaussian",
        sigma_R=float(sigmas[0]),
        sigma_C=float(sigmas[1]),
        correlation_sigma_pixels=float(correlation_sigma),
        kernel_1d=kernel.tolist(),
        kernel_truncate_sigma=4.0,
        independent_grisms=True,
        rng="torch CPU Generator",
        normalization="ensemble marginal variance; individual draws are not rescaled",
        empirical_rms={
            p: float(np.std(a.astype(float) - b.astype(float))) for p, a, b in zip(("R", "C"), output, clean)
        },
    )
    return output, metadata


def _provenance(module, filter_name):
    """Hash the actual source files and calibration tables used for generation."""
    import torch

    from .grism import calibration_paths

    names = ("simulation.py", "config.py", "kinematics.py", "grism.py")
    code = {f"dingo/{name}": _sha(Path(__file__).with_name(name)) for name in names}
    paths = [p for pupil in PUPILS for p in calibration_paths(module, pupil, filter_name)]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return dict(
        code_sha256=code,
        git_head=commit,
        calibration_sha256={str(p): _sha(p) for p in paths},
        selected_module=module,
        calibration_reference_detector_xy=[1024.0, 1024.0],
        python=sys.version.split()[0],
        numpy=np.__version__,
        torch=torch.__version__,
    )


@dataclass(frozen=True)
class MockData:
    """Locations and known parameters of one saved synthetic experiment.

    ``truth`` uses the fitter's dotted parameter names, radians for angles,
    pixels for radii/positions, and km/s for velocities. ``data_dir`` contains
    the synthetic ID folder and can be used as the data directory for SourceModel.
    """

    directory: Path
    data_dir: Path
    source_id: int
    truth: dict
    metadata: dict


def load_mock(directory):
    """Open a saved simulation and reject changed inputs or truth arrays."""
    directory = Path(directory).expanduser().resolve()
    record = json.loads((directory / "truth.json").read_text())
    if record.get("schema") != SCHEMA or record.get("source_id") != SOURCE_ID:
        raise ValueError("This folder is not a simple DINGO simulation.")
    source = directory / "inputs" / f"ID{SOURCE_ID}"
    for name, expected in record["input_sha256"].items():
        path = source / name
        if Path(name).name != name or not path.is_file() or _sha(path) != expected:
            raise ValueError(f"Simulation input changed or is missing: {name}.")
    if _sha(directory / "truth.npz") != record["truth_npz_sha256"]:
        raise ValueError("The saved simulation truth arrays have changed.")
    return MockData(directory, directory / "inputs", SOURCE_ID, dict(record["truth"]), record)


def _check_destination(directory, overwrite):
    """Never replace real source data or an unrelated existing folder."""
    original = Path(directory).expanduser().absolute()
    if original.is_symlink():
        raise ValueError("The simulation folder must not be a symlink.")
    directory = original.resolve()
    real_data = data_directory(REPO).resolve()
    cwd = Path.cwd().resolve()
    if (
        directory == real_data
        or real_data in directory.parents
        or directory in real_data.parents
        or directory == cwd
        or directory in cwd.parents
    ):
        raise ValueError("Use a separate simulation experiment folder, outside real source data.")
    if directory.exists():
        if not overwrite:
            raise FileExistsError(
                f"Simulation already exists: {directory}. Set overwrite=True or change its name."
            )
        marker = directory / "truth.json"
        try:
            record = json.loads(marker.read_text())
        except (OSError, ValueError) as error:
            raise ValueError("Refusing to replace a folder without a simulation record.") from error
        if record.get("schema") != SCHEMA or record.get("source_id") != SOURCE_ID:
            raise ValueError("Refusing to replace a folder not created by make_mock.")
    return directory


C_KMS = 299792.458
PUPILS = ("R", "C")


def arctan_velocity(x, y, truth):
    """NumPy LOS velocity, with a well-defined zero at the disk center."""
    theta = float(truth["velocity.theta_v"])
    inc = float(truth["velocity.inc_v"])
    dx, dy = x - truth["velocity.x0_v"], y - truth["velocity.y0_v"]
    major = np.cos(theta) * dx + np.sin(theta) * dy
    minor = -np.sin(theta) * dx + np.cos(theta) * dy
    radius = np.hypot(major, minor / np.cos(inc))
    direction = np.divide(major, radius, out=np.zeros_like(radius), where=radius > 0)
    return 2 / np.pi * truth["velocity.V_rot"] * np.sin(inc) * np.arctan(
        radius / truth["velocity.R_v"]
    ) * direction + truth.get("velocity.v_sys", 0.0)


def _brightness(x, y, truth, center, effective_radius, peak, clump):
    theta, inc = truth["velocity.theta_v"], truth["velocity.inc_v"]
    dx, dy = x - center[0], y - center[1]
    major = np.cos(theta) * dx + np.sin(theta) * dy
    minor = -np.sin(theta) * dx + np.cos(theta) * dy
    scale = effective_radius / 1.67834699001666
    intensity = peak * np.exp(-np.hypot(major, minor / np.cos(inc)) / scale)
    if clump is not None and clump["flux_fraction"]:
        fraction = clump["flux_fraction"]
        flux = 2 * np.pi * peak * scale**2 * np.cos(inc) * fraction / (1 - fraction)
        sigma = clump["sigma"]
        distance2 = (x - clump["center"][0]) ** 2 + (y - clump["center"][1]) ** 2
        intensity += flux / (2 * np.pi * sigma**2) * np.exp(-distance2 / (2 * sigma**2))
    return intensity


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a positive integer.")
    if not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validate(
    truth,
    size,
    center,
    effective_radius,
    peak,
    psf_sigma,
    sigma_v,
    clump,
    noise_sigma,
    convergence_noise_sigma,
):
    size = _positive_integer(size, "size")
    if size % 2 != 1:
        raise ValueError("size must be odd.")
    required = ("V_rot", "R_v", "x0_v", "y0_v", "theta_v", "inc_v")
    values = np.array([truth[f"velocity.{key}"] for key in required], dtype=float)
    if not np.isfinite(values).all() or values[0] < 0 or values[1] <= 0:
        raise ValueError("Truth needs finite coordinates/angles and nonnegative velocity, positive turnover.")
    if not 0 <= values[-1] < np.pi / 2:
        raise ValueError("Truth inclination must be in [0, pi/2).")
    extra = [truth.get("velocity.v_sys", 0.0)]
    extra += [truth.get(f"image.{p}.{axis}", 0.0) for p in PUPILS for axis in ("dx", "dy")]
    if not np.isfinite(extra).all():
        raise ValueError("Systemic velocity and registration must be finite.")
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("emission_center must contain two finite pixels.")
    scalars = np.array([effective_radius, peak, psf_sigma, sigma_v], dtype=float)
    if not np.isfinite(scalars).all() or np.any(scalars[:2] <= 0) or np.any(scalars[2:] < 0):
        raise ValueError(
            "Radius/peak must be positive; PSF width and intrinsic dispersion must be nonnegative."
        )
    if clump is not None:
        if not isinstance(clump, dict) or set(clump) != {"center", "sigma", "flux_fraction"}:
            raise ValueError("clump needs exactly center, sigma, flux_fraction.")
        cc = np.asarray(clump["center"], dtype=float)
        if (
            cc.shape != (2,)
            or not np.isfinite(cc).all()
            or not np.isfinite(clump["sigma"])
            or clump["sigma"] <= 0
            or not np.isfinite(clump["flux_fraction"])
            or not 0 <= clump["flux_fraction"] < 1
        ):
            raise ValueError("Invalid clump center, positive sigma or flux_fraction in [0,1).")
        clump = dict(
            center=cc.tolist(), sigma=float(clump["sigma"]), flux_fraction=float(clump["flux_fraction"])
        )
    reference = noise_sigma if convergence_noise_sigma is None else convergence_noise_sigma
    noise = np.asarray(reference, dtype=float)
    if noise.ndim == 0:
        noise = np.repeat(noise, 2)
    if noise.shape != (2,) or not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError(
            "Numerical convergence needs positive noise_sigma or convergence_noise_sigma (scalar or R,C pair)."
        )
    return size, center, clump, noise


def _pixel_weights(centers, edges, sigma):
    """Probability that a Gaussian photon lands between successive pixel edges."""
    from scipy.special import ndtr

    scaled = (edges[None, :] - centers[:, None]) / sigma
    return np.diff(ndtr(scaled), axis=1)


def _render_at(
    truth,
    calibrations,
    origins,
    wavelength_um,
    *,
    size,
    emission_center,
    effective_radius,
    peak,
    psf_sigma_pixels,
    intrinsic_dispersion_kms,
    clump,
    resolution,
    detector_resolution,
    spectral_samples,
    chunk_nodes,
    integrate_gaussian=False,
):
    """One deterministic midpoint integral; flux arrays remain float64."""
    from scipy.ndimage import gaussian_filter

    q = resolution
    blur_grid = psf_sigma_pixels and not integrate_gaussian
    qdet = detector_resolution if blur_grid else 1
    pad = int(np.ceil(6 * psf_sigma_pixels)) + 1 if blur_grid else 0
    if integrate_gaussian:
        # Bound the space used by node-by-detector-pixel integration weights.
        chunk_nodes = min(chunk_nodes, max(1, 262144 // size))
    width = size + 2 * pad
    edges = np.arange(width * qdet + 1, dtype=float) / qdet - pad - 0.5
    detector = {p: np.zeros((width * qdet, width * qdet), dtype=float) for p in PUPILS}
    image = np.zeros((size, size), dtype=float)
    if intrinsic_dispersion_kms:
        nodes, weights = np.polynomial.hermite.hermgauss(spectral_samples)
        velocities = np.sqrt(2) * intrinsic_dispersion_kms * nodes
        weights = weights / np.sqrt(np.pi)
    else:
        velocities, weights = np.array([0.0]), np.array([1.0])
    axis = (np.arange(size * q, dtype=float) + 0.5) / q - 0.5
    rows = max(1, chunk_nodes // len(axis))
    wave_min, wave_max = np.inf, -np.inf
    for first in range(0, len(axis), rows):
        xx, yy = np.meshgrid(axis, axis[first : first + rows], indexing="xy")
        x, y = xx.ravel(), yy.ravel()
        flux = _brightness(x, y, truth, emission_center, effective_radius, peak, clump) / (q * q)
        indices = np.floor(y + 0.5).astype(int) * size + np.floor(x + 0.5).astype(int)
        image += np.bincount(indices, weights=flux, minlength=size * size).reshape(size, size)
        velocity = arctan_velocity(x, y, truth)
        for dv, weight in zip(velocities, weights):
            wavelength = wavelength_um * (1 + (velocity + dv) / C_KMS)
            wave_min, wave_max = (
                min(wave_min, float(wavelength.min())),
                max(wave_max, float(wavelength.max())),
            )
            if wavelength.min() <= 0:
                raise ValueError("Injected velocity gives a nonpositive wavelength.")
            for pupil in PUPILS:
                # Freeze field terms at (1024,1024); source position is added
                # separately so this matches the legacy stack calibration frame.
                gx, gy = calibrations[pupil].project(1024.0, 1024.0, wavelength)
                gx = x + origins[pupil][0] - truth.get(f"image.{pupil}.dx", 0.0) + gx - 1024.0
                gy = y + origins[pupil][1] - truth.get(f"image.{pupil}.dy", 0.0) + gy - 1024.0
                if integrate_gaussian:
                    # Exact separable integral at each projected quadrature node.
                    # Preserve the flux lost through the edges of the detector.
                    px = _pixel_weights(gx, edges, psf_sigma_pixels)
                    py = _pixel_weights(gy, edges, psf_sigma_pixels)
                    detector[pupil] += py.T @ (px * (flux * weight)[:, None])
                else:
                    detector[pupil] += np.histogram2d(gy, gx, bins=(edges, edges), weights=flux * weight)[0]
    result = {"image": image}
    for pupil, array in detector.items():
        if blur_grid:
            # Flux is blurred in the detector plane BEFORE integration into
            # detector pixels. The padding permits outside PSF flux to enter.
            array = gaussian_filter(array, psf_sigma_pixels * qdet, mode="constant", cval=0.0, truncate=6.0)
        array = array.reshape(width, qdet, width, qdet).sum((1, 3))
        result[f"noiseless_{pupil}"] = array[pad : pad + size, pad : pad + size].copy()
    result["wavelength_range_um"] = [wave_min, wave_max]
    return result


def _difference(first, second, noise):
    return float(
        sum(
            np.sum(((first[f"noiseless_{p}"] - second[f"noiseless_{p}"]) / sigma) ** 2)
            for p, sigma in zip(PUPILS, noise)
        )
    )


def _array_summary(rendered):
    source_flux = float(rendered["image"].sum())
    summaries = {}
    for pupil in PUPILS:
        data = rendered[f"noiseless_{pupil}"]
        yy, xx = np.indices(data.shape, dtype=float)
        flux = float(data.sum())
        summaries[pupil] = dict(
            flux=flux,
            retained_fraction=flux / source_flux,
            centroid_xy=None
            if flux <= 0
            else [float((xx * data).sum() / flux), float((yy * data).sum() / flux)],
        )
    return dict(source_flux=source_flux, detector=summaries)


def render_clean(
    truth,
    calibrations,
    cutout_origins,
    wavelength_um,
    *,
    size,
    emission_center,
    effective_radius,
    peak,
    noise_sigma,
    psf_sigma_pixels=0.0,
    intrinsic_dispersion_kms=0.0,
    clump=None,
    resolution=8,
    max_resolution=128,
    convergence_tolerance=0.01,
    convergence_noise_sigma=None,
    detector_resolution=4,
    max_detector_resolution=32,
    spectral_samples=5,
    max_spectral_samples=33,
    chunk_nodes=262144,
    integrate_gaussian=False,
):
    """Render clean stacks and report independently checked numerical limits.

    ``calibrations`` maps R/C to objects implementing ``project(x,y,lambda)``;
    ``cutout_origins`` contains the exact legacy source-frame cutout origins.
    The returned clean arrays are independent of noise seeds and may be cached.

    A clump is ``{'center': (x,y), 'sigma': pixels, 'flux_fraction': f}``.
    Its fraction is defined using the untruncated analytic total light; the
    finite source stamp can truncate either component. Noise is NOT generated.

    Convergence requires squared image differences summed over BOTH grisms,
    divided by the supplied noise variances, below ``convergence_tolerance``.
    An unresolved case is returned with ``converged=False``, never relabeled as
    a valid recovery trial. Noiseless mocks need an explicit positive
    ``convergence_noise_sigma`` describing their intended noisy experiment.
    """
    size, center, clump, noise = _validate(
        truth,
        size,
        emission_center,
        effective_radius,
        peak,
        psf_sigma_pixels,
        intrinsic_dispersion_kms,
        clump,
        noise_sigma,
        convergence_noise_sigma,
    )
    if integrate_gaussian and not psf_sigma_pixels:
        raise ValueError("Analytic Gaussian integration requires positive psf_sigma_pixels.")
    if not np.isfinite(wavelength_um) or wavelength_um <= 0:
        raise ValueError("wavelength_um must be positive and finite.")
    if not np.isfinite(convergence_tolerance) or convergence_tolerance <= 0:
        raise ValueError("convergence_tolerance must be positive and finite.")
    settings = dict(
        resolution=resolution,
        max_resolution=max_resolution,
        detector_resolution=detector_resolution,
        max_detector_resolution=max_detector_resolution,
        spectral_samples=spectral_samples,
        max_spectral_samples=max_spectral_samples,
        chunk_nodes=chunk_nodes,
    )
    settings = {key: _positive_integer(value, key) for key, value in settings.items()}
    for low, high in (
        ("resolution", "max_resolution"),
        ("detector_resolution", "max_detector_resolution"),
        ("spectral_samples", "max_spectral_samples"),
    ):
        if settings[high] < settings[low]:
            raise ValueError(f"{high} must be >= {low}.")
    origins = {}
    for p in PUPILS:
        if p not in calibrations or not callable(getattr(calibrations[p], "project", None)):
            raise ValueError("Supply R and C trace calibration objects.")
        origins[p] = np.asarray(cutout_origins[p], dtype=float)
        if origins[p].shape != (2,) or not np.isfinite(origins[p]).all():
            raise ValueError("Each cutout origin must contain two finite pixels.")
    common = dict(
        size=size,
        emission_center=center,
        effective_radius=float(effective_radius),
        peak=float(peak),
        psf_sigma_pixels=float(psf_sigma_pixels),
        intrinsic_dispersion_kms=float(intrinsic_dispersion_kms),
        clump=clump,
        chunk_nodes=settings["chunk_nodes"],
        integrate_gaussian=integrate_gaussian,
    )
    q = settings["resolution"]
    d = settings["detector_resolution"] if psf_sigma_pixels and not integrate_gaussian else 1
    n = settings["spectral_samples"] if intrinsic_dispersion_kms else 1
    history = []

    def evaluate(q, d, n, axis, previous=None):
        value = _render_at(
            truth,
            calibrations,
            origins,
            wavelength_um,
            resolution=q,
            detector_resolution=d,
            spectral_samples=n,
            **common,
        )
        delta = None if previous is None else _difference(value, previous, noise)
        history.append(
            dict(
                axis=axis,
                resolution=q,
                detector_resolution=d,
                spectral_samples=n,
                delta_noise_squared=delta,
                **_array_summary(value),
            )
        )
        return value, delta

    current, _ = evaluate(q, d, n, "initial")
    spatial_ok, detector_ok, spectral_ok = (
        False,
        integrate_gaussian or not bool(psf_sigma_pixels),
        not bool(intrinsic_dispersion_kms),
    )
    previous_q = None
    while q < settings["max_resolution"]:
        previous_q, q = q, min(q * 2, settings["max_resolution"])
        current, delta = evaluate(q, d, n, "spatial", current)
        spatial_ok = delta < convergence_tolerance
        if spatial_ok:
            break
    previous_d = None
    while psf_sigma_pixels and not integrate_gaussian and d < settings["max_detector_resolution"]:
        previous_d, d = d, min(d * 2, settings["max_detector_resolution"])
        current, delta = evaluate(q, d, n, "detector", current)
        detector_ok = delta < convergence_tolerance
        if detector_ok:
            break
    changed_spectral = False
    while intrinsic_dispersion_kms and n < settings["max_spectral_samples"]:
        n = min(2 * n - 1 if n > 1 else 3, settings["max_spectral_samples"])
        current, delta = evaluate(q, d, n, "spectral", current)
        changed_spectral = True
        spectral_ok = delta < convergence_tolerance
        if spectral_ok:
            break
    # Changing later quadratures can expose a spatial error hidden by the old
    # response. Recheck each earlier axis with every other final setting fixed.
    if previous_q is not None and (previous_d is not None or changed_spectral):
        lower, _ = evaluate(previous_q, d, n, "spatial_recheck_lower")
        delta = _difference(current, lower, noise)
        history.append(
            dict(
                axis="spatial_recheck",
                resolution=q,
                detector_resolution=d,
                spectral_samples=n,
                delta_noise_squared=delta,
            )
        )
        spatial_ok = delta < convergence_tolerance
    if previous_d is not None and changed_spectral:
        lower, _ = evaluate(q, previous_d, n, "detector_recheck_lower")
        delta = _difference(current, lower, noise)
        history.append(
            dict(
                axis="detector_recheck",
                resolution=q,
                detector_resolution=d,
                spectral_samples=n,
                delta_noise_squared=delta,
            )
        )
        detector_ok = delta < convergence_tolerance
    yy, xx = np.indices((size, size), dtype=float)
    current["velocity_los"] = arctan_velocity(xx, yy, truth)
    summaries = _array_summary(current)
    current["metadata"] = dict(
        renderer="integrated_gaussian_v1" if integrate_gaussian else "independent_numpy_quadrature_v1",
        source_domain_pixels=[-0.5, size - 0.5],
        source_truncation="Continuous emission is zero outside the square source stamp.",
        field_anchor_detector_xy=[1024.0, 1024.0],
        cutout_origins={p: origins[p].tolist() for p in PUPILS},
        registration_convention="Detector position = source + cutout_origin - fitted_offset + physical_trace_displacement",
        pixel_integration=(
            "Midpoint source quadrature with analytic Gaussian integrals over pixel edges j +/- 0.5"
            if integrate_gaussian
            else "Midpoint source quadrature and NumPy detector histograms; pixel edges j +/- 0.5"
        ),
        psf={
            "kind": "none" if psf_sigma_pixels == 0 else "prescribed Gaussian",
            **({"analytic_pixels": True} if integrate_gaussian else {}),
            "sigma_pixels": float(psf_sigma_pixels),
            "ordering": "Detector-plane convolution before pixel integration; noise added by caller afterwards",
        },
        intrinsic_dispersion_kms=float(intrinsic_dispersion_kms),
        emission_center=center.tolist(),
        clump=clump,
        wavelength_range_um=current.pop("wavelength_range_um"),
        source_flux=summaries["source_flux"],
        detector=summaries["detector"],
        code_sha256={str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        calibration_sha256={p: dict(getattr(calibrations[p], "provenance", {})) for p in PUPILS},
        convergence=dict(
            converged=bool(spatial_ok and detector_ok and spectral_ok),
            spatial_converged=bool(spatial_ok),
            detector_converged=bool(detector_ok),
            spectral_converged=bool(spectral_ok),
            resolution=q,
            detector_resolution=d,
            spectral_samples=n,
            noise_sigma_reference=noise.tolist(),
            tolerance=float(convergence_tolerance),
            history=history,
        ),
    )
    return current


def render_mock(generator, truth, **kwargs):
    """Adapter from detector geometry to an independent clean renderer.

    The geometry supplies metadata and the derived cutout origins.
    Its inverse closures are evaluated AFTER rendering, solely to report the
    polynomial-versus-interpolation calibration discrepancy. They never alter
    generated coordinates, emission, or flux.
    """
    from . import grism

    config = generator.config
    summary = config["summary"]
    origins = generator.origins
    calibrations = {}
    for pupil in PUPILS:
        module = config["image"][pupil]["module"]
        paths = grism.calibration_paths(module, pupil, summary["filter"])
        _, trace, dispersion = grism.load_nircam_wfss_model(pupil, module, summary["filter"])
        calibrations[pupil] = grism.TraceCalibration(
            pupil, module, trace, dispersion, {str(p): _sha(p) for p in paths}
        )
    wavelength = float(summary["lambda_rest"]) * (1 + float(summary["z"]))
    rendered = render_clean(truth, calibrations, origins, wavelength, **kwargs)
    # This is a read-only diagnostic, not a mapping used by the renderer.
    import torch

    lo, hi = rendered["metadata"]["wavelength_range_um"]
    waves = np.linspace(lo, hi, 257)
    diagnostics = {}
    for pupil in PUPILS:
        inputs = torch.as_tensor(waves, dtype=torch.float32, device=generator.device)
        with torch.no_grad():
            inverse = generator.fwd_models[pupil](torch.zeros_like(inputs), torch.zeros_like(inputs), inputs)
        legacy = -np.stack([v.detach().cpu().numpy() for v in inverse], axis=-1)
        direct = np.stack(calibrations[pupil].project(1024.0, 1024.0, waves), axis=-1) - 1024.0
        difference = direct - legacy
        diagnostics[pupil] = dict(
            max_abs_displacement_pixels=np.max(np.abs(difference), axis=0).tolist(),
            rms_displacement_pixels=np.sqrt(np.mean(difference**2, axis=0)).tolist(),
            samples=len(waves),
        )
    rendered["metadata"]["legacy_interpolation_discrepancy"] = diagnostics
    path = Path(grism.__file__).resolve()
    rendered["metadata"]["code_sha256"][str(path)] = _sha(path)
    return rendered


@dataclass
class _Geometry:
    """Detector metadata shared by the two simulation paths."""

    config: dict
    wavelength: object
    fwd_models: dict
    origins: dict
    device: str = "cpu"


def _geometry(config):
    import torch

    from .grism import get_grism_model_torch, load_nircam_wfss_model

    summary = config["summary"]
    radius = summary["r_fit"]
    center = torch.tensor(float(radius))
    wavelength = torch.tensor([summary["lambda_rest"]]) * (1 + summary["z"])
    forward, origins = {}, {}
    for pupil in PUPILS:
        module = config["image"][pupil]["module"]
        _, trace, dispersion = load_nircam_wfss_model(pupil, module, summary["filter"])
        forward[pupil] = get_grism_model_torch(
            trace, dispersion, pupil, 1024, 1024, direction="forward", device="cpu"
        )
        x, y = forward[pupil](center, center, wavelength)
        origins[pupil] = (int(x) - radius, int(y) - radius)
    return _Geometry(config, wavelength, forward, origins)


def _pixel_render(geometry, truth, image, sigma_v):
    """Deposit a pixel-centered disk with optional seven-node line broadening."""
    import torch

    from .kinematics import arctangent_disk_velocity_model, deposit_bilinear

    height, width = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
    )
    params = {
        key.removeprefix("velocity."): torch.tensor(value, dtype=torch.float32)
        for key, value in truth.items()
        if key.startswith("velocity.")
    }
    vz = arctangent_disk_velocity_model(xx, yy, **params)
    nodes = np.linspace(-3.0, 3.0, 7) if sigma_v else np.array([0.0])
    weights = np.exp(-0.5 * nodes**2)
    weights /= weights.sum()
    zeros = torch.zeros_like(xx)
    intensity = torch.as_tensor(image, dtype=torch.float32)
    clean = []
    for pupil in PUPILS:
        ox, oy = geometry.origins[pupil]
        x = xx + ox - truth[f"image.{pupil}.dx"]
        y = yy + oy - truth[f"image.{pupil}.dy"]
        mock = torch.zeros_like(xx)
        for dv, weight in zip(nodes * float(sigma_v), weights):
            wave = geometry.wavelength * (1.0 + (vz + float(dv)) / C_KMS)
            dx, dy = geometry.fwd_models[pupil](zeros, zeros, wave)
            mock += deposit_bilinear(x - dx, y - dy, intensity * float(weight), (0, 0, width, height))
        clean.append(mock.numpy())
    return clean, vz.numpy()


def make_mock(
    directory,
    *,
    velocity=200.0,
    turnover=5.0,
    inclination=60.0,
    pa=35.0,
    center=(40.3, 40.7),
    effective_radius=6.0,
    peak=1.0,
    noise_sigma=0.02,
    seed=42,
    overwrite=False,
    module="B",
    filter_name="F444W",
    redshift=1.1231,
    rest_wavelength=1.875,
    size=81,
    renderer="legacy",
    emission_center=None,
    r_offset=(0.0, 0.0),
    psf_sigma_pixels=0.0,
    intrinsic_dispersion_kms=0.0,
    clump=None,
    noise_correlation_sigma_pixels=0.0,
    rendering_resolution=8,
    rendering_max_resolution=128,
    rendering_tolerance=0.01,
    convergence_noise_sigma=None,
    relative_paths=False,
):
    """Save a known galaxy dispersed into R and C, plus reproducible truth.

    Parameters
    ----------
    directory : path-like
        One experiment folder. Inputs go into ``inputs/ID9000001``; truth is
        recorded in ``truth.json`` and ``truth.npz``. Real source files are
        never read or edited. Only the installed grism calibration is needed.
    velocity : float
        True deprojected asymptotic speed V_inf, in km/s. Set zero for a null.
    turnover, effective_radius : float
        Arctangent turnover radius and emission half-light radius, in pixels.
    inclination, pa : float
        Inclination and cutout major-axis orientation, in degrees. The smooth
        thin disk has projected axis ratio cos(inclination).
    center : pair of floats
        Kinematic center in zero-based source pixels. ``emission_center=None``
        uses this center for the brightness profile as in older experiments.
    peak : float
        Continuous central surface brightness. With a subpixel center, the
        brightest sampled source pixel can be slightly below this value.
    noise_sigma : float or (float, float)
        Known marginal per-pixel noise standard deviation, equal in both grisms
        or supplied as (R,C). Zero produces a noiseless residual diagnostic.
        ``noise_correlation_sigma_pixels>0`` convolves independent padded white
        fields with a Gaussian kernel, normalized to the requested variance.
    seed : int
        Seed for independent R and C noise. Geometry is independent of seed.
    overwrite : bool
        Replace only an existing experiment created by this function, including
        its previous recovery runs. Generation is validated before replacement.
    relative_paths : bool
        Write FITS names relative to the source configuration when the mock
        directory will move. The default keeps absolute paths.
    module, filter_name, redshift, rest_wavelength : str or float
        Calibration and line wavelength settings; wavelength is in microns.
        Defaults describe a synthetic Pa-alpha observation at redshift 1.1231.
    size : odd int
        Side length of the source and grism cutouts. The default is 81 pixels.
    renderer : {'legacy', 'quadrature', 'integrated'}
        The integrated option uses independent source quadrature and the
        analytic Gaussian probability over each detector pixel.
        Legacy preserves the original pixel-center deposition. Quadrature uses
        a separate continuous-source renderer with detector pixel integration
        and convergence checks; it never calls the fitter's velocity/deposition.
    emission_center, r_offset : pair of floats
        Separate brightness center and injected R registration. C remains zero.
    psf_sigma_pixels, intrinsic_dispersion_kms : float
        Circular Gaussian detector PSF width and Gaussian intrinsic line width.
        Both quadrature and integrated rendering support a PSF. The integrated
        renderer requires a positive PSF width. Set the recovery PSF separately.
    clump : dict or None
        Quadrature and integrated rendering accept a circular Gaussian clump
        with center=(x,y), sigma in pixels and flux_fraction in [0,1). It
        shares the injected disk velocity field.
    rendering_resolution, rendering_max_resolution : int
        Initial and maximum quadrature resolution, doubled during convergence.
    rendering_tolerance : float
        Renderer numerical error threshold in units of input-noise variance.
    convergence_noise_sigma : positive float or R/C pair, optional
        Reference noise for numerical convergence. Defaults to the supplied
        positive noise, or .02 in a noiseless grism. This is recorded separately
        and never adds noise. Resampled realizations retain this reference.

    Returns
    -------
    MockData
        Saved paths, truth parameters and generation metadata. No optimizer or
        MCMC is run. Recovery must construct a fresh fitter with explicit starts.

    Notes
    -----
    Both renderers use the notebook's detector-center calibration convention.
    The legacy path calls the pixel renderer with an explicit clean
    map. Two pixel interpolations are not exact inverses: neither renderer is
    guaranteed to minimize the notebook's rectified R-C residual at truth.
    """
    import torch
    from astropy.io import fits

    values = np.asarray(
        [
            velocity,
            turnover,
            inclination,
            pa,
            effective_radius,
            peak,
            redshift,
            rest_wavelength,
            psf_sigma_pixels,
            intrinsic_dispersion_kms,
            noise_correlation_sigma_pixels,
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("All numerical simulation settings must be finite.")
    sigmas = _noise_pair(noise_sigma)
    if velocity < 0 or turnover <= 0 or effective_radius <= 0 or peak <= 0:
        raise ValueError("Velocity/noise must be nonnegative; radii and peak must be positive.")
    if min(psf_sigma_pixels, intrinsic_dispersion_kms, noise_correlation_sigma_pixels) < 0:
        raise ValueError("PSF, line width, and noise correlation must be nonnegative.")
    if renderer not in ("legacy", "quadrature", "integrated"):
        raise ValueError("renderer must be 'legacy', 'quadrature' or 'integrated'.")
    if renderer == "legacy" and (psf_sigma_pixels or clump is not None):
        raise ValueError("PSF and clump settings require renderer='quadrature' or 'integrated'.")
    if not 5 <= inclination <= 85:
        raise ValueError("Use an inclination from 5 to 85 degrees, matching the current fitter.")
    if redshift <= -1 or rest_wavelength <= 0:
        raise ValueError("The systemic observed wavelength must be positive.")
    if isinstance(size, bool) or int(size) != size or size < 9 or size % 2 != 1:
        raise ValueError("size must be an odd integer of at least nine pixels.")
    seed = _validate_seed(seed)
    center = np.asarray(center, dtype=float)
    if (
        center.shape != (2,)
        or not np.isfinite(center).all()
        or np.any(center < 0)
        or np.any(center > size - 1)
    ):
        raise ValueError("center must contain two finite coordinates inside the source image.")
    emission_center = np.asarray(center if emission_center is None else emission_center, dtype=float)
    if (
        emission_center.shape != (2,)
        or not np.isfinite(emission_center).all()
        or np.any(emission_center < 0)
        or np.any(emission_center > size - 1)
    ):
        raise ValueError("emission_center must contain two finite coordinates inside the source image.")
    r_offset = np.asarray(r_offset, dtype=float)
    if r_offset.shape != (2,) or not np.isfinite(r_offset).all():
        raise ValueError("r_offset must contain two finite pixel offsets.")
    reference_noise = (
        _noise_pair(convergence_noise_sigma)
        if convergence_noise_sigma is not None
        else np.where(sigmas > 0, sigmas, 0.02)
    )
    if np.any(reference_noise <= 0):
        raise ValueError("convergence_noise_sigma must be positive.")
    if module not in ("A", "B"):
        raise ValueError("module must be 'A' or 'B'.")
    directory = _check_destination(directory, overwrite)
    size, seed = int(size), int(seed)
    angle, inc = np.deg2rad([pa % 360.0, inclination])
    truth = {
        "velocity.V_rot": float(velocity),
        "velocity.R_v": float(turnover),
        "velocity.x0_v": float(center[0]),
        "velocity.y0_v": float(center[1]),
        "velocity.theta_v": float(angle),
        "velocity.inc_v": float(inc),
        "velocity.v_sys": 0.0,
        "image.R.dx": float(r_offset[0]),
        "image.R.dy": float(r_offset[1]),
        "image.C.dx": 0.0,
        "image.C.dy": 0.0,
    }

    yy, xx = np.indices((size, size), dtype=float)
    dx, dy = xx - emission_center[0], yy - emission_center[1]
    major = np.cos(angle) * dx + np.sin(angle) * dy
    minor = -np.sin(angle) * dx + np.cos(angle) * dy
    radius = np.hypot(major, minor / np.cos(inc))
    image = (float(peak) * np.exp(-1.67834699001666 * radius / effective_radius)).astype(np.float32)
    summary = dict(
        name=f"ID{SOURCE_ID}",
        ra=0.0,
        dec=0.0,
        z=float(redshift),
        lambda_rest=float(rest_wavelength),
        filter=filter_name,
        mode="kinematics",
        r_fit=(size - 1) // 2,
        unit="pix",
    )
    source_final = Path(".") if relative_paths else directory / "inputs" / f"ID{SOURCE_ID}"
    source_config = {
        "summary": summary,
        "image": {
            p: dict(module=module, path=[str(source_final / f"{p}.fits"), 0], dx=0.0, dy=0.0)
            for p in ("R", "C")
        },
    }
    if "GRISM_CAL_DIR" not in os.environ and (REPO.parent / "grism_cal").is_dir():
        os.environ["GRISM_CAL_DIR"] = str(REPO.parent / "grism_cal")

    # Build in temporary storage: bad calibration or settings cannot destroy a
    # previously completed experiment, even when overwrite=True was requested.
    with tempfile.TemporaryDirectory(prefix="dingo_simulation_") as temporary:
        stage = Path(temporary)
        source = stage / "inputs" / f"ID{SOURCE_ID}"
        source.mkdir(parents=True)
        config_path = source / "config_kinematics.yaml"
        config_path.write_text(yaml.safe_dump(source_config, sort_keys=False))
        # Bound CPU threads during generation, then restore the user's setting.
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(min(old_threads, 4))
            generator = _geometry(source_config)
            if renderer == "legacy":
                clean, velocity_los = _pixel_render(generator, truth, image, intrinsic_dispersion_kms)
                rendering = dict(
                    renderer="legacy",
                    spatial_rule="pixel-center bilinear deposition",
                    convergence=dict(converged=None, reason="legacy discretization; no refinement test"),
                    spectral_samples=7 if intrinsic_dispersion_kms else 1,
                )
            else:
                rendered = render_mock(
                    generator,
                    truth,
                    size=size,
                    emission_center=emission_center,
                    effective_radius=effective_radius,
                    peak=peak,
                    noise_sigma=sigmas,
                    psf_sigma_pixels=psf_sigma_pixels,
                    intrinsic_dispersion_kms=intrinsic_dispersion_kms,
                    clump=clump,
                    resolution=rendering_resolution,
                    max_resolution=rendering_max_resolution,
                    convergence_tolerance=rendering_tolerance,
                    convergence_noise_sigma=reference_noise,
                    integrate_gaussian=renderer == "integrated",
                )
                image, velocity_los = rendered["image"], rendered["velocity_los"]
                clean = [rendered[f"noiseless_{p}"] for p in ("R", "C")]
                rendering = rendered["metadata"]
                if np.all(sigmas > 0):
                    rendering = _reassess_rendering_noise(rendering, sigmas)
            noisy, noise_record = _noise_images(clean, sigmas, seed, noise_correlation_sigma_pixels)
        finally:
            torch.set_num_threads(old_threads)
        if not all(np.isfinite(a).all() for a in [image, velocity_los, *clean, *noisy]):
            raise ValueError("The requested simulation produced nonfinite pixels.")
        fits.writeto(source / "image.fits", image, overwrite=True)
        for pupil, array in zip(("R", "C"), noisy):
            fits.writeto(source / f"{pupil}.fits", array, overwrite=True)
        np.savez_compressed(
            stage / "truth.npz",
            image=image,
            velocity_los=velocity_los,
            noiseless_R=clean[0],
            noiseless_C=clean[1],
        )
        clump_record = (
            None
            if clump is None
            else dict(
                center=np.asarray(clump["center"], dtype=float).tolist(),
                sigma=float(clump["sigma"]),
                flux_fraction=float(clump["flux_fraction"]),
            )
        )
        settings = dict(
            velocity=float(velocity),
            turnover=float(turnover),
            inclination=float(inclination),
            pa=float(pa),
            center=center.tolist(),
            effective_radius=float(effective_radius),
            peak=float(peak),
            noise_sigma=_noise_value(sigmas),
            seed=seed,
            module=module,
            filter_name=filter_name,
            redshift=float(redshift),
            rest_wavelength=float(rest_wavelength),
            size=size,
            renderer=renderer,
            emission_center=emission_center.tolist(),
            r_offset=r_offset.tolist(),
            psf_sigma_pixels=float(psf_sigma_pixels),
            intrinsic_dispersion_kms=float(intrinsic_dispersion_kms),
            clump=clump_record,
            noise_correlation_sigma_pixels=float(noise_correlation_sigma_pixels),
            rendering_resolution=int(rendering_resolution),
            rendering_max_resolution=int(rendering_max_resolution),
            rendering_tolerance=float(rendering_tolerance),
            convergence_noise_sigma=_noise_value(reference_noise),
        )
        record = dict(
            schema=SCHEMA,
            source_id=SOURCE_ID,
            created_utc=datetime.now(timezone.utc).isoformat(),
            truth=truth,
            size=size,
            effective_radius=float(effective_radius),
            peak=float(peak),
            noise_sigma=_noise_value(sigmas),
            seed=seed,
            morphology="exponential thin disk" + (" plus Gaussian clump" if clump else ""),
            emission_center=emission_center.tolist(),
            axis_ratio=float(np.cos(inc)),
            intrinsic_dispersion_kms=float(intrinsic_dispersion_kms),
            psf="none" if not psf_sigma_pixels else "circular Gaussian detector kernel",
            psf_sigma_pixels=float(psf_sigma_pixels),
            renderer=renderer,
            noise=noise_record,
            rendering=rendering,
            generation_settings=settings,
            generation_provenance=_provenance(module, filter_name),
            instrument=summary | {"module": module},
            source_flux=float(image.sum(dtype=np.float64)),
            flux_retained={
                p: float(a.sum(dtype=np.float64) / image.sum(dtype=np.float64))
                for p, a in zip(("R", "C"), clean)
            },
            input_sha256={p.name: _sha(p) for p in sorted(source.iterdir())},
            truth_npz_sha256=_sha(stage / "truth.npz"),
            note="Controlled same-calibration simulation; no real source pixels. "
            "Detector-center trace convention matches the notebook. "
            "Finite-pixel dispersion and rectification are not exact image inverses.",
        )
        (stage / "truth.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        # Recheck the marker just before replacing an existing experiment.
        _check_destination(directory, overwrite)
        directory.parent.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            shutil.rmtree(directory)
        shutil.copytree(stage, directory)
    return load_mock(directory)


def resample_mock(
    mock, directory, *, seed, noise_sigma=None, noise_correlation_sigma_pixels=None, overwrite=False
):
    """Save another noise realization without recomputing the clean renderer.

    The original experiment is verified and preserved. Source emission,
    velocity, and noiseless grisms are copied byte-for-byte in truth.npz; only
    noisy R/C inputs, output paths, noise metadata, and their hashes change.
    Numerical rendering convergence retains its original reference/history and
    is conservatively reassessed against any changed noise variance. A zero
    variance has no noise-relative convergence claim. No clean images change.
    """
    import torch
    from astropy.io import fits

    mock = load_mock(mock.directory if isinstance(mock, MockData) else mock)
    destination = _check_destination(directory, overwrite)
    if (
        destination == mock.directory
        or destination in mock.directory.parents
        or mock.directory in destination.parents
    ):
        raise ValueError("A noise realization must use a separate, nonnested experiment folder.")
    seed = _validate_seed(seed)
    sigmas = _noise_pair(mock.metadata["noise_sigma"] if noise_sigma is None else noise_sigma)
    correlation = (
        mock.metadata.get("noise", {}).get("correlation_sigma_pixels", 0.0)
        if noise_correlation_sigma_pixels is None
        else noise_correlation_sigma_pixels
    )
    with np.load(mock.directory / "truth.npz", allow_pickle=False) as arrays:
        clean = [arrays[f"noiseless_{p}"].copy() for p in ("R", "C")]
    noisy, noise_record = _noise_images(clean, sigmas, seed, correlation)
    if not all(np.isfinite(a).all() for a in noisy):
        raise ValueError("The requested noise produced nonfinite pixels.")
    original_source = mock.data_dir / f"ID{mock.source_id}"
    config = yaml.safe_load((original_source / "config_kinematics.yaml").read_text())
    final_source = destination / "inputs" / f"ID{mock.source_id}"
    for pupil in ("R", "C"):
        config["image"][pupil]["path"] = [str(final_source / f"{pupil}.fits"), 0]
    with tempfile.TemporaryDirectory(prefix="dingo_noise_realization_") as temporary:
        stage = Path(temporary)
        source = stage / "inputs" / f"ID{mock.source_id}"
        source.mkdir(parents=True)
        shutil.copy2(original_source / "image.fits", source / "image.fits")
        shutil.copy2(mock.directory / "truth.npz", stage / "truth.npz")
        for pupil, array in zip(("R", "C"), noisy):
            fits.writeto(source / f"{pupil}.fits", array)
        (source / "config_kinematics.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        record = dict(mock.metadata)
        record.update(
            created_utc=datetime.now(timezone.utc).isoformat(),
            seed=seed,
            noise_sigma=_noise_value(sigmas),
            noise=noise_record,
            input_sha256={p.name: _sha(p) for p in sorted(source.iterdir())},
            truth_npz_sha256=_sha(stage / "truth.npz"),
            resampled_from=dict(
                directory=str(mock.directory),
                truth_npz_sha256=mock.metadata["truth_npz_sha256"],
                input_sha256=mock.metadata["input_sha256"],
            ),
            noise_generation_provenance=dict(
                code_sha256={"dingo/simulation.py": _sha(__file__)},
                python=sys.version.split()[0],
                numpy=np.__version__,
                torch=torch.__version__,
            ),
        )
        if "rendering" in record:
            record["rendering"] = _reassess_rendering_noise(record["rendering"], sigmas)
        if "generation_settings" in record:
            record["generation_settings"] = dict(
                record["generation_settings"],
                seed=seed,
                noise_sigma=_noise_value(sigmas),
                noise_correlation_sigma_pixels=float(correlation),
            )
        (stage / "truth.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        _check_destination(destination, overwrite)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(stage, destination)
    return load_mock(destination)
