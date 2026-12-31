"""Profile a nonnegative emission map or jointly fit a Sérsic profile and kinematics."""

import time

import numpy as np
import torch


def _design_matrix(experiment, theta):
    """Construct the two sparse projection operators stacked by row.

    Empirical and integrated profiles are centered on the projected subpixels.
    Otherwise use bilinear deposition.

    With a source footprint (``support_index``) only those map pixels get a
    column. With a PSF (``psf_operator``) each grism block is blurred by the
    same kernel that the model's torch prediction uses. With sub-pixel points
    (``subpixel_offsets``) each map pixel is deposited from every point with an
    equal share of its flux, as in the torch prediction. With a coarse map
    (``map_basis``, which is already zero outside any footprint) the columns are
    its nodes instead of map pixels. Models without these attributes keep the
    historical full-canvas, single-point, no-PSF operator.
    """
    from scipy.sparse import coo_matrix, vstack

    point = np.asarray(theta, dtype=float)
    if point.shape != (len(experiment.param_names),) or not np.isfinite(experiment.log_prior(point)):
        raise ValueError("theta must contain the model's parameters within their stated bounds.")
    height, width = experiment.shape
    count = height * width
    source_index = np.arange(count)
    support = getattr(experiment, "support_index", None)
    basis = getattr(experiment, "map_basis", None)
    psf = getattr(experiment, "psf_operator", None)
    offsets = getattr(experiment, "subpixel_offsets", None)
    matrices = []
    with torch.no_grad():
        point_sets = (
            [experiment.mapping_coordinates(point)]
            if offsets is None
            else [experiment.mapping_coordinates(point, offset) for offset in offsets]
        )
    response = getattr(experiment, "response", None)
    if response is not None:
        source = source_index if support is None else support
        for pupil in "RC":
            block = response.sparse(point_sets, pupil, source)
            if basis is not None:
                block = (block @ basis[source]).tocsr()
            matrices.append(block)
        return vstack(matrices).tocsr()
    share = 1.0 / len(point_sets)
    for pupil in ("R", "C"):
        rows, columns, weights = [], [], []
        for coordinates in point_sets:
            x, y = (a.detach().cpu().numpy().ravel().astype(float) for a in coordinates[pupil])
            ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = x - ix, y - iy
            for dx in (0, 1):
                for dy in (0, 1):
                    col, row = ix + dx, iy + dy
                    valid = (col >= 0) & (col < width) & (row >= 0) & (row < height)
                    weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
                    rows.append((row[valid] * width + col[valid]))
                    columns.append(source_index[valid])
                    weights.append(weight[valid] if share == 1.0 else share * weight[valid])
        block = coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))), shape=(count, count)
        ).tocsr()
        if basis is not None:
            block = (block @ basis).tocsr()
        elif support is not None:
            block = block[:, support]
        if psf is not None:
            block = (psf @ block).tocsr()
        matrices.append(block)
    return vstack(matrices).tocsr()


def _full_map(experiment, values):
    """Put fitted footprint amplitudes (or coarse-map node values) on the full canvas, zero elsewhere."""
    support = getattr(experiment, "support_index", None)
    basis = getattr(experiment, "map_basis", None)
    values = np.asarray(values)
    if basis is not None:
        return np.asarray(basis @ values).reshape(experiment.shape)
    if support is None:
        return values.reshape(experiment.shape)
    full = np.zeros(int(np.prod(experiment.shape)), dtype=values.dtype)
    full[support] = values
    return full.reshape(experiment.shape)


def _emission_mode(experiment):
    """Describe the free map and the instrument blur used in the solve."""
    radius = getattr(experiment, "support_radius", None)
    fraction = getattr(experiment, "support_light_fraction", None)
    sigma = getattr(experiment, "psf_sigma_pixels", 0.0)
    grid = getattr(experiment, "subpixel", 1)
    spacing = getattr(experiment, "map_spacing", None)
    response = getattr(experiment, "response", None)
    if (
        response is None
        and radius is None
        and fraction is None
        and not sigma
        and grid == 1
        and spacing is None
    ):
        return "independent nonnegative pixels on the full source canvas"
    where = (
        f"within {radius:g} pixels of the canvas centre"
        if radius is not None
        else f"on the image.fits pixels holding {fraction:g} of its light"
        if fraction is not None
        else "on the full source canvas"
    )
    blur = "no PSF" if not sigma else f"Gaussian PSF sigma {sigma:g} pixels"
    if response is not None:
        blur = (
            f"pixel-integrated Gaussian sigma {sigma:g} pixels"
            if response.info["kind"] == "integrated"
            else "empirical R/C spectral and spatial response"
        )
    deposit = "" if grid == 1 else f"; each pixel deposited from a {grid}x{grid} sub-pixel grid"
    if spacing is not None:
        nodes = experiment.map_basis.shape[1]
        return (
            f"nonnegative values on {nodes} nodes {spacing:g} pixels apart, bilinear fill-in, "
            f"{where}; {blur}{deposit}"
        )
    return f"independent nonnegative pixels {where}; {blur}{deposit}"


def _observations(experiment, noisy):
    """Flatten fixed input pixels, validity masks, and their noise scales.

    The image values are never remapped. Invalid pixels are omitted from the
    weighted solve rather than replaced by invented measurements. Injection
    tests retain their existing equal-noise and noiseless behavior.
    """
    if not noisy and not hasattr(experiment, "clean_data"):
        raise ValueError("Real-source inputs have no noiseless counterpart; use noisy=True.")
    data = experiment.data if noisy else experiment.clean_data
    arrays, masks, scales = [], [], []
    for pupil in ("R", "C"):
        pixels = data[pupil].detach().cpu().numpy().ravel().astype(float)
        valid = np.isfinite(pixels)
        if hasattr(experiment, "valid_by_pupil"):
            valid &= experiment.valid_by_pupil[pupil].detach().cpu().numpy().ravel().astype(bool)
        if not valid.any() and pupil in getattr(experiment, "grisms", "RC"):
            raise ValueError(f"Grism {pupil} has no valid input pixels.")
        if noisy:
            sigma = (
                experiment.sigma_by_pupil[pupil]
                if hasattr(experiment, "sigma_by_pupil")
                else experiment.sigma
            )
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("Use noisy=False when noise_sigma is zero; input noise must be positive.")
        else:
            sigma = 1.0
        arrays.append(pixels)
        masks.append(valid)
        scales.append(np.full(pixels.shape, float(sigma)))
    return np.concatenate(arrays), np.concatenate(masks), np.concatenate(scales)


def _prior_penalty(experiment, theta):
    """Optional differentiable penalty, including a configured inclination prior."""
    if hasattr(experiment, "prior_penalty"):
        return experiment.prior_penalty(theta)
    return torch.zeros((), dtype=theta.dtype, device=theta.device)


def profile_map(
    experiment, theta, *, noisy=True, tolerance=1e-8, max_iterations=100, max_linear_iterations=1000
):
    """Fit independent nonnegative source pixels at a specified velocity field.

    Parameters
    ----------
    experiment : ForwardExperiment or SourceModel
        Supplies calibrated coordinate mappings and original R/C input pixels.
        No injected or imaging-derived emission map is used in this solve.
        Sparse map solves use SciPy on the CPU; coordinate predictions can use
        the experiment's selected CPU or GPU device.
    theta : sequence of floats
        V_inf, turnover radius, PA in radians, R dx, R dy, followed by inclination
        in radians when fitted and then x,y when the center is free. C registration
        stays fixed. Any kinematic prior penalty is reported separately from the
        original-pixel chi squared.
    noisy : bool
        Fit the noisy inputs, or the saved noiseless R/C pair for a numerical
        consistency check. The noiseless score is SSE with no error-bar meaning.
    tolerance : float
        Requested bounded least-squares and inner LSMR convergence tolerance.
    max_iterations, max_linear_iterations : int
        Iteration limits for the bounded solver and its sparse linear solves.

    Returns
    -------
    dict
        Fitted ``emission``, ``predicted_R``, ``predicted_C``, raw ``sse``, noisy
        ``chi2`` if available, and explicit solver success/optimality fields.
        The fitted source map is a nuisance maximum, not a posterior draw.
    """
    experiment.validate_inputs()
    return _profile_map(
        experiment,
        theta,
        noisy=noisy,
        tolerance=tolerance,
        max_iterations=max_iterations,
        max_linear_iterations=max_linear_iterations,
    )


def _profile_map(
    experiment, theta, *, noisy=True, tolerance=1e-8, max_iterations=100, max_linear_iterations=1000
):
    """Linear solve after public entry-point provenance validation."""
    from scipy.optimize import lsq_linear
    from threadpoolctl import threadpool_limits

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite.")
    for value in (max_iterations, max_linear_iterations):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError("Solver iteration limits must be positive integers.")
    matrix = _design_matrix(experiment, theta)
    observed, valid, sigma = _observations(experiment, noisy)
    # A common scale cancels from the nuisance optimum. Dividing by the minimum
    # sigma keeps equal-noise injection solves numerically identical to before,
    # while correctly weighting real R/C images with different noise levels.
    relative_weights = float(np.min(sigma[valid])) / sigma[valid]
    weighted_matrix = matrix[valid].multiply(relative_weights[:, None]).tocsr()
    weighted_observed = observed[valid] * relative_weights
    # These sparse solves repeatedly call small BLAS vector operations. Starting
    # many BLAS threads per operation can make one solve tens of seconds slower.
    # Bound only this context; the user's previous thread settings are restored.
    with threadpool_limits(limits=1, user_api="blas"):
        solution = lsq_linear(
            weighted_matrix,
            weighted_observed,
            bounds=(0.0, np.inf),
            tol=float(tolerance),
            lsmr_tol=float(tolerance),
            max_iter=int(max_iterations),
            lsmr_maxiter=int(max_linear_iterations),
        )
    predicted = matrix @ solution.x
    count = int(np.prod(experiment.shape))
    residual = predicted[valid] - observed[valid]
    sse = float(np.sum(residual**2))
    # A noiseless numerical check minimizes raw flux SSE. It has no noise
    # scale with which to combine a dimensionless Gaussian prior penalty.
    prior_penalty = 0.0
    if noisy:
        with torch.no_grad():
            prior_penalty = float(
                _prior_penalty(
                    experiment,
                    torch.as_tensor(
                        theta, dtype=getattr(experiment, "dtype", torch.float32), device=experiment.device
                    ),
                )
            )
    return {
        "theta": np.array(theta, dtype=float),
        "emission": _full_map(experiment, solution.x),
        "predicted_R": predicted[:count].reshape(experiment.shape),
        "predicted_C": predicted[count:].reshape(experiment.shape),
        "sse": sse,
        "chi2": float(np.sum((residual / sigma[valid]) ** 2)) if noisy else None,
        "prior_penalty": prior_penalty,
        "valid_pixels": int(valid.sum()),
        "success": bool(solution.success),
        "message": str(solution.message),
        "optimality": float(solution.optimality),
        "iterations": int(solution.nit),
        "tolerance": float(tolerance),
        "noisy": bool(noisy),
        "emission_mode": _emission_mode(experiment),
    }


def _sersic_objective(model, theta):
    """Differentiable joint point score, including the nonnegative flux."""
    light = model.sersic_map(theta)
    images = model.predict(theta, light)
    residuals = [(image - model.data[p])[model.valid_by_pupil[p]] for p, image in zip("RC", images)]
    chi2 = sum((r / model.sigma_by_pupil[p]).square().sum() for p, r in zip("RC", residuals))
    prior = model.prior_penalty(theta)
    result = dict(
        theta=theta.detach().cpu().numpy(),
        emission=light.detach().cpu().numpy(),
        predicted_R=images[0].detach().cpu().numpy(),
        predicted_C=images[1].detach().cpu().numpy(),
        valid_pixels=sum(r.numel() for r in residuals),
        sse=sum(float(r.detach().square().sum()) for r in residuals),
        chi2=chi2.item(),
        prior_penalty=prior.item(),
        success=True,
        emission_mode="single elliptical Sersic",
    )
    return 0.5 * chi2 + prior, result


def fit(
    experiment,
    start_velocity,
    *,
    start_turnover=3.0,
    start_pa=20.0,
    start_offset=(0.2, -0.2),
    start_inclination=None,
    start_center=None,
    start_light=None,
    noisy=True,
    max_evaluations=150,
    progress=True,
    callback=None,
    map_tolerance=1e-8,
    map_max_iterations=100,
    map_max_linear_iterations=1000,
    fast_nnls=False,
    map_treatment="profile",
):
    """Fit kinematics with a profiled nonnegative map or a joint Sérsic component.

    Starts are explicit; PA and optional inclination are supplied in degrees.
    Inclination is fitted with its stated Gaussian prior when configured;
    otherwise injection inclination stays fixed. A free-center SourceModel
    requires explicit ``start_center=(x,y)`` in source pixels. Fixed-center
    models reject start_center rather than silently ignore it. The source-map
    fit is repeated from scratch
    at every proposal; no generating morphology or fitted-state warm start is
    passed into it. The envelope gradient differentiates the original-image
    residual at the optimized map, including the configured inclination penalty.
    No posterior samples or confidence interval are produced. This optimizer need not find every
    mode, and its success flag is not a scientific validation.
    Noiseless numerical checks omit prior penalties and minimize raw SSE only.
    ``projected_gradient_max`` and ``gradient_converged`` distinguish a small
    gradient from termination merely because successive scores barely change.

    ``callback``, when supplied, receives a dictionary for each new best evaluated
    point, including maps, parameters, score and evaluation count. It may save a
    checkpoint; the fitter itself has no output-directory side effects.
    ``map_tolerance``, ``map_max_iterations`` and ``map_max_linear_iterations``
    control the independent nonnegative least-squares solve at every proposal.
    ``fast_nnls=True`` solves it instead with ``nnls.profile_map``, the
    certified sparse solver the profile MCMC uses, at that sampler's default
    settings; the three ``map_*`` settings then do not apply.
    """
    from scipy.optimize import minimize
    from tqdm.auto import tqdm

    if map_treatment != "profile":
        raise ValueError("Only nonnegative profile fits are supported.")
    if fast_nnls:
        from .nnls import profile_map as solve_map
    else:

        def solve_map(experiment, parameters, noisy):
            return _profile_map(
                experiment,
                parameters,
                noisy=noisy,
                tolerance=map_tolerance,
                max_iterations=map_max_iterations,
                max_linear_iterations=map_max_linear_iterations,
            )

    experiment.validate_inputs()
    if isinstance(max_evaluations, bool) or int(max_evaluations) != max_evaluations or max_evaluations < 1:
        raise ValueError("max_evaluations must be a positive integer.")
    offset = np.asarray(start_offset, dtype=float)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("start_offset must contain two finite pixel offsets.")
    initial = dict(
        zip(
            ("velocity.V_rot", "velocity.R_v", "velocity.theta_v", "image.R.dx", "image.R.dy"),
            (start_velocity, start_turnover, np.deg2rad(start_pa), *offset),
        )
    )
    if "velocity.inc_v" in experiment.param_names:
        angle = experiment.inclination_mean if start_inclination is None else start_inclination
        initial["velocity.inc_v"] = np.deg2rad(angle)
    elif start_inclination is not None:
        raise ValueError("This injection model fixes inclination; omit start_inclination.")
    if "velocity.x0_v" in experiment.param_names or "velocity.y0_v" in experiment.param_names:
        center = np.asarray(start_center, dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("A free-center model requires explicit finite start_center=(x,y).")
        initial.update(zip(("velocity.x0_v", "velocity.y0_v"), center))
    elif start_center is not None:
        raise ValueError("start_center requires a free-center model.")
    if getattr(experiment, "grisms", "RC") != "RC":
        initial["image.R.dx"] = initial["image.R.dy"] = 0.0
    sersic = getattr(experiment, "emission_model", "free") == "sersic"
    if sersic:
        if not noisy:
            raise ValueError("Sersic fitting requires noisy observations.")
        lo, hi = (b[8:] for b in experiment.theta_bounds)
        if start_light is None:
            radius = experiment.prior_radius or min(experiment.shape) / 6
            start_light = [*center, radius, 1.0, 0.65, np.deg2rad(start_pa), experiment.parameter_scales[-1]]
        light = np.asarray(start_light, dtype=float).copy()
        if light.shape != (7,) or not np.isfinite(light).all():
            raise ValueError("Supply seven finite starting light parameters.")
        light[5] %= np.pi
        initial.update(zip(experiment.param_names[8:], np.clip(light, lo, hi)))
    elif start_light is not None:
        raise ValueError("start_light only applies to Sersic emission.")
    try:
        point = np.array([initial[name] for name in experiment.param_names], dtype=float)
    except KeyError as error:
        raise ValueError(f"No explicit initialization is defined for {error.args[0]}.") from error
    fixed_rdy = getattr(experiment, "fixed_rdy", None)
    if fixed_rdy is not None:
        point[4] = fixed_rdy
    if point.shape != (len(experiment.param_names),) or not np.isfinite(experiment.log_prior(point)):
        raise ValueError("Starting parameters must lie inside the experiment bounds.")
    _observations(experiment, noisy)  # Validate noise and available pixels once up front.
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable or None.")
    scale = np.asarray(getattr(experiment, "parameter_scales", [200.0, 5.0, 1.0, 1.0, 1.0]))
    bounds = getattr(
        experiment, "theta_bounds", ([0.0, 0.5, 0.0, -10.0, -10.0], [1000.0, 40.0, 2 * np.pi, 10.0, 10.0])
    )
    physical_lower, physical_upper = (np.asarray(bound, dtype=float) for bound in bounds)
    lower, upper = physical_lower / scale, physical_upper / scale
    # Preserve the initial bounded line search (otherwise very large PA
    # gradients can cause many turns in one step and miss good basins).
    # A full turn has no physical edge for gradients or local refinement.
    periodic = (
        experiment.param_names[2] == "velocity.theta_v"
        and physical_lower[2] == 0.0
        and physical_upper[2] == 2 * np.pi
    )
    if fixed_rdy is not None:
        # Keep the saved physical vector in its established six-coordinate
        # format, but remove this freedom from the optimizer with equal bounds.
        lower[4] = upper[4] = fixed_rdy / scale[4]
    search_bounds = list(zip(lower, upper))
    if periodic:
        lower[2], upper[2] = -np.inf, np.inf
        point[2] %= 2 * np.pi
    if sersic:
        lower[13], upper[13] = -np.inf, np.inf
    best = [np.inf, None]
    calls = 0
    started = time.monotonic()

    class EvaluationLimit(Exception):
        pass

    with tqdm(total=int(max_evaluations), desc="Point fit evaluations", disable=not progress) as bar:

        def objective(scaled):
            nonlocal calls
            if calls >= max_evaluations:
                raise EvaluationLimit
            # The optimizer keeps scaled values inside the scaled bounds, but undoing
            # the scaling can land one rounding step outside a physical bound.
            parameters = np.asarray(scaled) * scale
            if periodic:
                parameters[2] %= 2 * np.pi
            if sersic:
                parameters[13] %= np.pi
            parameters = np.clip(parameters, physical_lower, physical_upper)
            calls += 1
            bar.update()
            theta = torch.tensor(
                parameters,
                dtype=getattr(experiment, "dtype", torch.float32),
                device=experiment.device,
                requires_grad=True,
            )
            if sersic:
                value, result = _sersic_objective(experiment, theta)
                score = value.item()
            else:
                result = solve_map(experiment, parameters, noisy=noisy)
                if not result["success"]:
                    raise RuntimeError("The inner source-map solver failed: " + result["message"])
                score = 0.5 * (result["chi2"] if noisy else result["sse"]) + result["prior_penalty"]
                # Envelope gradient at the optimum. Refit the map on every evaluation.
                value = 0.5 * experiment.chi2(theta, noisy=noisy, emission=result["emission"])
                if noisy:
                    value = value + _prior_penalty(experiment, theta)
            gradient = torch.autograd.grad(value, theta)[0].detach().cpu().numpy() * scale
            if not np.isfinite(score) or not np.isfinite(gradient).all():
                raise ArithmeticError("Nonfinite point score or gradient.")
            if score < best[0]:
                projected = gradient.copy()
                scaled = np.asarray(scaled)
                projected[(scaled <= lower + 1e-10) & (gradient > 0)] = 0.0
                projected[(scaled >= upper - 1e-10) & (gradient < 0)] = 0.0
                result["boundary_parameters"] = [
                    name
                    for name, value, lo, hi in zip(experiment.param_names, scaled, lower, upper)
                    if lo != hi and (value <= lo + 1e-7 or value >= hi - 1e-7)
                ]
                result["projected_gradient_max"] = float(np.max(np.abs(projected)))
                result["gradient_converged"] = bool(result["projected_gradient_max"] <= 1e-5)
                best[:] = [score, result]
                bar.set_postfix(best_score=f"{score:.3f}")
                if callback is not None:
                    callback(
                        dict(
                            result,
                            nfev=calls,
                            start_theta=point.copy(),
                            elapsed_seconds=time.monotonic() - started,
                            profile_score=score,
                            inner_success=bool(result["success"]),
                        )
                    )
            return score, gradient

        try:
            options = dict(maxiter=int(max_evaluations), maxls=25, ftol=1e-10, gtol=1e-5)
            optimized = minimize(
                objective, point / scale, method="L-BFGS-B", jac=True, bounds=search_bounds, options=options
            )
            if periodic and calls < max_evaluations and not best[1]["gradient_converged"]:
                # Release the artificial angle bounds and refine the best
                # evaluated state. The same evaluation budget spans both passes.
                optimized = minimize(
                    objective,
                    best[1]["theta"] / scale,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=list(zip(lower, upper)),
                    options={**options, "ftol": 1e-13},
                )
            success, message = bool(optimized.success), str(optimized.message)
        except EvaluationLimit:
            success, message = False, "Maximum profile evaluations reached; returning best evaluated point."
    result = dict(best[1])
    has_prior = (
        noisy
        and hasattr(experiment, "prior_penalty")
        and (
            (
                getattr(experiment, "use_inclination_prior", True)
                and getattr(experiment, "sample_inclination", True)
            )
            or getattr(experiment, "pa_sigma", None) is not None
            or getattr(experiment, "center_prior_sigma", None) is not None
            or getattr(experiment, "velocity_prior", None) is not None
        )
    )
    result.update(
        success=success,
        inner_success=bool(best[1]["success"]),
        message=message,
        nfev=calls,
        start_theta=point,
        elapsed_seconds=time.monotonic() - started,
        objective=(
            ("joint Sersic likelihood" if sersic else "profile likelihood")
            + (" plus stated kinematic prior" if has_prior else " with no kinematic prior")
        ),
        profile_score=best[0],
    )
    return result
