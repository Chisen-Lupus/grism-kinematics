"""Paired mock test of a single Sérsic component against DINGO's free emission map.

Run with python -m dingo.validation.morphology --output <new directory>.
This controlled point comparison fixes registration and profiles the flux.
Use dingo fit for MCMC with the same choice of emission and grisms.
"""

import argparse
import csv
import itertools
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from dingo import likelihood, nnls, simulation
from dingo.config import finite_number, grism_choice, pa_width, validate_spacing
from dingo.convergence import velocities
from dingo.data import footprint_radius
from dingo.model import SourceModel, sersic_profile

SIZE = 31
MID = SIZE // 2
NOISE = 0.02
FRACTION = 0.20
VIEWS = ("RC", "R", "C")
FAMILIES = ("free", "sersic")
# Fixed before the mocks are generated. All light and velocity angles can rotate freely.
STARTS = ((180.0, 2.0, 0.0), (360.0, 4.0, 120.0), (260.0, 2.0, 240.0))


def _geometry_arguments(parser):
    parser.add_argument(
        "--map-spacing", type=float, metavar="PIXELS", help="free map spacing, 1–10 px (default 1.5)"
    )
    parser.add_argument(
        "--pa-sigma", type=float, metavar="DEG", help="local width of a simulated imaging PA prior"
    )
    parser.add_argument(
        "--pa-offset",
        type=float,
        metavar="DEG",
        help="simulated imaging PA minus injected PA (default +5° with --pa-sigma)",
    )


def _geometry_options(args):
    spacing = 1.5 if args.map_spacing is None else args.map_spacing
    validate_spacing(spacing)
    if args.pa_sigma is None:
        if args.pa_offset is not None:
            raise ValueError("--pa-offset needs --pa-sigma.")
        return dict(map_spacing=spacing, pa_sigma=None, pa_offset=None)
    offset = 5.0 if args.pa_offset is None else finite_number(args.pa_offset, "pa_offset")
    return dict(map_spacing=spacing, pa_sigma=pa_width(args.pa_sigma), pa_offset=offset)


def _mock_geometry(angle, map_spacing=1.5, pa_sigma=None, pa_offset=5.0):
    """Only an explicitly requested synthetic PA measurement uses the injected axis."""
    mean = (angle + pa_offset) % 180.0 if pa_sigma is not None else None
    return dict(map_spacing=map_spacing, pa_mean=mean, pa_sigma=pa_sigma)


def _source_model(
    data_dir, source_id, radius, *, inclination_mean=60.0, map_spacing=1.5, pa_mean=None, pa_sigma=None
):
    return SourceModel(
        source_id,
        data_dir=data_dir,
        dtype=torch.float64,
        noise_sigma=NOISE,
        center=(MID, MID),
        center_prior_mean=(MID, MID),
        center_prior_sigma=0.5,
        free_center=True,
        center_bounds=[[MID - 4, MID + 4]] * 2,
        inclination_mean=inclination_mean,
        inclination_sigma=5.0,
        max_velocity=2000.0,
        velocity_prior="flat-v50-log-rt",
        prior_radius=radius,
        psf_sigma_pixels=1.0,
        subpixel=2,
        support_radius=footprint_radius(radius, (SIZE, SIZE)),
        map_spacing=map_spacing,
        pa_mean=pa_mean,
        pa_sigma=pa_sigma,
    )


class _Objective:
    """Profile the brightness using just the requested grism pixels."""

    def __init__(self, model, family, pupils):
        if family not in FAMILIES or pupils not in VIEWS:
            raise ValueError("Choose free or sersic and R, C or RC.")
        self.model = model
        self.family = family
        data, valid, sigma = likelihood._observations(model, noisy=True)
        self.keep = valid & np.repeat([p in pupils for p in "RC"], np.prod(model.shape))
        self.weight = 1 / sigma[self.keep]
        self.target = data[self.keep] * self.weight
        self.select = torch.from_numpy(self.keep)
        self.observed = torch.from_numpy(self.target)
        self.weights = torch.from_numpy(self.weight)
        if family == "sersic":
            offsets = torch.tensor(model.subpixel_offsets, dtype=model.dtype)
            self.x = model.x + offsets[:, 0, None, None]
            self.y = model.y + offsets[:, 1, None, None]

    def evaluate(self, params):
        model = self.model
        theta = params[:8]
        if self.family == "free":
            # The v6 profile solve, restricted to the rows of the selected pupils.
            matrix = likelihood._design_matrix(model, theta.detach().numpy())[self.keep]
            matrix = matrix.multiply(self.weight[:, None]).tocsr()
            solution = nnls.solve_nnls(matrix, self.target, objective_tolerance=1.0e-6)
            if not solution["success"]:
                raise RuntimeError(solution["message"])
            light = torch.from_numpy(likelihood._full_map(model, solution["x"]))
        else:
            light = sersic_profile(self.x, self.y, params[8:], model._support_tensor).mean(0)
        images = torch.stack(model.predict(theta, light))
        prediction = images.flatten()[self.select] * self.weights
        if self.family == "sersic":
            # The one nonnegative flux normalization has an exact solution.
            amplitude = (prediction @ self.observed / (prediction @ prediction)).clamp_min(0.0)
            prediction, light = amplitude * prediction, amplitude * light
        chi2 = (self.observed - prediction).square().sum()
        return 0.5 * chi2 + model.prior_penalty(theta), light, chi2

    def gradient(self, p):
        params = torch.tensor(p, dtype=torch.float64, requires_grad=True)
        score, _, _ = self.evaluate(params)
        (gradient,) = torch.autograd.grad(score, params)
        if not torch.isfinite(score) or not torch.isfinite(gradient).all():
            raise ArithmeticError("Nonfinite morphology fit score or gradient.")
        return score.item(), gradient.numpy()


def fit_point(model, family, pupils):
    """Multi-start point estimate, independent of the truth map and the omitted pupil."""
    model.validate_inputs()
    objective = _Objective(model, family, pupils)
    scale = np.r_[model.parameter_scales[:6], 1.0, 1.0]
    bounds = list(zip(*model.theta_bounds))
    bounds[2] = (None, None)  # Periodic angle
    bounds[3] = bounds[4] = (0.0, 0.0)  # Registered mock images
    if family == "sersic":
        scale = np.r_[scale, 1.0, 1.0, 3.0, 1.0, 0.3, 1.0]
        bounds += [(MID - 4, MID + 4)] * 2 + [(0.4, MID), (0.4, 4.0), (0.15, 1.0), (None, None)]
    scaled = [(lo / s, hi / s) if lo is not None else (None, None) for (lo, hi), s in zip(bounds, scale)]

    def physical(u):
        p = u * scale
        # Restore exact physical bounds after roundoff in the scaled coordinates.
        lo, hi = model.theta_bounds
        k = [0, 1, 5, 6, 7]
        p[k] = np.clip(p[k], lo[k], hi[k])
        p[2] %= 2 * np.pi
        return p

    def fun(u):
        value, grad = objective.gradient(physical(u))
        return value, grad * scale

    attempts = []
    starts = STARTS
    if model.pa_mean is not None:
        starts += tuple((260.0, 2.0, model.pa_mean + flip) for flip in (0, 180))
    for speed, turnover, angle in starts:
        pa = np.deg2rad(angle)
        start = np.array([speed, turnover, pa, 0.0, 0.0, np.deg2rad(model.inclination_mean), MID, MID])
        if family == "sersic":
            start = np.r_[start, MID, MID, model.prior_radius, 1.0, 0.65, pa]
        result = minimize(
            fun,
            start / scale,
            jac=True,
            method="L-BFGS-B",
            bounds=scaled,
            options=dict(maxiter=200, ftol=1.0e-10, gtol=1.0e-5, maxls=30),
        )
        attempts.append(result)
    # Keep the lowest score even on optimizer failure. Flag that case explicitly
    # so difficult observations do not silently disappear from the comparison.
    best = min(attempts, key=lambda a: a.fun)
    params = physical(best.x)
    score, light, chi2 = objective.evaluate(torch.from_numpy(params))
    return dict(
        theta=params[:8],
        shape=params[8:],
        emission=light.numpy(),
        chi2=chi2.item(),
        score=score.item(),
        optimizer_success=bool(best.success),
        successful_starts=sum(bool(a.success) for a in attempts),
        nfev=sum(a.nfev for a in attempts),
    )


def _generate(
    folder,
    radius,
    angle,
    seed,
    fraction,
    *,
    inclination=58.0,
    velocity=270.0,
    turnover=2.5,
    side=1,
    noise=NOISE,
    renderer="quadrature",
):
    """Move a fraction of the analytic disk flux into a knot on the same velocity field."""
    inc = np.deg2rad(inclination)
    pa = np.deg2rad(angle)
    center = np.array([MID + 0.15, MID - 0.18])
    rotation = np.array([[np.cos(pa), -np.sin(pa)], [np.sin(pa), np.cos(pa)]])
    offset = side * (rotation @ (radius * np.array([1.35, 0.65 * np.cos(inc)])))
    clump = dict(center=center + offset, sigma=0.8, flux_fraction=fraction) if fraction else None
    # Same total line flux (8 units before the finite stamp cut) even across sizes.
    peak = 8 * (1 - fraction) / (2 * np.pi * (radius / 1.67834699001666) ** 2 * np.cos(inc))
    mock = simulation.make_mock(
        folder,
        size=SIZE,
        renderer=renderer,
        relative_paths=True,
        psf_sigma_pixels=1.0,
        inclination=inclination,
        velocity=velocity,
        turnover=turnover,
        pa=angle,
        center=center,
        effective_radius=radius,
        peak=peak,
        noise_sigma=noise,
        seed=seed,
        clump=clump,
    )
    if not mock.metadata["rendering"]["convergence"]["converged"]:
        raise RuntimeError(f"Quadrature did not converge for {radius, angle, seed, fraction}")
    return mock


def _relative_error(recovered, truth):
    """Compare structures after smoothing each source plane by one pixel (sigma)."""
    from scipy.ndimage import gaussian_filter

    def norm(image):
        return np.linalg.norm(gaussian_filter(image, sigma=1.0, mode="constant"))

    return norm(recovered - truth) / norm(truth)


def _pair(case, *, families=FAMILIES, views=VIEWS, **geometry):
    from threadpoolctl import threadpool_limits

    radius, angle, seed = case
    rows, maps = [], {}
    label = f"r{radius}_pa{angle}_seed{seed}"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory() as temp:
        for kind, fraction in [("smooth", 0.0), ("clumpy", FRACTION)]:
            mock = _generate(Path(temp) / kind, radius, angle, seed, fraction)
            options = _mock_geometry(angle, **geometry)
            model = _source_model(mock.data_dir, mock.source_id, radius, **options)
            fits = {(p, f): fit_point(model, f, p) for p in views for f in families}
            # Unblind for assessment only after fitting all requested configurations.
            with np.load(mock.directory / "truth.npz") as saved:
                truth = maps[f"{label}_{kind}_truth"] = saved["image"]
            vector = np.array([mock.truth[key] for key in model.param_names])
            true_speed = velocities(vector, radius)[0]
            for (pupils, family), fit in fits.items():
                name = f"{pupils}_{family}"
                light = fit.pop("emission")
                maps[f"{label}_{kind}_{name}"] = light
                fitted = fit.pop("theta")
                shape = fit.pop("shape")
                recovered = velocities(fitted, radius)[0]
                extra = None
                if fraction:
                    # Subtract the dimmed smooth counterpart on each side. No knot
                    # position, flux or shape enters either independent fit.
                    extra = _relative_error(
                        light - (1 - fraction) * maps[f"{label}_smooth_{name}"],
                        truth - (1 - fraction) * maps[f"{label}_smooth_truth"],
                    )
                rows.append(
                    dict(
                        pair=label,
                        radius_px=radius,
                        pa_deg=angle,
                        seed=seed,
                        injection=kind,
                        pupils=pupils,
                        family=family,
                        map_spacing=model.map_spacing if family == "free" else None,
                        pa_mean=model.pa_mean,
                        pa_sigma=model.pa_sigma,
                        true_kms=true_speed,
                        recovered_kms=recovered,
                        error_kms=recovered - true_speed,
                        map_error=_relative_error(light, truth),
                        clump_error=extra,
                        **fit,
                        **dict(zip(model.param_names, fitted)),
                        **dict(
                            zip(
                                ("light_x", "light_y", "light_scale", "n", "q", "light_pa_rad"),
                                shape if len(shape) else [None] * 6,
                            )
                        ),
                    )
                )
            print(f"{label} {kind} finished", flush=True)
    return rows, maps


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new results directory")
    parser.add_argument("--repeats", type=int, default=2, help="Noise realizations per size and angle")
    parser.add_argument("--workers", type=int, default=1, help="Independent pairs to run at once")
    parser.add_argument("--emission", type=str.lower, choices=FAMILIES, help="Default runs both models")
    parser.add_argument("--grisms", type=grism_choice, choices=VIEWS, help="Default runs all three views")
    _geometry_arguments(parser)
    args = parser.parse_args(argv)
    if args.emission == "sersic" and args.map_spacing is not None:
        parser.error("--map-spacing applies only to free emission.")
    try:
        geometry = _geometry_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    fit_pair = partial(
        _pair,
        **geometry,
        families=(args.emission,) if args.emission else FAMILIES,
        views=(args.grisms,) if args.grisms else VIEWS,
    )
    if args.repeats < 1 or args.workers < 1:
        parser.error("Workers and repeats must be positive.")
    grid = itertools.product(range(args.repeats), (2, 4), (35, 125))
    cases = [(r, pa, seed) for seed, (_, r, pa) in enumerate(grid, start=12000)]
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(cases)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        maps, flagged = {}, 0
        with (args.output / "fits.csv").open("x", newline="") as out:
            writer = None
            for rows, images in pool.map(fit_pair, cases):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=rows[0])
                    writer.writeheader()
                flagged += sum(not row["optimizer_success"] for row in rows)
                writer.writerows(rows)
                out.flush()
                maps.update(images)
        np.savez_compressed(args.output / "maps.npz", **maps)
    print(f"Saved {len(cases)} pairs to {args.output}. The optimizer flagged {flagged} selected fits.")


if __name__ == "__main__":
    main()
