"""Run matched R+C mock experiments and profile projected rotation speed."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.sparse import block_diag, csr_matrix
from threadpoolctl import threadpool_limits

from dingo import nnls, simulation
from dingo.config import _json, _sha
from dingo.convergence import velocities
from dingo.validation import morphology as trial


class _MapSolve:
    """Small registered stamps with the pilot's Gaussian PSF and complete, equal-weight pixels.

    Evaluate the same operator as likelihood._design_matrix, batching all
    subpixels through SourceModel once. Its transpose supplies the gradient at
    the profiled map. A previous active set only speeds up the inner solve.
    Each map must pass the production NNLS gap check.
    """

    def __init__(self, model):
        if (
            model.grisms != "RC"
            or model.response is not None
            or model.psf_operator is None
            or not all(m.all() for m in model.valid_by_pupil.values())
            or model.map_basis is None
            or model.support_index is None
        ):
            raise ValueError("Expected complete Gaussian R+C mocks with a gridded footprint.")
        self.model = copy(model)
        support = model.support_index
        offsets = np.asarray(model.subpixel_offsets)
        for i, name in enumerate(("x", "y")):
            samples = getattr(model, name).flatten()[support] + torch.from_numpy(offsets[:, i, None])
            setattr(self.model, name, samples)
        self.size = np.prod(model.shape)
        self.basis = model.map_basis[support]
        self.count = len(offsets)
        self.cols = np.tile(np.arange(len(support), dtype=np.int32), 8 * self.count)
        self.psf = block_diag([model.psf_operator / model.sigma_by_pupil[p] for p in "RC"], format="csc")
        self.data = np.concatenate([model.data[p].numpy().ravel() / model.sigma_by_pupil[p] for p in "RC"])
        self.active = None

    def _solve(self, matrix):
        active = self.active
        if active is not None:
            rhs = matrix.T @ self.data
            for _ in range(6):
                sub = matrix[:, active]
                x = np.zeros(matrix.shape[1])
                try:
                    x[active] = np.linalg.solve((sub.T @ sub).toarray(), rhs[active])
                except np.linalg.LinAlgError:
                    break
                dual = matrix.T @ (matrix @ x - self.data)
                switch = (active & (x < -1.0e-12)) | (~active & (dual < -1.0e-9))
                if not switch.any():
                    x = np.maximum(x, 0.0)
                    if nnls._certificate(matrix, self.data, x)["gap"] <= 1.0e-6:
                        self.active = x > 0
                        return x
                    break
                active = active ^ switch
        result = nnls.solve_nnls(matrix.tocsr(), self.data, objective_tolerance=1.0e-6)
        if not result["success"]:
            raise RuntimeError(result["message"])
        self.active = result["x"] > 0
        return result["x"]

    def evaluate(self, theta):
        coords = self.model.mapping_coordinates(theta)
        height, width = self.model.shape
        x, y = (torch.stack([coords[p][k] for p in "RC"]) for k in (0, 1))
        ix, iy = x.detach().floor(), y.detach().floor()
        dx, dy = x - ix, y - iy
        frac = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))
        x0, y0 = ix.numpy().astype(np.int32), iy.numpy().astype(np.int32)
        xx = x0 + np.array([0, 1, 0, 1], np.int32)[:, None, None, None]
        yy = y0 + np.array([0, 0, 1, 1], np.int32)[:, None, None, None]
        valid = ((xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)).ravel()
        rows = (yy * width + xx + np.array([0, self.size], np.int32)[None, :, None, None]).ravel()[valid]
        weights = frac.reshape(-1)[torch.from_numpy(valid)] / self.count
        cols = self.cols[valid]
        scatter = csr_matrix(
            (weights.detach().numpy(), (rows, cols)), shape=(2 * self.size, self.basis.shape[0])
        )
        matrix = self.psf @ (scatter @ self.basis).tocsc()
        nodes = self._solve(matrix)
        residual = matrix @ nodes - self.data
        # Envelope theorem. The map is held fixed only for this derivative.
        adjoint = (self.psf.T @ residual)[rows] * (self.basis @ nodes)[cols]
        derivative = torch.dot(weights, torch.from_numpy(adjoint))
        value = 0.5 * (residual @ residual)
        return value + (derivative - derivative.detach())


# A common speed grid across every injection. Above 250 km/s the grid
# broadens to reveal high-speed alternatives and upper-edge solutions.
SPEEDS = (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 375, 450, 550)
ANGLES = (0, 35, 90, 125, 180, 215, 270, 305)
PROFILES = ("likelihood", "penalized")


def _domain(model, speed):
    """Physical limits in transformed coordinates, including the V_inf ceiling."""
    lo, hi = model.theta_bounds
    limit = 2 / np.pi * hi[0] * np.arctan(model.prior_radius / lo[1])
    if not 0 < speed < limit * np.sin(hi[5]):
        raise ValueError("Fixed speed outside feasible projected speeds.")
    imin = max(lo[5], np.arcsin(speed / limit))
    return [(0.0, 1.0), (None, None), (imin, hi[5]), (lo[6], hi[6]), (lo[7], hi[7])]


def _decode(u, speed, model):
    """Eliminate V_inf analytically. Log Rt spans its full allowed range at each i."""
    fraction, pa, inc, x, y = u.unbind()
    lo, hi = model.theta_bounds
    r = model.prior_radius
    arg = (np.pi / 2 * speed / hi[0]) / inc.sin()
    rt_max = (r / arg.tan()).clamp(min=lo[1], max=hi[1])
    rt = lo[1] * (rt_max / lo[1]).pow(fraction)
    vinf = (np.pi / 2 * speed) / ((r / rt).atan() * inc.sin())
    zero = u.new_zeros(())
    return torch.stack((vinf, rt, pa.remainder(2 * np.pi), zero, zero, inc, x, y))


def _encode(point, speed, model):
    bounds = _domain(model, speed)
    lo, hi = model.theta_bounds
    inc = np.clip(point[5], *bounds[2])
    rt_max = min(hi[1], model.prior_radius / np.tan(np.pi / 2 * speed / (hi[0] * np.sin(inc))))
    frac = np.log(max(point[1], lo[1]) / lo[1]) / max(1.0e-12, np.log(rt_max / lo[1]))
    return np.array([np.clip(frac, 0.0, 1.0), point[2], inc, *point[6:8]])


def _optimize(solver, speed, profile, start):
    """Local constrained optimum with other disk parameters and the map free."""
    model = solver.model
    bounds = _domain(model, speed)

    def fun(u):
        z = torch.tensor(u, dtype=torch.float64, requires_grad=True)
        theta = _decode(z, speed, model)
        val = solver.evaluate(theta)
        if profile == "penalized":
            val = val + model.prior_penalty(theta)
        grad = torch.autograd.grad(val, z)[0].numpy()
        if not np.isfinite(val.item()) or not np.isfinite(grad).all():
            raise ArithmeticError("Nonfinite profile objective or gradient.")
        return val.item(), grad

    res = minimize(
        fun,
        _encode(start, speed, model),
        method="L-BFGS-B",
        bounds=bounds,
        jac=True,
        options=dict(maxiter=100, ftol=1.0e-9, gtol=1.0e-5, maxls=25),
    )
    theta = _decode(torch.from_numpy(res.x), speed, model).numpy()
    # Remove only machine roundoff at hard limits.
    theta = np.clip(theta, *model.theta_bounds)
    if abs(velocities(theta, model.prior_radius)[0] - speed) > 1.0e-7 or not np.isfinite(
        model.log_prior(theta)
    ):
        raise ArithmeticError("Constraint violation in velocity scan.")
    penalty = -float(model.log_prior(theta))
    cost = res.fun
    chi2 = 2 * (cost - (penalty if profile == "penalized" else 0.0))
    return dict(
        theta=theta,
        chi2=chi2,
        penalty=penalty,
        score=cost,
        success=bool(res.success),
        nfev=res.nfev,
        termination=str(res.message),
    )


def _scan(model, speeds=SPEEDS):
    """Carry candidates along the speed grid in both directions and refit each objective."""
    solver = _MapSolve(model)
    initial = np.array(
        [0.0, model.prior_radius, 0.0, 0.0, 0.0, np.deg2rad(model.inclination_mean), *model.center]
    )
    null = initial.copy()
    null[1] = model.theta_bounds[0][1]
    if model.pa_mean is not None:
        # The null field has no preferred direction. Profile out PA at its prior mode.
        null[2] = np.deg2rad(model.pa_mean)
    null_cost = solver.evaluate(torch.from_numpy(null)).item()
    null_prior = -float(model.log_prior(null))
    fits = {}
    for kind in PROFILES:
        fits[kind, 0] = dict(
            theta=null,
            chi2=2 * null_cost,
            penalty=null_prior,
            score=null_cost + (null_prior if kind == "penalized" else 0.0),
            success=True,
            nfev=1,
            termination="zero field",
            attempts=1,
            successful_starts=1,
        )

    def choose(kind, v, points):
        options = [_optimize(solver, v, kind, p) for p in points]
        if (kind, v) in fits:
            options.append(fits[kind, v])
        best = min(options, key=lambda r: r["score"])
        fits[kind, v] = dict(
            best,
            nfev=sum(o["nfev"] for o in options),
            attempts=sum(o.get("attempts", 1) for o in options),
            successful_starts=sum(o.get("successful_starts", int(o["success"])) for o in options),
        )

    # Screen all eight directions and, when supplied, both senses of the imaging axis.
    previous = None
    for v in speeds[1:]:
        u = _encode(initial, v, model)
        candidates = []
        for pa in np.arange(8) * np.pi / 4:
            u[1] = pa
            theta = _decode(torch.from_numpy(u), v, model)
            candidates.append((solver.evaluate(theta).item(), theta.numpy()))
        candidates.sort(key=lambda item: item[0])
        best = candidates[0][1]
        other = previous if previous is not None else candidates[1][1]
        starts = [best, other]
        if model.pa_mean is not None:
            for pa in (model.pa_mean, model.pa_mean + 180):
                u[1] = np.deg2rad(pa)
                starts.append(_decode(torch.from_numpy(u), v, model).numpy())
        choose("penalized", v, starts)
        previous = fits["penalized", v]["theta"]
    previous = None
    for v in reversed(speeds[1:]):
        seed = fits["penalized", v]["theta"]
        other = previous if previous is not None else initial
        choose("likelihood", v, [seed, other])
        previous = fits["likelihood", v]["theta"]
        if (
            fits["likelihood", v]["score"] + fits["likelihood", v]["penalty"]
            < fits["penalized", v]["score"] - 1.0e-6
        ):
            choose("penalized", v, [previous])
    for v in speeds[1:]:
        # A third fit from the opposite direction checks for branch switches.
        if v != speeds[1]:
            choose("likelihood", v, [fits["likelihood", speeds[speeds.index(v) - 1]]["theta"]])
        like, pen = fits["likelihood", v], fits["penalized", v]
        if like["score"] + like["penalty"] < pen["score"] - 1.0e-6:
            choose("penalized", v, [like["theta"]])
        if fits["penalized", v]["chi2"] < like["chi2"] - 1.0e-6:
            choose("likelihood", v, [fits["penalized", v]["theta"]])
    return [dict(profile=kind, speed=v, **fits[kind, v]) for kind in PROFILES for v in speeds]


def design(repeats, **geometry):
    """Change one physical property at a time at each of two reference angles."""
    geometries = [(pa, 2, 100, 58) for pa in ANGLES]
    for pa in (35, 125):
        geometries.extend(
            [
                (pa, 4, 100, 58),
                (pa, 2, 50, 58),
                (pa, 2, 200, 58),
                (pa, 2, 0, 58),
                (pa, 2, 100, 35),
                (pa, 2, 100, 75),
            ]
        )
    for pa, radius, v, inc in geometries:
        for seed in [None, *range(31000, 31000 + repeats)]:
            for side, label in [(0, "smooth"), (1, "positive"), (-1, "negative")]:
                key = f"pa{pa:03d}_r{radius}_v{v:03d}_i{inc}_{label}_{seed or 'clean'}"
                yield dict(
                    case=key,
                    **trial._mock_geometry(pa, **geometry),
                    angle=pa,
                    radius=radius,
                    truth=v,
                    inclination=inc,
                    seed=seed,
                    side=side,
                    light=label,
                )


def _make(path, case):
    r, inc = case["radius"], case["inclination"]
    rt = 1.25 * r
    v = case["truth"] * np.pi / 2 / (np.arctan(r / rt) * np.sin(np.deg2rad(inc)))
    mock = trial._generate(
        path,
        r,
        case["angle"],
        case["seed"] or 0,
        trial.FRACTION if case["side"] else 0.0,
        side=case["side"],
        renderer="integrated",
        inclination=inc,
        velocity=v,
        turnover=rt,
        noise=trial.NOISE if case["seed"] is not None else 0.0,
    )
    return mock


def _model(mock, case):
    return trial._source_model(
        mock.data_dir,
        mock.source_id,
        case["radius"],
        inclination_mean=case["inclination"] + 2,
        map_spacing=case["map_spacing"],
        pa_mean=case["pa_mean"],
        pa_sigma=case["pa_sigma"],
    )


def _case(case, *, output, speeds):
    folder = output / "cases" / case["case"]
    result = folder / "scan.json"
    if result.is_file():
        mock = simulation.load_mock(folder)
        saved = json.loads(result.read_text())
        if saved["design"] != case or saved["mock_sha256"] != _sha(folder / "truth.json"):
            raise ValueError(f"Changed case {folder}")
        return case["case"]
    if not folder.is_dir():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=folder.parent) as tmp:
            _make(Path(tmp) / "input", case)
            (Path(tmp) / "input").rename(folder)
    mock = simulation.load_mock(folder)
    model = _model(mock, case)
    points = _scan(model, speeds)
    # The truth is read for assessment after the search.
    injected = np.array([mock.truth[name] for name in model.param_names])
    if abs(velocities(injected, model.prior_radius)[0] - case["truth"]) > 1.0e-8:
        raise ValueError("Generated speed does not match the design.")
    _json(result, dict(design=case, mock_sha256=_sha(folder / "truth.json"), points=points))
    return case["case"]


def _identity(repeats, speeds, geometry=None):
    import hashlib
    import inspect
    import scipy
    from dingo.grism import calibration_paths

    folder = Path(__file__).resolve().parents[1]
    functions = (_MapSolve, _domain, _decode, _encode, _optimize, _scan, design, _make, _model, _case)
    source = "".join(inspect.getsource(f) for f in functions)
    files = (
        "config.py",
        "model.py",
        "likelihood.py",
        "nnls.py",
        "kinematics.py",
        "grism.py",
        "simulation.py",
        "data.py",
        "validation/morphology.py",
    )
    calibration = [p for pupil in "RC" for p in calibration_paths("B", pupil, "F444W")]
    if geometry is None:
        geometry = dict(map_spacing=1.5, pa_sigma=None, pa_offset=None)
    return dict(
        repeats=repeats,
        speeds=list(speeds),
        geometry=geometry,
        cases=list(design(repeats, **geometry)),
        scan_sha256=hashlib.sha256(source.encode()).hexdigest(),
        code_sha256={f: _sha(folder / f) for f in files},
        calibration_sha256={p.name: _sha(p) for p in calibration},
        packages=dict(numpy=np.__version__, torch=str(torch.__version__), scipy=scipy.__version__),
    )


def _run(output, repeats, workers, *, speeds=SPEEDS, start_method="spawn", geometry=None):
    from concurrent.futures import as_completed
    import multiprocessing

    if repeats < 1 or workers < 1:
        raise ValueError("Use positive repeats and workers.")
    if not speeds or speeds[0] != 0 or list(speeds) != sorted(set(speeds)) or len(speeds) < 2:
        raise ValueError("Use increasing speeds starting at zero.")
    identity = _identity(repeats, speeds, geometry)
    path = output / "design.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Changed design, calibration, inference code or versions. Choose a new output.")
    else:
        if output.exists() and any(p.name != ".sampling.lock" for p in output.iterdir()):
            raise FileExistsError(f"Choose a fresh directory. Existing files in {output}.")
        output.mkdir(parents=True, exist_ok=True)
        _json(path, identity)
    (output / "cases").mkdir(exist_ok=True)
    cases = identity["cases"]
    work = partial(_case, output=output, speeds=speeds)
    print(f"{len(cases)} cases, {len(speeds)} speeds, {workers} workers", flush=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if workers == 1:
            for i, case in enumerate(cases, 1):
                print(f"{i}/{len(cases)} {work(case)}", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context(start_method)
            ) as pool:
                futures = [pool.submit(work, case) for case in cases]
                failures = []
                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        print(f"{i}/{len(cases)} {future.result()}", flush=True)
                    except Exception as exc:
                        failures.append(exc)
                        print(f"Case failed: {exc}", flush=True)
                if failures:
                    raise RuntimeError(f"{len(failures)} cases failed.") from failures[0]


def _value(point, kind):
    return 0.5 * point["chi2"] + (point["penalty"] if kind == "penalized" else 0.0)


def _audit(folder):
    """Recompute every point through the standard pipeline. Preserve original optimizer records."""
    from hashlib import sha256
    from inspect import getsource

    path = folder / "scan.json"
    checked = folder / "audit.json"
    maps = folder / "maps.npz"
    signature = dict(
        scan=_sha(path), check=sha256((getsource(_audit) + getsource(_value)).encode()).hexdigest()
    )
    if checked.exists():
        saved = json.loads(checked.read_text())
        if saved["signature"] == signature and maps.exists() and saved["maps_sha256"] == _sha(maps):
            return saved
    saved = json.loads(path.read_text())
    case = saved["design"]
    mock = simulation.load_mock(folder)
    if _sha(folder / "truth.json") != saved["mock_sha256"]:
        raise ValueError(f"Changed simulation {folder}.")
    model = _model(mock, case)
    reference = trial._Objective(model, "free", "RC")
    solver = _MapSolve(model)
    raw = {(p["profile"], p["speed"]): p for p in saved["points"]}
    discrepancy = []

    def verify(point):
        theta = np.array(point["theta"])
        v = velocities(theta, model.prior_radius)[0]
        if (
            abs(v - point["speed"]) > 1.0e-6
            or not np.isfinite(model.log_prior(theta))
            or np.any(theta[3:5] != 0.0)
        ):
            raise ValueError("Invalid speed, registration or physical limits.")
        _, light, chi2 = reference.evaluate(torch.from_numpy(theta))
        p = dict(point, chi2=chi2.item(), penalty=-float(model.log_prior(theta)), light=light.numpy())
        p["score"] = _value(p, p["profile"])
        discrepancy.append(abs(p["score"] - point["score"]))
        if discrepancy[-1] > 1.0e-5 and point["success"]:
            raise ArithmeticError(f"Map score mismatch in {case['case']} at {v}: {discrepancy[-1]}")
        return p

    verified = {k: verify(p) for k, p in raw.items()}
    retries = []
    for v in sorted({k[1] for k in raw if k[1]}):
        # Retrying a failed line search at exactly the same point can repeat
        # the same failure at a bilinear pixel boundary. Approach from each side.
        for angle_step in (0.0, 1.0e-5, -1.0e-5):
            changed = False
            for kind, alt in (PROFILES, PROFILES[::-1]):
                p = verified[kind, v]
                other = verified[alt, v]
                beats = _value(other, kind) < p["score"] - 1.0e-5
                if p["success"] and not beats:
                    continue
                start = np.array((other if beats else p)["theta"], copy=True)
                if not beats:
                    start[2] += angle_step
                new = _optimize(solver, v, kind, start)
                q = verify(dict(new, profile=kind, speed=v))
                retries.append([kind, v])
                if q["score"] < p["score"] or (q["success"] and q["score"] <= p["score"] + 1.0e-6):
                    verified[kind, v] = q
                changed = True
            if not changed:
                break
    for (kind, v), p in verified.items():
        alt = verified["penalized" if kind == "likelihood" else "likelihood", v]
        if _value(alt, kind) < p["score"] - 1.0e-5:
            raise ArithmeticError(f"Better feasible {kind} value available at {v}.")
    temp = maps.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        emission=np.stack([p.pop("light") for p in verified.values()]),
        speed=np.array([k[1] for k in verified]),
        profile=np.array([k[0] for k in verified]),
    )
    temp.replace(maps)
    updates = [verified[k] for k in dict.fromkeys(map(tuple, retries))]
    audit = dict(
        signature=signature,
        max_discrepancy=max(discrepancy),
        retried=retries,
        updates=updates,
        maps_sha256=_sha(maps),
    )
    _json(checked, audit)
    return audit


def _summarize(case, profile, points, speeds):
    """Compare sampled grid values. A descriptive Δ=4 contour can have disconnected pieces."""
    if [p["speed"] for p in points] != list(speeds) or case["truth"] not in speeds:
        raise ValueError(f"Incomplete velocity grid for {case['case']}.")
    minimum = min(points, key=lambda p: p["score"])
    rows = []
    for p in points:
        theta = np.array(p["theta"])
        v = velocities(theta, case["radius"])[0]
        if (
            not np.isfinite([*theta, p["score"], p["chi2"], p["penalty"]]).all()
            or abs(p["speed"] - v) > 1.0e-6
            or p["profile"] != profile
            or abs(p["score"] - _value(p, profile)) > 1.0e-6
            or np.any(theta[3:5] != 0)
        ):
            raise ValueError(f"Invalid profile record for {case['case']}.")
        info = {k: val for k, val in p.items() if k != "theta"}
        rows.append(
            dict(
                **case,
                **info,
                delta=2 * (p["score"] - minimum["score"]),
                vinf=theta[0],
                turnover=theta[1],
                fit_pa=np.degrees(theta[2]) if v else None,
                fit_inc=np.degrees(theta[5]),
                x0=theta[6],
                y0=theta[7],
            )
        )
    accepted = np.array([p["delta"] <= 4.0 for p in rows])
    near = np.array(speeds)[accepted]
    truth = next(p for p in rows if p["speed"] == case["truth"])
    best = next(p for p in rows if p["speed"] == minimum["speed"])
    summary = dict(
        **case,
        profile=profile,
        best_speed=best["speed"],
        error=best["speed"] - case["truth"],
        delta_truth=truth["delta"],
        low4=near[0],
        high4=near[-1],
        span4=near[-1] - near[0],
        groups4=int(accepted[0]) + int(np.sum(~accepted[:-1] & accepted[1:])),
        touches_top=bool(accepted[-1]),
        best_ok=best["success"],
        flagged=sum(not p["success"] for p in rows),
        best_chi2=best["chi2"],
        best_penalty=best["penalty"],
        best_pa=best["fit_pa"],
        best_inc=best["fit_inc"],
        best_turnover=best["turnover"],
        best_vinf=best["vinf"],
    )
    return summary, rows


def _table(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _images(folder, speeds):
    """A small strip of source and detector images for the offline viewer."""
    import base64
    from io import BytesIO
    from astropy.io import fits
    from PIL import Image

    with np.load(folder / "maps.npz", allow_pickle=False) as saved:
        fields = dict(zip(zip(saved["profile"], saved["speed"]), saved["emission"]))
    with np.load(folder / "truth.npz", allow_pickle=False) as truth:
        frames = [truth["image"]]
    inputs = folder / "inputs" / f"ID{simulation.SOURCE_ID}"
    frames.extend(fits.getdata(inputs / f"{p}.fits") for p in "RC")
    frames.extend(fields[k, v] for k in PROFILES for v in speeds)
    # Display only. The numeric outputs keep the original flux units.
    frames = np.maximum(np.stack(frames)[:, ::-1], 0.0)
    rescaled = np.sqrt(frames / np.maximum(frames.max(axis=(1, 2), keepdims=True), 1.0e-12))
    img = Image.fromarray(np.rint(255 * rescaled.reshape(-1, trial.SIZE)).astype(np.uint8))
    palette = np.array(
        [[12, 27, 50], [34, 81, 131], [8, 152, 158], [159, 216, 153], [255, 236, 152], [255, 253, 230]]
    )
    values = np.linspace(0, 255, len(palette))
    img.putpalette(
        np.stack([np.interp(np.arange(256), values, v) for v in palette.T], axis=1).astype(np.uint8).tobytes()
    )
    out = BytesIO()
    img.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _report(output, cases, speeds):
    """Publish complete grids only, independently verifying fits on the first pass."""
    summaries, curves, web = [], [], []
    for case in cases:
        folder = output / "cases" / case["case"]
        simulation.load_mock(folder)  # Check every staged input, including cached reports.
        saved = json.loads((folder / "scan.json").read_text())
        if (
            saved["design"] != case
            or saved["mock_sha256"] != _sha(folder / "truth.json")
            or len(saved["points"]) != len(PROFILES) * len(speeds)
        ):
            raise ValueError(f"Changed scan for {case['case']}.")
        audit = _audit(folder)
        points = {(p["profile"], p["speed"]): p for p in saved["points"]}
        for p in audit["updates"]:
            points[p["profile"], p["speed"]] = p
        item = dict(case, images=_images(folder, speeds))
        for kind in PROFILES:
            group = [points[kind, v] for v in speeds]
            summary, rows = _summarize(case, kind, group, speeds)
            summary.update(
                retries=sum(k == kind for k, _ in audit["retried"]),
                max_audit_difference=audit["max_discrepancy"],
            )
            summaries.append(summary)
            curves.extend(rows)
            item[kind] = dict(
                best=summary["best_speed"],
                span=int(summary["span4"]),
                groups=summary["groups4"],
                values=[round(p["delta"], 5) for p in rows],
                pa=[round(p["fit_pa"], 1) if p["fit_pa"] is not None else None for p in rows],
                inc=[round(p["fit_inc"], 1) for p in rows],
                rt=[round(p["turnover"], 2) for p in rows],
                chi=[round(p["chi2"], 5) for p in rows],
                penalty=[round(p["penalty"], 5) for p in rows],
                warnings=[p["speed"] for p in rows if not p["success"]],
            )
        web.append(item)
    _table(output / "summary.csv", summaries)
    _table(output / "profiles.csv", curves)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(dict(speeds=speeds, cases=web), allow_nan=False, separators=(",", ":"))
    temp = output / "index.html.tmp"
    temp.write_text(template.replace("__SCAN_DATA__", payload), encoding="utf-8")
    temp.replace(output / "index.html")
    print(f"Saved {len(summaries)} profiles for {len(cases)} cases in {output}", flush=True)


def main(argv=None):
    import multiprocessing
    from dingo.sampling import _run_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Dedicated directory for this experiment")
    parser.add_argument(
        "--repeats", type=int, default=2, help="Paired noise draws in addition to noiseless cases"
    )
    parser.add_argument("--workers", type=int, default=1, help="Independent CPU processes")
    parser.add_argument("--start-method", choices=multiprocessing.get_all_start_methods(), default="spawn")
    parser.add_argument("--report-only", action="store_true", help="Rebuild the report from a completed scan")
    trial._geometry_arguments(parser)
    args = parser.parse_args(argv)
    if args.report_only and any(x is not None for x in (args.map_spacing, args.pa_sigma, args.pa_offset)):
        parser.error("--report-only uses the saved map spacing and PA settings.")
    try:
        geometry = trial._geometry_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    out = args.output.expanduser().resolve()
    if args.workers < 1 or args.repeats < 1:
        parser.error("Use positive workers and repeats.")
    path = out / "design.json"
    if args.report_only and not path.exists():
        parser.error("No saved design in this directory.")
    if out.exists() and any(p.name != ".sampling.lock" for p in out.iterdir()) and not path.exists():
        parser.error("Choose an empty directory or an existing velocity scan.")
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1), _run_lock(out):
        if not args.report_only:
            _run(
                out,
                args.repeats,
                args.workers,
                speeds=SPEEDS,
                start_method=args.start_method,
                geometry=geometry,
            )
        manifest = json.loads(path.read_text())
        if manifest != _identity(manifest["repeats"], SPEEDS, manifest.get("geometry")):
            raise ValueError("Report requires matching design, code and calibration.")
        _report(out, manifest["cases"], manifest["speeds"])


if __name__ == "__main__":
    main()
