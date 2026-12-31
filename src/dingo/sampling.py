"""Checkpointable sampling of a free-map score or a joint Sérsic posterior.

By default the target is ``-.5 min(F >= 0) chi2(theta, F) + log p_kin(theta)``.
These intervals condition on a profiled map. In Sérsic mode the sampler
includes all seven light parameters. Coverage needs separate validation.
"""

import hashlib
import json
import multiprocessing
import os
import platform
import time
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import emcee
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits

from .config import _json, _plain, _sha
from .grism import _calibration_hashes
from .likelihood import _profile_map
from .model import SourceModel
from .optimization import SCHEMA as RECOVERY_SCHEMA
from .optimization import calibration_identity, input_identity, model_identity, resolved_settings

SCHEMA = "dingo-profile-score-sampling-v1"
TARGET = "Profile-score distribution; not a map-marginalized Bayesian posterior or calibrated confidence distribution."
_WORKER_MODEL = None
_WORKER_SETTINGS = None
_WORKER_ERROR = None
_WORKER_LIMITER = None


class ProfileSolveError(RuntimeError):
    """A numerical inner-solve failure, never a physical support rejection."""


def _load_model(settings, *, device="cpu"):
    if settings.get("dtype") != "float64":
        raise ValueError("Profile sampling requires a float64 recovery fit.")
    return SourceModel(
        settings["source_id"],
        data_dir=settings["data_dir"],
        center=settings["starts"][0]["start_center"],
        free_center=True,
        center_bounds=settings["center_bounds"],
        inclination_mean=settings["inclination_mean"],
        inclination_sigma=settings["inclination_sigma"],
        use_inclination_prior=settings["use_inclination_prior"],
        pa_mean=settings.get("pa_mean"),
        pa_sigma=settings.get("pa_sigma"),
        noise_sigma=settings["noise_sigma"],
        max_velocity=settings["max_velocity"],
        device=device,
        dtype=torch.float64,
        psf_sigma_pixels=settings.get("psf_sigma_pixels", 0.0),
        instrumental_response=settings.get("instrumental_response", "gaussian"),
        response_scales=settings.get("response_scales", (1.0, 1.0)),
        support_radius=settings.get("support_radius"),
        r_offset_limit=settings.get("r_offset_limit", 10.0),
        subpixel=settings.get("subpixel", 1),
        support_light_fraction=settings.get("support_light_fraction"),
        center_prior_mean=settings.get("center_prior_mean"),
        center_prior_sigma=settings.get("center_prior_sigma"),
        map_spacing=settings.get("map_spacing"),
        velocity_prior=settings.get("velocity_prior"),
        prior_radius=settings.get("prior_radius"),
        **{k: settings[k] for k in ("emission", "grisms") if k in settings},
    )


def _select_candidates(record, recovery_dir, param_names):
    """Validate saved fits and choose the two lowest finite profile scores."""
    candidates = []
    for attempt in record["attempts"]:
        path = Path(recovery_dir) / f"start_{int(attempt['index'])}" / "fit.npz"
        if attempt.get("fit_sha256"):
            if not path.is_file() or _sha(path) != attempt["fit_sha256"]:
                raise ValueError(f"Saved fit artifact changed: {path}")
        if not (
            attempt.get("finished")
            and attempt.get("inner_success")
            and np.isfinite(attempt.get("profile_score", np.nan))
        ):
            continue
        if not attempt.get("fit_sha256"):
            raise ValueError("A finite optimizer candidate lacks its saved-fit hash.")
        with np.load(path, allow_pickle=False) as saved:
            theta = np.array(saved["theta"], dtype=float)
            if saved["param_names"].astype(str).tolist() != list(param_names):
                raise ValueError("Saved optimizer parameter order changed.")
        if theta.shape != (len(param_names),) or not np.isfinite(theta).all():
            raise ValueError("Saved optimizer candidate is not a finite parameter vector.")
        candidates.append(
            dict(
                index=int(attempt["index"]),
                theta=theta,
                profile_score=float(attempt["profile_score"]),
                fit_sha256=attempt["fit_sha256"],
            )
        )
    candidates.sort(key=lambda item: (item["profile_score"], item["index"]))
    if not candidates:
        raise ValueError("No finite, successful inner-map optimizer candidates exist.")
    if record.get("selected_start") != candidates[0]["index"]:
        raise ValueError("Recovery selection does not agree with the lowest saved score.")
    if record.get("portable"):
        return distinct(candidates, window=5.0)
    return candidates[:2]


def _load_recovery(recovery_dir):
    directory = Path(recovery_dir).expanduser().resolve()
    record = json.loads((directory / "profile_recovery.json").read_text())
    if record.get("schema") != RECOVERY_SCHEMA or record.get("status") != "finished":
        raise ValueError("Supply a completed profile_recovery.json run.")
    identity = record["identity"]
    for name, expected in identity["code_sha256"].items():
        if (
            Path(name).name != name
            or not Path(__file__).with_name(name).is_file()
            or _sha(Path(__file__).with_name(name)) != expected
        ):
            raise ValueError(f"Recovery inference code changed: {name}")
    settings = resolved_settings(record, directory)
    portable = record.get("portable", False)
    hashes = _calibration_hashes(
        settings["data_dir"], settings["source_id"], settings.get("instrumental_response", "gaussian")
    )
    if calibration_identity(hashes, portable) != identity["calibration_sha256"]:
        raise ValueError("Recovery calibration changed.")
    model = _load_model(settings)
    if input_identity(model, portable) != identity["inputs"]:
        raise ValueError("Recovery input files changed.")
    expected_size = 15 if settings.get("emission") == "sersic" else 8
    if len(model.param_names) != expected_size or not model.free_center:
        raise ValueError("Recovery parameter layout does not match the emission method.")
    if model_identity(model, portable) != record["model_configuration"]:
        raise ValueError("Recovered model settings no longer reproduce the saved model.")
    candidates = _select_candidates(record, directory, model.param_names)
    if any(not np.isfinite(model.log_prior(item["theta"])) for item in candidates):
        raise ValueError("An initialization candidate lies outside the unchanged prior support.")
    return record, model, candidates


def _active(model):
    """emcee may only walk identifiable coordinates, never a constant zero."""
    keep = np.ones(len(model.param_names), dtype=bool)
    if getattr(model, "grisms", "RC") != "RC":
        keep[3:5] = False
    return keep


def _restore_shifts(values):
    """Convert single-pupil sampler coordinates back to the physical output order."""
    return np.insert(values, [3, 3], 0.0, axis=-1)


def _initial_positions(model, candidates, walkers, seed, ensemble_index, jitter_scale=0.02):
    """Independently seeded, balanced mixture around score-selected candidates."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(ensemble_index), 0]))
    assignment = np.arange(walkers) % len(candidates)
    rng.shuffle(assignment)
    positions = np.empty((walkers, len(model.param_names)), dtype=float)
    scale = np.asarray(model.parameter_scales, dtype=float) * jitter_scale
    active = _active(model)
    for index, branch in enumerate(assignment):
        for _ in range(10000):
            proposal = np.asarray(candidates[branch]["theta"]) + rng.normal(size=len(scale)) * scale
            proposal[2] %= 2 * np.pi
            if len(proposal) == 15:
                proposal[13] %= np.pi
            proposal[~active] = 0.0
            if np.isfinite(model.log_prior(proposal)):
                positions[index] = proposal
                break
        else:
            raise ValueError("Cannot initialize walkers inside the kinematic prior bounds.")
    return positions[:, active]


def _evaluate_profile(model, theta, solver_settings):
    """Return a score; only a kinematic support violation returns -infinity."""
    prior = float(model.log_prior(theta))
    if not np.isfinite(prior):
        return -np.inf
    if getattr(model, "emission_model", "free") == "sersic":
        with torch.no_grad():
            chi2 = float(model.chi2(theta, emission=model.sersic_map(theta)))
        if not np.isfinite(chi2):
            raise ProfileSolveError("Nonfinite Sersic likelihood.")
        return prior - 0.5 * chi2
    if solver_settings.get("map_treatment", "profile") != "profile":
        raise ValueError("Only nonnegative profile fits are supported.")
    options = dict(
        noisy=True,
        tolerance=solver_settings["map_tolerance"],
        max_iterations=solver_settings["map_max_iterations"],
        max_linear_iterations=solver_settings["map_max_linear_iterations"],
    )
    if solver_settings["fast_nnls"]:
        from .nnls import profile_map

        options["score_tolerance"] = solver_settings["score_tolerance"]
        solution = profile_map(model, theta, **options)
    else:
        solution = _profile_map(model, theta, **options)
    chi2 = solution.get("chi2")
    if not solution.get("success") or chi2 is None or not np.isfinite(chi2) or chi2 < 0:
        raise ProfileSolveError(
            f"Inner emission-map solve failed at theta={np.asarray(theta).tolist()}: "
            f"{solution.get('message', 'no finite successful chi2')}"
        )
    if solver_settings["fast_nnls"]:
        gap = solution.get("score_error_upper_bound", np.inf)
        if not np.isfinite(gap) or gap > solver_settings["score_tolerance"]:
            raise ProfileSolveError(
                f"Uncertified inner-map score at theta={np.asarray(theta).tolist()}: bound={gap}"
            )
    return -0.5 * float(chi2) + prior


def _initialize_worker(model_settings, solver_settings, expected_inputs):
    global _WORKER_MODEL, _WORKER_SETTINGS, _WORKER_ERROR, _WORKER_LIMITER
    try:
        torch.set_num_threads(1)
        _WORKER_LIMITER = threadpool_limits(limits=1)
        _WORKER_MODEL = _load_model(model_settings)
        if _WORKER_MODEL.input_records != expected_inputs:
            raise ValueError("Input files changed before worker initialization.")
        _WORKER_SETTINGS = solver_settings
        _WORKER_ERROR = None
    except Exception as exc:
        # Raising from Pool's initializer can cause an endless worker respawn.
        _WORKER_ERROR = f"{type(exc).__name__}: {exc}"


def _worker_log_prob(theta):
    if _WORKER_ERROR is not None:
        raise RuntimeError(f"Profile worker initialization failed: {_WORKER_ERROR}")
    if getattr(_WORKER_MODEL, "grisms", "RC") != "RC":
        theta = _restore_shifts(theta)
    return _evaluate_profile(_WORKER_MODEL, theta, _WORKER_SETTINGS)


class _CountingMap:
    def __init__(self, pool=None, evaluations=0):
        self.pool = pool
        self.evaluations = int(evaluations)

    def map(self, function, iterable):
        values = list(iterable)
        self.evaluations += len(values)
        return list(map(function, values)) if self.pool is None else self.pool.map(function, values)


class _TrackedMove(emcee.moves.Move):
    """Count committed transitions without adding randomness or adaptation."""

    def __init__(self, move, name):
        self.move, self.name = move, name
        self.proposed = self.accepted = 0

    def propose(self, model, state):
        result, accepted = self.move.propose(model, state)
        self.proposed += len(accepted)
        self.accepted += int(np.sum(accepted))
        return result, accepted

    def tune(self, state, accepted):
        return self.move.tune(state, accepted)


def _move_statistics(moves):
    return dict(
        scope="Cumulative committed transitions including warmup",
        moves={
            move.name: dict(
                proposed=move.proposed,
                accepted=move.accepted,
                acceptance_fraction=(move.accepted / move.proposed if move.proposed else None),
            )
            for move in moves
        },
    )


def _restore_move_statistics(moves, statistics):
    if statistics is None:
        return
    rows = statistics.get("moves", {})
    if set(rows) != {move.name for move in moves}:
        raise ValueError("Checkpoint move counters do not match the frozen move mixture.")
    for move in moves:
        proposed, accepted = rows[move.name]["proposed"], rows[move.name]["accepted"]
        if (
            int(proposed) != proposed
            or int(accepted) != accepted
            or proposed < 0
            or not 0 <= accepted <= proposed
        ):
            raise ValueError("Invalid checkpoint move counters.")
        move.proposed, move.accepted = int(proposed), int(accepted)


def _atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _rng_fields(state):
    return dict(
        rng_name=np.asarray(state[0]),
        rng_keys=np.asarray(state[1], dtype=np.uint32),
        rng_position=np.asarray(state[2]),
        rng_has_gauss=np.asarray(state[3]),
        rng_cached_gaussian=np.asarray(state[4]),
    )


def _rng_from_saved(saved):
    return (
        str(saved["rng_name"].item()),
        saved["rng_keys"].copy(),
        int(saved["rng_position"]),
        int(saved["rng_has_gauss"]),
        float(saved["rng_cached_gaussian"]),
    )


def _checkpoint(
    path, backend, state, identity_hash, warmup_accepted, evaluations, elapsed, backend_kind, move_statistics
):
    arrays = dict(
        identity_hash=np.asarray(identity_hash),
        iteration=np.asarray(backend.iteration),
        coords=state.coords,
        log_prob=state.log_prob,
        accepted=backend.accepted,
        warmup_accepted=warmup_accepted,
        evaluations=np.asarray(evaluations),
        elapsed_seconds=np.asarray(elapsed),
        move_statistics_json=np.asarray(json.dumps(move_statistics, sort_keys=True)),
        **_rng_fields(state.random_state),
    )
    if backend_kind == "npz":
        arrays.update(
            chain=backend.chain[: backend.iteration], chain_log_prob=backend.log_prob[: backend.iteration]
        )
    _atomic_npz(path, **arrays)


def _restore_checkpoint(path, backend, identity_hash, backend_kind):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["identity_hash"].item()) != identity_hash:
            raise ValueError("Checkpoint identity differs from this run.")
        iteration = int(saved["iteration"])
        state = emcee.State(
            saved["coords"].copy(), log_prob=saved["log_prob"].copy(), random_state=_rng_from_saved(saved)
        )
        accepted = saved["accepted"].copy()
        warmup_accepted = saved["warmup_accepted"].copy()
        evaluations = int(saved["evaluations"])
        elapsed = float(saved["elapsed_seconds"])
        statistics = json.loads(str(saved["move_statistics_json"].item()))
        if backend_kind == "hdf5":
            if backend.iteration < iteration:
                raise ValueError("HDF chain is shorter than the committed checkpoint.")
            if iteration:
                with backend.open("r") as handle:
                    group = handle[backend.name]
                    if not np.array_equal(group["chain"][iteration - 1], state.coords) or not np.array_equal(
                        group["log_prob"][iteration - 1], state.log_prob
                    ):
                        raise ValueError("Committed chain endpoint and checkpoint disagree.")
            # A crash can leave uncommitted HDF steps. Roll them back to the
            # atomically published RNG/acceptance checkpoint, including warmup.
            with backend.open("a") as handle:
                group = handle[backend.name]
                group.attrs["iteration"] = iteration
                group["accepted"][:] = accepted
                for index, value in enumerate(state.random_state):
                    group.attrs[f"random_state_{index}"] = value
        else:
            backend.chain = saved["chain"].copy()
            backend.log_prob = saved["chain_log_prob"].copy()
            backend.iteration = iteration
            backend.accepted = accepted
            backend.random_state = state.random_state
    return state, warmup_accepted, evaluations, elapsed, statistics


def _export_samples(path, backend, warmup, warmup_accepted, names, completed, identity):
    count = max(0, backend.iteration - warmup)
    if count:
        chain = backend.get_chain(discard=warmup)
        if chain.shape[-1] != len(names):
            chain = _restore_shifts(chain)
        log_prob = backend.get_log_prob(discard=warmup)
        acceptance = (backend.accepted - warmup_accepted) / count
    else:
        chain = np.empty((0, backend.shape[0], len(names)))
        log_prob = np.empty((0, backend.shape[0]))
        acceptance = np.zeros(backend.shape[0])
    _atomic_npz(
        path,
        chain=chain,
        log_prob=log_prob,
        param_names=np.asarray(names, dtype=str),
        acceptance_fraction=acceptance,
        completed=np.asarray(completed),
        completed_warmup=np.asarray(min(backend.iteration, warmup)),
        completed_draws=np.asarray(count),
        provenance_json=np.asarray(json.dumps(_plain(identity), sort_keys=True)),
        target=np.asarray(identity["target"]),
    )


@contextmanager
def _run_lock(directory):
    import fcntl

    with (directory / ".sampling.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another sampler is writing to this output directory.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def sample_profile(
    recovery_dir,
    output_dir,
    *,
    walkers=64,
    warmup=1000,
    draws=4000,
    seed=20261104,
    ensemble_index=0,
    workers=1,
    fast_nnls=True,
    chunk_steps=20,
    max_steps_this_call=None,
    export_every=200,
    jitter_scale=0.02,
    map_tolerance=None,
    map_max_iterations=None,
    map_max_linear_iterations=None,
    score_tolerance=1e-6,
    backend="auto",
    progress=True,
    initialization="balanced",
    device="cpu",
):
    """Sample one independent ensemble; permit exact restart and draw extension.

    ``recovery_dir`` contains a completed truth-blind profile optimizer run.
    Single-grism runs fix the two relative shifts. Sérsic runs sample all
    seven light parameters. ``initialization='balanced'`` uses a mixture around the
    best finite optimizer candidates. ``'best_fit'`` uses only the lowest-score
    candidate. Selection never uses truth or guarantees outer convergence.
    Both ensembles receive independent perturbations. ``jitter_scale`` multiplies
    the model's parameter scales, not the fitted parameter values. These options
    change only starting positions, never the sampled target or prior support.

    ``draws`` is the requested total retained length, not an increment.
    ``max_steps_this_call`` limits work across warmup and retained steps; it
    does not change the frozen target. ``workers``, chunking, and export
    frequency may change on restart. Sampling moves never adapt.

    HDF stores every step when h5py is available. An atomic checkpoint is the
    commit boundary and includes the exact RNG and warmup state. A terminated
    partial chunk is replayed from that boundary. The NPZ fallback also keeps
    the full chain in its atomic checkpoint. ``samples.npz`` contains retained
    draws only and is published periodically and on every normal return.

    Inner numerical failures raise ProfileSolveError and preserve the last
    valid checkpoint. They never masquerade as excluded physical parameters.
    Return the same progress/provenance record saved as profile_sampling.json.
    """
    for name, value, minimum in (
        ("walkers", walkers, 12),
        ("warmup", warmup, 0),
        ("draws", draws, 1),
        ("seed", seed, 0),
        ("ensemble_index", ensemble_index, 0),
        ("workers", workers, 1),
        ("chunk_steps", chunk_steps, 1),
        ("export_every", export_every, 1),
    ):
        if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if walkers % 2:
        raise ValueError("Use an even number of walkers.")
    walkers, warmup, draws, seed, ensemble_index, workers, chunk_steps, export_every = map(
        int, (walkers, warmup, draws, seed, ensemble_index, workers, chunk_steps, export_every)
    )
    if not isinstance(fast_nnls, (bool, np.bool_)):
        raise ValueError("fast_nnls must be boolean.")
    if max_steps_this_call is not None and (
        isinstance(max_steps_this_call, bool)
        or int(max_steps_this_call) != max_steps_this_call
        or max_steps_this_call < 0
    ):
        raise ValueError("max_steps_this_call must be None or a nonnegative integer.")
    if initialization not in ("balanced", "best_fit"):
        raise ValueError("initialization must be 'balanced' or 'best_fit'.")
    if isinstance(jitter_scale, (bool, np.bool_)) or not np.isfinite(jitter_scale) or jitter_scale <= 0:
        raise ValueError("jitter_scale must be positive and finite.")
    if not np.isfinite(score_tolerance) or score_tolerance <= 0:
        raise ValueError("score_tolerance must be positive and finite.")
    if backend not in ("auto", "hdf5", "npz"):
        raise ValueError("backend must be auto, hdf5, or npz.")
    if device not in ("cpu", "cuda"):
        raise ValueError("Select cpu or cuda before starting an ensemble.")
    directory = Path(recovery_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    recovery, model, candidates = _load_recovery(directory)
    active = _active(model)
    ndim = int(active.sum())
    if walkers < 2 * ndim:
        raise ValueError(f"Use at least {2 * ndim} walkers for {ndim} sampled parameters.")
    sersic = getattr(model, "emission_model", "free") == "sersic"
    if device == "cuda" and (sersic or not active.all()):
        raise ValueError("CUDA sampling supports free emission with RC only. Use --device cpu.")
    if sersic:
        fast_nnls = False
    available_candidates = candidates
    if initialization == "best_fit":
        candidates = candidates[:1]
    settings = resolved_settings(recovery, directory)
    portable = recovery.get("portable", False)
    source_root = Path(settings["data_dir"])
    if (
        destination == directory
        or destination == source_root
        or source_root in destination.parents
        or destination in source_root.parents
    ):
        raise ValueError("Keep sampling outputs separate from recovery manifests and source inputs.")
    solver_settings = dict(
        fast_nnls=bool(fast_nnls),
        score_tolerance=float(score_tolerance),
        map_tolerance=float(
            map_tolerance
            if map_tolerance is not None
            else (min(settings["map_tolerance"], 1e-11) if fast_nnls else settings["map_tolerance"])
        ),
        map_max_iterations=map_max_iterations
        if map_max_iterations is not None
        else max(settings["map_max_iterations"], 400 if fast_nnls else 0),
        map_max_linear_iterations=map_max_linear_iterations
        if map_max_linear_iterations is not None
        else max(settings["map_max_linear_iterations"], 4000 if fast_nnls else 0),
    )
    if not np.isfinite(solver_settings["map_tolerance"]) or solver_settings["map_tolerance"] <= 0:
        raise ValueError("map_tolerance must be positive and finite.")
    for key in ("map_max_iterations", "map_max_linear_iterations"):
        value = solver_settings[key]
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
        solver_settings[key] = int(value)
    code_files = [Path(__file__)]
    target = TARGET
    if settings.get("map_treatment", "profile") != "profile":
        raise ValueError("Only nonnegative profile fits are supported.")
    if sersic:
        target = "Joint posterior for disk kinematics, Sersic shape and nonnegative footprint flux."
        SOLVER_VERSION = "joint-sersic-v1"
    elif fast_nnls:
        from .nnls import SOLVER_VERSION

        code_files.append(Path(__file__).with_name("nnls.py"))
    else:
        SOLVER_VERSION = "scipy-lsq-linear-baseline"
    move_recipe = [["StretchMove(a=2)", 0.8], ["DEMove(default)", 0.2]]
    if portable or sersic or not active.all():
        move_recipe = [["circular stretch", 0.8], ["circular DE", 0.2]]
        if len(available_candidates) > 1:
            move_recipe = [["circular stretch", 0.6], ["circular DE", 0.2], ["mode jump", 0.2]]
    if device == "cuda":
        if not fast_nnls or solver_settings.get("map_treatment", "profile") != "profile":
            raise ValueError("CUDA requires certified profile NNLS.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select --device cpu or install a CUDA build of PyTorch.")
        code_files.append(Path(__file__).with_name("gpu.py"))
    manifest = directory / "profile_recovery.json"
    identity = _plain(
        dict(
            recovery_manifest=os.path.relpath(manifest, destination) if portable else str(manifest),
            recovery_manifest_sha256=_sha(directory / "profile_recovery.json"),
            recovery_identity=recovery["identity"],
            candidates=candidates,
            available_candidates=available_candidates,
            sampling=dict(
                walkers=int(walkers),
                warmup=int(warmup),
                seed=int(seed),
                ensemble_index=int(ensemble_index),
                jitter_scale=float(jitter_scale),
                initialization=initialization,
                device=device,
                solver=solver_settings,
                solver_version=SOLVER_VERSION,
                moves=move_recipe,
            ),
            proposal=None,
            code_sha256={p.name: _sha(p) for p in code_files},
            runtime=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                torch=torch.__version__,
                emcee=emcee.__version__,
            ),
            target=target,
        )
    )
    if not active.all() or sersic:
        identity["sampling"]["sampled_parameters"] = [
            name for name, use in zip(model.param_names, active) if use
        ]
    identity_hash = _digest(identity)
    path = destination / "profile_sampling.json"
    if destination.exists() and not path.exists() and any(destination.iterdir()):
        raise ValueError("Refusing a nonempty unmarked sampling directory.")
    destination.mkdir(parents=True, exist_ok=True)
    with _run_lock(destination), threadpool_limits(limits=1):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return _sample_locked(
                path,
                directory,
                destination,
                recovery,
                model,
                identity,
                identity_hash,
                candidates,
                solver_settings,
                walkers,
                warmup,
                draws,
                seed,
                ensemble_index,
                workers,
                chunk_steps,
                max_steps_this_call,
                export_every,
                jitter_scale,
                backend,
                progress,
            )
        finally:
            torch.set_num_threads(previous_threads)


def _sample_locked(
    path,
    directory,
    destination,
    recovery,
    model,
    identity,
    identity_hash,
    candidates,
    solver_settings,
    walkers,
    warmup,
    draws,
    seed,
    ensemble_index,
    workers,
    chunk_steps,
    max_steps_this_call,
    export_every,
    jitter_scale,
    backend_choice,
    progress,
):
    if path.exists():
        record = json.loads(path.read_text())
        if record.get("schema") != SCHEMA or record.get("identity") != identity:
            raise ValueError(
                "Sampling inputs, code, initialization or settings changed; use a new directory."
            )
        backend_kind = record["backend"]
        if backend_choice != "auto" and backend_choice != backend_kind:
            raise ValueError("Cannot change the backend of an existing sampling run.")
        if draws < record.get("completed_draws", 0):
            raise ValueError("Requested retained length cannot discard committed samples.")
    else:
        backend_kind = backend_choice
        if backend_kind == "auto":
            try:
                import h5py  # noqa: F401

                backend_kind = "hdf5"
            except ImportError:
                backend_kind = "npz"
        record = dict(
            schema=SCHEMA,
            identity=identity,
            identity_hash=identity_hash,
            backend=backend_kind,
            status="initializing",
            created_utc=datetime.now(timezone.utc).isoformat(),
            completed_warmup=0,
            completed_draws=0,
            evaluations=0,
            elapsed_seconds=0.0,
            emission_constraints=recovery["emission_constraints"],
        )
    record.update(
        requested_draws=int(draws),
        requested_workers=int(workers),
        chunk_steps=int(chunk_steps),
        status="initializing",
        error=None,
    )
    _json(path, record)
    checkpoint_path = destination / "checkpoint.npz"
    active = _active(model)
    ndim = int(active.sum())
    if backend_kind == "hdf5":
        backend = emcee.backends.HDFBackend(str(destination / "chain.h5"))
        if not checkpoint_path.exists():
            backend.reset(walkers, ndim)
    else:
        backend = emcee.backends.Backend()
        backend.reset(walkers, ndim)
    state = None
    warmup_accepted = np.zeros(walkers)
    evaluations = 0
    previous_elapsed = 0.0
    committed_statistics = None
    if checkpoint_path.exists():
        state, warmup_accepted, evaluations, previous_elapsed, committed_statistics = _restore_checkpoint(
            checkpoint_path, backend, identity_hash, backend_kind
        )
    started = time.monotonic()
    pool = None
    settings = resolved_settings(recovery, directory)
    portable = recovery.get("portable", False)
    cuda = identity["sampling"]["device"] == "cuda"
    global _WORKER_MODEL, _WORKER_SETTINGS, _WORKER_ERROR
    _WORKER_MODEL, _WORKER_SETTINGS, _WORKER_ERROR = model, solver_settings, None
    if workers > 1 and not cuda:
        try:
            pool = multiprocessing.get_context("spawn").Pool(
                processes=workers,
                initializer=_initialize_worker,
                initargs=(settings, solver_settings, model.input_records),
            )
        except (OSError, PermissionError) as exc:
            warnings.warn(f"Cannot create worker pool; continuing serially: {exc}", RuntimeWarning)
            record["worker_fallback"] = f"{type(exc).__name__}: {exc}"
    record["actual_workers"] = workers if pool is not None else 1
    counted = _CountingMap(pool, evaluations)
    stretch, de = emcee.moves.StretchMove(a=2.0), emcee.moves.DEMove()
    circular = portable or "sampled_parameters" in identity["sampling"]
    if circular:
        stretch, de = CircularMove(stretch), CircularMove(de)
    tracked = [_TrackedMove(stretch, "stretch"), _TrackedMove(de, "de")]
    weights = [0.8, 0.2]
    modes = identity["available_candidates"]
    if circular and len(modes) > 1:
        tracked.append(_TrackedMove(emcee.moves.MHMove(mode_proposal(modes, active), ndim=ndim), "mode_jump"))
        weights = [0.6, 0.2, 0.2]
    _restore_move_statistics(tracked, committed_statistics)
    if cuda:
        from .gpu import BatchedProfile

        batch = BatchedProfile(_load_model(settings, device="cuda"), model, solver_settings)

        def evaluate(positions):
            counted.evaluations += len(positions)
            return batch(positions)
    else:
        evaluate = _worker_log_prob
    sampler = emcee.EnsembleSampler(
        walkers,
        ndim,
        evaluate,
        vectorize=cuda,
        pool=None if cuda else counted,
        backend=backend,
        moves=list(zip(tracked, weights)),
    )

    def validate():
        model.validate_inputs()
        if _sha(directory / "profile_recovery.json") != identity["recovery_manifest_sha256"]:
            raise ValueError("Recovery manifest changed during sampling.")
        for name, expected in (identity["code_sha256"] | recovery["identity"]["code_sha256"]).items():
            if _sha(Path(__file__).with_name(name)) != expected:
                raise ValueError(f"Inference code changed during sampling: {name}")
        hashes = _calibration_hashes(
            settings["data_dir"], settings["source_id"], settings.get("instrumental_response", "gaussian")
        )
        if calibration_identity(hashes, portable) != recovery["identity"]["calibration_sha256"]:
            raise ValueError("Calibration changed during sampling.")
        for candidate in identity["available_candidates"]:
            if _sha(directory / f"start_{candidate['index']}" / "fit.npz") != candidate["fit_sha256"]:
                raise ValueError("An initialization fit changed during sampling.")

    def publish(status, export=False):
        count = max(0, backend.iteration - warmup)
        acceptance = (backend.accepted - warmup_accepted) / count if count else np.zeros(walkers)
        record.update(
            status=status,
            completed_warmup=min(backend.iteration, warmup),
            completed_draws=count,
            checkpoint_iteration=backend.iteration,
            evaluations=counted.evaluations,
            elapsed_seconds=previous_elapsed + time.monotonic() - started,
            acceptance_fraction=acceptance.tolist(),
            move_statistics=_move_statistics(tracked),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        if cuda:
            record["cuda_this_call"] = batch.statistics()
        _json(path, record)
        if export:
            _export_samples(
                destination / "samples.npz",
                backend,
                warmup,
                warmup_accepted,
                model.param_names,
                count >= draws,
                identity,
            )
        if progress:
            print(
                f"Profile ensemble {ensemble_index}: warmup {min(backend.iteration, warmup)}/{warmup}, "
                f"retained {count}/{draws}, evaluations {counted.evaluations}, "
                f"elapsed {record['elapsed_seconds']:.1f}s, status {status}",
                flush=True,
            )

    try:
        if state is None:
            positions = _initial_positions(model, candidates, walkers, seed, ensemble_index, jitter_scale)
            random_seed = int(
                np.random.SeedSequence([int(seed), int(ensemble_index), 1]).generate_state(1)[0]
            )
            random_state = np.random.RandomState(random_seed).get_state()
            sampler.random_state = random_state
            log_prob, blobs = sampler.compute_log_prob(positions)
            if not np.isfinite(log_prob).all() or blobs is not None:
                raise ProfileSolveError(
                    "Initialization did not produce finite profile scores for all walkers."
                )
            state = emcee.State(positions, log_prob=log_prob, random_state=random_state)
            validate()
            _checkpoint(
                checkpoint_path,
                backend,
                state,
                identity_hash,
                warmup_accepted,
                counted.evaluations,
                previous_elapsed + time.monotonic() - started,
                backend_kind,
                _move_statistics(tracked),
            )
        sampler.random_state = state.random_state
        limit = warmup + draws
        if max_steps_this_call is not None:
            limit = min(limit, backend.iteration + int(max_steps_this_call))
        last_export = backend.iteration
        publish("running", export=not (destination / "samples.npz").exists())
        while backend.iteration < limit:
            count = min(chunk_steps, limit - backend.iteration)
            if backend.iteration < warmup:
                count = min(count, warmup - backend.iteration)
            state = sampler.run_mcmc(state, count, progress=False)
            if backend.iteration == warmup:
                warmup_accepted = backend.accepted.copy()
            validate()
            _checkpoint(
                checkpoint_path,
                backend,
                state,
                identity_hash,
                warmup_accepted,
                counted.evaluations,
                previous_elapsed + time.monotonic() - started,
                backend_kind,
                _move_statistics(tracked),
            )
            export = backend.iteration - last_export >= export_every
            publish("running", export=export)
            if export:
                last_export = backend.iteration
        publish("finished" if backend.iteration >= warmup + draws else "paused", export=True)
    except BaseException as exc:
        # Revert every uncommitted step. Numerical exceptions cannot leave a
        # partial chain falsely marked complete or alter the resumed RNG path.
        record["error"] = f"{type(exc).__name__}: {exc}"
        if checkpoint_path.exists():
            state, warmup_accepted, committed_evaluations, committed_elapsed, committed_statistics = (
                _restore_checkpoint(checkpoint_path, backend, identity_hash, backend_kind)
            )
            _restore_move_statistics(tracked, committed_statistics)
            record["evaluations_before_error"] = counted.evaluations
            counted.evaluations = committed_evaluations
        publish("interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed", export=True)
        raise
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    return record


TURN = 2 * np.pi
# Existing v6 thresholds in physical parameter order.
TOLERANCE = np.array([20.0, 0.5, np.deg2rad(5.0), 0.2, 0.2, np.deg2rad(2.0), 0.3, 0.3])


def difference(a, b):
    delta = np.subtract(a, b, dtype=float)
    delta[..., 2] = (delta[..., 2] + np.pi) % TURN - np.pi
    if delta.shape[-1] == 15:
        delta[..., 13] = (delta[..., 13] + np.pi / 2) % np.pi - np.pi / 2
    return delta


def distinct(candidates, *, window=np.inf):
    """Keep the best representative of each mode, in score order."""
    ordered = sorted(candidates, key=lambda item: item["profile_score"])
    kept = []
    for item in ordered:
        if item["profile_score"] > ordered[0]["profile_score"] + window:
            break
        tolerance = TOLERANCE
        if len(item["theta"]) == 15:
            # Compare centroids, scale, index, axis ratio and light angle.
            # Flux is a single linear normalization for a given shape.
            tolerance = np.r_[TOLERANCE, 0.3, 0.3, 0.5, 0.2, 0.05, np.deg2rad(5.0), np.inf]
        if all(np.any(np.abs(difference(item["theta"], other["theta"])) > tolerance) for other in kept):
            kept.append(item)
    return kept


class CircularMove(emcee.moves.RedBlueMove):
    """Use an independent random chart for each red/blue half-step.

    Each chart is a measure-preserving change of coordinates. Reject proposals
    leaving its interval *before* transforming back, so stretch factors and
    differential-evolution symmetry remain valid. Wrapping unrestricted stretch
    proposals directly would give them multiple preimages.
    """

    def __init__(self, move):
        super().__init__()
        self.move = move

    def setup(self, coords):
        self.move.setup(coords)

    def get_proposal(self, sample, complement, random):
        periods = {2: TURN}
        if sample.shape[1] in (13, 15):
            periods[sample.shape[1] - 2] = np.pi
        origins = {i: random.uniform(0.0, period) for i, period in periods.items()}

        def rotate(points):
            rotated = points.copy()
            for i, period in periods.items():
                rotated[:, i] = (points[:, i] - origins[i]) % period
            return rotated

        proposal, factors = self.move.get_proposal(rotate(sample), [rotate(c) for c in complement], random)
        for i, period in periods.items():
            angle = proposal[:, i]
            proposal[:, i] = np.where((angle >= 0.0) & (angle < period), (angle + origins[i]) % period, -1.0)
        return proposal, factors


def mode_proposal(candidates, active=None):
    """Freeze both signs of every displacement. Never condition on the current mode."""
    shifts = np.array(
        [difference(a["theta"], b["theta"]) for i, a in enumerate(candidates) for b in candidates[:i]]
    )
    if not len(shifts):
        raise ValueError("Mode jumps require distinct solutions.")
    if active is not None:
        shifts = shifts[:, active]

    def propose(coords, random):
        indices = random.randint(len(shifts), size=len(coords))
        sign = random.choice([-1.0, 1.0], size=(len(coords), 1))
        proposal = coords + sign * shifts[indices]
        proposal[:, 2] %= TURN
        if coords.shape[1] in (13, 15):
            proposal[:, -2] %= np.pi
        return proposal, np.zeros(len(coords))

    return propose
