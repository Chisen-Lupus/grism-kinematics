"""Profile-score sampling must preserve its target and resumable RNG state.

The tiny target is deliberately cheap enough to run the real emcee transitions.
It tests orchestration without claiming anything about scientific coverage.
"""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dingo import grism
from dingo import optimization as recovery
from dingo.model import SourceModel as RealSourceModel

NAMES = (
    "velocity.V_rot",
    "velocity.R_v",
    "velocity.theta_v",
    "image.R.dx",
    "image.R.dy",
    "velocity.inc_v",
    "velocity.x0_v",
    "velocity.y0_v",
)


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """Make genuine recovery metadata around a small analytic sampled target."""
    from dingo import sampling

    data = tmp_path / "inputs"
    source = data / "ID9000001"
    source.mkdir(parents=True)
    for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml"):
        (source / name).write_text(name)
    # If inference opens truth, parsing this must fail, independently of values.
    forbidden = tmp_path / "truth.json"
    forbidden.write_text("deliberately invalid JSON: inference must never read me")
    calibration = tmp_path / "calibration.dat"
    calibration.write_text("fixed calibration")
    state = SimpleNamespace(
        data=data,
        recovery=tmp_path / "recovery",
        output=tmp_path / "samples",
        calibration=calibration,
        truth=forbidden,
        model_calls=[],
        map_calls=[],
        map_error=None,
        map_error_after=None,
        map_success=True,
        map_nonfinite=False,
        sampling=sampling,
    )

    class Model:
        param_names = NAMES
        parameter_scales = np.array([200.0, 5.0, 1.0, 1.0, 1.0, np.deg2rad(5.0), 5.0, 5.0])
        theta_bounds = (
            np.array([0.0, 0.5, 0.0, -10.0, -10.0, np.deg2rad(5.0), 10.0, 10.0]),
            np.array([2000.0, 40.0, 2 * np.pi, 10.0, 10.0, np.deg2rad(85.0), 70.0, 70.0]),
        )
        log_prior = RealSourceModel.log_prior
        prior_penalty = RealSourceModel.prior_penalty
        _tensor = RealSourceModel._tensor

        def __init__(self, source_id, **kwargs):
            state.model_calls.append(dict(source_id=source_id, **kwargs))
            self.input_records = {
                name: {"path": str(source / name), "sha256": recovery._sha(source / name)}
                for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml")
            }
            self.configuration = {"direct_model": {"free_center": True}}
            self.inclination_mean = kwargs["inclination_mean"]
            self.inclination_sigma = kwargs["inclination_sigma"]
            self.use_inclination_prior = kwargs["use_inclination_prior"]
            self.fixed_rdy = None
            self.dtype = kwargs.get("dtype", torch.float64)
            self.device = torch.device("cpu")
            self.free_center = True

        def validate_inputs(self):
            for item in self.input_records.values():
                if recovery._sha(item["path"]) != item["sha256"]:
                    raise ValueError("Input changed")

    def fit(model, **kwargs):
        velocity = kwargs["start_velocity"]
        theta = np.array(
            [
                velocity,
                kwargs["start_turnover"],
                np.deg2rad(kwargs["start_pa"]),
                *kwargs["start_offset"],
                np.deg2rad(kwargs["start_inclination"]),
                *kwargs["start_center"],
            ]
        )
        # Center proximity and velocity ordering both disagree with score rank.
        score = {75.0: 30.0, 350.0: 10.0, 800.0: 20.0}[velocity]
        result = dict(
            theta=theta,
            start_theta=theta.copy(),
            emission=np.ones((2, 2)),
            predicted_R=np.ones((2, 2)),
            predicted_C=np.ones((2, 2)),
            success=False,
            inner_success=True,
            profile_score=score,
            chi2=2 * score,
            prior_penalty=0.0,
            nfev=2,
            projected_gradient_max=2.0,
            gradient_converged=False,
            message="test deliberately retains unconverged outer points",
        )
        kwargs["callback"](result)
        return result

    def profile_map(model, theta, **kwargs):
        state.map_calls.append(np.asarray(theta).copy())
        if state.map_error is not None:
            raise state.map_error
        if state.map_error_after is not None and len(state.map_calls) >= state.map_error_after:
            raise RuntimeError("failure during a proposal, after completed transitions")
        # A source-map value far from a conventional prior scale exposes any
        # accidental emission penalty. Its numerical value is immaterial.
        center = np.array([300.0, 7.0, 1.4, 0.0, 0.0, np.deg2rad(60.0), 40.0, 40.0])
        chi2 = float(np.sum(((theta - center) / model.parameter_scales) ** 2))
        if state.map_nonfinite:
            chi2 = np.nan
        return dict(
            theta=np.asarray(theta),
            emission=np.full((2, 2), 1e5),
            chi2=chi2,
            prior_penalty=float(model.prior_penalty(theta)),
            success=state.map_success,
            optimality=0.0,
            iterations=1,
        )

    state.Model, state.profile_map = Model, profile_map
    monkeypatch.setattr(recovery, "SourceModel", Model)
    monkeypatch.setattr(recovery, "fit", fit)
    monkeypatch.setattr(sampling, "SourceModel", Model)
    monkeypatch.setattr(sampling, "_profile_map", profile_map)

    def calibration_hashes(*args):
        return {str(calibration): recovery._sha(calibration)}

    monkeypatch.setattr(grism, "_calibration_hashes", calibration_hashes)
    monkeypatch.setattr(sampling, "_calibration_hashes", calibration_hashes)
    state.record = recovery.run_profile_recovery(9000001, data_dir=data, output_dir=state.recovery)
    return state


def run(state, output=None, **kwargs):
    settings = dict(
        walkers=24,
        warmup=3,
        draws=7,
        seed=118,
        ensemble_index=0,
        workers=1,
        fast_nnls=False,
        chunk_steps=2,
        export_every=2,
    )
    settings.update(kwargs)
    return state.sampling.sample_profile(
        state.recovery, state.output if output is None else output, **settings
    )


def samples(path):
    with np.load(Path(path) / "samples.npz", allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def test_candidates_and_initialization_do_not_depend_on_truth(backend, monkeypatch):
    sampling = backend.sampling
    original_read = Path.read_text

    def no_truth_reads(path, *args, **kwargs):
        assert path.name != "truth.json", "Inference opened diagnostic truth"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", no_truth_reads)
    assert "truth" not in inspect.signature(sampling.sample_profile).parameters
    record, model, candidates = sampling._load_recovery(backend.recovery)
    assert [candidate["index"] for candidate in candidates] == [1, 2]
    assert all(not record["attempts"][candidate["index"]]["gradient_converged"] for candidate in candidates)
    first = sampling._initial_positions(model, candidates, 24, 118, 0)
    backend.truth.write_text(json.dumps({"center": [1.0, 1.0], "velocity": 75.0}))
    record, model, candidates = sampling._load_recovery(backend.recovery)
    second = sampling._initial_positions(model, candidates, 24, 118, 0)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (24, 8)
    assert np.isfinite(model.log_prior(first)).all()
    assert all(call["free_center"] for call in backend.model_calls)
    assert all(not any("truth" in key or "emission" in key for key in call) for call in backend.model_calls)


def test_sampler_model_uses_the_shift_limit_saved_with_the_fit(backend):
    settings = dict(backend.record["identity"]["settings"])
    assert "r_offset_limit" not in settings  # a fit without a limit keeps the historical bound
    backend.sampling._load_model(settings)
    call = backend.model_calls[-1]
    assert call["r_offset_limit"] == 10.0 and call["subpixel"] == 1 and call["support_light_fraction"] is None
    backend.sampling._load_model(dict(settings, r_offset_limit=3.0, subpixel=2, support_light_fraction=0.99))
    call = backend.model_calls[-1]
    assert call["r_offset_limit"] == 3.0 and call["subpixel"] == 2 and call["support_light_fraction"] == 0.99
    assert call["center_prior_mean"] is None and call["center_prior_sigma"] is None
    assert call["map_spacing"] is None
    backend.sampling._load_model(dict(settings, map_spacing=2.0))
    assert backend.model_calls[-1]["map_spacing"] == 2.0
    assert call["velocity_prior"] is None and call["prior_radius"] is None
    backend.sampling._load_model(dict(settings, velocity_prior="flat-v50-log-rt"))
    assert backend.model_calls[-1]["velocity_prior"] == "flat-v50-log-rt"
    backend.sampling._load_model(dict(settings, center_prior_mean=[40.0, 41.0], center_prior_sigma=0.5))
    assert (
        backend.model_calls[-1]["center_prior_mean"] == [40.0, 41.0]
        and backend.model_calls[-1]["center_prior_sigma"] == 0.5
    )


def test_distinct_ensembles_use_independent_reproducible_initializations(backend):
    sampling = backend.sampling
    _, model, candidates = sampling._load_recovery(backend.recovery)
    a = sampling._initial_positions(model, candidates, 24, 118, 0)
    b = sampling._initial_positions(model, candidates, 24, 118, 1)
    again = sampling._initial_positions(model, candidates, 24, 118, 1)
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(b, again)


def test_best_fit_initialization_uses_score_and_retains_other_candidate_evidence(backend, monkeypatch):
    original_read = Path.read_text

    def no_truth_reads(path, *args, **kwargs):
        assert path.name != "truth.json", "Initialization opened injected truth"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", no_truth_reads)
    record = run(backend, initialization="best_fit", max_steps_this_call=0)
    identity = record["identity"]
    assert identity["sampling"]["initialization"] == "best_fit"
    assert [item["index"] for item in identity["available_candidates"]] == [1, 2]
    assert [item["index"] for item in identity["candidates"]] == [1]
    assert identity["available_candidates"][0] == identity["candidates"][0]
    assert identity["candidates"][0]["profile_score"] == 10.0
    first = np.asarray(backend.map_calls).copy()
    assert first.shape == (24, 8)
    # These are the actual coordinates passed to the sampled target, not only
    # an initialization helper's advertised output. The weaker candidate has
    # V=800; the score winner has V=350 despite truth pointing elsewhere.
    np.testing.assert_array_less(np.abs(first[:, 0] - 350.0), np.full(24, 40.0))

    backend.truth.write_text(json.dumps({"velocity": 800.0, "center": [1.0, 1.0]}))
    backend.map_calls.clear()
    run(backend, backend.output.parent / "repeat_best", initialization="best_fit", max_steps_this_call=0)
    np.testing.assert_array_equal(np.asarray(backend.map_calls), first)

    backend.map_calls.clear()
    run(
        backend,
        backend.output.parent / "independent_best",
        initialization="best_fit",
        ensemble_index=1,
        max_steps_this_call=0,
    )
    independent = np.asarray(backend.map_calls)
    assert independent.shape == first.shape and not np.array_equal(independent, first)
    np.testing.assert_array_less(np.abs(independent[:, 0] - 350.0), np.full(24, 40.0))


def test_best_fit_initialization_still_validates_unused_optimizer_artifacts(backend):
    (backend.recovery / "start_2" / "fit.npz").write_bytes(b"changed unused candidate")
    with pytest.raises(ValueError, match="artifact changed"):
        run(backend, initialization="best_fit")
    assert not backend.map_calls


@pytest.mark.parametrize("initialization", ["balanced", "best_fit"])
def test_saved_target_is_profile_chi2_plus_only_the_kinematic_prior(backend, initialization):
    run(backend, initialization=initialization)
    saved = samples(backend.output)
    chain = saved["chain"]
    center = np.array([300.0, 7.0, 1.4, 0.0, 0.0, np.deg2rad(60.0), 40.0, 40.0])
    chi2 = np.sum(((chain - center) / backend.Model.parameter_scales) ** 2, axis=-1)
    inclination_penalty = 0.5 * ((chain[..., 5] - np.deg2rad(60.0)) / np.deg2rad(5.0)) ** 2
    # Every map has flux 1e5 in every pixel: there must be no penalty for it.
    np.testing.assert_allclose(saved["log_prob"], -0.5 * chi2 - inclination_penalty, atol=1e-12, rtol=1e-12)


def test_disabling_inclination_prior_keeps_only_the_profile_chi2(backend):
    new_recovery = backend.recovery.parent / "no_inclination_prior"
    recovery.run_profile_recovery(
        9000001, data_dir=backend.data, output_dir=new_recovery, use_inclination_prior=False
    )
    backend.recovery = new_recovery
    run(backend)
    saved = samples(backend.output)
    center = np.array([300.0, 7.0, 1.4, 0.0, 0.0, np.deg2rad(60.0), 40.0, 40.0])
    chi2 = np.sum(((saved["chain"] - center) / backend.Model.parameter_scales) ** 2, axis=-1)
    np.testing.assert_allclose(saved["log_prob"], -0.5 * chi2, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("storage", ["auto", "npz"])
@pytest.mark.parametrize("pause_steps", [2, 6])
@pytest.mark.parametrize("initialization", ["balanced", "best_fit"])
def test_resume_is_identical_to_uninterrupted_transitions(backend, pause_steps, storage, initialization):
    uninterrupted = backend.output.parent / "uninterrupted"
    run(backend, uninterrupted, backend=storage, initialization=initialization)
    run(backend, max_steps_this_call=pause_steps, backend=storage, initialization=initialization)
    run(backend, backend=storage, initialization=initialization)
    full, resumed = samples(uninterrupted), samples(backend.output)
    assert resumed["chain"].shape == (7, 24, 8)
    assert resumed["log_prob"].shape == (7, 24)
    assert resumed["param_names"].tolist() == list(NAMES)
    np.testing.assert_array_equal(resumed["chain"], full["chain"])
    np.testing.assert_array_equal(resumed["log_prob"], full["log_prob"])


def test_draw_extension_preserves_earlier_history_and_random_stream(backend):
    uninterrupted = backend.output.parent / "uninterrupted"
    run(backend, uninterrupted)
    run(backend, draws=3)
    prefix = samples(backend.output)["chain"]
    run(backend, draws=7)
    extended = samples(backend.output)
    np.testing.assert_array_equal(extended["chain"][:3], prefix)
    np.testing.assert_array_equal(extended["chain"], samples(uninterrupted)["chain"])
    with pytest.raises(ValueError):
        run(backend, draws=2)


@pytest.mark.parametrize("changed", ["input", "calibration", "artifact", "recovery_code"])
def test_sampling_rejects_changed_fit_evidence_before_likelihood_calls(backend, changed):
    if changed == "input":
        (backend.data / "ID9000001" / "R.fits").write_text("changed observed data")
    elif changed == "calibration":
        backend.calibration.write_text("changed trace")
    elif changed == "artifact":
        (backend.recovery / "start_0" / "fit.npz").write_bytes(b"changed even unselected fit")
    else:
        path = backend.recovery / "profile_recovery.json"
        record = json.loads(path.read_text())
        record["identity"]["code_sha256"]["model.py"] = "wrong hash"
        path.write_text(json.dumps(record))
    with pytest.raises((ValueError, RuntimeError)):
        run(backend)
    assert not backend.map_calls


@pytest.mark.parametrize(
    "changed", ["seed", "ensemble_index", "warmup", "walkers", "initialization", "jitter_scale"]
)
def test_checkpoint_rejects_changed_sampling_identity(backend, changed):
    run(backend, max_steps_this_call=2)
    before = len(backend.map_calls)
    settings = {
        "seed": 119,
        "ensemble_index": 1,
        "warmup": 4,
        "walkers": 26,
        "initialization": "best_fit",
        "jitter_scale": 0.04,
    }
    with pytest.raises(ValueError):
        run(backend, **{changed: settings[changed]})
    assert len(backend.map_calls) == before


@pytest.mark.parametrize("failure", ["exception", "not_converged", "nonfinite"])
def test_failed_map_solves_abort_sampling_instead_of_rejecting_proposals(backend, failure):
    if failure == "exception":
        backend.map_error = RuntimeError("synthetic map failure")
    elif failure == "not_converged":
        backend.map_success = False
    else:
        backend.map_nonfinite = True
    with pytest.raises((ValueError, RuntimeError, FloatingPointError)):
        run(backend)
    assert backend.map_calls


def test_support_rejection_does_not_invoke_nuisance_solver(backend):
    _, model, candidates = backend.sampling._load_recovery(backend.recovery)
    theta = candidates[0]["theta"].copy()
    theta[-1] = 100.0
    assert backend.sampling._evaluate_profile(model, theta, {}) == -np.inf
    assert not backend.map_calls


@pytest.mark.parametrize("gap", [np.nan, 2e-6])
def test_fast_solver_requires_objective_gap_certificate(backend, monkeypatch, gap):
    from dingo import nnls

    _, model, candidates = backend.sampling._load_recovery(backend.recovery)
    theta = candidates[0]["theta"]

    def uncertified(*args, **kwargs):
        return dict(success=True, chi2=10.0, score_error_upper_bound=gap)

    monkeypatch.setattr(nnls, "profile_map", uncertified)
    settings = dict(
        fast_nnls=True,
        map_tolerance=1e-11,
        map_max_iterations=400,
        map_max_linear_iterations=4000,
        score_tolerance=1e-6,
    )
    with pytest.raises(backend.sampling.ProfileSolveError, match="Uncertified"):
        backend.sampling._evaluate_profile(model, theta, settings)


def test_mid_transition_failure_resumes_from_last_completed_rng_state(backend):
    uninterrupted = backend.output.parent / "uninterrupted"
    run(backend, uninterrupted)
    backend.map_calls.clear()
    backend.map_error_after = 100
    with pytest.raises(RuntimeError, match="failure during a proposal"):
        run(backend)
    backend.map_error_after = None
    run(backend)
    full, resumed = samples(uninterrupted), samples(backend.output)
    np.testing.assert_array_equal(resumed["chain"], full["chain"])
    np.testing.assert_array_equal(resumed["log_prob"], full["log_prob"])


def test_retired_map_treatment_is_rejected(backend):
    with pytest.raises(ValueError, match="nonnegative profile"):
        recovery.run_profile_recovery(
            9000001, data_dir=backend.data, output_dir=backend.output, map_treatment="marginal"
        )
