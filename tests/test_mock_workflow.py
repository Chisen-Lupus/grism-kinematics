"""The editable notebook must not reuse stale runs or initialize from truth."""

import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from dingo import optimization, simulation
from dingo.validation import workflow as workflow


def settings(**overrides):
    result = dict(
        size=17,
        center=(8.3, 8.7),
        effective_radius=1.5,
        velocity=200.0,
        turnover=2.0,
        inclination=60.0,
        pa=35.0,
        noise_sigma=0.02,
        seed=701,
    )
    result.update(overrides)
    return result


@pytest.fixture
def small_mock(tmp_path, grism_cal):
    return workflow.create_experiment(tmp_path / "workspace", settings())


def test_same_request_reuses_mock_and_noise_changes_preserve_previous(small_mock):
    root = small_mock.parent.parent
    before = (small_mock / "truth.json").read_bytes()
    pixels = fits.getdata(small_mock / "inputs/ID9000001/R.fits").copy()
    repeated = workflow.create_experiment(root, settings())
    assert repeated == small_mock
    assert (small_mock / "truth.json").read_bytes() == before
    changed_settings = settings()
    changed_settings["seed"] += 1
    changed = workflow.create_experiment(root, changed_settings)
    assert changed != small_mock
    assert (small_mock / "truth.json").read_bytes() == before
    np.testing.assert_array_equal(fits.getdata(small_mock / "inputs/ID9000001/R.fits"), pixels)
    assert not np.array_equal(fits.getdata(changed / "inputs/ID9000001/R.fits"), pixels)


def test_an_interrupted_render_is_removed_and_rendered_again(small_mock):
    root = small_mock.parent.parent
    complete = (small_mock / "inputs/ID9000001/R.fits").read_bytes()
    # A crash during rendering leaves the folder without its marker, which is written last.
    (small_mock / "workflow_mock.json").unlink()
    (small_mock / "truth.json").unlink()
    again = workflow.create_experiment(root, settings())
    assert again == small_mock
    assert (again / "workflow_mock.json").is_file() and (again / "truth.json").is_file()
    assert (again / "inputs/ID9000001/R.fits").read_bytes() == complete


def test_changed_cached_detector_pixels_are_rejected_without_overwrite(small_mock):
    path = small_mock / "inputs/ID9000001/R.fits"
    with fits.open(path, mode="update") as hdus:
        hdus[0].data[0, 0] += 1
    changed = path.read_bytes()
    with pytest.raises(ValueError, match="changed|mismatch|fingerprint"):
        workflow.create_experiment(small_mock.parent.parent, settings())
    assert path.read_bytes() == changed


@pytest.mark.parametrize("fingerprint", ["code_sha256", "calibration_sha256"])
def test_generation_code_or_calibration_change_does_not_reuse_old_mock(small_mock, monkeypatch, fingerprint):
    root = small_mock.parent.parent
    original = (small_mock / "truth.json").read_bytes()
    provenance = simulation._provenance("B", "F444W")
    # Simulate a fingerprint change without touching shared calibration files.
    provenance[fingerprint] = dict(provenance[fingerprint], changed_test_component="new")
    monkeypatch.setattr(simulation, "_provenance", lambda *_: copy.deepcopy(provenance))
    changed = workflow.create_experiment(root, settings())
    assert changed != small_mock
    assert (small_mock / "truth.json").read_bytes() == original


def test_a_new_git_commit_alone_reuses_the_saved_mock(small_mock, monkeypatch):
    root = small_mock.parent.parent
    original = (small_mock / "truth.json").read_bytes()
    provenance = simulation._provenance("B", "F444W")
    provenance["git_head"] = "0" * 40  # same code and calibration, different commit
    monkeypatch.setattr(simulation, "_provenance", lambda *_: copy.deepcopy(provenance))
    assert workflow.create_experiment(root, settings()) == small_mock
    assert (small_mock / "truth.json").read_bytes() == original
    assert sorted(p.name for p in (root / "mocks").iterdir()) == [small_mock.name]


@pytest.fixture
def fake_fit(monkeypatch):
    state = SimpleNamespace(calls=[])

    def record(source_id, *, data_dir, output_dir, **kwargs):
        state.calls.append(
            dict(
                source_id=source_id,
                data_dir=Path(data_dir),
                output_dir=Path(output_dir),
                **copy.deepcopy(kwargs),
            )
        )
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        result = dict(
            schema=optimization.SCHEMA,
            status="finished",
            attempts=[],
            selected_start=None,
            identity={"settings": kwargs},
        )
        (destination / "profile_recovery.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(optimization, "run_profile_recovery", record)
    return state


def test_fit_uses_observed_geometry_and_explicit_settings_without_reading_truth(
    small_mock, fake_fit, monkeypatch
):
    (small_mock / "truth.json").write_text("forbidden: invalid JSON")
    (small_mock / "truth.npz").write_text("forbidden: invalid NPZ")

    def forbidden(*args, **kwargs):
        raise AssertionError("Fitting must never load mock truth")

    monkeypatch.setattr(simulation, "load_mock", forbidden)
    explicit = dict(
        noise_sigma=(0.03, 0.07),
        inclination_mean=72.0,
        inclination_sigma=8.0,
        use_inclination_prior=False,
        max_evaluations=2,
    )
    destination = workflow.fit_experiment(small_mock, explicit)
    assert destination.exists()
    call = fake_fit.calls[-1]
    assert call["data_dir"] == small_mock / "inputs"
    np.testing.assert_allclose(call["noise_sigma"], [0.03, 0.07])
    assert call["inclination_mean"] == 72.0
    assert call["inclination_sigma"] == 8.0
    assert call["use_inclination_prior"] is False
    assert [s["start_velocity"] for s in call["starts"]] == [75.0, 350.0, 800.0]
    assert [s["start_pa"] for s in call["starts"]] == [20.0, 140.0, 260.0]
    np.testing.assert_allclose(call["starts"][1]["start_center"], [8.0, 8.0])
    assert not np.array_equal(call["starts"][1]["start_center"], [8.3, 8.7])
    for start in call["starts"]:
        assert 0 <= start["start_center"][0] < 17
        assert 0 <= start["start_center"][1] < 17
    np.testing.assert_allclose(call["center_bounds"], [[2.0, 14.0], [2.0, 14.0]])
    assert not any("truth" in key or "emission" in key for key in call)


def test_fit_noise_is_explicit_and_never_taken_from_injection(small_mock, fake_fit):
    with pytest.raises((ValueError, TypeError), match="noise_sigma|noise"):
        workflow.fit_experiment(small_mock, {})
    assert not fake_fit.calls


def test_changing_fit_settings_creates_a_separate_run(small_mock, fake_fit):
    first = workflow.fit_experiment(small_mock, dict(noise_sigma=0.02))
    original = (first / "profile_recovery.json").read_bytes()
    second = workflow.fit_experiment(small_mock, dict(noise_sigma=0.05))
    assert first != second
    assert (first / "profile_recovery.json").read_bytes() == original


def test_fit_cache_ignores_truth_changes_but_rejects_changed_fit_artifacts(small_mock, fake_fit):
    first = workflow.fit_experiment(small_mock, dict(noise_sigma=0.02))
    (small_mock / "truth.json").write_text("new injected answers must not affect inference")
    repeated = workflow.fit_experiment(small_mock, dict(noise_sigma=0.02))
    assert repeated == first
    assert len(fake_fit.calls) == 1
    path = first / "profile_recovery.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="manifest changed"):
        workflow.fit_experiment(small_mock, dict(noise_sigma=0.02))
    assert len(fake_fit.calls) == 1


def test_user_initialization_is_preserved_instead_of_replaced_by_mock_truth(small_mock, fake_fit):
    starts = [
        dict(
            start_velocity=90.0,
            start_turnover=1.2,
            start_pa=85.0,
            start_center=[5.0, 6.0],
            start_inclination=40.0,
            start_offset=[0.3, -0.2],
        )
    ]
    bounds = [[1.0, 15.0], [2.0, 14.0]]
    workflow.fit_experiment(small_mock, dict(noise_sigma=0.02, starts=starts, center_bounds=bounds))
    assert fake_fit.calls[-1]["starts"] == starts
    assert fake_fit.calls[-1]["center_bounds"] == bounds


def test_shift_limit_and_fast_solver_reach_the_fitter_and_defaults_keep_old_shape(small_mock, fake_fit):
    workflow.fit_experiment(small_mock, dict(noise_sigma=0.02))
    call = fake_fit.calls[-1]
    assert call["fast_nnls"] is True and "r_offset_limit" not in call
    assert "subpixel" not in call and "support_light_fraction" not in call and "map_spacing" not in call
    assert "velocity_prior" not in call and "prior_radius" not in call
    workflow.fit_experiment(
        small_mock,
        dict(
            noise_sigma=0.02, support_light_fraction=0.99, map_spacing=2.0, velocity_prior="flat-v50-log-rt"
        ),
    )
    assert (
        fake_fit.calls[-1]["map_spacing"] == 2.0 and fake_fit.calls[-1]["velocity_prior"] == "flat-v50-log-rt"
    )
    assert [s["start_offset"] for s in call["starts"]] == [[0.2, -0.2], [-0.2, 0.2], [0.5, -0.5]]
    workflow.fit_experiment(small_mock, dict(noise_sigma=0.02, r_offset_limit=0.6, fast_nnls=False))
    call = fake_fit.calls[-1]
    assert call["r_offset_limit"] == 0.6 and "fast_nnls" not in call
    assert [s["start_offset"] for s in call["starts"]] == [[0.2, -0.2], [-0.2, 0.2], [0.3, -0.3]]
    workflow.fit_experiment(small_mock, dict(noise_sigma=0.02, subpixel=2, support_light_fraction=0.99))
    call = fake_fit.calls[-1]
    assert call["subpixel"] == 2 and call["support_light_fraction"] == 0.99
    assert "map_treatment" not in call
    with pytest.raises(ValueError, match="nonnegative profile"):
        workflow.fit_experiment(small_mock, dict(noise_sigma=0.02, map_treatment="marginal"))
    assert "center_prior_mean" not in fake_fit.calls[0] and "center_prior_sigma" not in fake_fit.calls[0]
    workflow.fit_experiment(
        small_mock, dict(noise_sigma=0.02, center_prior_mean=[8.0, 8.0], center_prior_sigma=0.5)
    )
    assert (
        fake_fit.calls[-1]["center_prior_mean"] == [8.0, 8.0]
        and fake_fit.calls[-1]["center_prior_sigma"] == 0.5
    )
    assert len(fake_fit.calls) == 5  # each change is a separate fit request


def test_smaller_or_larger_detector_shapes_get_valid_truth_independent_starts():
    for side in (9, 17, 81, 121):
        bounds = [[0.125 * (side - 1), 0.875 * (side - 1)]] * 2
        starts = workflow._default_starts((side, side), bounds, 2000.0)
        assert [s["start_velocity"] for s in starts] == [75.0, 350.0, 800.0]
        for start in starts:
            for coordinate, (low, high) in zip(start["start_center"], bounds):
                assert low <= coordinate <= high
        np.testing.assert_allclose(starts[1]["start_center"], [(side - 1) / 2] * 2)


def test_disabled_mcmc_needs_no_fit_and_starts_no_subprocess(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled sampling must not launch a subprocess")

    monkeypatch.setattr(workflow.subprocess, "run", forbidden)
    assert workflow.sample_experiment(tmp_path / "does_not_exist", {"enabled": False}) == []


@pytest.fixture
def sampling_backend(tmp_path, monkeypatch):
    from dingo import sampling

    directory = tmp_path / "fits" / "fake-fit"
    directory.mkdir(parents=True)
    record = {"status": "finished", "selected_start": 0}
    (directory / "profile_recovery.json").write_text(json.dumps(record))
    state = SimpleNamespace(directory=directory, calls=[], fail=None)
    monkeypatch.setattr(sampling, "_load_recovery", lambda *_: (record, object(), []))

    def run(command, **kwargs):
        state.calls.append((command.copy(), kwargs.copy()))
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True, exist_ok=True)
        if state.fail == "numeric":
            (output / "profile_sampling.json").write_text(
                json.dumps(
                    {"status": "failed", "error": "ProfileSolveError: numerical certificate unresolved"}
                )
            )
            return SimpleNamespace(returncode=1)
        if state.fail == "configuration":
            return SimpleNamespace(returncode=2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workflow.subprocess, "run", run)
    return state


def test_sampling_uses_independent_ensembles_and_extends_without_changing_identity(
    sampling_backend, monkeypatch
):
    state = sampling_backend
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    first = workflow.sample_experiment(
        state.directory, dict(seed=901, draws=20, warmup=5, walkers=16, workers=1)
    )
    assert len(first) == 2 and first[0] != first[1]
    assert [command[command.index("--ensemble-index") + 1] for command, _ in state.calls] == ["0", "1"]
    for command, kwargs in state.calls:
        assert command[command.index("--seed") + 1] == "901"
        assert command[command.index("--warmup") + 1] == "5"
        assert command[command.index("--initialization") + 1] == "balanced"
        assert float(command[command.index("--jitter-scale") + 1]) == 0.02
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
        assert not any("truth" in value for value in command)
    assert os.environ["OMP_NUM_THREADS"] == "7"
    extended = workflow.sample_experiment(
        state.directory, dict(seed=901, draws=40, warmup=5, walkers=16, workers=2)
    )
    assert extended == first
    another = workflow.sample_experiment(
        state.directory, dict(seed=902, draws=40, warmup=5, walkers=16, workers=2)
    )
    assert another[0].parent != first[0].parent


def test_one_ensemble_runs_only_ensemble_zero_and_a_second_can_be_added_later(sampling_backend):
    state = sampling_backend
    options = dict(seed=901, draws=20, warmup=5, walkers=16, workers=1)
    single = workflow.sample_experiment(state.directory, options | dict(ensembles=1))
    assert len(single) == 1 and single[0].name == "ensemble_0"
    assert [command[command.index("--ensemble-index") + 1] for command, _ in state.calls] == ["0"]
    both = workflow.sample_experiment(state.directory, options | dict(ensembles=2))
    assert both[0] == single[0] and both[1].name == "ensemble_1"  # same run folder: ensemble 0 is reused
    with pytest.raises(ValueError, match="ensembles"):
        workflow.sample_experiment(state.directory, options | dict(ensembles=3))
    with pytest.raises(ValueError, match="ensembles"):
        workflow.sample_experiment(state.directory, options | dict(ensembles=0))


@pytest.mark.parametrize("change", [{"initialization": "best_fit"}, {"jitter_scale": 0.05}])
def test_changed_initialization_or_spread_creates_a_separate_sampling_run(sampling_backend, change):
    state = sampling_backend
    options = dict(seed=901, draws=20, warmup=5, walkers=16, workers=1)
    first = workflow.sample_experiment(state.directory, options)
    original_marker = first[0].parent / "workflow_sampling.json"
    original_bytes = original_marker.read_bytes()
    second = workflow.sample_experiment(state.directory, options | change)
    assert second[0].parent != first[0].parent
    assert original_marker.read_bytes() == original_bytes
    record = json.loads((second[0].parent / "workflow_sampling.json").read_text())
    for name, expected in change.items():
        assert record["identity"]["sampling"][name] == expected
    expected_policy = change.get("initialization", "balanced")
    expected_jitter = change.get("jitter_scale", 0.02)
    for command, _ in state.calls[-2:]:
        assert command[command.index("--initialization") + 1] == expected_policy
        assert float(command[command.index("--jitter-scale") + 1]) == expected_jitter


def test_best_fit_initialization_options_are_forwarded_together(sampling_backend):
    state = sampling_backend
    paths = workflow.sample_experiment(
        state.directory, dict(walkers=16, warmup=5, draws=20, initialization="best_fit", jitter_scale=0.03)
    )
    for command, _ in state.calls:
        assert command[command.index("--initialization") + 1] == "best_fit"
        assert float(command[command.index("--jitter-scale") + 1]) == 0.03
    record = json.loads((paths[0].parent / "workflow_sampling.json").read_text())
    assert record["identity"]["sampling"]["initialization"] == "best_fit"
    assert record["identity"]["sampling"]["jitter_scale"] == 0.03


@pytest.mark.parametrize(
    "invalid", [{"initialization": "nearest_truth"}, {"jitter_scale": 0.0}, {"jitter_scale": np.nan}]
)
def test_invalid_initialization_settings_start_no_sampling(sampling_backend, invalid):
    with pytest.raises(ValueError, match="initialization|jitter_scale"):
        workflow.sample_experiment(sampling_backend.directory, invalid)
    assert not sampling_backend.calls


def test_numerical_sampler_failures_remain_visible_and_other_ensemble_is_attempted(sampling_backend):
    state = sampling_backend
    state.fail = "numeric"
    paths = workflow.sample_experiment(state.directory, dict(draws=20, warmup=5, walkers=16))
    assert len(state.calls) == 2
    assert all(
        json.loads((path / "profile_sampling.json").read_text())["status"] == "failed" for path in paths
    )
    marker = json.loads((paths[0].parent / "workflow_sampling.json").read_text())
    assert [failure["ensemble"] for failure in marker["failures"]] == [0, 1]


def test_configuration_subprocess_failure_is_not_reported_as_a_scientific_result(sampling_backend):
    state = sampling_backend
    state.fail = "configuration"
    with pytest.raises(subprocess.CalledProcessError):
        workflow.sample_experiment(state.directory, dict(draws=20, warmup=5, walkers=16))
    assert len(state.calls) == 1


def saved_point_fit(mock_directory, destination):
    """A saved model product with verifiable inputs, without running a solver."""
    from dingo.validation.assessment import PARAMETERS

    mock = simulation.load_mock(mock_directory)
    destination.mkdir(parents=True)
    start = destination / "start_0"
    start.mkdir()
    theta = np.array([220.0, 3.0, 0.6, 0.1, -0.2, np.deg2rad(50.0), 8.0, 8.0])
    source = mock.data_dir / f"ID{mock.source_id}"
    observed = {p: np.asarray(fits.getdata(source / f"{p}.fits"), dtype=float) for p in ("R", "C")}
    np.savez(
        start / "fit.npz",
        param_names=np.asarray(PARAMETERS),
        theta=theta,
        emission=np.ones(observed["R"].shape),
        predicted_R=observed["R"] - 0.03,
        predicted_C=observed["C"] - 0.07,
    )
    record = dict(
        selected_start=0,
        selected_gradient_converged=False,
        status="finished",
        attempts=[dict(index=0, fit_sha256=workflow._sha(start / "fit.npz"))],
        identity=dict(
            inputs={
                name: dict(path=str(source / name), sha256=checksum)
                for name, checksum in mock.metadata["input_sha256"].items()
            },
            settings=dict(noise_sigma=None),
        ),
        model_configuration=dict(noise_sigma={"R": 0.03, "C": 0.07}),
    )
    (destination / "profile_recovery.json").write_text(json.dumps(record))
    return theta


def test_comparison_reports_primary_truth_and_point_value_without_inventing_intervals(small_mock, tmp_path):
    directory = tmp_path / "saved_fit"
    theta = saved_point_fit(small_mock, directory)
    table = workflow.compare_truth(small_mock, directory)
    first = table.iloc[0]
    assert first["quantity"] == "V(R80) sin(i)"
    r80 = table.attrs["r80_pixels"]
    expected = 2 / np.pi * theta[0] * np.arctan(r80 / theta[1]) * np.sin(theta[5])
    truth = 2 / np.pi * 200.0 * np.arctan(r80 / 2.0) * np.sin(np.deg2rad(60.0))
    assert first["estimate"] == pytest.approx(expected)
    assert first["truth"] == pytest.approx(truth)
    assert first["error"] == pytest.approx(expected - truth)
    assert table[["low68", "high68", "low95", "high95"]].isna().all().all()
    assert "convergence not established" in first["status"]


def test_zero_rotation_truth_comparison_remains_finite(small_mock, tmp_path):
    zero = workflow.create_experiment(small_mock.parent.parent, settings(velocity=0.0, seed=702))
    directory = tmp_path / "zero_fit"
    saved_point_fit(zero, directory)
    first = workflow.compare_truth(zero, directory).iloc[0]
    assert first["truth"] == 0.0
    assert np.isfinite(first["error"])
    assert first["error"] == first["estimate"]


@pytest.mark.parametrize("change", ["wrong_mock", "changed_fit"])
def test_comparison_rejects_mismatched_mock_or_modified_selected_fit(small_mock, tmp_path, change):
    directory = tmp_path / "saved_fit"
    saved_point_fit(small_mock, directory)
    mock_directory = small_mock
    if change == "wrong_mock":
        mock_directory = workflow.create_experiment(small_mock.parent.parent, settings(seed=702))
    else:
        path = directory / "start_0/fit.npz"
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="match|changed"):
        workflow.compare_truth(mock_directory, directory)


def test_residual_plot_uses_saved_estimated_noise_when_setting_is_none(small_mock, tmp_path):
    directory = tmp_path / "saved_fit"
    saved_point_fit(small_mock, directory)
    figure = workflow.display_fit(small_mock, directory)
    for index in (2, 5):
        np.testing.assert_allclose(np.asarray(figure.axes[index].images[0].get_array()), 1.0, atol=1e-12)
