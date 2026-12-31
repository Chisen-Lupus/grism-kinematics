"""Selection, provenance, and restart tests without expensive map solves."""

import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dingo import grism
from dingo import optimization as recovery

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
    data = tmp_path / "inputs"
    source = data / "ID9000001"
    source.mkdir(parents=True)
    for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml"):
        (source / name).write_text(name)
    # A likelihood adapter must neither parse this nor pass it to its fitter.
    (tmp_path / "truth.json").write_text("not JSON: forbidden to inference")
    calibration = tmp_path / "calibration.dat"
    calibration.write_text("calibration")
    state = SimpleNamespace(
        data=data,
        output=tmp_path / "recovery",
        calibration=calibration,
        model_calls=[],
        fit_calls=[],
        fail_before=set(),
        fail_after=set(),
        interrupt_once=set(),
    )

    class Model:
        param_names = NAMES

        def __init__(self, source_id, **kwargs):
            state.model_calls.append(dict(source_id=source_id, **kwargs))
            self.input_records = {
                name: {"path": str(source / name), "sha256": recovery._sha(source / name)}
                for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml")
            }
            self.configuration = {"direct_model": {"free_center": True}}

        def validate_inputs(self):
            for item in self.input_records.values():
                if recovery._sha(item["path"]) != item["sha256"]:
                    raise ValueError("Input changed")

    def fit(model, **kwargs):
        state.fit_calls.append(kwargs)
        velocity = kwargs["start_velocity"]
        if velocity in state.fail_before:
            raise RuntimeError("failure before an evaluated point")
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
        score = {75.0: 30.0, 350.0: 10.0, 800.0: 20.0}[velocity]
        result = dict(
            theta=theta,
            start_theta=theta.copy(),
            emission=np.ones((3, 3)),
            predicted_R=np.ones((3, 3)) * 2,
            predicted_C=np.ones((3, 3)) * 3,
            success=True,
            inner_success=True,
            profile_score=score,
            chi2=2 * score,
            prior_penalty=0.0,
            nfev=2,
            projected_gradient_max=2.0,
            gradient_converged=False,
        )
        kwargs["callback"](result)
        if velocity in state.interrupt_once:
            state.interrupt_once.remove(velocity)
            raise KeyboardInterrupt("interrupted after saved best point")
        if velocity in state.fail_after:
            raise RuntimeError("failure after an evaluated point")
        return dict(result, success=False, message="evaluation budget exhausted")

    monkeypatch.setattr(recovery, "SourceModel", Model)
    monkeypatch.setattr(recovery, "fit", fit)
    monkeypatch.setattr(
        grism, "_calibration_hashes", lambda *args: {str(calibration): recovery._sha(calibration)}
    )
    return state


def run(state, **kwargs):
    return recovery.run_profile_recovery(9000001, data_dir=state.data, output_dir=state.output, **kwargs)


def test_truth_blind_selection_keeps_unconverged_points_and_all_starts(backend):
    result = run(backend)
    assert "truth" not in inspect.signature(recovery.run_profile_recovery).parameters
    assert result["selected_start"] == 1
    assert result["status"] == "finished"
    assert not result["selected_gradient_converged"]
    assert len(result["attempts"]) == 3
    assert all(a["inner_success"] and not a["success"] for a in result["attempts"])
    for call in backend.model_calls:
        assert call["free_center"] is True
        assert not any("truth" in k for k in call)
    for call in backend.fit_calls:
        assert "start_center" in call
        assert call["noisy"] is True
        assert not any("truth" in k or "emission" in k for k in call)
    with np.load(backend.output / "start_1" / "fit.npz", allow_pickle=False) as saved:
        assert saved["param_names"].tolist() == list(NAMES)
        assert saved["theta"][0] == 350.0
        assert saved["theta"][-2:].tolist() == [40.0, 40.0]


def test_completed_attempts_are_reused_without_refitting(backend):
    first = run(backend)
    before = len(backend.fit_calls)
    second = run(backend)
    assert len(backend.fit_calls) == before
    assert second["attempts"] == first["attempts"]
    assert second["selected_start"] == first["selected_start"]


@pytest.mark.parametrize("changed", ["input", "calibration", "settings", "artifact"])
def test_resume_rejects_changed_evidence_or_target(backend, changed):
    run(backend)
    kwargs = {}
    if changed == "input":
        (backend.data / "ID9000001" / "R.fits").write_text("new pixels")
    elif changed == "calibration":
        backend.calibration.write_text("new calibration")
    elif changed == "settings":
        kwargs["use_inclination_prior"] = False
    else:
        (backend.output / "start_1" / "fit.npz").write_bytes(b"changed fit")
    with pytest.raises(ValueError, match="different settings|artifact changed"):
        run(backend, **kwargs)


def test_failed_attempts_are_preserved_and_do_not_hide_other_starts(backend):
    backend.fail_before.add(350.0)
    result = run(backend)
    assert len(result["attempts"]) == 3
    assert result["selected_start"] == 2
    assert "failure before" in result["attempts"][1]["error"]
    assert result["attempts"][1]["finished"] is True


def test_valid_best_checkpoint_survives_later_optimizer_error(backend):
    backend.fail_after.add(350.0)
    result = run(backend)
    chosen = next(a for a in result["attempts"] if a["index"] == result["selected_start"])
    assert chosen["index"] == 1
    assert "failure after" in chosen["error"]
    assert chosen["inner_success"]
    assert not chosen["gradient_converged"]
    assert (backend.output / "start_1" / "fit.npz").is_file()


def test_interrupted_attempt_restarts_from_declared_point(backend):
    backend.interrupt_once.add(350.0)
    with pytest.raises(KeyboardInterrupt):
        run(backend)
    interrupted = json.loads((backend.output / "profile_recovery.json").read_text())
    assert interrupted["attempts"][0]["finished"] is True
    assert interrupted["attempts"][1]["finished"] is False
    result = run(backend)
    assert result["selected_start"] == 1
    assert [c["start_velocity"] for c in backend.fit_calls] == [75.0, 350.0, 350.0, 800.0]
    assert backend.fit_calls[1]["start_center"] == backend.fit_calls[2]["start_center"]


def test_all_failures_produce_no_selected_solution(backend):
    backend.fail_before.update((75.0, 350.0, 800.0))
    result = run(backend)
    assert result["status"] == "failed"
    assert result["selected_start"] is None
    assert len(result["attempts"]) == 3


def test_rejects_unmarked_output_and_input_overlap(backend):
    backend.output.mkdir()
    (backend.output / "unrelated.txt").write_text("preserve")
    with pytest.raises(ValueError, match="unmarked"):
        run(backend)
    assert (backend.output / "unrelated.txt").read_text() == "preserve"
    with pytest.raises(ValueError, match="separate"):
        recovery.run_profile_recovery(9000001, data_dir=backend.data, output_dir=backend.data / "output")
