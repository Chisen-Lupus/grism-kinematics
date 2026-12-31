"""Profile intervals are exploratory until ensemble diagnostics pass."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dingo.validation import assessment as assessment


def _velocity(x, y, parameters):
    p = parameters
    angle, inclination = p["velocity.theta_v"], p["velocity.inc_v"]
    dx, dy = x - p["velocity.x0_v"], y - p["velocity.y0_v"]
    major, minor = dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)
    r = np.hypot(major, minor / np.cos(inclination))
    return (
        2
        / np.pi
        * p["velocity.V_rot"]
        * np.arctan(r / p["velocity.R_v"])
        * np.sin(inclination)
        * np.divide(major, r, out=np.zeros_like(r), where=r > 0)
    )


def _chain(*, steps=1000, walkers=8, seed=17):
    center = np.array([200.0, 5.0, 0.6, 0.0, 0.0, np.deg2rad(60.0), 20.0, 20.0])
    scale = np.array([2.0, 0.05, 0.01, 0.02, 0.02, 0.005, 0.02, 0.02])
    return center + np.random.default_rng(seed).normal(size=(steps, walkers, 8)) * scale


def _unit_taus(chain, r80=10.0):
    names = set(assessment.summaries(chain, r80)) - {"velocity.theta_v"}
    return {"tau": dict.fromkeys(names | {"PA_sin", "PA_cos"}, 1.0)}


def test_r80_uses_emission_center_and_deprojected_light_radius(tmp_path):
    flux = np.zeros((5, 5))
    flux[1, 1], flux[2, 1], flux[1, 4] = 0.4, 0.4, 0.2
    np.savez(tmp_path / "truth.npz", image=flux)
    mock = SimpleNamespace(
        directory=tmp_path,
        metadata={"emission_center": [1.0, 1.0]},
        truth={
            "velocity.theta_v": 0.0,
            "velocity.inc_v": np.pi / 3,
            "velocity.x0_v": 4.0,
            "velocity.y0_v": 4.0,
        },
    )
    # The minor-axis pixel is two intrinsic pixels from the light center.
    assert assessment.light_radius(mock) == pytest.approx(2.0)
    mock.truth.update({"velocity.x0_v": 0.25, "velocity.y0_v": 3.75})
    assert assessment.light_radius(mock) == pytest.approx(2.0)


def test_v80_and_projected_velocity_use_sample_turnover_and_inclination():
    chain = _chain(steps=1, walkers=2)
    chain[0, :, 0] = [200.0, 300.0]
    chain[0, :, 1] = [5.0, 10.0]
    chain[0, :, 5] = [np.pi / 6, np.pi / 2]
    values = assessment.summaries(chain, 10.0)
    np.testing.assert_allclose(values["V80"], [[400 / np.pi * np.arctan(2.0), 150.0]])
    np.testing.assert_allclose(values["V80_sin_i"], [[200 / np.pi * np.arctan(2.0), 150.0]])
    assert values["V5"][0, 0] == pytest.approx(100.0)
    np.testing.assert_allclose(values["velocity.inc_v"], [[30.0, 90.0]])


def test_fixed_sky_field_detects_miscentering_with_unchanged_radial_curve(tmp_path):
    image = np.zeros((5, 5))
    image[2] = 0.2
    theta = np.array([200.0, 5.0, 0.0, 0.0, 0.0, np.pi / 3, 2.0, 2.0])
    truth = dict(zip(assessment.PARAMETERS, theta))
    yy, xx = np.indices(image.shape, dtype=float)
    # Light falls on the projected major axis: the signed arctangent curve
    # provides the physical field without reimplementing the diagnostic.
    field = np.zeros_like(image)
    field[2] = 400 / np.pi * np.arctan((xx[2] - 2.0) / 5.0) * np.sin(np.pi / 3)
    np.savez(tmp_path / "truth.npz", image=image, velocity_los=field)
    mock = SimpleNamespace(directory=tmp_path, metadata={"emission_center": [2.0, 2.0]}, truth=truth)
    r80 = assessment.light_radius(mock)
    correct = np.broadcast_to(theta, (2, 3, 8)).copy()
    displaced = correct.copy()
    displaced[..., 6] += 0.75
    first = assessment.fixed_aperture_velocity_check(mock, correct, r80)
    second = assessment.fixed_aperture_velocity_check(mock, displaced, r80)
    rms_key = "weighted_los_rms_kms_quantiles_025_16_50_84_975"
    np.testing.assert_allclose(first[rms_key], 0.0, atol=1e-12)
    assert min(second[rms_key]) > 1.0
    assert first["fixed_aperture_pixels"] == second["fixed_aperture_pixels"]
    assert first["flux_fraction_in_aperture"] == second["flux_fraction_in_aperture"] == 1.0
    np.testing.assert_array_equal(
        assessment.summaries(correct, r80)["V80"], assessment.summaries(displaced, r80)["V80"]
    )


@pytest.mark.parametrize("problem", ["stuck", "drifting"])
def test_narrow_intervals_do_not_rescue_stuck_or_drifting_chains(problem):
    chain = _chain(steps=1000)
    if problem == "stuck":
        chain[..., 6] = 20.0
    else:
        # Even an extremely narrow interval can drift systematically in time.
        chain[..., 6] = 20.0 + np.linspace(-1e-5, 1e-5, len(chain))[:, None]
    assert np.ptp(chain[..., 6]) <= 2.01e-5
    result = assessment.sampling_checks(
        chain, np.zeros(chain.shape[:2]), np.full(chain.shape[1], 0.4), 10.0, True
    )
    assert not result["passed"]
    if problem == "stuck":
        assert "constant_walker:velocity.x0_v" in result["reasons"]
    else:
        assert any(
            reason.startswith(("shorter_than_50_tau:velocity.x0_v", "tau_not_stable:velocity.x0_v"))
            for reason in result["reasons"]
        )


def test_comparison_counts_independent_time_blocks_not_walker_samples():
    chain = _chain(steps=20, walkers=64)
    # There are 1280 stored points but only four independent five-step blocks.
    diagnostics = [_unit_taus(chain), _unit_taus(chain)]
    result = assessment.ensemble_comparison([chain, chain.copy()], 10.0, diagnostics)
    assert not result["passed"]
    assert all(row["blocks"] == [4, 4] for row in result["parameters"].values())
    assert all("Too few long time blocks" in row["reason"] for row in result["parameters"].values())


def test_stable_within_walker_noise_does_not_hide_unswitched_score_regions():
    chain = _chain(steps=2000)
    log_prob = np.random.default_rng(901).normal(size=chain.shape[:2])
    log_prob[:, 0] -= 40.0
    checks = assessment.sampling_checks(chain, log_prob, np.full(8, 0.4), 10.0, True)
    assert not checks["passed"]
    assert "walkers_confined_to_lower_score_region" in checks["reasons"]
    assert checks["score_region_mixing"]["walkers_low_throughout_retained"] == [0]


def test_independent_ensembles_disagreeing_in_center_are_rejected():
    first, second = _chain(), _chain(seed=18)
    second[..., 6] += 0.5  # 25 single-draw standard deviations apart.
    result = assessment.ensemble_comparison([first, second], 10.0, [_unit_taus(first), _unit_taus(second)])
    assert not result["passed"]
    center = result["parameters"]["velocity.x0_v"]
    assert center["blocks"] == [20, 20]
    assert not center["passed"]
    assert min(center["standardized_difference"]) > 3.0


def _scalar_diagnostics():
    """A stable projected amplitude despite unfinished nuisance diagnostics."""
    q = assessment.PRIMARY_QUANTITY
    diagnostics = [
        dict(
            passed=False,
            reasons=["tau_not_stable:velocity.inc_v"],
            tau={q: 20.0},
            relative_tau_change={q: 0.04},
            steps_per_tau={q: 200.0},
        )
        for _ in range(2)
    ]
    comparison = dict(passed=False, parameters={q: {"passed": True}, "velocity.x0_v": {"passed": False}})
    return diagnostics, comparison


def test_primary_scalar_is_not_vetoed_by_unrelated_nuisance_checks():
    diagnostics, comparison = _scalar_diagnostics()
    result = assessment.projected_rotation_checks(diagnostics, comparison)
    assert result["sampling_usable"]
    assert result["parameter"] == "V80_sin_i"
    assert all(row["reasons"] == [] for row in result["diagnostics"])
    assert all(
        row["contextual_nuisance_warnings"] == ["tau_not_stable:velocity.inc_v"]
        for row in result["diagnostics"]
    )
    # The full-model assessments remain failed and unmodified.
    assert not comparison["passed"] and all(not d["passed"] for d in diagnostics)


@pytest.mark.parametrize(
    "reason",
    [
        "requested_sampling_not_complete",
        "stuck_or_invalid_walker_acceptance",
        "walkers_confined_to_lower_score_region",
        "short_or_nonfinite_chain",
        "constant_walker:V80_sin_i",
        "tau_not_stable:log_probability",
        "shorter_than_50_tau:lower_score_ensemble_fraction",
    ],
)
def test_primary_scalar_retains_numerical_and_mixing_safeguards(reason):
    diagnostics, comparison = _scalar_diagnostics()
    diagnostics[1]["reasons"].append(reason)
    result = assessment.projected_rotation_checks(diagnostics, comparison)
    assert not result["sampling_usable"]
    assert reason in result["diagnostics"][1]["reasons"]


@pytest.mark.parametrize(
    "statistic,value,reason",
    [
        ("relative_tau_change", 0.1, "tau_not_stable:V80_sin_i"),
        ("steps_per_tau", 50.0, "shorter_than_50_tau:V80_sin_i"),
        ("tau", np.nan, "missing_or_invalid_primary_autocorrelation"),
    ],
)
def test_primary_scalar_enforces_its_own_autocorrelation_thresholds(statistic, value, reason):
    diagnostics, comparison = _scalar_diagnostics()
    diagnostics[0][statistic][assessment.PRIMARY_QUANTITY] = value
    result = assessment.projected_rotation_checks(diagnostics, comparison)
    assert not result["sampling_usable"]
    assert reason in result["diagnostics"][0]["reasons"]


def test_missing_primary_autocorrelation_does_not_pass_by_omission():
    diagnostics, comparison = _scalar_diagnostics()
    diagnostics[0]["tau"].pop(assessment.PRIMARY_QUANTITY)
    result = assessment.projected_rotation_checks(diagnostics, comparison)
    assert not result["sampling_usable"]
    assert "missing_or_invalid_primary_autocorrelation" in result["diagnostics"][0]["reasons"]


def test_primary_scalar_requires_two_ensembles_agreeing_on_that_quantity():
    diagnostics, comparison = _scalar_diagnostics()
    q = assessment.PRIMARY_QUANTITY
    comparison["passed"] = True  # An aggregate status cannot override q.
    comparison["parameters"][q]["passed"] = False
    assert not assessment.projected_rotation_checks(diagnostics, comparison)["sampling_usable"]
    comparison["parameters"][q]["passed"] = True
    assert not assessment.projected_rotation_checks(diagnostics[:1], comparison)["sampling_usable"]
    comparison["parameters"].pop(q)
    assert not assessment.projected_rotation_checks(diagnostics, comparison)["sampling_usable"]


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    mock_directory = tmp_path / "mock"
    mock_directory.mkdir()
    image = np.zeros((5, 5))
    image[2, 2], image[2, 3] = 0.6, 0.4
    truth = dict(zip(assessment.PARAMETERS, [200.0, 5.0, 0.6, 0.0, 0.0, np.pi / 3, 20.0, 20.0]))
    yy, xx = np.indices(image.shape, dtype=float)
    np.savez(mock_directory / "truth.npz", image=image, velocity_los=_velocity(xx, yy, truth))
    inputs = {}
    for name in ("R.fits", "C.fits", "image.fits", "config_kinematics.yaml"):
        path = mock_directory / name
        path.write_text(name)
        inputs[name] = {"path": str(path), "sha256": assessment._sha(path)}
    metadata = dict(
        emission_center=[2.0, 2.0],
        input_sha256={name: item["sha256"] for name, item in inputs.items()},
        truth_npz_sha256=assessment._sha(mock_directory / "truth.npz"),
    )
    mock = SimpleNamespace(directory=mock_directory, metadata=metadata, truth=truth)
    monkeypatch.setattr(assessment, "load_mock", lambda _: mock)
    fit_identity = {"inputs": inputs}
    recovery_manifest = tmp_path / "profile_recovery.json"
    recovery_manifest.write_text(json.dumps({"identity": fit_identity}))
    directories = []
    for index in range(2):
        directory = tmp_path / f"ensemble_{index}"
        directory.mkdir()
        identity = dict(
            recovery_manifest=str(recovery_manifest),
            recovery_manifest_sha256=assessment._sha(recovery_manifest),
            recovery_identity=fit_identity,
            code_sha256={"model": "unchanged"},
            target="profile score",
            sampling={"seed": 123, "ensemble_index": index, "solver": {"same": True}},
        )
        manifest = dict(identity=identity, status="finished", requested_draws=1000)
        (directory / "profile_sampling.json").write_text(json.dumps(manifest))
        chain = _chain(seed=17 + index)
        # Both have narrow center bands containing truth, but no center motion.
        chain[..., 6] = truth["velocity.x0_v"]
        np.savez(
            directory / "samples.npz",
            chain=chain,
            log_prob=np.zeros(chain.shape[:2]),
            param_names=assessment.PARAMETERS,
            acceptance_fraction=np.full(chain.shape[1], 0.4),
            completed=True,
            provenance_json=np.asarray(json.dumps(identity)),
        )
        directories.append(directory)
    return SimpleNamespace(mock=mock, directories=directories, inputs=inputs, output=tmp_path / "assessment")


def test_raw_truth_inclusion_is_not_reported_as_usable_uncertainty(artifacts):
    result = assessment.assess(artifacts.mock.directory, artifacts.directories, artifacts.output, plots=False)
    assert not result["sampling_usable"]
    center_rows = [row for row in result["intervals"] if row["parameter"] == "velocity.x0_v"]
    assert len(center_rows) == 2
    assert all(row["raw_interval_contains_truth95"] and not row["sampling_usable"] for row in center_rows)
    assert "not emission-marginalized posterior" in result["label"]


def test_primary_report_uses_original_samples_and_truth_only_for_comparison(artifacts):
    import csv

    original_hashes = [assessment._sha(d / "samples.npz") for d in artifacts.directories]
    result = assessment.assess(artifacts.mock.directory, artifacts.directories, artifacts.output, plots=False)
    primary = result["primary_quantity"]
    assert primary["parameter"] == "V80_sin_i"
    assert primary["r80_pixels"] == result["r80_pixels"]
    assert not primary["r80_uncertainty_included"]
    assert not primary["empirical_coverage_tested"]
    expected_truth = (
        2
        / np.pi
        * artifacts.mock.truth["velocity.V_rot"]
        * np.arctan(primary["r80_pixels"] / artifacts.mock.truth["velocity.R_v"])
        * np.sin(artifacts.mock.truth["velocity.inc_v"])
    )
    for index, row in enumerate(primary["intervals"]):
        with np.load(artifacts.directories[index] / "samples.npz", allow_pickle=False) as saved:
            draws = saved["chain"]
            q = (
                2
                / np.pi
                * draws[..., 0]
                * np.arctan(primary["r80_pixels"] / draws[..., 1])
                * np.sin(draws[..., 5])
            )
        np.testing.assert_allclose(
            [row[k] for k in ("low95", "low68", "median", "high68", "high95")],
            np.quantile(q, [0.025, 0.16, 0.5, 0.84, 0.975]),
        )
        assert row["truth"] == pytest.approx(expected_truth)
        full_row = next(
            r
            for r in result["intervals"]
            if r["ensemble"] == index and r["parameter"] == primary["parameter"]
        )
        assert {k: v for k, v in row.items() if k != "sampling_usable"} == {
            k: v for k, v in full_row.items() if k != "sampling_usable"
        }
    with (artifacts.output / "v80_sini_intervals.csv").open() as stream:
        written = list(csv.DictReader(stream))
    assert len(written) == 2
    assert all(row["parameter"] == "V80_sin_i" for row in written)

    # Alter only the reporting truth, far beyond the sampled scalar interval.
    # Neither the sampled summaries nor their convergence gates may respond.
    artifacts.mock.truth["velocity.V_rot"] *= 4
    changed = assessment.assess(
        artifacts.mock.directory, artifacts.directories, artifacts.output, plots=False
    )["primary_quantity"]
    assert changed["sampling_usable"] == primary["sampling_usable"]
    assert changed["diagnostics"] == primary["diagnostics"]
    for before, after in zip(primary["intervals"], changed["intervals"]):
        assert after["truth"] == pytest.approx(4 * before["truth"])
        assert not after["raw_interval_contains_truth95"]
        assert all(before[k] == after[k] for k in ("median", "low68", "high68", "low95", "high95"))
    assert original_hashes == [assessment._sha(d / "samples.npz") for d in artifacts.directories]


def test_additional_equilibration_preserves_every_walker_and_original_samples(artifacts):
    original = [assessment._sha(d / "samples.npz") for d in artifacts.directories]
    result = assessment.assess(
        artifacts.mock.directory, artifacts.directories, artifacts.output, plots=False, discard_retained=200
    )
    assert result["additional_equilibration_steps_per_walker"] == 200
    assert all(d["steps"] == 800 and d["walkers"] == 8 for d in result["diagnostics"])
    assert original == [assessment._sha(d / "samples.npz") for d in artifacts.directories]
    for index, directory in enumerate(artifacts.directories):
        with np.load(directory / "samples.npz", allow_pickle=False) as saved:
            expected = np.median(saved["chain"][200:, :, 0])
        row = next(
            r for r in result["intervals"] if r["ensemble"] == index and r["parameter"] == "velocity.V_rot"
        )
        assert row["median"] == expected


def test_reusing_one_ensemble_does_not_establish_independent_agreement(artifacts):
    with pytest.raises(ValueError, match="independently seeded"):
        assessment.assess(
            artifacts.mock.directory, [artifacts.directories[0]] * 2, artifacts.output, plots=False
        )


@pytest.mark.parametrize("changed", ["sample_provenance", "observed_pixels"])
def test_assessment_rejects_mismatched_sampling_evidence(artifacts, changed):
    if changed == "sample_provenance":
        path = artifacts.directories[0] / "samples.npz"
        with np.load(path, allow_pickle=False) as saved:
            arrays = {name: saved[name].copy() for name in saved.files}
        arrays["provenance_json"] = np.asarray(json.dumps({"different": "target"}))
        np.savez(path, **arrays)
    else:
        from pathlib import Path

        Path(artifacts.inputs["R.fits"]["path"]).write_text("different detector pixels")
    with pytest.raises(ValueError, match="provenance differ|input fingerprints differ"):
        assessment.assess(artifacts.mock.directory, artifacts.directories, artifacts.output, plots=False)
