"""Free-center forward profiles must use original pixels without a map prior."""

import numpy as np
import pytest
import torch

from dingo import likelihood as free
from dingo.model import SourceModel
from dingo.simulation import make_mock


@pytest.fixture
def mock(tmp_path, grism_cal):
    return make_mock(
        tmp_path / "simulation", size=21, center=(10.3, 10.7), effective_radius=3.0, noise_sigma=0.02
    )


def model_for(mock, **kwargs):
    settings = dict(
        center=(10.0, 10.0),
        inclination_mean=60.0,
        inclination_sigma=5.0,
        noise_sigma=(0.02, 0.03),
        free_center=True,
        center_bounds=((2.0, 18.0), (2.0, 18.0)),
        dtype=torch.float64,
    )
    settings.update(kwargs)
    return SourceModel(mock.source_id, data_dir=mock.data_dir, **settings)


def point():
    return np.array([231.0, 4.1, np.deg2rad(38.0), 0.17, -0.23, np.deg2rad(63.0), 10.3, 10.7])


def test_free_center_agrees_with_fixed_center_and_changes_both_predictions(mock):
    free_model = model_for(mock)
    fixed_model = model_for(mock, free_center=False, center_bounds=None, center=(10.3, 10.7))
    emission = np.random.default_rng(118).uniform(0.001, 0.1, size=free_model.shape)
    coordinates = free_model.mapping_coordinates(point())
    fixed_coordinates = fixed_model.mapping_coordinates(point()[:6])
    for pupil in ("R", "C"):
        for actual, expected in zip(coordinates[pupil], fixed_coordinates[pupil]):
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    changed = point()
    changed[-2:] += [0.6, -0.4]
    batch = free_model.predict(np.stack([point(), changed]), emission)
    for pupil_index in range(2):
        assert not torch.allclose(batch[pupil_index][0], batch[pupil_index][1])
        for i, parameters in enumerate((point(), changed)):
            torch.testing.assert_close(
                batch[pupil_index][i],
                free_model.predict(parameters, emission)[pupil_index],
                rtol=0.0,
                atol=1e-12,
            )
    assert free_model.param_names[-2:] == ("velocity.x0_v", "velocity.y0_v")
    assert "velocity.x0_v" not in free_model.fixed_parameters
    assert "velocity.y0_v" not in free_model.fixed_parameters
    assert fixed_model.fixed_parameters["velocity.x0_v"] == 10.3


def test_center_gradients_match_finite_differences_in_original_pixel_loss(mock):
    model = model_for(mock)
    emission = np.random.default_rng(223).uniform(0.01, 0.2, size=model.shape)
    parameters = torch.tensor(point(), dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(model.chi2(parameters, emission=emission), parameters)[0]
    assert gradient.dtype == torch.float64
    assert torch.isfinite(gradient).all()
    for index in (-2, -1):
        delta = np.zeros(8)
        delta[index] = 1e-4
        numeric = (
            float(model.chi2(point() + delta, emission=emission))
            - float(model.chi2(point() - delta, emission=emission))
        ) / 2e-4
        assert abs(numeric) > 1e-3
        assert float(gradient[index]) == pytest.approx(numeric, rel=2e-3, abs=0.05)


def test_profile_map_ignores_display_and_truth_and_has_no_map_penalty(mock):
    # The fitting input contract does not include either truth artifact.
    (mock.directory / "truth.json").unlink()
    (mock.directory / "truth.npz").unlink()
    model = model_for(mock, use_inclination_prior=False)
    assert not hasattr(model, "truth_theta")
    assert not hasattr(model, "mock")
    first = free.profile_map(model, point())
    model.image[:] = np.nan
    model.emission = np.full(model.shape, np.nan)
    second = free.profile_map(model, point())
    assert first["success"] and second["success"]
    assert first["prior_penalty"] == second["prior_penalty"] == 0.0
    np.testing.assert_array_equal(first["emission"], second["emission"])
    assert np.min(first["emission"]) >= 0.0
    assert np.isfinite(first["emission"]).all()
    expected = sum(
        np.sum(((first[f"predicted_{p}"] - model.data[p].numpy()) / model.sigma_by_pupil[p]) ** 2)
        for p in ("R", "C")
    )
    assert first["chi2"] == pytest.approx(expected, rel=1e-12)
    matrix = free._design_matrix(model, point())
    predicted = np.concatenate(
        [a.detach().numpy().ravel() for a in model.predict(point(), first["emission"])]
    )
    np.testing.assert_allclose(matrix @ first["emission"].ravel(), predicted, rtol=1e-12, atol=1e-12)


def test_explicit_free_center_start_is_retained_and_budget_is_not_convergence(mock):
    model = model_for(mock, use_inclination_prior=False)
    start = [350.0, 3.0, np.deg2rad(20.0), 0.2, -0.2, np.deg2rad(57.0), 8.4, 12.1]
    result = free.fit(
        model, 350.0, start_inclination=57.0, start_center=(8.4, 12.1), max_evaluations=1, progress=False
    )
    np.testing.assert_allclose(result["start_theta"], start, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result["theta"], start, rtol=0.0, atol=1e-12)
    assert result["nfev"] == 1
    assert not result["success"]
    assert result["inner_success"]
    assert result["prior_penalty"] == 0.0
    assert "no kinematic prior" in result["objective"]
    assert np.isfinite(result["projected_gradient_max"])


def test_optimizer_center_gradient_matches_refitted_map_score(mock, monkeypatch):
    """The outer derivative must remain correct after eliminating map pixels."""
    from types import SimpleNamespace

    import scipy.optimize

    model = model_for(mock, use_inclination_prior=False)
    captured = []

    def one_evaluation(objective, start, **kwargs):
        captured.append(objective(start))
        return SimpleNamespace(success=False, message="gradient check only")

    monkeypatch.setattr(scipy.optimize, "minimize", one_evaluation)
    p = point()
    free.fit(
        model,
        p[0],
        start_turnover=p[1],
        start_pa=np.rad2deg(p[2]),
        start_offset=p[3:5],
        start_inclination=np.rad2deg(p[5]),
        start_center=p[6:],
        map_tolerance=1e-10,
        progress=False,
    )
    score, scaled_gradient = captured[0]
    assert np.isfinite(score)
    for index in (-2, -1):
        delta = np.zeros(8)
        delta[index] = 1e-4
        hi = free.profile_map(model, p + delta, tolerance=1e-10)
        lo = free.profile_map(model, p - delta, tolerance=1e-10)
        assert hi["success"] and lo["success"]
        numeric = 0.5 * (hi["chi2"] - lo["chi2"]) / 2e-4
        assert abs(numeric) > 1e-3
        assert scaled_gradient[index] / model.parameter_scales[index] == pytest.approx(
            numeric, rel=3e-3, abs=0.05
        )


def test_subpixel_light_footprint_gradient_matches_refitted_map_score(mock, monkeypatch):
    """The envelope gradient must describe the same 2x2, footprint-limited model as the score."""
    from types import SimpleNamespace

    import scipy.optimize

    model = model_for(
        mock, use_inclination_prior=False, psf_sigma_pixels=1.0, support_light_fraction=0.99, subpixel=2
    )
    captured = []

    def one_evaluation(objective, start, **kwargs):
        captured.append(objective(start))
        return SimpleNamespace(success=False, message="gradient check only")

    monkeypatch.setattr(scipy.optimize, "minimize", one_evaluation)
    p = point()
    free.fit(
        model,
        p[0],
        start_turnover=p[1],
        start_pa=np.rad2deg(p[2]),
        start_offset=p[3:5],
        start_inclination=np.rad2deg(p[5]),
        start_center=p[6:],
        fast_nnls=True,
        progress=False,
    )
    score, scaled_gradient = captured[0]
    assert np.isfinite(score)
    from dingo import nnls

    for index in (-2, -1):
        delta = np.zeros(8)
        delta[index] = 1e-4
        hi, lo = nnls.profile_map(model, p + delta), nnls.profile_map(model, p - delta)
        assert hi["success"] and lo["success"]
        numeric = 0.5 * (hi["chi2"] - lo["chi2"]) / 2e-4
        assert abs(numeric) > 1e-3
        assert scaled_gradient[index] / model.parameter_scales[index] == pytest.approx(
            numeric, rel=3e-3, abs=0.05
        )


def test_free_center_bounds_and_prior_are_separate(mock):
    model = model_for(mock, max_velocity=2000.0)
    parameters = point()
    penalty = 0.5 * ((63.0 - 60.0) / 5.0) ** 2
    assert model.log_prior(parameters) == pytest.approx(-penalty)
    parameters[-2:] = [2.0, 18.0]
    assert model.log_prior(parameters) == pytest.approx(-penalty)
    parameters[-1] = 18.001
    assert model.log_prior(parameters) == -np.inf
    parameters = point()
    parameters[0] = 1500.0
    assert np.isfinite(model.log_prior(parameters))
    disabled = model_for(mock, use_inclination_prior=False)
    assert disabled.log_prior(point()) == 0.0
    assert float(disabled.prior_penalty(point())) == 0.0
    assert disabled.log_prior(np.r_[point()[:-1], 25.0]) == -np.inf


def test_r_offset_limit_bounds_the_shift_of_r_relative_to_c(mock):
    default = model_for(mock)
    np.testing.assert_array_equal(default.theta_bounds[0][3:5], [-10.0, -10.0])
    np.testing.assert_array_equal(default.theta_bounds[1][3:5], [10.0, 10.0])
    model = model_for(mock, r_offset_limit=1.5)
    np.testing.assert_array_equal(model.theta_bounds[0][3:5], [-1.5, -1.5])
    np.testing.assert_array_equal(model.theta_bounds[1][3:5], [1.5, 1.5])
    parameters = point()
    parameters[4] = -1.5
    assert np.isfinite(model.log_prior(parameters))
    parameters[4] = -1.51
    assert model.log_prior(parameters) == -np.inf
    assert np.isfinite(default.log_prior(parameters))
    for invalid in (0.0, -1.0, 10.5, np.nan, True):
        with pytest.raises(ValueError, match="r_offset_limit"):
            model_for(mock, r_offset_limit=invalid)
    with pytest.raises(ValueError, match="fixed_rdy"):
        model_for(mock, r_offset_limit=1.0, fixed_rdy=-1.2)


def test_fast_solver_fit_matches_the_original_solver(mock):
    from dingo import nnls

    model = model_for(mock)
    start = dict(
        start_turnover=4.0,
        start_pa=40.0,
        start_offset=(0.1, -0.2),
        start_inclination=60.0,
        start_center=(10.2, 10.6),
        progress=False,
    )
    # The point fits' own solver settings. Scores agree to the old solver's accuracy;
    # over many steps the optimizer paths may drift apart, so only short runs are compared.
    for budget, score_tolerance, theta_tolerance in ((1, 1e-7, 0.0), (6, 1e-5, 1e-3)):
        original = free.fit(
            model,
            220.0,
            max_evaluations=budget,
            map_tolerance=1e-9,
            map_max_iterations=200,
            map_max_linear_iterations=2000,
            **start,
        )
        fast = free.fit(model, 220.0, max_evaluations=budget, fast_nnls=True, **start)
        assert fast["solver_version"] == nnls.SOLVER_VERSION
        assert "solver_version" not in original
        assert fast["nfev"] == original["nfev"] == budget
        assert fast["profile_score"] == pytest.approx(original["profile_score"], rel=score_tolerance)
        assert fast["profile_score"] <= original["profile_score"] + 1e-9  # certified: never worse
        np.testing.assert_allclose(fast["theta"], original["theta"], rtol=0.0, atol=theta_tolerance)
        np.testing.assert_allclose(fast["emission"], original["emission"], rtol=0.0, atol=1e-5)


def test_fit_at_a_bound_survives_rounding_from_the_optimizer_scaling(mock):
    edge = 10.8008
    assert (edge / 5.0) * 5.0 > edge  # undoing the centre's scale of 5 overshoots this bound
    model = model_for(mock, center_bounds=((9.0, 11.0), (9.0, edge)))
    for fast in (False, True):
        result = free.fit(
            model,
            220.0,
            start_turnover=4.0,
            start_pa=40.0,
            start_inclination=60.0,
            start_center=(10.3, edge),
            max_evaluations=1,
            progress=False,
            fast_nnls=fast,
            map_tolerance=1e-9,
            map_max_iterations=200,
            map_max_linear_iterations=2000,
        )
        assert result["theta"][-1] == edge and result["inner_success"]


def test_free_center_requires_explicit_valid_bounds_and_start(mock):
    for bounds in (
        None,
        ((18.0, 2.0), (2.0, 18.0)),
        ((-1.0, 18.0), (2.0, 18.0)),
        ((2.0, 18.0), (2.0, 21.0)),
        ((2.0, np.nan), (2.0, 18.0)),
    ):
        with pytest.raises(ValueError, match="center"):
            model_for(mock, center_bounds=bounds)
    with pytest.raises(ValueError, match="center"):
        model_for(mock, center=(1.0, 10.0))
    model = model_for(mock)
    with pytest.raises(ValueError, match="center"):
        free.fit(model, 350.0, max_evaluations=1, progress=False)
    with pytest.raises(ValueError, match="Starting parameters|center"):
        free.fit(model, 350.0, start_center=(19.0, 10.0), max_evaluations=1, progress=False)
    fixed = model_for(mock, free_center=False, center_bounds=None)
    with pytest.raises(ValueError, match="center"):
        free.fit(fixed, 350.0, start_center=(10.0, 10.0), max_evaluations=1, progress=False)


def test_gaussian_center_prior_enters_both_the_bound_check_and_the_penalty(mock):
    flat = model_for(mock)
    model = model_for(mock, center_prior_mean=(10.0, 10.5), center_prior_sigma=0.5)
    p = point()  # center (10.3, 10.7)
    expected = 0.5 * ((63.0 - 60.0) / 5.0) ** 2 + 0.5 * ((0.3 / 0.5) ** 2 + (0.2 / 0.5) ** 2)
    assert model.log_prior(p) == pytest.approx(-expected)
    assert float(model.prior_penalty(p)) == pytest.approx(expected)
    assert model.log_prior(p) < flat.log_prior(p)
    shifted = p.copy()
    shifted[-2:] = [12.0, 12.0]  # still inside the hard bounds, but 4 sigma away
    assert np.isfinite(model.log_prior(shifted)) and model.log_prior(shifted) < model.log_prior(p) - 5
    recorded = model.configuration["direct_model"]
    assert (
        recorded["center_prior_mean_pixels"] == [10.0, 10.5] and recorded["center_prior_sigma_pixels"] == 0.5
    )
    assert "center_prior_mean_pixels" not in flat.configuration["direct_model"]
    for bad in (
        dict(center_prior_mean=(10.0, 10.0)),
        dict(center_prior_sigma=0.5),
        dict(center_prior_mean=(10.0, 10.0), center_prior_sigma=0.0),
        dict(center_prior_mean=(10.0, np.nan), center_prior_sigma=0.5),
    ):
        with pytest.raises(ValueError, match="center_prior"):
            model_for(mock, **bad)
    with pytest.raises(ValueError, match="free_center"):
        model_for(
            mock,
            free_center=False,
            center_bounds=None,
            center_prior_mean=(10.0, 10.0),
            center_prior_sigma=0.5,
        )
