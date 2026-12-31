"""A free source map must fit original R/C without reading its injected shape."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from reference_model import ForwardExperiment, scan_velocity

from dingo import likelihood as free
from dingo.simulation import make_mock


@pytest.fixture
def experiment(tmp_path, grism_cal):
    return ForwardExperiment(make_mock(tmp_path / "toy"))


def test_sparse_operator_agrees_with_direct_prediction_for_an_arbitrary_map(experiment):
    exp = experiment
    arbitrary = np.random.default_rng(9).uniform(size=exp.shape).astype(np.float32)
    point = np.array([317.0, 3.7, 1.1, 0.23, -0.41])
    sparse = free._design_matrix(exp, point) @ arbitrary.ravel()
    predicted = np.concatenate([a.detach().numpy().ravel() for a in exp.predict(point, arbitrary)])
    np.testing.assert_allclose(sparse, predicted, rtol=2e-6, atol=3e-7)


def test_free_map_closes_noiseless_truth_without_reading_generating_morphology(experiment):
    exp = experiment
    # A truth-map access now contaminates the result; the linear solver must
    # depend only on data, mapping coordinates, and the shared canvas shape.
    exp.emission = torch.full(exp.shape, float("nan"))
    result = free.profile_map(exp, exp.truth_theta, noisy=False)
    assert result["success"]
    assert result["sse"] < 1e-7
    assert np.isfinite(result["emission"]).all()
    assert np.min(result["emission"]) >= 0.0
    assert result["chi2"] is None


def test_conditional_grid_recovers_noiseless_velocity_with_free_morphology(experiment):
    table, fig = scan_velocity(experiment, [100.0, 150.0, 200.0, 250.0, 300.0], progress=False)
    try:
        assert table.loc[table["Noiseless"].idxmin(), "V_inf"] == 200.0
        assert table.loc[table["With noise"].idxmin(), "V_inf"] == 200.0
        assert (experiment.mock.directory / "direct_free_map" / "velocity_scan.csv").is_file()
        assert (
            "profile-likelihood"
            in (experiment.mock.directory / "direct_free_map" / "scan_info.txt").read_text()
        )
    finally:
        plt.close(fig)


def test_score_uses_original_input_noise_and_reports_inner_convergence(experiment):
    result = free.profile_map(experiment, experiment.truth_theta)
    residual = sum(np.sum((result[f"predicted_{p}"] - experiment.data[p].numpy()) ** 2) for p in ("R", "C"))
    assert result["sse"] == pytest.approx(residual)
    assert result["chi2"] == pytest.approx(residual / experiment.sigma**2)
    assert result["success"]
    assert result["optimality"] < 1e-5


def test_profile_fit_reports_exhausted_budget_and_preserves_explicit_start(experiment):
    result = free.fit(experiment, 350.0, max_evaluations=1, progress=False)
    np.testing.assert_allclose(result["theta"], [350.0, 3.0, np.deg2rad(20.0), 0.2, -0.2])
    assert not result["success"]
    assert result["inner_success"]
    assert result["nfev"] == 1
    assert "Maximum profile evaluations" in result["message"]
    assert result["projected_gradient_max"] > 1e-5
    assert not result["gradient_converged"]


def test_noiseless_multivariate_recovery_has_no_truth_initialization(experiment):
    result = free.fit(experiment, 350.0, noisy=False, max_evaluations=100, progress=False)
    assert result["inner_success"]
    assert result["sse"] < 1e-6
    assert abs(result["theta"][0] - 200.0) < 0.5
    assert abs(result["theta"][1] - 5.0) < 0.05
    assert np.max(np.abs(result["theta"][3:])) < 0.005


def test_regenerated_mock_cannot_receive_results_from_a_stale_experiment(experiment):
    make_mock(experiment.mock.directory, seed=7, overwrite=True)
    for action in (
        lambda: free.profile_map(experiment, experiment.truth_theta),
        lambda: scan_velocity(experiment, [150.0, 200.0, 250.0], progress=False),
        lambda: free.fit(experiment, 350.0, max_evaluations=1, progress=False),
    ):
        with pytest.raises(ValueError, match="saved simulation has changed"):
            action()
    assert not (experiment.mock.directory / "direct_free_map").exists()


def test_map_solver_bounds_blas_threads_and_restores_callers_settings(experiment, monkeypatch):
    import scipy.optimize
    from threadpoolctl import threadpool_info, threadpool_limits

    original = scipy.optimize.lsq_linear
    observed = []

    def checked_solver(*args, **kwargs):
        counts = [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]
        observed.extend(counts)
        assert counts and all(count == 1 for count in counts)
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "lsq_linear", checked_solver)
    with threadpool_limits(limits=2, user_api="blas"):
        before = [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]
        result = free.profile_map(experiment, experiment.truth_theta)
        after = [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]
        assert before == after
        assert all(count == 2 for count in after)
    assert observed and result["success"]


@pytest.mark.parametrize("noisy", [False, True])
def test_inclination_profile_score_and_gradient_without_optimization(experiment, monkeypatch, noisy):
    """Check six-parameter wiring; noiseless SSE must not acquire a prior weight."""
    from types import SimpleNamespace

    import scipy.optimize

    exp = ForwardExperiment(experiment.mock, inclination_mean=55.0, inclination_sigma=5.0)
    # At the true map/kinematics, clean inputs give zero residual gradient.
    # The only nonzero score gradient should be the prior, when noisy=True.
    exp.data = exp.clean_data

    def supplied_map(*args, **kwargs):
        return SimpleNamespace(
            x=exp.emission.numpy().ravel(), success=True, message="test supplied map", optimality=0.0, nit=0
        )

    evaluated = []

    def one_evaluation(objective, start, **kwargs):
        assert len(start) == len(kwargs["bounds"]) == 6
        score, gradient = objective(start)
        evaluated.append((score, gradient))
        return SimpleNamespace(success=False, message="test evaluation only")

    monkeypatch.setattr(scipy.optimize, "lsq_linear", supplied_map)
    monkeypatch.setattr(scipy.optimize, "minimize", one_evaluation)
    result = free.fit(
        exp,
        200.0,
        start_turnover=5.0,
        start_pa=35.0,
        start_offset=(0.0, 0.0),
        start_inclination=60.0,
        noisy=noisy,
        progress=False,
    )
    assert result["theta"].shape == (6,)
    assert result["prior_penalty"] == pytest.approx(0.5 if noisy else 0.0, abs=1e-6)
    # The inclination scale is five degrees, so a one-sigma deviation gives
    # unit derivative in the optimizer's scaled coordinate.
    expected = np.zeros(6)
    expected[5] = 1.0 if noisy else 0.0
    np.testing.assert_allclose(evaluated[0][1], expected, rtol=0, atol=2e-6)
    assert ("plus stated kinematic prior" in result["objective"]) == noisy


def _footprint_model(mock, **kwargs):
    from dingo.model import SourceModel

    return SourceModel(
        mock.source_id,
        data_dir=mock.data_dir,
        center=(mock.truth["velocity.x0_v"], mock.truth["velocity.y0_v"]),
        noise_sigma=0.02,
        dtype=torch.float64,
        **kwargs,
    )


def test_psf_footprint_operator_agrees_with_torch_prediction(experiment):
    from dingo.model import pixel_gaussian_kernel

    model = _footprint_model(experiment.mock, psf_sigma_pixels=1.0, support_radius=12.0)
    kernel = pixel_gaussian_kernel(1.0)
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(kernel, kernel[::-1], rtol=0, atol=1e-15)
    arbitrary = np.random.default_rng(9).uniform(size=model.shape)
    point = np.array([317.0, 3.7, 1.1, 0.23, -0.41, np.deg2rad(60.0)])
    matrix = free._design_matrix(model, point)
    count = int(np.prod(model.shape))
    assert matrix.shape == (2 * count, len(model.support_index))
    sparse = matrix @ arbitrary.ravel()[model.support_index]
    # The torch prediction zeroes the map outside the footprint, then blurs.
    predicted = np.concatenate([a.detach().numpy().ravel() for a in model.predict(point, arbitrary)])
    np.testing.assert_allclose(sparse, predicted, rtol=1e-10, atol=1e-12)
    full = free._full_map(model, np.arange(len(model.support_index), dtype=float) + 1.0)
    assert np.all(full[~model.support_mask] == 0.0) and np.all(full[model.support_mask] > 0.0)
    recorded = model.configuration["direct_model"]
    assert recorded["psf"]["sigma_pixels"] == 1.0 and recorded["support_radius_pixels"] == 12.0


def test_subpixel_light_footprint_operator_agrees_with_torch_prediction(experiment):
    model = _footprint_model(experiment.mock, psf_sigma_pixels=1.0, support_light_fraction=0.99, subpixel=2)
    assert model.subpixel_offsets == [(-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)]
    light = np.clip(model.image, 0.0, None)
    assert light[model.support_mask].sum() >= 0.99 * light.sum()
    assert model.support_mask.sum() < model.support_mask.size  # a footprint, not the whole canvas
    arbitrary = np.random.default_rng(9).uniform(size=model.shape)
    point = np.array([317.0, 3.7, 1.1, 0.23, -0.41, np.deg2rad(60.0)])
    matrix = free._design_matrix(model, point)
    count = int(np.prod(model.shape))
    assert matrix.shape == (2 * count, len(model.support_index))
    sparse = matrix @ arbitrary.ravel()[model.support_index]
    predicted = np.concatenate([a.detach().numpy().ravel() for a in model.predict(point, arbitrary)])
    np.testing.assert_allclose(sparse, predicted, rtol=1e-10, atol=1e-12)
    # Four points per pixel spread the same flux as one point.
    single = free._design_matrix(
        _footprint_model(experiment.mock, psf_sigma_pixels=1.0, support_light_fraction=0.99), point
    )
    np.testing.assert_allclose(
        np.asarray(matrix.sum(axis=0)).ravel(), np.asarray(single.sum(axis=0)).ravel(), rtol=1e-9
    )
    assert matrix.nnz > single.nnz
    recorded = model.configuration["direct_model"]
    assert recorded["support_light_fraction"] == 0.99 and recorded["subpixel_grid"] == 2
    assert recorded["support_pixel_count"] == int(model.support_mask.sum())
    assert "footprint" in recorded["imaging_role"]
    mode = free._emission_mode(model)
    assert "holding 0.99 of its light" in mode and "2x2 sub-pixel grid" in mode


def test_one_subpixel_point_is_the_historical_deposit(experiment):
    implicit = _footprint_model(experiment.mock, psf_sigma_pixels=1.0, support_radius=12.0)
    explicit = _footprint_model(experiment.mock, psf_sigma_pixels=1.0, support_radius=12.0, subpixel=1)
    point = np.array([317.0, 3.7, 1.1, 0.23, -0.41, np.deg2rad(60.0)])
    first, second = free._design_matrix(implicit, point), free._design_matrix(explicit, point)
    assert (first != second).nnz == 0
    assert implicit.configuration["direct_model"] == explicit.configuration["direct_model"]
    assert "subpixel_grid" not in implicit.configuration["direct_model"]
    emission = np.random.default_rng(4).uniform(size=implicit.shape)
    for a, b in zip(implicit.predict(point, emission), explicit.predict(point, emission)):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)


def test_footprint_and_subpixel_settings_are_validated(experiment):
    for fraction in (0.0, 1.5, np.nan, True):
        with pytest.raises(ValueError, match="support_light_fraction"):
            _footprint_model(experiment.mock, support_light_fraction=fraction)
    with pytest.raises(ValueError, match="not both"):
        _footprint_model(experiment.mock, support_radius=12.0, support_light_fraction=0.99)
    for grid in (0, 5, 1.5, True):
        with pytest.raises(ValueError, match="subpixel"):
            _footprint_model(experiment.mock, subpixel=grid)


def test_explicit_default_psf_and_footprint_keep_the_historical_model(experiment):
    implicit = _footprint_model(experiment.mock)
    explicit = _footprint_model(experiment.mock, psf_sigma_pixels=0.0, support_radius=None)
    point = np.array([317.0, 3.7, 1.1, 0.23, -0.41, np.deg2rad(60.0)])
    first, second = free._design_matrix(implicit, point), free._design_matrix(explicit, point)
    count = int(np.prod(implicit.shape))
    assert first.shape == second.shape == (2 * count, count)
    assert (first != second).nnz == 0
    assert implicit.configuration["direct_model"] == explicit.configuration["direct_model"]
    assert implicit.configuration["direct_model"]["psf"] == "none"
    assert "support_radius_pixels" not in implicit.configuration["direct_model"]
    assert free._emission_mode(implicit) == "independent nonnegative pixels on the full source canvas"
