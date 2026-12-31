"""Verify score equivalence, certificates, degeneracies, and failure handling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.optimize import nnls
from scipy.sparse import csr_matrix

from dingo import nnls as fast


def test_nearly_dependent_columns_match_dense_nnls():
    # Mimic overlapping detector footprints and compare predictions, since
    # individual brightness values are poorly constrained.
    rng = np.random.default_rng(92)
    columns = rng.random((35, 28)) * (rng.random((35, 28)) < 0.2)
    columns[:, -1] = columns[:, 0] + 1e-4 * columns[:, -1]
    matrix = csr_matrix(columns)
    observed = rng.normal(size=35)
    reference, norm = nnls(matrix.toarray(), observed)
    result = fast.solve_nnls(matrix, observed, max_pivot_iterations=60)
    assert result["success"]
    assert not result["fallback_used"]
    assert result["gap"] <= 1e-10
    assert result["objective"] == pytest.approx(0.5 * norm**2, abs=1e-12)
    np.testing.assert_allclose(matrix @ result["x"], matrix @ reference, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_sparse_solver_matches_independent_dense_nnls(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(size=(70, 35)) * (rng.random((70, 35)) < 0.15)
    matrix[:35] += np.eye(35)
    observed = rng.normal(size=70)
    result = fast.solve_nnls(csr_matrix(matrix), observed)
    expected, residual = nnls(matrix, observed)
    assert result["success"]
    assert not result["fallback_used"]
    assert result["gap"] < 1e-10
    assert result["kkt_violation"] < 1e-11
    np.testing.assert_allclose(result["x"], expected, atol=1e-10, rtol=1e-10)
    assert result["objective"] == pytest.approx(0.5 * residual**2, abs=1e-12)


def test_singular_map_falls_back_without_ridge_or_prior():
    matrix = csr_matrix([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    result = fast.solve_nnls(matrix, np.array([1.0, -0.1, 0.8]), objective_tolerance=1e-8)
    reference, residual = nnls(matrix.toarray(), np.array([1.0, -0.1, 0.8]))
    assert result["fallback_used"]
    assert result["success"]
    assert result["objective"] == pytest.approx(0.5 * residual**2, abs=1e-8)


def test_invisible_columns_and_negative_data_have_zero_solution():
    matrix = csr_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    result = fast.solve_nnls(matrix, np.array([-1.0, -2.0]))
    assert result["success"]
    np.testing.assert_array_equal(result["x"], np.zeros(3))
    assert result["gap"] == pytest.approx(0.0, abs=1e-20)


def test_column_equilibration_retains_weak_visible_pixels_without_regularization():
    # The weak column needs a large amplitude. Clipping source intensities,
    # discarding columns, or adding even a small ridge would change the answer.
    base = np.array([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.2, 0.0, 1.0], [0.5, 0.4, 0.1]])
    scales = np.array([1e-8, 1.0, 1e6])
    matrix = csr_matrix(base * scales)
    observed = base @ np.array([0.7, 0.3, 0.2])
    result = fast.solve_nnls(matrix, observed, objective_tolerance=1e-10)
    assert result["success"] and result["column_equilibrated"]
    np.testing.assert_allclose(result["x"] * scales, [0.7, 0.3, 0.2], rtol=1e-10, atol=1e-10)
    assert result["x"][0] > 1e7
    assert result["gap"] <= 1e-10
    np.testing.assert_allclose(matrix @ result["x"], observed, atol=1e-12)


def test_column_rescaling_preserves_noisy_profile_objective():
    rng = np.random.default_rng(431)
    base = rng.uniform(0.0, 1.0, (45, 20)) * (rng.random((45, 20)) < 0.2)
    base[:20] += np.eye(20)
    observed = rng.normal(size=45)
    scales = np.geomspace(1e-7, 1e7, 20)
    plain = fast.solve_nnls(csr_matrix(base), observed)
    rescaled = fast.solve_nnls(csr_matrix(base * scales), observed)
    assert plain["success"] and rescaled["success"]
    assert plain["objective"] == pytest.approx(rescaled["objective"], abs=1e-10)
    np.testing.assert_allclose(plain["x"], rescaled["x"] * scales, atol=1e-10, rtol=1e-9)


def test_scipy_success_without_certificate_is_not_accepted(monkeypatch):
    def failed_pivot(*args, **kwargs):
        raise ArithmeticError("forced failure")

    monkeypatch.setattr(fast, "_block_pivot", failed_pivot)
    monkeypatch.setattr(fast, "_bounded_candidates", lambda *args, **kwargs: iter([(np.zeros(2), 1)]))
    monkeypatch.setattr(
        fast, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=np.zeros(2), nit=1, success=True)
    )
    result = fast.solve_nnls(csr_matrix(np.eye(2)), np.ones(2))
    assert result["fallback_used"]
    assert result["scipy_success"]
    assert not result["success"]
    assert result["gap"] > 0.5


def test_objective_certificate_bounds_error_for_approximate_map():
    matrix = csr_matrix([[1.0, 0.2], [0.3, 1.0], [0.5, 0.7]])
    observed = np.array([1.0, -0.5, 0.2])
    exact, norm = nnls(matrix.toarray(), observed)
    for emission in (np.zeros(2), np.ones(2), exact + 0.01):
        certificate = fast._certificate(matrix, observed, emission)
        suboptimality = certificate["objective"] - 0.5 * norm**2
        assert suboptimality <= certificate["gap"] + 1e-12


def test_local_dual_certificate_does_not_shift_unrelated_detector_pixels():
    matrix = csr_matrix(np.eye(2))
    observed = np.array([1.0, 100.0])
    emission = np.array([1.0 - 1e-5, 100.0])
    certificate = fast._certificate(matrix, observed, emission)
    # True suboptimality is5e-11. A global correction would give a loose
    # approximately.001 bound by perturbing the unrelated bright second pixel.
    assert certificate["objective"] <= certificate["gap"]
    assert certificate["gap"] < 6e-11


def test_explicit_sparse_zeros_do_not_weaken_local_dual_certificate():
    matrix = csr_matrix(([1.0, 0.0, 0.0, 1.0], ([0, 1, 0, 1], [0, 0, 1, 1])), shape=(2, 2))
    observed = np.array([1.0, 100.0])
    emission = np.array([1.0 - 1e-5, 100.0])
    explicit = fast._certificate(matrix, observed, emission)
    sparse = fast._certificate(csr_matrix(np.eye(2)), observed, emission)
    assert explicit == sparse


@pytest.mark.parametrize("matrix,observed", [([[-1.0]], [1.0]), ([[np.nan]], [1.0]), ([[1.0]], [np.inf])])
def test_rejects_inputs_that_break_certificate(matrix, observed):
    with pytest.raises(ValueError):
        fast.solve_nnls(csr_matrix(matrix), observed)


def test_profile_matches_existing_raw_pixel_objective_and_is_stateless(tmp_path, grism_cal):
    from dingo.likelihood import profile_map
    from dingo.model import SourceModel
    from dingo.simulation import make_mock

    mock = make_mock(tmp_path / "mock", size=21, center=(10.3, 10.7), effective_radius=3.0, noise_sigma=0.02)
    model = SourceModel(
        mock.source_id,
        data_dir=mock.data_dir,
        center=(10.0, 10.0),
        free_center=True,
        center_bounds=((2.0, 18.0), (2.0, 18.0)),
        inclination_mean=60.0,
        inclination_sigma=5.0,
        noise_sigma=(0.02, 0.03),
        dtype=torch.float64,
    )
    point = np.array([231.0, 4.1, np.deg2rad(38.0), 0.17, -0.23, np.deg2rad(63.0), 10.3, 10.7])
    # Truth and display maps are not part of this profile calculation.
    (mock.directory / "truth.json").unlink()
    (mock.directory / "truth.npz").unlink()
    first = fast.profile_map(model, point)
    other = point.copy()
    other[0] = 80.0
    fast.profile_map(model, other)
    model.image[:] = np.nan
    repeated = fast.profile_map(model, point)
    reference = profile_map(model, point, tolerance=1e-12, max_iterations=400, max_linear_iterations=4000)
    assert first["success"] and repeated["success"] and reference["success"]
    assert first["score_error_upper_bound"] <= 1e-6
    assert 0.5 * first["chi2"] == pytest.approx(0.5 * reference["chi2"], abs=1e-5)
    assert first["prior_penalty"] == reference["prior_penalty"]
    np.testing.assert_array_equal(first["emission"], repeated["emission"])
    assert first["chi2"] == repeated["chi2"]
