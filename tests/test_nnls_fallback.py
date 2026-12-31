"""Residual-space NNLS fallback for synthetic ill-conditioned detector maps."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import nnls
from scipy.sparse import csr_matrix

from dingo import nnls as solver


def _no_bounded_restart(*args, **kwargs):
    raise AssertionError("The residual-space fallback should certify this map.")


def _force_fallback(*args, **kwargs):
    raise ArithmeticError("Exercise residual-space fallback.")


@pytest.mark.parametrize("case", ["budget", "rank"])
def test_fallback_certifies_detector_fit_without_bounded_restart(case, monkeypatch):
    # A negative unconstrained amplitude requires a second pivot. A duplicate
    # column instead makes the first active system singular.
    columns = np.array([[1.0, 0.5], [0.5, 1.0], [0.2, 0.2]])
    if case == "rank":
        columns = np.column_stack((columns, columns[:, 0]))
    matrix = csr_matrix(columns)
    observed = np.array([1.0, 0.1, 0.2])
    monkeypatch.setattr(solver, "lsq_linear", _no_bounded_restart)

    result = solver.solve_nnls(
        matrix, observed, objective_tolerance=1e-10, max_pivot_iterations=1 if case == "budget" else 200
    )
    reference, residual = nnls(matrix.toarray(), observed, maxiter=10000)

    assert result["success"] and result["fallback_used"]
    assert result["method"] == "bounded_active_lsmr"
    assert result["gap"] <= 1e-10
    assert np.all(result["x"] >= 0)
    assert result["objective"] == pytest.approx(0.5 * residual**2, abs=1e-10)
    # The emission need not be unique when detector columns are dependent.
    np.testing.assert_allclose(matrix @ result["x"], matrix @ reference, rtol=0, atol=2e-5)


def test_exactly_dependent_emission_columns_preserve_detector_optimum(monkeypatch):
    matrix = csr_matrix([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    observed = np.array([1.0, -0.1, 0.8])
    monkeypatch.setattr(solver, "lsq_linear", _no_bounded_restart)
    result = solver.solve_nnls(matrix, observed)
    reference, residual = nnls(matrix.toarray(), observed)
    assert result["success"] and result["fallback_used"]
    assert result["method"] == "bounded_active_lsmr"
    assert result["gap"] <= 1e-10
    assert result["objective"] == pytest.approx(0.5 * residual**2, abs=1e-10)
    np.testing.assert_allclose(matrix @ result["x"], matrix @ reference, rtol=0, atol=2e-5)


@pytest.mark.parametrize("initial", [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]])
def test_incorrect_initial_support_can_add_missing_emission_pixels(initial, monkeypatch):
    matrix = csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.2, 0.3]])
    observed = matrix @ np.array([0.4, 0.8])
    monkeypatch.setattr(solver, "_block_pivot", _force_fallback)
    monkeypatch.setattr(
        solver, "minimize", lambda *args, **kwargs: SimpleNamespace(x=np.asarray(initial), nit=0)
    )
    monkeypatch.setattr(solver, "lsq_linear", _no_bounded_restart)

    result = solver.solve_nnls(matrix, observed)
    assert result["success"] and result["method"] == "bounded_active_lsmr"
    assert result["gap"] <= 1e-10
    np.testing.assert_allclose(result["x"], [0.4, 0.8], rtol=0, atol=1e-9)


def test_feasible_but_inaccurate_fallback_candidates_are_not_accepted(monkeypatch):
    matrix = csr_matrix(np.eye(2))
    observed = np.ones(2)
    visited = []

    def candidates(*args, **kwargs):
        for iteration, value in enumerate((np.zeros(2), np.full(2, 5.0), np.ones(2)), 1):
            visited.append(iteration)
            yield value, iteration

    monkeypatch.setattr(solver, "_block_pivot", _force_fallback)
    monkeypatch.setattr(solver, "_bounded_candidates", candidates)
    monkeypatch.setattr(solver, "lsq_linear", _no_bounded_restart)
    result = solver.solve_nnls(matrix, observed)

    assert visited == [1, 2, 3]
    assert result["success"] and result["gap"] <= 1e-10
    np.testing.assert_array_equal(result["x"], observed)
