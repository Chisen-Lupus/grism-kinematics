import numpy as np

import dingo.plotting as cp


def test_contours_use_the_advertised_enclosed_probabilities():
    assert cp.LEVELS == (0.68, 0.95)


class _FakeModel:
    """Flat in parameter 0 on [0, 10]; Gaussian (mean 5, sigma 1) in parameter 1 on [0, 10]."""

    theta_bounds = (np.array([0.0, 0.0]), np.array([10.0, 10.0]))
    fixed_rdy = None

    def log_prior(self, theta):
        theta = np.asarray(theta, dtype=float)
        inside = ((theta >= 0) & (theta <= 10)).all(axis=-1)
        return np.where(inside, -0.5 * (theta[..., 1] - 5.0) ** 2, -np.inf)


def test_prior_samples_follow_the_models_log_prior(monkeypatch):
    monkeypatch.setattr(cp, "PRIOR_WALKERS", 32)
    monkeypatch.setattr(cp, "PRIOR_STEPS", 4000)
    monkeypatch.setattr(cp, "PRIOR_DISCARD", 500)
    draws = cp.prior_samples(_FakeModel())
    assert draws.shape[1] == 2
    assert draws[:, 0].min() >= 0 and draws[:, 0].max() <= 10
    assert abs(draws[:, 0].mean() - 5.0) < 0.3 and abs(draws[:, 0].std() - 10 / np.sqrt(12)) < 0.2  # flat
    assert abs(draws[:, 1].mean() - 5.0) < 0.15 and abs(draws[:, 1].std() - 1.0) < 0.1  # Gaussian


def test_prior_samples_skip_a_fixed_parameter():
    model = _FakeModel()
    model.fixed_rdy = 0.0
    assert cp.prior_samples(model) is None
