"""Prior flat in V(R50) and log-uniform in R_t (velocity_prior='flat-v50-log-rt')."""

import numpy as np
import pytest
import torch

from dingo.model import SourceModel, half_light_radius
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


def point(turnover=4.1):
    return np.array([231.0, turnover, np.deg2rad(38.0), 0.17, -0.23, np.deg2rad(63.0), 10.3, 10.7])


def exponential_disk(size=201, scale=6.0, axis_ratio=1.0, angle=0.0):
    yy, xx = np.indices((size, size), dtype=float) - (size - 1) / 2
    along = xx * np.cos(angle) + yy * np.sin(angle)
    across = -xx * np.sin(angle) + yy * np.cos(angle)
    return np.exp(-np.hypot(along, across / axis_ratio) / scale)


def test_half_light_radius_of_an_exponential_disk_is_1_678_scale_lengths():
    # Round, and inclined (axis ratio 0.4, tilted): the semi-major radius is the same.
    for ratio, angle in ((1.0, 0.0), (0.4, 0.7)):
        assert half_light_radius(exponential_disk(axis_ratio=ratio, angle=angle)) == pytest.approx(
            1.678 * 6.0, rel=0.02
        )


def test_half_light_radius_ignores_light_outside_the_mask_and_negative_pixels():
    image = exponential_disk(size=101, scale=4.0)
    mask = np.zeros(image.shape, bool)
    mask[30:71, 30:71] = True
    noisy = image.copy()
    noisy[~mask] = 50.0  # far away and bright: excluded by the mask
    noisy[0, 0] = -1e6  # negative: ignored
    assert half_light_radius(noisy, mask) == pytest.approx(half_light_radius(np.where(mask, image, 0.0)))
    with pytest.raises(ValueError):
        half_light_radius(np.zeros((5, 5)))


def test_prior_term_is_log_arctan_minus_log_turnover_in_both_places(mock):
    flat = model_for(mock)
    model = model_for(mock, velocity_prior="flat-v50-log-rt", prior_radius=5.0)
    a, b = point(2.0), point(20.0)
    expected = (np.log(np.arctan(5.0 / 2.0)) - np.log(2.0)) - (np.log(np.arctan(5.0 / 20.0)) - np.log(20.0))
    # MCMC side (log_prior) and optimizer side (prior_penalty) carry the same term.
    assert (model.log_prior(a) - model.log_prior(b)) - (
        flat.log_prior(a) - flat.log_prior(b)
    ) == pytest.approx(expected)

    def penalty(m, p):
        return float(m.prior_penalty(p))

    assert ((penalty(model, b) - penalty(model, a)) - (penalty(flat, b) - penalty(flat, a))) == pytest.approx(
        expected
    )
    # Flat in V(R50): large R_t (a still-rising curve) gets less prior weight than small R_t.
    assert model.log_prior(point(30.0)) < model.log_prior(point(3.0))
    # Bounds still apply.
    assert model.log_prior(point(45.0)) == -np.inf


def test_prior_gradient_matches_finite_differences(mock):
    model = model_for(mock, velocity_prior="flat-v50-log-rt", prior_radius=5.0, use_inclination_prior=False)
    theta = torch.tensor(point(), dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(model.prior_penalty(theta), theta)[0].numpy()
    step = 1e-6
    numeric = (
        float(model.prior_penalty(point(4.1 + step))) - float(model.prior_penalty(point(4.1 - step)))
    ) / (2 * step)
    assert gradient[1] == pytest.approx(numeric, rel=1e-6)
    assert np.all(gradient[[0, 2, 3, 4, 5, 6, 7]] == 0)


def test_default_radius_comes_from_the_image_and_is_recorded(mock):
    model = model_for(mock, velocity_prior="flat-v50-log-rt", support_light_fraction=0.99)
    assert model.prior_radius == pytest.approx(half_light_radius(model.image, model.support_mask))
    record = model.configuration["direct_model"]
    assert (
        record["velocity_prior"] == "flat-v50-log-rt" and record["prior_radius_pixels"] == model.prior_radius
    )
    assert "velocity_prior" not in model_for(mock).configuration["direct_model"]
    assert model_for(mock).prior_radius is None


@pytest.mark.parametrize(
    "bad",
    [
        dict(velocity_prior="flat"),
        dict(prior_radius=3.0),
        dict(velocity_prior="flat-v50-log-rt", prior_radius=-1.0),
    ],
)
def test_invalid_prior_settings_are_refused(mock, bad):
    with pytest.raises(ValueError):
        model_for(mock, **bad)
