"""Coarse brightness map: nonnegative node values with bilinear fill-in (map_spacing)."""

import numpy as np
import pytest
import torch

from dingo import likelihood as free
from dingo import nnls
from dingo.model import SourceModel, tent_basis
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


@pytest.mark.parametrize("spacing", [1.0, 1.5, 2.0, 3.0])
def test_tent_weights_are_nonnegative_and_sum_to_one_on_the_footprint(spacing):
    mask = np.zeros((21, 21), bool)
    mask[4:17, 6:15] = True
    basis, (nodes_x, nodes_y) = tent_basis((21, 21), spacing, mask)
    dense = basis.toarray()
    assert np.all(dense >= 0)
    np.testing.assert_allclose(dense.sum(axis=1)[mask.ravel()], 1.0, atol=1e-12)
    assert np.all(dense[~mask.ravel()] == 0)
    assert np.all(dense.sum(axis=0) > 0)  # every kept node reaches the footprint
    # Nodes lie on a grid through the canvas centre, spacing apart.
    np.testing.assert_allclose(((nodes_x - 10.0) / spacing) % 1, 0.0, atol=1e-9)
    np.testing.assert_allclose(((nodes_y - 10.0) / spacing) % 1, 0.0, atol=1e-9)
    # A linear brightness ramp is reproduced exactly between nodes.
    ramp = basis @ (1.0 + 0.1 * nodes_x + 0.05 * nodes_y)
    yy, xx = np.indices((21, 21))
    np.testing.assert_allclose(
        ramp[mask.ravel()], (1.0 + 0.1 * xx + 0.05 * yy).ravel()[mask.ravel()], atol=1e-12
    )


def test_unit_spacing_is_one_value_per_pixel():
    mask = np.zeros((21, 21), bool)
    mask[3:9, 5:12] = True
    basis, _ = tent_basis((21, 21), 1.0, mask)
    assert basis.shape[1] == mask.sum()
    dense = basis.toarray()
    np.testing.assert_array_equal(dense[mask.ravel()].sum(axis=0), np.ones(mask.sum()))
    np.testing.assert_array_equal(np.count_nonzero(dense, axis=1)[mask.ravel()], 1)


def test_coarser_spacing_keeps_fewer_values(mock):
    counts = [
        model_for(mock, support_light_fraction=0.99, map_spacing=s).map_basis.shape[1]
        for s in (1.0, 2.0, 3.0)
    ]
    pixels = int(model_for(mock, support_light_fraction=0.99).support_mask.sum())
    assert counts[0] == pixels and counts[0] > counts[1] > counts[2]


def test_design_matrix_matches_the_torch_prediction_with_a_coarse_map(mock):
    model = model_for(mock, psf_sigma_pixels=1.0, support_light_fraction=0.99, subpixel=2, map_spacing=2.0)
    values = np.random.default_rng(7).uniform(0.01, 0.3, size=model.map_basis.shape[1])
    matrix = free._design_matrix(model, point())
    assert matrix.shape[1] == values.size
    emission = free._full_map(model, values)
    assert emission.shape == model.shape and np.all(emission >= 0)
    assert np.all(emission[~model.support_mask] == 0)
    with torch.no_grad():
        predicted_r, predicted_c = model.predict(point(), emission)
    np.testing.assert_allclose(
        matrix @ values, np.r_[predicted_r.numpy().ravel(), predicted_c.numpy().ravel()], rtol=0.0, atol=1e-12
    )


def test_unit_spacing_gives_the_same_profile_score_as_the_pixel_map(mock):
    settings = dict(psf_sigma_pixels=1.0, support_light_fraction=0.99, subpixel=2)
    pixel = nnls.profile_map(model_for(mock, **settings), point())
    unit = nnls.profile_map(model_for(mock, map_spacing=1.0, **settings), point())
    assert pixel["success"] and unit["success"]
    assert unit["chi2"] == pytest.approx(pixel["chi2"], rel=1e-9, abs=1e-6)
    np.testing.assert_allclose(unit["emission"], pixel["emission"], atol=1e-6)


def test_coarse_map_fit_gradient_matches_the_refitted_score(mock, monkeypatch):
    from types import SimpleNamespace

    import scipy.optimize

    model = model_for(
        mock,
        use_inclination_prior=False,
        psf_sigma_pixels=1.0,
        support_light_fraction=0.99,
        subpixel=2,
        map_spacing=2.0,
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
    for index in (0, -2):
        delta = np.zeros(8)
        delta[index] = 1e-4 * (100.0 if index == 0 else 1.0)
        hi, lo = nnls.profile_map(model, p + delta), nnls.profile_map(model, p - delta)
        numeric = 0.5 * (hi["chi2"] - lo["chi2"]) / (2 * delta[index])
        assert scaled_gradient[index] / model.parameter_scales[index] == pytest.approx(
            numeric, rel=5e-3, abs=0.05
        )


def test_coarse_map_is_recorded_and_refused_for_other_map_treatments(mock):
    model = model_for(mock, support_light_fraction=0.99, map_spacing=2.0)
    record = model.configuration["direct_model"]
    assert record["map_spacing_pixels"] == 2.0 and record["map_node_count"] == model.map_basis.shape[1]
    assert "nodes 2 pixels apart" in free._emission_mode(model)
    assert (
        "map_spacing_pixels" not in model_for(mock, support_light_fraction=0.99).configuration["direct_model"]
    )
    p = point()
    with pytest.raises(ValueError, match="nonnegative profile"):
        free.fit(model, p[0], start_center=p[6:], map_treatment="marginal", progress=False)


@pytest.mark.parametrize("bad", [0.5, 11.0, np.nan, True])
def test_map_spacing_must_be_a_sensible_spacing(mock, bad):
    with pytest.raises(ValueError, match="map_spacing"):
        model_for(mock, map_spacing=bad)
