"""Invariants of the opt-in Sérsic versus free-map experiment."""

import numpy as np
import pytest
import torch

from dingo import nnls
from dingo.validation import morphology as trial


def test_exponential_member_and_rotation():
    # n=1, major-axis e-folding length 2, minor-axis length 1, rotated 90 degrees.
    shape = torch.tensor([1.0, 2.0, 4.0, 1.0, 0.5, np.pi / 2], dtype=torch.float64)
    x, y = torch.tensor([[1.0, 1.0, 2.0], [2.0, 4.0, 2.0]], dtype=torch.float64)
    profile = trial.sersic_profile(x, y, shape)
    np.testing.assert_allclose(profile, [1.0, np.exp(-1), np.exp(-1)], atol=1.0e-6)


def test_sersic_wings_remain_normalizable_in_small_footprint():
    # An allowed compact shape centered just outside the footprint would
    # otherwise underflow at every supported subpixel.
    shape = torch.tensor([4.0, 4.0, 0.4, 0.4, 0.15, 0.0], dtype=torch.float64, requires_grad=True)
    x = torch.tensor([0.0, 2.0, 4.0])
    light = trial.sersic_profile(x, x, shape, torch.tensor([1.0, 1.0, 0.0]))
    assert torch.isfinite(light).all() and light.sum() > 0 and light[-1] == 0.0
    assert torch.isfinite(torch.autograd.grad(light.sum(), shape)[0]).all()


@pytest.fixture(scope="module")
def pair(tmp_path_factory, grism_cal):
    root = tmp_path_factory.mktemp("morphology")
    return [trial._generate(root / str(j), 2, 35, 713, f) for j, f in enumerate((0.0, trial.FRACTION))]


@pytest.fixture
def model(pair):
    mock = pair[0]
    return trial._source_model(mock.data_dir, mock.source_id, 2.0)


def test_matching_noise_flux_and_velocity(pair):
    from astropy.io import fits

    assert pair[0].truth == pair[1].truth
    noises = []
    for mock in pair:
        assert mock.metadata["source_flux"] == pytest.approx(8.0, rel=1.0e-3)
        with np.load(mock.directory / "truth.npz") as clean:
            images = mock.data_dir / f"ID{mock.source_id}"
            noises.append([fits.getdata(images / f"{p}.fits") - clean[f"noiseless_{p}"] for p in "RC"])
    np.testing.assert_allclose(noises[0], noises[1], atol=1.0e-12)
    assert not np.array_equal(noises[0][0], noises[0][1])


THETA = np.array([215.0, 3.1, 0.44, 0.0, 0.0, 1.01, 14.9, 15.2])
PROFILE = np.r_[THETA, 15.05, 14.95, 3.0, 1.1, 0.68, 0.41]


def test_both_pupils_match_production_profile(model):
    model.valid_by_pupil["R"][14, 15] = False
    model.sigma_by_pupil["C"] *= 1.4
    expected = nnls.profile_map(model, THETA)
    assert expected["success"]
    objective = trial._Objective(model, "free", "RC")
    score, light, chi2 = objective.evaluate(torch.from_numpy(THETA))
    np.testing.assert_allclose(light, expected["emission"], atol=1.0e-7)
    assert chi2.item() == pytest.approx(expected["chi2"], abs=2.0e-6)
    assert score.item() == pytest.approx(0.5 * expected["chi2"] + expected["prior_penalty"], abs=1.0e-6)


@pytest.mark.parametrize("use,omit", [("R", "C"), ("C", "R")])
@pytest.mark.parametrize("family,params", [("free", THETA), ("sersic", PROFILE)])
def test_omitted_pupil_and_direct_image_cannot_change_score(model, use, omit, family, params):
    def evaluate():
        return trial._Objective(model, family, use).evaluate(torch.from_numpy(params))

    before = evaluate()
    model.image.fill(np.nan)
    model.data[omit].add_(1.0e3)
    for a, b in zip(before, evaluate()):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
    model.data[use][0, 0] += 10
    assert evaluate()[0] > before[0]


def test_sersic_amplitude_and_gradient(model):
    objective = trial._Objective(model, "sersic", "RC")
    theta = torch.from_numpy(THETA)
    score, light, chi2 = objective.evaluate(torch.from_numpy(PROFILE))
    assert torch.isfinite(score) and light.max() > 0 and light.min() >= 0
    torch.testing.assert_close(chi2, model.chi2(theta, emission=light))
    for factor in (0.999, 1.001):
        assert model.chi2(theta, emission=light * factor) > chi2
    _, gradient = objective.gradient(PROFILE)
    for i in [0, 2, 6, 8, 10, 11, 12, 13]:
        step = np.zeros_like(PROFILE)
        step[i] = 1.0e-5
        hi, lo = (objective.evaluate(torch.from_numpy(PROFILE + d))[0] for d in (step, -step))
        assert gradient[i] == pytest.approx((hi - lo).item() / (2 * step[i]), rel=2.0e-4, abs=2.0e-5)


def test_known_excess_map():
    y, x = np.indices((31, 31))
    knot = np.exp(-((x - 17) ** 2 + (y - 14) ** 2))
    assert trial._relative_error(knot, knot) == 0.0
    assert trial._relative_error(np.zeros_like(knot), knot) == pytest.approx(1.0)


@pytest.mark.parametrize("family", trial.FAMILIES)
def test_point_fit_returns_a_shared_reproducible_map(model, family, monkeypatch):
    monkeypatch.setattr(trial, "STARTS", trial.STARTS[:1])
    point = trial.fit_point(model, family, "RC")
    theta = torch.as_tensor(point["theta"])
    assert point["shape"].size == (0 if family == "free" else 6)
    assert point["nfev"] > 0 and np.isfinite(point["score"])
    np.testing.assert_array_equal(theta[3:5], [0.0, 0.0])
    assert point["emission"].min() >= 0
    chi2 = model.chi2(theta, emission=point["emission"]).item()
    assert chi2 == pytest.approx(point["chi2"], abs=1.0e-7)
    assert point["score"] == pytest.approx(0.5 * chi2 - model.log_prior(theta.numpy()), abs=1.0e-7)


def test_run_protects_previous_results(tmp_path):
    output = tmp_path / "fits.csv"
    output.write_text("prior results")
    with pytest.raises(FileExistsError):
        trial.main(["--output", str(tmp_path)])
    assert output.read_text() == "prior results"
