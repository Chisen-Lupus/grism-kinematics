"""Independent source integrals must preserve flux, signs and numerical limits."""

from types import SimpleNamespace

import numpy as np
import pytest

from dingo.grism import TraceCalibration
from dingo.simulation import arctan_velocity, render_clean, render_mock


def truth(**changes):
    value = {
        "velocity.V_rot": 0.0,
        "velocity.R_v": 3.0,
        "velocity.x0_v": 8.0,
        "velocity.y0_v": 8.0,
        "velocity.theta_v": 0.0,
        "velocity.inc_v": 0.6,
        "velocity.v_sys": 0.0,
        "image.R.dx": 0.0,
        "image.R.dy": 0.0,
        "image.C.dx": 0.0,
        "image.C.dy": 0.0,
    }
    value.update(changes)
    return value


def calibrations(slope=0.0):
    # At lambda=4 micron the displacement is zero. For R it grows along x;
    # for C along y. This uses the public physical polynomials, not a fitter.
    wave = np.zeros(16)
    wave[0], wave[6] = -0.05 * slope, slope
    return {p: TraceCalibration(p, "B", np.zeros(30), wave.copy(), {}) for p in ("R", "C")}


def render(point=None, **changes):
    settings = dict(
        size=17,
        emission_center=(8.0, 8.0),
        effective_radius=2.0,
        peak=1.0,
        noise_sigma=0.2,
        resolution=4,
        max_resolution=16,
        convergence_tolerance=0.01,
        chunk_nodes=5000,
    )
    settings.update(changes)
    return render_clean(
        truth() if point is None else point, calibrations(), {"R": (0, 0), "C": (0, 0)}, 4.0, **settings
    )


def test_numpy_velocity_has_correct_center_amplitude_orientation_and_systemic_shift():
    t = truth(
        **{"velocity.V_rot": 200.0, "velocity.R_v": 5.0, "velocity.inc_v": np.pi / 3, "velocity.v_sys": 12.0}
    )
    got = arctan_velocity(np.array([8.0, 13.0, 3.0, 8.0]), np.array([8.0, 8.0, 8.0, 13.0]), t)
    np.testing.assert_allclose(got, [12.0, 12 + 100 * np.sin(np.pi / 3), 12 - 100 * np.sin(np.pi / 3), 12.0])
    t["velocity.theta_v"] = np.pi / 2
    assert arctan_velocity(np.array([8.0]), np.array([13.0]), t)[0] == pytest.approx(got[1])


def test_null_integral_matches_image_and_negative_registration_shift_with_edge_loss():
    t = truth(**{"image.R.dx": 2.0, "image.R.dy": -1.0})
    result = render(t)
    np.testing.assert_allclose(result["noiseless_C"], result["image"], atol=2e-15)
    expected = np.zeros((17, 17))
    expected[1:, :-2] = result["image"][:-1, 2:]
    np.testing.assert_allclose(result["noiseless_R"], expected, atol=2e-15)
    assert result["noiseless_R"].sum() < result["image"].sum()
    assert result["metadata"]["detector"]["R"]["retained_fraction"] < 1


def test_physical_trace_sign_moves_R_x_and_C_y_in_same_positive_direction():
    t = truth(**{"velocity.v_sys": 2 * 299792.458 / (4 * 1000)})
    result = render_clean(
        t,
        calibrations(1000),
        {"R": (0, 0), "C": (0, 0)},
        4.0,
        size=17,
        emission_center=(8.0, 8.0),
        effective_radius=2.0,
        peak=1.0,
        noise_sigma=0.2,
        resolution=4,
        max_resolution=8,
    )
    expected_r, expected_c = np.zeros((17, 17)), np.zeros((17, 17))
    expected_r[:, 2:] = result["image"][:, :-2]
    expected_c[2:] = result["image"][:-2]
    np.testing.assert_allclose(result["noiseless_R"], expected_r, atol=2e-15)
    np.testing.assert_allclose(result["noiseless_C"], expected_c, atol=2e-15)


def test_emission_center_and_clump_do_not_redefine_kinematic_truth():
    t = truth(**{"velocity.V_rot": 200.0})
    first = render(t)
    changed = render(
        t, emission_center=(9.0, 7.0), clump={"center": (5.0, 10.0), "sigma": 0.8, "flux_fraction": 0.2}
    )
    np.testing.assert_array_equal(first["velocity_los"], changed["velocity_los"])
    assert not np.array_equal(first["image"], changed["image"])
    assert changed["metadata"]["emission_center"] == [9.0, 7.0]
    assert changed["metadata"]["clump"]["flux_fraction"] == 0.2


def test_resolution_failure_is_explicit_and_noise_is_only_a_tolerance_scale():
    failed = render(resolution=2, max_resolution=4, convergence_tolerance=1e-25)
    assert not failed["metadata"]["convergence"]["converged"]
    history = failed["metadata"]["convergence"]["history"]
    assert history[-1]["delta_noise_squared"] > 1e-25
    first = render(resolution=4, max_resolution=4, noise_sigma=0.1)
    second = render(resolution=4, max_resolution=4, noise_sigma=10.0)
    for key in ("image", "noiseless_R", "noiseless_C", "velocity_los"):
        np.testing.assert_array_equal(first[key], second[key])
    assert not first["metadata"]["convergence"]["converged"]
    with pytest.raises(ValueError, match="convergence_noise_sigma"):
        render(noise_sigma=0.0)
    noiseless = render(noise_sigma=0.0, convergence_noise_sigma=0.1, resolution=4, max_resolution=4)
    np.testing.assert_array_equal(first["image"], noiseless["image"])


def test_chunking_preserves_integrated_images_and_run_is_deterministic():
    first = render(chunk_nodes=1200)
    second = render(chunk_nodes=1200)
    other_chunking = render(chunk_nodes=1000000)
    for key in ("image", "noiseless_R", "noiseless_C", "velocity_los"):
        np.testing.assert_array_equal(first[key], second[key])
        np.testing.assert_allclose(first[key], other_chunking[key], atol=5e-15, rtol=2e-14)
    assert first["metadata"]["convergence"]["converged"]


def test_detector_psf_is_integrated_and_broadens_both_axes_without_changing_velocity():
    cold = render(resolution=8, max_resolution=16)
    warm = render(
        psf_sigma_pixels=0.8,
        detector_resolution=4,
        max_detector_resolution=16,
        resolution=8,
        max_resolution=16,
        convergence_tolerance=0.1,
    )
    np.testing.assert_array_equal(cold["velocity_los"], warm["velocity_los"])
    assert warm["noiseless_R"][8, 8] < cold["noiseless_R"][8, 8]
    yy, xx = np.indices((17, 17))
    for coordinate in (xx, yy):

        def second_moment(data):
            return float((data * (coordinate - 8) ** 2).sum() / data.sum())

        assert second_moment(warm["noiseless_R"]) > second_moment(cold["noiseless_R"]) + 0.4
    assert warm["metadata"]["convergence"]["detector_converged"]
    assert any(h["axis"] == "spatial_recheck" for h in warm["metadata"]["convergence"]["history"])


def test_intrinsic_dispersion_has_explicit_spectral_convergence_and_flux_conservation():
    t = truth()
    kwargs = dict(
        size=33,
        emission_center=(16.0, 16.0),
        effective_radius=2.0,
        peak=1.0,
        noise_sigma=0.5,
        resolution=4,
        max_resolution=8,
        convergence_tolerance=0.2,
        spectral_samples=5,
        max_spectral_samples=17,
    )
    cold = render_clean(t, calibrations(1000), {"R": (0, 0), "C": (0, 0)}, 4.0, **kwargs)
    warm = render_clean(
        t, calibrations(1000), {"R": (0, 0), "C": (0, 0)}, 4.0, intrinsic_dispersion_kms=30.0, **kwargs
    )
    for pupil in ("R", "C"):
        assert warm[f"noiseless_{pupil}"].sum() == pytest.approx(cold["image"].sum(), rel=1e-5)
        assert warm[f"noiseless_{pupil}"][16, 16] < cold[f"noiseless_{pupil}"][16, 16]
    conv = warm["metadata"]["convergence"]
    assert conv["spectral_converged"]
    assert conv["spectral_samples"] > 5


def test_real_calibration_adapter_does_not_render_through_legacy_closures(grism_cal):
    import torch

    # Deliberately wrong inverse closures affect ONLY discrepancy diagnostics.
    def inverse(x, y, wave):
        return torch.zeros_like(wave) + 123.0, torch.zeros_like(wave) - 456.0

    generator = SimpleNamespace(
        config={
            "summary": {"filter": "F444W", "lambda_rest": 1.875, "z": 1.1231},
            "image": {p: {"module": "B"} for p in ("R", "C")},
        },
        origins={"R": (-200, 0), "C": (0, -200)},
        device="cpu",
        fwd_models={"R": inverse, "C": inverse},
    )
    options = dict(
        size=17,
        emission_center=(8.0, 8.0),
        effective_radius=2.0,
        peak=1.0,
        noise_sigma=0.2,
        resolution=2,
        max_resolution=4,
    )
    first = render_mock(generator, truth(), **options)
    generator.fwd_models = {p: lambda x, y, wave: (x, y) for p in ("R", "C")}
    second = render_mock(generator, truth(), **options)
    for key in ("image", "noiseless_R", "noiseless_C"):
        np.testing.assert_array_equal(first[key], second[key])
    assert first["metadata"]["calibration_sha256"]
    assert (
        first["metadata"]["legacy_interpolation_discrepancy"]
        != second["metadata"]["legacy_interpolation_discrepancy"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"resolution": 0},
        {"max_resolution": 2},
        {"psf_sigma_pixels": -1},
        {"intrinsic_dispersion_kms": -1},
        {"noise_sigma": [1.0, 0.0]},
        {"clump": {"center": (8.0, 8.0), "sigma": 1.0, "flux_fraction": 1.0}},
    ],
)
def test_invalid_numerics_are_rejected(changes):
    with pytest.raises(ValueError):
        render(**changes)


def test_gaussian_pixel_integral_and_edge_losses():
    from math import erf, sqrt
    from dingo.simulation import _pixel_weights

    weights = _pixel_weights(np.array([0.0, -0.5]), np.arange(9) - 0.5, 1.0)
    assert weights[0, 0] == pytest.approx(erf(0.5 / sqrt(2)))
    assert weights[1].sum() == pytest.approx(0.5, abs=1.0e-12)
    assert np.all(weights >= 0)
    with pytest.raises(ValueError, match="positive psf"):
        render(integrate_gaussian=True)


def test_analytic_detector_preserves_centroids_and_agrees_with_fine_quadrature():
    from dingo.simulation import _reassess_rendering_noise

    opts = dict(psf_sigma_pixels=1.0, resolution=8, max_resolution=16)
    analytic = render(integrate_gaussian=True, **opts)
    fine = render(detector_resolution=16, max_detector_resolution=16, **opts)
    for p in "RC":
        a = analytic["noiseless_" + p]
        np.testing.assert_allclose(a, fine["noiseless_" + p], atol=0.002)
        y, x = np.indices(a.shape)
        assert np.sum(a * x) / a.sum() == pytest.approx(8.0, abs=1.0e-6)
        assert np.sum(a * y) / a.sum() == pytest.approx(8.0, abs=1.0e-6)
        assert a.sum() < analytic["image"].sum()
    metadata = analytic["metadata"]
    assert metadata["convergence"]["converged"]
    assert _reassess_rendering_noise(metadata, np.array([0.4, 0.4]))["convergence"]["detector_converged"]
