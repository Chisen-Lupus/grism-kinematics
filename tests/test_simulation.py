"""A recovery fixture must not borrow real pixels or leak mutable inputs."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from dingo.simulation import load_mock, make_mock, resample_mock


def test_same_seed_reproduces_images_and_noise_is_independent(tmp_path, grism_cal):
    first = make_mock(tmp_path / "first", noise_sigma=0.02, seed=17)
    second = make_mock(tmp_path / "second", noise_sigma=0.02, seed=17)
    different = make_mock(tmp_path / "different", noise_sigma=0.02, seed=18)

    def source(mock, pupil):
        return fits.getdata(mock.data_dir / f"ID{mock.source_id}" / f"{pupil}.fits")

    with np.load(first.directory / "truth.npz") as saved:
        residuals = []
        for pupil in ("R", "C"):
            np.testing.assert_array_equal(source(first, pupil), source(second, pupil))
            assert not np.array_equal(source(first, pupil), source(different, pupil))
            residuals.append(source(first, pupil) - saved[f"noiseless_{pupil}"])
    for noise in residuals:
        assert np.std(noise) == pytest.approx(0.02, rel=0.05)
    assert abs(np.corrcoef([a.ravel() for a in residuals])[0, 1]) < 0.05
    assert first.metadata["psf"] == "none"
    assert first.metadata["intrinsic_dispersion_kms"] == 0
    assert first.truth["velocity.V_rot"] == 200.0


def test_nonrotating_source_follows_constant_calibrated_translation(tmp_path, grism_cal):
    """A zero-velocity image must translate by the trace, not rotate/shear."""
    import torch

    from dingo import grism

    mock = make_mock(tmp_path / "null", velocity=0.0, noise_sigma=0.0, effective_radius=4.0)
    with np.load(mock.directory / "truth.npz") as saved:
        assert np.count_nonzero(saved["velocity_los"]) == 0
        source = saved["image"]
        yy, xx = np.indices(source.shape)

        def centroid(a):
            return np.array([(a * xx).sum(), (a * yy).sum()]) / a.sum()

        for pupil in ("R", "C"):
            _, spatial, dispersion = grism.load_nircam_wfss_model(pupil, "B", "F444W")
            forward = grism.get_grism_model_torch(
                spatial, dispersion, pupil, 1024, 1024, direction="forward", device="cpu"
            )
            wavelength = torch.tensor([1.875], dtype=torch.float32) * (1 + 1.1231)
            at_middle = forward(torch.tensor(40.0), torch.tensor(40.0), wavelength)
            origin = np.array([int(at_middle[0]) - 40, int(at_middle[1]) - 40])
            displacement = np.array(
                [float(v) for v in forward(torch.tensor(0.0), torch.tensor(0.0), wavelength)]
            )
            expected_shift = origin - displacement
            actual = saved[f"noiseless_{pupil}"]
            np.testing.assert_allclose(centroid(actual) - centroid(source), expected_shift, atol=2e-5)
            assert actual.sum() == pytest.approx(source.sum(), rel=2e-6)
            working = fits.getdata(mock.data_dir / f"ID{mock.source_id}" / f"{pupil}.fits")
            np.testing.assert_array_equal(working, actual)


def test_changed_inputs_are_rejected_and_invalid_overwrite_preserves_case(tmp_path, grism_cal):
    mock = make_mock(tmp_path / "case")
    original_record = (mock.directory / "truth.json").read_bytes()
    with pytest.raises(ValueError, match="nonnegative"):
        make_mock(mock.directory, noise_sigma=-1.0, overwrite=True)
    assert (mock.directory / "truth.json").read_bytes() == original_record
    path = mock.data_dir / f"ID{mock.source_id}" / "R.fits"
    with fits.open(path, mode="update") as hdus:
        hdus[0].data[0, 0] += 1.0
    with pytest.raises(ValueError, match="input changed"):
        load_mock(mock.directory)


def test_unmarked_or_real_data_directory_cannot_be_overwritten(tmp_path):
    from dingo.config import DATA_DIR

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    sentinel = unrelated / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="without a simulation record"):
        make_mock(unrelated, overwrite=True)
    assert sentinel.read_text() == "keep"
    with pytest.raises(ValueError, match="real source data"):
        make_mock(DATA_DIR / "ID1", overwrite=True)


def test_real_data_protection_follows_workspace_symlink(tmp_path, monkeypatch):
    from dingo import simulation

    monkeypatch.delenv("DINGO_DATA_DIR", raising=False)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    raw = tmp_path / "observations"
    raw.mkdir()
    link = workspace / "data"
    link.symlink_to(raw, target_is_directory=True)
    monkeypatch.setattr(simulation, "REPO", workspace)
    for destination in (raw, raw / "ID1", link / "ID1"):
        with pytest.raises(ValueError, match="real source data"):
            simulation._check_destination(destination, overwrite=True)
    assert not list(raw.iterdir())


def test_saved_config_points_to_final_inputs_without_real_data(tmp_path, grism_cal):
    import yaml

    mock = make_mock(tmp_path / "case")
    folder = mock.data_dir / f"ID{mock.source_id}"
    config = yaml.safe_load((folder / "config_kinematics.yaml").read_text())
    for pupil in ("R", "C"):
        assert Path(config["image"][pupil]["path"][0]) == folder / f"{pupil}.fits"
    assert load_mock(mock.directory).truth == mock.truth
    assert mock.metadata["noise_sigma"] == 0.02


def test_noise_resampling_reuses_clean_images_without_running_renderer(tmp_path, grism_cal, monkeypatch):
    from dingo import simulation

    first = make_mock(tmp_path / "first", seed=19)
    record_before = (first.directory / "truth.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Resampling must not run the clean renderer")

    monkeypatch.setattr(simulation, "_pixel_render", forbidden)
    second = resample_mock(first, tmp_path / "second", seed=19)
    other = resample_mock(first, tmp_path / "other", seed=20, noise_sigma=(0.03, 0.07))
    assert (first.directory / "truth.json").read_bytes() == record_before
    assert (first.directory / "truth.npz").read_bytes() == (second.directory / "truth.npz").read_bytes()
    for pupil, sigma in zip(("R", "C"), (0.03, 0.07)):

        def path(m):
            return m.data_dir / f"ID{m.source_id}" / f"{pupil}.fits"

        np.testing.assert_array_equal(fits.getdata(path(first)), fits.getdata(path(second)))
        with np.load(first.directory / "truth.npz") as arrays:
            residual = fits.getdata(path(other)) - arrays[f"noiseless_{pupil}"]
        assert np.std(residual) == pytest.approx(sigma, rel=0.05)
    assert other.metadata["noise_sigma"] == [0.03, 0.07]
    assert second.metadata["resampled_from"]["truth_npz_sha256"] == first.metadata["truth_npz_sha256"]
    assert second.metadata["generation_provenance"] == first.metadata["generation_provenance"]
    with pytest.raises(ValueError, match="nonnested"):
        resample_mock(first, first.directory, seed=20, overwrite=True)


def test_correlated_noise_has_known_stationary_marginal_rms_and_independent_grisms():
    from dingo.simulation import _noise_images

    clean = [np.zeros((512, 512), dtype=np.float32)] * 2
    noisy, metadata = _noise_images(clean, [0.03, 0.07], seed=27, correlation_sigma=1.2)
    repeated, _ = _noise_images(clean, [0.03, 0.07], seed=27, correlation_sigma=1.2)
    for values, same, sigma in zip(noisy, repeated, (0.03, 0.07)):
        np.testing.assert_array_equal(values, same)
        assert np.std(values) == pytest.approx(sigma, rel=0.04)
        edge = np.concatenate(
            (values[:8].ravel(), values[-8:].ravel(), values[8:-8, :8].ravel(), values[8:-8, -8:].ravel())
        )
        assert np.std(edge) == pytest.approx(sigma, rel=0.15)
        assert np.corrcoef(values[:, 1:].ravel(), values[:, :-1].ravel())[0, 1] > 0.7
    assert abs(np.corrcoef(noisy[0].ravel(), noisy[1].ravel())[0, 1]) < 0.03
    assert metadata["independent_grisms"]


def test_separate_emission_center_registration_and_reproducible_metadata(tmp_path, grism_cal):
    import hashlib

    first = make_mock(tmp_path / "offset", emission_center=(38.0, 42.0), r_offset=(0.4, -0.7))
    assert first.truth["velocity.x0_v"] == 40.3
    assert first.truth["velocity.y0_v"] == 40.7
    assert first.truth["image.R.dx"] == 0.4
    assert first.truth["image.R.dy"] == -0.7
    assert first.metadata["emission_center"] == [38.0, 42.0]
    with np.load(first.directory / "truth.npz") as arrays:
        assert np.unravel_index(np.argmax(arrays["image"]), arrays["image"].shape) == (42, 38)
    for filename, digest in first.metadata["generation_provenance"]["calibration_sha256"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
    settings = first.metadata["generation_settings"]
    repeat = make_mock(tmp_path / "repeat", **settings)
    for pupil in ("R", "C"):
        np.testing.assert_array_equal(
            fits.getdata(first.data_dir / f"ID{first.source_id}" / f"{pupil}.fits"),
            fits.getdata(repeat.data_dir / f"ID{repeat.source_id}" / f"{pupil}.fits"),
        )


def test_quadrature_manifest_and_cached_clean_images(tmp_path, grism_cal):
    mock = make_mock(
        tmp_path / "quadrature",
        renderer="quadrature",
        size=17,
        center=(8.2, 8.4),
        emission_center=(8.0, 8.0),
        effective_radius=1.5,
        rendering_resolution=4,
        rendering_max_resolution=8,
        noise_sigma=0.0,
        convergence_noise_sigma=0.02,
    )
    assert mock.metadata["renderer"] == "quadrature"
    convergence = mock.metadata["rendering"]["convergence"]
    assert convergence["noise_sigma_reference"] == [0.02, 0.02]
    assert isinstance(convergence["converged"], bool)
    noisy = resample_mock(mock, tmp_path / "quadrature_noise", seed=5, noise_sigma=0.02)
    assert noisy.metadata["rendering"] == mock.metadata["rendering"]
    assert noisy.metadata["truth_npz_sha256"] == mock.metadata["truth_npz_sha256"]


def test_legacy_loader_accepts_original_manifest_without_new_metadata(tmp_path, grism_cal):
    import json

    mock = make_mock(tmp_path / "legacy")
    record = dict(mock.metadata)
    for name in ("noise", "rendering", "generation_settings", "generation_provenance", "renderer"):
        record.pop(name)
    (mock.directory / "truth.json").write_text(json.dumps(record))
    reopened = load_mock(mock.directory)
    assert reopened.truth == mock.truth
    resampled = resample_mock(reopened, tmp_path / "resampled", seed=3)
    assert resampled.metadata["noise_sigma"] == 0.02


def test_cached_convergence_is_rechecked_for_lower_or_unequal_noise():
    from copy import deepcopy

    from dingo.simulation import _reassess_rendering_noise

    rendering = dict(
        psf={"sigma_pixels": 0.0},
        intrinsic_dispersion_kms=0.0,
        convergence=dict(
            converged=True,
            spatial_converged=True,
            detector_converged=True,
            spectral_converged=True,
            noise_sigma_reference=[0.02, 0.02],
            tolerance=0.01,
            history=[dict(axis="spatial", delta_noise_squared=0.005)],
        ),
    )
    original = deepcopy(rendering)
    assert _reassess_rendering_noise(rendering, np.array([0.02, 0.02])) == rendering
    for noise in ([0.01, 0.01], [0.02, 0.01], [0.0, 0.0]):
        reevaluated = _reassess_rendering_noise(rendering, np.array(noise))
        assert not reevaluated["convergence"]["converged"]
        assert reevaluated["convergence"]["noise_sigma_reference"] == [0.02, 0.02]
        restored = _reassess_rendering_noise(reevaluated, np.array([0.02, 0.02]))
        assert restored["convergence"]["converged"]
    # A smaller change can still pass, but only after explicitly rechecking.
    accepted = _reassess_rendering_noise(rendering, np.array([0.018, 0.018]))
    assert accepted["convergence"]["converged"]
    assert accepted["convergence"]["noise_reassessment"]["maximum_variance_ratio"] > 1
    assert rendering == original
