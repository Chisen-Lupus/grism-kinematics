"""Preparation and saved morphology contracts; no PySersic fits are launched."""

import io
import json
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from dingo.imaging import pysersic as pw


@pytest.fixture
def imaging_inputs(tmp_path, monkeypatch):
    config = tmp_path / "config_kinematics.yaml"
    config.write_text(yaml.safe_dump(dict(summary=dict(name="ID9000002", ra=120.0, dec=-30.0, z=1.1))))
    calls = []
    monkeypatch.setattr(
        pw, "ensure_source_config", lambda sid, **kwargs: calls.append((sid, kwargs)) or config
    )
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [11.0, 11.0]
    wcs.wcs.cdelt = [-0.03 / 3600, 0.03 / 3600]
    wcs.wcs.crval = [120.0, -30.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    image = np.arange(441.0, dtype=float).reshape(21, 21)
    image[10, 10] = np.nan
    rms = np.ones_like(image)
    rms[9, 10] = 0
    sci, err, psf = (tmp_path / name for name in ("sci.fits", "err.fits", "psf.tar.gz"))
    fits.writeto(sci, image, wcs.to_header())
    # Deliberately unrelated ERR WCS: alignment must use SCI pixel slices.
    wrong = wcs.deepcopy()
    wrong.wcs.crpix = [10000.0, 10000.0]
    fits.writeto(err, rms, wrong.to_header())
    stream = io.BytesIO()
    fits.PrimaryHDU(np.ones((15, 15))).writeto(stream)
    with tarfile.open(psf, "w:gz") as archive:
        info = tarfile.TarInfo(pw.DEFAULT_PSF_MEMBER)
        info.size = len(stream.getvalue())
        archive.addfile(info, io.BytesIO(stream.getvalue()))
    return (
        dict(
            source_id=9000002,
            data_dir=tmp_path,
            science_path=sci,
            error_path=err,
            psf_path=psf,
            cutout_size=9,
        ),
        config,
        calls,
    )


def fake_result():
    values = dict(
        xc=[4.0, 4.0, 4.0],
        yc=[4.0, 4.0, 4.0],
        r_eff=[3.0, 4.0, 5.0],
        n=[1.0, 1.2, 1.4],
        ellip=[0.25, 0.3, 0.35],
        theta=[0.2, 0.3, 0.4],
        flux=[10.0, 11.0, 12.0],
    )
    return SimpleNamespace(
        idata=SimpleNamespace(
            posterior={k: SimpleNamespace(values=np.asarray(v)[None, :]) for k, v in values.items()}
        )
    )


def test_prepare_uses_science_slices_and_masks_bad_pixels(imaging_inputs):
    options, config, calls = imaging_inputs
    before = config.read_bytes()
    prepared = pw.prepare_source(**options)
    assert calls[0][0] == 9000002 and calls[0][1]["data_dir"] == options["data_dir"]
    assert prepared["image"].shape == prepared["rms"].shape == (9, 9)
    assert prepared["mask"].sum() == 2
    assert prepared["pixel_scale_arcsec"] == pytest.approx(0.03)
    assert prepared["psf"].shape == (7, 7) and prepared["psf"].sum() == pytest.approx(1.0)
    assert config.read_bytes() == before


def test_prepare_rejects_misaligned_error_mosaic(imaging_inputs):
    options, _, _ = imaging_inputs
    fits.writeto(options["error_path"], np.ones((19, 19)), overwrite=True)
    with pytest.raises(ValueError, match="ERR shape"):
        pw.prepare_source(**options)


def test_saved_morphology_has_correct_units_and_loads_in_runner(imaging_inputs, tmp_path):
    from dingo.data import morphology

    options, config, _ = imaging_inputs
    prepared = pw.prepare_source(**options)
    before = config.read_bytes()
    result = fake_result()
    summary = pw.summarize_result(prepared, result)
    expected_inc = np.degrees(np.arccos(np.sqrt((0.7**2 - 0.2**2) / (1 - 0.2**2))))
    assert summary["inclination"]["median"] == pytest.approx(expected_inc)
    assert summary["r_e_arcsec"]["median"] == pytest.approx(0.12)
    paths = pw.save_result(prepared, result, morph_dir=tmp_path / "morph", output_root=tmp_path / "fits")
    values, reason = morphology(9000002, tmp_path / "morph")
    assert reason is None
    assert values["inclination"] == pytest.approx(expected_inc)
    assert values["r_e_arcsec"] == pytest.approx(0.12) and values["n"] == pytest.approx(1.2)
    assert config.read_bytes() == before
    with np.load(paths["fit"]) as saved:
        assert np.array_equal(saved["r_eff"], [3.0, 4.0, 5.0])
        assert np.array_equal(saved["mask"], prepared["mask"])
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["q0"] == 0.2 and "not a sky PA" in metadata["theta_convention"]


def test_save_preserves_previous_csv_and_does_not_duplicate_backup_for_identical_csv(
    imaging_inputs, tmp_path
):
    options, _, _ = imaging_inputs
    prepared = pw.prepare_source(**options)
    morph = tmp_path / "morph"
    morph.mkdir()
    old = morph / "PaA_9000002.csv"
    old.write_text("old morphology\n")
    result = fake_result()
    paths = pw.save_result(prepared, result, morph_dir=morph, output_root=tmp_path / "fits")
    assert paths["morphology_backup"].read_text() == "old morphology\n"
    again = pw.save_result(prepared, result, morph_dir=morph, output_root=tmp_path / "fits")
    assert again["morphology_backup"] is None and len(list(morph.glob("*.bak"))) == 1


def test_invalid_posterior_never_publishes_success(imaging_inputs, tmp_path):
    options, _, _ = imaging_inputs
    prepared = pw.prepare_source(**options)
    result = fake_result()
    result.idata.posterior["r_eff"].values[:] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pw.save_result(prepared, result, morph_dir=tmp_path / "morph", output_root=tmp_path / "fits")
    assert not (tmp_path / "morph/PaA_9000002.csv").exists()
    result = fake_result()
    result.idata.posterior["ellip"].values[:] = 0.99
    with pytest.raises(ValueError, match="usable inclination"):
        pw.save_result(prepared, result, morph_dir=tmp_path / "morph", output_root=tmp_path / "fits")


@pytest.mark.parametrize("method", ["laplace", "nuts"])
def test_fit_forwards_mask_and_sampler_controls_without_real_inference(imaging_inputs, monkeypatch, method):
    options, _, _ = imaging_inputs
    prepared = pw.prepare_source(**options)
    calls = {}
    result = fake_result()

    def autoprior(**kwargs):
        calls["prior"] = kwargs
        return "prior"

    class FakeFitter:
        def __init__(self, **kwargs):
            calls["fitter"] = kwargs

        def estimate_posterior(self, **kwargs):
            calls["estimate"] = kwargs
            return result

        def sample(self, **kwargs):
            calls["sample"] = kwargs
            return result

    monkeypatch.setitem(
        sys.modules,
        "jax",
        SimpleNamespace(devices=lambda: ["test"], random=SimpleNamespace(PRNGKey=lambda seed: seed)),
    )
    monkeypatch.setitem(sys.modules, "pysersic", SimpleNamespace(FitSingle=FakeFitter))
    monkeypatch.setitem(sys.modules, "pysersic.priors", SimpleNamespace(autoprior=autoprior))
    actual = pw.fit_source(prepared, method=method, seed=13, num_warmup=20, num_samples=30, num_chains=2)
    assert actual is result and calls["prior"]["sky_type"] == "flat"
    assert calls["fitter"]["mask"].sum() == 2
    assert np.isfinite(calls["fitter"]["data"]).all() and (calls["fitter"]["rms"] > 0).all()
    key = "estimate" if method == "laplace" else "sample"
    assert calls[key]["rkey"] == 13
    if method == "nuts":
        assert calls[key]["num_samples"] == 30 and calls[key]["num_chains"] == 2
    else:
        assert calls[key]["num_sample"] == 30
