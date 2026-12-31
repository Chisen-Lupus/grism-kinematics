"""Real-source runner: input masking, direct-image cleaning, priors, settings and layout (nothing is fitted)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from dingo import convergence, optimization, plotting
from dingo import data as rs
from dingo.simulation import make_mock

VALIDATED = dict(
    source="test",
    fit=dict(
        noise_sigma=None,
        use_inclination_prior=True,
        starts=None,
        center_bounds=None,
        max_evaluations=400,
        psf_sigma_pixels=1.0,
        support_radius=None,
        support_light_fraction=0.99,
        subpixel=2,
        r_offset_limit=3.0,
        fast_nnls=True,
        map_spacing=1.5,
        velocity_prior="flat-v50-log-rt",
    ),
    mcmc=dict(enabled=True, walkers=32, warmup=500, draws=1500, workers=8, ensembles=1),
    center_box=4.0,
    center_prior=dict(sigma=0.5, scatter=0.5),
    inclination_sigma=5.0,
)


def write_morph(folder, source_id, inclination=58.9, status="ok", r_e=0.189, n=1.0):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"PaA_{source_id}.csv").write_text(
        "line,ID,status,morph_band,PA_morph,inclination,r_e_fit,n_fit\n"
        f"PaA,{source_id},{status},F150W,22.4,{inclination},{r_e},{n}\n"
    )


@pytest.fixture
def real_source(tmp_path, grism_cal):
    """A source folder laid out like data/ID<n>/ (from a small mock), plus its morphology file."""
    mock = make_mock(
        tmp_path / "simulation", size=21, center=(10.3, 10.7), effective_radius=3.0, noise_sigma=0.02
    )
    data = tmp_path / "data"
    shutil.copytree(Path(mock.data_dir) / f"ID{mock.source_id}", data / f"ID{mock.source_id}")
    write_morph(tmp_path / "morph", mock.source_id)
    return dict(source_id=mock.source_id, data=data, morph=tmp_path / "morph", run=tmp_path / "run")


def test_edited_and_fill_pixels():
    original = np.arange(36.0).reshape(6, 6)
    cleaned = original.copy()
    cleaned[1:3, 2:4] = -1.0
    assert np.array_equal(rs.edited_pixels(cleaned, original), cleaned != original)
    image = np.random.default_rng(1).normal(size=(10, 10))
    image[:3] = 0.25  # 30 identical values: a ds9 fill
    mask = rs.fill_pixels(image)
    assert mask[:3].all() and not mask[3:].any()


def test_masked_input_masks_hand_edits_using_the_original_or_the_fill(tmp_path):
    rng = np.random.default_rng(2)
    original = rng.normal(size=(30, 30))
    cleaned = original.copy()
    cleaned[5:15, 5:15] = -0.0003  # a contaminant replaced in ds9
    fits.writeto(tmp_path / "R.fits", cleaned)
    pixels, info = rs.masked_input(tmp_path, "R", "auto")  # cleaned only: the repeated fill is masked
    assert np.isnan(pixels[5:15, 5:15]).all() and info["masked_pixels"] == 100
    assert np.array_equal(pixels[20:], cleaned[20:])
    fits.writeto(tmp_path / "R_original.fits", original)
    pixels, info = rs.masked_input(tmp_path, "R", "auto")  # original present: original pixels, edits masked
    assert info["version"] == "original, ds9 edits masked" and info["masked_pixels"] == 100
    assert np.isnan(pixels[5:15, 5:15]).all() and np.array_equal(pixels[20:], original[20:])
    pixels, info = rs.masked_input(tmp_path, "R", "original")
    assert np.array_equal(pixels, original) and info["masked_pixels"] == 0
    pixels, _ = rs.masked_input(tmp_path, "R", "current")
    assert np.isnan(pixels[5:15, 5:15]).all()


def test_morphology_lookup(tmp_path):
    write_morph(tmp_path, 797, inclination=58.9, r_e=0.463, n=0.889)
    values, reason = rs.morphology(797, tmp_path)
    assert (
        reason is None
        and values["inclination"] == 58.9
        and values["r_e_arcsec"] == 0.463
        and values["n"] == 0.889
    )
    assert rs.morphology(6084, tmp_path)[0] is None
    write_morph(tmp_path, 1, status="failed")
    assert "status 'failed'" in rs.morphology(1, tmp_path)[1]


def test_footprint_holds_99_percent_of_an_exponential_disk_like_the_mocks():
    # 99% of an exponential disk's light lies within 3.956 R_e; +1 px as the mocks' footprint.
    assert rs.footprint_radius(5.0, (81, 81)) == pytest.approx(5.0 * 3.956 + 1.0, rel=1e-3)
    assert rs.footprint_radius(20.0, (81, 81)) == 39.0  # capped just inside the cutout


def test_prepare_writes_the_inputs_and_the_validated_settings(real_source):
    record = rs._stage_source(
        real_source["run"],
        real_source["source_id"],
        data_dir=real_source["data"],
        morph_dir=real_source["morph"],
        validated=VALIDATED,
        inputs="auto",
    )
    assert record["ready"], record.get("skip_reason")
    folder = real_source["run"] / "sources" / str(real_source["source_id"])
    inputs = folder / "inputs" / f"ID{real_source['source_id']}"
    assert {p.name for p in inputs.iterdir()} == {"R.fits", "C.fits", "image.fits", "config_kinematics.yaml"}
    settings = record["fit_settings"]
    for key, value in VALIDATED["fit"].items():
        if key not in ("center_bounds", "support_light_fraction", "support_radius"):
            assert settings[key] == value, key
    assert settings["noise_sigma"] is None  # estimated from each grism image
    assert settings["inclination_mean"] == 58.9 and settings["inclination_sigma"] == 5.0
    # Geometry from the pysersic fit, in grism pixels; image.fits is display only.
    assert settings["prior_radius"] == pytest.approx(0.189 / 0.063)
    assert settings["support_light_fraction"] is None
    assert settings["support_radius"] == pytest.approx(rs.footprint_radius(3.0, (21, 21)))
    # The centre prior sits on the cutout centre, inside the hard box.
    assert settings["center_prior_mean"] == [10.0, 10.0] and settings["center_prior_sigma"] == 0.5
    for low, high in settings["center_bounds"]:
        assert low <= 10.0 <= high and high - low <= 8.0
    # data/ is untouched; inputs are copies.
    assert (real_source["data"] / f"ID{real_source['source_id']}" / "R.fits").is_file()


def test_prepare_skips_with_a_reason(real_source):
    data = real_source["data"] / f"ID{real_source['source_id']}"
    (real_source["morph"] / f"PaA_{real_source['source_id']}.csv").unlink()
    record = rs._stage_source(
        real_source["run"],
        real_source["source_id"],
        data_dir=real_source["data"],
        morph_dir=real_source["morph"],
        validated=VALIDATED,
        inputs="auto",
    )
    assert not record["ready"] and "no morphology fit" in record["skip_reason"]
    write_morph(real_source["morph"], real_source["source_id"])
    r = fits.getdata(data / "R.fits")
    filled = np.full_like(r, -0.0003)
    filled[:2, :2] = r[:2, :2]  # almost everything replaced by a ds9 fill
    fits.writeto(data / "R.fits", filled, overwrite=True)
    record = rs._stage_source(
        real_source["run"],
        real_source["source_id"],
        data_dir=real_source["data"],
        morph_dir=real_source["morph"],
        validated=VALIDATED,
        inputs="auto",
    )
    assert not record["ready"] and "too few usable R pixels" in record["skip_reason"]


def test_velocity_summary_and_the_not_measured_flag():
    rng = np.random.default_rng(4)
    n = 20000
    samples = np.zeros((n, 8))
    samples[:, 0] = rng.normal(300.0, 10.0, n)
    samples[:, 1] = 2.0
    samples[:, 5] = np.deg2rad(60.0)
    row = convergence.velocity_summary(samples, radius=4.0)
    expected = 2 / np.pi * 300.0 * np.arctan(2.0) * np.sin(np.deg2rad(60.0))
    assert row["v50_sini_median"] == pytest.approx(expected, rel=0.01)
    assert row["v50_median"] == pytest.approx(expected / np.sin(np.deg2rad(60.0)), rel=0.01)
    assert row["v13_median"] > row["v50_median"] and not row["not_measured"]
    samples[:, 0] = np.abs(rng.normal(30.0, 30.0, n))  # very uncertain: flagged
    assert convergence.velocity_summary(samples, radius=4.0)["not_measured"]


def test_residual_maps_page_from_a_saved_point_fit(real_source, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    prepared = rs._stage_source(
        real_source["run"],
        real_source["source_id"],
        data_dir=real_source["data"],
        morph_dir=real_source["morph"],
        validated=VALIDATED,
        inputs="auto",
    )
    inputs = real_source["run"] / "sources" / str(real_source["source_id"]) / "inputs"
    shape = fits.getdata(inputs / f"ID{real_source['source_id']}" / "R.fits").shape
    fit = real_source["run"] / "fits" / "fake"
    (fit / "start_0").mkdir(parents=True)
    np.savez(
        fit / "start_0" / "fit.npz",
        theta=np.array([200.0, 3.0, 1.0, 0.0, 0.0, 1.0, 10.0, 10.0]),
        emission=np.ones(shape),
        predicted_R=np.zeros(shape),
        predicted_C=np.zeros(shape),
    )
    settings = dict(prepared["fit_settings"], data_dir=str(inputs), source_id=real_source["source_id"])
    (fit / "profile_recovery.json").write_text(
        json.dumps(
            dict(
                selected_start=0,
                identity=dict(settings=settings),
                model_configuration=dict(noise_sigma=dict(R=0.02, C=0.03)),
            )
        )
    )
    status = dict(name=f"ID{real_source['source_id']}", fit=str(fit), stage_done="fit")
    (real_source["run"] / "status").mkdir(exist_ok=True)
    (real_source["run"] / "status" / f"ID{real_source['source_id']}.json").write_text(json.dumps(status))
    figure = plotting.fit_page(status)
    titles = [ax.get_title() for ax in figure.axes]
    assert any(t.startswith("R observed") for t in titles) and any(
        t.startswith("C (observed - model)") for t in titles
    )
    assert "fitted brightness map" in titles


def test_search_starts_cover_every_45_degrees_with_two_curves():
    starts = optimization.search_starts([40.0, 40.0], 58.9)
    assert len(starts) == 16
    assert sorted({s["start_pa"] for s in starts}) == [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    assert {(s["start_velocity"], s["start_turnover"]) for s in starts} == set(optimization.SEARCH_CURVES)
    assert all(s["start_center"] == [40.0, 40.0] and s["start_inclination"] == 58.9 for s in starts)


def test_map_light_centre():
    emission = np.zeros((21, 21))
    emission[11:14, 7:10] = 1.0
    emission[0, 0] = -5.0  # negative values are ignored
    assert optimization.map_light_centre(emission) == pytest.approx([8.0, 12.0])


def fake_search_fit(folder, scores, thetas, emission):
    folder.mkdir(parents=True)
    attempts = []
    for index, (score, theta) in enumerate(zip(scores, thetas)):
        (folder / f"start_{index}").mkdir()
        np.savez(folder / f"start_{index}" / "fit.npz", theta=np.asarray(theta), emission=emission)
        attempts.append(dict(index=index, profile_score=score, inner_success=bool(np.isfinite(score))))
    (folder / "profile_recovery.json").write_text(json.dumps(dict(attempts=attempts)))


def test_final_starts_use_the_best_distinct_search_solutions(tmp_path):
    base = [300.0, 3.0, 1.0, 2.9, -2.9, 1.0, 40.0, 40.0]
    thetas = [base, list(base), [310.0] + base[1:], [600.0] + base[1:], [900.0] + base[1:], [50.0] + base[1:]]
    fake_search_fit(tmp_path / "search", [5.0, 5.01, 6.0, 7.0, 8.0, np.nan], thetas, np.ones((5, 5)))
    best = optimization.best_search_fits(tmp_path / "search", 3)
    assert [score for score, _ in best] == [5.0, 7.0, 8.0]  # the duplicate and the near-duplicate count once


def test_pa_is_opt_in_and_requires_the_correct_frame(tmp_path):
    write_morph(tmp_path, 797)
    morph, reason = rs.morphology(797, tmp_path)
    assert reason is None
    assert "pa_mean" not in rs.fit_settings_for(morph, VALIDATED, (21, 21))
    cfg = dict(VALIDATED, fit=dict(VALIDATED["fit"], pa_sigma=12))
    with pytest.raises(ValueError, match="pa_cutout_deg"):
        rs.fit_settings_for(morph, cfg, (21, 21))
    path = tmp_path / "PaA_797.csv"
    a, b = path.read_text().splitlines()
    path.write_text(f"{a},pa_cutout_deg\n{b},-5\n")
    morph, reason = rs.morphology(797, tmp_path)
    assert reason is None
    settings = rs.fit_settings_for(morph, cfg, (21, 21))
    assert settings["pa_mean"] == 175 and settings["pa_sigma"] == 12
    assert rs.fit_settings_for(morph, dict(cfg, fit=dict(cfg["fit"], pa_mean=35)), (21, 21))["pa_mean"] == 35
