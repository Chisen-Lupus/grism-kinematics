"""Campaign bookkeeping only: no mock is rendered and nothing is fitted."""

import json

import numpy as np
import pandas as pd
import pytest

from dingo.validation import campaign as mc
from dingo.validation import workflow as mw


def test_design_is_reproducible_and_within_ranges():
    first = mc.design(50, seed=7)
    assert first == mc.design(50, seed=7)
    assert first != mc.design(50, seed=8)
    assert len({e["name"] for e in first}) == 50
    assert len({e["noise_seed"] for e in first}) == 50
    for name, (low, high) in mc.DEFAULT_RANGES.items():
        values = np.array([e["parameters"][name] for e in first])
        assert values.min() >= low - 1e-9 and values.max() <= high + 1e-9
        # A Latin hypercube puts one draw in each tenth of every range.
        bins = np.minimum(((values - low) / (high - low) * 10).astype(int), 9)
        assert set(bins) == set(range(10))
    offsets = np.array([e["inclination_prior_mean"] - e["parameters"]["inclination"] for e in first])
    assert np.all(np.abs(offsets) < 25) and np.std(offsets) > 2  # not centred on the truth


def test_make_campaign_writes_only_the_definition(tmp_path):
    folder = mc.make_campaign(tmp_path / "test_campaign", n=6, seed=3)
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "campaign.json", "parameters.csv"]
    table = pd.read_csv(folder / "parameters.csv")
    assert len(table) == 6 and table["name"].tolist() == [e["name"] for e in mc.design(6, seed=3)]
    assert mc.make_campaign(folder, n=6, seed=3) == folder  # same settings: reused
    with pytest.raises(ValueError, match="different campaign"):
        mc.make_campaign(folder, n=7, seed=3)
    with pytest.raises(ValueError, match="inclination_prior"):
        mc.make_campaign(tmp_path / "other", n=2, fit=dict(mc.DEFAULT_FIT, inclination_mean=60.0))


def test_settings_for_one_mock(tmp_path):
    folder = mc.make_campaign(tmp_path / "c", n=3, seed=1)
    campaign = mc.load_campaign(folder)
    entry = campaign["mocks"][0]
    mock = mc.mock_settings(campaign, entry)
    assert mock["velocity"] == entry["parameters"]["velocity"] and mock["seed"] == entry["noise_seed"]
    assert mock["center"] == (40 + entry["parameters"]["center_dx"], 40 + entry["parameters"]["center_dy"])
    assert mock["renderer"] == "quadrature" and mock["psf_sigma_pixels"] == 1.0
    fit = mc.fit_settings(campaign, entry)
    assert fit["inclination_mean"] == entry["inclination_prior_mean"] and fit["inclination_sigma"] == 5.0
    assert fit["psf_sigma_pixels"] == 1.0 and fit["support_radius"] is None
    assert fit["support_light_fraction"] == 0.99 and fit["subpixel"] == 2
    assert fit["center_bounds"] is None and "center_box" not in campaign  # no box unless asked for


def _fake_mock(directory, image):
    """A mock folder holding only the input files a fit may read, plus a truth it must not."""
    from astropy.io import fits

    source = directory / "inputs" / "ID9000001"
    source.mkdir(parents=True)
    fits.writeto(source / "image.fits", image)
    for name in ("R.fits", "C.fits"):
        fits.writeto(source / name, np.zeros_like(image))
    (source / "config_kinematics.yaml").write_text("summary: {}\n")
    (directory / "truth.json").write_text("forbidden: the centre box must not read the truth")
    return directory


def test_center_box_follows_the_light_centre_of_the_image(tmp_path):
    folder = mc.make_campaign(tmp_path / "c", n=2, seed=1, center_box=2.0)
    campaign = mc.load_campaign(folder)
    assert campaign["center_box"] == 2.0
    assert "centre may move at most 2 px" in (folder / "README.md").read_text()
    assert mc.make_campaign(folder, n=2, seed=1, center_box=2.0) == folder
    with pytest.raises(ValueError, match="different campaign"):
        mc.make_campaign(folder, n=2, seed=1)
    image = np.zeros((81, 81))
    image[45, 37], image[45, 39], image[10, 10] = 3.0, 1.0, -5.0  # negative pixels carry no light
    mock = _fake_mock(tmp_path / "mock", image)
    assert mc._light_center(mock) == (37.5, 45.0)
    fit = mc.fit_settings(campaign, campaign["mocks"][0], mock)
    np.testing.assert_allclose(fit["center_bounds"], [[35.5, 39.5], [43.0, 47.0]])
    with pytest.raises(ValueError, match="rendered mock"):
        mc.fit_settings(campaign, campaign["mocks"][0])
    with pytest.raises(ValueError, match="not both"):
        mc.make_campaign(
            tmp_path / "d",
            n=2,
            center_box=2.0,
            fit=dict(mc.DEFAULT_FIT, center_bounds=[[30.0, 50.0], [30.0, 50.0]]),
        )
    with pytest.raises(ValueError, match="center_box"):
        mc.make_campaign(tmp_path / "e", n=2, center_box=0.0)


def test_run_records_progress_and_survives_a_failed_mock(tmp_path, monkeypatch):
    folder = mc.make_campaign(tmp_path / "c", n=4, seed=2)
    names = [e["name"] for e in mc.load_campaign(folder)["mocks"]]
    calls = []

    def create(root, settings):
        path = root / "mocks" / f"seed{settings['seed']}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def fit(mock, settings):
        calls.append(settings["inclination_mean"])
        # While a mock is being fitted, the summary already lists it as running.
        during = mc.summary(folder, write=False)
        assert "running" in set(during["state"])
        if mock.name.endswith("2"):
            raise RuntimeError("stub failure")
        return mock.parent.parent / "fits" / mock.name

    def compare(mock, fit_directory, ensembles=None):
        rows = [
            ("V(R80) sin(i)", 100.0, 101.0),
            ("Center x", 40.0, 43.0),
            ("Center y", 40.0, 44.0),
            ("R offset x", 0.0, 0.3),
            ("R offset y", 0.0, -0.4),
        ]
        return pd.DataFrame(
            [
                dict(
                    quantity=q,
                    method="Point fit",
                    truth=t,
                    estimate=e,
                    error=e - t,
                    low68=np.nan,
                    high68=np.nan,
                )
                for q, t, e in rows
            ]
        )

    monkeypatch.setattr(mw, "create_experiment", create)
    monkeypatch.setattr(mw, "export_mock", lambda mock, root, label: root / label)
    monkeypatch.setattr(mw, "fit_experiment", fit)
    monkeypatch.setattr(mw, "sample_experiment", lambda fit_directory, settings: [])
    monkeypatch.setattr(mw, "compare_truth", compare)

    frame = mc.run_campaign(folder, stage="fit", parallel=1, only=names[:3])
    assert len(calls) == 3
    states = dict(zip(frame["name"], frame["state"]))
    assert [states[n] for n in names] == ["done", "failed", "done", "not started"]
    assert frame.loc[frame["name"] == names[0], "v80_sini_point"].item() == 101.0
    assert frame.loc[frame["name"] == names[0], "center_error_px"].item() == pytest.approx(5.0)
    assert frame.loc[frame["name"] == names[0], "r_shift_px"].item() == pytest.approx(0.5)
    assert "stub failure" in frame.loc[frame["name"] == names[1], "error"].item()
    saved = json.loads((folder / "status" / f"{names[0]}.json").read_text())
    assert saved["stage_done"] == "fit" and saved["state"] == "done"
    assert (folder / "summary.csv").is_file()
    with pytest.raises(ValueError, match="Unknown mock names"):
        mc.run_campaign(folder, only=["mock_99"])


def test_a_crashed_worker_restarts_the_pool_for_unfinished_mocks_only(tmp_path, monkeypatch, capsys):
    """A segfaulting worker breaks the pool; the run must carry on with the mocks not yet finished."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    folder = mc.make_campaign(tmp_path / "c", n=4, seed=2)
    names = [e["name"] for e in mc.load_campaign(folder)["mocks"]]
    runs, pools = [], []

    class CrashOnceExecutor:
        """In-process stand-in: in the first pool, the second submitted mock 'segfaults'."""

        def __init__(self, *args, **kwargs):
            pools.append(self)
            self.submitted = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, function, *args):
            self.submitted += 1
            future = Future()
            if len(pools) == 1 and self.submitted == 2:
                future.set_exception(BrokenProcessPool("worker died"))
            else:
                future.set_result(function(*args))
            return future

    def run_one(directory, name, stage):
        runs.append(name)
        return dict(name=name, state="done", hours=0.0)

    monkeypatch.setattr(mc, "ProcessPoolExecutor", CrashOnceExecutor)
    monkeypatch.setattr(mc, "run_one", run_one)
    mc.run_campaign(folder, stage="fit", parallel=3)
    assert len(pools) == 2
    # Every mock finished exactly once in the end; none that finished before the crash was redone.
    assert sorted(set(runs)) == sorted(names)
    assert runs.count(names[1]) == 1 and len(runs) == len(names)
    printed = capsys.readouterr().out
    assert "worker process died (restart 1 of 5)" in printed
    assert f"[{len(names)}/{len(names)}]" in printed


def test_center_prior_offsets_the_light_and_centres_the_prior_on_it(tmp_path):
    plain = mc.design(6, seed=4)
    with_prior = mc.design(6, seed=4, center_prior=dict(sigma=0.5, scatter=0.5))
    for a, b in zip(plain, with_prior):  # the other draws are unchanged
        assert {k: v for k, v in b.items() if k != "emission_offset"} == a
    offsets = np.array(
        [e["emission_offset"] for e in mc.design(400, seed=4, center_prior=dict(sigma=0.5, scatter=0.5))]
    )
    assert abs(offsets.std() - 0.5) < 0.05 and abs(offsets.mean()) < 0.06
    folder = mc.make_campaign(
        tmp_path / "c", n=3, seed=1, center_box=4.0, center_prior=dict(sigma=0.5, scatter=0.5)
    )
    campaign = mc.load_campaign(folder)
    entry = campaign["mocks"][0]
    settings = mc.mock_settings(campaign, entry)
    assert settings["emission_center"] == tuple(
        round(c + d, 4) for c, d in zip(settings["center"], entry["emission_offset"])
    )
    image = np.zeros((81, 81))
    image[45, 37], image[45, 39] = 3.0, 1.0
    fit = mc.fit_settings(campaign, entry, _fake_mock(tmp_path / "mock", image))
    assert fit["center_prior_mean"] == [37.5, 45.0] and fit["center_prior_sigma"] == 0.5
    np.testing.assert_allclose(fit["center_bounds"], [[33.5, 41.5], [41.0, 49.0]])
    table = pd.read_csv(folder / "parameters.csv")
    assert {"light_offset_dx", "light_offset_dy"} <= set(table.columns)
    assert "Gaussian prior of width 0.5 px" in (folder / "README.md").read_text()
    with pytest.raises(ValueError, match="center_prior"):
        mc.make_campaign(tmp_path / "d", n=2, center_prior=dict(sigma=0.0, scatter=0.5))
    with pytest.raises(ValueError, match="centre prior with center_prior"):
        mc.make_campaign(
            tmp_path / "e",
            n=2,
            center_prior=dict(sigma=0.5, scatter=0.5),
            fit=dict(mc.DEFAULT_FIT, center_prior_sigma=0.5),
        )
    assert "center_prior" not in mc.load_campaign(mc.make_campaign(tmp_path / "f", n=2))
