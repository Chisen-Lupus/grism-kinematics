"""Control the geometry, objective and reporting conventions in the R+C scan."""

import csv
import json
import numpy as np
import pytest
import torch
import yaml

from dingo.convergence import velocities
from dingo.validation import morphology as trial
from dingo.validation import velocity_scan as scan


def test_matched_design():
    cases = list(scan.design(2))
    assert len({c["case"] for c in cases}) == len(cases) == 180
    assert {c["truth"] for c in cases} == {0, 50, 100, 200}
    assert {c["angle"] for c in cases} == set(scan.ANGLES)
    assert {c["radius"] for c in cases} == {2, 4}
    assert {c["inclination"] for c in cases} == {35, 58, 75}
    for j in range(0, len(cases), 9):
        group = cases[j : j + 9]
        assert len({(c["angle"], c["radius"], c["truth"], c["inclination"]) for c in group}) == 1
        assert {(c["side"], c["seed"]) for c in group} == {
            (k, j) for k in (-1, 0, 1) for j in (None, 31000, 31001)
        }


@pytest.fixture(scope="module")
def disk(tmp_path_factory, grism_cal):
    folder = tmp_path_factory.mktemp("speed")
    case = list(scan.design(1))[4]
    mock = scan._make(folder / "mock", case)
    return trial._source_model(mock.data_dir, mock.source_id, case["radius"])


@pytest.mark.parametrize("speed", [25, 100, 550])
def test_fixed_projected_speed_and_physical_bounds(disk, speed):
    bounds = scan._domain(disk, speed)
    for t in (0.0, 0.36, 1.0):
        for i in (bounds[2][0], 1.0, bounds[2][1]):
            coords = torch.tensor([t, -0.005, i, 15.15, 14.82], dtype=torch.float64)
            point = scan._decode(coords, speed, disk).numpy()
            np.testing.assert_allclose(velocities(point, 2)[0], speed, atol=1.0e-8)
            assert point[0] <= 2000.0 + 1.0e-8 and 0.5 <= point[1] <= 40 + 1.0e-10
            assert 0 <= point[2] < 2 * np.pi and not point[3:5].any()
            recovered = scan._encode(point, speed, disk)
            np.testing.assert_allclose(
                scan._decode(torch.from_numpy(recovered), speed, disk), point, atol=1.0e-7
            )
    with pytest.raises(ValueError, match="feasible"):
        scan._domain(disk, 2500)


def test_warm_and_cold_map_scores_and_gradient_match_original(disk):
    reference = trial._Objective(disk, "free", "RC")
    solver = scan._MapSolve(disk)
    for angle in (0.9, 0.901, 5.8, 0.9):
        params = torch.tensor([0.44, angle, 1.15, 15.19, 14.89], dtype=torch.float64, requires_grad=True)
        point = scan._decode(params, 125, disk)
        value = solver.evaluate(point)
        expected, _, chi2 = reference.evaluate(point)
        torch.testing.assert_close(2 * value, chi2, atol=2.0e-6, rtol=0.0)
        grad = torch.autograd.grad(value, params, retain_graph=True)[0]
        analytic = torch.autograd.grad(expected - disk.prior_penalty(point), params)[0]
        torch.testing.assert_close(grad, analytic, atol=1.0e-5, rtol=1.0e-6)


def test_disconnected_points_are_not_one_interval():
    speeds = (0, 50, 100, 150, 200)
    case = dict(case="test", truth=100, radius=2)
    points = []
    for speed, delta in zip(speeds, (10.0, 2.0, 0.0, 9.0, 1.0)):
        points.append(
            dict(
                profile="likelihood",
                speed=speed,
                theta=[2 * speed / np.sin(1.0), 2, 0, 0, 0, 1.0, 15.0, 15.0],
                chi2=50.0 + delta,
                penalty=4.0,
                score=25.0 + delta / 2,
                success=True,
            )
        )
    result, rows = scan._summarize(case, "likelihood", points, speeds)
    assert result["best_speed"] == 100 and result["groups4"] == 2
    assert result["span4"] == 150 and result["touches_top"]
    assert rows[0]["fit_pa"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        scan._summarize(case, "likelihood", points[:-1], speeds)


def test_short_scan_and_independent_audit(tmp_path, grism_cal, monkeypatch):
    case = list(scan.design(1))[4]
    path = tmp_path / "run"
    monkeypatch.setattr(scan, "design", lambda n, **kwargs: iter([case]))
    grid = (0, 100)
    scan._run(path, 1, 1, speeds=grid)
    path = path.rename(tmp_path / "relocated")
    folder = path / "cases" / case["case"]
    config = yaml.safe_load((folder / "inputs/ID9000001/config_kinematics.yaml").read_text())
    for pupil in "RC":
        assert config["image"][pupil]["path"] == [f"{pupil}.fits", 0]
    raw = (folder / "scan.json").read_bytes()
    scan._run(path, 1, 1, speeds=grid)
    assert (folder / "scan.json").read_bytes() == raw
    with pytest.raises(ValueError, match="Changed design"):
        scan._run(path, 2, 1, speeds=grid)
    scan._report(path, [case], grid)
    assert "__SCAN_DATA__" not in (path / "index.html").read_text()
    assert json.loads((folder / "audit.json").read_text())["max_discrepancy"] < 1.0e-5
    with np.load(folder / "maps.npz") as maps:
        assert maps["emission"].shape == (4, 31, 31) and maps["emission"].min() >= 0
        np.testing.assert_array_equal(maps["speed"], [0, 100, 0, 100])
    with (path / "profiles.csv").open() as f:
        a, b, c, d = csv.DictReader(f)
    assert float(a["chi2"]) == pytest.approx(float(c["chi2"]))
    assert float(b["chi2"]) <= float(d["chi2"]) + 2.0e-5
    assert float(d["score"]) <= float(b["score"]) + float(b["penalty"]) + 1.0e-5
    assert float(b["score"]) == pytest.approx(float(b["chi2"]) / 2)
    assert float(d["score"]) == pytest.approx(float(d["chi2"]) / 2 + float(d["penalty"]))
    assert float(a["delta"]) > 0 and float(c["delta"]) > 0


def test_run_never_replaces_unrelated_data(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("original")
    with pytest.raises(SystemExit):
        scan.main(["--output", str(tmp_path)])
    assert path.read_text() == "original"


def test_imaging_axis_is_optional_and_profiled_even_at_zero(tmp_path, grism_cal):
    c = next(
        c
        for c in scan.design(1, map_spacing=2, pa_sigma=10, pa_offset=10)
        if c["angle"] == 215 and not c["seed"]
    )
    assert c["pa_mean"] == 45 and c["pa_sigma"] == 10
    assert next(scan.design(1))["pa_mean"] is None
    assert next(scan.design(1, pa_sigma=15))["pa_mean"] == 5
    mock = scan._make(tmp_path / "test", c)
    model = scan._model(mock, c)
    assert model.map_spacing == 2
    points = scan._scan(model, (0, 100))
    zero = next(p for p in points if p["profile"] == "penalized" and p["speed"] == 0)
    assert zero["theta"][2] == pytest.approx(np.pi / 4)
    assert zero["penalty"] == pytest.approx(-model.log_prior(zero["theta"]))
    no_pa = scan._model(mock, dict(c, pa_mean=None, pa_sigma=None))
    assert zero["penalty"] == pytest.approx(-no_pa.log_prior(zero["theta"]))
    assert next(p for p in points if p["profile"] == "likelihood" and p["speed"] == 0)[
        "score"
    ] == pytest.approx(zero["chi2"] / 2)


def test_scan_geometry_flags_and_resume(tmp_path, monkeypatch, grism_cal):
    original = scan.design

    def only_one(n, **kwargs):
        return iter([next(original(n, **kwargs))])

    monkeypatch.setattr(scan, "design", only_one)
    monkeypatch.setattr(scan, "SPEEDS", (0, 100))
    root = tmp_path / "scan"
    cmd = ["--output", str(root), "--workers", "1"]
    scan.main([*cmd, "--map-spacing", "1.75", "--pa-sigma", "20"])
    case = json.loads((root / "design.json").read_text())["cases"][0]
    assert (case["map_spacing"], case["pa_sigma"], case["pa_mean"]) == (1.75, 20, 5)
    assert "geometryInfo" in (root / "index.html").read_text()
    scan.main([*cmd, "--report-only"])
    with pytest.raises(ValueError, match="Changed design"):
        scan.main([*cmd, "--map-spacing", "2", "--pa-sigma", "20"])
    with pytest.raises(ValueError, match="Changed design"):
        scan.main([*cmd, "--map-spacing", "1.75", "--pa-sigma", "25"])
    for extra in (
        ["--pa-offset", "10"],
        ["--pa-sigma", "nan"],
        ["--map-spacing", "0.5"],
        ["--report-only", "--map-spacing", "2"],
    ):
        with pytest.raises(SystemExit):
            scan.main(cmd + extra)


def test_audit_changes_start_after_repeated_line_search_failure(tmp_path, grism_cal, monkeypatch):
    case = list(scan.design(1))[4]
    (tmp_path / "cases").mkdir()
    scan._case(case, output=tmp_path, speeds=(0, 100))
    folder = tmp_path / "cases" / case["case"]
    path = folder / "scan.json"
    record = json.loads(path.read_text())
    point = next(p for p in record["points"] if p["speed"] == 100 and p["profile"] == "penalized")
    point["success"] = False
    path.write_text(json.dumps(record))

    original = scan._optimize
    starts = []

    def repeat_failure(solver, speed, profile, start):
        if profile == "penalized" and speed == 100:
            starts.append(start[2])
            result = {k: v for k, v in point.items() if k not in ("speed", "profile")}
            # Emulate the same line search failing until the starting angle changes.
            return dict(result, success=start[2] != point["theta"][2])
        return original(solver, speed, profile, start)

    monkeypatch.setattr(scan, "_optimize", repeat_failure)
    audit = scan._audit(folder)
    assert starts == pytest.approx([point["theta"][2], point["theta"][2] + 1e-5], abs=1e-10)
    assert all(r["success"] for r in audit["updates"])
