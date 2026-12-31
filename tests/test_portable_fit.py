"""Numerical and restart tests for the CPU/CUDA v6 runner."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import emcee
import numpy as np
import pytest
import torch
import yaml

from dingo import data, gpu, optimization, workflow
from dingo.cli import main
from dingo.config import load_config
from dingo.convergence import assess
from dingo.gpu import SOLVER
from dingo.likelihood import _design_matrix
from dingo.model import SourceModel
from dingo.sampling import CircularMove, _evaluate_profile, distinct, mode_proposal
from dingo.simulation import make_mock


def candidate(v, pa, score=0.0):
    return dict(theta=np.array([v, 3.0, np.deg2rad(pa), 0.0, 0.0, 1.0, 10.0, 10.0]), profile_score=score)


def test_angle_duplicates_and_score_cut():
    result = distinct(
        [candidate(100, 359, 2), candidate(100, 1, 1), candidate(200, 50, 6), candidate(220, 90, 6.1)],
        window=5,
    )
    assert [item["profile_score"] for item in result] == [1.0, 6.0]


def test_periodic_stretch_and_mode_jump_preserve_known_distribution():
    # Two equal circular Gaussians straddling the PA seam, in separate velocity modes.
    choices = [candidate(100, 359), candidate(200, 1)]
    centers = np.array([c["theta"][[0, 2]] for c in choices])
    rng = np.random.default_rng(470)
    start = np.tile(choices[0]["theta"], (32, 1)) + rng.normal(0, 0.01, (32, 8))
    start[:, 2] %= 2 * np.pi

    def score(points):
        angle = points[:, 2:3]
        delta = (angle - centers[:, 1] + np.pi) % (2 * np.pi) - np.pi
        logp = -0.5 * (((points[:, :1] - centers[:, 0]) / 3.0) ** 2 + (delta / 0.06) ** 2)
        rest = np.delete(points - choices[0]["theta"], [0, 2], axis=1)
        result = np.logaddexp.reduce(logp, axis=1) - 0.5 * np.sum((rest / 0.05) ** 2, axis=1)
        return np.where((angle[:, 0] >= 0) & (angle[:, 0] < 2 * np.pi), result, -np.inf)

    moves = [
        (CircularMove(emcee.moves.StretchMove()), 0.6),
        (CircularMove(emcee.moves.DEMove()), 0.2),
        (emcee.moves.MHMove(mode_proposal(choices)), 0.2),
    ]
    sampler = emcee.EnsembleSampler(32, 8, score, moves=moves, vectorize=True)
    sampler.random_state = np.random.RandomState(127).get_state()
    sampler.run_mcmc(start, 1200)
    samples = sampler.get_chain(discard=400, flat=True)
    assert np.mean(samples[:, 0] > 150) == pytest.approx(0.5, abs=0.04)
    assert np.all((samples[:, 2] >= 0.0) & (samples[:, 2] < 2 * np.pi))
    assert np.mean(samples[:, 2] < np.pi) == pytest.approx(0.5, abs=0.08)
    assert np.std(np.sin(samples[:, 2])) == pytest.approx(0.062, abs=0.009)


def test_two_ensembles_must_mix_before_combining():
    model = SimpleNamespace(prior_radius=3.0, parameter_scales=np.ones(8))
    choices = [candidate(100, 359), candidate(200, 1)]
    rng = np.random.default_rng(782)
    chains = [item["theta"] + rng.normal(0, 0.002, (512, 16, 8)) for item in choices]
    scores = [rng.normal(size=c.shape[:2]) for c in chains]
    result = assess(chains, scores, choices, model, ["velocity.R_v"])
    assert result["extend"] and "multimodal" in result["flags"]
    assert "boundary_warning" in result["flags"]
    assert result["summary"] == {}
    assert result["alternatives"][0]["visits"] == [8192, 0]
    assert result["alternatives"][1]["visits"] == [0, 8192]
    for c in chains:
        c[..., 0] = rng.normal(120, 1, c.shape[:2])
        c[..., 2] = rng.normal(0, 0.04, c.shape[:2]) % (2 * np.pi)
    # Equal empirical distributions in independently shuffled time order
    # give a deterministic passing case for the agreement checks.
    chains[1] = rng.permutation(chains[0])
    scores[1] = rng.permutation(scores[0])
    result = assess(chains, scores, choices[:1], model, [])
    assert result["classification"] == "converged"
    assert result["summary"]["v50_sini_median"] > 0
    chains[0][:, 0] = chains[0][0, 0]
    assert assess(chains, scores, choices[:1], model, [])["extend"]


@pytest.fixture
def source(tmp_path, grism_cal, monkeypatch):
    monkeypatch.setenv("GRISM_CAL_DIR", str(grism_cal))
    return make_mock(tmp_path / "sim", size=21, center=(10.3, 10.7), effective_radius=3.0, noise_sigma=0.02)


def _model(source, device, response="gaussian", **kwargs):
    return SourceModel(
        source.source_id,
        data_dir=source.data_dir,
        center=(10.0, 10.0),
        free_center=True,
        center_bounds=((5.0, 15.0), (5.0, 15.0)),
        inclination_mean=60.0,
        inclination_sigma=5.0,
        noise_sigma=(0.02, 0.03),
        psf_sigma_pixels=0.0 if response == "empirical" else 1.0,
        instrumental_response=response,
        subpixel=2,
        support_radius=4.0,
        map_spacing=1.5,
        velocity_prior="flat-v50-log-rt",
        prior_radius=3.0,
        center_prior_mean=(10.0, 10.0),
        center_prior_sigma=0.5,
        dtype=torch.float64,
        device=device,
        **kwargs,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("response", ["gaussian", "integrated", "empirical"])
def test_weighted_operator_and_certified_scores(source, device, response, response_calibration):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ref, model = _model(source, "cpu", response), _model(source, device, response)
    points = np.stack([candidate(123, 359)["theta"], candidate(254, 10)["theta"]])
    for m in (ref, model):
        m.valid_by_pupil["C"][10, 9:11] = False
    profile = gpu.BatchedProfile(model, ref, SOLVER)
    op = profile.projection.operator(model._tensor(points))
    rng = np.random.default_rng(3)
    x = rng.uniform(size=(2, op.fixed.nodes))
    y = rng.normal(size=(2, 2 * op.fixed.pixels))
    images = op.forward(model._tensor(x)).cpu().numpy()
    adjoint = op.adjoint(model._tensor(y)).cpu().numpy()
    for i, point in enumerate(points):
        matrix = _design_matrix(ref, point).multiply(op.fixed.weight.cpu().numpy()[:, None])
        np.testing.assert_allclose(images[i], matrix @ x[i], atol=1e-9)
        np.testing.assert_allclose(adjoint[i], matrix.T @ y[i], atol=1e-9)
    expected = [_evaluate_profile(ref, point, SOLVER) for point in points]
    np.testing.assert_allclose(profile(points), expected, atol=2e-6, rtol=0)
    assert profile.fallbacks == 0


def test_uncertified_scores_use_cpu_and_invalid_prior_is_excluded(source, monkeypatch):
    model = _model(source, "cpu")
    profile = gpu.BatchedProfile(model, model, SOLVER)
    monkeypatch.setattr(gpu, "solve", lambda *a: (torch.tensor([0.0]), torch.tensor([0.1])))
    points = np.array([candidate(223, 1)["theta"], candidate(-1, 1)["theta"]])
    assert profile(points).tolist() == [_evaluate_profile(model, points[0], SOLVER), -np.inf]
    assert profile.statistics() == dict(attempts=1, cpu_fallbacks=1)


@pytest.mark.parametrize(
    "response,with_pa", [("gaussian", False), ("empirical", False), ("gaussian", True), ("integrated", True)]
)
def test_cli_checkpoint_relocation_and_extension(
    tmp_path, source, monkeypatch, response, with_pa, response_calibration
):
    monkeypatch.setattr(optimization, "FINAL_MAX_EVALUATIONS", 1)
    sid = source.source_id
    morph = tmp_path / f"PaA_{sid}.csv"
    morph.write_text("status,inclination,r_e_fit,n_fit,morph_band\nok,60,0.126,1.0,F150W\n")
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples/dingo.yaml").read_text())
    config.update(
        data=str(source.data_dir),
        morphology=".",
        output="first",
        sources=[sid],
        device="cpu",
        workers=1,
        reference=None,
    )
    if response == "empirical":
        config["fit"].pop("psf_sigma_pixels")
    if response != "gaussian":
        config["fit"]["instrumental_response"] = response
    config["fit"]["max_evaluations"] = 1
    config["sampling"].update(walkers=16, warmup=1, draws=[1, 2])
    settings = tmp_path / "local.yaml"
    settings.write_text(yaml.safe_dump(config))
    options = []
    if with_pa:
        table = tmp_path / "angles.csv"
        table.write_text(f"source_id,pa_cutout_deg\n{sid},215\n")
        options = ["--pa-table", str(table), "--pa-sigma", "15", "--map-spacing", "1.25"]
    assert main(["fit", "--config", str(settings), "--all", "--max-steps", "2", *options]) == 0
    if with_pa:
        table.unlink()
        for stage in ("search", "fit"):
            folder = tmp_path / "first" / "sources" / str(sid) / stage
            record = json.loads((folder / "profile_recovery.json").read_text())
            identity = record["identity"]["settings"]
            assert [identity[k] for k in ("map_spacing", "pa_mean", "pa_sigma")] == [1.25, 35, 15]
            _, model, _ = workflow.sampling._load_recovery(folder)
            assert (model.map_spacing, model.pa_mean, model.pa_sigma) == (1.25, 35, 15)
            if response == "integrated":
                assert identity["instrumental_response"] == model.response.info["kind"] == response
                assert model.psf_operator is None
    moved = tmp_path / "moved"
    shutil.copytree(tmp_path / "first", moved)
    assert str(tmp_path) not in (moved / "run.yaml").read_text()
    if with_pa:
        original = (moved / "run.yaml").read_bytes()
        for option in ("--map-spacing", "--pa-mean", "--pa-sigma"):
            with pytest.raises(SystemExit):
                main(["fit", "--config", str(moved / "run.yaml"), "--all", option, "2"])
            assert (moved / "run.yaml").read_bytes() == original
    assert main(["fit", "--config", str(moved / "run.yaml"), "--all", "--no-plots"]) == 0
    folder = moved / "sources" / str(sid)
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "finished" and status["completed_draws"] == [2, 2]
    assert status["extend"] and not status["summary"]
    for index in range(2):
        name = f"ensemble_{index}"
        assert str(tmp_path) not in (folder / name / "profile_sampling.json").read_text()
        with np.load(folder / name / "samples.npz") as after:
            with np.load(tmp_path / "first" / "sources" / str(sid) / name / "samples.npz") as before:
                np.testing.assert_array_equal(before["chain"], after["chain"][:1])
    if response == "empirical":
        lsf = moved / "calibration/response/LSF_param.dat"
        old = lsf.read_text()
        lsf.write_text(old + "\n")
        with pytest.raises(ValueError, match="Staged input changed"):
            data.prepare(load_config(moved / "run.yaml"), sid)
        lsf.write_text(old)
    with (folder / "inputs" / f"ID{sid}" / "R.fits").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="Staged input changed"):
        data.prepare(load_config(moved / "run.yaml"), sid)


def test_cpu_auto_fallback_and_frozen_device(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert workflow._device(tmp_path, dict(device="auto"), None, None, None) == "cpu"
    path = tmp_path / "ensemble_0"
    path.mkdir()
    (path / "profile_sampling.json").write_text('{"identity":{"sampling":{"device":"cpu"}}}')
    with pytest.raises(ValueError, match="mid-chain"):
        workflow._device(tmp_path, dict(device="cuda"), None, None, None)


def test_optimizer_crosses_zero_with_the_correct_gradient(monkeypatch):
    from dingo import likelihood as flexible

    target = np.deg2rad(359.0)
    model = SimpleNamespace(
        param_names=("velocity.V_rot", "velocity.R_v", "velocity.theta_v", "image.R.dx", "image.R.dy"),
        data={p: torch.ones((2, 2)) for p in "RC"},
        sigma=1.0,
        dtype=torch.float64,
        device="cpu",
        validate_inputs=lambda: None,
        log_prior=lambda point: 0.0,
        chi2=lambda theta, **kw: 2 * (1.0 - torch.cos(theta[2] - target)),
    )

    def profile(model, theta, **kwargs):
        assert 0.0 <= theta[2] < 2 * np.pi
        return dict(
            success=True,
            chi2=2 * (1.0 - np.cos(theta[2] - target)),
            emission=None,
            prior_penalty=0.0,
            theta=theta,
        )

    monkeypatch.setattr(flexible, "_profile_map", profile)
    result = flexible.fit(model, 100.0, start_pa=1.0, progress=False)
    assert result["theta"][2] == pytest.approx(target, abs=1e-5)
    assert result["gradient_converged"]
    assert "velocity.theta_v" not in result["boundary_parameters"]


def test_automatic_backend_checks_speed_and_accuracy(tmp_path, monkeypatch):
    from dingo import gpu as bench

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    model = SimpleNamespace(
        input_records={}, cutouts={}, prior_radius=3.0, log_prior=lambda x: np.zeros(len(x))
    )
    monkeypatch.setattr(bench.sampling, "_load_model", lambda *a, **kw: model)
    monkeypatch.setattr(bench.sampling, "_evaluate_profile", lambda *a: 1.0)
    monkeypatch.setattr(bench.sampling, "_initial_positions", lambda *a: np.zeros((32, 8)))

    class FakeGPU:
        attempts = fallbacks = 0

        def __call__(self, points):
            self.attempts += len(points)
            return np.ones(len(points))

        def statistics(self):
            return {}

    gpu = FakeGPU()
    monkeypatch.setattr(bench, "BatchedProfile", lambda *a: gpu)
    points = np.zeros((48, 8))
    for speed, error, efficiency, expected in [
        (1.1, 0, 2, "cpu"),
        (2, 3e-6, 2, "cpu"),
        (2, 0, 0.5, "cpu"),
        (1.21, 1e-7, 1.1, "cuda"),
    ]:

        def timed(fn, batch):
            if fn is gpu:
                return fn(batch) + error, speed
            return np.asarray(fn(batch)), 1.0

        def pilot(fn, *args):
            return dict(median=10.0, mc_error=1.0, ess_per_second=efficiency if fn is gpu else 1.0)

        monkeypatch.setattr(bench, "_timed", timed)
        monkeypatch.setattr(bench, "_pilot", pilot)
        result = bench.benchmark(model, {}, [], 1, points=points)
        assert result["device"] == expected


@pytest.fixture
def response_calibration(tmp_path, grism_cal, monkeypatch):
    from astropy.io import fits
    from dingo import grism

    root = tmp_path / "cal"
    for family in ("dx_wave_dispersion_model", "dy_dx_tracing_model"):
        shutil.copytree(Path(grism_cal) / family, root / family)
    monkeypatch.setenv("GRISM_CAL_DIR", str(root))
    lsf, epsf = grism.response_paths()
    lsf.parent.mkdir()
    lsf.write_text(
        "modpup frac1_k frac1_b fwhm1_nm_k fwhm1_nm_b fwhm2_nm_k fwhm2_nm_b\n"
        "AR 0.5 0.6 2 2.25 5 5.6\nAC 0.4 0.7 1 2.33 4 5.9\n"
        "BR 0.5 0.55 1 2.23 6 5.7\nBC 0.3 0.65 2 2.42 4 5.5\n"
    )
    yy, xx = np.mgrid[-25:26, -25:26]
    psf = np.exp(-0.5 * (xx**2 + yy**2) / 4.2**2)
    fits.writeto(epsf, psf, fits.Header({"FILTER": "F444W", "PIXSCALE": 0.015}))
    return root


@pytest.mark.parametrize("module,wave", [("A", 4.0), ("B", 4.84)])
def test_response_phase_flux_and_wings(response_calibration, module, wave):
    from dingo import grism
    from dingo.model import EmpiricalResponse

    config = {
        "image": {p: {"module": module} for p in "RC"},
        "summary": dict(filter="F444W", lambda_rest=wave, z=0),
    }
    ref = SimpleNamespace(
        _tensor=lambda a: torch.as_tensor(a, dtype=torch.float64), device="cpu", shape=(61, 61)
    )
    response = EmpiricalResponse(ref, config, [1.0, 1.0])
    info = response.info
    assert info["extrapolated"] == (wave > 4.68)
    assert info["cross_sigma_pixels"] == pytest.approx(wave / 4.44)
    phase = np.array([0.0, 0.101, 0.215, 0.5, 0.9999])
    pos = torch.tensor(30.0 + phase, requires_grad=True)
    for axis, p in enumerate("RC"):
        dist = np.arange(61)[None, :] - pos.detach().numpy()[:, None]

        def gaussian(sigma):
            vector = np.exp(-0.5 * (dist / sigma) ** 2)
            return vector / vector.sum(1, keepdims=True)

        row = info[p]
        fraction = row["fraction"]
        if module == "A":
            assert fraction == pytest.approx([0.6, 0.7][axis])
            assert row["fwhm_nm"] == pytest.approx([[2.25, 5.6], [2.33, 5.9]][axis])
        _, _, coeff = grism.load_nircam_wfss_model(p, module, "F444W")
        dw = wave - 3.95
        px = abs(coeff[6] + 2 * coeff[12] * dw + 3 * coeff[15] * dw**2) / 1000.0
        assert row["pixels_per_nm"] == pytest.approx(px, rel=1.0e-8)
        s1, s2 = np.array(row["fwhm_nm"]) * px / np.sqrt(8 * np.log(2))
        expected = fraction * gaussian(s1) + (1 - fraction) * gaussian(s2)
        factors = response.factors((pos, pos), p)
        for i, a in enumerate(factors):
            got = a.detach().numpy()
            np.testing.assert_allclose(got, expected if i == axis else gaussian(wave / 4.44), atol=2e-5)
            np.testing.assert_allclose(got.sum(1), 1, atol=1.0e-12)
            np.testing.assert_allclose(got @ np.arange(61), pos.detach().numpy(), atol=1e-5)
        # Positions off the stamp still contribute the visible part of their wings.
        a, b = response.factors((torch.tensor([-1.2], dtype=torch.float64), pos[:1]), p)
        assert 0 < a.sum() < 0.5
        assert b.sum().item() == pytest.approx(1.0)
    varied = grism.empirical_response(config, (1.1, 0.9))
    assert varied["cross_sigma_pixels"] == pytest.approx(0.9 * info["cross_sigma_pixels"])
    assert varied["C"]["sigma_pixels"] == pytest.approx(1.1 * np.array(info["C"]["sigma_pixels"]))


def test_empirical_gradient_and_integrity(source, response_calibration):
    m = _model(source, "cpu", "empirical")
    point = m._tensor(candidate(135, 32)["theta"]).requires_grad_()
    flux = torch.linspace(0.0, 1.0, 21 * 21, dtype=torch.float64).view(21, 21)

    def value(t):
        return torch.stack(m.predict(t, flux)).square().sum()

    grad = torch.autograd.grad(value(point), point)[0]
    delta = torch.zeros_like(point)
    delta[3] = 1.0e-7
    numerical = (value(point + delta) - value(point - delta)) / (2 * delta[3])
    torch.testing.assert_close(grad[3], numerical, rtol=1.0e-4, atol=1.0e-6)
    with pytest.raises(ValueError, match="psf_sigma_pixels"):
        SourceModel(
            source.source_id,
            data_dir=source.data_dir,
            psf_sigma_pixels=1.0,
            instrumental_response="empirical",
        )
    table = response_calibration / "response/LSF_param.dat"
    table.write_text(table.read_text() + "\n")
    with pytest.raises(ValueError, match="Response calibration"):
        m.validate_inputs()
    table.write_text(table.read_text().replace("BC ", "BX "))
    with pytest.raises(ValueError, match="LSF row"):
        _model(source, "cpu", "empirical")


@pytest.mark.parametrize("emission", ["free", "sersic"])
@pytest.mark.parametrize("grisms", ["R", "C", "RC"])
def test_method_checkpoint_and_scored_pixels(
    tmp_path, source, monkeypatch, emission, grisms, response_calibration
):
    """Exercise both ensembles, including the 6, 8, 13 and 15 dimensional targets."""
    from dingo import sampling

    monkeypatch.setattr(optimization, "SEARCH_PAS", (0,))
    monkeypatch.setattr(optimization, "SEARCH_CURVES", ((180.0, 2.0),))
    monkeypatch.setattr(optimization, "FINAL_MAX_EVALUATIONS", 2)
    sid = source.source_id
    (tmp_path / f"PaA_{sid}.csv").write_text(
        "status,inclination,r_e_fit,n_fit,morph_band\nok,60,0.063,1,F150W\n"
    )
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples/dingo.yaml").read_text())
    config.update(data=str(source.data_dir), morphology=".", output="run", sources=[sid], workers=1)
    config["fit"]["max_evaluations"] = 2
    if emission == "sersic" and grisms == "C":
        config["fit"].pop("psf_sigma_pixels")
        config["fit"]["instrumental_response"] = "empirical"
    ncols = 15 if emission == "sersic" else 8
    ndim = ncols if grisms == "RC" else ncols - 2
    walkers = 2 * ndim
    config["sampling"].update(walkers=walkers, warmup=1, draws=[2])
    settings = tmp_path / "local.yaml"
    settings.write_text(yaml.safe_dump(config))
    run = tmp_path / "run"
    folder = run / "sources" / str(sid)
    command = ["fit", "--config", str(settings), "--all", "--emission", emission, "--grisms", grisms]
    assert main(command + ["--max-steps", "2"]) == 0
    snapshot = run / "run.yaml"
    before = snapshot.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(command + ["--grisms", "C" if grisms == "R" else "R"])
    assert error.value.code == 2 and snapshot.read_bytes() == before
    assert main(["fit", "--config", str(snapshot), "--all", "--no-plots"]) == 0
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "finished" and status["completed_draws"] == [2, 2]
    assert (status["emission"], status["grisms"]) == (emission, grisms)
    assert status["device"] == "cpu" and status["extend"] and not status["summary"]
    record, model, _ = sampling._load_recovery(folder / "fit")
    attempt = record["attempts"][record["selected_start"]]
    with np.load(folder / "fit" / f"start_{record['selected_start']}" / "fit.npz") as point:
        theta, light = point["theta"], point["emission"]
        assert attempt["profile_score"] == pytest.approx(
            0.5 * model.chi2(theta, emission=light).item() - model.log_prior(theta), abs=2.0e-6
        )
        if emission == "sersic":
            assert light.sum() == pytest.approx(theta[-1])
            np.testing.assert_allclose(light, model.sersic_map(theta))
    for i in range(2):
        path = folder / f"ensemble_{i}"
        with np.load(path / "checkpoint.npz") as checkpoint:
            assert checkpoint["coords"].shape == (walkers, ndim)
        with np.load(path / "samples.npz") as samples:
            chain = samples["chain"]
            solver = json.loads(samples["provenance_json"].item())["sampling"]["solver"]
            assert chain.shape == (2, walkers, ncols)
            assert np.isfinite(samples["log_prob"]).all()
            assert samples["log_prob"][0, 0] == pytest.approx(
                _evaluate_profile(model, chain[0, 0], solver), abs=1.0e-7
            )
        if emission == "sersic" and grisms == "R" and i == 0:
            # Pausing must preserve the RNG stream with both periodic angles.
            sampling.sample_profile(
                folder / "fit",
                tmp_path / "continuous",
                walkers=walkers,
                warmup=1,
                draws=2,
                seed=config["sampling"]["seed"],
                initialization="best_fit",
            )
            with np.load(tmp_path / "continuous" / "samples.npz") as continuous:
                np.testing.assert_array_equal(chain, continuous["chain"])
        tau = status["ensembles"][i]["tau"]
        assert ("dx" in tau) == ("dy" in tau) == (grisms == "RC")
        assert ("sin_light_pa" in tau) == ("light_flux" in tau) == (emission == "sersic")
        if grisms != "RC":
            assert np.all(chain[..., 3:5] == 0.0)
        if emission == "sersic":
            assert (chain[..., 8:].std(axis=(0, 1)) > 0).all()
            assert ((chain[..., 13] >= 0.0) & (chain[..., 13] < np.pi)).all()
    if grisms != "RC":
        other = "C" if grisms == "R" else "R"
        score = _evaluate_profile(model, theta, solver)
        model.data[other].add_(1000.0)
        assert _evaluate_profile(model, theta, solver) == score
        model.data[grisms][0, 0] -= 100.0
        assert _evaluate_profile(model, theta, solver) < score


def test_sersic_angle_is_axial_and_disk_angle_is_directional():
    from dingo.sampling import difference

    points = []
    for disk, light in [(359, 179), (1, 1), (179, 1)]:
        solution = candidate(200.0, disk)
        solution["theta"] = np.r_[solution["theta"], 10.0, 10.0, 2.0, 1.0, 0.6, np.deg2rad(light), 1.0]
        points.append(solution)
    np.testing.assert_allclose(
        np.rad2deg(difference(points[1]["theta"], points[0]["theta"])[[2, 13]]), [2.0, 2.0]
    )
    assert len(distinct(points)) == 2
    active = np.ones(15, dtype=bool)
    active[3:5] = False
    start = np.tile(points[0]["theta"][active], (32, 1))
    jumped, _ = mode_proposal(points, active)(start, np.random.RandomState(98))
    assert np.all((jumped[:, 2] >= 0.0) & (jumped[:, 2] < 2 * np.pi))
    assert np.all((jumped[:, -2] >= 0.0) & (jumped[:, -2] < np.pi))


def test_method_checks_before_staging(tmp_path):
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples/dingo.yaml").read_text())
    config["fit"].update(emission="sersic", grisms="R+C")
    config.update(output="never_created", device="auto")
    config["sampling"]["walkers"] = 28
    settings = tmp_path / "method.yaml"
    settings.write_text(yaml.safe_dump(config))
    for extra in ([], ["--device", "cuda"], ["--grisms", "other"]):
        with pytest.raises(SystemExit) as error:
            main(["fit", "--config", str(settings), "--all", *extra])
        assert error.value.code == 2
    assert not (tmp_path / "never_created").exists()


def test_sersic_joint_gradient_and_independent_flux(source):
    from dingo.likelihood import _sersic_objective

    model = SourceModel(
        source.source_id,
        data_dir=source.data_dir,
        center=(10.0, 10.0),
        free_center=True,
        center_bounds=((5.0, 15.0), (5.0, 15.0)),
        inclination_mean=60.0,
        inclination_sigma=5.0,
        noise_sigma=(0.021, 0.034),
        subpixel=2,
        support_radius=7.0,
        psf_sigma_pixels=1.0,
        emission="sersic",
        grisms="RC",
        dtype=torch.float64,
    )
    values = [200.0, 2.0, 0.72, 0.1, -0.04, 0.96, 10.2, 10.4, 9.9, 10.1, 3.0, 1.2, 0.7, 0.41, 6.0]
    point = torch.tensor(values, dtype=model.dtype, requires_grad=True)
    objective, result = _sersic_objective(model, point)
    gradient = torch.autograd.grad(objective, point)[0]
    assert result["emission"].sum() == pytest.approx(values[-1])
    for i in range(8, 15):
        step = torch.zeros_like(point)
        step[i] = 1.0e-5
        hi, lo = (_sersic_objective(model, point.detach() + d)[0] for d in (step, -step))
        assert gradient[i].item() == pytest.approx((hi - lo).item() / 2.0e-5, rel=2.0e-5, abs=1.0e-5)
    values[-1] = -1.0
    assert _evaluate_profile(model, values, {}) == -np.inf


def test_sersic_convergence_checks_light_and_excludes_fixed_shifts():
    model = SimpleNamespace(prior_radius=3.0, parameter_scales=np.ones(15), grisms="C")
    mode = candidate(210.0, 300.0)
    mode["theta"] = np.r_[mode["theta"], 10.0, 10.0, 2.0, 1.0, 0.6, 0.5, 1.0]
    rng = np.random.default_rng(12)
    chains = [mode["theta"] + rng.normal(0, 0.01, (512, 32, 15)) for _ in range(2)]
    for c in chains:
        c[..., 3:5] = 0.0
    scores = [rng.normal(size=c.shape[:2]) for c in chains]
    result = assess(chains, scores, [mode], model, [])
    assert result["classification"] == "converged"
    assert result["summary"]["v50_sini_median"] == pytest.approx(210.0 * 0.5 * np.sin(1.0), abs=0.2)
    chains[0][..., 14] += 1.0
    result = assess(chains, scores, [mode], model, [])
    assert "light_flux" in result["disagreements"] and result["summary"] == {}


def test_axial_prior_preserves_rotation_sense_and_gradient(source):
    base = _model(source, "cpu")
    prior = _model(source, "cpu", pa_mean=-1, pa_sigma=12)
    angles = [179, 359, 1, 181, 89]
    points = np.array([candidate(220, a)["theta"] for a in angles])
    sigma = np.deg2rad(12)
    d = np.deg2rad(np.array(angles) - 179)
    expected = 0.5 * (np.sin(d) / sigma) ** 2
    assert prior.pa_mean == 179
    assert prior.configuration["direct_model"]["pa_sigma_deg"] == 12
    assert "pa_mean_deg" not in base.configuration["direct_model"]
    np.testing.assert_allclose(base.log_prior(points) - prior.log_prior(points), expected, atol=1e-12)
    t = torch.tensor(points, requires_grad=True)
    penalty = prior.prior_penalty(t) - base.prior_penalty(t)
    np.testing.assert_allclose(penalty.detach(), expected, atol=1e-12)
    grad = torch.autograd.grad(penalty.sum(), t)[0].numpy()
    np.testing.assert_allclose(grad[:, 2], np.sin(2 * d) / (2 * sigma**2), atol=1e-12)
    np.testing.assert_equal(np.delete(grad, 2, axis=1), 0)
    score = gpu.BatchedProfile(prior, prior, SOLVER)(points)
    reference = np.array([_evaluate_profile(base, p, SOLVER) for p in points])
    np.testing.assert_allclose(reference - score, expected, atol=2e-6, rtol=0)
    starts = optimization.search_starts([10, 10], 60, prior.pa_mean)
    assert {179.0, 359.0} <= {s["start_pa"] for s in starts}


@pytest.mark.parametrize(
    "mean,width", [(None, 15), (1, None), (0, 0), (0, -1), (np.nan, 1), (0, np.inf), (0, True)]
)
def test_imaging_prior_requires_valid_mean_and_width(source, mean, width):
    with pytest.raises(ValueError, match="pa_"):
        _model(source, "cpu", pa_mean=mean, pa_sigma=width)


def test_pa_table_validates_cutout_axes(tmp_path):
    from dingo.config import read_pa_table

    path = tmp_path / "angles.csv"
    for text in (
        "source_id,PA_morph\n3,23",
        "source_id,pa_cutout_deg\n3,NaN",
        "source_id,pa_cutout_deg\n3,20\n3,23",
        "source_id,pa_cutout_deg\n",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_pa_table(path)
    path.write_text("source_id,pa_cutout_deg\n3,-15\n5,365\n")
    assert read_pa_table(path) == {"3": 165, "5": 5}


def test_cli_rejects_bad_grid_or_shared_scalar_before_writing(tmp_path):
    config = Path(__file__).resolve().parents[1] / "examples/dingo.yaml"
    out = tmp_path / "untouched"
    for options in (
        ["--map-spacing", "0.99"],
        ["--map-spacing", "nan"],
        ["--map-spacing", "11"],
        ["--emission", "sersic", "--map-spacing", "2"],
        ["--pa-mean", "12"],
        ["--pa-sigma", "0"],
        ["--pa-mean", "25", "--pa-sigma", "10", "--source", "1", "2"],
    ):
        with pytest.raises(SystemExit):
            main(
                [
                    "prepare",
                    "--config",
                    str(config),
                    "--output",
                    str(out),
                    *options,
                    *([] if "--source" in options else ["--all"]),
                ]
            )
        assert not out.exists()


@pytest.mark.parametrize("sigma", [0.1, 1.0, 2.3])
def test_integrated_pixel_probabilities_and_gradient(sigma):
    from scipy.special import ndtr

    from dingo.model import IntegratedGaussianResponse

    response = IntegratedGaussianResponse(SimpleNamespace(shape=(13, 21), device="cpu"), sigma)
    pos = torch.tensor([-0.5, -0.15, 2.5, 8.71, 12.0, 20.49, 22.1], dtype=torch.float64, requires_grad=True)
    for factor, n in zip(response.factors((pos, pos), "R"), (21, 13)):
        edges = np.arange(n + 1) - 0.5
        z = (edges[None, :] - pos.detach().numpy()[:, None]) / sigma
        np.testing.assert_allclose(factor.detach(), np.diff(ndtr(z)), rtol=0, atol=2e-15)
        derivative = torch.autograd.grad(factor[:, 0].sum(), pos)[0]
        pdf = np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * sigma)
        np.testing.assert_allclose(derivative, pdf[:, 0] - pdf[:, 1], atol=2e-14)


@pytest.mark.parametrize("sigma", [0.0, None, True, -0.5, np.nan, np.inf, 10.1])
def test_integrated_requires_positive_width(sigma):
    from dingo.grism import validate_response

    with pytest.raises(ValueError, match="psf_sigma_pixels"):
        validate_response("integrated", sigma)


def test_integrated_cannot_use_empirical_scales():
    from dingo.grism import validate_response

    with pytest.raises(ValueError, match="response_scales"):
        validate_response("integrated", 1, [1.1, 1])
