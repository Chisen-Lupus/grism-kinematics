"""Run one corrected v6 analysis, resuming only compatible checkpoints."""

import json

import numpy as np
import torch

from . import sampling
from .config import _json, _sha
from .convergence import assess, velocities
from .gpu import benchmark
from .optimization import point_fit, resolved_settings, run_profile_recovery, start_from
from .sampling import distinct


def _read(path):
    return json.loads(path.read_text())


def _device(folder, config, model, settings, candidates):
    requested = config["device"]
    if settings and (settings.get("emission") == "sersic" or settings.get("grisms", "RC") != "RC"):
        if requested == "cuda":
            raise ValueError("CUDA only supports free emission with RC.")
        requested = "cpu"
    # A restarted chain always uses its original numerical implementation.
    existing = {
        _read(p)["identity"]["sampling"]["device"] for p in folder.glob("ensemble_*/profile_sampling.json")
    }
    if existing:
        if len(existing) != 1 or (requested != "auto" and requested not in existing):
            raise ValueError("Cannot change device mid-chain. Choose a new output directory.")
        selected = existing.pop()
    elif requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        selected = "cpu"
    else:
        try:
            report = benchmark(model, settings, candidates, config["workers"], config["sampling"]["walkers"])
        except (RuntimeError, ValueError) as exc:
            if requested == "cuda":
                raise
            report = dict(device="cpu", accurate=False, reason=str(exc))
        _json(folder / "benchmark.json", report)
        print(f"Benchmark: {report}", flush=True)
        if requested == "cuda" and not report["accurate"]:
            raise RuntimeError(f"CUDA validation failed: {report['reason']}")
        selected = report["device"] if requested == "auto" else requested
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The saved chain requires CUDA. Use a new output directory for CPU sampling.")
    return selected


def _refine(folder, settings, candidates, chains, scores, draws):
    """Keep a better point fit separate from the frozen production proposals."""
    index = int(np.argmax([p.max() for p in scores]))
    best = scores[index].max()
    if best <= 1.0 - candidates[0]["profile_score"]:
        return None
    theta = chains[index][np.unravel_index(scores[index].argmax(), scores[index].shape)]
    start = start_from(theta, settings["center_bounds"])
    output = folder / f"refined_{draws}"
    record = run_profile_recovery(**dict(settings, starts=[start]), output_dir=output, portable=True)
    if record["status"] != "finished":
        raise RuntimeError("Could not refine the improved MCMC solution.")
    return sampling._select_candidates(record, output, list(record["model_configuration"]["parameters"]))[0]


def _retained(directory):
    with np.load(directory / "samples.npz", allow_pickle=False) as saved:
        if not bool(saved["completed"]):
            raise ValueError("Sampling export is incomplete.")
        return saved["chain"], saved["log_prob"]


def sample(folder, config, status, max_steps=None):
    record, model, modes = sampling._load_recovery(folder / "fit")
    settings = resolved_settings(record, folder / "fit")
    best = record["attempts"][record["selected_start"]]
    status.update(
        emission=settings.get("emission", "free"),
        grisms=settings.get("grisms", "RC"),
        point_v50_sini=float(velocities(modes[0]["theta"], model.prior_radius)[0]),
        point_score=best["profile_score"],
        optimizer=best["message"],
        gradient_converged=best["gradient_converged"],
        radius=model.prior_radius,
    )
    device = _device(folder, config, model, settings, modes)
    status["device"] = device
    options = config["sampling"]
    draws = options["draws"]
    paths = [folder / f"ensemble_{i}" for i in range(2)]
    previous = [
        _read(p / "profile_sampling.json") if (p / "profile_sampling.json").exists() else {} for p in paths
    ]
    current = max(r.get("requested_draws", 0) for r in previous)
    limits = [None if max_steps is None else r.get("checkpoint_iteration", 0) + max_steps for r in previous]
    if current > draws[-1]:
        raise ValueError("Cannot shorten a saved run.")
    # Refined alternatives inform reporting only. Never adapt production moves.
    refined = []
    for d in draws:
        directory = folder / f"refined_{d}"
        if d < current and (directory / "profile_recovery.json").is_file():
            refined.extend(sampling._load_recovery(directory)[2])
    for target in draws:
        if target < current:
            continue
        status.update(state="sampling", target=target)
        _json(folder / "status.json", status)
        runs = []
        for index, directory in enumerate(paths):
            limit = limits[index]
            remaining = (
                None if limit is None else max(0, limit - previous[index].get("checkpoint_iteration", 0))
            )
            runs.append(
                sampling.sample_profile(
                    folder / "fit",
                    directory,
                    device=device,
                    workers=config["workers"],
                    ensemble_index=index,
                    initialization="best_fit" if index == 0 else "balanced",
                    seed=options["seed"],
                    walkers=options["walkers"],
                    warmup=options["warmup"],
                    draws=target,
                    max_steps_this_call=remaining,
                    export_every=1000,
                )
            )
        previous = runs
        status.update(
            completed_draws=[r["completed_draws"] for r in runs],
            seconds=sum(r["elapsed_seconds"] for r in runs),
        )
        if any(run["status"] != "finished" for run in runs):
            return dict(status, state="paused")
        chains, scores = zip(*(_retained(p) for p in paths))
        if any(len(c) != target for c in chains):
            raise RuntimeError("Incomplete retained sample export.")
        improved = _refine(folder, settings, modes, chains, scores, target)
        if improved is not None:
            refined.append(improved)
        candidates = distinct(modes + refined, window=5.0)
        quality = assess(chains, scores, candidates, model, best.get("boundary_parameters", []))
        quality["draws"] = target
        quality["candidates"] = candidates
        _json(folder / f"diagnostics_{target}.json", quality)
        if not quality["extend"] or target == draws[-1]:
            return dict(status, state="finished", **quality)
        if max_steps is not None and any(
            r["checkpoint_iteration"] >= limit for r, limit in zip(runs, limits)
        ):
            return dict(status, state="paused")
        del chains, scores


def run_source(config, folder, prep, stage, max_steps=None):
    sid = prep["source_id"]
    if stage == "prepare":
        return dict(state="prepared", source_id=sid)
    with sampling._run_lock(folder):
        record = point_fit(folder, prep)
        if stage == "point":
            return dict(state="fitted", source_id=sid, selected_start=record["selected_start"])
        if stage == "benchmark":
            _, model, candidates = sampling._load_recovery(folder / "fit")
            report = benchmark(
                model,
                resolved_settings(record, folder / "fit"),
                candidates,
                config["workers"],
                config["sampling"]["walkers"],
            )
            _json(folder / "benchmark.json", report)
            return report
        status = dict(source_id=sid, prep_sha256=_sha(folder / "prep.json"))
        result = sample(folder, config, status, max_steps)
        _json(folder / "status.json", result)
        return result
