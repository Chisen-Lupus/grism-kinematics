"""A recovery test on many mocks at once (a "campaign").

A campaign folder holds:

    README.md        plain description of this campaign
    campaign.json    the parameter sets plus fit/MCMC settings (the definition)
    parameters.csv   the same parameter sets as a table
    status/          one small JSON per mock, written as each mock finishes a stage
    summary.csv      truth and recovered values, one row per mock
    mock_images/     R.fits, C.fits and image.fits per mock, with readable names
    mocks/ fits/ samples/   caches written by ``dingo.validation.workflow``

``make_campaign`` only writes the definition: nothing is rendered or fitted.
``run_campaign`` (or ``python -m dingo.validation.campaign run <folder> --stage fit``)
does the work. Every step reuses workflow's caches, so a run can be
stopped and restarted without redoing finished mocks.
"""

import argparse
import csv
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCHEMA = "dingo-mock-campaign-v1"
STAGES = ("mocks", "fit", "mcmc")

# Parameters drawn for each mock: (low, high). Edit in the notebook, not here.
DEFAULT_RANGES = {
    "velocity": (100.0, 700.0),  # V_infinity, km/s
    "turnover": (2.0, 8.0),  # arctangent turnover radius, pixels
    "inclination": (30.0, 75.0),  # degrees
    "pa": (0.0, 180.0),  # degrees
    "effective_radius": (3.0, 6.0),  # emission half-light radius, pixels
    "peak": (0.3, 1.0),  # central brightness; noise is fixed, so this sets S/N
    "center_dx": (-0.5, 0.5),  # kinematic centre offset from the canvas middle, pixels
    "center_dy": (-0.5, 0.5),
}
# Settings shared by every mock.
DEFAULT_MOCK_FIXED = dict(
    size=81,
    noise_sigma=0.02,
    renderer="quadrature",
    psf_sigma_pixels=1.0,
    r_offset=(0.0, 0.0),
    emission_center=None,
    intrinsic_dispersion_kms=0.0,
    noise_correlation_sigma_pixels=0.0,
    clump=None,
)
# The fit sees an inclination prior centred on (true i + scatter * N(0, 1)), width sigma.
DEFAULT_INCLINATION_PRIOR = dict(sigma=5.0, scatter=5.0)
DEFAULT_FIT = dict(
    noise_sigma=0.02,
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
)
DEFAULT_MCMC = dict(
    enabled=True,
    initialization="best_fit",
    jitter_scale=0.02,
    walkers=32,
    warmup=500,
    draws=3000,
    seed=2,
    workers=8,
)
# Digits kept for each drawn value, so the table stays readable.
_ROUNDING = dict(
    velocity=1, turnover=2, inclination=1, pa=1, effective_radius=2, peak=2, center_dx=2, center_dy=2
)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_plain(value), indent=2) + "\n")
    temporary.replace(path)


def design(
    n=50, ranges=None, seed=20261106, inclination_prior=None, noise_seed_start=10_000, center_prior=None
):
    """Return n mock parameter sets spread evenly over ``ranges`` (Latin hypercube).

    Each entry has a readable name, the drawn parameters, the noise seed and the
    centre of the inclination prior the fit will use. Same inputs, same design.
    With ``center_prior`` (dict with ``scatter``), each entry also gets
    ``emission_offset``: how far the light centre sits from the rotation centre,
    drawn from N(0, scatter) pixels per axis with its own random stream, so the
    other draws are unchanged.
    """
    from scipy.stats import qmc

    ranges = dict(DEFAULT_RANGES if ranges is None else ranges)
    prior = dict(DEFAULT_INCLINATION_PRIOR if inclination_prior is None else inclination_prior)
    if n < 1:
        raise ValueError("A campaign needs at least one mock.")
    for name, (low, high) in ranges.items():
        if name not in DEFAULT_RANGES:
            raise ValueError(f"Unknown parameter range {name!r}; choose from {list(DEFAULT_RANGES)}.")
        if not low <= high:
            raise ValueError(f"Range for {name} must be (low, high) with low <= high.")
    ranges = {name: ranges.get(name, DEFAULT_RANGES[name]) for name in DEFAULT_RANGES}
    unit = qmc.LatinHypercube(d=len(ranges), seed=seed).random(n)
    rng = np.random.default_rng(seed + 1)
    entries = []
    for index, row in enumerate(unit, start=1):
        values = {
            name: round(float(low + u * (high - low)), _ROUNDING[name])
            for u, (name, (low, high)) in zip(row, ranges.items())
        }
        prior_mean = float(
            np.clip(values["inclination"] + prior["scatter"] * rng.standard_normal(), 5.0, 85.0)
        )
        entries.append(
            dict(
                name=f"mock_{index:02d}_v{values['velocity']:.0f}_i{values['inclination']:.0f}",
                parameters=values,
                noise_seed=noise_seed_start + index,
                inclination_prior_mean=round(prior_mean, 1),
            )
        )
    if center_prior is not None:
        offsets = np.random.default_rng(seed + 2)
        for entry in entries:
            entry["emission_offset"] = [
                round(float(v), 2) for v in center_prior["scatter"] * offsets.standard_normal(2)
            ]
    return entries


def mock_settings(campaign, entry):
    """Full ``workflow.create_experiment`` settings for one campaign entry."""
    fixed = campaign["mock_fixed"]
    p = entry["parameters"]
    middle = (fixed["size"] - 1) / 2
    center = (middle + p["center_dx"], middle + p["center_dy"])
    settings = dict(
        fixed,
        velocity=p["velocity"],
        turnover=p["turnover"],
        inclination=p["inclination"],
        pa=p["pa"],
        effective_radius=p["effective_radius"],
        peak=p["peak"],
        center=center,
        seed=entry["noise_seed"],
    )
    if "emission_offset" in entry:  # the light is centred away from the rotation centre
        settings["emission_center"] = tuple(round(c + d, 4) for c, d in zip(center, entry["emission_offset"]))
    return settings


def _light_center(mock_directory):
    """Brightness-weighted (x, y) centre of the positive pixels of a mock's image.fits.

    image.fits is an input the fit may see (for a real galaxy, its image); the
    truth files are never read. A mock's image.fits is noise-free, so no
    background treatment is needed here.
    """
    from astropy.io import fits

    from . import workflow as mw

    _, _, paths = mw._input_source(mock_directory)
    image = np.clip(np.nan_to_num(np.asarray(fits.getdata(paths["image.fits"]), dtype=float)), 0.0, None)
    if image.ndim != 2 or not image.sum() > 0:
        raise ValueError("image.fits needs positive flux to find the light centre.")
    yy, xx = np.indices(image.shape, dtype=float)
    return float((xx * image).sum() / image.sum()), float((yy * image).sum() / image.sum())


def fit_settings(campaign, entry, mock_directory=None):
    """Fit settings for one entry: shared settings plus its own inclination prior.

    With a centre box, the fitted rotation centre may move at most
    ``campaign['center_box']`` pixels (in x and in y) from the light centre of
    the rendered mock's image.fits; with a centre prior, it also gets a Gaussian
    prior of width ``campaign['center_prior']['sigma']`` around that light centre.
    Either needs ``mock_directory``.
    """
    settings = dict(
        campaign["fit"],
        inclination_mean=entry["inclination_prior_mean"],
        inclination_sigma=campaign["inclination_prior"]["sigma"],
    )
    half, prior = campaign.get("center_box"), campaign.get("center_prior")
    if half is None and prior is None:
        return settings
    if mock_directory is None:
        raise ValueError("A centre box or centre prior needs the rendered mock to find its light centre.")
    light = _light_center(mock_directory)
    if half is not None:
        edge = campaign["mock_fixed"]["size"] - 1
        settings["center_bounds"] = [
            [float(np.clip(c - half, 0.0, edge)), float(np.clip(c + half, 0.0, edge))] for c in light
        ]
    if prior is not None:
        settings.update(center_prior_mean=[float(c) for c in light], center_prior_sigma=float(prior["sigma"]))
    return settings


def make_campaign(
    directory,
    *,
    n=50,
    ranges=None,
    seed=20261106,
    mock_fixed=None,
    fit=None,
    mcmc=None,
    inclination_prior=None,
    center_box=None,
    center_prior=None,
    description="",
):
    """Write a campaign definition (campaign.json, parameters.csv, README.md).

    Nothing is rendered or fitted. Calling again with the same settings reuses
    the folder; different settings in an existing folder raise an error.
    ``center_box`` (pixels) keeps each fitted rotation centre within that
    distance, in x and in y, of the mock's light centre; None leaves it free.
    ``center_prior=dict(sigma=..., scatter=...)`` gives the fitted centre a
    Gaussian prior of width ``sigma`` around the light centre, and offsets each
    mock's light from its rotation centre by N(0, ``scatter``) per axis, so the
    prior is not simply centred on the truth.
    """
    directory = Path(directory).expanduser().resolve()
    definition = _plain(
        dict(
            schema=SCHEMA,
            name=directory.name,
            description=description,
            design=dict(n=n, seed=seed, ranges=dict(DEFAULT_RANGES if ranges is None else ranges)),
            inclination_prior=dict(
                DEFAULT_INCLINATION_PRIOR if inclination_prior is None else inclination_prior
            ),
            mock_fixed=dict(DEFAULT_MOCK_FIXED if mock_fixed is None else mock_fixed),
            fit=dict(DEFAULT_FIT if fit is None else fit),
            mcmc=dict(DEFAULT_MCMC if mcmc is None else mcmc),
        )
    )
    for name in ("inclination_mean", "inclination_sigma"):
        if name in definition["fit"]:
            raise ValueError(f"Set the inclination prior with inclination_prior=, not fit['{name}'].")
    if center_box is not None:  # Stored only when set, so earlier campaigns keep their definition.
        if isinstance(center_box, bool) or not np.isfinite(center_box) or center_box <= 0:
            raise ValueError("center_box must be a positive half-width in pixels, or None.")
        if definition["fit"].get("center_bounds") is not None:
            raise ValueError("Set either center_box or fit['center_bounds'], not both.")
        definition["center_box"] = float(center_box)
    if center_prior is not None:  # Also stored only when set.
        prior = dict(center_prior)
        if set(prior) != {"sigma", "scatter"} or not prior["sigma"] > 0 or not prior["scatter"] >= 0:
            raise ValueError(
                "center_prior must be dict(sigma=positive width, scatter=non-negative offset), in pixels."
            )
        if (
            definition["fit"].get("center_prior_mean") is not None
            or definition["fit"].get("center_prior_sigma") is not None
        ):
            raise ValueError("Set the centre prior with center_prior=, not in fit.")
        definition["center_prior"] = _plain({k: float(v) for k, v in prior.items()})
    definition["mocks"] = design(
        n,
        definition["design"]["ranges"],
        seed,
        definition["inclination_prior"],
        center_prior=definition.get("center_prior"),
    )
    record = directory / "campaign.json"
    if record.exists():
        saved = json.loads(record.read_text())
        if {k: v for k, v in saved.items() if k != "created"} != definition:
            raise ValueError(
                f"{directory} already holds a different campaign. "
                "Use a new folder name, or delete that folder first."
            )
        print(f"Using existing campaign: {directory}")
        return directory
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{directory} is not empty and has no campaign.json.")
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(record, dict(definition, created=time.strftime("%Y-%m-%d %H:%M")))
    parameter_table(directory).to_csv(directory / "parameters.csv", index=False)
    (directory / "README.md").write_text(_readme(definition))
    print(f"Created campaign: {directory} ({n} mocks; nothing rendered or fitted yet)")
    return directory


def load_campaign(directory):
    record = json.loads((Path(directory).expanduser().resolve() / "campaign.json").read_text())
    if record.get("schema") != SCHEMA:
        raise ValueError("This folder is not a DINGO mock campaign.")
    return record


def parameter_table(directory):
    """The campaign's parameter sets as a table, one row per mock."""
    import pandas as pd

    campaign = load_campaign(directory)
    rows = [
        dict(
            name=e["name"],
            **e["parameters"],
            noise_seed=e["noise_seed"],
            inclination_prior_mean=e["inclination_prior_mean"],
            inclination_prior_sigma=campaign["inclination_prior"]["sigma"],
            **(
                {}
                if "emission_offset" not in e
                else dict(light_offset_dx=e["emission_offset"][0], light_offset_dy=e["emission_offset"][1])
            ),
        )
        for e in campaign["mocks"]
    ]
    return pd.DataFrame(rows)


def _status_path(directory, name):
    return Path(directory) / "status" / f"{name}.json"


def run_one(directory, name, stage):
    """Run one mock up to ``stage`` ('mocks', 'fit' or 'mcmc') and save its status."""
    from . import workflow as mw

    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}.")
    directory = Path(directory).expanduser().resolve()
    campaign = load_campaign(directory)
    entry = next(e for e in campaign["mocks"] if e["name"] == name)
    status = dict(name=name, requested_stage=stage, started=time.strftime("%Y-%m-%d %H:%M"))
    started = time.time()
    # Mark the mock as running, so the summary shows work in progress. Results from
    # an earlier stage stay visible until this stage finishes.
    path = _status_path(directory, name)
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.pop("error", None)  # an earlier failure's message no longer applies
    path.parent.mkdir(exist_ok=True)
    _write_json(path, dict(previous, **status, state="running"))
    try:
        mock = mw.create_experiment(directory, mock_settings(campaign, entry))
        images = mw.export_mock(mock, directory / "mock_images", label=name)
        status.update(stage_done="mocks", mock=str(mock), mock_images=str(images))
        if stage in ("fit", "mcmc"):
            fit = mw.fit_experiment(mock, fit_settings(campaign, entry, mock))
            status.update(stage_done="fit", fit=str(fit))
            ensembles = mw.sample_experiment(fit, campaign["mcmc"]) if stage == "mcmc" else []
            if ensembles:
                status.update(stage_done="mcmc", ensembles=[str(p) for p in ensembles])
            frame = mw.compare_truth(mock, fit, ensembles or None)
            status["comparison"] = frame.to_dict("records")
        status["state"] = "done"
    except Exception as error:  # one failed mock must not stop the campaign
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
    status["hours"] = round((time.time() - started) / 3600, 3)
    _status_path(directory, name).parent.mkdir(exist_ok=True)
    _write_json(_status_path(directory, name), status)
    return status


def _single_thread_worker():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def run_campaign(directory, stage="fit", parallel=8, only=None, restarts=5):
    """Run every mock (or the names in ``only``) up to ``stage``.

    'mocks' and 'fit' run ``parallel`` mocks at once, one CPU thread each. 'mcmc'
    runs one mock at a time, because each MCMC already uses ``workers`` processes.
    Mocks already done are reused from the caches. If a worker process dies (for
    example a segfault), the pool is restarted up to ``restarts`` times and the
    unfinished mocks are run again; finished ones are not redone. Returns the
    summary table.
    """
    from concurrent.futures.process import BrokenProcessPool

    directory = Path(directory).expanduser().resolve()
    names = [e["name"] for e in load_campaign(directory)["mocks"]]
    if only is not None:
        unknown = set(only) - set(names)
        if unknown:
            raise ValueError(f"Unknown mock names: {sorted(unknown)}")
        names = [n for n in names if n in set(only)]
    parallel = 1 if stage == "mcmc" else max(1, int(parallel))
    print(f"Running {len(names)} mocks to stage '{stage}', {parallel} at a time.", flush=True)
    if parallel == 1:
        for done, name in enumerate(names, start=1):
            status = run_one(directory, name, stage)
            print(f"[{done}/{len(names)}] {name}: {status['state']} ({status['hours']:.2f} h)", flush=True)
    else:
        context = multiprocessing.get_context("spawn")
        remaining, done = list(names), 0
        for attempt in range(restarts + 1):
            broken = False
            try:
                with ProcessPoolExecutor(
                    parallel, mp_context=context, initializer=_single_thread_worker
                ) as pool:
                    futures = {pool.submit(run_one, directory, name, stage): name for name in remaining}
                    # Read every result, so mocks that finished before a crash are not redone.
                    for future in as_completed(futures):
                        try:
                            status = future.result()
                        except BrokenProcessPool:
                            broken = True
                            continue
                        done += 1
                        remaining.remove(futures[future])
                        print(
                            f"[{done}/{len(names)}] {futures[future]}: {status['state']} "
                            f"({status['hours']:.2f} h)",
                            flush=True,
                        )
            except BrokenProcessPool:
                broken = True
            if not broken or not remaining:
                break
            if attempt == restarts:
                print(
                    f"A worker process died again; stopping after {restarts} restarts. "
                    f"Rerun the same command to continue the {len(remaining)} unfinished mocks.",
                    flush=True,
                )
                break
            print(
                f"A worker process died (restart {attempt + 1} of {restarts}); "
                f"continuing with the {len(remaining)} unfinished mocks.",
                flush=True,
            )
    return summary(directory)


def summary(directory, write=True):
    """One row per mock: drawn parameters, stage reached, and V(R80) sin(i) recovery."""
    import pandas as pd

    directory = Path(directory).expanduser().resolve()
    table = parameter_table(directory)
    rows = []
    for name in table["name"]:
        path = _status_path(directory, name)
        status = json.loads(path.read_text()) if path.exists() else {}
        row = dict(
            name=name,
            state=status.get("state", "not started"),
            stage_done=status.get("stage_done", ""),
            hours=status.get("hours", np.nan),
        )
        primary = [r for r in status.get("comparison", []) if r["quantity"] == "V(R80) sin(i)"]
        for record in primary:
            if record["method"] == "Point fit":
                row.update(v80_sini_truth=record["truth"], v80_sini_point=record["estimate"])
            elif record["method"] == "MCMC ensemble 0":
                row.update(
                    v80_sini_truth=record["truth"],
                    v80_sini_mcmc=record["estimate"],
                    v80_sini_low68=record["low68"],
                    v80_sini_high68=record["high68"],
                    truth_in_68=bool(record["low68"] <= record["truth"] <= record["high68"]),
                )
        # How far the point fit moved the rotation centre from the truth, and how far it shifted R.
        point = {r["quantity"]: r for r in status.get("comparison", []) if r["method"] == "Point fit"}
        if {"Center x", "Center y"} <= set(point):
            row["center_error_px"] = float(np.hypot(point["Center x"]["error"], point["Center y"]["error"]))
        if {"R offset x", "R offset y"} <= set(point):
            row["r_shift_px"] = float(
                np.hypot(point["R offset x"]["estimate"], point["R offset y"]["estimate"])
            )
        if status.get("state") == "failed":
            row["error"] = status.get("error", "")
        rows.append(row)
    frame = table.merge(pd.DataFrame(rows), on="name")
    if write:
        frame.to_csv(directory / "summary.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    counts = frame["state"].value_counts().to_dict()
    print(f"{len(frame)} mocks: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return frame


def _readme(definition):
    ranges = "\n".join(
        f"| `{name}` | {low:g} | {high:g} |" for name, (low, high) in definition["design"]["ranges"].items()
    )
    fixed = ", ".join(f"`{k}={v}`" for k, v in definition["mock_fixed"].items())
    prior = definition["inclination_prior"]
    fit = ", ".join(f"`{k}={v}`" for k, v in definition["fit"].items())
    mcmc = ", ".join(f"`{k}={v}`" for k, v in definition["mcmc"].items())
    fit_time = "~2-3 min" if definition["fit"].get("fast_nnls", True) else "~30 min"
    box, center_prior = definition.get("center_box"), definition.get("center_prior")
    center = (
        ""
        if box is None
        else f"\n- The fitted rotation centre may move at most {box:g} px (in x and in y) from the\n"
        "  light centre of each mock's `image.fits`, as an image would pin it for a real galaxy."
    )
    if center_prior is not None:
        center += (
            f"\n- The fitted rotation centre has a Gaussian prior of width {center_prior['sigma']:g} px around the light\n"
            f"  centre of `image.fits`. Each mock's light is offset from its rotation centre by N(0, {center_prior['scatter']:g})\n"
            "  px per axis (columns `light_offset_dx`, `light_offset_dy`), so the prior is not centred on the truth."
        )
    return f"""# Mock campaign: {definition["name"]}

{definition["description"] or "A recovery test of the free-map R+C fit on many mocks."}

- {definition["design"]["n"]} mocks, parameters spread evenly over the ranges below
  (Latin hypercube, seed {definition["design"]["seed"]}). The full list is in `parameters.csv`.
- Each mock's fit uses an inclination prior of width {prior["sigma"]:g} deg, centred on the
  true inclination plus a random offset of typical size {prior["scatter"]:g} deg
  (column `inclination_prior_mean`), like an estimate from imaging. It is not the truth.{center}

| Parameter | Low | High |
|---|---|---|
{ranges}

Same for every mock: {fixed}.

Fit settings: {fit}.

MCMC settings: {mcmc}.

## How to run

From your project directory with DINGO installed. Everything runs on the CPU.
`CUDA_VISIBLE_DEVICES=""` keeps the GPU free. Each fit needs about 0.9 GB of RAM.

```bash
CUDA_VISIBLE_DEVICES="" python -m dingo.validation.campaign run campaigns/{definition["name"]} --stage mocks             # render + export, ~1 min per mock
CUDA_VISIBLE_DEVICES="" python -m dingo.validation.campaign run campaigns/{definition["name"]} --stage fit --parallel 5  # point fits, {fit_time} each
CUDA_VISIBLE_DEVICES="" python -m dingo.validation.campaign run campaigns/{definition["name"]} --stage mcmc              # MCMC, ~1.8 h each, one at a time
python -m dingo.validation.campaign summary campaigns/{definition["name"]}                                               # rewrite summary.csv
```

Each stage includes the earlier ones and skips work already done, so a run can be stopped and restarted.
`--only mock_01_... mock_02_...` limits a run to some mocks. For long runs, start the command with
`nohup` and end it with `> logs/<name>.log 2>&1 &`, as the notebook prints.

## Folder contents

| Path | What it is |
|---|---|
| `campaign.json` | The definition: every mock's parameters and the fit/MCMC settings |
| `parameters.csv` | The same parameters as a table |
| `status/<mock>.json` | What finished for each mock, with its truth comparison |
| `summary.csv` | One row per mock: parameters, stage reached, V(R80) sin(i) truth and recovery, how far the fitted centre is from the true one (`center_error_px`) and the fitted R shift (`r_shift_px`) |
| `mock_images/<mock>_seed.../` | R.fits, C.fits and image.fits for viewing or for comparisons |
| `mocks/`, `fits/`, `samples/` | Caches written by `dingo.validation.workflow` (hashed folder names) |
"""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("list", help="Print the parameter table (nothing runs).")
    show.add_argument("campaign")
    run = sub.add_parser("run", help="Run the mocks up to a stage.")
    run.add_argument("campaign")
    run.add_argument("--stage", choices=STAGES, default="fit")
    run.add_argument("--parallel", type=int, default=8, help="Mocks at once for the mocks/fit stages.")
    run.add_argument("--only", nargs="+", help="Run only these mock names.")
    report = sub.add_parser("summary", help="Rewrite summary.csv from the saved status files.")
    report.add_argument("campaign")
    args = parser.parse_args()
    import pandas as pd

    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_columns", 30):
        if args.command == "list":
            print(parameter_table(args.campaign).to_string(index=False))
        elif args.command == "run":
            run_campaign(args.campaign, stage=args.stage, parallel=args.parallel, only=args.only)
        else:
            summary(args.campaign)


if __name__ == "__main__":
    main()
