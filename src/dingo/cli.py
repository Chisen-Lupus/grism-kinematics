"""Portable entry point for the v6 real-source analysis."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def _default_config():
    if os.getenv("DINGO_CONFIG"):
        return Path(os.environ["DINGO_CONFIG"]).expanduser()
    local = Path("dingo.yaml")
    project = Path("configs/dingo.yaml")
    return project if not local.is_file() and project.is_file() else local


def _parser():
    from .config import grism_choice

    parser = argparse.ArgumentParser(prog="dingo", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("prepare", "stage masked cutouts, morphology and calibration"),
        ("fit", "fit or resume both ensembles and check convergence"),
        ("benchmark", "compare CPU and CUDA on the same proposals"),
        ("status", "show progress from the last saved checkpoints"),
        ("report", "rebuild tables and plots from completed fits"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--config",
            type=Path,
            default=_default_config(),
            help="YAML path (default: DINGO_CONFIG, dingo.yaml or configs/dingo.yaml)",
        )
        cmd.add_argument("--output", type=Path, help="override the run directory")
        if name not in ("status", "report"):
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--source", type=int, nargs="+", help="one or more numeric IDs")
            group.add_argument("--all", action="store_true", help="all IDs listed in the configuration")
        if name in ("fit", "benchmark"):
            cmd.add_argument("--workers", type=int, help="CPU processes per ensemble")
        if name in ("prepare", "fit", "benchmark"):
            cmd.add_argument(
                "--emission",
                "--emission-model",
                choices=("free", "sersic"),
                type=str.lower,
                help="line brightness model (default free)",
            )
            cmd.add_argument(
                "--grisms",
                "--grism",
                type=grism_choice,
                choices=("RC", "R", "C"),
                help="grisms to score (default RC). Single views fix relative registration.",
            )
            cmd.add_argument(
                "--map-spacing",
                type=float,
                metavar="PIXELS",
                help="free emission grid spacing in pixels (1 to 10, fractional values allowed)",
            )
            angles = cmd.add_mutually_exclusive_group()
            angles.add_argument(
                "--pa-table",
                type=Path,
                metavar="CSV",
                help="imaging axes by source_id and pa_cutout_deg, used with --pa-sigma",
            )
            angles.add_argument(
                "--pa-mean",
                type=float,
                metavar="DEG",
                help="one imaging axis in degrees CCW from cutout +x, used with --pa-sigma",
            )
            cmd.add_argument(
                "--pa-sigma",
                type=float,
                metavar="DEG",
                help="enable an axial PA prior with this local width. Defaults to no PA prior.",
            )
        if name == "fit":
            cmd.add_argument("--device", choices=("auto", "cpu", "cuda"))
            cmd.add_argument("--point-only", action="store_true", help="stop after the point fits")
            cmd.add_argument("--max-steps", type=int, help="pause after this many new steps per ensemble")
            cmd.add_argument("--no-plots", action="store_true")
    return parser


def _portable_config(root, config):
    """The run can travel without the original input hierarchy or configuration."""
    import yaml

    ids = sorted(int(p.parent.name) for p in root.glob("sources/*/prep.json"))
    if ids:
        snapshot = dict(
            config,
            sources=ids,
            data="sources",
            morphology="sources",
            prepared_only=True,
            calibration="calibration",
            output=".",
            reference=None,
        )
        temporary = root / "run.yaml.tmp"
        temporary.write_text(yaml.safe_dump(snapshot, sort_keys=False))
        temporary.replace(root / "run.yaml")


def _status(args):
    import yaml

    root = args.output
    if root is None:
        config = yaml.safe_load(args.config.read_text())
        root = args.config.resolve().parent / Path(config["output"]).expanduser()
    folders = sorted(root.glob("sources/*/prep.json"), key=lambda p: int(p.parent.name))
    if not folders:
        raise ValueError(f"No prepared sources in {root}")
    snapshot = root / "run.yaml"
    if snapshot.is_file():
        from .config import fit_choices

        saved = yaml.safe_load(snapshot.read_text())
        if isinstance(saved, dict) and "fit" in saved:
            emission, grisms = fit_choices(saved["fit"])
            print(f"Emission {emission}, grisms {grisms}{_method_info(saved['fit'])}")
    finished = 0
    for path in folders:
        directory = path.parent
        name = "ID" + directory.name
        status = directory / "status.json"
        error = root / f"error_{name}.json"
        if error.exists():
            print(name, "failed", json.loads(error.read_text())["error"])
        elif status.exists():
            record = json.loads(status.read_text())
            if record["state"] == "finished":
                finished += 1
                print(name, record["classification"], record["draws"], "draws per ensemble")
            else:
                print(name, record["state"], record["device"])
                for p in sorted(directory.glob("ensemble_*/profile_sampling.json")):
                    step = json.loads(p.read_text())
                    warmup = step["identity"]["sampling"]["warmup"]
                    print(
                        f"  {p.parent.name}   warm-up {step['completed_warmup']}/{warmup}"
                        f"   retained {step['completed_draws']}/{step['requested_draws']}   {step['status']}"
                    )
        elif (directory / "search").exists():
            print(name, "point fit")
    print(f"{len(folders)} prepared, {finished} finished")
    return 0


def _check_existing_fits(root):
    """Avoid writing to an existing run made with different inference code."""
    from .config import _sha
    from .optimization import FIT_MODULES

    expected = None
    for stage in ("search", "fit"):
        for manifest in root.glob(f"sources/*/{stage}/profile_recovery.json"):
            if expected is None:
                expected = {name: _sha(Path(__file__).with_name(name)) for name in FIT_MODULES}
            recorded = json.loads(manifest.read_text())["identity"]["code_sha256"]
            if recorded != expected:
                raise ValueError(
                    f"This run used different fitting code ({manifest}). "
                    "Resume with the matching code or choose a fresh --output directory."
                )


def _method_info(fit):
    parts = []
    if fit.get("emission", "free") == "free" and fit.get("map_spacing") is not None:
        parts.append(f"grid {fit['map_spacing']:g} px")
    if fit.get("pa_sigma") is not None:
        parts.append(f"imaging PA width {fit['pa_sigma']:g} deg")
    return "".join(f", {part}" for part in parts)


def _select_method(args, config, stage):
    """Check the choice before touching run files, including an existing snapshot."""
    import yaml

    from .config import finite_number, fit_choices, pa_width, read_pa_table, validate_spacing

    fit = config["fit"]
    for key in ("emission", "grisms", "map_spacing", "pa_mean", "pa_sigma"):
        if getattr(args, key, None) is not None:
            fit[key] = getattr(args, key)
    emission, grisms = fit_choices(fit)
    if emission == "sersic" and getattr(args, "map_spacing", None) is not None:
        raise ValueError("--map-spacing applies only to --emission free.")
    validate_spacing(fit.get("map_spacing"))
    if getattr(args, "pa_table", None) is not None:
        fit["pa_mean"] = read_pa_table(args.pa_table)
    if fit.get("pa_sigma") is not None:
        fit["pa_sigma"] = pa_width(fit["pa_sigma"])
    if fit.get("pa_mean") is not None:
        if fit.get("pa_sigma") is None:
            raise ValueError("An imaging angle needs --pa-sigma or fit.pa_sigma in degrees.")
        if not isinstance(fit["pa_mean"], dict):
            fit["pa_mean"] = finite_number(fit["pa_mean"], "pa_mean") % 180
            if len(set(args.source or config["sources"])) > 1:
                raise ValueError("Use --pa-table for multiple sources, or give one --source with --pa-mean.")
    if (emission, grisms) == ("free", "RC"):
        fit.pop("emission", None)
        fit.pop("grisms", None)
    else:
        fit.update(emission=emission, grisms=grisms)
        if stage == "benchmark" or (stage == "fit" and config["device"] == "cuda"):
            raise ValueError(
                "CUDA and benchmark support free emission with RC only. Use --device cpu or auto."
            )
    ndim = (8 if grisms == "RC" else 6) + (7 if emission == "sersic" else 0)
    if stage == "fit" and config["sampling"]["walkers"] < 2 * ndim:
        raise ValueError(f"Use at least {2 * ndim} walkers for {emission} {grisms} ({ndim} parameters).")
    snapshot = config["output"] / "run.yaml"
    if snapshot.is_file():
        old = yaml.safe_load(snapshot.read_text())
        if isinstance(old, dict) and "fit" in old and fit_choices(old["fit"]) != (emission, grisms):
            raise ValueError("Different emission model or grisms in this run. Choose a fresh --output.")
        if (
            isinstance(old, dict)
            and "fit" in old
            and any(old["fit"].get(k) != fit.get(k) for k in ("map_spacing", "pa_mean", "pa_sigma"))
        ):
            raise ValueError("Different map spacing or PA prior in this run. Choose a fresh --output.")
    print(f"Emission {emission}, grisms {grisms}, {ndim} free parameters{_method_info(fit)}", flush=True)


def _run(args):
    import torch
    from threadpoolctl import threadpool_limits

    from .config import _json, load_config
    from .data import prepare
    from .plotting import plots, tables
    from .workflow import run_source

    config = load_config(args.config)
    for key in ("workers", "device", "output"):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    root = config["output"] = config["output"].resolve()
    if config["device"] not in ("auto", "cpu", "cuda") or config["workers"] < 1:
        raise ValueError("Choose auto, cpu or cuda and a positive worker count.")
    if getattr(args, "max_steps", None) is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    if args.command == "report":
        if not (root / "run.yaml").is_file():
            raise ValueError("Expected a prepared portable run.")
        tables(root, config.get("reference"))
        plots(root)
        return 0
    stage = "point" if getattr(args, "point_only", False) else args.command
    _select_method(args, config, stage)
    if stage == "fit" and config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available. Use --device cpu or a CUDA build of PyTorch.")
    ids = list(dict.fromkeys(args.source or config["sources"]))
    if not ids or any(type(sid) is not int or sid <= 0 for sid in ids):
        raise ValueError("Provide positive numeric source IDs.")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()) and not (root / "run.yaml").exists() and not (root / ".dingo-v6").exists():
        raise ValueError("Choose an empty directory or a portable v6 run. Existing results are preserved.")
    _check_existing_fits(root)
    (root / ".dingo-v6").touch()
    torch.set_num_threads(1)
    failed = []
    with threadpool_limits(limits=1):
        for sid in ids:
            print(f"ID{sid} {stage} in {root}", flush=True)
            try:
                folder, prep = prepare(config, sid)
                if prep.get("response", {}).get("extrapolated"):
                    print(f"ID{sid}: LSF extrapolated above 4.68 microns", flush=True)
                _portable_config(root, config)
                result = run_source(config, folder, prep, stage, getattr(args, "max_steps", None))
                print(f"ID{sid} {result.get('state', result)} {result.get('classification', '')}", flush=True)
            except Exception as exc:
                failed.append(sid)
                traceback.print_exc()
                _json(root / f"error_ID{sid}.json", dict(source_id=sid, state="failed", error=str(exc)))
            else:
                (root / f"error_ID{sid}.json").unlink(missing_ok=True)
            finally:
                if stage == "fit":
                    tables(root, config.get("reference"))
    if stage == "fit" and not args.no_plots and args.max_steps is None:
        plots(root)
    if failed:
        print(f"Failed sources: {failed}", file=sys.stderr)
    return int(bool(failed))


def main(argv=None):
    # Limit numerical libraries before importing numpy/torch, also in spawned workers.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    parser = _parser()
    args = parser.parse_args(argv)
    args.config = args.config.expanduser()
    if not args.config.is_file() and not (args.command == "status" and args.output):
        parser.error(f"Cannot find {args.config}. Use --config /path/to/dingo.yaml or run from your project.")
    try:
        return _status(args) if args.command == "status" else _run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
