"""Input-only command-line entry point for the free-center profile sampler."""

import argparse
import json

from dingo.config import _plain
from dingo.sampling import sample_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ensemble-index", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--chunk-steps", type=int, default=20)
    parser.add_argument("--max-steps-this-call", type=int)
    parser.add_argument("--initialization", choices=("balanced", "best_fit"), default="balanced")
    parser.add_argument("--jitter-scale", type=float, default=0.02)
    args = parser.parse_args()
    record = sample_profile(
        args.recovery,
        args.output,
        ensemble_index=args.ensemble_index,
        seed=args.seed,
        walkers=args.walkers,
        warmup=args.warmup,
        draws=args.draws,
        workers=args.workers,
        chunk_steps=args.chunk_steps,
        max_steps_this_call=args.max_steps_this_call,
        initialization=args.initialization,
        jitter_scale=args.jitter_scale,
    )
    print(
        json.dumps(
            _plain(
                {k: record[k] for k in ("status", "completed_warmup", "completed_draws", "elapsed_seconds")}
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
