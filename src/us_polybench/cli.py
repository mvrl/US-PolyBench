"""The `us-polybench` command.

    us-polybench probe TASK METHOD --seed 0 --scale 10 --fold 0   # every chunk; --chunk K: one
    us-polybench plan METHOD TASK...            # one `probe` line per evaluation chunk
    us-polybench embed ENCODER BANK [--weights DIR] [--device cuda]   # a point encoder's features
    us-polybench report METHOD... [--tasks census health] [--against METHOD]
    us-polybench build STEP ARGS...             # rebuild the data from sources (`build plan`)

A method is a registered name (`us_polybench.methods.METHODS`), a `Pooling` named `module:Class`
(its results under the class's `name`), or, with `--features DIR`, stored features
(`DIR/<bank>.npz`: polygon_id, features). Data under `$US_POLYBENCH_DATA` (`./data`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from us_polybench.tasks import FOLDS, PAPER, SCALES, SEEDS, TASKS, expand


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["build"]:  # its steps parse their own arguments
        from us_polybench.build.__main__ import main as build

        build(argv[1:])
        return
    parser = argparse.ArgumentParser(prog="us-polybench", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="run one evaluation (or one chunk of it) of a method")
    probe.add_argument("task", choices=TASKS)
    probe.add_argument("method")
    probe.add_argument("--seed", type=int, choices=SEEDS, default=0)
    probe.add_argument("--scale", type=int, choices=SCALES, default=10)
    probe.add_argument("--fold", type=int, choices=FOLDS, default=0)
    probe.add_argument("--chunk", type=int,
                       help="one chunk of the task's variables (default: every chunk, in turn)")
    probe.add_argument("--chunks", type=int, help="number of variable chunks for parallel runs")
    probe.add_argument("--features", type=Path, help="directory of precomputed <bank>.npz/.parquet")
    probe.add_argument("--probe", choices=("ridge", "chunked"), default="ridge",
                       help="probe family for stored features: ridge or chunked (MIND+CP)")
    probe.add_argument("--weights", type=Path, help="model path/name passed to a module:Class")
    probe.add_argument("--device", default="cpu")
    probe.add_argument("--out", type=Path, default=Path("results"))
    plan = commands.add_parser("plan", help="print one `probe` argument line per evaluation chunk")
    plan.add_argument("method")
    plan.add_argument("tasks", nargs="*", default=list(PAPER))
    embed = commands.add_parser("embed", help="precompute a point encoder's features for a bank")
    embed.add_argument("encoder", choices=("satclip", "tte", "mind", "geoclip", "climplicit"))
    embed.add_argument("bank", help="polygon set name, e.g. zcta-conus-s0 or county-s1")
    embed.add_argument("--weights", type=Path, help="directory containing the encoder's weights")
    embed.add_argument("--device", default="cpu")
    report = commands.add_parser("report", help="summarize R^2 scores across tasks and methods")
    report.add_argument("methods", nargs="+")
    report.add_argument("--tasks", nargs="+", default=list(PAPER))
    report.add_argument("--against", help="reference method for paired differences and win counts")
    report.add_argument("--controls", action="store_true", help="report full-polygon controls")
    report.add_argument("--results", type=Path, default=Path("results"))
    commands.add_parser("build", help="rebuild dataset files from public sources (`build plan`)")
    args = parser.parse_args(argv)
    run = {"probe": run_probe, "plan": run_plan, "embed": run_embed, "report": run_report}
    run[args.command](args)


def run_probe(args) -> None:
    from us_polybench import methods, probe

    chunks = args.chunks or TASKS[args.task].chunks
    if args.chunk is not None and not 0 <= args.chunk < chunks:
        raise SystemExit(f"--chunk {args.chunk}: the chunks are 0 to {chunks - 1}")

    options = {} if args.features else {"device": args.device}
    if args.weights and not args.features:
        options["path"] = args.weights
    pooling = methods.load(args.method, args.features, args.probe, **options)
    name = getattr(pooling, "name", args.method)
    for chunk in range(chunks) if args.chunk is None else [args.chunk]:
        probe.run(args.task, name, pooling, args.seed, args.scale, args.fold, chunk,
                  chunks, args.out.resolve())  # fmt: skip


def run_plan(args) -> None:
    for task in expand(args.tasks):
        for seed in SEEDS:
            for scale in SCALES:
                for fold in FOLDS:
                    for chunk in range(TASKS[task].chunks):
                        print(f"{task} {args.method} --seed {seed} --scale {scale} "
                              f"--fold {fold} --chunk {chunk}")  # fmt: skip


def run_embed(args) -> None:
    from us_polybench.methods.points import embed

    print(embed(args.encoder, args.bank, args.device, args.weights))


def run_report(args) -> None:
    import pandas as pd

    from us_polybench.report import scores, table

    per_evaluation = scores(args.results, args.methods, args.tasks, args.controls)
    pd.set_option("display.width", 200, "display.precision", 4)
    order = [t for t in args.tasks if t in per_evaluation.index.get_level_values("task")]
    print(table(per_evaluation, args.against).loc[order].to_string())


if __name__ == "__main__":
    main()
