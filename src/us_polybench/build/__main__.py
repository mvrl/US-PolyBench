"""`python -m us_polybench.build [--raw DIR] [--work DIR] STEP ARGS...`: run one build step, or
`plan` to print every step's command in order (see `us_polybench.build`)."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from us_polybench.tasks import SEEDS

STEPS = {  # step -> its module, each with a `main(argv)`
    "inventory": "us_polybench.build.inventory",
    "pools": "us_polybench.build.pools",
    "splits": "us_polybench.build.splits",
    **{f"labels.{name}": f"us_polybench.build.labels.{name}" for name in (
        "atomraster", "census", "housing", "fractions", "forest", "terrain", "yields")},
}  # fmt: skip
COMMAND = "python -m us_polybench.build"


def main(argv=None) -> None:
    """Run one step (with its own arguments), or print the plan."""
    parser = argparse.ArgumentParser(prog="us-polybench build", description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, help="the raw sources' folder (default <data>/raw)")
    parser.add_argument("--work", type=Path, help="intermediate files (default <data>/work)")
    parser.add_argument("step", choices=[*STEPS, "plan"])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="the step's own arguments")
    args = parser.parse_args(argv)
    for name, folder in (("US_POLYBENCH_RAW", args.raw), ("US_POLYBENCH_WORK", args.work)):
        if folder is not None:
            os.environ[name] = str(folder.resolve())
    if args.step == "plan":
        print("\n".join(plan()))
    else:
        importlib.import_module(STEPS[args.step]).main(args.args)


def plan() -> list[str]:
    """Every step's command, in the order they depend on each other. K runs over a step's tasks
    (each independent: one Slurm array task, say)."""
    from us_polybench.build.labels import atomraster, terrain
    from us_polybench.build.pools import POOL_PLAN
    from us_polybench.build.splits import SPLITS

    zip_banks = [f"zcta-conus-s{seed}" for seed in SEEDS]
    county_banks = [f"county-s{seed}" for seed in SEEDS]
    lines = ["# 1. Inventories", f"{COMMAND} inventory zcta", f"{COMMAND} inventory county",
             "# 2. Pools"]  # fmt: skip
    for stem, chunks in POOL_PLAN.items():
        for seed in SEEDS:
            for band, count, chunk, of in chunks:
                part = f" --chunk {chunk} --chunks {of}" if of > 1 else ""
                lines.append(f"{COMMAND} pools {stem}-s{seed} {band} {count}{part}")
    lines += ["# 3. The ZCTA atom raster",
              f"{COMMAND} labels.atomraster zcta --task K   # K < {len(atomraster.tiles())}",
              f"{COMMAND} labels.atomraster zcta --merge",
              "# 4. Labels and draw sets",
              f"{COMMAND} labels.fractions lcmap_lcc --task K   # K < the count `--tasks` prints",
              f"{COMMAND} labels.fractions lcmap_lcc --reduce",
              f"{COMMAND} labels.terrain slope --task K   # K < {terrain.TASKS}",
              f"{COMMAND} labels.terrain areas --task K   # K < {terrain.TASKS}",
              f"{COMMAND} labels.terrain reduce"]  # fmt: skip
    for bank in zip_banks:
        lines += [f"{COMMAND} labels.census {bank}",
                  f"{COMMAND} labels.census {bank} --eligible census",
                  f"{COMMAND} labels.census {bank} --eligible pdfm_health",
                  f"{COMMAND} labels.housing {bank}", f"{COMMAND} labels.housing {bank} --eligible",
                  f"{COMMAND} labels.fractions lcmap_lcc --bank {bank}",
                  f"{COMMAND} labels.forest {bank}", f"{COMMAND} labels.forest {bank} --site",
                  f"{COMMAND} labels.terrain labels {bank}",
                  f"{COMMAND} labels.terrain eligible {bank}"]  # fmt: skip
    lines += [f"{COMMAND} labels.yields {bank}" for bank in county_banks]
    lines.append("# 5. Splits")
    for split in SPLITS:
        banks = county_banks if split.endswith("_census") else zip_banks
        lines += [f"{COMMAND} splits {bank} {split}" for bank in banks]
    return lines


if __name__ == "__main__":
    main()
