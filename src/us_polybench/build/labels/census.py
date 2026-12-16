"""The ZIP-code banks' people labels: `census` (PDFM CONUS27's income, home value, and population
density) and `pdfm_health` (every PDFM CONUS27 rate), each polygon's residents' national ranks by
census's template (`distribution`).

    python -m us_polybench.build labels.census zcta-conus-s0          # both sets, every polygon
    python -m us_polybench.build labels.census zcta-conus-s0 --eligible census   # a draw set

1. **Atom ranks**: every ZCTA's population-weighted national rank of each variable
   (`census_ranks`, `health_ranks`; atom tables from `atoms`).
2. **Labels**: per pool polygon, the mean, SD, and 10th and 90th percentiles of its residents'
   ranks, eligible where ZCTAs with data cover `COVERAGE_THRESHOLD` of its land (SD and quantiles
   also need 20 ZCTAs).
3. **Eligible** (`--eligible`): the pool polygons a task draws its splits among (`splits`): every
   mean labelled, and the SD and percentiles too in `SPREAD_BANDS`, where they are scored
   (polygons of at least 20 ZIP codes).

Inputs: raw/coordbench/pdfm_conus27/data.parquet, the ZIP inventory. Output:
labels/<set>/<bank>.parquet (polygon_id, size_band, label__<t>, eligible__<t>) and <bank>.json
(written last: targets, eligible counts); --eligible: splits/<bank>/<set>/eligible.parquet.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import inventory, paths
from us_polybench.build.labels.atoms import (
    ZCTA_SOURCES,
    align_to_inventory,
    available_targets,
    census_atoms,
)
from us_polybench.build.labels.distribution import (
    COVERAGE_THRESHOLD,
    distribution_labels,
    national_rank,
)
from us_polybench.build.labels.template import pool_table

PDFM_TABLE = ("coordbench", "pdfm_conus27", "data.parquet")  # under the raw folder
SETS = {"census": None, "pdfm_health": "pdfm_conus27"}  # -> the health source (None: census)
SPREAD_BANDS = ("10k_100k", "ge_100k")

# Census variables described by the distribution template.
DISTRIBUTION_VARIABLES = ("income", "home_value", "density")


def census_ranks(zctas: pd.DataFrame, table: pd.DataFrame):
    """ZCTA census values (log10) and each one's national rank."""
    atoms, audit = census_atoms(zctas, table)
    people = np.nan_to_num(atoms.weight.to_numpy(np.float64), nan=0.0)
    ranks = {
        variable: national_rank(atoms[f"log10_{variable}"].to_numpy(np.float64), people)
        for variable in DISTRIBUTION_VARIABLES
    }
    return atoms, audit, ranks


def health_ranks(zctas: pd.DataFrame, table: pd.DataFrame, source_name: str):
    """Every rate of a ZCTA health source, and each one's national rank."""
    source = ZCTA_SOURCES[source_name]
    rates = available_targets(table, source)
    atoms, audit = align_to_inventory(zctas, table, source, rates)
    people = np.nan_to_num(atoms.weight.to_numpy(np.float64), nan=0.0)
    ranks = {rate: national_rank(atoms[rate].to_numpy(np.float64), people) for rate in rates}
    return atoms, audit, ranks


def zcta_labels(pool: pd.DataFrame, source: str | None) -> pd.DataFrame:
    """The pool's labels of one set: census (`source` None) or a health source's rates."""
    zctas, table = inventory.atoms("zcta"), pd.read_parquet(paths.raw(*PDFM_TABLE))
    if source is None:
        atoms, _, ranks = census_ranks(zctas, table)
    else:
        atoms, _, ranks = health_ranks(zctas, table, source)
    people = np.nan_to_num(atoms.weight.to_numpy(np.float64), nan=0.0)
    land = atoms.land_area_km2.to_numpy(np.float64)
    columns = distribution_labels(pool, ranks, people, land, COVERAGE_THRESHOLD)
    return pd.concat([pool[["polygon_id", "size_band"]], pd.DataFrame(columns)], axis=1)


def write_labels(root: Path, name: str, bank: str, labels: pd.DataFrame, started: float) -> None:
    """A label set's table under `root`, then its record of targets and eligible counts (written
    last)."""
    out = root / name / f"{bank}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out.with_suffix(".partial.parquet"), index=False)
    os.replace(out.with_suffix(".partial.parquet"), out)
    eligible = {c.removeprefix("eligible__"): int(labels[c].sum())
                for c in labels if c.startswith("eligible__")}  # fmt: skip
    info = {"bank": bank, "label_set": name, "scope": "pool", "polygons": len(labels),
            "targets": len(eligible), "eligible_min": min(eligible.values()),
            "eligible_max": max(eligible.values()), "seconds": round(time.time() - started)}
    out.with_suffix(".json").write_text(json.dumps({**info, "eligible": eligible}, indent=1) + "\n")
    print(json.dumps(info), flush=True)


def task_eligible(bank: str, name: str) -> pd.DataFrame:
    """The pool polygons labelled for a people task: every mean, and in `SPREAD_BANDS` every
    target."""
    table = pd.read_parquet(data.label_path(name, bank))
    columns = [c for c in table if c.startswith("eligible__")]
    means = [c for c in columns if c.endswith("_mean")]
    spreads = [c for c in columns if c not in means]
    ok = table[means].all(axis=1).to_numpy()
    small = ~table.size_band.isin(SPREAD_BANDS).to_numpy()
    ok = ok & (small | table[spreads].all(axis=1).to_numpy())
    return table.loc[ok, ["polygon_id"]]


def write_eligible(bank: str, split: str, eligible: pd.DataFrame) -> None:
    """A split's draw set."""
    out = paths.eligible_path(bank, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_parquet(out, index=False)


def main(argv=None) -> None:
    """Both people sets of a ZIP bank's pool, or one task's eligible polygons."""
    parser = argparse.ArgumentParser(prog="labels.census", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="a ZIP bank, e.g. zcta-conus-s0")
    parser.add_argument("--eligible", choices=list(SETS), help="write this task's draw set")
    args = parser.parse_args(argv)
    if args.eligible:
        write_eligible(args.bank, args.eligible, task_eligible(args.bank, args.eligible))
        return
    pool = pool_table(args.bank)
    for name, source in SETS.items():
        started = time.time()
        write_labels(data.root() / "labels", name, args.bank, zcta_labels(pool, source), started)


if __name__ == "__main__":
    main()
