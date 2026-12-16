"""The ZIP-code banks' housing labels: three facts about the buildings people live in, per ZCTA
from the American Community Survey (ACS 2018-2022 5-year estimates, the Census Bureau's
table-based summary files), each polygon's homes' national ranks by census's template
(`distribution`) with housing units as the weight.

    python -m us_polybench.build labels.housing zcta-conus-s0             # every pool polygon
    python -m us_polybench.build labels.housing zcta-conus-s0 --eligible  # the task's draw set

1. **Atom values**: per ZCTA, the share of its housing units that are single-family detached
   (B25024: 1-unit detached over all units), built before 1960 (B25034: 1959 or earlier), and
   built in 2000 or later (B25034); its housing units (B25034's total) are its weight.
2. **Atom ranks**: every ZCTA's national rank of each share, weighted by housing units.
3. **Labels**: per pool polygon, the mean, SD, and 10th and 90th percentiles of its homes' ranks,
   eligible where ZCTAs with homes and data cover `COVERAGE_THRESHOLD` of its land (SD and
   quantiles also need 20 ZCTAs), as census's.
4. **Eligible** (`--eligible`): every mean labelled, and the SD and percentiles too in census's
   `SPREAD_BANDS`.

Inputs: raw/acs/acsdt5y2022-b25024.dat and -b25034.dat, the ZIP inventory. Output:
labels/housing/<bank>.parquet and .json; --eligible: splits/<bank>/housing/eligible.parquet.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import inventory, paths
from us_polybench.build.labels.census import task_eligible, write_eligible, write_labels
from us_polybench.build.labels.distribution import (
    COVERAGE_THRESHOLD,
    distribution_labels,
    national_rank,
)
from us_polybench.build.labels.template import pool_table

NAME = "housing"
ACS = "acsdt5y2022-{table}.dat"  # under raw/acs
ZCTA_PREFIX = "860Z200US"  # the summary files' GEO_ID of a ZCTA
BUILT = "B25034"  # year structure built: E001 all units, E002-E011 newest to oldest decade
UNITS = "B25024"  # units in structure: E001 all units, E002 1-unit detached
SHARES = {
    "detached": (UNITS, ["E002"]),
    "built_before_1960": (BUILT, ["E009", "E010", "E011"]),  # 1950s, 1940s, 1939 or earlier
    "built_since_2000": (BUILT, ["E002", "E003", "E004"]),  # 2020 on, 2010s, 2000s
}


def acs_table(table: str) -> pd.DataFrame:
    """One ACS summary table's ZCTA rows, indexed by ZCTA code, estimates only."""
    path = paths.raw("acs", ACS.format(table=table.lower()))
    raw = pd.read_csv(path, sep="|", dtype={"GEO_ID": str})
    raw = raw[raw.GEO_ID.str.startswith(ZCTA_PREFIX)]
    estimates = [c for c in raw if c.startswith(f"{table}_E")]
    out = raw[estimates].apply(pd.to_numeric, errors="coerce")
    out.columns = [c.removeprefix(f"{table}_") for c in estimates]
    out.index = raw.GEO_ID.str.removeprefix(ZCTA_PREFIX)
    return out


def housing_atoms(zctas: pd.DataFrame) -> pd.DataFrame:
    """One row per inventory atom: land area, housing units (`weight`), and each share."""
    tables = {table: acs_table(table) for table in (BUILT, UNITS)}
    ids = zctas.atom_id.astype(str)
    atoms = zctas[["atom_id", "land_area_km2"]].copy()
    atoms["weight"] = tables[BUILT].E001.reindex(ids).to_numpy(np.float64)
    for name, (table, columns) in SHARES.items():
        t = tables[table]
        total = t.E001.where(t.E001 > 0)
        atoms[name] = (t[columns].sum(axis=1) / total).reindex(ids).to_numpy(np.float64)
    return atoms


def housing_labels(pool: pd.DataFrame) -> pd.DataFrame:
    """The pool's housing labels: each share's homes' rank distribution per polygon."""
    atoms = housing_atoms(inventory.atoms("zcta"))
    homes = np.nan_to_num(atoms.weight.to_numpy(np.float64), nan=0.0)
    ranks = {name: national_rank(atoms[name].to_numpy(np.float64), homes) for name in SHARES}
    land = atoms.land_area_km2.to_numpy(np.float64)
    columns = distribution_labels(pool, ranks, homes, land, COVERAGE_THRESHOLD)
    return pd.concat([pool[["polygon_id", "size_band"]], pd.DataFrame(columns)], axis=1)


def main(argv=None) -> None:
    """A ZIP bank's housing labels, or the task's eligible polygons."""
    parser = argparse.ArgumentParser(prog="labels.housing", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="a ZIP bank, e.g. zcta-conus-s0")
    parser.add_argument("--eligible", action="store_true", help="write the task's draw set")
    args = parser.parse_args(argv)
    if args.eligible:
        write_eligible(args.bank, NAME, task_eligible(args.bank, NAME))
        return
    started = time.time()
    labels = housing_labels(pool_table(args.bank))
    write_labels(data.root() / "labels", NAME, args.bank, labels, started)


if __name__ == "__main__":
    main()
