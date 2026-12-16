"""Crop yields per harvested acre on the county banks, from the Census of Agriculture (2017, 2022):
each county's yield is its production over its harvested acres in the two census years together, so
no county value is broadcast or split (the `<crop>_census` tasks).

    python -m us_polybench.build labels.yields county-s0   # -> labels/census_yields/<bank>.parquet
                                                           #    and each paper crop's draw set

1. **Per county** (`census_table`), NASS's Quick Stats (qs.crops), the Census rows: a county's
   yield needs its production and harvested acres both reported in at least one of `YEARS` (the
   Census counts every farm, so it reports far more counties than the yearly survey, but withholds
   values, "(D)", that would identify a farm); its acres are their mean over those years.
2. **Labels**, census's template (`distribution_labels`) with counties as atoms and harvested acres
   as their weight: national ranks weighted by acres, mean, SD, p10, p90 of a polygon's acres'
   ranks. A polygon is scored where counties with a yield hold `COVERAGE_THRESHOLD` of its
   harvested acres and the crop covers at least `MIN_CROP_SHARE` of its land; SD and quantiles need
   20 counties (the template's rule). Control `<crop>_yieldarea_*`: the same ranks weighted by land
   area, on the same polygons.
3. **Eligible**: per paper crop, the polygons scored for its mean, the set its task's splits
   (`<crop>_census`) are drawn among.

Every crop of `CROPS` is labelled; the paper's tasks ask corn, soybeans, and winter wheat
(`tasks.GROUPS["crop_yields"]`): the others reach the 1% share on too few polygons, and cotton's
spread too few counties. Input: raw/nass/<NASS_FILE>, the county inventory.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from us_polybench import data, tasks
from us_polybench.build import inventory, paths
from us_polybench.build.labels.census import write_eligible
from us_polybench.build.labels.distribution import (
    COVERAGE_THRESHOLD,
    distribution_labels,
    national_rank,
)
from us_polybench.build.labels.template import pool_table

NASS_FILE = "qs.crops_20261031.txt.gz"  # Quick Stats' bulk crops file of 2026-10-31
NASS_COLUMNS = ["SOURCE_DESC", "SHORT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC", "STATE_FIPS_CODE",
                "COUNTY_CODE", "YEAR", "VALUE"]  # fmt: skip
CROPS = {  # crop -> (harvested acres, production) in NASS's short descriptions
    "corn": ("CORN, GRAIN - ACRES HARVESTED", "CORN, GRAIN - PRODUCTION, MEASURED IN BU"),
    "soybeans": ("SOYBEANS - ACRES HARVESTED", "SOYBEANS - PRODUCTION, MEASURED IN BU"),
    "winter_wheat": ("WHEAT, WINTER - ACRES HARVESTED",
                     "WHEAT, WINTER - PRODUCTION, MEASURED IN BU"),
    "oats": ("OATS - ACRES HARVESTED", "OATS - PRODUCTION, MEASURED IN BU"),
    "sorghum": ("SORGHUM, GRAIN - ACRES HARVESTED", "SORGHUM, GRAIN - PRODUCTION, MEASURED IN BU"),
    "barley": ("BARLEY - ACRES HARVESTED", "BARLEY - PRODUCTION, MEASURED IN BU"),
    "cotton": ("COTTON - ACRES HARVESTED",
               "COTTON - PRODUCTION, MEASURED IN BALES"),  # all cotton (the Census's)
    "hay": ("HAY - ACRES HARVESTED", "HAY - PRODUCTION, MEASURED IN TONS"),
}  # fmt: skip
PAPER_CROPS = tuple(task.removesuffix("_census") for task in tasks.GROUPS["crop_yields"])
YEARS = ("2017", "2022")
MIN_CROP_SHARE = 0.01  # chosen before any result
ACRE_KM2 = 0.0040468564224
METRICS = ("mean", "sd", "p10", "p90")


def census_rows() -> pd.DataFrame:
    """NASS's county Census rows of `CROPS` in `YEARS` (not its "other (combined) counties")."""
    wanted = {short for pair in CROPS.values() for short in pair}
    keep = []
    for chunk in pd.read_csv(paths.raw("nass", NASS_FILE), sep="\t", dtype=str,
                             chunksize=2_000_000, usecols=NASS_COLUMNS):  # fmt: skip
        keep.append(chunk[chunk.SHORT_DESC.isin(wanted) & chunk.AGG_LEVEL_DESC.eq("COUNTY")
                          & chunk.SOURCE_DESC.eq("CENSUS") & chunk.DOMAIN_DESC.eq("TOTAL")
                          & chunk.YEAR.isin(YEARS) & ~chunk.COUNTY_CODE.eq("998")])  # fmt: skip
    return pd.concat(keep)


def census_table() -> pd.DataFrame:
    """(county FIPS) x [<crop>_yield, <crop>_acres]: production over acres summed over the Census
    years with both reported; acres their mean."""
    wanted = {short: (crop, kind) for crop, pair in CROPS.items()
              for kind, short in zip(("acres", "production"), pair, strict=True)}  # fmt: skip
    rows = census_rows()
    rows["crop"], rows["kind"] = zip(*rows.SHORT_DESC.map(wanted), strict=True)
    rows["fips"] = rows.STATE_FIPS_CODE.str.zfill(2) + rows.COUNTY_CODE.str.zfill(3)
    rows["value"] = pd.to_numeric(rows.VALUE.str.replace(",", ""), errors="coerce")  # "(D)": NaN
    wide = rows.pivot_table(index=["fips", "crop", "YEAR"], columns="kind", values="value",
                            aggfunc="first")  # fmt: skip
    wide = wide.dropna().query("acres > 0")
    sums = wide.groupby(["fips", "crop"]).agg(production=("production", "sum"),
                                              acres=("acres", "sum"), years=("acres", "size"))
    table = pd.DataFrame({"yield": sums.production / sums.acres, "acres": sums.acres / sums.years})
    table = table.unstack("crop")
    return table.set_axis([f"{crop}_{kind}" for kind, crop in table.columns], axis=1)


def crop_labels(pool: pd.DataFrame, table: pd.DataFrame, land: np.ndarray, crop: str) -> dict:
    """One crop's label and eligible columns (and its control's), on the same polygons."""
    acres = np.nan_to_num(table[f"{crop}_acres"].to_numpy()) * ACRE_KM2  # km^2 harvested
    rank = national_rank(table[f"{crop}_yield"].to_numpy(), acres)
    polygon_land = pool.member_indices.map(lambda m: land[m].sum()).to_numpy()
    enough = pool.member_indices.map(lambda m: acres[m].sum()).to_numpy() >= (
        MIN_CROP_SHARE * polygon_land)
    asked = distribution_labels(pool, {f"{crop}_yield": rank}, acres, acres, COVERAGE_THRESHOLD)
    has_value = np.where(np.isfinite(rank), land, 0.0)
    control = distribution_labels(pool, {f"{crop}_yieldarea": rank}, has_value, has_value,
                                  COVERAGE_THRESHOLD)  # fmt: skip
    columns = {}
    for metric in METRICS:
        ok = asked[f"eligible__{crop}_yield_{metric}"] & enough
        ok &= control[f"eligible__{crop}_yieldarea_{metric}"]
        for name, found in ((f"{crop}_yield_{metric}", asked),
                            (f"{crop}_yieldarea_{metric}", control)):  # fmt: skip
            columns[f"label__{name}"] = np.where(ok, found[f"label__{name}"], np.nan)
            columns[f"eligible__{name}"] = ok
    return columns


def labels(bank: str) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Every pool polygon's labels and controls, and per crop the polygons eligible for its mean."""
    atoms = inventory.atoms("county")
    land = atoms.land_area_km2.to_numpy(np.float64)
    table = census_table().reindex(atoms.atom_id.to_numpy())
    pool = pool_table(bank)
    columns, eligible = {}, {}
    for crop in CROPS:
        columns |= crop_labels(pool, table, land, crop)
        eligible[crop] = pool.polygon_id[columns[f"eligible__{crop}_yield_mean"]]
        print(f"{crop}: polygons scored (mean) {eligible[crop].size / len(pool):.1%}", flush=True)
    return pd.concat([pool[["polygon_id", "size_band"]], pd.DataFrame(columns)], axis=1), eligible


def main(argv=None) -> None:
    """Write a county bank's yield labels and each paper crop's eligible polygons."""
    parser = argparse.ArgumentParser(prog="labels.yields", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="a county bank, e.g. county-s0")
    args = parser.parse_args(argv)
    table, eligible = labels(args.bank)
    out = data.label_path("census_yields", args.bank)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    for crop in PAPER_CROPS:
        write_eligible(args.bank, f"{crop}_census", eligible[crop].to_frame())
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
