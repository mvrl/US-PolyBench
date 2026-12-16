"""Forest structure per forested acre on the ZIP-code banks, from USDA Forest Inventory and Analysis
(FIA) field plots: census's template over plot conditions instead of ZIP codes (the `forest` task).

    python -m us_polybench.build labels.forest zcta-conus-s0         # -> labels/forest/<bank>
    python -m us_polybench.build labels.forest zcta-conus-s0 --site  # -> labels/forest_site/<bank>

1. **Plots**: FIA's national plot table; each plot location's latest measurement in `YEARS`
   (contiguous US), at its public coordinates (shifted up to about 1.6 km for privacy), placed in a
   ZCTA by the ZCTA atom raster (`atomraster`) and so in every polygon holding that ZCTA.
2. **Forest conditions**: the condition table's accessible forest (COND_STATUS_CD 1), each weighted
   by its share of the plot (CONDPROP_UNADJ): its forested acres, as people are for census.
3. **Labels**, `forest_ba` (live basal area, ft^2 per acre, measured by the crews) and
   `forest_age` (stand age, years): national ranks weighted by forested share, equal values
   sharing their midpoint rank (`template.value_rank`: tied conditions are not ordered by the
   table's rows); mean and SD (exact) and p10, p90 (to 1/`RANK_BINS`) of a polygon's forested
   acres' ranks (`template`). A polygon is scored with at least `MIN_CONDITIONS` forest conditions
   for the mean and 20 (the template's rule) for the spread statistics.
4. **Site productivity** (`--site`, the `forest_site` task, its own label set on the forest task's
   splits): FIA's site class (SITECLCD 1-7, from 225+ down to 0-19 ft^3 of wood per acre per
   year), the forest conditions' template as above (classes are ordinal: ranks need no class
   values, and a class's conditions share one rank), with at least `MIN_CONDITIONS` classed
   conditions for the mean.
5. **Control** `land_ba`: live basal area per acre of all land (each sampled plot's forest basal
   area times its forested share, non-forest counting zero), plots weighted equally, as an area
   average; on the same polygons.

Inputs: raw/fia/ENTIRE_PLOT.csv and ENTIRE_COND.csv, the ZCTA atom raster. Both tasks draw their
splits among the polygons `lcmap_lcc` labels (`fractions`).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import inventory, paths
from us_polybench.build.labels.atomraster import AtomLookup
from us_polybench.build.labels.distribution import MINIMUM_ATOMS_SPREAD
from us_polybench.build.labels.template import (
    membership,
    polygon_stats,
    pool_table,
    rank_sums,
    value_rank,
)

YEARS = (2012, 2021)  # a plot's latest measurement up to the CDL's year, within one full cycle
MIN_CONDITIONS = 10
NOT_CONUS = {2, 15, 60, 64, 66, 68, 69, 70, 72, 74, 78}  # Alaska, Hawaii, territories (STATECD)
PLOT_COLUMNS = ["CN", "STATECD", "UNITCD", "COUNTYCD", "PLOT", "MEASYEAR", "PLOT_STATUS_CD", "LAT",
                "LON"]  # fmt: skip
COND_COLUMNS = ["PLT_CN", "COND_STATUS_CD", "CONDPROP_UNADJ", "BALIVE", "STDAGE", "SITECLCD"]
SITE_CLASSES = 7  # SITECLCD 1 (most productive) to 7
METRICS = ("mean", "sd", "p10", "p90")


def plots() -> pd.DataFrame:
    """Each plot location's latest sampled measurement in YEARS, with its ZCTA."""
    path = paths.raw("fia", "ENTIRE_PLOT.csv")
    p = pd.read_csv(path, usecols=PLOT_COLUMNS, dtype={"CN": str})
    p = p[~p.STATECD.isin(NOT_CONUS) & p.MEASYEAR.between(*YEARS) & p.PLOT_STATUS_CD.isin([1, 2])]
    p = p.sort_values("MEASYEAR").drop_duplicates(["STATECD", "UNITCD", "COUNTYCD", "PLOT"],
                                                  keep="last")  # fmt: skip
    p["atom"] = AtomLookup("zcta")(p.LON.to_numpy(), p.LAT.to_numpy())
    return p[p.atom >= 0].reset_index(drop=True)


def conditions(plot: pd.DataFrame) -> pd.DataFrame:
    """The plots' accessible forest conditions with their forested share and attributes."""
    path = paths.raw("fia", "ENTIRE_COND.csv")
    c = pd.read_csv(path, usecols=COND_COLUMNS, dtype={"PLT_CN": str})
    c = c[c.COND_STATUS_CD.eq(1) & c.CONDPROP_UNADJ.gt(0) & c.PLT_CN.isin(plot.CN)]
    c = c.merge(plot[["CN", "atom"]], left_on="PLT_CN", right_on="CN")
    c["STDAGE"] = c.STDAGE.where(c.STDAGE.between(1, 998))
    c["site"] = SITE_CLASSES + 1 - c.SITECLCD.where(c.SITECLCD.between(1, SITE_CLASSES))
    return c.reset_index(drop=True)


def units(plot: pd.DataFrame, cond: pd.DataFrame) -> dict[str, tuple]:
    """Each variable's (atom, value, weight) per unit: forest conditions by forested share, and
    plots equally for the control."""
    weight = cond.CONDPROP_UNADJ.to_numpy(np.float64)
    land_ba = (cond.BALIVE.fillna(0) * cond.CONDPROP_UNADJ).groupby(cond.CN).sum()
    plot_value = plot.CN.map(land_ba).fillna(0.0).to_numpy()  # non-forest plots: zero
    return {"forest_ba": (cond.atom.to_numpy(), cond.BALIVE.to_numpy(np.float64), weight),
            "forest_age": (cond.atom.to_numpy(), cond.STDAGE.to_numpy(np.float64), weight),
            "land_ba": (plot.atom.to_numpy(), plot_value, np.ones(len(plot)))}  # fmt: skip


def unit_stats(members, atom, value, weight, atoms: int) -> dict[str, np.ndarray]:
    """Per polygon, the statistics of its units' national ranks."""
    rank = value_rank(value, weight)
    return polygon_stats(members, *rank_sums(atom, rank, weight, atoms))


def labels(bank: str) -> pd.DataFrame:
    """Every pool polygon's forest labels and the basal-area control."""
    plot = plots()
    found = units(plot, conditions(plot))
    atoms = len(inventory.atoms("zcta"))
    pool = pool_table(bank)
    members = membership(pool, atoms)
    stats, counts = {}, {}
    for name, (atom, value, weight) in found.items():
        stats[name] = unit_stats(members, atom, value, weight, atoms)
        counts[name] = members @ np.bincount(atom, minlength=atoms)
    columns = {}
    for metric in METRICS:
        need = MIN_CONDITIONS if metric == "mean" else MINIMUM_ATOMS_SPREAD
        enough = counts["forest_ba"] >= need
        for name in found:
            value = stats[name][metric]
            ok = enough & np.isfinite(value) & np.isfinite(stats["forest_ba"][metric])
            columns[f"label__{name}_{metric}"] = np.where(ok, value, np.nan)
            columns[f"eligible__{name}_{metric}"] = ok
    return pd.concat([pool[["polygon_id", "size_band"]], pd.DataFrame(columns)], axis=1)


def site_labels(bank: str) -> pd.DataFrame:
    """Every pool polygon's site-productivity labels (`forest_site_*`)."""
    cond = conditions(plots())
    atom, value = cond.atom.to_numpy(), cond.site.to_numpy(np.float64)
    weight, atoms = cond.CONDPROP_UNADJ.to_numpy(np.float64), len(inventory.atoms("zcta"))
    pool = pool_table(bank)
    members = membership(pool, atoms)
    stats = unit_stats(members, atom, value, weight, atoms)
    counts = members @ np.bincount(atom[np.isfinite(value)], minlength=atoms)
    out = pool[["polygon_id", "size_band"]].copy()
    for metric in METRICS:
        need = MIN_CONDITIONS if metric == "mean" else MINIMUM_ATOMS_SPREAD
        ok = (counts >= need) & np.isfinite(stats[metric])
        out[f"label__forest_site_{metric}"] = np.where(ok, stats[metric], np.nan)
        out[f"eligible__forest_site_{metric}"] = ok
    return out


def main(argv=None) -> None:
    """Write a ZIP bank's forest labels, or its site-productivity labels."""
    parser = argparse.ArgumentParser(prog="labels.forest", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="a ZIP bank, e.g. zcta-conus-s0")
    parser.add_argument("--site", action="store_true", help="site productivity (`forest_site`)")
    args = parser.parse_args(argv)
    out = data.label_path("forest_site" if args.site else "forest", args.bank)
    out.parent.mkdir(parents=True, exist_ok=True)
    (site_labels if args.site else labels)(args.bank).to_parquet(out, index=False)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
