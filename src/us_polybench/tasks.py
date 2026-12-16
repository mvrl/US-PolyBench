"""Task definitions: polygon sets, label tables, splits, and controls.

Each task is scored across 30 evaluations: 3 polygon draws (`SEEDS`), 2 spatial block holdout
scales (`10` and `20` degrees), and 5 folds (`FOLDS`). Each target is `<variable>_<statistic>`
(mean, std, 10th, or 90th percentile over residents, homes, forest, or cropland). All statistics
of a variable are probed together so adaptive pooling learns one weight vector per variable.

Tasks with `controls` (`forest`, `slope`, `crop_yields`) also probe an unscored full-polygon
control target alongside the main task to check whether adaptive methods focus on the relevant
subset of each polygon rather than the entire area.
"""

from __future__ import annotations

from dataclasses import dataclass

SEEDS = (0, 1, 2)
SCALES = (10, 20)  # degrees: the grid cells dealt to the folds
FOLDS = (0, 1, 2, 3, 4)
STATISTICS = ("mean", "sd", "p10", "p90")  # a target is <variable>_<statistic>
SIZE_BANDS = {  # name: (low, high) km^2
    "lt_1k": (100.0, 1_000.0), "1k_10k": (1_000.0, 10_000.0),
    "10k_100k": (10_000.0, 100_000.0), "ge_100k": (100_000.0, 1_000_000.0),
}  # fmt: skip
SUB_BINS = 4  # quarter decades of area within a band: the cells tuning weighs equally


@dataclass(frozen=True)
class Task:
    """A question over a bank's polygons: its label table, the splits it is drawn on, which of
    the table's targets it asks (those starting with `prefix`), and its controls."""

    bank: str  # the bank without its seed: "zcta-conus" or "county"
    labels: str
    splits: str
    prefix: str = ""
    chunks: int = 1  # runs an evaluation can be split into, by variable
    controls: tuple[str, ...] = ()


TASKS = {
    # Each label is a national rank (`labels.distribution`): a polygon's people, homes, forest, or
    # cropland ranked against the country's, then the mean, SD, and 10th and 90th percentiles.
    # Median household income, home value, and population density by ZCTA (PDFM's CONUS records),
    # over the polygon's people
    "census": Task("zcta-conus", "census", "census", chunks=3),
    # PDFM's health rates by ZCTA (CDC PLACES), over the polygon's people
    "health": Task("zcta-conus", "pdfm_health", "pdfm_health", chunks=7),
    # ACS 2018-2022 by ZCTA, over the polygon's homes: detached, built before 1960, since 2000
    "housing": Task("zcta-conus", "housing", "housing", chunks=3),
    # FIA plots, over the polygon's forest: live basal area and stand age per forested acre;
    # control: basal area over all land
    "forest": Task("zcta-conus", "forest", "lcmap_lcc", chunks=3, controls=("land_ba",)),
    # FIA site class (wood the forest can grow per acre and year), on forest's splits
    "forest_site": Task("zcta-conus", "forest_site", "lcmap_lcc"),
    # Copernicus GLO-30 slope over the polygon's cropland (2021 CDL); control: over all its land
    "slope": Task("zcta-conus", "terrain", "slope", "slope_", chunks=2, controls=("slope_land",)),
    # Census of Agriculture 2017 and 2022 yields by county, over the polygon's harvested acres,
    # each crop on its own splits; control: the same ranks weighted by land
    **{f"{crop}_census": Task("county", "census_yields", f"{crop}_census", f"{crop}_", chunks=2,
                              controls=(f"{crop}_yieldarea",))
       for crop in ("corn", "soybeans", "winter_wheat")},
}  # fmt: skip
# Tasks reported as one: each evaluation's score is the mean over all of their targets.
GROUPS = {"crop_yields": tuple(f"{crop}_census" for crop in ("corn", "soybeans", "winter_wheat"))}
PAPER = ("census", "health", "housing", "forest", "forest_site", "slope", "crop_yields")


def variable_of(target: str) -> str:
    """The variable a target is a statistic of (the target itself if it is none)."""
    stem, _, statistic = target.rpartition("_")
    return stem if stem and statistic in STATISTICS else target


def bank_of(task: str, seed: int) -> str:
    """The bank a task's evaluations of this seed run on."""
    return f"{TASKS[task].bank}-s{seed}"


def expand(names) -> list[str]:
    """Task names with each group replaced by its members."""
    return [t for name in names for t in GROUPS.get(name, (name,))]
