"""The atoms polygons are built from: their land, internal points, outlines, and shared borders.

    python -m us_polybench.build inventory zcta      # -> inventory/zcta/
    python -m us_polybench.build inventory county    # -> inventory/county/

Two inventories of the contiguous US, each written to `<data root>/inventory/<name>/`:

- `zcta`: the 2023 TIGER/Line ZIP Code Tabulation Areas with land, in the archive's order: internal
  point, land and water area, and each of `folds.SCALES_DEGREES`'s grid cell and fold (dealt with
  `folds.SEED`); neighbours sharing a border, from the archive's own outlines (NAD83); outlines in
  EPSG:4326, made valid. Banks on it keep the lower 48 and DC (`REGIONS["conus"]`).
- `county`: the 2020 TIGER/Line counties of the lower 48 and DC with land, sorted by GEOID: name,
  internal point, land and water area; outlines in EPSG:4326, made valid, and neighbours sharing
  a border of positive length (the same rule, `adjacency.rook_adjacency`).

Files: `atoms.parquet` (atom_id, lat, lon, land_area_km2, water_area_km2, ..., outline_area_km2:
the Equal Earth area of the atom's written outline, its parts summed, as the benchmark's methods
measure a polygon), `shapes.parquet` (atom_id, wkb), `adjacency.npz` (the graph, CSR). Folds are
dealt per evaluation (`splits`), so the atoms are the same for every split seed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import paths
from us_polybench.build.adjacency import Adjacency, rook_adjacency
from us_polybench.build.folds import SCALES_DEGREES, SEED, cell_folds, cell_ids

ZCTA_TIGER = ("tiger", "tl_2023_us_zcta520.zip")  # under the raw folder
COUNTY_TIGER = ("tiger", "tl_2020_us_county.zip")
NOT_LOWER_48 = {"02", "15", "60", "66", "69", "72", "78"}  # Alaska, Hawaii, territories (STATEFP)
REGIONS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "conus": lambda t: t.lat.between(24.0, 50.0) & t.lon.between(-125.0, -66.0),  # lower 48, DC
}
INVENTORIES = ("zcta", "county")


def folder(inventory: str):
    """The folder of an inventory."""
    if inventory not in INVENTORIES:
        raise ValueError(f"unknown inventory {inventory!r}; one of {INVENTORIES}")
    return data.root() / "inventory" / inventory


def atoms(inventory: str) -> pd.DataFrame:
    """The inventory's atom table, in atom order (read afresh: builders may change it)."""
    return pd.read_parquet(folder(inventory) / "atoms.parquet")


def adjacency(inventory: str) -> Adjacency:
    """The inventory's graph of atoms sharing a border."""
    return Adjacency.load(folder(inventory) / "adjacency.npz")


def shapes(inventory: str) -> np.ndarray:
    """The atoms' outlines (shapely, EPSG:4326), in atom order."""
    import shapely

    return shapely.from_wkb(pd.read_parquet(folder(inventory) / "shapes.parquet").wkb.to_numpy())


def region_mask(table: pd.DataFrame, region: str) -> np.ndarray:
    """(atoms,) which atoms lie in a region."""
    if region not in REGIONS:
        raise KeyError(f"unknown region {region!r}; one of {sorted(REGIONS)}")
    return REGIONS[region](table).to_numpy()


# --- ZIP codes -------------------------------------------------------------------------------


def zcta_atoms(tiger) -> pd.DataFrame:
    """The ZCTAs with land, from the TIGER/Line table: internal point, land and water area, and
    each scale's grid cell and fold, in archive order."""
    if tiger.GEOID20.duplicated().any():
        raise ValueError("TIGER ZCTAs: duplicate ZCTA ids")
    table = pd.DataFrame({
        "atom_id": tiger.GEOID20.astype(str),
        "lat": pd.to_numeric(tiger.INTPTLAT20).to_numpy(np.float64),
        "lon": pd.to_numeric(tiger.INTPTLON20).to_numpy(np.float64),
        "land_area_km2": pd.to_numeric(tiger.ALAND20).to_numpy(np.float64) / 1e6,
        "water_area_km2": pd.to_numeric(tiger.AWATER20).to_numpy(np.float64) / 1e6,
    })  # fmt: skip
    if (table.land_area_km2 <= 0).any():
        raise ValueError("TIGER ZCTAs: a ZCTA has no land area")
    for width in SCALES_DEGREES:
        cells = cell_ids(table.lat.to_numpy(), table.lon.to_numpy(), width)
        table[f"cell_{width:g}deg"] = cells
        table[f"fold_{width:g}deg"] = cell_folds(cells, SEED).astype(np.int8)
    return table


def build_zcta() -> None:
    """Write the ZIP-code inventory: shared borders (on the archive's outlines), outlines in
    EPSG:4326 (made valid), and the atom table."""
    import geopandas as gpd
    import shapely

    tiger = gpd.read_file(f"zip://{paths.raw(*ZCTA_TIGER)}")
    table = zcta_atoms(tiger)
    outline = tiger.set_index(tiger.GEOID20.astype(str)).geometry.reindex(table.atom_id)
    if pd.isna(outline.to_numpy()).any():
        raise ValueError("TIGER ZCTAs: an inventory ZCTA has no outline")
    folder("zcta").mkdir(parents=True, exist_ok=True)
    rook_adjacency(outline.to_numpy()).save(folder("zcta") / "adjacency.npz")
    wgs84 = tiger.to_crs("EPSG:4326").set_index("GEOID20").geometry.reindex(table.atom_id)
    write_shapes("zcta", table.atom_id, shapely.make_valid(wgs84.to_numpy()))
    write_atoms("zcta", table)


# --- Counties --------------------------------------------------------------------------------


def counties():
    """The lower 48's counties with land (geopandas, EPSG:4326, made valid), sorted by GEOID."""
    import geopandas as gpd
    import shapely

    table = gpd.read_file(f"zip://{paths.raw(*COUNTY_TIGER)}")
    table = table[~table.STATEFP.isin(NOT_LOWER_48) & (table.ALAND.astype(float) > 0)]
    if table.GEOID.duplicated().any():
        raise ValueError("TIGER counties: duplicate county ids")
    table = table.sort_values("GEOID").reset_index(drop=True)
    return table.set_geometry(shapely.make_valid(table.to_crs("EPSG:4326").geometry.to_numpy()))


def build_county() -> None:
    """Write the county inventory: shared borders, outlines, atom table."""
    table = counties()
    folder("county").mkdir(parents=True, exist_ok=True)
    rook_adjacency(table.geometry.to_numpy()).save(folder("county") / "adjacency.npz")
    write_shapes("county", table.GEOID.astype(str), table.geometry.to_numpy())
    write_atoms("county", pd.DataFrame({
        "atom_id": table.GEOID.astype(str), "name": table.NAMELSAD,
        "lat": pd.to_numeric(table.INTPTLAT).to_numpy(np.float64),
        "lon": pd.to_numeric(table.INTPTLON).to_numpy(np.float64),
        "land_area_km2": table.ALAND.astype(float).to_numpy() / 1e6,
        "water_area_km2": table.AWATER.astype(float).to_numpy() / 1e6,
    }))  # fmt: skip


# --- Files -----------------------------------------------------------------------------------


def write_shapes(inventory: str, atom_id: pd.Series, outline: np.ndarray) -> None:
    """The outlines as WKB, with their atom ids."""
    import shapely

    frame = pd.DataFrame({"atom_id": atom_id.to_numpy(), "wkb": shapely.to_wkb(outline)})
    frame.to_parquet(folder(inventory) / "shapes.parquet", index=False)


def outline_areas(outlines: np.ndarray) -> np.ndarray:
    """(atoms,) each outline's Equal Earth area (km^2), its parts summed in order."""
    from us_polybench.points import parts_table

    table = parts_table(outlines)
    starts, stops = table["start"], table["stop"]
    return np.array([table["area"][a:b].sum() for a, b in zip(starts, stops, strict=True)])


def write_atoms(inventory: str, table: pd.DataFrame) -> None:
    """The atom table, with each atom's outline area from the outlines just written (written last,
    so its presence marks a complete inventory)."""
    table = table.assign(outline_area_km2=outline_areas(shapes(inventory)))
    table.to_parquet(folder(inventory) / "atoms.parquet", index=False)


def main(argv=None) -> None:
    """Build one inventory."""
    parser = argparse.ArgumentParser(prog="inventory", description=__doc__.split("\n")[0])
    parser.add_argument("inventory", choices=INVENTORIES)
    args = parser.parse_args(argv)
    {"zcta": build_zcta, "county": build_county}[args.inventory]()


if __name__ == "__main__":
    main()
