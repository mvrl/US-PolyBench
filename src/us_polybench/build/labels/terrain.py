"""Terrain on cropland on the ZIP-code banks: slope and elevation from the Copernicus GLO-30
elevation model (1 arc-second, about 30 m), asked over each polygon's cropland (2021 CDL), with the
same over all its land as control (the `slope` task: `slope_crop_*`, control `slope_land_*`).

    python -m us_polybench.build labels.terrain slope --task K   # tiles K, K+TASKS, ...
    python -m us_polybench.build labels.terrain areas --task K   # rows of the CDL grid
    python -m us_polybench.build labels.terrain reduce           # -> areas-<variable>.npz
    python -m us_polybench.build labels.terrain labels zcta-conus-s0    # -> labels/terrain/<bank>
    python -m us_polybench.build labels.terrain eligible zcta-conus-s0  # -> the slope draw set

1. **Slope** (`slope`): per tile, Horn's method on the 3 x 3 neighbourhood with each row's true
   east-west spacing (cos latitude) and the north-south spacing, in degrees; the tile's edge
   pixels from their nearest interior neighbour's gradient (tiles are read alone). The tiles are
   those of `TILE_LIST` (1 x 1 degree, the contiguous US), under raw/copdem30/.
2. **Areas** (`areas`, `reduce`): every 30 m pixel of the CDL grid (EPSG:5070) with CDL data, its
   ZCTA (its centre in the ZCTA atom raster, `atomraster`), its cover (`COVERS`: cropland,
   wetland, other), and the slope and elevation of the 1" cell holding its centre; areas summed per
   (ZCTA, cover, value bin): slope in `SLOPE_BIN` degrees, elevation in `ELEVATION_BIN` metres.
   Pixels are 900 m^2 (Albers equal area). Kept under work/terrain/.
3. **Labels** (`labels`), census's template with acres in place of people (`template`): each
   variable's national rank (a bin's value its centre; equal values share their midpoint),
   weighted by the cropland's acres for `<variable>_crop_*` and by all acres for the control
   `<variable>_land_*`; per polygon (its ZCTAs' acres summed) the mean and SD (exact) and p10, p90
   (to 1/`RANK_BINS`) of its acres' ranks. Scored where cropland covers at least `MIN_SHARE` of the
   polygon's mapped land and the variable is known on at least `MIN_KNOWN` of the acres asked
   about; the control on the same polygons, so the two differ only in the land.
4. **Eligible** (`eligible`): the polygons scored for slope on cropland's mean, the set the slope
   task's splits are drawn among.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import inventory, paths
from us_polybench.build.labels.atomraster import AtomLookup
from us_polybench.build.labels.census import write_eligible
from us_polybench.build.labels.template import (
    membership,
    polygon_stats,
    pool_table,
    rank_sums,
    value_rank,
)

TILE_LIST = Path(__file__).resolve().parents[1] / "copdem30_tiles.txt"  # the GLO-30 tiles used
CDL = ("cdl", "2021_30m_cdls.tif")  # under the raw folder
COVERS = np.zeros(256, np.int64)  # CDL code -> 1 cropland (crops, fallow), 2 wetland, 0 other
COVERS[[*range(1, 61), *range(66, 81), *range(204, 255), 61]] = 1  # crops resume at 204
COVERS[[190, 195]] = 2  # woody, herbaceous wetlands
CROPLAND = 1
EARTH_RADIUS_M = 6_371_008.8
SLOPE_BIN, ELEVATION_BIN, ELEVATION_LOW = 0.1, 2.0, -100.0  # degrees; metres, from -100 m
BINS = {"slope": (0.0, SLOPE_BIN), "elevation": (ELEVATION_LOW, ELEVATION_BIN)}  # (low, width)
TASKS, BAND_ROWS = 95, 256  # CDL rows read at once (about 2 GB of arrays)
PIXEL_KM2 = 900e-6
MIN_SHARE = 0.05  # cropland's least share of a polygon's mapped land
MIN_KNOWN = 0.9  # the variable's least coverage of the acres asked about
METRICS = ("mean", "sd", "p10", "p90")
SPLIT = "slope"  # the task whose draw set `eligible` writes


def slopes_folder() -> Path:
    """Step 1's tiles."""
    return paths.work("terrain", "slope")


def inputs_folder() -> Path:
    """Step 2's areas."""
    return paths.work("terrain", "inputs")


# --- 1. Slope ---


def horn_slope(z: np.ndarray, lat_top: float, step_deg: float) -> np.ndarray:
    """(rows, cols) slope in degrees of a geographic grid whose first row's centre is at
    `lat_top`."""
    p = np.pad(z.astype(np.float64), 1, mode="edge")
    lat = np.deg2rad(lat_top - step_deg * np.arange(z.shape[0]))[:, None]
    dx = EARTH_RADIUS_M * np.cos(lat) * np.deg2rad(step_deg)
    dy = EARTH_RADIUS_M * np.deg2rad(step_deg)
    gx = ((p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:])
          - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])) / (8 * dx)  # fmt: skip
    gy = ((p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
          - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])) / (8 * dy)  # fmt: skip
    return np.rad2deg(np.arctan(np.hypot(gx, gy)))


def dem_tiles() -> list[Path]:
    """The elevation tiles of `TILE_LIST` under raw/copdem30/, sorted by name."""
    names = TILE_LIST.read_text().split()
    tiles = sorted(paths.raw("copdem30", f"{name}.tif") for name in names)
    missing = [p for p in tiles if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} GLO-30 tiles missing, e.g. {missing[0]}")
    return tiles


def slope(task: int) -> None:
    """Slope and elevation of this task's tiles, to the slope folder with each tile's transform."""
    import rasterio

    out = slopes_folder()
    out.mkdir(parents=True, exist_ok=True)
    for path in dem_tiles()[task::TASKS]:
        with rasterio.open(path) as src:
            z, t = src.read(1), src.transform
        s = horn_slope(z, t.f + t.e / 2, abs(t.e))
        # Slope in 0.01 degrees and elevation in whole metres: finer than the label bins, and a
        # quarter of float32's memory when a task holds a row of tiles.
        np.savez(out / f"{path.stem}.npz", slope=np.round(s * 100).astype(np.uint16),
                 elevation=np.round(z).astype(np.int16), transform=np.array(t)[:6])  # fmt: skip


class Terrain:
    """Slope and elevation at lon/lat points, from the tiles (loaded on demand, kept)."""

    def __init__(self):
        self.tiles: dict[tuple[int, int], dict | None] = {}
        self.names = {self.key_of(p.stem): p for p in slopes_folder().glob("*.npz")}

    @staticmethod
    def key_of(stem: str) -> tuple[int, int]:
        """(south, west) degrees of a tile name like Copernicus_DSM_COG_10_N40_00_W100_00_DEM."""
        parts = stem.split("_")
        lat = int(parts[4][1:]) * (1 if parts[4][0] == "N" else -1)
        lon = int(parts[6][1:]) * (1 if parts[6][0] == "E" else -1)
        return lat, lon

    def __call__(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n,) slope (degrees) and elevation (m) at each point; NaN off the tiles."""
        out_s, out_z = np.full(len(lon), np.nan, np.float32), np.full(len(lon), np.nan, np.float32)
        key = (np.floor(lat).astype(int) + 90) * 1000 + (np.floor(lon).astype(int) + 180)
        for k in np.unique(key):
            m = key == k
            tile = self.tile(int(k // 1000) - 90, int(k % 1000) - 180)
            if tile is None:
                continue
            a, _, c, _, e, f = tile["transform"]
            col = np.clip(((lon[m] - c) / a).astype(int), 0, tile["slope"].shape[1] - 1)
            row = np.clip(((lat[m] - f) / e).astype(int), 0, tile["slope"].shape[0] - 1)
            out_s[m], out_z[m] = tile["slope"][row, col] / 100.0, tile["elevation"][row, col]
        return out_s, out_z

    def tile(self, south: int, west: int):
        """The tile with this south-west corner, or None (sea)."""
        if (south, west) not in self.tiles:
            path = self.names.get((south, west))
            self.tiles[(south, west)] = dict(np.load(path)) if path else None
        return self.tiles[(south, west)]


# --- 2. Areas ---


def areas(task: int) -> None:
    """Per (ZCTA, cover, bin) areas of slope and elevation over this task's rows of the CDL grid."""
    import rasterio
    from pyproj import Transformer

    atoms, terrain = AtomLookup("zcta"), Terrain()
    to_lonlat = Transformer.from_crs(5070, 4326, always_xy=True)
    sums = {v: [] for v in BINS}
    with rasterio.open(paths.raw(*CDL)) as cdl:
        rows_per_task = -(-cdl.height // TASKS)
        stop = min((task + 1) * rows_per_task, cdl.height)
        for row0 in range(task * rows_per_task, stop, BAND_ROWS):
            band_counts(cdl, row0, (atoms, terrain, to_lonlat), sums)
    arrays = {}
    for name in BINS:
        total = (pd.concat(sums[name]).groupby(level=0).sum() if sums[name]
                 else pd.Series(dtype=np.int64))  # fmt: skip
        key = total.index.to_numpy(np.int64)
        arrays |= {f"{name}_atom": key >> 24, f"{name}_bin": (key >> 2) & (2**22 - 1),
                   f"{name}_cover": (key & 3).astype(np.int8),
                   f"{name}_km2": total.to_numpy() * PIXEL_KM2}  # fmt: skip
    (inputs_folder() / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(inputs_folder() / "parts" / f"areas-{task:03d}.npz", **arrays)


def band_counts(cdl, row0: int, lookups: tuple, sums: dict) -> None:
    """One band of CDL rows: pixel counts per (ZCTA, bin, cover) key, appended to `sums`."""
    from rasterio.windows import Window

    atoms, terrain, to_lonlat = lookups
    rows = min(BAND_ROWS, cdl.height - row0)
    code = cdl.read(1, window=Window(0, row0, cdl.width, rows))
    r, c = np.nonzero(code)
    if not len(r):
        return
    x = cdl.transform.c + (c + 0.5) * cdl.transform.a
    y = cdl.transform.f + (row0 + r + 0.5) * cdl.transform.e
    lon, lat = (np.asarray(v) for v in to_lonlat.transform(x, y))
    atom = atoms(lon, lat).astype(np.int64)
    values = dict(zip(BINS, terrain(lon, lat), strict=True))
    cover = COVERS[code[r, c]]
    for name, (low, width) in BINS.items():
        keep = (atom >= 0) & np.isfinite(values[name])
        b = np.maximum(((values[name][keep] - low) / width).astype(np.int64), 0)
        sums[name].append(pd.Series((atom[keep] << 24) | (b << 2) | cover[keep]).value_counts())


def reduce() -> None:
    """Every task's areas summed, one table per variable: (atom, bin, cover, km2)."""
    parts = [np.load(p) for p in sorted((inputs_folder() / "parts").glob("areas-*.npz"))]
    if len(parts) != TASKS:
        raise ValueError(f"{len(parts)} of {TASKS} parts")
    for name in BINS:
        table = pd.DataFrame({k: np.concatenate([p[f"{name}_{k}"] for p in parts])
                              for k in ("atom", "bin", "cover", "km2")})  # fmt: skip
        table = table.groupby(["atom", "bin", "cover"], as_index=False).km2.sum()
        table = table.rename(columns={"bin": "mukey"})  # the key a value is looked up by
        np.savez(inputs_folder() / f"areas-{name}.npz", **{k: table[k].to_numpy() for k in table})


# --- 3. Labels ---


def labels(bank: str, inputs: Path | None = None) -> pd.DataFrame:
    """Every pool polygon's slope and elevation labels on cropland, and their controls."""
    frames = []
    for name, (low, width) in BINS.items():
        with np.load((inputs or inputs_folder()) / f"areas-{name}.npz") as z:
            areas_table = pd.DataFrame({k: z[k] for k in z.files})
        bins = np.unique(areas_table.mukey)
        values = pd.DataFrame({name: (low + (bins + 0.5) * width).astype(np.float32)},
                              index=pd.Index(bins, name="mukey"))  # fmt: skip
        frames.append(label_table(areas_table, values, bank))
    return frames[0].merge(frames[1].drop(columns="size_band"), on="polygon_id")


def label_table(areas_table: pd.DataFrame, values: pd.DataFrame, bank: str) -> pd.DataFrame:
    """Labels of every pool polygon from areas per (atom, mukey, cover) and each key's values
    (one column per variable): `<variable>_crop_*` over cropland, `<variable>_land_*` over all
    land, the control on the task's polygons."""
    pool, atoms = pool_table(bank), len(inventory.atoms("zcta"))
    members = membership(pool, atoms)
    crop = areas_table[areas_table.cover == CROPLAND]
    land = areas_table.groupby(["atom", "mukey"], as_index=False).km2.sum()
    crop_acres = members @ np.bincount(crop.atom, crop.km2, atoms)
    land_acres = members @ np.bincount(land.atom, land.km2, atoms)
    asked = crop_acres >= MIN_SHARE * land_acres
    columns = {}
    for name in values.columns:
        for kind, table, acres in (("crop", crop, crop_acres), ("land", land, land_acres)):
            value = values[name].reindex(table.mukey).to_numpy(np.float64)
            weight = table.km2.to_numpy()
            rank = value_rank(value, weight)
            stats = polygon_stats(members, *rank_sums(table.atom.to_numpy(), rank, weight, atoms))
            with np.errstate(invalid="ignore", divide="ignore"):
                ok = asked & (stats["known"] >= MIN_KNOWN * acres)
            for metric in METRICS:
                columns[f"{name}_{kind}_{metric}"] = (stats[metric], ok)
    out = pool[["polygon_id", "size_band"]].copy()
    for target, (value, ok) in columns.items():
        both = ok & columns[target.replace("_land_", "_crop_")][1]  # the control on its polygons
        out[f"label__{target}"] = np.where(both, value, np.nan)
        out[f"eligible__{target}"] = both
    return out


# --- 4. Eligible ---


def slope_eligible(bank: str) -> pd.DataFrame:
    """The polygons scored for slope on cropland (its mean; the others share its polygons)."""
    table = pd.read_parquet(data.label_path("terrain", bank),
                            columns=["polygon_id", "eligible__slope_crop_mean"])  # fmt: skip
    return table.loc[table.eligible__slope_crop_mean.to_numpy(), ["polygon_id"]]


def main(argv=None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(prog="labels.terrain", description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["slope", "areas", "reduce", "labels", "eligible"])
    parser.add_argument("bank", nargs="?", help="labels, eligible: a ZIP bank, e.g. zcta-conus-s0")
    parser.add_argument("--task", type=int)
    args = parser.parse_args(argv)
    if args.step in ("slope", "areas"):
        {"slope": slope, "areas": areas}[args.step](args.task)
    elif args.step == "reduce":
        reduce()
    elif args.step == "eligible":
        write_eligible(args.bank, SPLIT, slope_eligible(args.bank))
    else:
        out = data.label_path("terrain", args.bank)
        out.parent.mkdir(parents=True, exist_ok=True)
        labels(args.bank).to_parquet(out, index=False)


if __name__ == "__main__":
    main()
