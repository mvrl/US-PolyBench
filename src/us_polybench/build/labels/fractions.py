"""Land-cover shares on the ZIP-code banks from a categorical raster: each ZCTA's area in each class
(`fractions`), and each polygon's share of its land in each class (`lcmap_lcc`, LCMAP's land-cover
change 2020-2021). The forest tasks draw their splits among the polygons it labels.

    python -m us_polybench.build labels.fractions lcmap_lcc --task K   # windows K of the plan
    python -m us_polybench.build labels.fractions lcmap_lcc --tasks    # how many tasks there are
    python -m us_polybench.build labels.fractions lcmap_lcc --reduce   # -> work/layerfracs/zcta/
    python -m us_polybench.build labels.fractions lcmap_lcc --bank zcta-conus-s0  # labels, draws

1. **Fractions** (`fraction_task`, `reduce`): per window of `BLOCK` pixels, each pixel centre's
   ZCTA by the atom raster (`atomraster`, after reprojecting to lon/lat), pixel areas summed per
   (ZCTA, class); a ZCTA's share of each class is that area over its land, and `covered` the share
   with data. A change layer compares two years on one grid: 0 where a pixel kept its class, else
   its new class.
2. **Labels** (`labels`): one target per class, the class's share of the polygon's land (its
   ZCTAs' areas summed), eligible where the layer covers at least `COVERAGE` of its land.
3. **Eligible**: the polygons labelled for every class (all share one coverage rule), the forest
   tasks' draw set (`splits/<bank>/lcmap_lcc/eligible.parquet`).

Inputs: raw/lcmap/LCMAP_CU_2020_V13_LCPRI.tif and LCMAP_CU_2021_V13_LCPRI.tif (LCMAP CONUS v1.3
primary land cover), the ZCTA atom raster.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from us_polybench import data
from us_polybench.build import inventory, paths
from us_polybench.build.labels.atomraster import AtomLookup
from us_polybench.build.labels.census import write_eligible, write_labels
from us_polybench.build.labels.template import pool_table

LAYERS = {
    "lcmap_lcc": {
        "files": ("lcmap", "LCMAP_CU_2021_V13_LCPRI.tif"),  # under the raw folder
        "previous": ("lcmap", "LCMAP_CU_2020_V13_LCPRI.tif"),  # the change's earlier year
        "nodata": [0],
        "classes": {0: "no_change", 1: "to_developed", 2: "to_cropland", 3: "to_grass_shrub",
                    4: "to_tree_cover", 5: "to_water", 6: "to_wetland", 7: "to_ice_snow",
                    8: "to_barren"},
    },
}  # fmt: skip
BLOCK, WINDOWS_PER_TASK = 2048, 64
COVERAGE = 0.9


def fractions_folder() -> Path:
    """The per-ZCTA areas and shares."""
    return paths.work("layerfracs", "zcta")


# --- 1. Fractions ---


def plan(layer: str) -> list:
    """The raster's windows of `BLOCK` pixels, `WINDOWS_PER_TASK` a task."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(paths.raw(*LAYERS[layer]["files"])) as src:
        windows = [Window(c, r, min(BLOCK, src.width - c), min(BLOCK, src.height - r))
                   for r in range(0, src.height, BLOCK)
                   for c in range(0, src.width, BLOCK)]  # fmt: skip
    return [windows[i : i + WINDOWS_PER_TASK] for i in range(0, len(windows), WINDOWS_PER_TASK)]


def pixel_centres(src, window) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lon, lat, and area (km^2) of a window's pixel centres (an equal-area grid)."""
    from pyproj import Transformer

    tr = src.window_transform(window)
    xs = tr.c + tr.a * (np.arange(window.width) + 0.5) + tr.b * 0.5
    ys = tr.f + tr.e * (np.arange(window.height) + 0.5) + tr.d * 0.5
    x, y = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform(x.ravel(),
                                                                                    y.ravel())
    return np.asarray(lon), np.asarray(lat), np.full(x.size, abs(tr.a * tr.e - tr.b * tr.d) / 1e6)


def window_areas(src, previous, window, spec: dict, lookup, acc: dict) -> None:
    """One window's pixel areas per (ZCTA, class), added into `acc`."""
    nodata = spec["nodata"] + ([src.nodata] if src.nodata is not None else [])
    lon, lat, area = pixel_centres(src, window)
    value, before = (s.read(1, window=window).ravel() for s in (src, previous))
    ok = ~np.isin(value, nodata) & ~np.isin(before, spec["nodata"])
    value = np.where(before == value, 0, value)
    atom = lookup(lon, lat)
    ok &= atom >= 0
    if ok.any():
        key = atom[ok].astype(np.int64) * 100_000 + value[ok].astype(np.int64)
        for kk, total in pd.Series(area[ok]).groupby(key).sum().items():
            pair = (int(kk // 100_000), int(kk % 100_000))
            acc[pair] = acc.get(pair, 0.0) + float(total)


def fraction_task(layer: str, k: int) -> None:
    """Task k's areas per (ZCTA, class), to the fractions folder's <layer>/partial-<k>.npz."""
    import rasterio

    spec, lookup, acc = LAYERS[layer], AtomLookup("zcta"), {}
    with (rasterio.open(paths.raw(*spec["files"])) as src,
          rasterio.open(paths.raw(*spec["previous"])) as previous):  # fmt: skip
        for window in plan(layer)[k]:
            window_areas(src, previous, window, spec, lookup, acc)
    out = fractions_folder() / layer / f"partial-{k:05d}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(acc), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(out, atom=keys[:, 0], code=keys[:, 1],
                        area=np.array(list(acc.values()), np.float64))  # fmt: skip


def reduce(layer: str) -> None:
    """Every task's areas summed: each ZCTA's share of its land in each class, and covered."""
    parts = sorted((fractions_folder() / layer).glob("partial-*.npz"))
    if len(parts) != len(plan(layer)):
        raise RuntimeError(f"{len(parts)} partials of {len(plan(layer))}")
    frames = [pd.DataFrame(dict(np.load(p))) for p in parts]
    found = pd.concat(frames).groupby(["atom", "code"], as_index=False).area.sum()
    land = inventory.atoms("zcta").land_area_km2.to_numpy()
    classes = LAYERS[layer]["classes"]
    index = {code: i for i, code in enumerate(sorted(classes))}
    found = found[found.code.isin(index)]
    share = (found.area.to_numpy() / land[found.atom.to_numpy()]).astype(np.float32)
    covered = np.zeros(len(land), np.float32)
    np.add.at(covered, found.atom.to_numpy(), share)
    names = np.asarray([classes[code] for code in sorted(classes)], dtype=str)
    np.savez_compressed(fractions_folder() / f"{layer}.npz", atom=found.atom.to_numpy(np.int64),
                        cls=found.code.map(index).to_numpy(np.int32),
                        share=np.clip(share, 0, 1), classes=names,
                        covered=np.clip(covered, 0, 1), n_atoms=len(land))  # fmt: skip


# --- 2. Labels ---


def labels(layer: str, bank: str) -> pd.DataFrame:
    """One share column per class: the class's share of each pool polygon's land; eligible where
    the layer covers `COVERAGE` of it."""
    pool = pool_table(bank)
    land = inventory.atoms("zcta").land_area_km2.to_numpy()
    lengths = pool.member_indices.map(len).to_numpy()
    rows = np.repeat(np.arange(len(pool)), lengths)
    cols = np.concatenate(pool.member_indices.to_list()).astype(np.int64)
    members = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(pool), len(land)))
    polygon_land = members @ land
    with np.load(fractions_folder() / f"{layer}.npz") as z:
        classes, covered = z["classes"], z["covered"]
        by_class = sparse.csr_matrix((z["share"] * land[z["atom"]], (z["atom"], z["cls"])),
                                     shape=(len(land), len(classes)))  # fmt: skip
    shares = np.asarray((members @ by_class).todense())
    shares = shares / np.maximum(polygon_land, 1e-12)[:, None]
    eligible = (members @ (covered * land)) >= COVERAGE * polygon_land
    columns = {}
    for k, name in enumerate(classes):
        key = f"{layer}_{re.sub(r'[^A-Za-z0-9]+', '_', str(name)).strip('_').lower()[:48]}"
        columns[f"label__{key}"] = np.where(eligible, shares[:, k], np.nan)
        columns[f"eligible__{key}"] = eligible
    return pd.concat([pool[["polygon_id", "size_band"]], pd.DataFrame(columns)], axis=1)


# --- 3. Eligible ---


def every_target(table: pd.DataFrame) -> pd.DataFrame:
    """The polygons eligible for every target of a label table."""
    columns = [c for c in table if c.startswith("eligible__")]
    return table.loc[table[columns].all(axis=1).to_numpy(), ["polygon_id"]]


def main(argv=None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(prog="labels.fractions", description=__doc__.split("\n")[0])
    parser.add_argument("layer", choices=list(LAYERS))
    parser.add_argument("--task", type=int)
    parser.add_argument("--tasks", action="store_true", help="print the number of tasks")
    parser.add_argument("--reduce", action="store_true")
    parser.add_argument("--bank")
    args = parser.parse_args(argv)
    if args.bank:
        started, table = time.time(), labels(args.layer, args.bank)
        write_labels(data.root() / "labels", args.layer, args.bank, table, started)
        write_eligible(args.bank, args.layer, every_target(table))
    elif args.tasks:
        print(len(plan(args.layer)))
    elif args.reduce:
        reduce(args.layer)
    else:
        fraction_task(args.layer, args.task)


if __name__ == "__main__":
    main()
