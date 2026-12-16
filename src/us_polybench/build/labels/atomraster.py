"""An inventory's atom-id raster: which atom each pixel of a lon/lat grid belongs to, so that a fine
raster (30 m CDL, LCMAP, the elevation model) or a point (a forest plot) finds its atom by a
lookup instead of a polygon test.

    python -m us_polybench.build labels.atomraster zcta --task K   # one tile, K < len(tiles())
    python -m us_polybench.build labels.atomraster zcta --merge    # the index, once all are written

A global EPSG:4326 grid at `ARCSEC` (5" for ZIP codes, about 150 m: they include sub-km^2 urban
units) in `TILE`-degree tiles; pixels outside every atom are -1. A pixel centre is placed in an
atom to within half a pixel of this grid. Output: work/atomraster/<inventory>-<arcsec>s/
tile_<lon>_<lat>.npy and index.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from us_polybench.build import inventory, paths

TILE = 10  # degrees
ARCSEC = {"zcta": 5.0}


def tiles() -> list[tuple[int, int]]:
    """Every tile's (west, south) corner, in task order."""
    return [(lon, lat) for lat in range(-90, 90, TILE) for lon in range(-180, 180, TILE)]


def folder(name: str) -> Path:
    """Where an inventory's atom raster is kept."""
    return paths.work("atomraster", f"{name}-{ARCSEC[name]:g}s")


def tile_path(name: str, lon0: int, lat0: int) -> Path:
    """One tile's file."""
    return folder(name) / f"tile_{lon0:+04d}_{lat0:+03d}.npy"


def rasterize_tile(name: str, k: int) -> None:
    """Tile k's atom ids (a 1 x 1 marker of -1 where no atom reaches it)."""
    import shapely
    from rasterio import features
    from rasterio.transform import from_origin

    lon0, lat0 = tiles()[k]
    res = ARCSEC[name] / 3600
    n = int(round(TILE / res))
    shapes = inventory.shapes(name)
    tile = shapely.box(lon0, lat0, lon0 + TILE, lat0 + TILE)
    hit = np.flatnonzero(shapely.intersects(shapes, tile))
    path = tile_path(name, lon0, lat0)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not len(hit):
        np.save(path, np.full((1, 1), -1, np.int32))
        return
    transform = from_origin(lon0, lat0 + TILE, res, res)
    ids = features.rasterize(((shapes[i], int(i)) for i in hit), out_shape=(n, n),
                             transform=transform, fill=-1, dtype="int32",
                             all_touched=False)  # fmt: skip
    np.save(path, ids)
    print(f"tile {lon0},{lat0}: {len(hit)} atoms, {(ids >= 0).mean():.3f} covered", flush=True)


def merge(name: str) -> None:
    """The index of a complete raster."""
    index = {"arcsec": ARCSEC[name], "tile_degrees": TILE, "tiles": {}}
    for lon0, lat0 in tiles():
        path = tile_path(name, lon0, lat0)
        if not path.exists():
            raise FileNotFoundError(path)
        index["tiles"][f"{lon0},{lat0}"] = path.name
    (folder(name) / "index.json").write_text(json.dumps(index, indent=1) + "\n")


class AtomLookup:
    """The atom of lon/lat points, from the tiles (memory-mapped, loaded on demand); -1 outside."""

    def __init__(self, name: str):
        self.name, self.res = name, ARCSEC[name] / 3600
        self.n = int(round(TILE / self.res))
        self.cache: dict[tuple[int, int], np.ndarray] = {}

    def tile(self, lon0: int, lat0: int) -> np.ndarray:
        """One tile's ids."""
        if (lon0, lat0) not in self.cache:
            self.cache[(lon0, lat0)] = np.load(tile_path(self.name, lon0, lat0), mmap_mode="r")
        return self.cache[(lon0, lat0)]

    def __call__(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """(n,) the atom of each point, -1 where none."""
        out = np.full(len(lon), -1, np.int32)
        tlon = (np.floor(lon / TILE) * TILE).astype(int)
        tlat = (np.floor(lat / TILE) * TILE).astype(int)
        for key in set(zip(tlon.tolist(), tlat.tolist(), strict=True)):
            m = (tlon == key[0]) & (tlat == key[1])
            ids = self.tile(*key)
            if ids.shape == (1, 1):
                continue
            col = np.clip(((lon[m] - key[0]) / self.res).astype(int), 0, self.n - 1)
            row = np.clip(((key[1] + TILE - lat[m]) / self.res).astype(int), 0, self.n - 1)
            out[m] = ids[row, col]
        return out


def main(argv=None) -> None:
    """Rasterize one tile, or write the index."""
    parser = argparse.ArgumentParser(prog="labels.atomraster", description=__doc__.split("\n")[0])
    parser.add_argument("inventory", choices=list(ARCSEC))
    parser.add_argument("--task", type=int)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    if args.merge:
        merge(args.inventory)
    else:
        rasterize_tile(args.inventory, args.task)


if __name__ == "__main__":
    main()
