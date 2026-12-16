"""Helpers for loading US-PolyBench polygons, geometries, splits, and labels from disk.

All files live under `$US_POLYBENCH_DATA` (defaults to `./data`):

    inventory/{zcta,county}/atoms.parquet    base ZCTAs/counties (ID, center, areas)
    inventory/{zcta,county}/shapes.parquet   base outlines as WKB geometries (EPSG:4326 lon/lat)
    inventory/{zcta,county}/adjacency.npz    border-sharing graph (used by `us_polybench.build`)
    pools/<bank>/*.parquet                   polygons (id, size_band, area_km2, member_indices)
    splits/<bank>/<split>/<S>deg-fold<k>.parquet         outer train/test splits
    splits/<bank>/<split>/<S>deg-fold<k>-inner.parquet   inner cross-validation splits
    labels/<labels>/<bank>.parquet           per-polygon target labels and eligibility masks

Terminology:
- `inventory`: base geographic units (`"zcta"` or `"county"`), also called "atoms".
- `bank`: one random draw of union polygons built from an inventory (`"zcta-conus-s0..2"` or
  `"county-s0..2"`).
- `outline_areas`: total Equal Earth polygon area (land + water), used as the log-area feature;
  `areas` (`area_km2`) is land area only, used to assign size bands.

Method caches (such as precomputed encoder features or atom overlaps) are stored under
`$US_POLYBENCH_CACHE` (defaults to `./cache`).
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def root() -> Path:
    """The data root."""
    return Path(os.environ.get("US_POLYBENCH_DATA", "data")).resolve()


def cache_root() -> Path:
    """Where methods keep what they compute once (created on demand)."""
    return Path(os.environ.get("US_POLYBENCH_CACHE", "cache")).resolve()


def inventory_of(bank: str) -> str:
    """The inventory a bank's polygons are built from (`zcta-conus-s0` -> `zcta`)."""
    return bank.split("-")[0]


@lru_cache(maxsize=4)
def atoms(inventory: str) -> pd.DataFrame:
    """The inventory's atom table, in atom order."""
    return pd.read_parquet(root() / "inventory" / inventory / "atoms.parquet")


def shapes(inventory: str) -> np.ndarray:
    """The atoms' outlines (shapely, EPSG:4326), in atom order."""
    import shapely

    table = pd.read_parquet(root() / "inventory" / inventory / "shapes.parquet")
    return shapely.from_wkb(table.wkb.to_numpy())


@lru_cache(maxsize=4)
def pool(bank: str) -> pd.DataFrame:
    """Every pool polygon of the bank, indexed by id: size band, area, and member atoms."""
    columns = ["polygon_id", "size_band", "area_km2", "member_indices"]
    parts = [pd.read_parquet(p, columns=columns)
             for p in sorted((root() / "pools" / bank).glob("*.parquet"))]  # fmt: skip
    if not parts:
        raise FileNotFoundError(f"no pools for {bank} under {root() / 'pools'}")
    return pd.concat(parts).drop_duplicates("polygon_id").set_index("polygon_id")


def members(bank: str, ids) -> list[np.ndarray]:
    """The atoms of these polygons, in their order."""
    return [np.asarray(m, np.int64) for m in pool(bank).member_indices.loc[list(ids)]]


def areas(bank: str, ids) -> np.ndarray:
    """(n,) the polygons' land areas (km^2), which set their size bands."""
    return pool(bank).area_km2.loc[list(ids)].to_numpy(np.float64)


def outline_areas(bank: str, ids) -> np.ndarray:
    """(n,) the polygons' outline areas (km^2, land and water): their atoms' summed."""
    area = atoms(inventory_of(bank)).outline_area_km2.to_numpy(np.float64)
    return np.array([area[m].sum() for m in members(bank, ids)])


def split_paths(bank: str, split: str, scale: int, fold: int) -> tuple[Path, Path]:
    """The outer and inner split files of one evaluation."""
    folder = root() / "splits" / bank / split
    return tuple(folder / f"{scale}deg-fold{fold}{s}.parquet" for s in ("", "-inner"))


def label_path(labels: str, bank: str) -> Path:
    """A label table."""
    return root() / "labels" / labels / f"{bank}.parquet"


def sha256(path: Path) -> str:
    """The file's SHA-256."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()
