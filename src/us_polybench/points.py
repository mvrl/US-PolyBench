"""Deterministic uniform interior point sampling inside US-PolyBench polygons.

Used by point-based location encoders (SatCLIP, TTE, MIND, GeoCLIP, Climplicit) to evaluate a
polygon via sampled interior coordinates:

    latlon = points(bank, ids, count=512)  # (n, 512, 2) float32 (lat, lon) in degrees

Sampling is deterministic per polygon ID and independent of batch order: each point chooses a
constituent ZIP/county part proportionally to its Equal Earth area, then rejection-samples
uniformly on the sphere inside that part. Increasing `count` appends points from `STREAMS` in
fixed order (up to 2,048 points per polygon).
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from us_polybench import data

EQUAL_EARTH = "EPSG:8857"
STREAMS = (  # (points, stream name), in order: a polygon's first N points come from these
    (256, "atom-points-v1"), (256, "atom-points-v1-extra"),
    (512, "atom-points-v1-extra2"), (1024, "atom-points-v1-extra3"),
)  # fmt: skip
_PARTS: dict[str, np.ndarray] = {}  # every atom's parts, set in each worker (`_start_worker`)


def polygon_rng(polygon_id: str, stream: str) -> np.random.Generator:
    """The generator for one polygon and one stream."""
    digest = hashlib.sha256(f"{polygon_id}:{stream}".encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def parts_table(shapes: np.ndarray) -> dict[str, np.ndarray]:
    """Every atom's polygon parts, their Equal Earth areas, and each atom's range of parts."""
    import shapely
    from pyproj import Transformer

    parts, owner = shapely.get_parts(shapes, return_index=True)
    to_ee = Transformer.from_crs("EPSG:4326", EQUAL_EARTH, always_xy=True)
    projected = shapely.transform(
        parts, lambda c: np.column_stack(to_ee.transform(c[:, 0], c[:, 1]))
    )
    shapely.prepare(parts)
    atoms = np.arange(len(shapes))
    return {"parts": parts, "area": shapely.area(projected) / 1e6, "bounds": shapely.bounds(parts),
            "start": np.searchsorted(owner, atoms),
            "stop": np.searchsorted(owner, atoms, "right")}  # fmt: skip


def interior_points(polygon_id: str, members: np.ndarray, count: int, stream: str) -> np.ndarray:
    """(count, 2) latitude, longitude, uniform over the union of the members' parts."""
    import shapely

    t, rng = _PARTS, polygon_rng(polygon_id, stream)
    idx = np.concatenate([np.arange(t["start"][m], t["stop"][m]) for m in members])
    counts = rng.multinomial(count, t["area"][idx] / t["area"][idx].sum())
    out = []
    for p, c in zip(idx[counts > 0], counts[counts > 0], strict=True):
        x0, y0, x1, y1 = t["bounds"][p]
        s0, s1 = np.sin(np.deg2rad(y0)), np.sin(np.deg2rad(y1))
        got = np.empty((0, 2))
        while len(got) < c:
            lon = rng.uniform(x0, x1, 4 * c + 16)
            lat = np.rad2deg(np.arcsin(rng.uniform(s0, s1, 4 * c + 16)))
            inside = shapely.contains_xy(t["parts"][p], lon, lat)
            got = np.vstack([got, np.column_stack([lat[inside], lon[inside]])])
        out.append(got[:c])
    return np.vstack(out)[rng.permutation(count)]  # parts were visited in order: shuffle them


def polygon_points(job) -> np.ndarray:
    """(count, 2) float32: a polygon's first `count` points over the streams."""
    polygon_id, members, count = job
    sets, have = [], 0
    for size, stream in STREAMS:
        if have >= count:
            break
        sets.append(interior_points(polygon_id, members, size, stream).astype(np.float32))
        have += size
    if have < count:
        raise ValueError(f"at most {sum(s for s, _ in STREAMS)} points per polygon")
    return np.concatenate(sets)[:count]


def points(bank: str, ids, count: int = 512, workers: int | None = None) -> np.ndarray:
    """(n, count, 2) the polygons' interior points (latitude, longitude), float32."""
    table = inventory_parts(data.inventory_of(bank))
    jobs = [(p, m, count) for p, m in zip(ids, data.members(bank, ids), strict=True)]
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(table,)) as pool:
        return np.stack(list(pool.map(polygon_points, jobs, chunksize=32)))


@cache
def inventory_parts(inventory: str) -> dict[str, np.ndarray]:
    """`parts_table` of an inventory's atoms, built once per process."""
    return parts_table(data.shapes(inventory))


def _start_worker(table: dict) -> None:
    """A worker's copy of the parts (inherited under fork, sent under spawn), prepared."""
    import shapely

    _PARTS.clear()
    _PARTS.update(table)
    shapely.prepare(_PARTS["parts"])
