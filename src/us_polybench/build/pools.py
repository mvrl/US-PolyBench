"""A seed's pool of polygons, grown once over an inventory's land, one size band at a time.

    python -m us_polybench.build pools county-s0 1k_10k 25000                 # bank, band, count
    python -m us_polybench.build pools zcta-conus-s0 ge_100k 9500 --chunk 2 --chunks 4

A pool is grown with no folds (every atom allowed) by `growth`: one training stratum per band,
seeds chosen among the band's least-used atoms, with shape-diversifying growth (`ShapedFrontier`):
unions of atoms that would otherwise fill compact blobs. Folds and each evaluation's train and test
polygons come later (`splits`), so one pool serves every scale and fold. A bank's region
(`inventory.REGIONS`) keeps its atoms only: outside it, atoms lose their area and edges.

A band may be grown as several chunks, each with its own random streams and use counts (chunk 0
has the unchunked streams); `POOL_PLAN` lists the chunks and counts of the released pools.
Polygons that two chunks both grew are one polygon (same members, same id); readers drop the
repeat.

Output: pools/<bank>/<band>.parquet, or <band>-c<k>.parquet for a chunk of several (polygon_id,
size_band, target and actual area, shape metrics, member_indices), and the same name .json
(counts, seconds, settings).
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import time

import numpy as np
import pandas as pd

from us_polybench import data
from us_polybench.build import growth, inventory
from us_polybench.build.adjacency import Adjacency
from us_polybench.build.growth import Band
from us_polybench.build.paths import parse_bank
from us_polybench.tasks import SIZE_BANDS as BAND_AREAS

# Target areas are drawn log-uniformly within a band; a polygon is kept if low <= area < high.
SIZE_BANDS = tuple(Band(name, low, high) for name, (low, high) in BAND_AREAS.items())
POOL_STREAM = 20261028  # root of the pool's random streams, with (seed, band position)
KEEP = [
    "size_band",
    "target_area_km2",
    "area_km2",
    "boundary_edges",
    "graph_compactness",
    "enclosed_gap_count",
    "member_indices",
]
ASPECT_MAX, COHESION_NOISE, JITTER = 4.0, 2.5, 0.8  # shape growth
# The released pools, per bank without its seed (every seed alike): (band, count, chunk, chunks)
# for every file. The county pools have no `lt_1k` band.
POOL_PLAN = {
    "zcta-conus": (("lt_1k", 214_000, 0, 1), ("1k_10k", 25_000, 0, 1),
                   ("10k_100k", 21_000, 0, 1), ("10k_100k", 10_000, 1, 2),
                   *(("ge_100k", 9_500, k, 4) for k in range(4))),
    "county": (("1k_10k", 25_000, 0, 1), ("10k_100k", 25_000, 0, 1), ("ge_100k", 30_000, 0, 1)),
}  # fmt: skip


class ShapedFrontier(growth.Frontier):
    """Growth that wanders: distance measured under a random anisotropy (a direction and an aspect
    up to ASPECT_MAX), each atom's count of chosen neighbours perturbed by U(0, COHESION_NOISE),
    and a larger distance jitter (JITTER), so the outline is not a compact blob."""

    def __init__(self, region, origin, rng):
        super().__init__(region, origin, rng)
        o = self.origin / np.linalg.norm(self.origin)
        ref = np.array([0.0, 0.0, 1.0]) if abs(o[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(o, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(o, e1)
        theta = self.rng.uniform(0, np.pi)
        self._u = np.cos(theta) * e1 + np.sin(theta) * e2
        self._v = -np.sin(theta) * e1 + np.cos(theta) * e2
        self._aspect = float(np.exp(self.rng.uniform(0, np.log(ASPECT_MAX))))
        self._noise: dict[int, float] = {}

    def _distance(self, center: np.ndarray) -> float:
        d = center - self.origin
        return float(np.hypot(np.dot(d, self._u) / self._aspect, np.dot(d, self._v) * self._aspect))

    def add_neighbors_of(self, atom: int, grown) -> None:
        """Queue the atom's allowed neighbours by noisy cohesion, then anisotropic distance."""
        for neighbor in map(int, self.region.graph[atom]):
            if not self.region.allowed[neighbor] or neighbor in grown.atoms:
                continue
            self.chosen_neighbors[neighbor] = self.chosen_neighbors.get(neighbor, 0) + 1
            jitter = self._jitter(neighbor)
            noise = self._noise.setdefault(neighbor, float(self.rng.uniform(0.0, COHESION_NOISE)))
            rank = -(self.chosen_neighbors[neighbor] + noise)
            distance = self._distance(self.region.centers[neighbor]) * (1.0 + JITTER * jitter)
            heapq.heappush(
                self.queues[int(self.region.familiar[neighbor])], (rank, distance, jitter, neighbor)
            )

    def best(self, kind: int, grown):
        """The queue's best atom still ungrown and ranked by its current cohesion."""
        queue = self.queues[kind]
        while queue:
            rank, _, _, atom = queue[0]
            current = -(self.chosen_neighbors.get(atom, 0) + self._noise.get(atom, 0.0))
            if atom not in grown.atoms and abs(rank - current) < 1e-9:
                return queue[0]
            heapq.heappop(queue)
        return None


def restrict(graph: Adjacency, keep: np.ndarray) -> Adjacency:
    """The graph without every edge touching a dropped atom (atom indices unchanged)."""
    offsets, neighbors = graph.offsets, graph.neighbors
    source = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    ok = keep[source] & keep[neighbors]
    counts = np.bincount(source[ok], minlength=len(offsets) - 1)
    return Adjacency(np.concatenate([[0], np.cumsum(counts)]).astype(offsets.dtype), neighbors[ok])


def load_atoms(name: str, region: str | None) -> growth.Atoms:
    """The inventory's atoms for growth; outside a region they lose their edges and area."""
    table, graph = inventory.atoms(name), inventory.adjacency(name)
    areas = table.land_area_km2.to_numpy(np.float64)
    if region:
        outside = ~inventory.region_mask(table, region)
        graph, areas = restrict(graph, ~outside), np.where(outside, 0.0, areas)
    everywhere = np.ones(len(areas), bool)
    return growth.Atoms(
        graph,
        areas,
        growth.unit_vectors(table.lat, table.lon),
        growth.component_areas(graph, everywhere, areas),
    )


def pool_id(bank: str, members) -> str:
    """A stable id from the bank and the sorted members, e.g. `county-s0-6b4709e668ce0aab`."""
    return f"{bank}-{hashlib.sha256(json.dumps(list(members)).encode()).hexdigest()[:16]}"


def grow_band(
    atoms: growth.Atoms, seed: int, band: str, count: int, chunk: int = 0
) -> pd.DataFrame:
    """`count` polygons of one size band, from the band's (and chunk's) own random streams."""
    position = [b.name for b in SIZE_BANDS].index(band)
    shard = growth.Shard.start(
        atoms, np.ones(len(atoms.areas), np.int8), scale=0.0, fold=0, seed=seed
    )
    streams = [POOL_STREAM, seed, position] + ([chunk] if chunk else [])
    schedule, growing = np.random.SeedSequence(streams).spawn(2)
    rngs = (np.random.default_rng(schedule), np.random.default_rng(growing))
    frontier, growth.Frontier = growth.Frontier, ShapedFrontier
    try:
        records = growth.build_stratum(
            growth.Stratum("train", SIZE_BANDS[position], None, count), shard, rngs
        )
    finally:
        growth.Frontier = frontier
    return pd.DataFrame(records)[KEEP]


def grow(bank: str, band: str, count: int, chunk: int = 0, chunks: int = 1) -> None:
    """Grow and write one band (or one chunk of it) of a bank's pool."""
    name, region, seed = parse_bank(bank)
    started = time.time()
    polygons = grow_band(load_atoms(name, region), seed, band, count, chunk)
    polygons.insert(0, "polygon_id", [pool_id(bank, tuple(m)) for m in polygons.member_indices])
    stem = f"{band}-c{chunk}" if chunks > 1 else band
    out = data.root() / "pools" / bank / f"{stem}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    polygons.to_parquet(out, index=False)
    manifest = {"bank": bank, "inventory": name, "region": region, "seed": seed, "band": band,
                "chunk": chunk, "chunks": chunks, "requested": count, "polygons": len(polygons),
                "seconds": round(time.time() - started),
                "shape": {"aspect_max": ASPECT_MAX, "cohesion_noise": COHESION_NOISE,
                          "jitter": JITTER}}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


def main(argv=None) -> None:
    """Grow one band, or one chunk of it."""
    parser = argparse.ArgumentParser(prog="pools", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="e.g. zcta-conus-s0, county-s1")
    parser.add_argument("band", choices=[b.name for b in SIZE_BANDS])
    parser.add_argument("count", type=int)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=1)
    args = parser.parse_args(argv)
    grow(args.bank, args.band, args.count, args.chunk, args.chunks)


if __name__ == "__main__":
    main()
