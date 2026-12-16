"""Growing polygons from atoms, without any labels: one stratum of polygons at a time, each
grown from a seed atom along the atom graph (`adjacency`). `pools` grows each size band
of a pool as one training stratum with every atom allowed, with its own shape-diversifying
frontier. In the order this file is laid out:

1. **The setting.** `Atoms` (the graph, areas, centres, reachable areas) and a `Shard`: which atoms
   are familiar (outside a held-out fold) and how often each atom has been used.
2. **One stratum** repeats attempts until it has its polygons or reaches a limit:
   - **Schedule a target.** Draw an area log-uniformly within the size band. For a
     mixed test polygon, also draw a familiar fraction uniformly within its band.
   - **Choose a seed** among atoms that can reach the target: the least-used ones,
     counting both accepted polygons and earlier attempts from that seed.
   - **Grow** (step 3). A mixed test polygon first grows a held-out core sized for its
     held-out share, then grows into familiar atoms toward its target fraction. Mixed
     polygons are seeded on the fold boundary, so the mix comes from local growth.
   - **Accept** the polygon only if it is new, inside its size and overlap bands, and
     free of pinholes (`shape`).
3. **Growing one polygon.** From the seed atoms, repeatedly add a frontier atom (one
   touching the polygon) until the polygon reaches its target area and fraction, or
   would pass the size ceiling. Frontier atoms are ranked by how many chosen atoms they
   touch (more first, for cohesion). Next comes distance from the seed center,
   stretched by up to `JITTER_SCALE` by a random jitter so similar shapes vary. Last
   come the jitter and the atom index. Familiar and held-out atoms are ranked in
   separate queues. Each step takes whichever queue's top atom keeps the familiar
   fraction nearest its target. Enclosed pinholes are filled at the end.

The released pools depend on this growth draw for draw: the order of float sums and of random
draws below is part of it.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import dataclass, field

import numpy as np

from us_polybench.build.adjacency import Adjacency
from us_polybench.build.shape import MIN_PINHOLE_NEIGHBORS, component_areas, shape_metrics

# A stratum stops after 10 attempts per requested polygon, or after 2 consecutive failed
# attempts per requested polygon, with at least 100 attempts either way.
ATTEMPTS_PER_POLYGON = 10

STALLED_ATTEMPTS_PER_POLYGON = 2

MIN_ATTEMPT_LIMIT = 100

JITTER_SCALE = 0.10

HELD_OUT, FAMILIAR = 0, 1

# Floating-point slack when comparing familiar fractions with band edges.
FRACTION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Band:
    """A named interval of polygon area (km^2) or familiar-area fraction."""

    name: str
    low: float
    high: float


def in_overlap_band(fraction: float, band: Band) -> bool:
    """Whether a familiar-area fraction belongs to an overlap band: "0" (high 0) means entirely
    held out; the others accept low < fraction <= high."""
    if band.high == 0.0:
        return fraction <= FRACTION_TOLERANCE
    return band.low < fraction <= band.high + FRACTION_TOLERANCE


# --- 1. The setting ------------------------------------------------------------------


@dataclass(frozen=True)
class Atoms:
    """The inventory facts that shard building needs."""

    graph: Adjacency
    areas: np.ndarray  # (atoms,) km^2
    centers: np.ndarray  # (atoms, 3) unit vectors
    reachable: np.ndarray  # (atoms,) area of each atom's connected component


def unit_vectors(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Points on the unit sphere, so distances are safe across the antimeridian."""
    lat, lon = (
        np.deg2rad(np.asarray(latitude, np.float64)),
        np.deg2rad(np.asarray(longitude, np.float64)),
    )
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


@dataclass(frozen=True)
class Shard:
    """One (scale, outer fold) shard being built."""

    scale: float
    fold: int
    atoms: Atoms
    view: FoldView
    use_counts: dict[str, np.ndarray]  # accepted polygons per atom, for each split
    seed: int = 0  # the split seed

    @classmethod
    def start(
        cls, atoms: Atoms, folds: np.ndarray, scale: float, fold: int, seed: int = 0
    ) -> Shard:
        """A shard with no polygons yet."""
        use_counts = {split: np.zeros(len(folds), np.int32) for split in ("train", "test")}
        return cls(scale, fold, atoms, fold_view(atoms, folds, fold), use_counts, seed)


def fold_view(atoms: Atoms, folds: np.ndarray, fold: int) -> FoldView:
    """Which atoms are familiar for this outer fold, and what each can reach."""
    familiar = folds != fold
    held_out = np.flatnonzero(~familiar)
    touches_familiar = [atom for atom in held_out if familiar[atoms.graph[int(atom)]].any()]
    return FoldView(
        familiar=familiar,
        reachable_familiar=component_areas(atoms.graph, familiar, atoms.areas),
        reachable_held_out=component_areas(atoms.graph, ~familiar, atoms.areas),
        boundary_seeds=np.array(touches_familiar, dtype=np.int64),
    )


@dataclass(frozen=True)
class FoldView:
    """Per-atom facts for one outer fold, shared by every stratum in the shard."""

    familiar: np.ndarray  # atom is outside the outer fold
    reachable_familiar: np.ndarray  # component area within familiar atoms
    reachable_held_out: np.ndarray  # component area within held-out atoms
    boundary_seeds: np.ndarray  # held-out atoms touching a familiar atom


@dataclass(frozen=True)
class Stratum:
    """One group of polygons in a shard, with its request count."""

    split: str  # "train" or "test"
    size: Band
    overlap: Band | None  # test only
    count: int

    @property
    def mixed(self) -> bool:
        """Whether its polygons mix held-out and familiar atoms."""
        return self.split == "test" and self.overlap.high > 0


# --- 2. One stratum ----------------------------------------------------------------


def build_stratum(stratum: Stratum, shard: Shard, rngs) -> list[dict]:
    """Attempt polygons until the stratum is full or its attempt limits are reached.

    Use counts (accepted polygons per atom) are shared by all strata of the same split,
    so reuse is balanced across the shard.
    """
    schedule_rng, growth_rng = rngs
    use_counts = shard.use_counts[stratum.split]
    regions = _regions(stratum, shard.atoms, shard.view)
    attempts = Attempts.for_stratum(stratum.count, len(shard.atoms.areas))
    records, seen = [], set()
    while len(records) < stratum.count and attempts.can_continue():
        attempts.start()
        target = schedule_target(stratum, schedule_rng)
        seeds = seed_candidates(stratum, target, shard.atoms, shard.view)
        if not len(seeds):
            continue
        seed = choose_seed(seeds, use_counts + attempts.per_seed, growth_rng)
        attempts.per_seed[seed] += 1
        grown = grow_polygon(stratum, target, seed, regions, growth_rng)
        record = accept(stratum, target, grown, regions[0], shard)
        if record is not None and record["member_indices"] not in seen:
            seen.add(record["member_indices"])
            use_counts[np.asarray(record["member_indices"])] += 1
            attempts.since_success = 0
            records.append(record)
    return records


@dataclass
class Attempts:
    """When a stratum stops trying, and how often each seed has been tried."""

    limit: int
    stall_limit: int
    per_seed: np.ndarray  # attempts started from each atom, successful or not
    made: int = 0
    since_success: int = 0

    @classmethod
    def for_stratum(cls, count: int, atom_count: int) -> Attempts:
        """Limits scaled to the number of polygons requested."""
        return cls(
            limit=max(count * ATTEMPTS_PER_POLYGON, MIN_ATTEMPT_LIMIT),
            stall_limit=max(count * STALLED_ATTEMPTS_PER_POLYGON, MIN_ATTEMPT_LIMIT),
            per_seed=np.zeros(atom_count, np.int32),
        )

    def can_continue(self) -> bool:
        """Whether neither limit has been reached."""
        return self.made < self.limit and self.since_success < self.stall_limit

    def start(self) -> None:
        """Count a new attempt; it counts as a failure until a polygon is accepted."""
        self.made += 1
        self.since_success += 1


def _regions(stratum: Stratum, atoms: Atoms, view: FoldView) -> tuple[Region, Region]:
    """Where the stratum's polygons may grow, and where a held-out core may grow."""
    if stratum.split == "train":
        allowed = view.familiar
    elif stratum.mixed:
        allowed = np.ones(len(view.familiar), dtype=bool)
    else:
        allowed = ~view.familiar

    def region(mask: np.ndarray) -> Region:
        return Region(atoms.graph, atoms.areas, atoms.centers, mask, view.familiar)

    return region(allowed), region(~view.familiar)


def schedule_target(stratum: Stratum, rng: np.random.Generator) -> Target:
    """Draw the next target area, and for mixed polygons the target familiar fraction."""
    size = stratum.size
    area = float(np.exp(rng.uniform(np.log(size.low), np.log(size.high))))
    if stratum.split == "train":
        fraction = 1.0
    elif stratum.mixed:
        fraction = float(rng.uniform(stratum.overlap.low, stratum.overlap.high))
    else:
        fraction = 0.0
    return Target(area, fraction, maximum_area=size.high)


def seed_candidates(stratum: Stratum, target: Target, atoms: Atoms, view: FoldView) -> np.ndarray:
    """Atoms a polygon for this target can be grown from, in index order.

    A seed must sit in a connected region large enough for the target area. A test seed
    also needs enough connected held-out area for its held-out share. Mixed polygons
    prefer seeds on the fold boundary that are no larger than their held-out share.
    """
    if stratum.split == "train":
        seeds, reachable = np.flatnonzero(view.familiar), view.reachable_familiar
        return seeds[reachable[seeds] >= target.area]
    seeds = np.flatnonzero(~view.familiar)
    held_out_area = target.area * (1.0 - target.familiar_fraction)
    if stratum.mixed:
        seeds = view.boundary_seeds if len(view.boundary_seeds) else seeds
        fitting = seeds[atoms.areas[seeds] <= held_out_area]
        seeds = fitting if len(fitting) else seeds
    reachable = atoms.reachable if stratum.mixed else view.reachable_held_out
    return seeds[
        (reachable[seeds] >= target.area) & (view.reachable_held_out[seeds] >= held_out_area)
    ]


def choose_seed(candidates: np.ndarray, uses: np.ndarray, rng: np.random.Generator) -> int:
    """A random candidate among those used least so far."""
    least_used = candidates[uses[candidates] == uses[candidates].min()]
    return int(rng.choice(least_used))


def grow_polygon(stratum: Stratum, target: Target, seed: int, regions, rng) -> tuple:
    """Grow from the seed; mixed polygons grow a held-out core first, then expand."""
    region, held_out = regions
    if not stratum.mixed:
        return grow((seed,), region, target, rng)
    held_out_share = 1.0 - target.familiar_fraction
    core = grow(
        (seed,), held_out, Target(target.area * held_out_share, 0.0, target.maximum_area), rng
    )
    # Grow at least enough that the core stays within the held-out share.
    area = max(target.area, core.area / held_out_share)
    expanded = Target(area, target.familiar_fraction, target.maximum_area)
    return grow(tuple(sorted(core.atoms)), region, expanded, rng)


def accept(stratum: Stratum, target: Target, grown, region: Region, shard: Shard) -> dict | None:
    """The polygon's record, or None if it is out of band or has pinholes.

    Repeats of an accepted polygon are rejected by the caller.
    """
    members = tuple(sorted(grown.atoms))
    if not stratum.size.low <= grown.area < stratum.size.high:
        return None
    if stratum.split == "test" and not in_overlap_band(grown.familiar_fraction, stratum.overlap):
        return None
    metrics = shape_metrics(members, region.graph, allowed=region.allowed)
    if metrics.pinholes:
        return None
    return {
        "polygon_id": polygon_id(stratum.split, shard.scale, shard.fold, members),
        "split": stratum.split,
        "scale_degrees": shard.scale,
        "fold": shard.fold,
        "size_band": stratum.size.name,
        "overlap_band": stratum.overlap.name if stratum.overlap else None,
        "target_area_km2": target.area,
        "area_km2": grown.area,
        "familiar_area_fraction": grown.familiar_fraction,
        "boundary_edges": metrics.boundary_edges,
        "graph_compactness": metrics.compactness,
        "enclosed_gap_count": metrics.pinholes,
        "member_indices": members,
    }


def polygon_id(split: str, scale: float, fold: int, members: tuple[int, ...]) -> str:
    """A stable id from the polygon's membership, e.g. `train-10-0-6b4709e668ce0aab`.

    The hash covers canonical JSON of the scale (as a float, e.g. 10.0), fold, split,
    and sorted members, so identical polygons always get identical ids.
    """
    content = {"scale": float(scale), "fold": int(fold), "split": split, "members": members}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return f"{split}-{scale:g}-{fold}-{hashlib.sha256(canonical.encode()).hexdigest()[:16]}"


# --- 3. Growing one polygon ----------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """Where a polygon may grow, and the per-atom facts growth needs."""

    graph: Adjacency
    areas: np.ndarray  # (atoms,) km^2
    centers: np.ndarray  # (atoms, 3) unit vectors
    allowed: np.ndarray  # (atoms,) bool: may this polygon include the atom?
    familiar: np.ndarray  # (atoms,) bool: is the atom in a training fold?


@dataclass(frozen=True)
class Target:
    """What growth aims for."""

    area: float
    familiar_fraction: float
    maximum_area: float | None  # stop before exceeding this, if set


def grow(seeds: tuple[int, ...], region: Region, target: Target, rng: np.random.Generator) -> Grown:
    """Grow a polygon from `seeds` toward `target`, then fill its pinholes."""
    if not seeds or not all(region.allowed[atom] for atom in seeds):
        raise ValueError("seed atoms must be nonempty and allowed")
    chosen = {int(atom) for atom in seeds}
    # Seed areas are summed and seed centers averaged in set-iteration order; the order
    # changes the last bits of the float sums, which the released pools depend on.
    seed_array = np.fromiter(chosen, dtype=np.int64)
    familiar_seeds = seed_array[region.familiar[seed_array]]
    grown = Grown(
        chosen, float(region.areas[seed_array].sum()), float(region.areas[familiar_seeds].sum())
    )
    frontier = Frontier(region, region.centers[seed_array].mean(axis=0), rng)
    for atom in sorted(chosen):
        frontier.add_neighbors_of(atom, grown)
    while _has_candidates(frontier, grown) and grown.needs_growth(target):
        atom = frontier.take(_best_kind(frontier, grown, target))
        grown.add(atom, region)
        frontier.add_neighbors_of(atom, grown)
    fill_pinholes(grown, frontier, target.maximum_area)
    return grown


@dataclass
class Grown:
    """A polygon while it grows."""

    atoms: set[int]
    area: float
    familiar_area: float

    @property
    def familiar_fraction(self) -> float:
        """The share of the polygon's area in training folds."""
        return self.familiar_area / self.area

    def add(self, atom: int, region: Region) -> None:
        """Add one atom and its area."""
        self.atoms.add(atom)
        self.area += float(region.areas[atom])
        if region.familiar[atom]:
            self.familiar_area += float(region.areas[atom])

    def needs_growth(self, target: Target) -> bool:
        """Below the target area or fraction, and still under the size ceiling."""
        below_target = (
            self.area < target.area
            or self.familiar_fraction + FRACTION_TOLERANCE < target.familiar_fraction
        )
        return below_target and (target.maximum_area is None or self.area < target.maximum_area)


@dataclass
class Frontier:
    """Unchosen allowed atoms touching the polygon, in two ranked queues.

    Queues hold (-chosen neighbors, jittered distance, jitter, atom). An atom is pushed
    again whenever it gains a chosen neighbor; older entries for it are skipped.
    """

    region: Region
    origin: np.ndarray
    rng: np.random.Generator
    chosen_neighbors: dict[int, int] = field(default_factory=dict)
    jitters: dict[int, float] = field(default_factory=dict)
    queues: tuple[list, list] = field(default_factory=lambda: ([], []))

    def add_neighbors_of(self, atom: int, grown: Grown) -> None:
        """Count `atom` as chosen for each allowed neighbor, and rank those neighbors."""
        for neighbor in map(int, self.region.graph[atom]):
            if not self.region.allowed[neighbor] or neighbor in grown.atoms:
                continue
            self.chosen_neighbors[neighbor] = self.chosen_neighbors.get(neighbor, 0) + 1
            jitter = self._jitter(neighbor)
            distance = float(np.linalg.norm(self.region.centers[neighbor] - self.origin))
            entry = (
                -self.chosen_neighbors[neighbor],
                distance * (1.0 + JITTER_SCALE * jitter),
                jitter,
                neighbor,
            )
            heapq.heappush(self.queues[int(self.region.familiar[neighbor])], entry)

    def _jitter(self, atom: int) -> float:
        # A value is drawn on EVERY visit and only the first draw per atom is kept. The extra
        # draws still advance the generator, and the released pools depend on them.
        draw = float(self.rng.uniform(0.0, 1.0))
        return self.jitters.setdefault(atom, draw)

    def best(self, kind: int, grown: Grown) -> tuple | None:
        """The top current entry of one queue, discarding stale entries."""
        queue = self.queues[kind]
        while queue:
            negative_count, _, _, atom = queue[0]
            if atom not in grown.atoms and -negative_count == self.chosen_neighbors.get(atom, 0):
                return queue[0]
            heapq.heappop(queue)
        return None

    def take(self, kind: int) -> int:
        """Remove and return the top entry's atom (call `best` first)."""
        return heapq.heappop(self.queues[kind])[3]


def _has_candidates(frontier: Frontier, grown: Grown) -> bool:
    return frontier.best(HELD_OUT, grown) is not None or frontier.best(FAMILIAR, grown) is not None


def _best_kind(frontier: Frontier, grown: Grown, target: Target) -> int:
    """Which queue to take from: the one whose top atom lands nearest the target fraction."""
    needs_familiar = grown.familiar_fraction < target.familiar_fraction
    kinds = (
        (FAMILIAR,) if needs_familiar and frontier.best(FAMILIAR, grown) else (HELD_OUT, FAMILIAR)
    )
    options = []
    for kind in kinds:
        entry = frontier.best(kind, grown)
        if entry is None:
            continue
        atom_area = frontier.region.areas[entry[3]]
        familiar_after = grown.familiar_area + (atom_area if kind == FAMILIAR else 0.0)
        miss = abs(familiar_after / (grown.area + atom_area) - target.familiar_fraction)
        options.append((miss, *entry[:3], kind, entry[3]))
    return min(options)[4]


def fill_pinholes(grown: Grown, frontier: Frontier, maximum_area: float | None) -> None:
    """Add enclosed allowed atoms (see `shape.is_pinhole`), nearest to the origin first.

    This closes atom-sized holes, while true water and coast gaps, which are not in the
    graph, stay open. A pinhole that would push the polygon past `maximum_area` is left
    for the acceptance check to reject.
    """
    region = frontier.region
    while True:
        enclosed = [
            atom
            for atom, count in frontier.chosen_neighbors.items()
            if atom not in grown.atoms
            and region.graph.degree(atom) >= MIN_PINHOLE_NEIGHBORS
            and count == region.graph.degree(atom)
            and (maximum_area is None or grown.area + region.areas[atom] < maximum_area)
        ]
        if not enclosed:
            return
        atom = min(enclosed, key=lambda a: (np.linalg.norm(region.centers[a] - frontier.origin), a))
        grown.add(atom, region)
        frontier.add_neighbors_of(atom, grown)
