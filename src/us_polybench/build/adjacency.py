"""The atom-contact graph that polygons grow along.

Two ZCTAs are neighbors if they share a border (rook contiguity): a shared border of
positive length, or an overlap from source topology errors. Point-only contacts are
excluded, because a union connected only through a corner looks like two separate pieces.

The graph is stored in compressed sparse row (CSR) form: the neighbors of atom i are
`neighbors[offsets[i]:offsets[i + 1]]`, sorted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely


@dataclass(frozen=True)
class Adjacency:
    """An undirected atom graph in CSR form."""

    offsets: np.ndarray  # (atoms + 1,)
    neighbors: np.ndarray  # (2 * edges,)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, atom: int) -> np.ndarray:
        return self.neighbors[self.offsets[atom] : self.offsets[atom + 1]]

    def degree(self, atom: int) -> int:
        """How many neighbors an atom has."""
        return int(self.offsets[atom + 1] - self.offsets[atom])

    @classmethod
    def load(cls, path: Path) -> Adjacency:
        """Read a graph written by `save`."""
        with np.load(path) as arrays:
            return cls(arrays["offsets"], arrays["neighbors"])

    def save(self, path: Path) -> None:
        """Write the graph as a compressed `.npz` file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, offsets=self.offsets, neighbors=self.neighbors)


def from_edges(atoms: int, left: np.ndarray, right: np.ndarray) -> Adjacency:
    """A symmetric graph from undirected edges, dropping self-loops and duplicates."""
    left, right = np.asarray(left, np.int64), np.asarray(right, np.int64)
    distinct = left != right
    pairs = np.column_stack(
        [np.r_[left[distinct], right[distinct]], np.r_[right[distinct], left[distinct]]]
    )
    pairs = np.unique(pairs, axis=0)  # sorted by atom, then neighbor
    counts = np.bincount(pairs[:, 0], minlength=atoms) if len(pairs) else np.zeros(atoms, np.int64)
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    return Adjacency(offsets, pairs[:, 1].astype(np.int32))


def rook_adjacency(geometries: np.ndarray) -> Adjacency:
    """Neighbors that share a border of positive length or overlap in area."""
    left, right = shapely.STRtree(geometries).query(geometries, predicate="intersects")
    once = left < right
    left, right = left[once], right[once]
    contact = shapely.intersection(geometries[left], geometries[right])
    rook = (shapely.length(contact) > 0) | (shapely.area(contact) > 0)
    return from_edges(len(geometries), left[rook], right[rook])

