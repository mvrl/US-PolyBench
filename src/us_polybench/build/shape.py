"""Graph measures of a polygon: its perimeter, compactness, pinholes, and connectivity.

These are measured on the atom graph, not on the geometry, so they cost nothing to
compute during growth.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from us_polybench.build.adjacency import Adjacency

# A pinhole is an unchosen atom whose neighbors are all chosen. Requiring at least four
# neighbors keeps coastal and sparsely connected atoms from counting as holes.
MIN_PINHOLE_NEIGHBORS = 4


@dataclass(frozen=True)
class ShapeMetrics:
    """Graph shape of one polygon."""

    boundary_edges: int  # edges from a member atom to a non-member
    compactness: float  # 1 for a square on a four-neighbor grid; lower when thinner
    pinholes: int  # enclosed, unchosen, allowed atoms


def shape_metrics(
    members: Collection[int], graph: Adjacency, allowed: np.ndarray | None = None
) -> ShapeMetrics:
    """Boundary edges, compactness 4 * sqrt(atoms) / boundary edges, and pinholes.

    Pinholes are counted only among `allowed` atoms (all atoms if None).
    """
    chosen = {int(atom) for atom in members}
    boundary_edges, outside = 0, set()
    for atom in chosen:
        for neighbor in map(int, graph[atom]):
            if neighbor not in chosen:
                boundary_edges += 1
                if allowed is None or allowed[neighbor]:
                    outside.add(neighbor)
    compactness = 1.0 if boundary_edges == 0 else 4.0 * np.sqrt(len(chosen)) / boundary_edges
    pinholes = sum(is_pinhole(atom, chosen, graph) for atom in outside)
    return ShapeMetrics(boundary_edges, float(compactness), int(pinholes))


def is_pinhole(atom: int, chosen: Collection[int], graph: Adjacency) -> bool:
    """An unchosen atom with at least four neighbors, all of them chosen."""
    neighbors = graph[atom]
    return len(neighbors) >= MIN_PINHOLE_NEIGHBORS and all(int(n) in chosen for n in neighbors)


def component_areas(graph: Adjacency, allowed: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """For every allowed atom, the total area of its connected component of allowed atoms.

    A seed whose component is smaller than a target area cannot reach that target.
    """
    total = np.zeros(len(graph))
    seen = np.zeros(len(graph), dtype=bool)
    for root in np.flatnonzero(allowed):
        if seen[root]:
            continue
        seen[root] = True
        component, stack = [], [int(root)]
        while stack:
            atom = stack.pop()
            component.append(atom)  # areas summed in visit order: the released pools depend on it
            for neighbor in map(int, graph[atom]):
                if allowed[neighbor] and not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)
        total[component] = areas[component].sum()
    return total


def is_connected(members: Collection[int], graph: Adjacency) -> bool:
    """Whether the member atoms form one connected piece of the graph."""
    remaining = {int(atom) for atom in members}
    if not remaining:
        return False
    stack = [remaining.pop()]
    while stack:
        for neighbor in map(int, graph[stack.pop()]):
            if neighbor in remaining:
                remaining.remove(neighbor)
                stack.append(neighbor)
    return not remaining
