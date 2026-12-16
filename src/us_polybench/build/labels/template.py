"""The pieces every label builder shares: a seed's pool polygons and their atoms, and census's
template (`distribution`) summed over atoms when the units it ranks are not the atoms themselves
(forest plots, acres of a slope), from per-atom weighted sums and rank histograms.

- `pool_table`, `membership`: a bank's pool polygons sorted by id, and the CSR (polygons x atoms)
  of their member atoms.
- `value_rank`: national ranks of values by weight, equal values sharing their midpoint.
- `rank_sums`, `polygon_stats`: per atom, the weight and the weighted sums of rank and squared
  rank, and a weighted rank histogram of `RANK_BINS` bins; per polygon (its atoms' sums summed),
  the mean and SD of its units' ranks (exact) and the 10th and 90th percentiles (to a bin).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from us_polybench import data

RANK_BINS = 1000  # quantiles to 0.001 in rank
STATS_BLOCK = 20_000  # polygons whose cumulative histograms are held at once


def pool_table(bank: str) -> pd.DataFrame:
    """Every pool polygon of a bank (polygon_id, size_band, member_indices as arrays), sorted by
    id."""
    files = sorted((data.root() / "pools" / bank).glob("*.parquet"))
    pool = pd.concat(pd.read_parquet(p, columns=["polygon_id", "size_band", "member_indices"])
                     for p in files)  # fmt: skip
    pool = pool.drop_duplicates("polygon_id").sort_values("polygon_id").reset_index(drop=True)
    return pool.assign(member_indices=pool.member_indices.map(np.asarray))


def membership(pool: pd.DataFrame, atoms: int) -> sparse.csr_matrix:
    """(polygons, atoms) ones where an atom is a member of a polygon."""
    lengths = pool.member_indices.map(len).to_numpy()
    members = np.concatenate(pool.member_indices.to_list())
    return sparse.csr_matrix((np.ones(lengths.sum()), members, np.r_[0, np.cumsum(lengths)]),
                             shape=(len(pool), atoms))  # fmt: skip


def value_rank(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Each entry's national rank in [0, 1] by weight; equal values share their midpoint."""
    known = np.isfinite(value)
    levels, inverse = np.unique(value[known], return_inverse=True)
    mass = np.bincount(inverse, weight[known], len(levels))
    mid = (np.cumsum(mass) - mass / 2) / mass.sum()
    rank = np.full(len(value), np.nan)
    rank[known] = mid[inverse]
    return rank


def rank_sums(atom: np.ndarray, rank: np.ndarray, weight: np.ndarray, atoms: int):
    """Per atom: (atoms, 3) weight and weighted sums of rank and squared rank, and (atoms,
    `RANK_BINS`) a weighted rank histogram, over the units with a rank and a positive weight."""
    ok = np.isfinite(rank) & (weight > 0)
    a, r, w = atom[ok], rank[ok], weight[ok]
    sums = np.stack([np.bincount(a, x, atoms) for x in (w, w * r, w * r**2)], 1)
    b = np.minimum((r * RANK_BINS).astype(np.int64), RANK_BINS - 1)
    return sums, sparse.csr_matrix((w, (a, b)), shape=(atoms, RANK_BINS))


def polygon_stats(members: sparse.csr_matrix, sums, hist) -> dict[str, np.ndarray]:
    """Each polygon's weight with a rank (`known`), the mean and SD (exact), and the 10th and 90th
    percentiles (each its bin's centre) of its units' ranks."""
    total, s1, s2 = (members @ sums).T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean, second = s1 / total, s2 / total
    out = {"known": total, "mean": mean, "sd": np.sqrt(np.maximum(second - mean**2, 0))}
    for start in range(0, members.shape[0], STATS_BLOCK):
        cumulative = np.cumsum((members[start : start + STATS_BLOCK] @ hist).toarray(), axis=1)
        for name, q in (("p10", 0.1), ("p90", 0.9)):
            reach = cumulative >= q * cumulative[:, -1:]
            out.setdefault(name, []).append((reach.argmax(axis=1) + 0.5) / RANK_BINS)
    for name in ("p10", "p90"):
        out[name] = np.where(total > 0, np.concatenate(out[name]), np.nan)
    return out
