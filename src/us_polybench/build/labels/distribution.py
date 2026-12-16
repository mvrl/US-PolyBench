"""Distribution labels: one template of metrics for every variable, per polygon.

For a variable (say median household income) over a polygon's atoms, each weighted by
its population, every atom first gets its **national rank**: the population-weighted
share of the country's people living in atoms with a lower value (the midpoint of its
own people), in [0, 1]. Ranks put every variable on one scale and are unaffected by
top-coding. From the ranks of a polygon's residents come four metrics:

| metric | quality       | definition                             |
|--------|---------------|----------------------------------------|
| `mean` | center        | mean rank                              |
| `sd`   | spread        | standard deviation of ranks            |
| `p10`  | lower extreme | 10th percentile of residents' ranks    |
| `p90`  | upper extreme | 90th percentile of residents' ranks    |

A polygon is eligible for a metric if atoms with data cover `COVERAGE_THRESHOLD` of its
land. `sd`, `p10`, and `p90` also need `MINIMUM_ATOMS_SPREAD` atoms: labels see one value
per atom, so a polygon of few atoms shows too little of its spread and extremes. Below
about 20 atoms, polygon size alone explained 0.4-0.6 of such metrics' variance; above,
the rest is largely the real tendency of large regions to be more varied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COVERAGE_THRESHOLD = 0.95  # atoms with data must cover this share of a polygon's land
METRICS = ("mean", "sd", "p10", "p90")
MINIMUM_ATOMS_SPREAD = 20
MINIMUM_ATOMS = {
    "sd": MINIMUM_ATOMS_SPREAD,
    "p10": MINIMUM_ATOMS_SPREAD,
    "p90": MINIMUM_ATOMS_SPREAD,
}


def national_rank(values: np.ndarray, people: np.ndarray) -> np.ndarray:
    """Each atom's population-weighted national rank in [0, 1]; NaN where missing."""
    valid = np.isfinite(values) & np.isfinite(people) & (people > 0)
    order = np.flatnonzero(valid)[np.argsort(values[valid], kind="stable")]
    below = np.cumsum(people[order]) - people[order] / 2
    rank = np.full(len(values), np.nan)
    rank[order] = below / people[order].sum()
    return rank


def distribution_labels(
    bank: pd.DataFrame,
    ranks: dict[str, np.ndarray],
    people: np.ndarray,
    land: np.ndarray,
    coverage_threshold: float,
) -> dict[str, np.ndarray]:
    """label/eligible columns for every variable x metric, for one shard's polygons."""
    polygon = np.repeat(np.arange(len(bank)), bank.member_indices.map(len).to_numpy())
    atom = np.concatenate(bank.member_indices.to_list()).astype(np.int64)
    atoms_per_polygon = np.bincount(polygon, minlength=len(bank))
    columns = {}
    for variable, rank in ranks.items():
        values = _metrics(polygon, atom, rank, people, len(bank))
        valid = np.isfinite(rank[atom]) & (people[atom] > 0)
        land_with_data = np.bincount(polygon, land[atom] * valid, len(bank))
        covered = land_with_data >= coverage_threshold * np.bincount(polygon, land[atom], len(bank))
        for metric, value in values.items():
            eligible = covered & np.isfinite(value)
            eligible &= atoms_per_polygon >= MINIMUM_ATOMS.get(metric, 1)
            columns[f"label__{variable}_{metric}"] = np.where(eligible, value, np.nan)
            columns[f"eligible__{variable}_{metric}"] = eligible
    return columns


def _metrics(polygon, atom, rank, people, polygons: int) -> dict[str, np.ndarray]:
    """The four metrics of one variable, from residents' ranks (population weights)."""
    valid = np.isfinite(rank[atom]) & (people[atom] > 0)
    polygon, atom = polygon[valid], atom[valid]
    r, w = rank[atom], people[atom]
    total = np.bincount(polygon, w, polygons)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(polygon, w * r, polygons) / total
        second = np.bincount(polygon, w * r**2, polygons) / total
    p10, p90 = _weighted_quantiles(polygon, r, w, (0.1, 0.9), polygons)
    return {
        "mean": mean,
        "sd": np.sqrt(np.maximum(second - mean**2, 0)),
        "p10": p10,
        "p90": p90,
    }


def _weighted_quantiles(
    polygon, ranks, weights, quantiles: tuple[float, ...], polygons: int
) -> list[np.ndarray]:
    """Per polygon and quantile q, the smallest rank whose cumulative weight share reaches q.

    Ranks lie in [0, 1], so sorting by polygon + rank / 2 orders pairs by polygon, then
    rank, in a single sort shared by all the quantiles.
    """
    order = np.argsort(polygon + ranks / 2, kind="stable")
    group, value, weight = polygon[order], ranks[order], weights[order]
    total = np.bincount(group, weight, polygons)
    start = np.r_[0, np.cumsum(total)][:-1]
    share = np.minimum((np.cumsum(weight) - start[group]) / total[group], 1.0)
    key, results = group + share, []
    for q in quantiles:
        position = np.minimum(np.searchsorted(key, np.arange(polygons) + q), len(value) - 1)
        result = value[position]
        result[(total == 0) | (group[position] != np.arange(polygons))] = np.nan
        results.append(result)
    return results
