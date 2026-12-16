"""The data builders' rules on small synthetic inputs: ranks, label templates, draws, growth."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from us_polybench.build import growth, pools, splits
from us_polybench.build.adjacency import from_edges
from us_polybench.build.labels import forest, terrain
from us_polybench.build.labels.distribution import distribution_labels, national_rank
from us_polybench.build.labels.template import RANK_BINS, polygon_stats, rank_sums, value_rank
from us_polybench.tasks import TASKS

# --- Ranks ---


def test_tied_values_share_their_midpoint_rank():
    value = np.array([3.0, 1.0, 3.0, 2.0, 3.0, np.nan])
    weight = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 5.0])
    rank = value_rank(value, weight)
    # Weight below 3.0 is 3 of 6; the three 3.0s hold 3 more: their midpoint is 4.5 / 6.
    assert rank[0] == rank[2] == rank[4] == pytest.approx(4.5 / 6)
    assert rank[1] == pytest.approx(1 / 6) and rank[3] == pytest.approx(2.5 / 6)
    assert np.isnan(rank[5])


def test_ranks_do_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    value = rng.integers(1, 8, 200).astype(float)  # 7 classes, as FIA's site classes
    weight = rng.uniform(0.1, 1.0, 200)
    order = rng.permutation(200)
    # Equal up to the order of float sums.
    assert np.allclose(value_rank(value, weight)[order], value_rank(value[order], weight[order]),
                       rtol=0, atol=1e-12)
    # `national_rank` orders ties by row, so permuting rows changes ranks: forest must not use it.
    assert not np.allclose(national_rank(value, weight)[order],
                           national_rank(value[order], weight[order]))


def test_forest_labels_do_not_depend_on_the_order_of_tied_conditions():
    rng = np.random.default_rng(1)
    atom = rng.integers(0, 10, 300)
    value, weight = rng.integers(1, 8, 300).astype(float), rng.uniform(0.1, 1.0, 300)
    members = sparse.csr_matrix((np.ones(10), (np.arange(10) // 5, np.arange(10))), shape=(2, 10))
    order = rng.permutation(300)
    first = forest.unit_stats(members, atom, value, weight, 10)
    again = forest.unit_stats(members, atom[order], value[order], weight[order], 10)
    for metric in ("mean", "sd", "p10", "p90"):
        assert np.allclose(first[metric], again[metric])


# --- Label templates ---


def test_polygon_stats_are_the_units_weighted_rank_statistics():
    rng = np.random.default_rng(2)
    atom, rank, weight = rng.integers(0, 6, 500), rng.uniform(0, 1, 500), rng.uniform(0, 2, 500)
    members = sparse.csr_matrix(np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], float))
    stats = polygon_stats(members, *rank_sums(atom, rank, weight, 6))
    first = atom < 3
    r, w = rank[first], weight[first]
    mean = np.average(r, weights=w)
    assert stats["mean"][0] == pytest.approx(mean)
    assert stats["sd"][0] == pytest.approx(np.sqrt(np.average((r - mean) ** 2, weights=w)))
    order = np.argsort(r)
    p10 = r[order][np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.1)]
    assert abs(stats["p10"][0] - p10) <= 1 / RANK_BINS


def toy_pool(sizes):
    """Polygons over consecutive atoms, with these numbers of atoms."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    return pd.DataFrame({"polygon_id": [f"p{i}" for i in range(len(sizes))],
                         "member_indices": [np.arange(s, s + n) for s, n in zip(starts, sizes, strict=True)]})


def test_distribution_template_weights_people_and_screens_coverage_and_spread():
    pool = toy_pool([2, 2, 25])
    rank = np.r_[0.2, 0.8, 0.5, np.nan, np.linspace(0, 1, 25)]
    people = np.r_[3.0, 1.0, 1.0, 0.0, np.ones(25)]
    land = np.r_[1.0, 1.0, 1.0, 1.0, np.ones(25)]
    out = distribution_labels(pool, {"income": rank}, people, land, 0.95)
    assert out["label__income_mean"][0] == pytest.approx((3 * 0.2 + 0.8) / 4)
    assert not out["eligible__income_mean"][1]  # half its land has no data
    assert out["eligible__income_mean"][2] and out["eligible__income_sd"][2]
    assert not out["eligible__income_sd"][0]  # a spread needs 20 atoms


# --- Draws ---


def test_stratified_draws_equal_counts_per_sub_bin_or_all_a_sub_bin_has():
    bins = np.r_[np.zeros(50), np.ones(50), np.full(3, 2), np.full(40, 3)].astype(int)
    candidates = np.arange(len(bins))
    drawn = splits.stratified(np.random.default_rng(0), candidates, bins, 40)
    assert np.array_equal(np.bincount(bins[drawn], minlength=4), [10, 10, 3, 10])
    assert np.array_equal(drawn, np.sort(drawn)) and len(set(drawn)) == len(drawn)


def test_sub_bins_are_quarter_decades_within_a_band():
    pool = pd.DataFrame({"size_band": ["lt_1k"] * 4 + ["1k_10k"],
                         "area_km2": [100.0, 180.0, 999.0, 560.0, 1000.0]})
    assert splits.sub_bins(pool).tolist() == [0, 1, 3, 2, 0]


def test_folds_hold_balanced_shares_of_the_land():
    land = np.random.default_rng(3).uniform(1, 2, 40)
    fold, draw, balanced = splits.deal(land, seed=0, scale=10)
    share = np.bincount(fold, land, splits.FOLDS) / land.sum()
    assert balanced and share.min() >= splits.LOW and share.max() <= splits.HIGH
    assert np.array_equal(fold, splits.deal(land, seed=0, scale=10)[0])


def test_every_paper_split_has_its_counts():
    assert {task.splits for task in TASKS.values()} == set(splits.SPLITS)


# --- Growth ---


def grid_atoms(n=12, area=60.0):
    """An n x n grid of atoms sharing edges, about 0.1 degree apart."""
    index = np.arange(n * n).reshape(n, n)
    left = np.r_[index[:, :-1].ravel(), index[:-1, :].ravel()]
    right = np.r_[index[:, 1:].ravel(), index[1:, :].ravel()]
    graph = from_edges(n * n, left, right)
    lat, lon = np.divmod(np.arange(n * n), n)
    areas = np.full(n * n, area)
    reach = growth.component_areas(graph, np.ones(n * n, bool), areas)
    return growth.Atoms(graph, areas, growth.unit_vectors(40 + 0.1 * lat, -100 + 0.1 * lon), reach)


def test_pool_polygons_are_connected_in_band_and_reproducible():
    atoms = grid_atoms()
    band = pools.grow_band(atoms, seed=0, band="lt_1k", count=30)
    assert len(band) == 30 and band.member_indices.map(tuple).is_unique
    assert band.area_km2.between(100.0, 1000.0, inclusive="left").all()
    from us_polybench.build.shape import is_connected

    assert all(is_connected(m, atoms.graph) for m in band.member_indices)
    again = pools.grow_band(atoms, seed=0, band="lt_1k", count=30)
    assert band.member_indices.tolist() == again.member_indices.tolist()
    other = pools.grow_band(atoms, seed=0, band="lt_1k", count=30, chunk=1)
    assert band.member_indices.tolist() != other.member_indices.tolist()


# --- Terrain ---


def test_slope_of_a_tilted_plane():
    step = 1 / 3600
    rise = 10.0  # metres per row, falling to the south
    z = np.tile(rise * np.arange(50)[::-1, None], (1, 40))
    slope = terrain.horn_slope(z, lat_top=40.0, step_deg=step)
    dy = terrain.EARTH_RADIUS_M * np.deg2rad(step)
    assert np.allclose(slope[1:-1, 1:-1], np.rad2deg(np.arctan(rise / dy)))
