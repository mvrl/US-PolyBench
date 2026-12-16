"""Folds, and the train/test polygons of every evaluation of a split, from a seed's pool.

    python -m us_polybench.build splits county-s0 corn_census     # bank, split (`SPLITS`)

A split is drawn among the polygons labelled for its task (`splits/<bank>/<split>/eligible.parquet`,
written by the task's label builder), with the counts of `SPLITS`.

1. **Folds**, per scale (10 and 20 degrees): the cells holding the bank's land are dealt to five
   folds at random (a permutation, round robin), redrawn until every fold holds 15-25% of the land;
   if no draw of `DRAWS` passes, the most balanced is kept. They depend on the land only, so every
   split of a bank shares them (`splits/<bank>/folds-<S>deg.parquet`).
2. **Candidates**, per evaluation (scale, held-out fold): a polygon is a test candidate with at
   least `MIN_HELD_OUT` of its land in held-out cells, a training candidate with none, else dropped.
3. **Draws**, per size band: `train` training and `test` test polygons at random, equally from each
   of the band's `SUB_BINS` quarter-decade sub-bins of area (all of a sub-bin's, where it has
   fewer), so train and test have the same size distribution. Strictly (`min_test` None) any band
   short of the counts refuses the split; with `min_test`, a band with fewer test polygons is not
   scored in that evaluation (its test polygons dropped, its training ones kept): a task whose
   subject is absent from some held-out regions (crops, cropland).
4. **Inner splits** for tuning, within each evaluation's training polygons: for every other fold j,
   fit = those with none of their land in j, val = those with at least `MIN_HELD_OUT` in it (all
   of them when `fit`/`val` are 0; else that many per band, equally per sub-bin).

Output under splits/<bank>/<split>/: <S>deg-fold<k>.parquet (polygon_id, split, size_band,
held_out_share), <S>deg-fold<k>-inner.parquet (polygon_id, inner_fold, role, size_band), and
summary.json (fold shares, candidates and drawn counts).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from us_polybench import data, tasks
from us_polybench.build import inventory
from us_polybench.build.folds import FOLDS, cell_ids
from us_polybench.build.paths import eligible_path, parse_bank
from us_polybench.build.pools import SIZE_BANDS

SCALES = tasks.SCALES
LOW, HIGH = 0.15, 0.25  # every fold's share of the land
DRAWS = 2000  # deals tried before keeping the most balanced
MIN_HELD_OUT = 0.10  # a test polygon's least share of land in held-out cells
SUB_BINS = tasks.SUB_BINS  # equal draws per quarter decade of area within each band


@dataclass(frozen=True)
class Counts:
    """Polygons drawn per size band per evaluation (fit, val: 0 draws every candidate)."""

    train: int
    test: int
    fit: int = 0
    val: int = 0
    min_test: int | None = None  # None: refuse a split short anywhere


ZIP_COUNTS, CROP_COUNTS = Counts(4000, 900), Counts(2000, 400, min_test=50)
SPLITS = {  # the paper's splits (`tasks.TASKS[...].splits`): their counts per band
    "census": ZIP_COUNTS, "pdfm_health": ZIP_COUNTS, "housing": ZIP_COUNTS,
    "lcmap_lcc": ZIP_COUNTS, "slope": Counts(4000, 900, min_test=50),
    **{f"{crop}_census": CROP_COUNTS for crop in ("corn", "soybeans", "winter_wheat")},
}  # fmt: skip


# --- 1. Folds --------------------------------------------------------------------------------


def deal(land_per_cell: np.ndarray, seed: int, scale: int) -> tuple[np.ndarray, int, bool]:
    """Each cell's fold, the draw used, and whether every fold holds LOW-HIGH of the land."""
    share = land_per_cell / land_per_cell.sum()
    best = None
    for draw in range(DRAWS):
        fold = np.random.default_rng([seed, scale, draw]).permutation(len(share)) % FOLDS
        s = np.bincount(fold, share, FOLDS)
        if s.min() >= LOW and s.max() <= HIGH:
            return fold, draw, True
        if best is None or s.max() - s.min() < best[0]:
            best = (s.max() - s.min(), fold, draw)
    return best[1], best[2], False


def held_out_shares(pool: pd.DataFrame, atom_fold: np.ndarray, land: np.ndarray) -> np.ndarray:
    """(polygons, folds): the share of each polygon's land in each fold."""
    members = np.concatenate(pool.member_indices.map(np.asarray).to_numpy())
    owner = np.repeat(np.arange(len(pool)), pool.member_indices.map(len).to_numpy())
    per = np.bincount(owner * FOLDS + atom_fold[members], land[members], len(pool) * FOLDS)
    per = per.reshape(-1, FOLDS)
    return per / per.sum(1, keepdims=True)


# --- 2-3. Draws ------------------------------------------------------------------------------


def sub_bins(pool: pd.DataFrame) -> np.ndarray:
    """(polygons,) quarter-decade sub-bin of each polygon's area within its size band."""
    low = pool.size_band.map({b.name: b.low for b in SIZE_BANDS}).to_numpy()
    ratio = pool.area_km2.to_numpy() / low
    return np.clip(np.floor(SUB_BINS * np.log10(ratio)).astype(int), 0, SUB_BINS - 1)


def stratified(rng, candidates: np.ndarray, bins: np.ndarray, n: int) -> np.ndarray:
    """n of the candidates, n / SUB_BINS from each sub-bin (or all a sub-bin has), sorted."""
    picks = [
        rng.choice(c, min(n // SUB_BINS, len(c)), replace=False)
        for c in (candidates[bins[candidates] == q] for q in range(SUB_BINS))
    ]
    return np.sort(np.concatenate(picks))


def band_tally(in_band, test, train, bins) -> dict:
    """A band's candidate counts in one evaluation."""
    return {
        "test_candidates": len(test),
        "train_candidates": len(train),
        "dropped": int(in_band.sum()) - len(test) - len(train),
        "test_candidates_min_sub_bin": int(np.bincount(bins[test], minlength=SUB_BINS).min()),
        "train_candidates_min_sub_bin": int(np.bincount(bins[train], minlength=SUB_BINS).min()),
    }


def evaluation(pool, share, bins, seed, scale, fold, counts: Counts):
    """The drawn polygons of one evaluation, and its candidate and drawn counts per band; a band
    the pool lacks is skipped, keeping every band's random stream at its position."""
    s = share[:, fold]
    rows, tally = [], {}
    for position, band in enumerate(b.name for b in SIZE_BANDS):
        in_band = (pool.size_band == band).to_numpy()
        if not in_band.any():
            continue
        rng = np.random.default_rng([seed, scale, fold, position])
        test = np.flatnonzero(in_band & (s >= MIN_HELD_OUT))
        train = np.flatnonzero(in_band & (s == 0))
        tally[band] = band_tally(in_band, test, train, bins)
        for split, candidates, n in (("test", test, counts.test), ("train", train, counts.train)):
            chosen = stratified(rng, candidates, bins, n)
            tally[band][split] = len(chosen)
            rows.append(pd.DataFrame({"polygon_id": pool.polygon_id.to_numpy()[chosen],
                                      "split": split, "size_band": band,
                                      "held_out_share": s[chosen]}))  # fmt: skip
    return pd.concat(rows, ignore_index=True), tally


def skip_thin(drawn: pd.DataFrame, tally: dict, min_test: int):
    """Drop the test polygons of the bands with fewer than `min_test` of them: that band is not
    scored in this evaluation; its training polygons stay."""
    thin = [band for band, c in tally.items() if c["test"] < min_test]
    for band in thin:
        tally[band]["skipped"] = True
    keep = ~(drawn.size_band.isin(thin) & drawn.split.eq("test")).to_numpy()
    return drawn[keep].reset_index(drop=True), tally


# --- 4. Inner splits -------------------------------------------------------------------------


def inner_splits(pool, share, bins, train_rows, seed, scale, fold, counts: Counts):
    """Fit and val polygons of each inner split of one evaluation, and their counts per band."""
    rows, tally = [], {}
    band_of = pool.size_band.to_numpy()
    for inner in sorted(set(range(FOLDS)) - {fold}):
        s, tally[inner] = share[train_rows, inner], {}
        for position, band in enumerate(b.name for b in SIZE_BANDS):
            in_band = band_of[train_rows] == band
            rng = np.random.default_rng([seed, scale, fold, inner, position])
            c = {}
            for role, candidates, n in (
                ("fit", train_rows[in_band & (s == 0)], counts.fit),
                ("val", train_rows[in_band & (s >= MIN_HELD_OUT)], counts.val),
            ):
                chosen = stratified(rng, candidates, bins, n) if n else candidates
                c[role] = len(chosen)
                c[f"{role}_candidates_min_sub_bin"] = int(
                    np.bincount(bins[candidates], minlength=SUB_BINS).min()
                )
                rows.append(pd.DataFrame({"polygon_id": pool.polygon_id.to_numpy()[chosen],
                                          "inner_fold": inner, "role": role,
                                          "size_band": band}))  # fmt: skip
            tally[inner][band] = c
    return pd.concat(rows, ignore_index=True), tally


# --- The procedure ---------------------------------------------------------------------------


def read_pool(bank: str, eligible: Path | None) -> pd.DataFrame:
    """The bank's pool in its files' order, restricted to a task's labelled polygons."""
    files = sorted((data.root() / "pools" / bank).glob("*.parquet"))
    pool = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    pool = pool.drop_duplicates("polygon_id", ignore_index=True)
    if eligible is not None:
        keep = pd.read_parquet(eligible, columns=["polygon_id"]).polygon_id
        pool = pool[pool.polygon_id.isin(keep)].reset_index(drop=True)
    return pool


def land_of(bank: str) -> tuple[pd.DataFrame, np.ndarray]:
    """The bank's atom table and each atom's land (zero outside the bank's region)."""
    name, region, _ = parse_bank(bank)
    table = inventory.atoms(name)
    land = table.land_area_km2.to_numpy(np.float64)
    if region:
        land = np.where(inventory.region_mask(table, region), land, 0.0)
    return table, land


def shortfalls(scale, fold, tally, inner_tally, counts: Counts) -> list[str]:
    """The bands and inner splits short of the counts (none when thin bands are skipped)."""
    if counts.min_test is not None:
        return []
    short = [
        f"{scale}deg fold {fold} {band}"
        for band, c in tally.items()
        if c["train"] < counts.train or c["test"] < counts.test
    ]
    return short + [
        f"{scale}deg fold {fold} inner {j} {band}"
        for j, c in inner_tally.items()
        for band, cb in c.items()
        if (counts.fit and cb["fit"] < counts.fit) or (counts.val and cb["val"] < counts.val)
    ]


def scale_folds(table, land, seed, scale, files: dict) -> tuple[np.ndarray, dict]:
    """The scale's cells dealt to folds (into `files`): each atom's fold, and the summary entry."""
    cells, cell_of_atom = np.unique(cell_ids(table.lat, table.lon, scale), return_inverse=True)
    land_per_cell = np.bincount(cell_of_atom, land, len(cells))
    has_land = land_per_cell > 0
    fold_of_cell = np.full(len(cells), -1)
    fold_of_cell[has_land], draw, balanced = deal(land_per_cell[has_land], seed, scale)
    files[f"folds-{scale}deg.parquet"] = pd.DataFrame(
        {"cell_id": cells[has_land], "fold": fold_of_cell[has_land],
         "land_km2": land_per_cell[has_land]}
    )  # fmt: skip
    atom_fold = np.where(fold_of_cell[cell_of_atom] < 0, 0, fold_of_cell[cell_of_atom])
    fold_land = np.bincount(fold_of_cell[has_land], land_per_cell[has_land], FOLDS) / land.sum()
    print(f"{scale}deg: draw {draw} ({'balanced' if balanced else 'most balanced'}), "
          f"fold shares {(100 * fold_land).round(1).tolist()}", flush=True)  # fmt: skip
    entry = {"cells": int(has_land.sum()), "draw": int(draw), "balanced": bool(balanced),
             "fold_land_share": fold_land.round(4).tolist(), "evaluations": {}}  # fmt: skip
    return atom_fold, entry


def scale_splits(pool, table, land, bins, seed, scale, counts: Counts, files: dict):
    """One scale's folds and evaluations into `files`; its summary entry and shortfalls."""
    atom_fold, entry = scale_folds(table, land, seed, scale, files)
    share = held_out_shares(pool, atom_fold, land)
    position_of, short = pd.Series(np.arange(len(pool)), index=pool.polygon_id), []
    for fold in range(FOLDS):
        drawn, tally = evaluation(pool, share, bins, seed, scale, fold, counts)
        if counts.min_test is not None:
            drawn, tally = skip_thin(drawn, tally, counts.min_test)
        train_ids = drawn.polygon_id[drawn.split == "train"]
        train_rows = np.sort(position_of.reindex(train_ids).to_numpy())
        inner, inner_tally = inner_splits(pool, share, bins, train_rows, seed, scale, fold, counts)
        files[f"{scale}deg-fold{fold}.parquet"] = drawn
        files[f"{scale}deg-fold{fold}-inner.parquet"] = inner
        entry["evaluations"][fold] = {**tally, "inner": inner_tally}
        short += shortfalls(scale, fold, tally, inner_tally, counts)
    return entry, short


def assign(bank: str, counts: Counts, split: str | None = None,
           eligible: Path | None = None) -> Path:  # fmt: skip
    """Write a split's (or the bank's) folds and evaluations; returns their folder."""
    if any(n % SUB_BINS for n in (counts.train, counts.test, counts.fit, counts.val)):
        raise ValueError(f"train, test, fit and val must be multiples of {SUB_BINS}")
    pool, (table, land) = read_pool(bank, eligible), land_of(bank)
    bins, out, files, short = sub_bins(pool), data.root() / "splits" / bank / (split or ""), {}, []
    out.mkdir(parents=True, exist_ok=True)
    summary = {"bank": bank, "polygons": len(pool), "train_per_band": counts.train,
               "test_per_band": counts.test, "fit_per_band": counts.fit,
               "val_per_band": counts.val, "min_test": counts.min_test, "scales": {}}  # fmt: skip
    for scale in SCALES:
        summary["scales"][scale], found = scale_splits(
            pool, table, land, bins, parse_bank(bank)[2], scale, counts, files
        )
        short += found
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if short:
        raise SystemExit(f"too few candidates in {len(short)} bands, e.g. {short[:4]}; nothing "
                         f"written but {out / 'summary.json'}")  # fmt: skip
    write_files(out, files, shared=split is not None)
    print(f"wrote {out}", flush=True)
    return out


def write_files(out: Path, files: dict, shared: bool) -> None:
    """The evaluations' files; a split's folds go to the bank's folder, once for every split."""
    for name, frame in files.items():
        is_folds = shared and name.startswith("folds-")
        target = out.parent / name if is_folds else out / name
        if not (is_folds and target.exists()):
            frame.to_parquet(target, index=False)


def main(argv=None) -> None:
    """Draw one of the paper's splits of a bank, among the polygons eligible for it."""
    parser = argparse.ArgumentParser(prog="splits", description=__doc__.split("\n")[0])
    parser.add_argument("bank", help="e.g. zcta-conus-s0, county-s1")
    parser.add_argument("split", choices=list(SPLITS))
    args = parser.parse_args(argv)
    eligible = eligible_path(args.bank, args.split)
    if not eligible.exists():
        raise SystemExit(f"{eligible} missing: build the split's labels and eligible set first")
    assign(args.bank, SPLITS[args.split], args.split, eligible)


if __name__ == "__main__":
    main()
