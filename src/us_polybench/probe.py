"""One evaluation of a task for one method: each target probed on the evaluation's split.

    us-polybench probe census satclip --seed 0 --scale 10 --fold 0 [--chunk 0 --chunks 3]

Steps:
1. Read the evaluation (`Evaluation`): its train and test polygons (sorted by id), its inner
   fit/val splits, the labels of this chunk's targets, and each polygon's size cell (its band and
   quarter decade of area).
2. Prepare the method's pooling on the evaluation's polygons (`Pooling.prepare`); a fixed pooling
   gives every polygon's features once.
3. Per target, among the polygons eligible for it: each candidate of the method's probe (ridge
   penalties; MIND+CP's beta and penalty) is fitted on each inner split's fit polygons and scored
   on its val polygons by MSE, the val polygons weighted so that each size cell weighs the same;
   the lowest mean over the inner splits wins (ties to the earlier candidate: the smaller
   penalty). The winner is refitted on every training polygon and scored on the test polygons. A
   pooling that learns (`Pooling.learns`) is fitted on each set of polygons a probe is fitted on,
   with the labels of the target's variable's statistics (one fit for all of them).
4. Write each target's R^2 (unfloored; the report floors it) overall and per size band, the test
   predictions, and a manifest last (its presence marks a finished chunk).

Output: <out>/<method>/<task>/s<seed>-<S>deg-fold<k>/c<chunk>of<chunks>{.csv,-predictions.parquet,
.json}.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from us_polybench import data
from us_polybench.pooling import Pooling
from us_polybench.ridge import PROBES
from us_polybench.tasks import (
    SIZE_BANDS,
    STATISTICS,
    SUB_BINS,
    TASKS,
    Task,
    bank_of,
    variable_of,
)  # fmt: skip

FITS_KEPT = 24  # probe bases (and learned poolings) kept: every inner split of a few variables
# (a probe class may keep fewer: `kept`; MIND+CP's bases are 1.5 GB each)


@dataclass(frozen=True)
class Evaluation:
    """One explicit split of a task's polygons; row i of `outer`, `cell`, and `labels` is the
    same polygon."""

    bank: str
    outer: pd.DataFrame  # polygon_id, size_band, split ("train" or "test"), sorted by id
    inner: pd.DataFrame  # polygon_id, inner_fold, role ("fit" or "val")
    cell: np.ndarray  # (n,) "<band>/<sub-bin>": the cells tuning weighs equally
    labels: pd.DataFrame  # label__<target>, eligible__<target>, in `outer`'s order
    targets: list[str]
    inputs: dict  # path -> sha256 of every file read


def run(task: str, method: str, pooling: Pooling, seed: int, scale: int, fold: int,  # noqa: PLR0913
        chunk: int = 0, chunks: int = 1, out: Path = Path("results")) -> Path:  # fmt: skip
    """Probe one evaluation (a chunk of its variables) and write its results; returns the stem."""
    started = time.time()
    ev = evaluation(TASKS[task], bank_of(task, seed), scale, fold, chunk, chunks)
    ids = ev.outer.polygon_id.to_numpy(str)
    prepared = (ev.bank, hashlib.sha256(ids.tobytes()).hexdigest())
    if getattr(pooling, "_prepared_for", None) != prepared:  # once per evaluation, not per chunk
        pooling.prepare(ev.bank, ids)
        pooling._prepared_for = prepared
    state = State(ev, pooling, PROBES[pooling.probe])
    rows, frames = [], []
    for target in ev.targets:
        row, frame = probe_target(target, method, state)
        rows.append(row)
        frames.append(frame)
        print(f"{target}: R^2 {row['r2']:.3f} at {time.time() - started:.0f} s", flush=True)
    stem = out / method / task / f"s{seed}-{scale}deg-fold{fold}" / f"c{chunk}of{chunks}"
    manifest = {"task": task, "method": method, "seed": seed, "scale": scale, "fold": fold,
                "chunk": chunk, "chunks": chunks, "bank": ev.bank, "inputs": ev.inputs,
                "seconds": round(time.time() - started),
                "job": os.environ.get("SLURM_JOB_ID")}  # fmt: skip
    write(stem, rows, frames, manifest)
    return stem


# --- 1. The evaluation ---


def evaluation(task: Task, bank: str, scale: int, fold: int, chunk: int,  # noqa: PLR0913
               chunks: int) -> Evaluation:  # fmt: skip
    """The task's split, its labels at the split's polygons, and this chunk's targets."""
    outer_path, inner_path = data.split_paths(bank, task.splits, scale, fold)
    label_path = data.label_path(task.labels, bank)
    outer = pd.read_parquet(outer_path).sort_values("polygon_id").reset_index(drop=True)
    targets = chunk_targets(task_targets(task, label_path), chunk, chunks)
    columns = [f"{k}__{t}" for t in targets for k in ("label", "eligible")]
    labels = pd.read_parquet(label_path, columns=["polygon_id", *columns]).set_index("polygon_id")
    labels = labels.reindex(outer.polygon_id)
    if labels[[f"eligible__{t}" for t in targets]].isna().any().any():
        raise ValueError(f"{label_path}: split polygons of {outer_path} have no labels")
    area = data.pool(bank).area_km2.reindex(outer.polygon_id).to_numpy()
    if np.isnan(area).any():
        missing = int(np.isnan(area).sum())
        raise ValueError(f"{outer_path}: {missing} split polygons not in the pool")
    cell = size_cells(outer.size_band.to_numpy().astype(str), area)
    read = {str(p): data.sha256(p) for p in (outer_path, inner_path, label_path)}
    return Evaluation(bank, outer, pd.read_parquet(inner_path), cell, labels, targets, read)


def size_cells(band: np.ndarray, area: np.ndarray) -> np.ndarray:
    """(n,) each polygon's band and quarter decade of area within it, "<band>/<sub-bin>"."""
    low = np.array([SIZE_BANDS[b][0] for b in band])
    sub = np.clip(np.floor(SUB_BINS * np.log10(area / low)).astype(int), 0, SUB_BINS - 1)
    return np.char.add(np.char.add(band, "/"), sub.astype(str))


def task_targets(task: Task, label_path: Path) -> list[str]:
    """The task's targets (and controls), grouped by variable."""
    names = pq.read_schema(label_path).names
    labelled = [c.removeprefix("label__") for c in names if c.startswith("label__")]
    targets = [t for t in labelled if t.startswith(task.prefix)]
    if not targets:
        raise ValueError(f"{label_path}: no targets starting with {task.prefix!r}")
    return sorted(targets, key=lambda t: (variable_of(t), t))


def chunk_targets(targets: list[str], chunk: int, chunks: int) -> list[str]:
    """The targets of this chunk of the variables (a variable's statistics stay together)."""
    variables = sorted({variable_of(t) for t in targets})
    mine = set(np.array_split(variables, chunks)[chunk])
    return [t for t in targets if variable_of(t) in mine]


# --- 2. The method's fits ---


@dataclass
class State:
    """The evaluation, the method, and the fits kept while probing its targets."""

    ev: Evaluation
    pooling: Pooling
    probe: type
    fixed: np.ndarray | None = None  # every polygon's features, for a fixed pooling
    ids: np.ndarray = None
    kept: OrderedDict = field(default_factory=OrderedDict)

    def __post_init__(self):
        self.ids = self.ev.outer.polygon_id.to_numpy(str)
        if not self.pooling.learns:
            self.fixed = np.asarray(self.pooling.features(self.ids))

    def features(self, fitted: Pooling, rows: np.ndarray) -> np.ndarray:
        """(n, d) the features of these rows under a (fitted) pooling."""
        return self.fixed[rows] if self.fixed is not None else fitted.features(self.ids[rows])

    def fitted(self, target: str, rows: np.ndarray) -> tuple[Pooling, str]:
        """The pooling fitted on these rows (a fixed one is itself), and a key for its fit: a
        learned pooling sees the labels of the target's variable on the rows that have them all."""
        if not self.pooling.learns:
            return self.pooling, "fixed"
        values, complete = statistics(self.ev.labels, target)
        held = rows[complete[rows]]
        key = f"{variable_of(target)}/{digest(self.ids[held])}"
        fitted = self.keep(("pooling", key), lambda: self.pooling.fit(self.ids[held], values[held]))
        return fitted, key

    def model(self, target: str, rows: np.ndarray, y: np.ndarray):
        """The probe fitted on these rows (its basis kept for the other targets), and the pooling
        it reads features through."""
        fitted, key = self.fitted(target, rows)
        x = self.features(fitted, rows)
        basis = self.keep(("basis", key, digest(self.ids[rows])), lambda: self.probe.basis(x))
        return self.probe(basis, x, y[rows, None]), fitted

    def keep(self, key, make):
        """`make()`, kept for the last `FITS_KEPT` keys (or the probe's `kept`)."""
        if key not in self.kept:
            self.kept[key] = make()
            if len(self.kept) > getattr(self.probe, "kept", FITS_KEPT):
                self.kept.popitem(last=False)
        self.kept.move_to_end(key)
        return self.kept[key]


def statistics(labels: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(n, s) the labels of the target's variable's statistics, and which polygons have all."""
    variable = variable_of(target)
    names = [f"{variable}_{s}" for s in STATISTICS]
    names = [n for n in names if f"label__{n}" in labels] or [target]
    values = labels[[f"label__{n}" for n in names]].to_numpy(np.float64)
    eligible = labels[[f"eligible__{n}" for n in names]].to_numpy(bool).all(1)
    return values, eligible & np.isfinite(values).all(1)


def digest(ids: np.ndarray) -> str:
    """A key for a set of polygons, in order."""
    return hashlib.blake2b("\n".join(ids).encode(), digest_size=16).hexdigest()


# --- 3. Each target ---


def probe_target(target: str, method: str, state: State) -> tuple[dict, pd.DataFrame]:
    """The target's result row and test predictions."""
    ev = state.ev
    eligible = ev.labels[f"eligible__{target}"].to_numpy(bool)
    y = ev.labels[f"label__{target}"].to_numpy(np.float64)
    chosen = state.probe.candidates[int(np.argmin(tuning_scores(target, state, eligible, y)))]
    train = np.flatnonzero(ev.outer.split.eq("train").to_numpy() & eligible)
    test = np.flatnonzero(ev.outer.split.eq("test").to_numpy() & eligible)
    model, fitted = state.model(target, train, y)
    p = model.predict([chosen], state.features(fitted, test))[chosen][:, 0]
    bands = ev.outer.size_band.to_numpy()[test]
    row = {"method": method, "target": target, "variable": variable_of(target),
           **state.probe.describe(chosen), "train": len(train), "test": len(test),
           "r2": r2(y[test], p),
           **{f"r2_{b}": r2(y[test][bands == b], p[bands == b])
              for b in sorted(set(bands)) if (bands == b).sum() > 1}}  # fmt: skip
    frame = pd.DataFrame({"method": method, "target": target, "polygon_id": state.ids[test],
                          "truth": y[test], "prediction": p})  # fmt: skip
    return row, frame


def tuning_scores(target: str, state: State, eligible: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(candidates,) each candidate's val MSE, size cells weighted equally, averaged over the inner
    splits; an inner split without eligible fit or val polygons is skipped."""
    ev, candidates = state.ev, list(state.probe.candidates)
    row = pd.Series(np.arange(len(state.ids)), index=state.ids)
    scores = []
    for _, group in ev.inner.groupby("inner_fold"):
        fit = row.reindex(group.polygon_id[group.role.eq("fit")]).to_numpy(int)
        val = row.reindex(group.polygon_id[group.role.eq("val")]).to_numpy(int)
        fit, val = fit[eligible[fit]], val[eligible[val]]
        if not len(fit) or not len(val):
            continue
        model, fitted = state.model(target, fit, y)
        predicted = model.predict(candidates, state.features(fitted, val))
        weight = 1 / pd.Series(ev.cell[val]).value_counts().reindex(ev.cell[val]).to_numpy()
        scores.append([np.average((predicted[c][:, 0] - y[val]) ** 2, weights=weight)
                       for c in candidates])  # fmt: skip
    return np.mean(scores, axis=0)


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    """R^2, unfloored (the report floors it); NaN for a constant truth."""
    total = ((truth - truth.mean()) ** 2).sum()
    return float(1 - ((truth - prediction) ** 2).sum() / total) if total > 0 else float("nan")


# --- 4. The results ---


def write(stem: Path, rows: list, frames: list, manifest: dict) -> None:
    """Scores, predictions, then the manifest (its presence marks a finished chunk)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    pd.concat(frames).to_parquet(stem.parent / f"{stem.name}-predictions.parquet", index=False)
    stem.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
