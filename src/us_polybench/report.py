"""The table of methods by task, with paired differences against a reference method.

    us-polybench report satclip tte mind --against mind

Steps:
1. Read every finished chunk of each task (a chunk is finished when its manifest exists) and say
   which evaluations are incomplete: they are left out. A task's controls are left out too, or
   shown alone (`--controls`). Tasks in a group (crop yields) are reported as one, on the
   evaluations every task in it finished.
2. Score each evaluation: each target's R^2 floored at `SCORE_FLOOR` (as MIND does), averaged
   over the evaluation's targets.
3. Per task, each method's mean over the evaluations; with `--against`, each method's paired
   difference from the reference on the evaluations both finished, with the evaluations it wins.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from us_polybench.tasks import FOLDS, GROUPS, SCALES, SEEDS, TASKS

EVALUATION = ["seed", "scale", "fold"]
# Each target's R^2 is floored per evaluation before any averaging, as MIND's summary does: an
# evaluation that holds out a small, unusual region can score far below zero for every method,
# and one such evaluation-target should not dominate a mean.
SCORE_FLOOR = -1.0


def finished(results: Path, method: str, task: str) -> pd.DataFrame:
    """The task's result rows of its complete evaluations, with seed, scale, and fold."""
    frames, incomplete = [], []
    for seed in SEEDS:
        for scale in SCALES:
            for fold in FOLDS:
                folder = results / method / task / f"s{seed}-{scale}deg-fold{fold}"
                stems = complete_chunks(folder, TASKS[task].chunks)
                if stems is None:
                    incomplete.append(folder.name)
                    continue
                rows = pd.concat([pd.read_csv(s.with_suffix(".csv")) for s in stems])
                frames.append(rows.assign(task=task, seed=seed, scale=scale, fold=fold))
    if incomplete:
        named = " ".join(incomplete[:5]) + (" ..." if len(incomplete) > 5 else "")
        print(f"{method} {task}: {len(incomplete)} evaluations incomplete, left out ({named})")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def complete_chunks(folder: Path, default: int) -> list[Path] | None:
    """The stems of an evaluation's chunks when every chunk of one run is finished: run in the
    task's `default` number of chunks, or in another (`probe --chunks`); None if none is."""
    counts = {int(f.stem.split("of")[1]) for f in folder.glob("c*of*.json")}
    for chunks in sorted(counts, key=lambda c: (c != default, c)):
        stems = [folder / f"c{c}of{chunks}" for c in range(chunks)]
        if all(s.with_suffix(".json").exists() for s in stems):
            return stems
    return None


def scores(results: Path, methods: list[str], names: list[str], controls: bool = False):
    """(task, seed, scale, fold) x method: each evaluation's mean floored R^2 over its targets
    (or its controls'), groups reported as one task."""
    frames = []
    for method in methods:
        for name in names:
            members = []
            for task in GROUPS.get(name, (name,)):
                rows = finished(results, method, task)
                if not rows.empty:
                    control = rows.variable.isin(TASKS[task].controls)
                    rows = rows[control] if controls else rows[~control]
                members.append(rows)
            rows = every_member(members)
            if not rows.empty:
                frames.append(rows.assign(task=name, method=method))
    if not frames:
        raise FileNotFoundError(f"no finished evaluations of {methods} on {names} under {results}")
    rows = pd.concat(frames, ignore_index=True)
    rows["r2"] = rows.r2.clip(lower=SCORE_FLOOR)
    by = ["task", *EVALUATION, "method"]
    return rows.groupby(by).r2.mean().unstack("method")


def every_member(members: list[pd.DataFrame]) -> pd.DataFrame:
    """A group's rows on the evaluations every member task finished (a crop missing from an
    evaluation would score it on the others alone); a single task's rows as they are."""
    if any(rows.empty for rows in members):
        return pd.DataFrame()
    shared = set.intersection(*(set(map(tuple, rows[EVALUATION].values)) for rows in members))
    rows = pd.concat(members, ignore_index=True)
    return rows[[key in shared for key in map(tuple, rows[EVALUATION].values)]]


def table(per_evaluation: pd.DataFrame, against: str | None = None) -> pd.DataFrame:
    """Per task: each method's mean over its finished evaluations, how many evaluations every method
    finished, and with `against` each method's paired difference from that method and its wins /
    losses over the evaluations both finished."""
    groups = per_evaluation.groupby(level="task")
    out = groups.mean()
    complete = per_evaluation.dropna().groupby(level="task").size()
    out["evaluations"] = complete.reindex(out.index, fill_value=0)
    if against is None:
        return out
    for method in per_evaluation.columns.drop(against):
        both = per_evaluation[[method, against]].dropna()
        difference = (both[method] - both[against]).groupby(level="task")
        out[f"{method} - {against}"] = difference.mean()
        out[f"{method} wins / losses"] = difference.agg(
            lambda d: f"{(d > 0).sum()} / {(d < 0).sum()}"
        )
    return out
