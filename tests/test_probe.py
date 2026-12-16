"""The protocol on a tiny synthetic bank: splits, labels, a fixed and a learned pooling, the report."""

import numpy as np
import pandas as pd
import pytest

from us_polybench import data, probe, report
from us_polybench.pooling import Pooling, Stored
from us_polybench.ridge import ALPHAS, ChunkedRidge, Ridge, RidgeBasis, chunk_exponents

BANK = "zcta-conus-s0"
N = 400


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A bank of N polygons with census labels (one variable, two statistics) and one split."""
    rng = np.random.default_rng(0)
    ids = np.array([f"p{i:04d}" for i in range(N)])
    band = np.where(np.arange(N) % 2, "lt_1k", "1k_10k")
    area = np.where(band == "lt_1k", 300.0, 3000.0) * rng.uniform(1, 3, N)
    x = rng.normal(size=(N, 6))
    (tmp_path / "pools" / BANK).mkdir(parents=True)
    pd.DataFrame({"polygon_id": ids, "size_band": band, "area_km2": area,
                  "member_indices": [[i] for i in range(N)]}).to_parquet(
        tmp_path / "pools" / BANK / "all.parquet")
    labels = {"polygon_id": ids, "size_band": band,
              "label__income_mean": x @ [1, 2, 0, 0, 0, 0] + rng.normal(0, 0.1, N),
              "label__income_sd": x @ [0, 0, 1, 0, 0, 0] + rng.normal(0, 0.1, N),
              "eligible__income_mean": np.ones(N, bool),
              "eligible__income_sd": np.arange(N) % 7 != 0}
    (tmp_path / "labels" / "census").mkdir(parents=True)
    pd.DataFrame(labels).to_parquet(tmp_path / "labels" / "census" / f"{BANK}.parquet")
    split = np.where(np.arange(N) < 300, "train", "test")
    folder = tmp_path / "splits" / BANK / "census"
    folder.mkdir(parents=True)
    pd.DataFrame({"polygon_id": ids, "split": split, "size_band": band}).to_parquet(
        folder / "10deg-fold0.parquet")
    inner = [pd.DataFrame({"polygon_id": ids[:300], "inner_fold": k,
                           "role": np.where(np.arange(300) % 3 == k, "val", "fit")})
             for k in range(3)]
    pd.concat(inner).to_parquet(folder / "10deg-fold0-inner.parquet")
    np.savez(tmp_path / f"{BANK}.npz", polygon_id=ids, features=x)
    monkeypatch.setenv("US_POLYBENCH_DATA", str(tmp_path))
    data.pool.cache_clear()
    return tmp_path, ids, x


class Learned(Pooling):
    """A toy learned pooling: the features scaled by the training labels' spread; records every
    set of polygons it was fitted on."""

    learns = True

    def __init__(self, x, ids):
        self.x = dict(zip(ids, x, strict=True))
        self.fits = []

    def fit(self, ids, labels):
        self.fits.append((set(ids), labels.shape[1]))
        scale = labels.std()
        return Fixed({p: v * scale for p, v in self.x.items()})


class Fixed(Pooling):
    def __init__(self, x):
        self.x = x

    def features(self, ids):
        return np.stack([self.x[p] for p in ids])


def test_a_fixed_pooling_scores_and_writes_a_finished_chunk(bench):
    root, ids, _ = bench
    out = root / "results"
    stem = probe.run("census", "toy", Stored(root), 0, 10, 0, 0, 1, out)
    rows = pd.read_csv(stem.with_suffix(".csv"))
    assert list(rows.target) == ["income_mean", "income_sd"] and (rows.r2 > 0.9).all()
    assert stem.with_suffix(".json").exists()
    predictions = pd.read_parquet(stem.parent / f"{stem.name}-predictions.parquet")
    assert set(predictions.polygon_id) <= set(ids[300:])
    assert rows.set_index("target").test["income_sd"] < 100  # ineligible polygons left out


def test_a_learned_pooling_sees_only_training_polygons_and_a_variable_fits_once(bench):
    root, ids, x = bench
    pooling = Learned(x, ids)
    probe.run("census", "toy-learned", pooling, 0, 10, 0, 0, 1, root / "results")
    train = set(ids[:300])
    assert all(fitted <= train for fitted, _ in pooling.fits)
    assert all(width == 2 for _, width in pooling.fits)  # both statistics, together
    assert len(pooling.fits) == 4  # three inner fit sets and the training set, once for both


def test_the_report_gives_means_and_paired_differences(bench, monkeypatch):
    root, ids, x = bench
    out = root / "results"
    monkeypatch.setattr(report, "SEEDS", (0,))
    monkeypatch.setattr(report, "SCALES", (10,))
    monkeypatch.setattr(report, "FOLDS", (0,))
    monkeypatch.setitem(probe.TASKS, "census", probe.TASKS["census"].__class__(
        "zcta-conus", "census", "census", chunks=1))
    probe.run("census", "a", Stored(root), 0, 10, 0, 0, 1, out)
    probe.run("census", "b", Learned(x, ids), 0, 10, 0, 0, 1, out)
    per_evaluation = report.scores(out, ["a", "b"], ["census"])
    table = report.table(per_evaluation, against="a")
    assert table.loc["census", "evaluations"] == 1
    assert np.isclose(table.loc["census", "b - a"], table.loc["census", "b"] - table.loc["census", "a"])


def test_the_report_reads_any_finished_chunk_count_and_groups_on_shared_evaluations(tmp_path,
                                                                                     monkeypatch):
    monkeypatch.setattr(report, "SEEDS", (0,))
    monkeypatch.setattr(report, "SCALES", (10,))
    monkeypatch.setattr(report, "FOLDS", (0, 1))

    def write(task, fold, chunks, r2):
        folder = tmp_path / "m" / task / f"s0-10deg-fold{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        for c in range(chunks):
            pd.DataFrame({"variable": [f"{task}_{c}"], "r2": [r2]}).to_csv(
                folder / f"c{c}of{chunks}.csv", index=False)
            (folder / f"c{c}of{chunks}.json").write_text("{}")

    write("slope", 0, 1, 0.5)  # run with --chunks 1, not the task's default
    write("slope", 1, 1, 0.7)
    assert report.scores(tmp_path, ["m"], ["slope"])["m"].tolist() == [0.5, 0.7]
    for task, r2 in (("corn", 0.2), ("soybeans", 0.4), ("wheat", 0.6)):
        write(task, 0, 1, r2)
    write("corn", 1, 1, 0.9)  # fold 1 has corn alone: left out, not scored on corn
    monkeypatch.setitem(report.GROUPS, "yields", ("corn", "soybeans", "wheat"))
    for task in ("corn", "soybeans", "wheat"):
        monkeypatch.setitem(report.TASKS, task, report.TASKS["slope"])
    per_evaluation = report.scores(tmp_path, ["m"], ["yields"])
    assert len(per_evaluation) == 1 and np.isclose(per_evaluation["m"].iloc[0], 0.4)


def test_probe_without_chunk_runs_the_whole_evaluation_preparing_once(bench, monkeypatch):
    from us_polybench import cli

    root, ids, x = bench
    labels = pd.read_parquet(root / "labels" / "census" / f"{BANK}.parquet")
    labels["label__value_mean"] = x @ [0, 0, 0, 1, 0, 0]  # a second variable: two chunks
    labels["eligible__value_mean"] = True
    labels.to_parquet(root / "labels" / "census" / f"{BANK}.parquet")
    monkeypatch.setitem(probe.TASKS, "census", probe.TASKS["census"].__class__(
        "zcta-conus", "census", "census", chunks=2))
    monkeypatch.setitem(cli.TASKS, "census", probe.TASKS["census"])
    out = root / "results"
    cli.main(["probe", "census", "toy", "--features", str(root), "--out", str(out)])
    folder = out / "toy" / "census" / "s0-10deg-fold0"
    assert sorted(f.name for f in folder.glob("*.json")) == ["c0of2.json", "c1of2.json"]
    monkeypatch.setattr(report, "SEEDS", (0,))
    monkeypatch.setattr(report, "SCALES", (10,))
    monkeypatch.setattr(report, "FOLDS", (0,))
    assert len(report.scores(out, ["toy"], ["census"])) == 1  # one finished evaluation

    class Counting(Stored):
        prepared = 0

        def prepare(self, bank, ids):
            Counting.prepared += 1
            super().prepare(bank, ids)

    pooling = Counting(root)
    for chunk in range(2):
        probe.run("census", "counted", pooling, 0, 10, 0, chunk, 2, out)
    assert Counting.prepared == 1  # once per evaluation, not per chunk


def test_ridge_matches_the_normal_equations():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(80, 5)), rng.normal(size=(80, 2))
    basis = RidgeBasis(x)
    predicted = Ridge(basis, x, y).predict([2], x[:5])[2]
    z = basis.rescale(x) - basis.mean
    w = np.linalg.solve(z.T @ z + ALPHAS[2] * np.eye(5), z.T @ (y - y.mean(0)))
    assert np.allclose(predicted, (basis.rescale(x[:5]) - basis.mean) @ w + y.mean(0))


def test_chunked_ridge_at_beta_1_is_ridge_and_penalizes_later_chunks_more():
    rng = np.random.default_rng(2)
    width = 2 * 3072 + 3
    x, y = rng.normal(size=(40, width)), rng.normal(size=(40, 1))
    plain = Ridge(RidgeBasis(x), x, y).predict([3], x[:4])[3]
    chunked = ChunkedRidge(ChunkedRidge.basis(x), x, y)
    assert np.allclose(chunked.predict([3], x[:4])[3], plain)  # CP_GRID starts with beta 1
    exponents = chunk_exponents(width)
    assert exponents[0] == 0 and exponents[2047] == 5 and exponents[2048] == 6
    assert exponents[3072] == 0 and exponents[-1] == 0


class NoDevice(Pooling):
    def __init__(self, by_id=None):
        self.by_id = by_id


class AnyOptions(Pooling):
    def __init__(self, **options):
        self.options = options


def test_a_plugin_without_a_device_option_loads_and_weights_still_fail_loudly():
    from us_polybench import methods

    assert isinstance(methods.load("test_probe:NoDevice", device="cpu"), NoDevice)
    assert methods.load("test_probe:AnyOptions", device="cpu").options == {"device": "cpu"}
    with pytest.raises(TypeError):
        methods.load("test_probe:NoDevice", device="cpu", path="weights.safetensors")
