"""Plugin interface for supplying polygon features to US-PolyBench.

US-PolyBench owns all spatial splits, labels, probing, hyperparameter tuning, and scoring. A model
only needs to subclass `Pooling` (or save precomputed features read by `Stored`):

    class MyMethod(Pooling):
        name = "my-model"
        def prepare(self, bank, ids): ...      # optional setup once per evaluation
        def features(self, ids): ...           # return (len(ids), d) float32 features

Methods that learn pooling parameters from training labels (such as TerriFi's adaptive integration)
set `learns = True` and implement `fit(ids, labels) -> Pooling`. US-PolyBench calls `fit` strictly
on training splits (each inner cross-validation split and then the full training fold) so test
labels are never seen. All statistics of a variable (mean, std, 10th/90th percentiles) share one
`fit` call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Pooling:
    """A method's polygon features. Fixed by default: `fit` returns the pooling itself."""

    learns = False
    probe = "ridge"  # the probe it is scored by (`ridge.PROBES`): "ridge", or "chunked" (MIND+CP)

    def prepare(self, bank: str, ids: np.ndarray) -> None:
        """Called once per evaluation with its polygons (train and test), before any other call."""

    def fit(self, ids: np.ndarray, labels: np.ndarray) -> Pooling:
        """A pooling fitted on these polygons' labels (n, s); fixed poolings return themselves."""
        return self

    def features(self, ids: np.ndarray) -> np.ndarray:
        """(n, d) the polygons' features, in order."""
        raise NotImplementedError


class Stored(Pooling):
    """Features computed elsewhere, one file per bank: `<folder>/<bank>.npz` holding `polygon_id`
    (n,) and `features` (n, d), or `<folder>/<bank>.parquet` with a `polygon_id` column and one
    column per feature."""

    def __init__(self, folder: Path, probe: str = "ridge"):
        self.folder, self.probe = Path(folder), probe

    def prepare(self, bank: str, ids: np.ndarray) -> None:
        found, values = self._read(bank)
        order = {p: i for i, p in enumerate(found)}
        missing = [p for p in ids if p not in order]
        if missing:
            raise ValueError(f"{self.folder}/{bank}: {len(missing)} polygons without features")
        self._rows = order
        self._values = values

    def features(self, ids: np.ndarray) -> np.ndarray:
        return np.asarray(self._values[[self._rows[p] for p in ids]], np.float32)

    def _read(self, bank: str) -> tuple[np.ndarray, np.ndarray]:
        npz, parquet = self.folder / f"{bank}.npz", self.folder / f"{bank}.parquet"
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:
                return z["polygon_id"].astype(str), z["features"]
        import pandas as pd

        table = pd.read_parquet(parquet)
        return table.polygon_id.to_numpy(str), table.drop(columns="polygon_id").to_numpy()
