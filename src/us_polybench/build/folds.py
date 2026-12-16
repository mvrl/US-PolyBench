"""CoordBench's geographic folds: whole grid cells, randomly assigned to folds.

The globe is cut into square lat/lon cells of a given width. An atom belongs to the cell
containing its reference point. Cells, not atoms, are shuffled into folds, so nearby
atoms share a fold and held-out geography comes in contiguous blocks. An inventory's atoms carry
their fold at each of `SCALES_DEGREES` (`inventory`); each evaluation deals its own cells to folds
by land (`splits`).
"""

from __future__ import annotations

import numpy as np

SEED = 0  # the split seed of the inventories' atom folds
FOLDS = 5
SCALES_DEGREES = (10.0, 20.0, 40.0)

# CoordBench combines the row and column indices of a cell into one id.
CELL_ROW_MULTIPLIER = 100_003


def cell_ids(latitude: np.ndarray, longitude: np.ndarray, width_degrees: float) -> np.ndarray:
    """The id of the grid cell containing each point."""
    latitude, longitude = np.asarray(latitude, np.float64), np.asarray(longitude, np.float64)
    if not (np.abs(latitude) <= 90).all() or not (np.abs(longitude) <= 180).all():
        raise ValueError("coordinates must be finite and within WGS84 bounds")
    row = np.floor(latitude / width_degrees).astype(np.int64)
    column = np.floor(longitude / width_degrees).astype(np.int64)
    return row * CELL_ROW_MULTIPLIER + column


def cell_folds(cells: np.ndarray, seed: int = SEED, folds: int = FOLDS) -> np.ndarray:
    """Each cell's fold. The sorted distinct cells are permuted, then dealt round-robin."""
    distinct, index = np.unique(cells, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(distinct))
    return (order % folds)[index]
