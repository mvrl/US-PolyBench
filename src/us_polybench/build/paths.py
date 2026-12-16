"""Where the builders read raw sources and keep their intermediate files, and bank names.

Raw sources live under `raw()` (`$US_POLYBENCH_RAW`, by default `<data root>/raw`), each at the
path the table in `us_polybench.build` gives; intermediate files that are not released (the atom
raster, slope tiles, per-atom areas and shares) under `work()` (`$US_POLYBENCH_WORK`, by default
`<data root>/work`). Released files go under `us_polybench.data.root()`.
"""

from __future__ import annotations

import os
from pathlib import Path

from us_polybench import data


def raw(*parts: str) -> Path:
    """A raw source's path."""
    return Path(os.environ.get("US_POLYBENCH_RAW", data.root() / "raw")).resolve().joinpath(*parts)


def work(*parts: str) -> Path:
    """An intermediate file's path."""
    folder = Path(os.environ.get("US_POLYBENCH_WORK", data.root() / "work")).resolve()
    return folder.joinpath(*parts)


def bank_name(inventory: str, seed: int, region: str | None = None) -> str:
    """A bank's name: its inventory, its region if restricted to one, and its split seed."""
    return f"{inventory}{'-' + region if region else ''}-s{seed}"


def parse_bank(bank: str) -> tuple[str, str | None, int]:
    """(inventory, region, seed) of a bank name (`zcta-conus-s0` -> ("zcta", "conus", 0))."""
    stem, seed = bank.rsplit("-s", 1)
    inventory, _, region = stem.partition("-")
    return inventory, region or None, int(seed)


def eligible_path(bank: str, split: str) -> Path:
    """The polygons a split draws among (`polygon_id`), written by the split's label builder."""
    return data.root() / "splits" / bank / split / "eligible.parquet"
