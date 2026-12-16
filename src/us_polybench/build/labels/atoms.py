"""Atom tables: one row of source values per inventory atom (ZCTA).

**US health rates** are published ZIP-level rates, aligned to the ZCTA inventory, from the
pinned CoordBench table of PDFM CONUS27: `Percent_Person_*` rates per `zip/#####` record,
weighted by `Count_Person`. Median-valued fields are not rates and are not included.

**US census values** come from the same PDFM CONUS27 records: each ZCTA's median
household income, median owner-occupied home value, and population. Values are used on
a log10 scale, which tames their long right tails and top-coding ($250,001 and
$2,000,001), and population density is people per km^2 of land.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --- US health sources ----------------------------------------------------------


@dataclass(frozen=True)
class ZctaSource:
    """How to read one source table."""

    name: str
    id_column: str
    parse_ids: Callable[[pd.Series], pd.Series]
    weight_column: str
    target_prefix: str
    target_suffix: str


def _pdfm_ids(column: pd.Series) -> pd.Series:
    """Five-digit codes from `zip/#####` records. Other record types become missing."""
    return column.astype("string").str.extract(r"^zip/(\d{5})$", expand=False)


ZCTA_SOURCES = {
    "pdfm_conus27": ZctaSource(
        "pdfm_conus27", "place", _pdfm_ids, "Count_Person", "Percent_Person_", ""
    ),
}


def available_targets(table: pd.DataFrame, source: ZctaSource) -> tuple[str, ...]:
    """The numeric rate columns of a source table, in table order."""
    return tuple(
        column
        for column in table.columns
        if column.startswith(source.target_prefix)
        and column.endswith(source.target_suffix)
        and column != source.weight_column
        and not column.endswith("95ci")
        and pd.api.types.is_numeric_dtype(table[column])
    )


def align_to_inventory(
    inventory: pd.DataFrame, table: pd.DataFrame, source: ZctaSource, targets: tuple[str, ...]
) -> tuple[pd.DataFrame, dict]:
    """One row per inventory atom, in inventory order, with its weight and target values.

    Atoms the source does not cover get missing values. Non-positive weights count as
    missing. Also returns an audit of how the source and the inventory overlap.
    """
    table = table.assign(atom_id=source.parse_ids(table[source.id_column]))
    table = table.loc[table.atom_id.notna()]
    duplicated = table.atom_id[table.atom_id.duplicated()]
    if len(duplicated):
        raise ValueError(f"{source.name}: duplicate ZCTA records, e.g. {duplicated.iloc[0]}")
    values = table.set_index("atom_id")[[source.weight_column, *targets]].apply(
        pd.to_numeric, errors="coerce"
    )
    atoms = inventory[["atom_id", "land_area_km2"]].assign(
        atom_id=inventory.atom_id.astype("string").str.zfill(5)
    )
    atoms = atoms.join(values, on="atom_id").rename(columns={source.weight_column: "weight"})
    positive = np.isfinite(atoms.weight) & (atoms.weight > 0)
    atoms.loc[~positive, "weight"] = np.nan
    return atoms, _audit(atoms, table, positive, targets)


def _audit(atoms: pd.DataFrame, table: pd.DataFrame, positive: pd.Series, targets) -> dict:
    """How many atoms the source covers, overall and per target."""
    covered = atoms.atom_id.isin(table.atom_id)
    return {
        "source_rows": len(table),
        "inventory_atoms": len(atoms),
        "matched_atoms": int(covered.sum()),
        "inventory_atoms_without_source": int((~covered).sum()),
        "source_rows_outside_inventory": len(set(table.atom_id) - set(atoms.atom_id)),
        "positive_weight_atoms": int(positive.sum()),
        "finite_target_atoms": {t: int((np.isfinite(atoms[t]) & positive).sum()) for t in targets},
    }


# --- US census values ------------------------------------------------------------


# Census variable -> its PDFM column of ZCTA medians.
CENSUS_VALUES = {
    "income": "Median_Income_Household",
    "home_value": "Median_HomeValue_HousingUnit_OccupiedHousingUnit_OwnerOccupied",
}


def census_atoms(inventory: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per inventory atom: land area, population, and log10 census values.

    `weight` is the population (`Count_Person`), `density` is people per km^2 of land,
    and `log10_<variable>` holds each census value and the density on a log10 scale.
    """
    source = ZCTA_SOURCES["pdfm_conus27"]
    atoms, audit = align_to_inventory(inventory, table, source, tuple(CENSUS_VALUES.values()))
    atoms = atoms.rename(columns={column: name for name, column in CENSUS_VALUES.items()})
    for name in CENSUS_VALUES:
        atoms[f"log10_{name}"] = np.log10(atoms[name].where(atoms[name] > 0))
    atoms["density"] = atoms.weight / atoms.land_area_km2
    atoms["log10_density"] = np.log10(atoms.density)
    return atoms, audit
