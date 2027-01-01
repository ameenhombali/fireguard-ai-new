"""Data validation and preprocessing helpers for FIREGUARD AI.

Column-specific feature engineering will be implemented in Phase 3
after inspecting the official hackathon datasets in ``data/raw/``.
"""

from __future__ import annotations

import pandas as pd


def remove_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return a copy of ``df`` without duplicate rows and the number removed."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    before = len(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    return cleaned, before - len(cleaned)


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table showing missing counts and percentages for each column."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    total = max(len(df), 1)
    missing = df.isna().sum()
    return pd.DataFrame(
        {
            "column": missing.index.astype(str),
            "dtype": df.dtypes.astype(str).values,
            "missing_count": missing.values.astype(int),
            "missing_pct": (missing.values / total * 100.0).round(2),
        }
    )
