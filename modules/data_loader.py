"""Official dataset discovery and inspection for FIREGUARD AI.

This module never invents dataset columns or synthetic official data.
It inspects files actually placed inside ``data/raw/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".parquet", ".json", ".xlsx", ".xls", ".npy", ".npz"}
DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


@dataclass(frozen=True)
class DatasetFileInfo:
    """Metadata describing a discovered raw dataset file."""

    name: str
    path: Path
    extension: str
    size_bytes: int


def list_raw_datasets(raw_dir: Path | str = DEFAULT_RAW_DIR) -> List[DatasetFileInfo]:
    """Return supported dataset files found inside ``raw_dir``."""
    directory = Path(raw_dir)
    if not directory.exists() or not directory.is_dir():
        return []

    files: List[DatasetFileInfo] = []
    for item in sorted(directory.rglob("*")):
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(
                DatasetFileInfo(
                    name=item.name,
                    path=item,
                    extension=item.suffix.lower(),
                    size_bytes=item.stat().st_size,
                )
            )
    return files


def has_official_datasets(raw_dir: Path | str = DEFAULT_RAW_DIR) -> bool:
    """Return True if at least one supported dataset file exists in ``raw_dir``."""
    return len(list_raw_datasets(raw_dir)) > 0


def load_tabular_file(file_path: Path | str) -> pd.DataFrame:
    """Load a supported tabular dataset file into a pandas DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported tabular file format: {suffix}")


def inspect_dataframe(df: pd.DataFrame) -> dict:
    """Summarize actual columns, data types, missing values, and duplicates."""
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {str(col): int(count) for col, count in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }
