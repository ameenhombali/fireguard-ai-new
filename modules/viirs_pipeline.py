"""Chunked inspection and preprocessing pipeline for NASA VIIRS Active Fire CSVs.

Preserves the original raw file completely untouched and writes:
- data/processed/viirs_india_2020_2025_cleaned.parquet
- data/processed/viirs_india_summary.json
- data/processed/viirs_monthly_counts.csv
- data/processed/viirs_grid_summary_1deg.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_CSV_PATH = Path("data/raw/fire_archive_J1V-C2_44094.csv")
PROCESSED_DIR = Path("data/processed")
CLEAN_PARQUET_PATH = PROCESSED_DIR / "viirs_india_2020_2025_cleaned.parquet"
SUMMARY_JSON_PATH = PROCESSED_DIR / "viirs_india_summary.json"
MONTHLY_CSV_PATH = PROCESSED_DIR / "viirs_monthly_counts.csv"
GEO_GRID_CSV_PATH = PROCESSED_DIR / "viirs_grid_summary_1deg.csv"

EXPECTED_COLUMNS = [
    "latitude",
    "longitude",
    "brightness",
    "scan",
    "track",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "version",
    "bright_t31",
    "frp",
    "daynight",
    "type",
]

# Approximate bounding box for India (inclusive check for reporting only)
INDIA_LAT_MIN, INDIA_LAT_MAX = 6.0, 38.0
INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 98.0

CHUNK_SIZE = 250_000


def _optimize_chunk_dtypes(chunk: pd.DataFrame) -> pd.DataFrame:
    """Standardize column types while preserving original values."""
    chunk = chunk.copy()
    chunk["latitude"] = pd.to_numeric(chunk["latitude"], errors="coerce").astype("float32")
    chunk["longitude"] = pd.to_numeric(chunk["longitude"], errors="coerce").astype("float32")
    chunk["brightness"] = pd.to_numeric(chunk["brightness"], errors="coerce").astype("float32")
    chunk["scan"] = pd.to_numeric(chunk["scan"], errors="coerce").astype("float32")
    chunk["track"] = pd.to_numeric(chunk["track"], errors="coerce").astype("float32")
    chunk["bright_t31"] = pd.to_numeric(chunk["bright_t31"], errors="coerce").astype("float32")
    chunk["frp"] = pd.to_numeric(chunk["frp"], errors="coerce").astype("float32")
    chunk["acq_date"] = chunk["acq_date"].astype("string")
    chunk["acq_time"] = chunk["acq_time"].astype("string").str.zfill(4)
    chunk["satellite"] = chunk["satellite"].astype("string")
    chunk["instrument"] = chunk["instrument"].astype("string")
    chunk["confidence"] = chunk["confidence"].astype("string").str.strip().str.lower()
    chunk["version"] = pd.to_numeric(chunk["version"], errors="coerce").astype("Int16")
    chunk["daynight"] = chunk["daynight"].astype("string").str.strip().str.upper()
    chunk["type"] = pd.to_numeric(chunk["type"], errors="coerce").astype("Int8")
    return chunk


def run_viirs_pipeline(
    raw_csv_path: Path = RAW_CSV_PATH,
    chunk_size: int = CHUNK_SIZE,
) -> Dict[str, object]:
    """Inspect, validate, deduplicate, summarize, and save cleaned VIIRS data."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_csv_path}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    header_df = pd.read_csv(raw_csv_path, nrows=0)
    actual_columns = list(header_df.columns)
    missing_expected = [c for c in EXPECTED_COLUMNS if c not in actual_columns]
    if missing_expected:
        raise ValueError(f"Missing expected VIIRS columns: {missing_expected}")

    total_rows = 0
    invalid_lat_rows = 0
    invalid_lon_rows = 0
    invalid_date_rows = 0
    invalid_time_rows = 0
    invalid_frp_negative = 0
    frp_zero_count = 0
    missing_counts: Dict[str, int] = {c: 0 for c in actual_columns}

    min_lat = float("inf")
    max_lat = float("-inf")
    min_lon = float("inf")
    max_lon = float("-inf")
    min_date: str | None = None
    max_date: str | None = None
    outside_india_bbox = 0

    confidence_counts: Dict[str, int] = {}
    daynight_counts: Dict[str, int] = {}
    type_counts: Dict[str, int] = {}
    satellite_counts: Dict[str, int] = {}
    instrument_counts: Dict[str, int] = {}
    version_counts: Dict[str, int] = {}

    yearly_counts: Dict[str, int] = {}
    monthly_counts: Dict[str, int] = {}
    geo_grid_chunks: List[pd.DataFrame] = []

    frp_sum = 0.0
    frp_count_valid = 0
    frp_min = float("inf")
    frp_max = float("-inf")
    frp_samples: List[np.ndarray] = []

    brightness_min = float("inf")
    brightness_max = float("-inf")
    bright_t31_min = float("inf")
    bright_t31_max = float("-inf")

    seen_hashes: set[int] = set()
    exact_duplicates_removed = 0
    st_dup_hashes: set[int] = set()
    spatiotemporal_duplicates_count = 0
    rows_kept = 0
    invalid_rows_removed = 0

    parquet_writer: pq.ParquetWriter | None = None
    chunk_idx = 0

    # Read acq_time as string so leading zeros (e.g. '0607') are preserved
    reader = pd.read_csv(
        raw_csv_path,
        chunksize=chunk_size,
        dtype={"acq_time": str, "confidence": str, "daynight": str, "satellite": str, "instrument": str},
        low_memory=False,
    )

    try:
        for raw_chunk in reader:
            chunk_idx += 1
            total_rows += len(raw_chunk)

            for col in actual_columns:
                missing_counts[col] += int(raw_chunk[col].isna().sum())

            chunk = _optimize_chunk_dtypes(raw_chunk)

            # Validate latitude, longitude, dates, times, and FRP
            lat_valid = chunk["latitude"].notna() & chunk["latitude"].between(-90.0, 90.0)
            lon_valid = chunk["longitude"].notna() & chunk["longitude"].between(-180.0, 180.0)
            invalid_lat_rows += int((~lat_valid).sum())
            invalid_lon_rows += int((~lon_valid).sum())

            parsed_dt = pd.to_datetime(chunk["acq_date"], format="%Y-%m-%d", errors="coerce")
            date_valid = parsed_dt.notna()
            invalid_date_rows += int((~date_valid).sum())

            time_valid = chunk["acq_time"].str.match(r"^[0-2][0-9][0-5][0-9]$", na=False)
            invalid_time_rows += int((~time_valid).sum())

            frp_notna = chunk["frp"].notna()
            frp_neg = frp_notna & (chunk["frp"] < 0)
            frp_zero = frp_notna & (chunk["frp"] == 0)
            invalid_frp_negative += int(frp_neg.sum())
            frp_zero_count += int(frp_zero.sum())
            frp_valid = frp_notna & (chunk["frp"] >= 0)

            valid_mask = lat_valid & lon_valid & date_valid & time_valid & frp_valid
            invalid_rows_removed += int((~valid_mask).sum())

            clean = chunk.loc[valid_mask].copy()
            clean_dt = parsed_dt.loc[valid_mask]

            # Exact duplicate detection across all 15 raw columns
            row_hashes = pd.util.hash_pandas_object(clean[EXPECTED_COLUMNS], index=False).to_numpy()
            keep_flags = np.ones(len(clean), dtype=bool)
            for i, h in enumerate(row_hashes):
                h_int = int(h)
                if h_int in seen_hashes:
                    keep_flags[i] = False
                else:
                    seen_hashes.add(h_int)
            exact_duplicates_removed += int((~keep_flags).sum())
            clean = clean.loc[keep_flags].copy()
            clean_dt = clean_dt.loc[keep_flags]

            # Also count spatiotemporal duplicates (same lat, lon, acq_date, acq_time) for reporting only
            st_hashes = pd.util.hash_pandas_object(
                clean[["latitude", "longitude", "acq_date", "acq_time"]], index=False
            ).to_numpy()
            for h in st_hashes:
                h_int = int(h)
                if h_int in st_dup_hashes:
                    spatiotemporal_duplicates_count += 1
                else:
                    st_dup_hashes.add(h_int)

            if len(clean) == 0:
                continue

            # Derived fields (non-destructive)
            clean["year"] = clean_dt.dt.year.astype("int16")
            clean["month"] = clean_dt.dt.month.astype("int8")
            clean["in_india_bbox"] = (
                clean["latitude"].between(INDIA_LAT_MIN, INDIA_LAT_MAX)
                & clean["longitude"].between(INDIA_LON_MIN, INDIA_LON_MAX)
            )
            outside_india_bbox += int((~clean["in_india_bbox"]).sum())

            # Summary bounds & distributions
            min_lat = min(min_lat, float(clean["latitude"].min()))
            max_lat = max(max_lat, float(clean["latitude"].max()))
            min_lon = min(min_lon, float(clean["longitude"].min()))
            max_lon = max(max_lon, float(clean["longitude"].max()))

            c_min_date = str(clean["acq_date"].min())
            c_max_date = str(clean["acq_date"].max())
            min_date = c_min_date if min_date is None else min(min_date, c_min_date)
            max_date = c_max_date if max_date is None else max(max_date, c_max_date)

            for k, v in clean["confidence"].value_counts(dropna=False).items():
                ks = str(k)
                confidence_counts[ks] = confidence_counts.get(ks, 0) + int(v)
            for k, v in clean["daynight"].value_counts(dropna=False).items():
                ks = str(k)
                daynight_counts[ks] = daynight_counts.get(ks, 0) + int(v)
            for k, v in clean["type"].value_counts(dropna=False).items():
                ks = str(k)
                type_counts[ks] = type_counts.get(ks, 0) + int(v)
            for k, v in clean["satellite"].value_counts(dropna=False).items():
                ks = str(k)
                satellite_counts[ks] = satellite_counts.get(ks, 0) + int(v)
            for k, v in clean["instrument"].value_counts(dropna=False).items():
                ks = str(k)
                instrument_counts[ks] = instrument_counts.get(ks, 0) + int(v)
            for k, v in clean["version"].value_counts(dropna=False).items():
                ks = str(k)
                version_counts[ks] = version_counts.get(ks, 0) + int(v)

            for k, v in clean["year"].value_counts().items():
                ks = str(int(k))
                yearly_counts[ks] = yearly_counts.get(ks, 0) + int(v)

            ym = clean_dt.dt.strftime("%Y-%m")
            for k, v in ym.value_counts().items():
                ks = str(k)
                monthly_counts[ks] = monthly_counts.get(ks, 0) + int(v)

            # FRP & brightness stats
            frp_vals = clean["frp"].to_numpy(dtype=np.float64)
            frp_sum += float(np.sum(frp_vals))
            frp_count_valid += int(len(frp_vals))
            frp_min = min(frp_min, float(np.min(frp_vals)))
            frp_max = max(frp_max, float(np.max(frp_vals)))
            # Subsample 2% for approximate quantiles without storing all 3.7M floats
            if len(frp_vals) >= 50:
                frp_samples.append(frp_vals[::50])
            else:
                frp_samples.append(frp_vals)

            brightness_min = min(brightness_min, float(clean["brightness"].min()))
            brightness_max = max(brightness_max, float(clean["brightness"].max()))
            bright_t31_min = min(bright_t31_min, float(clean["bright_t31"].min()))
            bright_t31_max = max(bright_t31_max, float(clean["bright_t31"].max()))

            # 1-degree geographical aggregation
            lat_bin = np.floor(clean["latitude"].to_numpy()).astype("int16")
            lon_bin = np.floor(clean["longitude"].to_numpy()).astype("int16")
            geo_tmp = pd.DataFrame(
                {
                    "lat_bin": lat_bin,
                    "lon_bin": lon_bin,
                    "count": np.ones(len(clean), dtype=np.int64),
                    "frp_sum": frp_vals,
                }
            )
            geo_agg = geo_tmp.groupby(["lat_bin", "lon_bin"], as_index=False).sum()
            geo_grid_chunks.append(geo_agg)

            # Write cleaned chunk to Parquet (convert string columns cleanly)
            table = pa.Table.from_pandas(clean, preserve_index=False)
            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(
                    CLEAN_PARQUET_PATH, table.schema, compression="snappy"
                )
            parquet_writer.write_table(table)
            rows_kept += len(clean)
    finally:
        if parquet_writer is not None:
            parquet_writer.close()

    # Finalize approximate FRP quantiles
    all_frp_sample = np.concatenate(frp_samples) if frp_samples else np.array([0.0])
    frp_p50, frp_p90, frp_p95, frp_p99 = [
        round(float(q), 3) for q in np.percentile(all_frp_sample, [50, 90, 95, 99])
    ]

    # Save monthly counts CSV
    monthly_df = (
        pd.DataFrame(
            [{"year_month": k, "detections": v} for k, v in sorted(monthly_counts.items())]
        )
    )
    monthly_df["year"] = monthly_df["year_month"].str.slice(0, 4).astype(int)
    monthly_df["month"] = monthly_df["year_month"].str.slice(5, 7).astype(int)
    monthly_df.to_csv(MONTHLY_CSV_PATH, index=False)

    # Save 1-degree geographical grid CSV
    geo_df = (
        pd.concat(geo_grid_chunks, ignore_index=True)
        .groupby(["lat_bin", "lon_bin"], as_index=False)
        .sum()
    )
    geo_df["mean_frp"] = (geo_df["frp_sum"] / geo_df["count"]).round(3)
    geo_df = geo_df.sort_values("count", ascending=False).reset_index(drop=True)
    geo_df.to_csv(GEO_GRID_CSV_PATH, index=False)

    top_10_regions = geo_df.head(10).to_dict(orient="records")

    summary: Dict[str, object] = {
        "raw_file": str(raw_csv_path),
        "raw_file_size_bytes": raw_csv_path.stat().st_size,
        "cleaned_parquet_file": str(CLEAN_PARQUET_PATH),
        "cleaned_parquet_size_bytes": CLEAN_PARQUET_PATH.stat().st_size if CLEAN_PARQUET_PATH.exists() else 0,
        "chunk_size": chunk_size,
        "chunks_processed": chunk_idx,
        "actual_columns": actual_columns,
        "total_raw_rows": total_rows,
        "invalid_rows_removed": invalid_rows_removed,
        "exact_duplicates_removed": exact_duplicates_removed,
        "spatiotemporal_duplicates_flagged_not_removed": spatiotemporal_duplicates_count,
        "cleaned_rows_saved": rows_kept,
        "missing_values_raw": missing_counts,
        "validation": {
            "invalid_latitude_rows": invalid_lat_rows,
            "invalid_longitude_rows": invalid_lon_rows,
            "invalid_date_rows": invalid_date_rows,
            "invalid_time_rows": invalid_time_rows,
            "negative_frp_rows": invalid_frp_negative,
            "zero_frp_rows": frp_zero_count,
            "outside_india_bbox_rows": outside_india_bbox,
            "india_bbox_used": [INDIA_LAT_MIN, INDIA_LAT_MAX, INDIA_LON_MIN, INDIA_LON_MAX],
        },
        "spatial_bounds": {
            "lat_min": round(min_lat, 5),
            "lat_max": round(max_lat, 5),
            "lon_min": round(min_lon, 5),
            "lon_max": round(max_lon, 5),
        },
        "temporal_bounds": {
            "min_date": min_date,
            "max_date": max_date,
        },
        "frp_stats": {
            "min": round(frp_min, 3),
            "max": round(frp_max, 3),
            "mean": round(frp_sum / max(frp_count_valid, 1), 3),
            "approx_p50_median": frp_p50,
            "approx_p90": frp_p90,
            "approx_p95": frp_p95,
            "approx_p99": frp_p99,
        },
        "brightness_range_k": [round(brightness_min, 2), round(brightness_max, 2)],
        "bright_t31_range_k": [round(bright_t31_min, 2), round(bright_t31_max, 2)],
        "confidence_counts": confidence_counts,
        "daynight_counts": daynight_counts,
        "type_counts": type_counts,
        "satellite_counts": satellite_counts,
        "instrument_counts": instrument_counts,
        "version_counts": version_counts,
        "yearly_counts": dict(sorted(yearly_counts.items())),
        "top_10_1deg_cells": top_10_regions,
    }

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_viirs_pipeline()
    print(json.dumps(result, indent=2))
