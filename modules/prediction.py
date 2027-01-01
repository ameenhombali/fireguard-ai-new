"""Wildfire hotspot occurrence & risk-density prediction engine for FIREGUARD AI.

IMPORTANT SCIENTIFIC DISTINCTION:
This module predicts *satellite-detected vegetation-fire hotspot occurrence*
(NASA VIIRS NOAA-20, ``type == 0``, ``confidence in {'n', 'h'}``) on a
``0.25° x 0.25°`` grid at monthly resolution — NOT confirmed ground wildfire
ignitions. Weather, fuel moisture, vegetation, and terrain/DEM features are
not present in the VIIRS archive alone; the feature matrix is kept modular so
those external datasets can be joined by ``(lat_bin, lon_bin, year, month)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROCESSED_DIR = Path("data/processed")
CLEAN_PARQUET_PATH = PROCESSED_DIR / "viirs_india_2020_2025_cleaned.parquet"
MODEL_ARTIFACT_PATH = PROCESSED_DIR / "hotspot_model_baseline.joblib"
EVAL_JSON_PATH = PROCESSED_DIR / "hotspot_model_evaluation.json"
RISK_MAP_2025_PATH = PROCESSED_DIR / "risk_map_2025_025deg.csv"

GRID_RES_DEG = 0.25
FEATURE_COLUMNS = [
    "lat_bin",
    "lon_bin",
    "month_sin",
    "month_cos",
    "prev_year_same_month_count",
    "prev_year_total_count",
    "prev_year_mean_frp",
    "prev_year_high_conf_share",
    "prev_year_day_share",
]


@dataclass
class PredictionResult:
    """Container for model outputs once trained on official datasets."""

    is_trained: bool = False
    model_name: Optional[str] = None
    target_column: Optional[str] = None
    feature_columns: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    risk_map: Optional[np.ndarray] = None
    status_message: str = (
        "Awaiting official dataset in data/raw/. "
        "No predictive model has been trained yet."
    )


def get_untrained_prediction_status() -> PredictionResult:
    """Return an honest placeholder indicating prediction awaits official data."""
    return PredictionResult()


def _load_filtered_vegetation_fires(
    parquet_path: Path = CLEAN_PARQUET_PATH,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load VIIRS data and filter to primary vegetation fires (type==0, conf in {'n','h'}).

    Excluded records remain untouched in the parquet file and raw CSV.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Cleaned parquet file not found: {parquet_path}")

    df = pd.read_parquet(
        parquet_path,
        columns=["latitude", "longitude", "year", "month", "frp", "confidence", "daynight", "type"],
    )
    total_rows = len(df)
    type_0_mask = df["type"] == 0
    type_0_rows = int(type_0_mask.sum())
    conf_nh_mask = df["confidence"].isin(["n", "h"])
    primary_mask = type_0_mask & conf_nh_mask

    filtered = df.loc[primary_mask].copy()
    counts = {
        "total_cleaned_rows": int(total_rows),
        "excluded_non_vegetation_type": int(total_rows - type_0_rows),
        "vegetation_type_0_rows": type_0_rows,
        "excluded_low_confidence_within_type_0": int(type_0_rows - len(filtered)),
        "primary_model_rows": int(len(filtered)),
    }
    return filtered, counts


def _build_panel_dataset(
    filtered_df: pd.DataFrame,
    grid_res_deg: float = GRID_RES_DEG,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Construct a balanced-schema cell x year x month panel using strictly past lags."""
    df = filtered_df.copy()
    df["lat_bin"] = (np.floor(df["latitude"] / grid_res_deg) * grid_res_deg).round(4)
    df["lon_bin"] = (np.floor(df["longitude"] / grid_res_deg) * grid_res_deg).round(4)
    df["is_high_conf"] = (df["confidence"] == "h").astype("float32")
    df["is_day"] = (df["daynight"] == "D").astype("float32")

    # Aggregate monthly detections per cell
    cell_month = (
        df.groupby(["lat_bin", "lon_bin", "year", "month"], as_index=False)
        .agg(
            det_count=("frp", "size"),
            frp_sum=("frp", "sum"),
            high_conf_sum=("is_high_conf", "sum"),
            day_sum=("is_day", "sum"),
        )
    )

    # Universe of active cells defined STRICTLY from 2020-2024 training window (no 2025 leakage)
    train_cells = (
        cell_month.loc[cell_month["year"] <= 2024, ["lat_bin", "lon_bin"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    train_cell_set = set(zip(train_cells["lat_bin"], train_cells["lon_bin"]))

    # Track how many 2025 positive cell-months occur outside the 2020-2024 cell universe
    test_2025_pos = cell_month.loc[cell_month["year"] == 2025, ["lat_bin", "lon_bin"]]
    novel_2025_cell_months = int(
        sum((r.lat_bin, r.lon_bin) not in train_cell_set for r in test_2025_pos.itertuples(index=False))
    )

    # Build full Cartesian panel: cells x years (2021-2025) x months (1-12)
    # Year 2020 provides lag features for 2021 so every row has a complete prior year.
    years = np.array([2021, 2022, 2023, 2024, 2025], dtype=np.int16)
    months = np.arange(1, 13, dtype=np.int8)

    n_cells = len(train_cells)
    ym_grid = pd.MultiIndex.from_product([years, months], names=["year", "month"]).to_frame(index=False)
    panel = train_cells.merge(ym_grid, how="cross")

    # Current target: did cell have >= 1 filtered detection in (year, month)?
    target_lookup = cell_month[["lat_bin", "lon_bin", "year", "month", "det_count"]].copy()
    panel = panel.merge(target_lookup, on=["lat_bin", "lon_bin", "year", "month"], how="left")
    panel["det_count"] = panel["det_count"].fillna(0).astype("int32")
    panel["target_hotspot"] = (panel["det_count"] > 0).astype("int8")

    # Lag 1: same cell, same month, previous year (year - 1)
    lag_month = cell_month[["lat_bin", "lon_bin", "year", "month", "det_count"]].copy()
    lag_month["year"] = lag_month["year"] + 1
    lag_month = lag_month.rename(columns={"det_count": "prev_year_same_month_count"})
    panel = panel.merge(lag_month, on=["lat_bin", "lon_bin", "year", "month"], how="left")
    panel["prev_year_same_month_count"] = panel["prev_year_same_month_count"].fillna(0).astype("float32")

    # Lag 2: same cell, previous calendar year aggregate stats (year - 1)
    lag_year = (
        cell_month.groupby(["lat_bin", "lon_bin", "year"], as_index=False)
        .agg(
            prev_year_total_count=("det_count", "sum"),
            frp_sum=("frp_sum", "sum"),
            high_conf_sum=("high_conf_sum", "sum"),
            day_sum=("day_sum", "sum"),
        )
    )
    lag_year["prev_year_mean_frp"] = (lag_year["frp_sum"] / lag_year["prev_year_total_count"]).astype("float32")
    lag_year["prev_year_high_conf_share"] = (
        lag_year["high_conf_sum"] / lag_year["prev_year_total_count"]
    ).astype("float32")
    lag_year["prev_year_day_share"] = (
        lag_year["day_sum"] / lag_year["prev_year_total_count"]
    ).astype("float32")
    lag_year["year"] = lag_year["year"] + 1
    lag_year = lag_year[
        [
            "lat_bin",
            "lon_bin",
            "year",
            "prev_year_total_count",
            "prev_year_mean_frp",
            "prev_year_high_conf_share",
            "prev_year_day_share",
        ]
    ]
    panel = panel.merge(lag_year, on=["lat_bin", "lon_bin", "year"], how="left")
    for col in [
        "prev_year_total_count",
        "prev_year_mean_frp",
        "prev_year_high_conf_share",
        "prev_year_day_share",
    ]:
        panel[col] = panel[col].fillna(0.0).astype("float32")

    # Cyclical month encoding
    panel["month_sin"] = np.sin(2.0 * np.pi * panel["month"] / 12.0).astype("float32")
    panel["month_cos"] = np.cos(2.0 * np.pi * panel["month"] / 12.0).astype("float32")

    meta = {
        "grid_resolution_deg": grid_res_deg,
        "active_cells_in_2020_2024_universe": int(n_cells),
        "novel_2025_positive_cell_months_outside_universe": novel_2025_cell_months,
        "total_2025_positive_cell_months": int(len(test_2025_pos)),
        "panel_rows_2021_2025": int(len(panel)),
    }
    return panel, meta


def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def train_and_evaluate_baseline(
    parquet_path: Path = CLEAN_PARQUET_PATH,
    seed: int = 42,
) -> Dict[str, object]:
    """Train and temporally evaluate the baseline hotspot occurrence model."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    filtered_df, filter_counts = _load_filtered_vegetation_fires(parquet_path)
    panel, panel_meta = _build_panel_dataset(filtered_df, GRID_RES_DEG)

    # Validation split strictly inside 2020-2024 to choose threshold without touching 2025
    subtrain = panel.loc[panel["year"].isin([2021, 2022, 2023])]
    val_2024 = panel.loc[panel["year"] == 2024]

    val_model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=50,
        random_state=seed,
    )
    val_model.fit(subtrain[FEATURE_COLUMNS], subtrain["target_hotspot"])
    val_prob = val_model.predict_proba(val_2024[FEATURE_COLUMNS])[:, 1]
    val_threshold = _find_best_f1_threshold(val_2024["target_hotspot"].to_numpy(), val_prob)

    # Final training on all 2021-2024 rows (lagged from 2020-2023); test ONCE on 2025
    train_df = panel.loc[panel["year"].isin([2021, 2022, 2023, 2024])]
    test_df = panel.loc[panel["year"] == 2025].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_hotspot"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_hotspot"].to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=50,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    test_prob = model.predict_proba(X_test)[:, 1]

    # Simple persistence benchmark: P(hotspot) = clipped(prev_year_same_month_count > 0)
    persistence_pred = (test_df["prev_year_same_month_count"].to_numpy() > 0).astype(float)
    persistence_metrics = _compute_metrics(y_test, persistence_pred, threshold=0.5)

    # Model metrics at default 0.5 threshold and validation-tuned threshold
    model_metrics_05 = _compute_metrics(y_test, test_prob, threshold=0.5)
    model_metrics_tuned = _compute_metrics(y_test, test_prob, threshold=val_threshold)

    # Permutation importance on 2025 test set (clearly labelled as test-set diagnostic)
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )
    feature_importance = {
        col: round(float(mean), 5)
        for col, mean in sorted(
            zip(FEATURE_COLUMNS, perm.importances_mean),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Save 2025 cell-level risk map (mean & peak monthly risk, plus observed detections)
    test_df["pred_prob"] = test_prob.astype("float32")
    risk_map_df = (
        test_df.groupby(["lat_bin", "lon_bin"], as_index=False)
        .agg(
            observed_months_with_hotspot=("target_hotspot", "sum"),
            observed_total_detections=("det_count", "sum"),
            predicted_mean_prob=("pred_prob", "mean"),
            predicted_max_prob=("pred_prob", "max"),
        )
        .sort_values("predicted_mean_prob", ascending=False)
        .reset_index(drop=True)
    )
    risk_map_df.to_csv(RISK_MAP_2025_PATH, index=False)

    # Save model artifact for dashboard / future modules
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "grid_resolution_deg": GRID_RES_DEG,
            "tuned_threshold_from_2024_val": val_threshold,
            "target_definition": "satellite_detected_vegetation_hotspot_type0_conf_nh",
        },
        MODEL_ARTIFACT_PATH,
    )

    report = {
        "model_name": "HistGradientBoostingClassifier (Baseline, VIIRS-only)",
        "target_definition": (
            "Binary occurrence (>=1 NASA VIIRS N20 detection with type==0 and "
            "confidence in {'n','h'}) per 0.25° x 0.25° cell per month. "
            "NOT confirmed ground wildfire ignition."
        ),
        "seed": seed,
        "filter_counts": filter_counts,
        "panel_metadata": panel_meta,
        "class_balance": {
            "train_2021_2024_rows": int(len(y_train)),
            "train_positive_rows": int(y_train.sum()),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_2025_rows": int(len(y_test)),
            "test_positive_rows": int(y_test.sum()),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "feature_columns": FEATURE_COLUMNS,
        "validation_2024_selected_threshold": round(float(val_threshold), 4),
        "test_2025_metrics_threshold_0_5": model_metrics_05,
        "test_2025_metrics_val_tuned_threshold": model_metrics_tuned,
        "persistence_baseline_2025_metrics": persistence_metrics,
        "permutation_importance_pr_auc_2025": feature_importance,
        "artifacts": {
            "model_artifact": str(MODEL_ARTIFACT_PATH),
            "risk_map_2025_csv": str(RISK_MAP_2025_PATH),
            "evaluation_json": str(EVAL_JSON_PATH),
        },
    }

    with EVAL_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def load_saved_evaluation(eval_path: Path = EVAL_JSON_PATH) -> Optional[Dict[str, object]]:
    """Load saved evaluation JSON if present."""
    if not eval_path.exists():
        return None
    with eval_path.open("r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    result = train_and_evaluate_baseline()
    print(json.dumps(result, indent=2))
