"""Read-only historical dashboard access. This module never loads an ML model.

Sensor residuals describe pointwise reconstruction discrepancy in squared
training standard deviations. They are not causal fault attribution, IF feature
importance, or an additive explanation of a trailing-median alarm decision.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_DB = WORKSPACE / "outputs/metropt3_dashboard/cache.sqlite"
SENSORS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
MODEL_LABELS = {"combined_v3": "Combined IF + DAE (v3)",
                "combined_v2": "Combined IF + DAE (v2)", "combined": "Combined IF + DAE (p264)", "dae": "Smoothed DAE",
                "if": "Isolation Forest", "fixed": "Fixed Threshold"}
SCHEMA_VERSION = 1


@contextmanager
def _connection(db=DEFAULT_DB):
    path = Path(db).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dashboard cache missing: {path}. Run python3 dashboard/prepare_dashboard.py first.")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        yield connection
    finally:
        connection.close()


def _split(split):
    if split not in ("validation", "test"):
        raise ValueError("Only the historical validation and test splits are available.")


def _model(model):
    if model not in MODEL_LABELS:
        raise ValueError(f"Unknown detector: {model}")


def _ns(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is not None:
        raise ValueError("Use valid timezone-naive source timestamps.")
    return stamp.as_unit("ns").value


def load_manifest(db=DEFAULT_DB) -> dict:
    """Return the metadata embedded in this exact database, not another cache."""
    with _connection(db) as connection:
        row = connection.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
    if row is None:
        raise ValueError("Cache manifest is missing; rerun prepare_dashboard.py --force.")
    manifest = json.loads(row[0])
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Cache schema differs; rerun prepare_dashboard.py --force.")
    return manifest


def bounds(split, db=DEFAULT_DB) -> tuple[pd.Timestamp, pd.Timestamp]:
    _split(split)
    with _connection(db) as connection:
        low, high = connection.execute(
            "SELECT min(timestamp_ns),max(timestamp_ns) FROM records WHERE split=?", (split,)).fetchone()
    if low is None:
        raise ValueError(f"No records are cached for {split}.")
    return pd.Timestamp(low, unit="ns"), pd.Timestamp(high, unit="ns")


def query_records(split, start, end, db=DEFAULT_DB) -> pd.DataFrame:
    """Inclusive source-time query; saved scores retain their full causal history.

    Episode IDs and pure-outside status describe the full split. A clipped query
    must not relabel a mixed episode as entirely outside its reference window.
    Extra absolute_z_<sensor> columns use the saved training-only scaler.
    """
    _split(split)
    low, high = _ns(start), _ns(end)
    with _connection(db) as connection:
        result = pd.read_sql_query(
            "SELECT * FROM records WHERE split=? AND timestamp_ns>=? AND timestamp_ns<=? ORDER BY timestamp_ns",
            connection, params=(split, low, high))
        scaler = json.loads(connection.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])["scaler"]
    result["timestamp"] = pd.to_datetime(result.pop("timestamp_ns"), unit="ns")
    for key in ["reported_failure_reference", "combined_v3_override", *[f"{m}_alert" for m in MODEL_LABELS],
                *[f"{m}_pure_outside" for m in MODEL_LABELS]]:
        if key in result:
            result[key] = result[key].astype(bool)
    for sensor, mean, scale in zip(SENSORS, scaler["mean"], scaler["scale"], strict=True):
        result[f"absolute_z_{sensor}"] = np.abs((result[sensor] - mean) / scale)
    return result


def query_episodes(split, model, start, end, db=DEFAULT_DB) -> pd.DataFrame:
    """Return full episodes overlapping the inclusive period, without clipping."""
    _split(split); _model(model)
    with _connection(db) as connection:
        result = pd.read_sql_query(
            "SELECT episode_id,start_ns,end_ns,alert_rows,reference_rows,pure_outside,peak_score,span_seconds "
            "FROM episodes WHERE split=? AND model=? AND end_ns>=? AND start_ns<=? ORDER BY start_ns",
            connection, params=(split, model, _ns(start), _ns(end)))
    result["start"] = pd.to_datetime(result.pop("start_ns"), unit="ns")
    result["end"] = pd.to_datetime(result.pop("end_ns"), unit="ns")
    result["pure_outside"] = result.pure_outside.astype(bool)
    return result[["episode_id", "start", "end", "alert_rows", "reference_rows", "pure_outside", "peak_score", "span_seconds"]]


def summary(frame, model) -> dict:
    """Point metrics for visible full-resolution rows; episodes use stable IDs.

    Pure-outside counts use full-episode status, even if only part is visible.
    Values are reference-window agreement metrics, not verified fault accuracy.
    """
    _model(model)
    y = frame.reported_failure_reference.to_numpy(dtype=bool)
    flagged = frame[f"{model}_alert"].to_numpy(dtype=bool)
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())
    active = frame.loc[flagged]
    identity = ["split", f"{model}_episode_id"]
    total = len(active[identity].drop_duplicates())
    pure = len(active.loc[active[f"{model}_pure_outside"], identity].drop_duplicates())
    return {"rows": len(frame), "alert_rows": int(flagged.sum()), "reference_rows": int(y.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "total_episodes": total, "pure_outside_episodes": pure}


def sensor_evidence(row, model) -> pd.DataFrame:
    """Describe a selected observation without claiming causal attribution.

    DAE/combined evidence is the unsmoothed, pointwise squared reconstruction
    residual and its share of the seven-sensor sum. Fixed/IF show training z
    deviations; those are contextual evidence for IF, never feature importance.
    """
    _model(model)
    errors = np.asarray([row[f"dae_error_{s}"] for s in SENSORS], dtype=float)
    total = errors.sum()
    result = pd.DataFrame({"sensor": SENSORS, "value": [row[s] for s in SENSORS],
        "absolute_z": [row[f"absolute_z_{s}"] for s in SENSORS],
        "reconstruction_error": errors,
        "reconstruction_share": errors / total * 100. if total > 0 else np.zeros(len(SENSORS))})
    order = "reconstruction_error" if model in ("dae", "combined", "combined_v2", "combined_v3") else "absolute_z"
    result = result.sort_values(order, ascending=False, kind="stable").reset_index(drop=True)
    result.attrs["caveat"] = (
        "Pointwise reconstruction discrepancies are not causal fault attribution and do not add up to the "
        "30-minute trailing-median DAE decision. Training z deviations are contextual evidence, not IF feature importance. "
        "The combined decision also requires the retained IF score to exceed its fixed cutoff.")
    return result
