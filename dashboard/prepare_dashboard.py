"""Build and verify the local MetroPT-3 dashboard database."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

try:
    from .dashboard_data import DEFAULT_DB, MODEL_LABELS, SCHEMA_VERSION, SENSORS, WORKSPACE
except ImportError:
    from dashboard_data import DEFAULT_DB, MODEL_LABELS, SCHEMA_VERSION, SENSORS, WORKSPACE

try:
    from .combined_cache import add_combined_rules
except ImportError:
    from combined_cache import add_combined_rules

from src.combined_v3 import MODEL_KEY, MODEL_NAME, POLICY

OUTPUTS = WORKSPACE / "outputs"
DATA = OUTPUTS / "metropt3_preprocessing"
COMPARISON = WORKSPACE / "results/final_comparison"
CONTEXT = ["timestamp", "split", "segment_id", "operating_cycle_id", "COMP", "reported_failure_reference"]
COMPARISON_NAMES = {"fixed": "Fixed Threshold (k=5.25)", "if": "Isolation Forest",
                    "dae": "Smoothed DAE", "combined": "Combined IF + DAE (p264)",
                    "combined_v2": "Combined IF + DAE (v2)", MODEL_KEY: MODEL_NAME}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hashes(expected):
    for name, signed in expected.items():
        path = WORKSPACE / name
        if name.startswith("implemented_pipeline/"):  # caches built before the folder was renamed
            path = WORKSPACE / "src" / name.split("/", 1)[1]
        if name in {"results/final_comparison/settings.json", "results/final_comparison/autoencoder.keras",
                    "implemented_pipeline/settings.json", "implemented_pipeline/autoencoder.keras",
                    "implemented_pipeline/isolation_forest.joblib"}:
            path = WORKSPACE / "models" / path.name
        if sha256(path) != signed:
            raise ValueError(f"Frozen source changed: {name}")


def _json(path):
    return json.loads(Path(path).read_text())


def average_precision(reference, scores):
    """Continuous-score AP with tied scores grouped; no ML runtime required."""
    labels = np.asarray(reference, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or values.shape != labels.shape or not np.isfinite(values).all():
        raise ValueError("AP requires aligned finite score and reference vectors.")
    if not labels.any():
        return 0.
    order = np.argsort(-values, kind="stable")
    ordered = values[order]
    end = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    true_positives = np.cumsum(labels[order])[end]
    increments = np.diff(np.r_[0, true_positives])
    return float(np.dot(increments / labels.sum(), true_positives / (end + 1)))


def assemble_records(frame, predictions, errors, cutoffs):
    """Align saved scores, preserve strict flags, and assign stable episodes."""
    result = frame[CONTEXT + SENSORS].copy().reset_index(drop=True)
    times = pd.DatetimeIndex(result.timestamp).as_unit("ns")
    if times.isna().any() or not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError("Cache requires original, unique, chronological timestamps.")
    errors = np.asarray(errors)
    if errors.shape != (len(result), len(SENSORS)) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Expected aligned, finite, nonnegative seven-sensor squared errors.")
    for model, saved in predictions.items():
        if len(saved) != len(result):
            raise ValueError(f"Prediction rows differ for {model}.")
        # IF exports its own running-cycle numbering. Preserve preprocessing
        # cycle IDs for raw context; compare all common chronological labels.
        for key in [k for k in CONTEXT if k != "operating_cycle_id"]:
            if key in saved and not np.array_equal(saved[key].to_numpy(), result[key].to_numpy()):
                raise ValueError(f"Prediction context differs for {model}: {key}")
        scores = saved.anomaly_score.to_numpy(dtype=np.float64)
        if not np.isfinite(scores).all() or saved.is_anomaly.isna().any():
            raise ValueError(f"Invalid saved scores or flags for {model}.")
        result[f"{model}_alert"] = saved.is_anomaly.to_numpy(dtype=bool)
        if model != "combined":
            cutoff = cutoffs[{"if": "IF", "dae": "DAE", "fixed": "fixed"}[model]]
            result[f"{model}_score"] = scores / cutoff
    # The archived p264 supporting score used the old DAE denominator. Rebuild
    # only this reporting ratio so score>1 exactly matches the final p264 flags.
    result["combined_score"] = np.minimum(result.if_score,
        predictions["dae"].anomaly_score.to_numpy(dtype=np.float64) / (1.02 * cutoffs["DAE"]))
    segment = result.segment_id.to_numpy()
    split = result.split.to_numpy()
    reset = np.r_[True, (segment[1:] != segment[:-1]) | (split[1:] != split[:-1]) |
                  (np.diff(times.asi8) > 20_000_000_000)]
    episodes = []
    for model in predictions:
        flag = result[f"{model}_alert"].to_numpy(dtype=bool)
        if not np.array_equal(flag, result[f"{model}_score"].to_numpy() > 1.):
            raise ValueError(f"Frozen strict decision does not reproduce flags: {model}")
        starts = flag & (reset | ~np.r_[False, flag[:-1]])
        ids = np.where(flag, np.cumsum(starts), 0).astype("int32")
        saved = predictions[model]
        if "alert_episode_id" in saved and not np.array_equal(ids, saved.alert_episode_id.to_numpy()):
            raise ValueError(f"Episode IDs differ from saved full-split predictions: {model}")
        result[f"{model}_episode_id"] = ids
        active = result.loc[flag, ["timestamp", "split", "reported_failure_reference", f"{model}_score"]].copy()
        active["episode_id"] = ids[flag]
        grouped = active.groupby("episode_id", sort=True).agg(
            split=("split", "first"), start=("timestamp", "min"), end=("timestamp", "max"),
            alert_rows=("timestamp", "size"), reference_rows=("reported_failure_reference", "sum"),
            peak_score=(f"{model}_score", "max")).reset_index()
        grouped["model"] = model
        grouped["pure_outside"] = grouped.reference_rows.eq(0)
        grouped["span_seconds"] = (grouped.end - grouped.start).dt.total_seconds()
        pure_ids = grouped.loc[grouped.pure_outside, "episode_id"]
        result[f"{model}_pure_outside"] = flag & np.isin(ids, pure_ids)
        episodes.append(grouped)
    for index, sensor in enumerate(SENSORS):
        result[f"dae_error_{sensor}"] = errors[:, index]
    result, final_episodes = add_combined_rules(result)
    return result, pd.concat([*episodes, final_episodes], ignore_index=True)


def write_cache(frames, manifest, db=DEFAULT_DB):
    """Atomically replace only the requested derived cache after preparation."""
    path = Path(db).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    manifest = dict(manifest)
    manifest["splits"] = {}
    try:
        with closing(sqlite3.connect(temporary)) as connection:
            for split, (records, episodes) in frames.items():
                records = records.copy()
                stamps = pd.DatetimeIndex(records.pop("timestamp")).as_unit("ns")
                records.insert(0, "timestamp_ns", stamps.asi8)
                records.to_sql("records", connection, if_exists="append", index=False, chunksize=5000)
                episodes = episodes.copy()
                episodes["start_ns"] = pd.DatetimeIndex(episodes.pop("start")).as_unit("ns").asi8
                episodes["end_ns"] = pd.DatetimeIndex(episodes.pop("end")).as_unit("ns").asi8
                episodes.to_sql("episodes", connection, if_exists="append", index=False)
                manifest["splits"][split] = {"rows": len(records), "start": str(stamps.min()), "end": str(stamps.max()),
                    "reference_rows": int(records.reported_failure_reference.sum()),
                    "gaps_over_20_seconds": int((np.diff(stamps.asi8) > 20_000_000_000).sum()),
                    "segments": int(records.segment_id.nunique()), "cycles": int(records.operating_cycle_id.nunique())}
            connection.execute("CREATE UNIQUE INDEX record_period ON records(split,timestamp_ns)")
            connection.execute("CREATE INDEX episode_period ON episodes(split,model,start_ns,end_ns)")
            connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            connection.execute("INSERT INTO metadata VALUES ('manifest',?)", (json.dumps(manifest, allow_nan=False),))
            connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            connection.commit()
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    sidecar = dict(manifest, cache_sha256=sha256(path), cache_bytes=path.stat().st_size)
    sidepath = path.with_name("manifest.json")
    temp_manifest = sidepath.with_name(sidepath.name + ".partial")
    temp_manifest.write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n")
    temp_manifest.replace(sidepath)
    return sidecar


def cache_manifest(manifest):
    """Record the active rule and the source used to produce its scores."""
    sources = dict(manifest["source_sha256"])
    for name in ("src/combined_v3.py", "dashboard/combined_cache.py",
                 "dashboard/model_selection.json", "results/final_comparison/detection_timing.csv",
                 "results/final_comparison/model_comparison.csv"):
        sources[name] = sha256(WORKSPACE / name)
    selection = _json(WORKSPACE / "dashboard/model_selection.json")
    if selection["default_detector"] != MODEL_KEY or selection["policy_id"] != POLICY:
        raise ValueError("Detector selection differs from the implemented policy.")
    return {**manifest, "combined_policy": POLICY, "model_labels": MODEL_LABELS,
            "model_choice": MODEL_NAME, "score_definition": selection["decision_rule"],
            "parameter_selection": selection["rationale"],
            "comparison_csv": "results/final_comparison/model_comparison.csv",
            "comparison": _comparison_rows(), "source_sha256": sources}


def _comparison_rows():
    frame = pd.read_csv(COMPARISON / "model_comparison.csv")
    return json.loads(frame.to_json(orient="records", double_precision=15))


def build_cache(db=DEFAULT_DB):
    """Recreate the four retained detectors' scores from the chronological CSVs."""
    import os
    os.environ.setdefault("KERAS_BACKEND", "torch")
    os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")
    sys.path.insert(0, str(WORKSPACE))
    import keras
    import torch
    import joblib
    from src.preprocess_metropt3 import read_split
    from src.detector import score_split

    torch.set_num_threads(1)
    model_dir = WORKSPACE / "models"
    settings_path = model_dir / "settings.json"
    weights = model_dir / "autoencoder.keras"
    forest_path = model_dir / "isolation_forest.joblib"
    metadata_path = DATA / "preprocessing_metadata.json"
    scaler_path = model_dir / "sensor_scaler.json"
    fixed_path = model_dir / "fixed_threshold.json"
    settings, metadata, scaler = map(_json, (settings_path, metadata_path, scaler_path))
    cutoffs = settings["cutoffs"]
    forest = joblib.load(forest_path)
    fixed_params = _json(fixed_path)
    if fixed_params["k"] != cutoffs["fixed"]:
        raise ValueError("Fixed-threshold parameters disagree with the retained cutoff.")
    dae = keras.models.load_model(weights, compile=False)
    frames = {}
    for split in ("validation", "test"):
        print(f"Scoring {split} records", flush=True)
        frame = read_split(DATA, split, metadata)
        scores, errors = score_split(frame, forest, dae, settings, scaler, fixed_params)
        frames[split] = assemble_records(frame, scores, errors, cutoffs)
    files = [settings_path, fixed_path, weights, forest_path, metadata_path, scaler_path, COMPARISON / "model_comparison.csv"]
    files.extend(DATA / name for name in metadata["data_files"].values())
    manifest = {"schema_version": SCHEMA_VERSION, "prepared_utc": datetime.now(timezone.utc).isoformat(),
                "model_labels": MODEL_LABELS, "cutoffs": cutoffs, "scaler": scaler,
                "failure_windows": metadata["failure_windows"], "new_fits": 0,
                "source_sha256": {str(p.relative_to(WORKSPACE)): sha256(p) for p in files}}
    write_cache(frames, cache_manifest(manifest), db)
    return verify_cache(db)


def verify_cache(db=DEFAULT_DB, verify_sources=True):
    """Verify cache bytes, source signatures and whole-split comparisons."""
    try:
        from . import dashboard_data as data
    except ImportError:
        import dashboard_data as data
    path = Path(db).resolve()
    manifest = data.load_manifest(path)
    if manifest.get("combined_policy") != POLICY:
        raise ValueError("Upgrade the cache first: python dashboard/prepare_dashboard.py --upgrade-v3")
    sidecar = _json(path.with_name("manifest.json"))
    if sidecar["cache_sha256"] != sha256(path):
        raise ValueError("Dashboard cache bytes changed since preparation.")
    if verify_sources:
        verify_hashes(manifest["source_sha256"])
    expected = pd.read_csv(COMPARISON / "model_comparison.csv", float_precision="round_trip")
    checked = rows = 0
    with data._connection(path) as connection:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed.")
        for split in ["validation", "test"]:
            for model, name in COMPARISON_NAMES.items():
                columns = ["split", "reported_failure_reference", f"{model}_alert", f"{model}_episode_id", f"{model}_pure_outside", f"{model}_score"]
                query = pd.read_sql_query("SELECT " + ",".join(columns) + " FROM records WHERE split=?", connection, params=(split,))
                for col in ["reported_failure_reference", f"{model}_alert", f"{model}_pure_outside"]:
                    query[col] = query[col].astype(bool)
                actual = data.summary(query, model)
                saved = expected.loc[expected.model.eq(name) & expected.split.eq(split)].iloc[0]
                aliases = {"rows": "observations", "reference_rows": "reference_positive_rows",
                           "total_episodes": "total_alert_episodes", "pure_outside_episodes": "false_alert_episodes"}
                for key in ["rows", "reference_rows", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "total_episodes", "pure_outside_episodes"]:
                    np.testing.assert_allclose(actual[key], saved[aliases.get(key, key)], rtol=0, atol=1e-14,
                        err_msg=f"{split}/{model}/{key}")
                np.testing.assert_allclose(average_precision(query.reported_failure_reference, query[f"{model}_score"]),
                    saved.average_precision_AP, rtol=0, atol=1e-14, err_msg=f"{split}/{model}/AP")
                episode_total = connection.execute("SELECT count(*) FROM episodes WHERE split=? AND model=?", (split, model)).fetchone()[0]
                if episode_total != actual["total_episodes"]:
                    raise ValueError(f"Episode table count differs: {split}/{model}")
                checked += 1
            rows += len(query)
    return {"status": "verified", "rows": rows, "model_split_checks": checked,
            "continuous_score_AP_checks": checked,
            "source_hashes": len(manifest["source_sha256"]), "cache": str(path), "new_fits": manifest.get("new_fits", 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--db", dest="db", type=Path, default=DEFAULT_DB,
                        help="Derived SQLite cache path (default outputs/metropt3_dashboard/cache.sqlite)")
    parser.add_argument("--verify", action="store_true", help="Verify an existing cache, frozen hashes and comparison counts")
    parser.add_argument("--force", action="store_true", help="Explicitly rebuild an existing derived cache")
    parser.add_argument("--upgrade-v3", "--upgrade-v2", action="store_true", help="Add V3 to an existing local cache without refitting")
    args = parser.parse_args()
    if args.upgrade_v3:
        try:
            from .upgrade_combined_cache import upgrade_cache
        except ImportError:
            from upgrade_combined_cache import upgrade_cache
        receipt = upgrade_cache(args.db)
    elif args.verify:
        receipt = verify_cache(args.db)
    elif args.db.exists() and not args.force:
        receipt = verify_cache(args.db)
    else:
        receipt = build_cache(args.db)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
