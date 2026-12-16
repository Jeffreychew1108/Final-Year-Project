"""Upgrade a local dashboard cache with the selected V3 alert rule."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import pandas as pd

try:
    from .combined_cache import add_combined_rules
except ImportError:
    from combined_cache import add_combined_rules


def _read_frames(connection):
    frames = {}
    for split in ("validation", "test"):
        records = pd.read_sql_query(
            "SELECT * FROM records WHERE split=? ORDER BY timestamp_ns",
            connection, params=(split,),
        )
        if records.empty:
            raise ValueError(f"The existing cache has no {split} readings.")
        records.insert(0, "timestamp", pd.to_datetime(records.pop("timestamp_ns"), unit="ns"))
        episodes = pd.read_sql_query(
            "SELECT * FROM episodes WHERE split=? ORDER BY model, episode_id",
            connection, params=(split,),
        )
        for boundary in ("start", "end"):
            episodes[boundary] = pd.to_datetime(episodes.pop(f"{boundary}_ns"), unit="ns")
        # Keep the original detector episodes, replacing both derived sets exactly once.
        episodes = episodes[~episodes.model.isin(["combined_v2", "combined_v3"])]
        records, new_episodes = add_combined_rules(records)
        frames[split] = records, pd.concat((episodes, new_episodes), ignore_index=True)
    return frames


def _fingerprint(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def upgrade_cache(db):
    """Build and verify an upgraded copy before replacing the current cache."""
    try:
        from .prepare_dashboard import verify_cache, cache_manifest, write_cache
    except ImportError:
        from prepare_dashboard import verify_cache, cache_manifest, write_cache

    path = Path(db).resolve(strict=True)
    existing_fingerprint = _fingerprint(path)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        row = connection.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
        if row is None:
            raise ValueError("The existing cache does not contain an embedded manifest.")
        manifest = json.loads(row[0])
        if manifest.get("combined_policy") == "v3":
            return {"status": "already upgraded", "cache": str(path)}
        if manifest.get("schema_version") != 1:
            raise ValueError("Only existing schema 1 dashboard caches can be upgraded.")
        frames = _read_frames(connection)

    sidecar = path.with_name("manifest.json")
    with TemporaryDirectory(prefix=".cache-upgrade-", dir=path.parent) as directory:
        staged_db = Path(directory) / path.name
        write_cache(frames, cache_manifest(manifest), staged_db)
        receipt = verify_cache(staged_db, verify_sources=False)
        if _fingerprint(path) != existing_fingerprint:
            raise RuntimeError("The cache changed during the upgrade. Retry with the new cache.")

        sidecar_backup = Path(directory) / "previous-manifest.json"
        if sidecar.exists():
            shutil.copy2(sidecar, sidecar_backup)
        staged_db.with_name("manifest.json").replace(sidecar)
        try:
            staged_db.replace(path)
        except OSError:
            if sidecar_backup.exists():
                sidecar_backup.replace(sidecar)
            else:
                sidecar.unlink()
            raise
    return {**receipt, "cache": str(path)}
