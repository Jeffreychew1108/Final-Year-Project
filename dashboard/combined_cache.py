"""Add final combined scores and episodes to the chronological dashboard records."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    from .dashboard_data import SENSORS
except ImportError:
    from dashboard_data import SENSORS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from implemented_pipeline.combined_v3 import Evidence, MODEL_KEY, Policy, v3_policy


def add_combined_rules(records):
    """Recompute V2 and V3 on a full split, before any dashboard date filtering."""
    if records.empty or records["split"].nunique() != 1:
        raise ValueError("Supply one complete chronological split.")
    times = pd.DatetimeIndex(records["timestamp"]).as_unit("ns")
    if times.hasnans:
        raise ValueError("Missing reading timestamp")
    evidence = Evidence(
        times.asi8, records.segment_id, records.if_score, records.dae_score,
        records[[f"dae_error_{sensor}" for sensor in SENSORS]],
        SENSORS.index("Oil_temperature"), records.Oil_temperature,
    )
    np.testing.assert_array_equal(evidence.agreed, records.combined_alert)
    policy = v3_policy()
    records["combined_v2_oil_share"] = evidence.median_share(policy.share_minutes)
    records["combined_v3_agreement_s"] = evidence.age
    records["combined_v3_peak_c"] = evidence.temperature_stat(policy.peak_minutes)
    episodes = []
    for key, rule in (("combined_v2", Policy()), (MODEL_KEY, policy)):
        episodes.append(_episodes(records, key, evidence.score(rule), evidence.reset))
    records["combined_v3_override"] = records.combined_v3_alert & ~records.combined_v2_alert
    return records, pd.concat(episodes, ignore_index=True)


def _episodes(records, key, values, reset):
    flag = values > 1
    starts = flag & (reset | ~np.r_[False, flag[:-1]])
    ids = np.where(flag, np.cumsum(starts), 0).astype(np.int32)

    recorded = records.loc[flag, ["timestamp", "split", "reported_failure_reference"]].copy()
    recorded["episode_id"] = ids[flag]
    recorded["score"] = values[flag]
    episodes = recorded.groupby("episode_id", sort=True).agg(
        split=("split", "first"), start=("timestamp", "min"), end=("timestamp", "max"),
        alert_rows=("timestamp", "size"), reference_rows=("reported_failure_reference", "sum"),
        peak_score=("score", "max"),
    ).reset_index()
    episodes["model"] = key
    episodes["pure_outside"] = episodes["reference_rows"].eq(0)
    episodes["span_seconds"] = (episodes["end"] - episodes["start"]).dt.total_seconds()

    records[f"{key}_score"] = values
    records[f"{key}_alert"] = flag
    records[f"{key}_episode_id"] = ids
    records[f"{key}_pure_outside"] = flag & np.isin(
        ids, episodes.loc[episodes["pure_outside"], "episode_id"],
    )
    return episodes
