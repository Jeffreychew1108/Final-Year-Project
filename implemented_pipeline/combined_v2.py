"""Combine the retained IF and DAE scores with recent oil-temperature evidence."""

import numpy as np
import pandas as pd

POLICY = "v2"
MODEL_KEY = "combined_v2"
MODEL_NAME = "Combined IF + DAE (v2)"
OIL_SHARE_LIMIT = 0.40
IF_PRIORITY_RATIO = 1.12


def score(timestamps, segment_ids, if_ratio, p264_ratio, sensor_errors, oil_index):
    """Return the final score and trailing oil-error share for chronological rows."""
    times = pd.DatetimeIndex(timestamps).as_unit("ns")
    segments = np.asarray(segment_ids)
    errors = np.asarray(sensor_errors, dtype=np.float64)
    total = errors.sum(axis=1)
    share = np.divide(
        errors[:, oil_index], total, out=np.full(len(times), np.nan), where=total > 0,
    )
    reset = np.r_[True, (segments[1:] != segments[:-1]) | (np.diff(times.asi8) > 20_000_000_000)]
    trailing = (
        pd.Series(share, index=times)
        .groupby(np.cumsum(reset), sort=False)
        .rolling("30min", min_periods=1)
        .median()
        .to_numpy()
    )

    forest = np.asarray(if_ratio, dtype=np.float64)
    agreement = np.asarray(p264_ratio, dtype=np.float64)
    oil_ratio = np.divide(
        OIL_SHARE_LIMIT, trailing, out=np.zeros_like(trailing), where=trailing > 0,
    )
    oil_ratio[trailing == 0] = np.inf
    gate_ratio = np.maximum(forest / IF_PRIORITY_RATIO, oil_ratio)
    gate_passed = (forest >= IF_PRIORITY_RATIO) | (trailing <= OIL_SHARE_LIMIT)
    # Keep the inclusive evidence gate while the dashboard flags scores strictly above 1.
    gate_ratio[gate_passed] = np.maximum(gate_ratio[gate_passed], np.nextafter(1.0, np.inf))
    return np.minimum(agreement, gate_ratio), trailing
