"""Three causal, label-free feature families for focused Isolation Forest tuning.

``rolling`` has 42 columns: seven current sensor readings plus their trailing
mean, population standard deviation, range, endpoint change and endpoint slope
per second. Windows contain observations in (now - window, now]. ``hybrid`` has
67 columns: those 42, the existing 24 non-redundant running-cycle summaries,
and the current COMP state. ``pneumatic`` has 49 columns: the same six statistics
for four instantaneous pressure/current relationships, those 24 running summaries
and COMP. The relationships are TP2-H1, TP3-TP2, TP3-Reservoirs and
TP3/(abs(Motor_current)+1). Cycles begin at a COMP 0-to-1 transition.

Both histories restart at an original segment boundary or a gap over 20 seconds.
No future reading, backward filling, calendar variable, label or ID value is a
feature. Timestamp differences and segment boundaries only define causal history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fixed_threshold_baseline as baseline
import isolation_forest_refined as refined
import isolation_forest_running as running

SENSORS = tuple(baseline.FEATURES)
FAMILIES = ('rolling', 'hybrid', 'pneumatic')


def build_features(frame: pd.DataFrame, window_minutes: int, family: str) -> pd.DataFrame:
    """Return finite features in input row order with a fresh RangeIndex.

    Call separately for each chronological data split. Non-finite source values,
    missing inputs and out-of-order timestamps are rejected rather than imputed.
    A singleton has zero spread, change and slope; duplicate timestamps are allowed.
    """
    if (not isinstance(window_minutes, (int, np.integer)) or isinstance(window_minutes, bool)
            or window_minutes <= 0):
        raise ValueError('window_minutes must be a positive integer.')
    if family not in FAMILIES:
        raise ValueError(f'Unknown feature family: {family}')
    required = ['timestamp', 'segment_id', 'COMP', *SENSORS]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f'Missing feature inputs: {missing}')
    data = frame[required].copy().reset_index(drop=True)
    data['timestamp'] = pd.to_datetime(data['timestamp'])
    if data['timestamp'].isna().any() or not data['timestamp'].is_monotonic_increasing:
        raise ValueError('Timestamps must be present and chronologically ordered.')
    if data['segment_id'].isna().any():
        raise ValueError('segment_id must be present for every row.')
    data[list(SENSORS)] = data[list(SENSORS)].astype(float)
    if not np.isfinite(data[[*SENSORS, 'COMP']].to_numpy(dtype=float)).all():
        raise ValueError('Sensor readings and COMP must be finite; no imputation is performed.')
    if not data['COMP'].isin([0, 1]).all():
        raise ValueError('COMP must contain only zero or one.')
    if family == 'pneumatic':
        channels = pd.DataFrame({'TP2_minus_H1': data['TP2'] - data['H1'],
                                 'TP3_minus_TP2': data['TP3'] - data['TP2'],
                                 'TP3_minus_Reservoirs': data['TP3'] - data['Reservoirs'],
                                 'TP3_per_current': data['TP3'] / (data['Motor_current'].abs() + 1)})
    else:
        channels = data[list(SENSORS)]
    columns = [f'{sensor}_{stat}' for sensor in channels
               for stat in ('current', 'window_mean', 'window_std', 'window_range', 'window_change', 'window_slope')]
    if family != 'rolling':
        columns += [f'cycle_{name}' for name in refined.NON_REDUNDANT] + ['COMP_current']
    if data.empty:
        return pd.DataFrame(columns=columns, dtype=float)

    timestamps = data['timestamp'].array.as_unit('ns').asi8
    reset = (data['segment_id'].ne(data['segment_id'].shift())
             | data['timestamp'].diff().dt.total_seconds().gt(20))
    reset.iloc[0] = True
    block = reset.cumsum()
    duration = pd.Timedelta(minutes=int(window_minutes))
    rolling = channels.assign(timestamp=data['timestamp']).groupby(block, sort=False).rolling(
        duration, on='timestamp', closed='right', min_periods=1)[list(channels)]
    mean = rolling.mean().reset_index(drop=True)
    std = rolling.std(ddof=0).reset_index(drop=True)
    low = rolling.min().reset_index(drop=True)
    high = rolling.max().reset_index(drop=True)
    # Search by actual time, then clamp to the current uninterrupted segment.
    block_start = np.maximum.accumulate(np.where(reset, np.arange(len(data)), 0))
    first = np.maximum(np.searchsorted(timestamps, timestamps - duration.value, side='right'), block_start)
    elapsed = (timestamps - timestamps[first]) / 1e9
    values = {}
    for sensor in channels:
        current = channels[sensor].to_numpy()
        change = current - current[first]
        slope = np.divide(change, elapsed, out=np.zeros(len(data)), where=elapsed > 0)
        values.update({f'{sensor}_current': current, f'{sensor}_window_mean': mean[sensor],
                       f'{sensor}_window_std': std[sensor], f'{sensor}_window_range': high[sensor] - low[sensor],
                       f'{sensor}_window_change': change, f'{sensor}_window_slope': slope})
    result = pd.DataFrame(values)
    if family != 'rolling':
        # The existing helper resets on time gaps. Calling it separately per block
        # additionally respects original segment changes even without a time gap.
        prefixes = [running.running_features(part.reset_index(drop=True), 20)[0][refined.NON_REDUNDANT]
                    for _, part in data.groupby(block, sort=False)]
        prefix = pd.concat(prefixes, ignore_index=True).add_prefix('cycle_')
        result = pd.concat([result, prefix], axis=1)
        result['COMP_current'] = data['COMP'].astype(float)
    result = result[columns].reset_index(drop=True)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError('Derived features contain non-finite values.')
    return result
