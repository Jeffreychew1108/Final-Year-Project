"""Running-cycle sensor features and trailing scores used by the retained detector."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from implemented_pipeline.preprocess_metropt3 import ANALOG_SENSORS as SENSORS, smooth

STATISTICS = ['mean', 'std', 'min', 'max', 'range']
CHANGE_SENSORS = ['TP3', 'Reservoirs', 'Oil_temperature']
CYCLE_FEATURES = (['duration_seconds', 'load_fraction']
                  + [f'{sensor}_{stat}' for sensor in SENSORS for stat in STATISTICS]
                  + [f'{sensor}_change' for sensor in CHANGE_SENSORS])


def recut_cycles(frame: pd.DataFrame, max_gap_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start a cycle at a COMP 0-to-1 change or after a gap longer than max_gap_seconds.

    Returns the frame used to build cycle features (its segment_id = stretch with no longer gap) and
    the frame used for scoring records (original segment_id, so alert episodes match the other models).
    """
    gap = frame['timestamp'].diff().dt.total_seconds()
    long_gap = gap.isna() | gap.gt(max_gap_seconds)
    rising = frame['COMP'].eq(1) & frame['COMP'].shift().eq(0)
    cycle = (long_gap | rising).cumsum().astype('int32')
    return frame.assign(operating_cycle_id=cycle, segment_id=long_gap.cumsum().astype('int32')), frame.assign(operating_cycle_id=cycle)


def running_features(frame: pd.DataFrame, max_gap_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summaries of each record's cycle from its first record up to this one; nothing later is used.
    duration_seconds is the time elapsed so far.
    """
    cycle_frame, row_frame = recut_cycles(frame, max_gap_seconds)
    cycle = cycle_frame['operating_cycle_id']
    def by_cycle(series):
        return series.groupby(cycle, sort=False)
    count = cycle.groupby(cycle, sort=False).cumcount() + 1
    columns = {'duration_seconds': (frame['timestamp'] - by_cycle(frame['timestamp']).transform('first')).dt.total_seconds(),
               'load_fraction': by_cycle(1 - frame['COMP']).cumsum() / count}
    for sensor in SENSORS:
        x = frame[sensor].astype(float)
        mean = by_cycle(x).cumsum() / count
        spread = (by_cycle(x * x).cumsum() / count - mean ** 2).clip(lower=0)
        low, high = by_cycle(x).cummin(), by_cycle(x).cummax()
        columns.update({f'{sensor}_mean': mean, f'{sensor}_std': np.sqrt(spread), f'{sensor}_min': low,
                        f'{sensor}_max': high, f'{sensor}_range': high - low})
    for sensor in CHANGE_SENSORS:
        columns[f'{sensor}_change'] = frame[sensor] - by_cycle(frame[sensor]).transform('first')
    table = pd.DataFrame(columns)[CYCLE_FEATURES].reset_index(drop=True)
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError('Running features contain non-finite values.')
    return table, row_frame.reset_index(drop=True), cycle_frame.reset_index(drop=True)


def record_scores(model: IsolationForest, table: pd.DataFrame, features: list[str]) -> np.ndarray:
    return -model.score_samples(table[features].to_numpy(dtype=float))


def score(frame, model, settings):
    """Use the retained feature order and trailing two-minute median."""
    features, rows, _ = running_features(frame, settings["cycle_gap_seconds"])
    raw = record_scores(model, features, settings["forest_features"])
    return smooth(rows, raw, 2)
