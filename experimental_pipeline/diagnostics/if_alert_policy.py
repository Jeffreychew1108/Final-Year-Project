"""Causal alert hysteresis with elapsed-time persistence and original-gap resets.

This module reads no files and fits no model. Numeric timestamps are seconds;
datetime-like timestamps are converted to elapsed seconds from the first row.
Duplicate timestamps are valid, but time must never decrease.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _finite_scalar(value, name):
    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f'{name} must be a finite scalar')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite scalar') from exc
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _elapsed_seconds(timestamps):
    values = np.asarray(timestamps)
    if values.ndim != 1:
        raise ValueError('timestamps must be one-dimensional')
    if values.dtype.kind in 'biuf':
        seconds = values.astype(np.float64)
        if not np.isfinite(seconds).all():
            raise ValueError('timestamps must be finite')
        seconds = seconds - seconds[0] if len(seconds) else seconds
    else:
        try:
            dates = pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit('ns')
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('timestamps must contain valid datetime values or numeric seconds') from exc
        if dates.isna().any():
            raise ValueError('timestamps must not contain missing values')
        nanoseconds = dates.asi8
        seconds = (nanoseconds - nanoseconds[0]) / 1e9 if len(nanoseconds) else np.empty(0)
    if not np.isfinite(seconds).all() or np.any(np.diff(seconds) < 0):
        raise ValueError('timestamps must be finite and chronologically nondecreasing')
    return seconds


def causal_alerts(timestamps, segment_ids, scores, entry_threshold, exit_threshold,
                  opening_seconds, closing_seconds) -> np.ndarray:
    """Return boolean alerts known at each observation, without backfilling.

    A continuous run with score >entry opens at its first observed timestamp at
    least opening_seconds after the run starts. A run with score <=exit closes
    analogously. Both timers and active state reset at every original segment
    change or timestamp gap >20 seconds. An immediate opening may take effect on
    the reset timestamp itself. Exit must be <=entry; persistence is nonnegative.
    All inputs are finite, equally sized one-dimensional sequences. Segment IDs
    may be numeric or categorical but cannot be missing (or numeric infinity).
    """
    entry = _finite_scalar(entry_threshold, 'entry_threshold')
    exit_ = _finite_scalar(exit_threshold, 'exit_threshold')
    opening = _finite_scalar(opening_seconds, 'opening_seconds')
    closing = _finite_scalar(closing_seconds, 'closing_seconds')
    if exit_ > entry:
        raise ValueError('exit_threshold must be <= entry_threshold')
    if opening < 0 or closing < 0:
        raise ValueError('opening_seconds and closing_seconds must be nonnegative')
    seconds = _elapsed_seconds(timestamps)
    segments = np.asarray(segment_ids)
    raw_scores = np.asarray(scores)
    if segments.ndim != 1 or raw_scores.ndim != 1:
        raise ValueError('segment_ids and scores must be one-dimensional')
    if len(seconds) != len(segments) or len(seconds) != len(raw_scores):
        raise ValueError('timestamps, segment_ids and scores must have equal lengths')
    if np.asarray(pd.isna(segments)).any():
        raise ValueError('segment_ids must not contain missing values')
    if segments.dtype.kind in 'biufc' and not np.isfinite(segments).all():
        raise ValueError('numeric segment_ids must be finite')
    if segments.dtype.kind == 'O' and any(isinstance(v, (int, float, complex, np.number))
                                         and not np.isfinite(v) for v in segments):
        raise ValueError('numeric segment_ids must be finite')
    if np.iscomplexobj(raw_scores):
        raise ValueError('scores must be finite real numbers')
    try:
        values = raw_scores.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('scores must be finite real numbers') from exc
    if not np.isfinite(values).all():
        raise ValueError('scores must be finite')
    if not len(values):
        return np.empty(0, dtype=bool)

    reset = np.r_[True, (segments[1:] != segments[:-1]) | (np.diff(seconds) > 20)]
    above, below = values > entry, values <= exit_
    enter_start = above & (reset | ~np.r_[False, above[:-1]])
    exit_start = below & (reset | ~np.r_[False, below[:-1]])
    above_since = np.maximum.accumulate(np.where(enter_start, seconds, -np.inf))
    below_since = np.maximum.accumulate(np.where(exit_start, seconds, -np.inf))
    enter_ready = above & (seconds - above_since >= opening)
    exit_ready = below & (seconds - below_since >= closing)
    index = np.arange(len(values))
    latest_enter = np.maximum.accumulate(np.where(enter_ready, index, -1))
    latest_exit = np.maximum.accumulate(np.where(exit_ready | reset, index, -1))
    return (latest_enter >= 0) & (latest_enter >= latest_exit)
