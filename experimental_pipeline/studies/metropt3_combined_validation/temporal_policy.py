"""Causal, vectorized Boolean alarm policy over frozen component scores.

This module only evaluates supplied arrays; it does not read data or fit models.
"""

import numpy as np
import pandas as pd


def _duration(value, name, positive=False):
    """Validate a finite scalar policy parameter."""
    try:
        if np.ndim(value) != 0:
            raise ValueError
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite scalar") from error
    if not np.isfinite(number) or (number <= 0 if positive else number < 0):
        relation = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {relation}")
    return number


def _seconds(timestamps):
    """Return monotonic numeric seconds, accepting datetime-like inputs."""
    values = np.asarray(timestamps)
    if values.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    if values.dtype.kind in "biuf":
        if not np.isfinite(values).all():
            raise ValueError("timestamps must be finite and nonmissing")
        if np.any(values[1:] < values[:-1]):
            raise ValueError("timestamps must be nondecreasing")
        if values.dtype.kind in "iu" and len(values):
            # Unsigned subtraction preserves exact differences from a large
            # integer origin without signed-overflow or epoch-rounding loss.
            return (values.astype(np.uint64) -
                    np.uint64(values[0])).astype(np.float64)
        return values.astype(np.float64, copy=False)
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(
            values, errors="raise", utc=True, format="mixed"))
        if dates.isna().any():
            raise ValueError("timestamps must be finite and nonmissing")
        nanoseconds = dates.to_numpy(dtype="datetime64[ns]").view(np.int64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timestamps must be valid datetimes or numeric seconds") from error
    if np.any(nanoseconds[1:] < nanoseconds[:-1]):
        raise ValueError("timestamps must be nondecreasing")
    if not len(nanoseconds):
        return np.empty(0, dtype=np.float64)
    elapsed = (nanoseconds.astype(np.uint64) - np.uint64(nanoseconds[0]))
    return elapsed.astype(np.float64) / 1e9


def temporal_alerts(timestamps, segment_ids, if_ratio, dae_ratio,
                    if_entry=1.0, dae_entry=1.0, opening_seconds=0.0,
                    grace_seconds=0.0, support="unconditional"):
    """Evaluate causal temporal agreement and return one Boolean per row.

    Entry requires ``if_ratio > if_entry`` and ``dae_ratio > dae_entry``
    continuously for ``opening_seconds`` of elapsed time. The current row
    becomes confirmed when that duration is reached; earlier rows remain
    unchanged. Every subsequent qualifying row refreshes confirmation.

    A confirmed alert may continue for at most ``grace_seconds`` after its
    last confirmation, including that time boundary. Zero grace emits only
    confirmed entry rows, including when timestamps are duplicated. With
    ``support='either'``, every row since confirmation must satisfy an
    original component threshold (ratio > 1) or the entry rule; a support
    loss clears the prior confirmation until a new confirmation occurs.

    Segment changes and gaps strictly greater than 20 seconds reset every
    timer before evaluating the current row. Inputs must be equally sized
    one-dimensional arrays with nondecreasing finite timestamps, nonmissing
    finite segment IDs, and finite nonnegative ratios. String segment IDs
    are accepted. The implementation takes O(n) time and O(n) memory.
    """
    if_entry = _duration(if_entry, "if_entry", positive=True)
    dae_entry = _duration(dae_entry, "dae_entry", positive=True)
    opening_seconds = _duration(opening_seconds, "opening_seconds")
    grace_seconds = _duration(grace_seconds, "grace_seconds")
    if support not in ("unconditional", "either"):
        raise ValueError("support must be 'unconditional' or 'either'")

    times = _seconds(timestamps)
    segments = np.asarray(segment_ids)
    try:
        left = np.asarray(if_ratio, dtype=np.float64)
        right = np.asarray(dae_ratio, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("component ratios must be finite nonnegative numbers") from error
    arrays = (segments, left, right)
    if any(values.ndim != 1 or len(values) != len(times) for values in arrays):
        raise ValueError("all inputs must be equally sized one-dimensional arrays")
    if (not np.isfinite(left).all() or not np.isfinite(right).all() or
            np.any(left < 0) or np.any(right < 0)):
        raise ValueError("component ratios must be finite and nonnegative")
    if pd.isna(segments).any():
        raise ValueError("segment_ids must be finite and nonmissing")
    if segments.dtype.kind in "biufc":
        finite_segments = np.isfinite(segments).all()
    else:
        numeric_segments = pd.to_numeric(segments, errors="coerce")
        finite_segments = not np.isinf(numeric_segments).any()
    if not finite_segments:
        raise ValueError("segment_ids must be finite and nonmissing")

    count = len(times)
    if not count:
        return np.empty(0, dtype=bool)
    indices = np.arange(count, dtype=np.int64)
    reset = np.empty(count, dtype=bool)
    reset[0] = True
    with np.errstate(over="ignore", invalid="ignore"):
        reset[1:] = ((segments[1:] != segments[:-1]) |
                     (times[1:] - times[:-1] > 20.0))
    entry = (left > if_entry) & (right > dae_entry)

    if opening_seconds == 0.0:
        confirmed = entry
    else:
        start = reset.copy()
        start[1:] |= ~entry[:-1]
        start &= entry
        run_start = np.maximum.accumulate(np.where(start, indices, 0))
        with np.errstate(over="ignore", invalid="ignore"):
            confirmed = entry & (times - times[run_start] >= opening_seconds)

    if grace_seconds == 0.0:
        return confirmed

    if support == "either":
        supported = (left > 1.0) | (right > 1.0) | entry
        reset |= ~supported
    last_reset = np.maximum.accumulate(np.where(reset, indices, -1))
    last_confirmation = np.maximum.accumulate(np.where(confirmed, indices, -1))
    valid = (last_confirmation >= 0) & (last_confirmation >= last_reset)
    with np.errstate(over="ignore", invalid="ignore"):
        elapsed = times - times[np.maximum(last_confirmation, 0)]
    return valid & (elapsed <= grace_seconds)
