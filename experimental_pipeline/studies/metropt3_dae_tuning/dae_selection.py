"""Exact multi-cutoff metrics and causal score smoothing, with no data-file I/O.

All alerts use ``score > threshold``. Episode counting uses sorted path minima,
so evaluating k thresholds costs O(n log n + k log n), rather than rescanning n
records for every cutoff. A reference-touching episode can bridge multiple
reference blocks; those bridges are counted once through their path minima.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def _context(frame: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    required = ['timestamp', 'segment_id']
    if any(name not in frame for name in required):
        raise ValueError('Every row requires timestamp and segment_id.')
    try:
        times = pd.DatetimeIndex(pd.to_datetime(frame['timestamp'])).as_unit('ns')
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Timestamps must be valid datetimes.') from error
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError('Timestamps must be present and chronologically ordered.')
    segments = frame['segment_id']
    if segments.isna().any():
        raise ValueError('segment_id must be present for every row.')
    if not len(frame):
        return times, np.empty(0, dtype=bool)
    values = segments.to_numpy()
    # Normalize datetime units before comparing to a nanosecond gap threshold.
    reset = np.r_[True, (values[1:] != values[:-1]) |
                   (np.diff(times.asi8) > 20_000_000_000)]
    return times, reset


def _finite_vector(values, size: int | None, name: str) -> np.ndarray:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must contain finite numeric values.') from error
    if result.ndim != 1 or (size is not None and len(result) != size) or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a finite 1D array matching its records.')
    return result


def smooth(frame: pd.DataFrame, values, minutes: float) -> np.ndarray:
    """Trailing right-closed median, reset on segment changes or gaps >20s.

    A 1D score or 2D sensor matrix is accepted; each column is smoothed
    independently. Duplicate timestamps remain causal in their input row order.
    Zero minutes returns an independent copy after validating all inputs.
    """
    times, reset = _context(frame)
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError('Smoothing values must be finite numeric values.') from error
    if (result.ndim not in (1, 2) or len(result) != len(frame)
            or (result.ndim == 2 and result.shape[1] == 0) or not np.isfinite(result).all()):
        raise ValueError('Smoothing values must be a finite 1D/2D array matching frame rows.')
    if (isinstance(minutes, (bool, np.bool_)) or not np.isscalar(minutes)
            or not np.isfinite(minutes) or minutes < 0):
        raise ValueError('Smoothing minutes must be finite and nonnegative.')
    if minutes == 0 or not len(frame):
        return result.copy()
    width = pd.Timedelta(minutes=float(minutes))
    if width.value <= 0:
        raise ValueError('Positive smoothing minutes must span at least one nanosecond.')
    scalar = result.ndim == 1
    matrix = result[:, None] if scalar else result
    columns = [f'value_{i}' for i in range(matrix.shape[1])]
    table = pd.DataFrame(matrix, columns=columns)
    table['_timestamp'] = times
    table['_block'] = reset.cumsum()
    rolled = (table.groupby('_block', sort=False)
        .rolling(width, on='_timestamp', closed='right', min_periods=1)[columns]
        .median().reset_index(level=0, drop=True).sort_index().to_numpy())
    return rolled[:, 0] if scalar else rolled


def _count_greater(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    ordered = np.sort(values)
    return len(ordered) - np.searchsorted(ordered, cuts, side='right')


def _class_links(scores: np.ndarray, mask: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Minimum score along each uninterrupted path between like-class records.

    Consecutive records of one class may have the other class between them. If
    every intervening score exceeds a cut they belong to the same alert episode.
    The reduceat ranges partition the record sequence, so this step is O(n).
    """
    positions = np.flatnonzero(mask)
    if len(positions) < 2:
        return np.empty(0, dtype=float)
    paths = np.minimum(np.minimum.reduceat(scores, positions)[:-1], scores[positions[1:]])
    return paths[blocks[positions[:-1]] == blocks[positions[1:]]]


def threshold_metrics(frame: pd.DataFrame, scores, thresholds, windows, deadlines) -> pd.DataFrame:
    """Compute exact timestamp, event and episode metrics for all strict cuts.

    ``windows`` uses metadata dictionaries with inclusive ``Start``/``End``.
    Only windows intersecting this frame receive numbered output columns.
    ``deadlines`` may align with those observed windows or with all windows. An
    empty list uses each observed window's end, imposing no earlier deadline.
    Continuous-score AP is computed once and shared by every threshold row.
    """
    times, reset = _context(frame)
    if not len(frame):
        raise ValueError('Threshold metrics require at least one record.')
    values = _finite_vector(scores, len(frame), 'Scores')
    cuts = _finite_vector(thresholds, None, 'Thresholds')
    if 'reported_failure_reference' not in frame:
        raise ValueError('Reference labels are required for metric evaluation.')
    reference = frame['reported_failure_reference']
    if reference.isna().any() or not reference.isin([0, 1]).all():
        raise ValueError('Reference labels must be present and binary.')
    y = reference.to_numpy(dtype=bool)
    tp = _count_greater(values[y], cuts)
    fp = _count_greater(values[~y], cuts)
    fn, tn = int(y.sum()) - tp, int((~y).sum()) - fp
    precision = np.divide(tp, tp+fp, out=np.zeros(len(cuts)), where=tp+fp > 0)
    recall = np.divide(tp, tp+fn, out=np.zeros(len(cuts)), where=tp+fn > 0)
    f1 = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros(len(cuts)), where=2*tp+fp+fn > 0)
    adjacent = np.minimum(values[:-1], values[1:])[~reset[1:]]
    episodes = tp+fp - _count_greater(adjacent, cuts)
    blocks = reset.cumsum()
    positive_touching = tp - _count_greater(_class_links(values, y, blocks), cuts)
    negative_touching = fp - _count_greater(_class_links(values, ~y, blocks), cuts)
    ap = float(average_precision_score(y, values)) if y.any() else 0.
    table = pd.DataFrame(dict(threshold=cuts, tp=tp, fp=fp, fn=fn, tn=tn,
        precision=precision, recall=recall, f1=f1, average_precision_AP=ap, ap=ap,
        accuracy=(tp+tn)/len(frame), observations=len(frame), reference_positive_rows=int(y.sum()),
        alert_rows=tp+fp, total_episodes=episodes,
        pure_outside_episodes=episodes-positive_touching, any_outside_episodes=negative_touching))

    windows = [] if windows is None else list(windows)
    deadlines = [] if deadlines is None else list(deadlines)
    observed = []
    for original_i, window in enumerate(windows):
        try:
            start, end = pd.Timestamp(window['Start']), pd.Timestamp(window['End'])
            if pd.isna(start) or pd.isna(end) or start > end:
                raise ValueError('Invalid reference window bounds.')
            mask = np.asarray((times >= start) & (times <= end))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Reference windows require valid inclusive Start/End datetimes.') from error
        if mask.any():
            observed.append((original_i, start, end, mask))
    if deadlines and len(deadlines) not in (len(observed), len(windows)):
        raise ValueError('Deadlines must align with observed windows or all windows.')
    detected, timely_count = np.zeros(len(cuts), dtype=int), np.zeros(len(cuts), dtype=int)
    for i, (original_i, start, end, mask) in enumerate(observed):
        deadline = end if not deadlines else pd.Timestamp(deadlines[
            original_i if len(deadlines) == len(windows) else i])
        if pd.isna(deadline):
            raise ValueError('First-alert deadlines must be valid datetimes.')
        early = mask & np.asarray(times <= deadline)
        detected_here = values[mask].max() > cuts
        timely = values[early].max() > cuts if early.any() else np.zeros(len(cuts), dtype=bool)
        table[f'window_tp_{i}'] = _count_greater(values[mask], cuts)
        table[f'timely_{i}'] = timely
        detected += detected_here
        timely_count += timely
    table['events_detected'] = detected
    table['events_timely'] = timely_count
    return table
