"""Causal filters for the saved IF and DAE ratios. No event labels are used here."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


MODEL_KEY = "combined_v3"
MODEL_NAME = "Combined IF + DAE (v3)"
POLICY = "v3"
OIL_P99_C = 81.55  # Higher COMP-specific training P99 in results/combined_v3/training_limits.csv


@dataclass(frozen=True)
class Policy:
    priority: float = 1.12
    share_limit: float = 0.40
    share_minutes: int = 30
    persistence_seconds: int = 0    # Zero disables the override
    temperature_floor: float | None = None
    peak_minutes: int = 0  # Positive: recent peak within uninterrupted agreement

    def __post_init__(self):
        if self.peak_minutes < 0 or (self.peak_minutes and self.temperature_floor is None):
            raise ValueError("A rolling peak needs a temperature threshold")
        if self.priority < 1 or not 0 < self.share_limit <= 1 or self.share_minutes <= 0:
            raise ValueError("Invalid IF or oil gate")
        if self.persistence_seconds < 0 or (self.temperature_floor is not None and
                (not self.persistence_seconds or not np.isfinite(self.temperature_floor))):
            raise ValueError("A thermal override needs a finite threshold and positive duration")


def v3_policy(training_floor_c=OIL_P99_C):
    """Use the higher of the two COMP-specific training oil temperature P99s."""
    return Policy(persistence_seconds=60, temperature_floor=training_floor_c, peak_minutes=60)


def boundaries(times_ns, segments):
    delta = np.diff(times_ns)
    if len(times_ns) == 0 or np.any(delta <= 0) or len(segments) != len(times_ns):
        raise ValueError("Expected unique, chronological observations from one split")
    return np.r_[True, (segments[1:] != segments[:-1]) | (delta > 20_000_000_000)]


def agreement_age(times_ns, agreed, reset):
    """Elapsed time since uninterrupted V1 agreement began. Never backdate a flag."""
    restart = reset | ~agreed | ~np.r_[False, agreed[:-1]]
    start = np.maximum.accumulate(np.where(restart, np.arange(len(agreed)), 0))
    return (times_ns - times_ns[start]) / 1e9


def trailing(values, times_ns, reset, minutes):
    """Median on (t - window, t] within a single contiguous recording."""
    series = pd.Series(values, index=pd.to_datetime(times_ns, unit="ns"))
    return (series.groupby(reset.cumsum(), sort=False).rolling(f"{minutes}min", min_periods=1)
            .median().to_numpy())


def decision_margin(forest, share, age, temperature, policy):
    """A value above 1 opens the gate. Inclusive boundaries also pass."""
    oil = np.divide(policy.share_limit, share, out=np.zeros_like(forest, dtype=float),
                    where=share > 0)
    oil[share == 0] = np.inf
    margin = np.maximum(forest / policy.priority, oil)
    if policy.persistence_seconds:
        duration = age / policy.persistence_seconds
        if policy.temperature_floor is not None:
            duration = np.where(temperature >= policy.temperature_floor, duration, 0.)
        margin = np.maximum(margin, duration)
    return np.where(margin >= 1, np.maximum(margin, np.nextafter(1., np.inf)), margin)


class Evidence:
    """Prepare one split in chronological order. Reuse rolling statistics across policies."""

    def __init__(self, times_ns, segments, forest, dae, errors, oil_index, oil_temperature):
        self.times = np.asarray(times_ns, dtype=np.int64)
        self.reset = boundaries(self.times, np.asarray(segments))
        self.forest = np.asarray(forest, dtype=float)
        dae = np.asarray(dae, dtype=float)
        temp = np.asarray(oil_temperature, dtype=float)
        errors = np.asarray(errors, dtype=float)
        if (errors.ndim != 2 or len(errors) != len(self.times) or (errors < 0).any()
                or not np.isfinite(errors).all() or any(x.shape != self.times.shape
                or not np.isfinite(x).all() for x in (self.forest, dae, temp))):
            raise ValueError("Invalid or misaligned model inputs")
        self.v1 = np.minimum(self.forest, dae / 1.02)
        self.agreed = self.v1 > 1
        self.age = agreement_age(self.times, self.agreed, self.reset)
        # Use the same precision as the saved training quantiles at inclusive ties.
        self.raw_temperature = np.round(temp, 6)
        self.temperature = trailing(self.raw_temperature, self.times, self.reset, 5)
        total = errors.sum(axis=1)
        self.share = np.divide(errors[:, oil_index], total,
                               out=np.full_like(total, np.nan), where=total > 0)
        self._medians = {}
        self._peaks = {}

    def temperature_stat(self, minutes):
        """Default to a five-minute median. Peaks cannot carry over from a previous alert."""
        if not minutes:
            return self.temperature
        if minutes not in self._peaks:
            ix = np.flatnonzero(self.agreed)
            result = np.full(len(self.times), np.nan)
            if len(ix):
                series = pd.Series(self.raw_temperature[ix], index=pd.to_datetime(self.times[ix], unit="ns"))
                runs = (self.age[ix] == 0).cumsum()
                result[ix] = (series.groupby(runs, sort=False).rolling(f"{minutes}min", min_periods=1)
                              .max().to_numpy())
            self._peaks[minutes] = result
        return self._peaks[minutes]

    def median_share(self, minutes):
        if minutes not in self._medians:
            self._medians[minutes] = trailing(self.share, self.times, self.reset, minutes)
        return self._medians[minutes]

    def score(self, policy):
        """Score > 1 requires V1 agreement and either the usual gate or the override."""
        margin = decision_margin(self.forest, self.median_share(policy.share_minutes),
                                 self.age, self.temperature_stat(policy.peak_minutes), policy)
        return np.minimum(self.v1, margin)
