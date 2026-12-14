"""An incremental, masked annual climatology with immutable issue snapshots."""

from dataclasses import dataclass
from datetime import date
from numbers import Integral

import numpy as np


_YEAR_DAYS = 365.2425
_EPOCH = date(2000, 1, 1).toordinal()


def _day(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer calendar ordinal")
    return int(value)


def _phase(day, bins):
    position = np.mod((day - _EPOCH) * (bins / _YEAR_DAYS), bins)
    left = np.floor(position).astype(np.intp)
    fraction = position - left
    return left, (left + 1) % bins, fraction


@dataclass(frozen=True)
class _Slot:
    mean: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class SeasonalPacket:
    """One issue-time climatology and anomaly snapshot, on the shared flat grid."""

    issue_day: int
    persistence: np.ndarray
    anomaly: np.ndarray | None
    confidence: np.ndarray | None
    slots: tuple[_Slot, ...]
    decay_days: float

    @property
    def active(self):
        return self.anomaly is not None

    def baseline(self, lead):
        """Return the standardized single-lead baseline array [pixel, pollutant]."""
        lead = _day(lead, "lead")
        if lead == 1 or not self.active:
            return self.persistence
        left, right, fraction = _phase(self.issue_day + lead, len(self.slots))
        near, far = self.slots[left], self.slots[right]
        target = (1 - fraction) * near.mean + fraction * far.mean
        target_confidence = (1 - fraction) * near.confidence + fraction * far.confidence
        confidence = np.minimum(self.confidence, target_confidence)
        release = min(1.0, (lead - 1) / 6.0)
        future = target + np.exp(-lead / self.decay_days) * self.anomaly
        return self.persistence + release * confidence * (future - self.persistence)


class SeasonalState:
    """Maintain per-pixel first moments in two adjacent annual slots per date.

    A slot's pixel mean shrinks toward the pollutant's concurrent spatial mean
    in that same slot. Low support gates the correction to persistence. Each
    observation updates one or two slots, and an issue snapshot shares the
    unchanged read-only arrays with earlier issues.
    """

    def __init__(
        self, domain, mean, std, *, bins=12, min_history_days=365,
        prior_strength=10.0, min_mass=6.0, decay_days=9.0,
    ):
        domain = np.asarray(domain)
        mean, std = np.asarray(mean, dtype=float), np.asarray(std, dtype=float)
        if domain.ndim != 2 or domain.dtype != np.bool_ or not domain.any():
            raise ValueError("domain must be a nonempty two-dimensional Boolean mask")
        if (
            mean.ndim != 1 or not mean.size or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError("use finite pollutant means and positive standard deviations")
        bins = _day(bins, "bins")
        min_history_days = _day(min_history_days, "min_history_days")
        if (
            bins < 2 or not np.isfinite([prior_strength, min_mass, decay_days]).all()
            or prior_strength < 0 or min_mass <= 0 or decay_days <= 0
        ):
            raise ValueError("use at least two slots, nonnegative shrinkage and positive mass and decay")

        self.domain = domain.copy()
        self.domain.setflags(write=False)
        self.mean, self.std = mean.copy(), std.copy()
        self.shape = (len(mean), *domain.shape)
        self.flat_shape = (domain.size, len(mean))
        self.bins = bins
        self.min_history_days = min_history_days
        self.prior_strength = float(prior_strength)
        self.min_mass = float(min_mass)
        self.decay_days = float(decay_days)
        self._sum = np.zeros((bins, *self.flat_shape), dtype=np.float64)
        self._mass = np.zeros_like(self._sum)
        self._last_valid = np.zeros(self.flat_shape, dtype=np.int32)
        zero = np.zeros(self.flat_shape, dtype=np.float32)
        zero.setflags(write=False)
        self._slots = [_Slot(zero, zero)] * bins
        self._first_observed = None
        self._last_day = None
        self._observed_days = 0

    @property
    def ready(self):
        return (
            self._first_observed is not None
            and self._last_day - self._first_observed + 1 >= self.min_history_days
            and self._observed_days >= (3 * self.min_history_days + 4) // 5
        )

    def _publish(self, index):
        sums, mass = self._sum[index], self._mass[index]
        total = mass.sum(axis=0)
        prior = np.divide(sums.sum(axis=0), total, out=np.zeros_like(total), where=total > 0)
        denominator = mass + self.prior_strength
        mean = np.divide(
            sums + self.prior_strength * prior,
            denominator,
            out=np.zeros_like(sums),
            where=denominator > 0,
        ).astype(np.float32)
        confidence = np.clip((mass - self.min_mass) / (2 * self.min_mass),
                             0.0, 1.0).astype(np.float32)
        mean.setflags(write=False)
        confidence.setflags(write=False)
        self._slots[index] = _Slot(mean, confidence)

    def push(self, valid_day, field, *, learn=True):
        """Commit a released field, optionally excluding it from learned moments."""
        day = _day(valid_day, "valid_day")
        if self._last_day is not None and day != self._last_day + 1:
            raise ValueError("supply each validity date once, with NaNs for gaps")
        field = np.asarray(field, dtype=float)
        if field.shape != self.shape:
            raise ValueError("field must have shape [pollutant, latitude, longitude]")
        flat = field.reshape(len(self.mean), -1).T
        observed = self.domain.reshape(-1, 1) & np.isfinite(flat)
        was_ready = self.ready
        updated = []
        if observed.any():
            if learn:
                with np.errstate(over="ignore", invalid="ignore"):
                    data = (np.where(observed, flat, self.mean) - self.mean) / self.std
                if not np.isfinite(data).all():
                    raise ValueError("seasonal input is outside the finite normalized range")
                if self._first_observed is None:
                    self._first_observed = day
                self._observed_days += 1
                left, right, fraction = _phase(day, self.bins)
                for index, weight in ((left, 1 - fraction), (right, fraction)):
                    if weight > 0:
                        self._sum[index] += weight * data
                        self._mass[index] += weight * observed
                        updated.append(index)
            # A held-out observation can be a causal input, but never updates
            # its phase site's mean, effective count, or regional prior.
            np.copyto(self._last_valid, day, where=observed)
        self._last_day = day
        if self.ready:
            for index in updated if was_ready else range(self.bins):
                self._publish(index)

    def packet(self, issue_day, lookback_packet):
        """Freeze all seasonal data required to settle this origin later."""
        issue_day = _day(issue_day, "issue_day")
        if self._last_day is not None and self._last_day > issue_day:
            raise ValueError("the seasonal state contains observations later than this issue")
        persistence = np.asarray(lookback_packet.baseline, dtype=np.float32)
        supported = np.asarray(lookback_packet.supported)
        if persistence.shape != self.flat_shape or supported.shape != self.flat_shape:
            raise ValueError("lookback packet has a different grid or pollutant layout")
        if supported.dtype != np.bool_:
            raise ValueError("lookback support must be Boolean")
        if persistence.flags.writeable:
            persistence = persistence.copy()
            persistence.setflags(write=False)
        if not self.ready:
            return SeasonalPacket(issue_day, persistence, None, None, (), self.decay_days)

        observed_at = np.where(supported, self._last_valid, 0)
        old_mean = np.zeros(self.flat_shape, dtype=np.float32)
        confidence = np.zeros_like(old_mean)
        # Missing-data ages normally occupy only a few dates. Computing one
        # phase per distinct date avoids keeping stacked slot arrays per issue.
        for day in np.unique(observed_at):
            if day:
                mask = observed_at == day
                left, right, fraction = _phase(day, self.bins)
                near, far = self._slots[left], self._slots[right]
                old_mean[mask] = (1 - fraction) * near.mean[mask] + fraction * far.mean[mask]
                confidence[mask] = (
                    (1 - fraction) * near.confidence[mask] + fraction * far.confidence[mask]
                )
        age = np.where(observed_at != 0, issue_day - observed_at, 0)
        anomaly = ((persistence - old_mean) * np.exp(-age / self.decay_days)).astype(np.float32)
        anomaly.setflags(write=False)
        confidence.setflags(write=False)
        return SeasonalPacket(
            issue_day, persistence, anomaly, confidence, tuple(self._slots), self.decay_days,
        )
