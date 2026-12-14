"""Causal rolling moments and orthogonal land-masked dyadic grid features."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np


_LEVELS = (4, 16)
_YEAR = 365.2425


@dataclass(frozen=True)
class FeaturePacket:
    """Immutable-by-use issue-time arrays, with pixels in row-major order.

    `design` has shape [pixels, features], `baseline` has shape [pixels,
    pollutants] in standardized units, and `supported` has the latter shape.
    At unsupported cells the baseline is a finite placeholder, not a forecast.
    """

    day: int
    design: np.ndarray
    baseline: np.ndarray
    supported: np.ndarray


@dataclass(frozen=True)
class _Day:
    value: np.ndarray
    observed: np.ndarray
    block_sums: tuple[np.ndarray, ...]
    block_counts: tuple[np.ndarray, ...] = ()


def _block_sum(field, side):
    channels, rows, cols = field.shape
    pad_rows = (-rows) % side
    pad_cols = (-cols) % side
    if pad_rows or pad_cols:
        field = np.pad(field, ((0, 0), (0, pad_rows), (0, pad_cols)))
    return field.reshape(channels, (rows + pad_rows) // side, side,
                         (cols + pad_cols) // side, side).sum(axis=(2, 4))


def _dyadic_block_sums(field):
    fine = _block_sum(field, _LEVELS[0])
    return fine, _block_sum(fine, _LEVELS[1] // _LEVELS[0])


def _sum_axis(field, *, columns):
    result = np.zeros_like(field)
    if columns:
        for shift in (1, 2):
            result[..., shift:] += field[..., :-shift]
            result[..., :-shift] += field[..., shift:]
    else:
        for shift in (1, 2):
            result[..., shift:, :] += field[..., :-shift, :]
            result[..., :-shift, :] += field[..., shift:, :]
    return result


def _geographic_contrasts(domain):
    rows, cols = domain.shape
    north = np.broadcast_to(np.linspace(-1.0, 1.0, rows)[:, None], domain.shape)
    east = np.broadcast_to(np.linspace(-1.0, 1.0, cols)[None, :], domain.shape)
    contrasts = []
    for field in (north, east, north * east):
        values = field[domain]
        values -= values.mean()
        for earlier in contrasts:
            values -= np.mean(values * earlier) * earlier
        rms = np.sqrt(np.mean(values**2))
        contrasts.append(values / rms if rms > 1e-10 else np.zeros_like(values))
    grid = np.zeros((3, rows, cols))
    grid[:, domain] = contrasts
    return grid


class FeatureState:
    """Exact add/remove temporal states and fixed-basis spatial detail.

    Input fields are [pollutants, rows, columns] in physical units. A nonfinite
    value or a cell outside the static domain is not observed. The fixed warm
    scaler maps missing values to zero for linear spatial projections. Temporal
    averages instead divide by their actual valid-observation counts.

    The 72-column design for six pollutants uses persistence, temporal
    differences, multiscale and directional contrasts, two annual harmonics,
    geographic terms, a three-day trend and a peak term.
    """

    def __init__(self, domain, mean, std, lookback=45):
        mask = np.asarray(domain)
        mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)
        if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
            raise ValueError("domain must be a nonempty two-dimensional Boolean mask")
        if (mean.ndim != 1 or not mean.size or std.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(std).all()
                or (std <= 0).any()):
            raise ValueError("mean and std must be finite pollutant vectors with positive std")
        if isinstance(lookback, bool) or not isinstance(lookback, Integral) or lookback < 1:
            raise ValueError("lookback must be a positive integer")

        self.domain = mask.copy()
        self.domain.setflags(write=False)
        self.lookback = int(lookback)
        self.short = min(7, self.lookback)
        self.channels = mean.size
        self._common_dimension = 3 + 6 * self.channels
        self.dimension = self._common_dimension + 3 + 5 * self.channels
        self.feature_penalty = np.ones(self.dimension)
        self._mean = mean[:, None, None].copy()
        self._std = std[:, None, None].copy()
        self._shape = (self.channels, *self.domain.shape)
        self._history = deque(maxlen=self.lookback)
        self._short_sum = np.zeros(self._shape, dtype=np.float64)
        self._long_sum = np.zeros_like(self._short_sum)
        self._short_count = np.zeros(self._shape, dtype=np.int64)
        self._long_count = np.zeros_like(self._short_count)
        self._last = np.zeros_like(self._short_sum)
        self._last_i = np.full(self._shape, -1, dtype=np.int64)
        self._newest = -1

        land = self.domain[None].astype(np.float64)
        block_counts = _dyadic_block_sums(land)
        self._block_scales = tuple(1.0 / np.maximum(count, 1.0) for count in block_counts)
        self._short_blocks = tuple(np.zeros((self.channels, *count.shape[-2:]))
                                   for count in block_counts)
        self._geo = _geographic_contrasts(self.domain)
        self._recent = min(3, self.short)
        self._recent_sum = np.zeros_like(self._short_sum)
        self._recent_count = np.zeros_like(self._short_count)
        self._short_block_counts = tuple(np.zeros_like(block, dtype=np.int64)
                                         for block in self._short_blocks)
        begin = self._common_dimension
        self.feature_penalty[begin:begin + 3] = 5.0
        begin += 3
        self.feature_penalty[begin:begin + 3 * self.channels] = 8.0
        begin += 3 * self.channels
        self.feature_penalty[begin:begin + self.channels] = 2.0
        self.feature_penalty[begin + self.channels:] = 6.0
        self.feature_penalty.setflags(write=False)
        horizontal = _sum_axis(land, columns=True)
        vertical = _sum_axis(land, columns=False)
        self._direction_valid = (horizontal > 0) & (vertical > 0) & self.domain
        self._horizontal_scale = 1.0 / np.maximum(horizontal, 1.0)
        self._vertical_scale = 1.0 / np.maximum(vertical, 1.0)

    @property
    def ready(self):
        """Whether a complete run of calendar days has populated the state."""
        return len(self._history) == self.lookback

    def push(self, field):
        """Add the next calendar day. An all-NaN field advances the clock."""
        values = np.asarray(field, dtype=np.float64)
        if values.shape != self._shape:
            raise ValueError(f"expected one daily field of shape {self._shape}")
        observed = np.isfinite(values) & self.domain
        with np.errstate(over="ignore", invalid="ignore"):
            value = (np.where(observed, values, self._mean) - self._mean) / self._std
        if not np.isfinite(value).all():
            raise ValueError("daily field contains values outside the finite normalized range")
        blocks = _dyadic_block_sums(value)
        counts = _dyadic_block_sums(observed)

        if len(self._history) == self.lookback:
            expired = self._history[0]
            self._long_sum -= expired.value
            self._long_count -= expired.observed
        if len(self._history) >= self.short:
            expired = self._history[-self.short]
            self._short_sum -= expired.value
            self._short_count -= expired.observed
            for block, old in zip(self._short_blocks, expired.block_sums):
                block -= old
            for count, old in zip(self._short_block_counts, expired.block_counts):
                count -= old
        if len(self._history) >= self._recent:
            expired = self._history[-self._recent]
            self._recent_sum -= expired.value
            self._recent_count -= expired.observed

        self._history.append(_Day(value, observed, blocks, counts))
        self._short_sum += value
        self._long_sum += value
        self._short_count += observed
        self._long_count += observed
        for block, new in zip(self._short_blocks, blocks):
            block += new
        self._recent_sum += value
        self._recent_count += observed
        for count, new in zip(self._short_block_counts, counts):
            count += new

        self._newest += 1
        np.copyto(self._last, value, where=observed)
        np.copyto(self._last_i, self._newest, where=observed)

    def temporal_means(self):
        """Return short and long valid-only normalized means [C,Y,X]."""
        short = np.divide(self._short_sum, np.maximum(self._short_count, 1))
        long = np.divide(self._long_sum, np.maximum(self._long_count, 1))
        short[self._short_count == 0] = 0.0
        long[self._long_count == 0] = 0.0
        return short, long

    def _expand_blocks(self, blocks, side):
        rows, cols = self.domain.shape
        field = np.repeat(np.repeat(blocks, side, axis=1), side, axis=2)
        return field[:, :rows, :cols]

    def _infilled_recent(self, long):
        coarse_means, coarse_valid = [], []
        for side, values, counts in zip(_LEVELS, self._short_blocks, self._short_block_counts):
            coarse_means.append(self._expand_blocks(values / np.maximum(counts, 1), side))
            coarse_valid.append(self._expand_blocks(counts > 0, side))
        prior = np.where(coarse_valid[0], coarse_means[0],
                         np.where(coarse_valid[1], coarse_means[1], long))
        shrink = np.clip(min(len(self._history), self.short) - self._short_count,
                         0, 2)
        return ((self._short_sum + shrink * prior)
                / np.maximum(self._short_count + shrink, 1)) * self.domain

    def _projection_bands(self, level1, blocks):
        projections = []
        for side, block, scale in zip(_LEVELS, blocks, self._block_scales):
            coarse = block * scale
            projections.append(self._expand_blocks(coarse, side) * self.domain)
        level4, level16 = projections
        return level1 - level4, level4 - level16, level16

    def packet(self, day):
        """Produce one immutable, origin-specific model design and baseline."""
        if not self.ready:
            raise ValueError("push the complete lookback before issuing a forecast")
        if isinstance(day, bool) or not isinstance(day, Integral):
            raise ValueError("day must be an integer calendar-day ordinal")

        rows, cols = self.domain.shape
        supported = (self._last_i > self._newest - self.lookback) & self.domain
        persistence = np.where(supported, self._last, 0.0)
        short, long = self.temporal_means()
        recent = self._infilled_recent(long)
        fine, middle, _ = self._projection_bands(recent, _dyadic_block_sums(recent))
        short = np.where(self._short_count > 0, short, recent)
        channels = [persistence, short - persistence, long - short, fine, middle]
        horizontal = _sum_axis(recent, columns=True) * self._horizontal_scale
        vertical = _sum_axis(recent, columns=False) * self._vertical_scale
        channels.append(np.where(self._direction_valid, horizontal - vertical, 0.0))

        phase = 2.0 * np.pi * (day % _YEAR) / _YEAR
        design = np.empty((rows, cols, self.dimension), dtype=np.float32)
        design[..., 0] = self.domain
        with np.errstate(over="ignore", invalid="ignore"):
            for index, values in enumerate(channels):
                first = 1 + index * self.channels
                design[..., first:first + self.channels] = np.moveaxis(values, 0, -1)
            design[..., self._common_dimension - 2] = np.sin(phase) * self.domain
            design[..., self._common_dimension - 1] = np.cos(phase) * self.domain
            self._write_extended_design(design, persistence, short, long)
            baseline = np.ascontiguousarray(persistence.reshape(self.channels, -1).T,
                                            dtype=np.float32)
        if not np.isfinite(design).all() or not np.isfinite(baseline).all():
            raise ValueError("issue-time field is outside the finite design storage range")
        design = design.reshape(-1, self.dimension)
        supported = np.ascontiguousarray(supported.reshape(self.channels, -1).T)
        for array in (design, baseline, supported):
            array.setflags(write=False)
        return FeaturePacket(int(day), design, baseline, supported)

    def _write_extended_design(self, design, persistence, short, long):
        column = self._common_dimension
        design[..., column:column + 3] = np.moveaxis(self._geo, 0, -1)
        column += 3
        persistence_yxc = np.moveaxis(persistence, 0, -1)
        for contrast in self._geo:
            design[..., column:column + self.channels] = persistence_yxc * contrast[..., None]
            column += self.channels
        recent = np.where(self._recent_count > 0,
                          self._recent_sum / np.maximum(self._recent_count, 1), short)
        trend = (recent - short) * (self._recent_count / self._recent)
        design[..., column:column + self.channels] = np.moveaxis(trend, 0, -1)
        column += self.channels
        peak = np.maximum(recent - np.maximum(1.0, long + .75), 0.0)
        peak *= self._recent_count / self._recent
        design[..., column:] = np.moveaxis(peak, 0, -1)
