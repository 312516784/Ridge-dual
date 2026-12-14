"""Chronological warm fitting of the frozen 30-lead predictor."""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from calibration import WarmCalibration
from estimator import WarmRegression
from features import FeaturePacket, FeatureState
from seasonal import SeasonalPacket, SeasonalState


@dataclass(frozen=True)
class _Issue:
    packet: FeaturePacket
    coefficients: np.ndarray
    grams: tuple
    support_counts: np.ndarray
    seasonal: SeasonalPacket


class WarmStream(ABC):
    """Process the current target before caching a new design for future targets."""

    def __init__(self, domain, mean, std):
        self.domain = np.array(domain, copy=True)
        self.mean = np.array(mean, dtype=np.float64, copy=True)
        self.std = np.array(std, dtype=np.float64, copy=True)
        self.state = FeatureState(self.domain, self.mean, self.std, lookback=45)
        self.domain.setflags(write=False)
        self.mean.setflags(write=False)
        self.std.setflags(write=False)
        self.horizon = 30
        self.seasonal = SeasonalState(self.domain, self.mean, self.std)
        self.calibrator = WarmCalibration(self.horizon, len(self.mean))
        self.heads = tuple(
            WarmRegression(self.state.dimension, self.state.feature_penalty)
            for _ in self.mean
        )
        self._pending = deque()
        self._last_day = None
        self._first_issue = None

    @abstractmethod
    def _new_issue(self, day):
        """Take an immutable snapshot of the direct and seasonal predictors."""

    @abstractmethod
    def _settle(self, target_day, flat):
        """Accumulate the warm-fit statistics for all newly observed leads."""

    def step(self, day, field):
        if not isinstance(day, Integral) or isinstance(day, bool) or day < 1:
            raise ValueError("day must be a positive integer calendar ordinal")
        if self._last_day is not None and day != self._last_day + 1:
            raise ValueError("supply each consecutive day, with NaNs for missing days")
        field = np.asarray(field, dtype=np.float64)
        if field.shape != (len(self.mean), *self.domain.shape):
            raise ValueError("field must have shape [pollutant, latitude, longitude]")
        day = int(day)
        self._settle(day, field.reshape(len(self.mean), -1).T)
        for head in self.heads:
            head.finish(day)
        if self._first_issue is not None:
            elapsed = day - self._first_issue
            if elapsed > 0 and elapsed % 90 == 0:
                for head in self.heads:
                    head.seal(.01)
        self.state.push(field)
        self.seasonal.push(day, field, learn=True)
        self._last_day = day
        if self.state.ready:
            self._pending.append(self._new_issue(day))
            if self._first_issue is None:
                self._first_issue = day
