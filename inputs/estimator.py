"""Direct multiscale regression used for the offline warm fit."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _block_solve(diagonal, upper, rhs):
    """Solve the block SPD system of the warm regression."""
    count, dimension, _ = diagonal.shape
    transformed_rhs = np.empty_like(rhs)
    transformed_upper = np.empty_like(upper)
    pivot = diagonal[0]
    pivot_rhs = rhs[0]
    for index in range(count):
        if index < count - 1:
            solved = np.linalg.solve(
                pivot, np.column_stack((upper[index], pivot_rhs))
            )
            transformed_rhs[index] = solved[:, dimension]
            transformed_upper[index] = solved[:, :dimension]
            edge = upper[index].T
            pivot = diagonal[index + 1] - edge @ transformed_upper[index]
            pivot = 0.5 * (pivot + pivot.T)
            pivot_rhs = rhs[index + 1] - edge @ transformed_rhs[index]
        else:
            transformed_rhs[index] = np.linalg.solve(pivot, pivot_rhs)
    result = transformed_rhs.copy()
    for index in range(count - 2, -1, -1):
        result[index] -= transformed_upper[index] @ result[index + 1]
    return result


@dataclass
class _Moments:
    diagonal: np.ndarray
    upper: np.ndarray
    cross: np.ndarray
    square: float = 0.0

    @classmethod
    def zeros(cls, count, dimension):
        return cls(
            np.zeros((count, dimension, dimension)),
            np.zeros((count - 1, dimension, dimension)),
            np.zeros((count, dimension)),
        )

    def add(self, other, factor=1.0):
        self.diagonal += factor * other.diagonal
        self.upper += factor * other.upper
        self.cross += factor * other.cross
        self.square += factor * other.square

    def scale(self, factor):
        self.diagonal *= factor
        self.upper *= factor
        self.cross *= factor
        self.square *= factor

    def add_local(self, row, active, gram, cross, square):
        dimension = self.cross.shape[1]
        gram = np.asarray(gram, dtype=float)
        cross = np.asarray(cross, dtype=float)
        square = float(square)
        if gram.shape != (dimension, dimension) or cross.shape != (dimension,):
            raise ValueError("Invalid local Gram or cross shape")
        if (
            not np.all(np.isfinite(gram))
            or not np.all(np.isfinite(cross))
            or not np.isfinite(square)
            or square < 0
        ):
            raise ValueError("Moments must be finite, with nonnegative square")
        gram = 0.5 * (gram + gram.T)
        for index in active:
            self.diagonal[index] += (row[index] ** 2) * gram
            self.cross[index] += row[index] * cross
        if len(active) == 2:
            left, right = active
            self.upper[left] += (row[left] * row[right]) * gram
        self.square += square

    def gram_product(self, weights):
        result = np.einsum("kij,kj->ki", self.diagonal, weights)
        result[:-1] += np.einsum("kij,kj->ki", self.upper, weights[1:])
        result[1:] += np.einsum("kji,kj->ki", self.upper, weights[:-1])
        return result


@dataclass(frozen=True)
class _Anchor:
    moments: _Moments
    center: np.ndarray
    linear: np.ndarray
    epsilon: float

    @classmethod
    def from_moments(cls, moments, center, epsilon):
        center = center.copy()
        return cls(
            moments,
            center,
            moments.gram_product(center) - moments.cross,
            epsilon,
        )

    def step_limit(self, weights, direction):
        shift = weights - self.center
        gram_direction = self.moments.gram_product(direction)
        gram_shift = self.moments.gram_product(shift)
        quadratic = max(0.0, float(np.sum(direction * gram_direction)))
        linear = float(2 * np.sum(direction * (gram_shift + self.linear)))
        value = float(np.sum(shift * (gram_shift + 2 * self.linear)))
        constant = value - self.epsilon
        roundoff = 64 * np.finfo(float).eps * max(
            1.0,
            self.epsilon,
            float(np.sum(np.abs(shift * (gram_shift + 2 * self.linear)))),
        )
        if constant > roundoff:
            raise ArithmeticError("Current coefficients violate an archived risk bound")
        constant = min(0.0, constant)

        if quadratic + linear + constant <= 0:
            return 1.0
        if quadratic == 0:
            return max(0.0, min(1.0, -constant / linear))

        # Normalize the coefficients before forming the discriminant and select
        # the root formula that avoids subtractive cancellation.
        scale = max(quadratic, abs(linear), abs(constant))
        a, b, c = quadratic / scale, linear / scale, constant / scale
        discriminant = np.sqrt(b * b - 4 * a * c)
        if b >= 0:
            denominator = b + discriminant
            root = -2 * c / denominator if denominator > 0 else 0.0
        else:
            root = (-b + discriminant) / (2 * a)
        return max(0.0, min(1.0, float(root)))


def _feasible_fraction(anchors, origin, direction):
    return min((anchor.step_limit(origin, direction) for anchor in anchors), default=1.0)


class WarmRegression:
    """One pollutant's direct fit over lead knots at days 1, 7, 14, 21 and 30.

    Add each lead's contribution normalized by the total valid weight of the
    day. Finish each day, including those with no eligible labels.
    """

    def __init__(self, dimension, feature_penalty):
        horizon = 30
        anchor_capacity = 4
        discount, ridge, smooth = .98, .01, .005
        dimension = _integer(dimension, "dimension")
        horizon = _integer(horizon, "horizon")
        anchor_capacity = _integer(anchor_capacity, "anchor_capacity")
        if dimension < 1 or horizon < 1 or anchor_capacity < 0:
            raise ValueError("Use positive dimension and horizon, and nonnegative capacity")
        if not 0 < discount <= 1:
            raise ValueError("discount must be in (0, 1]")
        if not np.isfinite(ridge) or ridge <= 0 or not np.isfinite(smooth) or smooth < 0:
            raise ValueError("ridge must be positive and smooth must be nonnegative")
        knots = (1, 7, 14, 21, 30)
        self.knots = tuple(_integer(knot, "knot") for knot in knots)
        if (
            not self.knots
            or self.knots[0] != 1
            or self.knots[-1] != horizon
            or any(left >= right for left, right in zip(self.knots, self.knots[1:]))
        ):
            raise ValueError("knots must increase strictly from 1 to horizon")

        self.dimension = dimension
        self.horizon = horizon
        self.discount = float(discount)
        count = len(self.knots)
        unit = np.eye(dimension)
        penalty = np.asarray(feature_penalty, dtype=float)
        if penalty.shape != (dimension,) or not np.isfinite(penalty).all() or (penalty <= 0).any():
            raise ValueError("feature_penalty must be a vector of positive finite values")
        regularizer = np.diag(float(ridge) * penalty)
        self._ridge_diagonal = np.broadcast_to(regularizer, (count, dimension, dimension)).copy()
        self._ridge_upper = np.zeros((count - 1, dimension, dimension))
        for index, gap in enumerate(np.diff(self.knots)):
            penalty = (float(smooth) / gap) * unit
            self._ridge_diagonal[index] += penalty
            self._ridge_diagonal[index + 1] += penalty
            self._ridge_upper[index] -= penalty

        knot_indicators = np.eye(count)
        leads = np.arange(1, horizon + 1)
        self.basis = np.stack(
            [np.interp(leads, self.knots, indicator) for indicator in knot_indicators],
            axis=1,
        )
        self.basis.setflags(write=False)
        self._active = [tuple(np.flatnonzero(row)) for row in self.basis]
        self._weights = np.zeros((count, dimension))
        self._weighted = _Moments.zeros(count, dimension)
        self._today = _Moments.zeros(count, dimension)
        self._stage = _Moments.zeros(count, dimension)
        self._anchors = deque(maxlen=anchor_capacity)
        self._has_feedback = False
        self._stage_days = 0
        self.update_days = 0
        self.last_day = None

    def effective(self):
        """Return the effective [lead, feature] coefficient matrix."""
        return self.basis @ self._weights

    def add(self, lead, gram, cross, square):
        """Accumulate one already day-normalized local sufficient statistic."""
        lead = _integer(lead, "lead")
        if not 1 <= lead <= self.horizon:
            raise ValueError("lead is outside the configured horizon")
        self._today.add_local(
            self.basis[lead - 1], self._active[lead - 1], gram, cross, square
        )
        self._has_feedback = True

    def finish(self, day):
        """Close the date and return the original line feasibility fraction."""
        day = _integer(day, "day")
        if self.last_day is not None and day <= self.last_day:
            raise ValueError("Target days must increase strictly")
        elapsed = 1 if self.last_day is None else day - self.last_day
        self._weighted.scale(self.discount ** elapsed)
        self.last_day = day
        if not self._has_feedback:
            return 0.0

        self._weighted.add(self._today)
        diagonal = self._weighted.diagonal + self._ridge_diagonal
        upper = self._weighted.upper + self._ridge_upper
        proposal = _block_solve(diagonal, upper, self._weighted.cross)
        direction = proposal - self._weights
        alpha = _feasible_fraction(self._anchors, self._weights, direction)
        self._weights = proposal if alpha == 1.0 else self._weights + alpha * direction
        self._stage.add(self._today)
        self._stage_days += 1
        self.update_days += 1
        self._today = _Moments.zeros(len(self.knots), self.dimension)
        self._has_feedback = False
        return alpha

    def seal(self, epsilon=.01):
        """Archive the mean target-day empirical risk since the last seal."""
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if self._has_feedback:
            raise ValueError("Finish the day before sealing its stage")
        if not self._anchors.maxlen or not self._stage_days:
            return False

        self._stage.scale(1 / self._stage_days)
        self._anchors.append(_Anchor.from_moments(self._stage, self._weights, float(epsilon)))
        self._stage = _Moments.zeros(len(self.knots), self.dimension)
        self._stage_days = 0
        return True
