"""Daily residual regression with archived empirical MSE constraints.

Create one head per region and target. Supply frozen, issue-time feature fields
and residuals (observation minus frozen base forecast) in fixed target units.
Calendar days are consecutive integers; a missing day still advances the clock.
All memory apart from the caller's pending-forecast queue is bounded in size.
Requires NumPy. Run this module directly for deterministic synthetic checks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


@dataclass
class Moments:
    gram: np.ndarray
    cross: np.ndarray
    square: float = 0.0

    @classmethod
    def zeros(cls, dimension):
        return cls(np.zeros((dimension, dimension)), np.zeros(dimension))

    def add(self, other, scale):
        self.gram += scale * other.gram
        self.cross += scale * other.cross
        self.square += scale * other.square

    def mse(self, coefficients):
        return float(coefficients @ self.gram @ coefficients
                     - 2.0 * self.cross @ coefficients + self.square)


@dataclass
class LeadMoments(Moments):
    """Unnormalised fixed-feature moments for one pollutant, origin and lead."""

    mass: float = 0.0

    @classmethod
    def from_rows(cls, features, residual, weights=None):
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(residual, dtype=np.float64)
        if x.ndim < 1 or y.shape != x.shape[:-1]:
            raise ValueError("Expect feature shape (..., p) and matching residual")
        flat = x.reshape(-1, x.shape[-1])
        value = y.ravel()
        if weights is not None:
            weights = np.asarray(weights)
            if weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("Invalid observation weights")
            weights = weights.ravel()
            valid = weights > 0
            if not valid.all():
                flat, value, weights = flat[valid], value[valid], weights[valid]
            if weights.dtype == np.bool_:
                weights = None
        if not np.isfinite(flat).all() or not np.isfinite(value).all():
            raise ValueError("Mask nonfinite observations with zero weights")
        if weights is None:
            gram, cross, square, mass = flat.T @ flat, flat.T @ value, value @ value, value.size
        else:
            weighted_value = weights * value
            gram = flat.T @ (weights[:, None] * flat)
            cross, square, mass = flat.T @ weighted_value, value @ weighted_value, weights.sum()
        return cls(gram, cross, float(square), float(mass))


@dataclass
class Anchor:
    name: str
    moments: Moments
    limit: float

    def step_limit(self, weights, direction):
        """Largest fraction in [0,1] satisfying this anchor along the segment."""
        g = self.moments.gram
        centered = g @ weights - self.moments.cross
        a = max(0.0, float(direction @ g @ direction))
        b = float(2.0 * direction @ centered)
        c = self.moments.mse(weights) - self.limit
        tol = 128 * np.finfo(float).eps * max(
            1.0, abs(self.limit), abs(self.moments.square),
            abs(float(weights @ g @ weights)), abs(float(self.moments.cross @ weights)))
        if c > tol:
            raise ArithmeticError(f"Deployed weights violate anchor {self.name!r}")
        c = min(0.0, c)
        if a + b + c <= 0:
            return 1.0
        if a == 0:
            return float(np.clip(-c / b, 0.0, 1.0))
        disc = np.sqrt(b * b - 4.0 * a * c)
        if b >= 0:
            root = -2.0 * c / (b + disc) if b + disc > 0 else 0.0
        else:
            root = (-b + disc) / (2.0 * a)
        return float(np.clip(root, 0.0, 1.0))


class IncrementalHead:
    """Fit one linear correction. Each nonempty target day has total weight one.

    Lead h occupies its own contiguous block of coefficients. Every released
    row contributes to that block alone, with one total mass for the day.
    """

    def __init__(self, n_features, *, horizon=30,
                 discount=0.98, ridge=1., max_anchors=4, label_lag=0):
        self.n_features = _integer(n_features, "n_features")
        self.horizon = _integer(horizon, "horizon")
        self.label_lag = _integer(label_lag, "label_lag")
        max_anchors = _integer(max_anchors, "max_anchors")
        if self.n_features <= 0 or self.label_lag < 0 or max_anchors < 0:
            raise ValueError("Invalid feature dimension, lag, or anchor capacity")
        if self.horizon < 1:
            raise ValueError("The forecast horizon must be positive")
        if not (0 < discount <= 1) or not (np.isfinite(ridge) and ridge > 0):
            raise ValueError("Require 0 < discount <= 1 and finite ridge > 0")
        self.discount = float(discount)
        self.ridge = float(ridge)
        self.dimension = self.horizon * self.n_features
        self._weights = np.zeros(self.dimension)
        self._gram = np.zeros((self.dimension, self.dimension))
        self._cross = np.zeros(self.dimension)
        self._anchors = deque(maxlen=max_anchors)
        self._block = Moments.zeros(self.dimension)
        self._block_days = 0
        self._last_day = None
        self._day = None
        self._today = None
        self._mass = 0.0

    @property
    def weights(self):
        return self._weights.copy()

    def _lead_block(self, lead):
        lead = _integer(lead, "lead")
        if not 1 <= lead <= self.horizon:
            raise ValueError("Lead outside the forecast horizon")
        return slice((lead - 1) * self.n_features, lead * self.n_features)

    def predict(self, lead, features):
        """Return a residual field with shape features.shape[:-1]."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim < 1 or x.shape[-1] != self.n_features:
            raise ValueError("Wrong feature dimension")
        return x @ self._weights[self._lead_block(lead)]

    def begin_day(self, day):
        day = _integer(day, "day")
        if self._day is not None or (self._last_day is not None and day <= self._last_day):
            raise ValueError("Finish the current day and advance time strictly")
        self._day = day
        self._today = Moments.zeros(self.dimension)
        self._mass = 0.0

    def observe(self, origin, lead, features, residual, weights=None):
        """Add a disjoint valid pixel chunk at its exact simulated release date.

        For grid features (..., p), residual and weights have shape (...).
        Use weight zero to exclude invalid observations; positive-weight rows
        must have finite features and targets. Each valid row must be sent once.
        """
        self.observe_moments(origin, lead, LeadMoments.from_rows(features, residual, weights))

    def observe_moments(self, origin, lead, local):
        """Consume a verified row summary on the configured feedback clock."""
        origin = _integer(origin, "origin")
        block = self._lead_block(lead)
        if self._day is None or origin + lead + self.label_lag != self._day:
            raise ValueError("Observation does not mature on the active day")
        if local.cross.shape != (self.n_features,) or local.gram.shape != (self.n_features, self.n_features):
            raise ValueError("Incompatible sufficient-statistic dimension")
        if not (np.isfinite(local.mass) and local.mass >= 0 and np.isfinite(local.square)
                and local.square >= 0 and np.isfinite(local.cross).all()
                and np.isfinite(local.gram).all()):
            raise ValueError("Invalid sufficient statistics")
        if local.mass == 0:
            return
        self._today.cross[block] += local.cross
        self._today.gram[block, block] += local.gram
        self._today.square += local.square
        self._mass += local.mass

    @property
    def has_feedback(self):
        return self._day is not None and self._mass > 0

    def finish_day(self):
        """Fit once using all released chunks. Return accepted candidate fraction."""
        if self._day is None:
            raise ValueError("No active day")
        elapsed = 1 if self._last_day is None else self._day - self._last_day
        decay = self.discount**elapsed
        gram, cross = decay * self._gram, decay * self._cross
        alpha = 0.0
        if self._mass > 0:
            gram += self._today.gram / self._mass
            cross += self._today.cross / self._mass
            system = gram.copy()
            system.flat[::self.dimension + 1] += self.ridge
            proposal = np.linalg.solve(system, cross)
            direction = proposal - self._weights
            alpha = min((a.step_limit(self._weights, direction) for a in self._anchors),
                        default=1.0)
            self._weights += alpha * direction
            self._block.add(self._today, 1.0 / self._mass)
            self._block_days += 1
        self._gram, self._cross = gram, cross
        self._last_day, self._day = self._day, None
        self._today = None
        return alpha

    def seal_anchor(self, name, epsilon):
        """Protect the days since the last seal; evict the oldest when full.

        epsilon is an absolute increase in squared residual units. The ceiling
        stays fixed at the loss measured at insertion plus epsilon. Call at
        predefined historical boundaries after finish_day, never on probe data.
        """
        if self._day is not None or self._block_days == 0:
            raise ValueError("Require finished nonempty days in this block")
        if not self._anchors.maxlen or any(a.name == name for a in self._anchors):
            raise ValueError("Set positive anchor capacity and use a unique name")
        if not (np.isfinite(epsilon) and epsilon >= 0):
            raise ValueError("epsilon must be finite and nonnegative")
        moments = Moments.zeros(self.dimension)
        moments.add(self._block, 1.0 / self._block_days)
        self._anchors.append(Anchor(name, moments, moments.mse(self._weights) + epsilon))
        self._block = Moments.zeros(self.dimension)
        self._block_days = 0

    def anchor_risks(self):
        """Return each retained anchor's (current empirical MSE, fixed ceiling)."""
        return {a.name: (a.moments.mse(self._weights), a.limit) for a in self._anchors}


def _self_test():
    rng = np.random.default_rng(2026)
    head = IncrementalHead(3, horizon=4, ridge=0.1, label_lag=1)
    head.begin_day(10)
    design, target, masses = [], [], []
    for lead in (1, 2, 4):
        x, y, w = rng.normal(size=(7, 3)), rng.normal(size=7), rng.uniform(size=7)
        # A dense, one-hot lead design is an independent reference for
        # the sliced accumulation. Lead 3 is deliberately unobserved.
        design.append(np.kron(np.eye(4)[lead-1], x))
        target.extend(y)
        masses.extend(w)
        for part in (slice(0, 2), slice(2, None)):
            head.observe(9-lead, lead, x[part], y[part], w[part])
    try:
        head.observe(9, 1, np.ones(3), 1.0)
        raise AssertionError("Accepted an unreleased target")
    except ValueError:
        pass
    for invalid in (0, 5, 1.5, True):
        try:
            head.predict(invalid, np.eye(3))
            raise AssertionError("Accepted a lead outside the integer horizon")
        except ValueError:
            pass
    x, y, w = np.vstack(design), np.asarray(target), np.asarray(masses)
    w /= w.sum()
    gram, cross = x.T @ (w[:, None]*x), x.T @ (w*y)
    direct = np.linalg.solve(gram + 0.1*np.eye(12), cross)
    assert head.finish_day() == 1.0
    np.testing.assert_allclose(head._gram, gram, atol=1e-12)
    np.testing.assert_allclose(head._cross, cross, atol=1e-12)
    np.testing.assert_allclose(head.weights, direct, atol=1e-12)
    np.testing.assert_array_equal(head.predict(3, np.eye(3)), np.zeros(3))
    head.seal_anchor("past", 0.003)
    risk, limit = head.anchor_risks()["past"]
    np.testing.assert_allclose(risk, w @ ((y-x@direct)**2), atol=1e-12)
    assert limit == risk + 0.003
    try:
        head.finish_day()
        raise AssertionError("Duplicate finish accepted")
    except ValueError:
        pass
    head.begin_day(15)
    head.observe(13, 1, np.eye(3), np.full(3, -10.0))
    alpha = head.finish_day()
    assert 0 < alpha < 1
    risk, limit = head.anchor_risks()["past"]
    np.testing.assert_allclose(risk, limit, atol=1e-10)
    np.testing.assert_allclose(risk, w @ ((y-x@head.weights)**2), atol=1e-12)
    for lead in range(1, 5):
        dense = np.kron(np.eye(4)[lead-1], np.eye(3))
        np.testing.assert_allclose(head.predict(lead, np.eye(3)), dense @ head.weights)
    np.testing.assert_array_equal(head.predict(3, np.eye(3)), np.zeros(3))
    fixed = Anchor("zero", Moments(np.eye(2), np.zeros(2), 0), 0)
    assert fixed.step_limit(np.zeros(2), np.ones(2)) == 0
    flat = Anchor("flat", Moments(np.diag([1., 0.]), np.zeros(2), 0), 0)
    assert flat.step_limit(np.zeros(2), np.array([0., 2.])) == 1
    print("Passed: maturity, pooling, weighted ridge, exact archived risk, "
          "active and flat constraints, independent lead blocks and clock checks.")


if __name__ == "__main__":
    _self_test()
