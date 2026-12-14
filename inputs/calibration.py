"""Discounted level and anomaly calibration for three fixed forecast experts."""

from itertools import product
from numbers import Integral

import numpy as np


def _simplex_faces():
    """Affine coordinates for the interior, edges and vertices of a triangle."""
    zero = np.zeros(2)
    empty = np.empty((2, 0))
    left = np.array([1.0, 0.0])
    right = np.array([0.0, 1.0])
    return (
        (zero, np.eye(2)),
        (zero, left[:, None]),
        (zero, right[:, None]),
        (left, (right - left)[:, None]),
        (zero, empty),
        (left, empty),
        (right, empty),
    )


def _product_faces():
    groups = [[] for _ in range(4)]
    for (level_offset, level_basis), (shape_offset, shape_basis) in product(_simplex_faces(), repeat=2):
        a, b = level_basis.shape[1], shape_basis.shape[1]
        if a + b == 4:
            continue
        basis = np.zeros((4, a + b))
        basis[:2, :a] = level_basis
        basis[2:, a:] = shape_basis
        groups[a + b].append((np.concatenate((level_offset, shape_offset)), basis))
    return tuple((np.stack([offset for offset, _ in group]), np.stack([basis for _, basis in group]))
                 for group in groups)


_FACES = _product_faces()


def _feasible(weights):
    """Each pair holds the two explicit weights; raw gets one minus their sum."""
    paired = weights.reshape(*weights.shape[:-1], 2, 2)
    return (paired >= -1e-10).all(axis=(-1, -2)) & (paired.sum(axis=-1) <= 1.0 + 1e-10).all(axis=-1)


def _weight_solution(gram, cross):
    """Solve the strictly convex four-dimensional quadratic on two simplexes."""
    unconstrained = np.linalg.solve(gram, cross)
    if _feasible(unconstrained):
        answer = unconstrained
    else:
        # The optimum is stationary on the affine span of its unique open face.
        # Enumerating those faces also handles vertices and degenerate active sets.
        all_candidates = []
        for offset, basis in _FACES:
            if basis.shape[-1]:
                transpose = basis.swapaxes(-1, -2)
                reduced_gram = transpose @ gram @ basis
                reduced_cross = (transpose @ (cross - offset @ gram)[..., None])
                free = np.linalg.solve(reduced_gram, reduced_cross)
                candidates = offset + (basis @ free).squeeze(-1)
            else:
                candidates = offset
            all_candidates.append(candidates[_feasible(candidates)])
        candidates = np.concatenate(all_candidates)
        objective = np.sum((candidates @ gram) * candidates, axis=1) - 2.0 * (candidates @ cross)
        answer = candidates[np.argmin(objective)]
    # Remove roundoff at a boundary before deploying convex combinations.
    pair = np.maximum(answer.reshape(2, 2), 0.0)
    return (pair / np.maximum(pair.sum(axis=1, keepdims=True), 1.0)).ravel()


class WarmCalibration:
    """Store warm-fit mixture moments and coefficients per lead and pollutant.

    Inputs are in normalized units, with experts ordered raw, persistence, seasonal.
    Issue means use the same full common support for all experts. The snapshot order
    is persistence level, seasonal level, persistence anomaly, seasonal anomaly, bias.
    """

    def __init__(self, horizon, channels, *, discount=0.98, level_ridge=0.05,
                 anomaly_ridge=0.20, bias_ridge=0.10):
        if not all(isinstance(n, Integral) and not isinstance(n, bool) and n > 0
                   for n in (horizon, channels)):
            raise ValueError("Horizon and channels must be positive integers")
        ridge = np.array([level_ridge, level_ridge, anomaly_ridge, anomaly_ridge, bias_ridge])
        if not (0.0 < discount <= 1.0) or not (np.isfinite(ridge).all() and (ridge > 0).all()):
            raise ValueError("Discount must be in (0, 1] and ridge factors positive and finite")
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.discount = float(discount)
        self._ridge = ridge
        self._penalty = np.diag(ridge)
        self._prior = np.zeros((horizon, channels, 5))
        self._prior[..., 0] = np.linspace(0.8, 0.15, horizon)[:, None]
        self._prior[..., 1] = 0.10
        self._gram = np.zeros((horizon, channels, 5, 5))
        self._cross = np.zeros((horizon, channels, 5))
        self._last_day = [None] * horizon
        self._weights = self._prior.copy()

    def coefficients(self):
        """Return an independent [H, C, 5] issue-time snapshot."""
        return self._weights.copy()
