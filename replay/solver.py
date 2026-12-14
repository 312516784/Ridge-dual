"""Independent lead blocks for the B, C and D residual fits."""
import numpy as np
from scipy.optimize import minimize
from asc_incremental import IncrementalHead

def diagonal_blocks(matrix, width):
    count = matrix.shape[0] // width
    lead = np.arange(count)
    return matrix.reshape(count, width, count, width)[lead, :, lead, :]


def dual_refine(system, cross, safe, anchors, width):
    """Find a second feasible proposal by optimizing over nonnegative anchor prices."""
    gram = diagonal_blocks(system, width)
    anchor_grams = np.stack([diagonal_blocks(a.moments.gram, width) for a in anchors])
    anchor_cross = np.stack([a.moments.cross for a in anchors])
    constants = np.array([a.moments.square - a.limit for a in anchors])

    def primal(measures):
        matrix = gram + np.einsum("i,ijkm->jkm", measures, anchor_grams)
        linear = cross + measures @ anchor_cross
        return np.linalg.solve(matrix, linear.reshape(-1, width, 1)).reshape(-1)

    def energy(weight):
        return float(.5 * weight @ (system @ weight) - cross @ weight)

    def dual(measures):
        weight = primal(measures)
        rows = weight.reshape(-1, width)
        difference = np.einsum("jk,ijkm,jm->i", rows, anchor_grams, rows) - 2 * (anchor_cross @ weight) + constants
        return -(energy(weight) + .5 * measures @ difference), -.5 * difference

    try:
        solved = minimize(dual, np.zeros(len(anchors)), jac=True, method="L-BFGS-B",
                          bounds=[(0., None)] * len(anchors),
                          options={"maxiter": 20, "ftol": 1e-13, "gtol": 1e-11})
        if not np.isfinite(solved.x).all():
            return safe
        proposal = primal(solved.x)
        delta = proposal - safe
        alpha = min(a.step_limit(safe, delta) for a in anchors)
        if alpha < 1.:
            alpha *= 1. - 1e-10
        update = safe + alpha * delta
        if (all(a.moments.mse(update) <= a.limit + 1e-10 for a in anchors)
                and energy(update) < energy(safe) - 1e-12):
            return update
    except np.linalg.LinAlgError:
        return safe
    return safe


class ObjectiveHead(IncrementalHead):
    """Use the same daily moments for the fit and the historical constraints."""

    def __init__(self, *args, optimize=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.optimize = optimize
        self.dual_attempts = 0
        self.dual_accepted = 0
        self.updates_by_release = 0

    def finish_day(self):
        fed = self.has_feedback
        fraction = super().finish_day()
        self.updates_by_release += fed
        if self.optimize and fed and self._anchors and fraction < 1. - 1e-12:
            self.dual_attempts += 1
            system = self._gram + self.ridge * np.eye(self.dimension)
            revised = dual_refine(system, self._cross, self._weights, self._anchors, self.n_features)
            self.dual_accepted += int(revised is not self._weights)
            self._weights = revised
        return fraction


