"""Ridge-dual field replay on the daily issue and release calendar."""
from dataclasses import dataclass

import numpy as np
import torch

from asc_incremental import LeadMoments
from field_forecaster import IssueContext, features_for_lead, make_issue_context
from solver import ObjectiveHead


@dataclass(frozen=True)
class Issued:
    """Cache the frozen prediction and the four features seen at issuance."""

    base: torch.Tensor
    features: torch.Tensor


class RidgeDualAdapter:
    """One window, six pollutant heads and 30 independent leads per head.

    The daily clock supplies observations in issue order. The four-arm
    driver reads each day's sufficient statistics before the D head fits,
    allowing B and C to fit exactly the same observations.
    """

    def __init__(self, model, land):
        if (model.horizon, model.pollutants) != (30, 6):
            raise ValueError("Expected 30 leads and six pollutants")
        self.model = model
        self.device = model.warm_mean.device
        self.domain = torch.as_tensor(land, device=self.device)
        self.scale = model.warm_std.double()[:, None, None]
        self.heads = [
            ObjectiveHead(4, horizon=30, discount=.98, ridge=1.,
                          max_anchors=4, label_lag=0, optimize=True)
            for _ in range(model.pollutants)
        ]
        self.pending = {}
        self._releases = []
        self._day = None
        self._days = 0

    def begin_day(self, day):
        if self._day is not None:
            raise ValueError("Finish the preceding release day first")
        self._day = day
        self._days += 1
        for head in self.heads:
            head.begin_day(day)

    def observe(self, origin, lead, arrival, target):
        """Match each released target to its original design, before fitting."""
        if arrival != self._day or origin + lead != arrival or not 1 <= lead <= 30:
            raise ValueError("Unexpected issue, lead or target release date")
        entry = self.pending[origin]
        self._releases.append((origin, lead, target, entry))
        if lead == self.model.horizon:
            del self.pending[origin]

    @torch.no_grad()
    def _accumulate(self, rows):
        """Compute a 5 x 5 joint Gram matrix per released lead and pollutant."""
        base = torch.stack([entry.base[h-1] for _, h, _, entry in rows])
        truth = torch.as_tensor(np.stack([y for _, _, y, _ in rows]), device=self.device)
        valid = torch.isfinite(truth) & torch.isfinite(base)
        residual = ((truth.double() - base.double()) / self.scale).masked_fill_(~valid, 0)
        features = torch.stack([entry.features[h-1] for _, h, _, entry in rows])
        features = features.double().masked_fill_(~valid[..., None], 0)
        design = torch.cat((features, residual[..., None]), dim=-1).flatten(2, 3)
        grams = (design.transpose(-1, -2) @ design).cpu().numpy()
        counts = valid.sum((2, 3)).cpu().numpy()
        for (origin, lead, _, _), matrices, masses in zip(rows, grams, counts, strict=True):
            for head, g, n in zip(self.heads, matrices, masses, strict=True):
                if n:
                    local = LeadMoments(g[:-1, :-1], g[:-1, -1], float(g[-1, -1]), float(n))
                    head.observe_moments(origin, lead, local)

    def end_day(self):
        if self._day is None:
            raise ValueError("No active release day")
        # Preserve the recorded reduction order and limit field memory.
        for start in range(0, len(self._releases), 10):
            self._accumulate(self._releases[start:start+10])
        self._releases.clear()
        for head in self.heads:
            head.finish_day()
        for head in self.heads:
            if self._days % 90 == 0 and head._block_days:
                head.seal_anchor(str(self._day), .001)
            for name, (risk, limit) in head.anchor_risks().items():
                if risk > limit + 1e-9:
                    raise ArithmeticError(f"History constraint {name} breached: {risk} > {limit}")
        self._day = None

    @torch.no_grad()
    def issue(self, origin, history):
        """Issue the signed D forecast after the day's release is complete."""
        if self._day is not None or origin in self.pending:
            raise ValueError("Complete the release before issuing a new forecast")
        base = self.model.forecast(origin, history)
        context = make_issue_context(
            torch.as_tensor(history, device=self.device)[None],
            self.model.warm_mean, self.model.warm_std, domain_mask=self.domain, window=7,
        )

        def expand(field):
            return field.expand(self.model.horizon, *field.shape[1:])

        leads = IssueContext(expand(context.contrast), expand(context.contrast_valid),
                             expand(context.support), context.mean, context.std)
        features, _ = features_for_lead(base, leads)
        self.pending[origin] = Issued(base, features)
        weights = np.stack([head.weights.reshape(30, 4) for head in self.heads], axis=1)
        coeff = torch.as_tensor(weights, device=self.device)
        correction = (features * coeff[:, :, None, None, :]).sum(-1)
        return (base + self.scale * correction).float().cpu().numpy()

    def diagnostics(self):
        return {
            "dual_attempts": [head.dual_attempts for head in self.heads],
            "dual_accepted": [head.dual_accepted for head in self.heads],
            "feedback_days": [head.updates_by_release for head in self.heads],
        }
