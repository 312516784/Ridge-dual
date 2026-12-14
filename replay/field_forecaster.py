"""Masked daily grid forecasting and issue-time features for an online residual head.

History is [batch, day, pollutant, row, column] in its original units. All
dates must already be in chronological order on the same daily grid. Represent
a missing day by an all-missing slice. Inputs belong to one geographic window
per batch item; the model has no region-to-region operations or running batch
statistics. A true domain mask denotes a cell eligible for prediction.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


def _scales(mean, std, pollutants, *, device=None, dtype=torch.float32):
    mu = torch.as_tensor(mean, device=device, dtype=dtype).detach().reshape(-1)
    sigma = torch.as_tensor(std, device=device, dtype=dtype).detach().reshape(-1)
    if mu.numel() != pollutants or sigma.numel() != pollutants:
        raise ValueError("Provide one warm-period mean and standard deviation per pollutant")
    if not torch.isfinite(mu).all() or not torch.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Warm-period scales must be finite and standard deviations positive")
    return mu.clone(), sigma.clone()


def _boolean_mask(mask, device):
    mask = torch.as_tensor(mask, device=device)
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Masks must contain only true/false or 1/0")
    return mask.bool()


def _domain(history, domain_mask):
    batch, _, _, height, width = history.shape
    if domain_mask is None:
        return torch.ones((batch, 1, height, width), dtype=torch.bool, device=history.device)
    mask = _boolean_mask(domain_mask, history.device)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.ndim != 4 or mask.shape[0] not in (1, batch) or mask.shape[1:] != (1, height, width):
        raise ValueError("domain_mask must be [Y,X], [B,Y,X], or [B,1,Y,X]")
    return mask.expand(batch, -1, -1, -1)


def _history(history, observed_mask, domain_mask):
    if history.ndim != 5 or min(history.shape) < 1 or not history.is_floating_point():
        raise ValueError("history must be a nonempty float tensor [B,T,C,Y,X]")
    domain = _domain(history, domain_mask)
    valid = torch.isfinite(history) & domain[:, None]
    if observed_mask is not None:
        mask = _boolean_mask(observed_mask, history.device)
        if mask.shape != history.shape:
            raise ValueError("observed_mask must match history [B,T,C,Y,X]")
        valid = valid & mask
    return valid, domain


@dataclass(frozen=True)
class IssueContext:
    """Reusable issue-day quantities; no forecast-horizon or history axis."""

    contrast: Tensor
    contrast_valid: Tensor
    support: Tensor
    mean: Tensor
    std: Tensor


@torch.no_grad()
def make_issue_context(history: Tensor, warm_mean, warm_std, *, observed_mask=None,
                       domain_mask=None, window=7):
    """Contrast of most recent versus preceding contiguous `window`-day means.

    Each mean uses only observed days for that pollutant and cell. A window
    must contain at least one observed day and both whole windows must exist.
    An issue with shorter history can still use its base forecast.
    """
    if window < 1:
        raise ValueError("window must be positive")
    valid, domain = _history(history, observed_mask, domain_mask)
    _, days, channels, _, _ = history.shape
    dtype = torch.float64 if history.dtype == torch.float64 else torch.float32
    mu, sigma = _scales(warm_mean, warm_std, channels, device=history.device, dtype=dtype)
    mu, sigma = mu.view(1, -1, 1, 1), sigma.view(1, -1, 1, 1)
    support = domain & valid.any(dim=1)
    if days < 2 * window:
        return IssueContext(torch.zeros_like(support, dtype=dtype), torch.zeros_like(support), support, mu, sigma)
    v = valid[:, -2 * window:]
    raw = history[:, -2 * window:].to(dtype)
    safe = torch.where(v, raw, 0.0)
    old_n, new_n = v[:, :window].sum(1), v[:, window:].sum(1)
    recent = safe[:, window:].sum(1) / new_n.clamp_min(1)
    previous = safe[:, :window].sum(1) / old_n.clamp_min(1)
    change = (recent - previous) / sigma
    ok = (old_n > 0) & (new_n > 0) & torch.isfinite(change)
    return IssueContext(torch.where(ok, change, 0.0), ok, support, mu, sigma)


@torch.no_grad()
def features_for_lead(base_lead: Tensor, context: IssueContext):
    """Build [B,C,Y,X,4] finite features and [B,C,Y,X] calibration eligibility.

    `base_lead` is a single issued lead [B,C,Y,X] in original units. The local
    contrast uses the *other* supported finite base predictions in the 5x5
    stencil (center excluded); no zero padding or invalid neighbor contributes.
    A false eligibility returns zero features and requests base-only fallback.
    Call for one lead at a time, release or recompute features after use.
    """
    if base_lead.shape != context.support.shape or base_lead.device != context.support.device:
        raise ValueError("base_lead must share shape [B,C,Y,X] and device with the issue context")
    support = context.support & torch.isfinite(base_lead)
    z = (torch.where(support, base_lead.to(context.mean.dtype), context.mean) - context.mean) / context.std
    support = support & torch.isfinite(z)
    z = torch.where(support, z, 0.0)
    weight = support.to(z.dtype)
    counts = F.avg_pool2d(weight, 5, stride=1, padding=2, divisor_override=1) - weight
    total = F.avg_pool2d(z, 5, stride=1, padding=2, divisor_override=1) - z
    local = z - total / counts.clamp_min(1)
    ok = support & context.contrast_valid & (counts > 0) & torch.isfinite(local)
    features = torch.stack((torch.ones_like(z), z, local, context.contrast), dim=-1)
    return torch.where(ok[..., None], features, 0.0), ok


