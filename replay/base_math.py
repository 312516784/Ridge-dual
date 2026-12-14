from seasonal import SeasonalState, _Slot
import torch,numpy as np
DEVICE=torch.device("cuda:0")
def calibration_features(direct, persistence, seasonal, support):
    """Five design columns, with issue means on the original common support."""
    differences = torch.stack((persistence - direct, seasonal - direct), dim=-1)
    divisor = support.sum(dim=-2).clamp_min(1)
    # Preserve the upstream operation order: compute each expert mean first.
    spatial_means = [(field.masked_fill(~support, 0).sum(-2) / divisor)
                     for field in (direct, persistence, seasonal)]
    level = torch.stack((spatial_means[1] - spatial_means[0],
                         spatial_means[2] - spatial_means[0]), dim=-1).unsqueeze(-3)
    return torch.cat((level.expand_as(differences), differences - level,
                      torch.ones_like(direct).unsqueeze(-1)), dim=-1)


def restore_seasonal(saved, domain, mean, std, first_history_day):
    state = SeasonalState(domain, mean, std)
    state._first_observed = int(saved["first_observed"]) or None
    state._observed_days = int(saved["observed_days"])
    state._slots = [_Slot(avg, confidence) for avg, confidence in
                    zip(saved["seasonal_mean"], saved["seasonal_confidence"])]
    # Frozen scoring begins by supplying a new contiguous history. SeasonalState
    # only needs a prior day to check readiness before the first push.
    if state._first_observed is not None:
        state._last_day = first_history_day - 1
    return state


def predict(packet, coefficients, calibration, climate, mean, std, shape):
    horizon, dimension, channels = coefficients.shape
    design = torch.as_tensor(packet.design.copy(), dtype=torch.float64, device=DEVICE)
    coeff = coefficients.permute(1, 0, 2).reshape(dimension, horizon * channels)
    correction = (design @ coeff).reshape(-1, horizon, channels).transpose(0, 1)
    seasonal = torch.as_tensor(np.stack([climate.baseline(lead + 1) for lead in range(horizon)]),
                               dtype=torch.float64, device=DEVICE)
    direct = seasonal + correction
    persistence = torch.as_tensor(packet.baseline.copy(), dtype=torch.float64, device=DEVICE)
    supported = torch.as_tensor(packet.supported.copy(), device=DEVICE)
    features = calibration_features(direct, persistence.expand_as(direct), seasonal, supported)
    coeffs = torch.as_tensor(calibration, device=DEVICE)
    normalized = direct + (features * coeffs[:, None]).sum(-1)
    physical = normalized * torch.as_tensor(std, device=DEVICE) + torch.as_tensor(mean, device=DEVICE)
    return physical.clamp_min_(0.0).masked_fill_(~supported, float("nan")).transpose(1, 2).reshape(
        horizon, channels, *shape)


