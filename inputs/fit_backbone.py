"""Warm fit and year-end selection on processed CHAP NetCDF windows.
The benchmark paths, test evaluator and runner have been replaced with a local CLI.
Training and validation use the original O mask and finite points, not the S exclusions.
"""
import argparse
from pathlib import Path
from datetime import date, timedelta
from types import SimpleNamespace
import netCDF4
import numpy as np
import torch
from audit_original_inputs import REGIONS, SPECIES as POLLUTANTS
from calibration import _weight_solution
from features import FeatureState
from seasonal import SeasonalState, _Slot
from stream import WarmStream, _Issue
DEVICE = torch.device("cuda:0")
PROTOCOL = SimpleNamespace(train_years=(2020,2021,2022), history_days=45, prediction_days=30)


def raw_split(region, first, last):
    side, corner=region.split("/")
    parent="east_china" if side=="east" else "southwest_china"
    first,last=map(date.fromisoformat,(first,last))
    dates=[first+timedelta(days=i) for i in range((last-first).days+1)]
    ids=[(d-date(2020,1,1)).days for d in dates]
    with netCDF4.Dataset(DATA/side/f"master_land_mask_{corner}.nc") as ds:
        domain=ds["land_mask"][:].data==1
    fields=[]
    for sp in POLLUTANTS:
        src=DATA/side/f"CHAP_{sp}_D1K_20200101-20241231_{parent}_{corner}.nc"
        with netCDF4.Dataset(src) as ds:
            assert np.array_equal(ds["time"][ids[0]:ids[-1]+1],ids)
            fields.append(np.asarray(np.ma.filled(ds[sp][ids[0]:ids[-1]+1],np.nan),dtype=np.float32))
    raw=np.stack(fields,axis=1)
    valid=np.isfinite(raw) & domain
    raw[~valid]=np.nan
    return raw,valid,domain,dates


def origins_for(dates, years):
    return [SimpleNamespace(history_end=dates[k-1],target_start_index=k)
            for k in range(45,len(dates)-29)
            if dates[k].year in years and dates[k].year==dates[k+29].year]


class GpuStream(WarmStream):
    """Accumulate per-pollutant warm-fit moments on the GPU."""
    def __init__(self, domain, mean, std):
        super().__init__(domain, mean, std)
        self.device_designs = {}

    def coefficients(self):
        return torch.as_tensor(np.stack([head.effective() for head in self.heads], axis=-1),
                               device=DEVICE)

    def _new_issue(self, day):
        packet = self.state.packet(day)
        design = torch.as_tensor(packet.design.copy(), dtype=torch.float64, device=DEVICE)
        self.device_designs[day] = design
        self.device_designs.pop(day - self.horizon, None)
        grams_by_mask = {}
        counts = packet.supported.sum(axis=0)
        grams = []
        for mask, count in zip(packet.supported.T, counts):
            key = np.packbits(mask).tobytes()
            if count and key not in grams_by_mask:
                indices = torch.as_tensor(np.flatnonzero(mask), device=DEVICE)
                selected = design.index_select(0, indices)
                grams_by_mask[key] = selected.T @ selected
            grams.append(grams_by_mask.get(key))
        coeffs = np.stack([head.effective() for head in self.heads], axis=-1)
        return _Issue(packet, coeffs, tuple(grams), counts,
                      self.seasonal.packet(day, packet))

    def _accumulate(self, entry, lead, residual, valid, counts, rows):
        groups = {}
        for channel, count in enumerate(counts):
            if count:
                key = np.packbits(valid[:, channel]).tobytes()
                if count != entry.support_counts[channel]:
                    key += np.packbits(entry.packet.supported[:, channel]).tobytes()
                groups.setdefault(key, []).append(channel)
        design = self.device_designs[entry.packet.day]
        for channels in groups.values():
            first = channels[0]
            mask = valid[:, first]
            indices = np.flatnonzero(mask)
            selected = design.index_select(0, torch.as_tensor(indices, device=DEVICE))
            targets = residual.index_select(0, torch.as_tensor(indices, device=DEVICE))[:, channels]
            gram = entry.grams[first]
            missing = entry.support_counts[first] - counts[first]
            if gram is None or missing >= counts[first]:
                gram = selected.T @ selected
            elif missing:
                omitted = np.flatnonzero(entry.packet.supported[:, first] & ~mask)
                removed = design.index_select(0, torch.as_tensor(omitted, device=DEVICE))
                gram = gram - removed.T @ removed
            cross = selected.T @ targets
            squares = targets.square().sum(0, keepdim=True)
            statistics = torch.cat((cross, squares)).cpu().numpy()
            gram_cpu = gram.cpu().numpy()
            for offset, channel in enumerate(channels):
                rows[channel].append((lead, gram_cpu, statistics[:-1, offset],
                                      statistics[-1, offset], counts[channel]))

    def _settle(self, target_day, flat):
        normalized = (flat - self.mean) / self.std
        observed = np.isfinite(normalized) & self.domain.reshape(-1, 1)
        normalized = np.where(observed, normalized, 0.0)
        target = torch.as_tensor(normalized, device=DEVICE)
        contributions = [[] for _ in self.heads]
        for entry in self._pending:
            lead = target_day - entry.packet.day
            if not 1 <= lead <= self.horizon:
                continue
            valid = entry.packet.supported & observed
            counts = valid.sum(axis=0)
            if not counts.any():
                continue
            baseline = entry.seasonal.baseline(lead)
            seasonal = torch.as_tensor(baseline.copy(), device=DEVICE)
            design = self.device_designs[entry.packet.day]
            coeffs = torch.as_tensor(entry.coefficients[lead - 1], device=DEVICE)
            direct = seasonal + design @ coeffs
            persistence = torch.as_tensor(entry.packet.baseline.copy(), device=DEVICE)
            training_calibration(self.calibrator, lead, direct, persistence, seasonal,
                                 target, valid, entry.packet.supported, target_day)
            self._accumulate(entry, lead, target - seasonal, valid, counts, contributions)
        for listener, rows in zip(self.heads, contributions):
            mass = sum(row[-1] for row in rows)
            for lead, gram, cross, square, _ in rows:
                listener.add(lead, gram / mass, cross / mass, square / mass)
        while self._pending and target_day - self._pending[0].packet.day >= self.horizon:
            self._pending.popleft()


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


def training_calibration(calibrator, lead, direct, persistence, seasonal, target, valid, support, day):
    """CUDA sufficient statistics with the package's constrained face solver."""
    use = torch.as_tensor(valid, device=DEVICE)
    issue_support = torch.as_tensor(support.copy(), device=DEVICE)
    features = calibration_features(direct, persistence.double(), seasonal.double(), issue_support)
    features.masked_fill_(~use[..., None], 0.0)
    residual = (target - direct).masked_fill(~use, 0.0)
    design = features.permute(1, 0, 2).contiguous()
    rhs = torch.cat((design, residual.T[..., None]), dim=-1)
    moments = ((design.transpose(-1, -2) @ rhs) / use.sum(0).clamp_min(1)[:, None, None]).cpu().numpy()
    index = lead - 1
    previous = calibrator._last_day[index]
    assert previous is None or day > previous
    elapsed = 1 if previous is None else day - previous
    decay = calibrator.discount ** elapsed
    gram = decay * calibrator._gram[index] + moments[..., :5]
    cross = decay * calibrator._cross[index] + moments[..., 5]
    updated = np.empty_like(calibrator._weights[index])
    for channel in range(calibrator.channels):
        reg_gram = gram[channel] + calibrator._penalty
        reg_cross = cross[channel] + calibrator._ridge * calibrator._prior[index, channel]
        coupling = reg_gram[:4, 4]
        curvature = reg_gram[4, 4]
        reduced_gram = reg_gram[:4, :4] - np.outer(coupling, coupling) / curvature
        reduced_cross = reg_cross[:4] - coupling * reg_cross[4] / curvature
        slopes = _weight_solution(reduced_gram, reduced_cross)
        updated[channel, :4] = slopes
        updated[channel, 4] = (reg_cross[4] - coupling @ slopes) / curvature
    calibrator._gram[index] = gram
    calibrator._cross[index] = cross
    calibrator._weights[index] = updated
    calibrator._last_day[index] = day


def snapshot(model):
    return {
        "weights": model.coefficients().cpu().numpy(),
        "calibration": model.calibrator.coefficients(),
        "seasonal_mean": np.stack([slot.mean for slot in model.seasonal._slots]),
        "seasonal_confidence": np.stack([slot.confidence for slot in model.seasonal._slots]),
        "first_observed": np.int64(model.seasonal._first_observed or 0),
        "observed_days": np.int64(model.seasonal._observed_days),
    }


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


def fit_scaler(raw, valid):
    means = []
    stds = []
    for channel in range(len(POLLUTANTS)):
        values = raw[:, channel][valid[:, channel]].astype(np.float64)
        means.append(values.mean())
        stds.append(max(values.std(), 1e-6))
    return np.array(means), np.array(stds)


def train(region):
    raw, valid, domain, dates = raw_split(region, "2020-01-01", "2022-12-31")
    mean, std = fit_scaler(raw, valid)
    del valid
    origins = origins_for(dates, PROTOCOL.train_years)
    eligible = {origin.history_end.toordinal() for origin in origins}
    model = GpuStream(domain, mean, std)
    candidates = {}
    print(f"{region} train: {len(origins)} complete target windows", flush=True)
    for idx, day in enumerate(dates):
        ordinal = day.toordinal()
        model.step(ordinal, raw[idx])
        if ordinal not in eligible and model._pending and model._pending[-1].packet.day == ordinal:
            model._pending.pop()
            model.device_designs.pop(ordinal)
        if (day.month, day.day) == (12, 31):
            candidates[day.isoformat()] = snapshot(model)
        if idx % 100 == 0 or idx == len(dates) - 1:
            print(f"{region} train {day} {idx + 1}/{len(dates)}", flush=True)
    return mean, std, candidates, len(origins), [head.update_days for head in model.heads]


def target_counts(length, valid, origins):
    """Count valid forecasts, retaining each target's lead multiplicity."""
    starts = np.array([origin.target_start_index for origin in origins])
    delta = np.zeros(length + 1, dtype=np.int64)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts + PROTOCOL.prediction_days, -1)
    weights = np.cumsum(delta)[:-1]
    counts = np.zeros(6, dtype=np.int64)
    for idx in np.flatnonzero(weights):
        counts += valid[idx].sum(axis=(1, 2)) * weights[idx]
    return counts


def evaluate(region, mean, std, candidates):
    """Select checkpoints using only the 336 complete validation origins."""
    year = 2023
    raw, valid, domain, dates = raw_split(region, f"{year - 1}-11-17", f"{year}-12-31")
    origins = origins_for(dates, [year])
    expected = 336
    if len(origins) != expected:
        raise ValueError(f"{region} {year}: expected {expected} origins, got {len(origins)}")
    span = PROTOCOL.prediction_days
    eligible = {origin.target_start_index: origin for origin in origins}
    support = target_counts(len(raw), valid, origins)
    coefficients = {key: torch.as_tensor(value["weights"], device=DEVICE) for key, value in candidates.items()}
    calibration = {key: torch.as_tensor(value["calibration"], device=DEVICE) for key, value in candidates.items()}
    seasonal = {key: restore_seasonal(value, domain, mean, std, dates[0].toordinal())
                for key, value in candidates.items()}
    sq = {key: torch.zeros(6, device=DEVICE, dtype=torch.float64) for key in candidates}
    state = FeatureState(domain, mean, std, lookback=PROTOCOL.history_days)
    seen = 0
    with torch.inference_mode():
        for idx, day in enumerate(dates):
            state.push(raw[idx])
            for climatology in seasonal.values():
                climatology.push(day.toordinal(), raw[idx], learn=False)
            start = idx + 1
            if start not in eligible:
                continue
            packet = state.packet(day.toordinal())
            target = torch.as_tensor(raw[start:start + span], device=DEVICE).nan_to_num()
            mask = torch.as_tensor(valid[start:start + span], device=DEVICE)
            supported = torch.as_tensor(packet.supported.T.copy(), device=DEVICE).reshape(6, *domain.shape)
            unsupported = mask & ~supported
            if unsupported.any():
                raise ValueError(f"{region} {day}: {int(unsupported.sum())} baseline target pixels have no history support")
            for key, weights in coefficients.items():
                climate = seasonal[key].packet(day.toordinal(), packet)
                pred = predict(packet, weights, calibration[key], climate, mean, std, domain.shape)
                pred = pred.float().nan_to_num()
                err = (pred - target).masked_fill(~mask, 0).square().sum((0, 2, 3))
                sq[key] += err
            seen += 1
            if seen % 100 == 0 or seen == expected:
                print(f"{region} {year} {seen}/{expected}", flush=True)
    if seen != expected:
        raise ValueError(f"Scored {seen} of {expected} windows")
    return {k:float(np.mean(v.cpu().numpy()/support)) for k,v in sq.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("region",choices=REGIONS)
    parser.add_argument("output",type=Path,help="New checkpoint directory root")
    args=parser.parse_args()
    DATA=args.root
    out=args.output/args.region/"best.npz"
    if out.exists(): raise FileExistsError(out)
    torch.set_num_threads(1)
    mean,std,candidates,n,updates=train(args.region)
    assert n==964
    scores=evaluate(args.region,mean,std,candidates)
    assert all(np.isfinite(list(scores.values())))
    best=min(scores,key=scores.get)
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("xb") as dest:
        np.savez_compressed(dest,**candidates[best],mean=mean,std=std,fitted_through=best)
    print(args.region,scores,best)
