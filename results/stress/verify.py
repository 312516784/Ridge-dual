"""Verify the paired diagnostics with Python and NumPy only, from any directory."""
from pathlib import Path
from datetime import date
import csv
import numpy as np

BASE = Path(__file__).resolve().parent
with np.load(BASE / "scores.npz", allow_pickle=False) as archive:
    x = dict(archive)
warm, cells = x["warm"], x["cells"]
equal = np.testing.assert_array_equal


def close(actual, expected):
    np.testing.assert_allclose(actual, np.asarray(expected, dtype=float),
                               atol=2e-12, rtol=0, equal_nan=False)


def table(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8", newline="") as fp:
        return list(csv.reader(fp))[1:]


def iso(ordinals):
    return [date.fromordinal(int(d)).isoformat() for d in ordinals]


def weights(n, length):
    # Every arm uses exactly the same target-day draws across windows and channels.
    rng = np.random.default_rng(2026 + length)
    starts = rng.integers(n, size=(2000, (n + length - 1) // length))
    indices = (starts[:, :, None] + np.arange(length)) % n
    indices = indices.reshape(2000, -1)[:, :n]
    return np.array([np.bincount(v, minlength=n) for v in indices], dtype=float)


def scores(w, sse, count):
    # Pool within each window and channel before taking square roots.
    total = np.einsum("bt,watp->bwap", w, sse, optimize=True)
    n = w @ count.T
    return (np.sqrt(total / n[:, :, None, None]) / warm[None, :, None, :]).mean((1, 3)).T


def differences(y):
    if len(y) == 3:
        d0, d2, d7 = y
        return dict(D2_minus_D0=d2-d0, D7_minus_D0=d7-d0, D7_minus_D2=d7-d2)
    c, h, f, both, p, g = y
    return dict(input_given_clean_feedback=h-c, input_given_noisy_feedback=both-f,
                feedback_given_clean_input=f-c, feedback_given_noisy_input=both-h,
                joint_minus_clean=both-c, interaction=(both-f)-(h-c), gas_minus_particles=g-p)


def paired(issues):
    points, effects, limits = {}, {}, {}
    annual = ["clean", "noisy_inputs", "pure_feedback", "noisy_inputs_feedback",
              "particles_missing", "gases_missing"]
    equal(x["annual_arm"], annual)
    for k, label, arms, days in [("delay", "common", ["D0", "D2", "D7"], issues[7:]),
                                 ("annual", "annual", annual, issues)]:
        sse, count = x[k + "_sse"], x[k + "_count"]
        targets, mult = np.unique(days[:, None] + np.arange(1, 31), return_counts=True)
        n = len(targets)
        equal(x[k + "_target"], iso(targets))
        equal(sse.shape, (8, len(arms), n, 6))
        equal(count, cells[:, None] * mult)
        y = scores(np.ones((1, n)), sse, count)[:, 0]
        points.update({(label, arm): v for arm, v in zip(arms, y)})
        effects.update(differences(y))
        for length in (30, 60):
            delta = differences(scores(weights(n, length), sse, count))
            for name, series in delta.items():
                if name not in ("D2_minus_D0", "D7_minus_D0"):
                    limits[name, length] = np.quantile(series, [.025, .975])
    for calendar, arm, value in table("points"):
        close(points.pop((calendar, arm)), value)
    contrasts = table("contrasts")
    equal(sorted(set(row[0] for row in contrasts)), sorted(effects))
    for name, point, length, n, seed, lo, hi in contrasts:
        close(effects[name], point)
        if length:
            length = int(length)
            equal([int(n), int(seed)], [2000, 2026 + length])
            ci = limits.pop((name, length))
            close(ci, [lo, hi])
            print(f"{name:30s} {length} d  {effects[name]: .10g}  [{ci[0]:.10g}, {ci[1]:.10g}]")
    equal(len(points) + len(limits), 0)


def recovery(issues):
    ids, freq = np.unique(issues // 37, return_counts=True)
    full = ids[freq == 37]
    equal(len(full), 8)
    dates = full[:, None] * 37 + np.arange(37)
    equal(x["gap_issue"], iso(dates.ravel()))
    sse, count = x["gap_sse"], x["gap_count"]
    equal(sse.shape, (2, 8, 37, 8, 3, 6))
    expected = cells[:, None] * [7, 7, 16]
    equal(count, np.broadcast_to(expected, (8, 37, 8, 3)))

    def phase(lo, hi, omit=-1):
        use = np.arange(8) != omit
        total = sse[:, use, lo:hi].sum((1, 2))
        n = count[use, lo:hi].sum((0, 1))
        overall = (np.sqrt(total.sum(2) / n.sum(1)[:, None]) / warm).mean((1, 2))
        tier = (np.sqrt(total / n[..., None]) / warm[:, None, :]).mean((1, 3))
        clean, gap = overall
        return [use.sum() * (hi-lo), 6 * n.sum(), clean, gap, gap-clean, *(tier[1]-tier[0])]

    bands = dict(outage=(0, 6), return_1_to_7=(6, 13), return_8_to_14=(13, 20),
                 return_15_to_30=(20, 36), return_31=(36, 37), return_through_7=(6, 13),
                 return_through_14=(6, 20), return_through_30=(6, 36))
    for name, *values in table("recovery"):
        result = phase(*bands.pop(name))
        close(result, values)
        print(f"{name:30s} {result[0]:3d} issues  {result[4]: .10g}")
    equal(len(bands), 0)
    omitted = table("leave_one_out")
    equal(len(omitted), len(full))
    for j, (cycle, start, end, attenuation) in enumerate(omitted):
        equal(int(cycle), full[j])
        equal([start, end], iso(dates[j, [0, -1]]))
        close(phase(20, 36, j)[4] - phase(6, 13, j)[4], attenuation)


def exposure(issues):
    ids = x["owner_id"]
    fixed = ids >= 0
    equal(fixed.sum((1, 2)), cells)
    history = issues[:, None] - np.arange(45)
    observed = (history % 37 >= 6).sum(axis=1)
    equal(table("history"), [[d, str(v), "45"] for d, v in zip(iso(issues), observed)])
    dates, mult = np.unique(history, return_counts=True)
    owners = np.bincount(ids[fixed])
    hidden = visible_elsewhere = 0
    for d, w in zip(dates, mult):
        rng = np.random.default_rng(np.random.SeedSequence([2026, int(d)]))
        row, col = rng.integers(105, size=2)
        patch = ids[:, row:row+24, col:col+24]
        removed = patch[patch >= 0]
        hidden += w * len(removed)
        masked = np.bincount(removed, minlength=len(owners))
        visible_elsewhere += w * np.count_nonzero(masked[removed] < owners[removed])
    equal([hidden, visible_elsewhere], [63074290, 41546609])
    total = history.size * cells.sum()
    gap = (history % 37 < 6).sum() * cells.sum()
    channel = (history % 37 < 10).sum() * cells.sum()
    missing = dict(spatial_blocks=[hidden]*6, contiguous_day_gap=[gap]*6,
                   particles_missing=[channel]*2 + [0]*4, gases_missing=[0]*2 + [channel]*4)
    entries = {(s, p): v for s, values in missing.items() for p, v in zip(x["pollutant"], values)}
    for scenario, p, count, lost, fraction in table("exposure"):
        v = entries.pop((scenario, p))
        equal([total, v], [int(count), int(lost)])
        close(v/total, fraction)
    equal(len(entries), 0)
    print(f"Spatial block visibility  {visible_elsewhere}/{hidden} = {visible_elsewhere/hidden:.6%}")


if __name__ == "__main__":
    equal(x["pollutant"], ["PM2.5", "PM10", "O3", "NO2", "SO2", "CO"])
    equal(warm.shape, (8, 6))
    equal(np.all(np.isfinite(warm) & (warm > 0)), True)
    for key, values in x.items():
        if key.endswith("_sse"):
            equal(np.all(np.isfinite(values) & (values >= 0)), True)
        if key.endswith("_count"):
            equal(np.issubdtype(values.dtype, np.integer), True)
    issues = date(2023, 12, 31).toordinal() + np.arange(337)
    paired(issues)
    recovery(issues)
    exposure(issues)
    print("Verified all archived points, contrasts, intervals, phases and exposure counts.")
