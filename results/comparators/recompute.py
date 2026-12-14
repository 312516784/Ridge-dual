"""Verify clean annual scores and paired calendar-block intervals. Requires NumPy."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
DAYS, REPS = 366, 2000
WINDOWS = ("Coast", "Alluvial plain", "Coastal cities", "Lakes", "Basin",
           "Mountains", "River valley", "Plateau")
METHODS = ["ridge_projection", "ridge_half", "cauair_projection", "cauair_half",
           "adaptz", "cosa", "stbp_010", "stbp_001"]
with np.load(ROOT / "daily.npz", allow_pickle=False) as data:
    assert set(data.files) == {"n", "sd", *METHODS}
    count, sd = data["n"], data["sd"]
    # Dates x methods x windows x pollutants
    sse = np.stack([data[m] for m in METHODS], axis=1)
assert sse.shape == (366, len(METHODS), 8, 6) and count.shape == (366, 8)
assert sd.shape == (8, 6) and np.issubdtype(count.dtype, np.integer) and np.all(count > 0)
assert np.all(np.isfinite(sse) & (sse >= 0)) and np.all(np.isfinite(sd) & (sd > 0))
idx = np.arange(DAYS)
multiplicity = np.minimum(30, np.minimum(idx+1, DAYS-idx))
assert np.array_equal(count, multiplicity[:, None] * count[0])
assert count.sum() * 6 == 6810904800
annual = np.sqrt(sse.sum(axis=0) / count.sum(axis=0)[:, None])
with (ROOT / "window_scores.csv").open(encoding="ascii", newline="") as source:
    table = list(csv.DictReader(source))
columns = list(table[0])[2:]
assert len(table) == len(METHODS) * 8
print("method", *columns)
for index, name in enumerate(METHODS):
    rows = [row for row in table if row["method"] == name]
    assert tuple(row["window"] for row in rows) == WINDOWS
    metrics = np.array([[float(row[key]) for key in columns] for row in rows])
    assert np.isfinite(metrics).all()
    np.testing.assert_allclose(annual[index].mean(axis=1), metrics[:, 0], rtol=1e-6)
    mse = (annual[index]**2 * sd**2).mean(axis=1)
    np.testing.assert_allclose(mse, metrics[:, 1], rtol=1e-6)
    np.testing.assert_allclose((annual[index] * sd).mean(axis=1), metrics[:, 2], rtol=1e-6)
    print(name, *(f"{v:.9f}" for v in metrics.mean(axis=0)))


def contrasts(scores):
    """Last axis indexes METHODS. Return name, difference and two-sided alpha."""
    rp, rh, cp, ch = (scores[..., i] for i in range(4))
    yield "CauAir half - projection", ch-cp, .05
    yield "Ridge half - CauAir half", rh-ch, .05
    yield "Ridge half - projection", rh-rp, .05
    yield "Interaction (Ridge - CauAir)", (rh-rp)-(ch-cp), .05
    for i, peer in enumerate(METHODS[4:7], 4):
        yield "Ridge half - "+peer, rh-scores[..., i], .05/3
    difference = rh-scores[..., 7]
    yield "Ridge half - stbp_001 (exploratory)", difference, .05
    yield "Ridge half - stbp_001 (replacement)", difference, .05/3


def bootstrap(days):
    rng = np.random.default_rng(2026+days)
    starts = rng.integers(0, DAYS, size=(REPS, (DAYS+days-1)//days, 1))
    dates = (starts + np.arange(days)) % DAYS
    dates = dates.reshape(REPS, -1)[:, :DAYS]
    weights = np.stack([np.bincount(row, minlength=DAYS) for row in dates]).astype(float)
    denominator = weights @ count
    numerator = (weights @ sse.reshape(DAYS, -1)).reshape(REPS, len(METHODS), 8, 6)
    return np.sqrt(numerator / denominator[:, None, :, None]).mean(axis=(2, 3))


def calculate():
    result = []
    for length in (30, 60):
        draws = contrasts(bootstrap(length))
        for (label, estimate, alpha), (_, sample, _) in zip(contrasts(annual.mean(axis=(1, 2))), draws):
            lo, hi = np.quantile(sample, [alpha/2, 1-alpha/2])
            result.append(dict(contrast=label, block_days=length, coverage=1-alpha,
                               estimate=estimate, lower=lo, upper=hi))
    return result


if __name__ == "__main__":
    results = calculate()
    with (ROOT / "intervals.csv").open(encoding="ascii", newline="") as source:
        reference = list(csv.DictReader(source))
    assert len(reference) == len(results)
    for row, expected in zip(results, reference):
        assert row["contrast"] == expected["contrast"]
        for key in ("block_days", "coverage", "estimate", "lower", "upper"):
            np.testing.assert_allclose(row[key], float(expected[key]), rtol=0, atol=1e-11)
        print("{block_days}d {contrast:36s} {coverage:.3%} {estimate:+.9f} [{lower:+.9f}, {upper:+.9f}]".format(**row))

