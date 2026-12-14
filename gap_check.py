"""Decompose clean 2024 nRMSE differences under matched spatial readouts.

Run "python gap_check.py" at the package root with Python 3 and NumPy.
Each CSV difference is the new score minus the reference score. Negative
values favor the new method. A is the frozen backbone, B unconstrained ridge,
C radial clipping and D the full update. A minus CauAir compares two frozen
systems. D minus A compares updates on one backbone. Their sum is D minus
CauAir. D minus B is nested within D minus A, not an additional summand.

Intervals are exploratory, marginal 95% paired percentiles conditional on
the archived 2024 predictions. They do not include training-seed uncertainty.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DAYS = 366
SITES = np.array([11368, 15788, 12555, 16129, 15876, 15070, 13684, 11810])
READOUTS = ("projection", "half-consensus")
MODELS = ("CauAir", "A", "B", "C", "D")
# Each pair contains the index of the new method followed by its reference.
PAIRS = ((1, 0), (4, 1), (4, 0), (2, 1), (4, 2), (3, 2), (4, 3))
REPS = (2000, 100000)


def read_inputs(daily, matched):
    """Check calendar multiplicities and compare D in both archives at every date."""
    with np.load(daily, allow_pickle=False) as peers, np.load(matched, allow_pickle=False) as trial:
        sd, n = peers["sd"], peers["n"]
        physical = trial["sse"]
        if sd.shape != (8, 6) or physical.shape != (2, 4, DAYS, 8, 6):
            raise ValueError("Unexpected scale or trajectory dimensions")
        if not np.all(np.isfinite(sd) & (sd > 0)):
            raise ValueError("Invalid warm-period scales")
        np.testing.assert_array_equal(sd, trial["sd"])

        # All 337 complete issues have 30 leads. Calendar axis is target date.
        multiplicity = np.convolve(np.ones(337, dtype=int), np.ones(30, dtype=int))
        np.testing.assert_array_equal(n, multiplicity[:, None] * SITES)
        np.testing.assert_array_equal(trial["n"], np.repeat(n[:, :, None], 6, axis=2))
        if n.sum() * 6 != 6810904800:
            raise ValueError("Unexpected number of forecast-target pairs")

        # Only matched.npz uses squared physical units. The peer arrays already
        # contain sums of squared errors divided by squared warm-period SD.
        trial_sse = physical / np.square(sd)
        peer_d = np.stack([peers["ridge_projection"], peers["ridge_half"]])
        comparator = np.stack([peers["cauair_projection"], peers["cauair_half"]])
        np.testing.assert_allclose(trial_sse[:, 3], peer_d, rtol=1e-11, atol=0)
        sse = np.concatenate([comparator[:, None], trial_sse], axis=1)
        if not np.all(np.isfinite(sse) & (sse >= 0)):
            raise ValueError("Invalid daily squared errors")
        # Date x readout x model x window x pollutant.
        return np.moveaxis(sse, 2, 0), n.astype(float)


def scores(totals):
    """Pool dates and records before the square root, then average 48 scores."""
    denom = totals[:, :8]
    sums = totals[:, 8:].reshape(-1, 2, 5, 8, 6)
    return np.sqrt(sums / denom[:, None, None, :, None]).mean(axis=(-2, -1))


def paired_draws(records, length):
    """Sample complete circular blocks and one truncated block per replicate."""
    full, tail = divmod(DAYS, length)
    recipe = [length] * full + ([tail] if tail else [])
    # Precompute every possible consecutive block sum. The same starting date
    # samples counts and errors for every pollutant, window, readout and model.
    extended = np.vstack((records, records[:length - 1]))
    prefix = np.vstack((np.zeros(records.shape[1]), extended.cumsum(axis=0)))
    blocks = {k: prefix[k:k + DAYS] - prefix[:DAYS] for k in set(recipe)}
    rng = np.random.default_rng(2026 + length)
    starts = rng.integers(DAYS, size=(max(REPS), len(recipe)))
    out = np.empty((len(starts), 2, 5))
    for i in range(0, len(starts), 512):
        batch = starts[i:i + 512]
        sums = np.zeros((len(batch), records.shape[1]))
        for j, k in enumerate(recipe):
            sums += blocks[k][batch[:, j]]
        out[i:i + len(batch)] = scores(sums)
    return out


def calculate(daily, matched):
    sse, n = read_inputs(daily, matched)
    records = np.column_stack((n, sse.reshape(DAYS, -1)))
    point = scores(records.sum(axis=0, keepdims=True))[0]
    for length in (30, 60):
        draws = paired_draws(records, length)
        for q, readout in enumerate(READOUTS):
            for new, ref in PAIRS:
                delta = draws[:, q, new] - draws[:, q, ref]
                for reps in REPS:
                    # The first 2,000 draws are the short run with the same seed.
                    lo, hi = np.quantile(delta[:reps], [0.025, 0.975])
                    yield dict(readout=readout, new=MODELS[new], reference=MODELS[ref],
                               new_nRMSE=point[q, new], reference_nRMSE=point[q, ref],
                               new_minus_reference=point[q, new] - point[q, ref],
                               block_days=length, replicates=reps, seed=2026 + length,
                               coverage=0.95, lower=lo, upper=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=ROOT / "results/comparators/daily.npz")
    parser.add_argument("--matched", type=Path, default=ROOT / "replay/matched.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "gap_check.csv")
    args = parser.parse_args()
    rows = list(calculate(args.daily, args.matched))
    with args.output.open("w", newline="", encoding="ascii") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matched-readout contrasts and intervals.")


if __name__ == "__main__":
    main()
