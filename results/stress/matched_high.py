"""Recompute True P90 nMAE under two reporting delays for Ridge-dual.

Run python -B matched_high.py with only matched_high.csv beside this file.
Each delay uses its own issue dates and the clean forecasts on exactly those
dates. Both stop on 1 December 2024. The 2-day arm includes 2-6 January,
which are excluded from the 330-issue common-calendar nRMSE comparison.

A row covers one window, pollutant and lead tier for one pair of schedules.
High records have a clean target at or above the window's warm-period P90.
For each arm, high_sae_over_sd is the sum of absolute errors over those
records divided by the window and pollutant's fixed warm-period SD. The
sums already include this scaling. Overlapping windows retain their records.

At extraction the masks, issue dates, target hashes and high counts matched
within each pair. The clean forecast receipts were the corresponding suffix
of the annual clean run. These aggregates permit a check of the scores and
contrasts. They cannot independently verify individual forecasts or targets.
"""
import csv
import math
from datetime import date
from pathlib import Path

WINDOWS = ('Mountains', 'Basin', 'Plateau', 'River valley', 'Alluvial plain',
           'Coast', 'Lakes', 'Coastal cities')
POLLUTANTS = ('PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO')
TIERS = ((1, 7), (8, 14), (15, 30))
ARMS = ('clean', 'delayed')
# Three-decimal differences reported for the first and last tiers.
REPORTED = {(2, 1): '0.085', (7, 1): '0.149', (2, 15): '-0.002', (7, 15): '-0.009'}


def load():
    records, scales = {}, {}
    with Path(__file__).with_name('matched_high.csv').open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            d = int(row['delay_days'])
            window, pollutant = row['window'], row['pollutant']
            tier = (int(row['lead_first']), int(row['lead_last']))
            key = (d, tier, pollutant, window)
            if (d not in (2, 7) or window not in WINDOWS or pollutant not in POLLUTANTS
                    or tier not in TIERS or key in records):
                raise ValueError(f'Unexpected or repeated key {key}')
            first = date.fromisoformat(row['first_issue'])
            last = date.fromisoformat(row['last_issue'])
            if (first != date(2024, 1, d) or last != date(2024, 12, 1)
                    or int(row['issues']) != (last - first).days + 1):
                raise ValueError(f'Incorrect calendar for {key}')
            scale = (float(row['warm_sd']), float(row['warm_p90']))
            if (not all(math.isfinite(x) and x > 0 for x in scale)
                    or scale != scales.setdefault((window, pollutant), scale)):
                raise ValueError(f'Invalid SD or cutoff for {key}')
            counts = [int(row[a + '_high_count']) for a in ARMS]
            sums = [float(row[a + '_high_sae_over_sd']) for a in ARMS]
            if counts[0] != counts[1] or counts[0] <= 0:
                raise ValueError(f'Mismatched or empty high support for {key}')
            if not all(math.isfinite(x) and x >= 0 for x in sums):
                raise ValueError(f'Invalid standardized sum for {key}')
            records[key] = (counts[0], sums)
    if len(records) != 2 * len(TIERS) * len(POLLUTANTS) * len(WINDOWS):
        raise ValueError('Incomplete table')
    return records


def main():
    data = load()
    print('Delay  Issues  Leads       Clean nMAE   Delayed nMAE   Delayed - clean')
    for d in (2, 7):
        for tier in TIERS:
            by_pollutant = []
            for c in POLLUTANTS:
                rows = [data[d, tier, c, w] for w in WINDOWS]
                total = sum(n for n, _ in rows)
                by_pollutant.append([math.fsum(s[a] for _, s in rows) / total for a in (0, 1)])
            clean, delayed = [math.fsum(vals) / len(POLLUTANTS) for vals in zip(*by_pollutant)]
            delta = delayed - clean
            lo, hi = tier
            print(f'{d:5}  {337-d:6}  {lo:2}-{hi:<2}   {clean:14.10f} {delayed:14.10f} {delta:+17.10f}')
            if (d, lo) in REPORTED and f'{delta:.3f}' != REPORTED[d, lo]:
                raise ValueError(f'Rounded difference disagrees for delay {d}, leads {lo}-{hi}')


if __name__ == '__main__':
    main()
