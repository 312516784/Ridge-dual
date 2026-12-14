"""Recompute the six 2024 readout comparisons and count-pooled high errors."""
import csv
from itertools import product
from math import fsum, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent / 'diagnostics'
ARMS = ('signed_raw', 'nonnegative_projection', 'half_consensus',
        'balanced_exchange', 'signed_half_capacity', 'signed_full_capacity')
WINDOWS = ('Mountains', 'Basin', 'Plateau', 'River valley', 'Alluvial plain',
           'Coast', 'Lakes', 'Coastal cities')
METRICS = ('MSE', 'RMSE', 'MAE', 'MAPE', 'WAPE', 'NMB',
           'R2', 'CORR', 'IOA', 'PSNR', 'SSIM')
POLLUTANTS = ('PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO')
COLUMNS = ('nRMSE',) + METRICS
FOCAL = 'ridge_dual'
EPS = 1e-12


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(path, fields):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in fields)
            check(key not in rows, f'Duplicate key in {path.name} {key}')
            rows[key] = row
    return rows


def cost(metric, value):
    if metric == 'NMB':
        return abs(value)
    return -value if metric in METRICS[6:] else value


def screen():
    roster = indexed(DIAG / 'window_scores.csv', ('window', 'system'))
    data = indexed(HERE / 'readout_scores.csv', ('window', 'readout'))
    systems = sorted({s for w, s in roster})
    check(len(systems) == 27 and FOCAL in systems and
          set(roster) == set(product(WINDOWS, systems)), 'Invalid roster')
    check(set(data) == set(product(WINDOWS, ARMS)), 'Incomplete readouts')
    for w, metric in product(WINDOWS, METRICS):
        check(float(roster[w, FOCAL][metric]) == float(data[w, ARMS[2]][metric]),
              f'Half-consensus differs from the clean roster in {w} {metric}')

    summaries, by_arm = {}, {}
    for arm in ARMS:
        ranks = {s: [] for s in systems}
        for w, metric in product(WINDOWS, METRICS):
            values = {}
            for s in systems:
                row = data[w, arm] if s == FOCAL else roster[w, s]
                values[s] = cost(metric, float(row[metric]))
            check(all(map(isfinite, values.values())), f'Nonfinite {metric}')
            for s, x in values.items():
                ranks[s].append(1 + sum(x - y > EPS for y in values.values()))
        by_arm[arm] = ranks
        totals = {s: sum(ranks[s]) for s in systems}
        place = 1 + sum(t < totals[FOCAL] for t in totals.values())
        r = ranks[FOCAL]
        means = {k: fsum(float(data[w, arm][k]) for w in WINDOWS) / len(WINDOWS)
                 for k in COLUMNS}
        check(all(map(isfinite, means.values())), 'Nonfinite readout mean')
        top2 = r.count(1) + r.count(2)
        summaries[arm] = dict(means=means, mean_regional_nrmse=means['nRMSE'],
                              mean_rank=sum(r) / len(r), aggregate_rank=place,
                              top1_cells=r.count(1), top2_cells=top2,
                              metric_cells=len(r), rank_sum=sum(r),
                              qualifies=(place == 1 and top2 >= 79))
    return summaries, by_arm


def high_errors():
    rows = indexed(DIAG / 'lead_scores.csv', ('region', 'arm', 'lead', 'pollutant'))
    pair = ARMS[1:3]
    check(set(rows) == set(product(WINDOWS, pair, map(str, range(1, 31)), POLLUTANTS)),
          'Incomplete lead scores')
    result = {}
    for p, (lo, hi) in product(POLLUTANTS, ((1, 7), (8, 14), (15, 30))):
        n = 0
        errors = [[], []]
        for w, h in product(WINDOWS, range(lo, hi + 1)):
            base, half = (rows[w, arm, str(h), p] for arm in pair)
            for field in ('target_high_count', 'warm_sd', 'warm_p90'):
                check(float(base[field]) == float(half[field]), f'Unmatched {field}')
            count = int(base['target_high_count'])
            sd = float(base['warm_sd'])
            check(count > 0 and sd > 0, 'Invalid count or scale')
            n += count
            for terms, row in zip(errors, (base, half)):
                sae = float(row['high_absolute_error_sum']) / sd
                check(abs(sae / count - float(row['p90_nmae'])) < EPS,
                      'Inconsistent normalized high error')
                terms.append(sae)
        result[p, lo, hi] = (n, fsum(errors[0]) / n, fsum(errors[1]) / n)
    return result


def main():
    results, _ = screen()
    print('Readout, place, rank sum, mean rank, first, second, top two, qualifies')
    for arm, row in results.items():
        first, top2 = row['top1_cells'], row['top2_cells']
        print(arm, row['aggregate_rank'], row['rank_sum'], f"{row['mean_rank']:.9f}",
              first, top2 - first, top2, row['qualifies'], sep=', ')
    print('Metric, ' + ', '.join(ARMS) + ', best, second')
    for k in COLUMNS:
        values = {a: results[a]['means'][k] for a in ARMS}
        order = sorted(ARMS, key=lambda a: cost(k, values[a]))
        print(k, *(f'{v:.12f}' for v in values.values()), *order[:2], sep=', ')
    tiers = high_errors()
    print('Pollutant, lead range, high count, projection, half, half minus projection')
    for (p, lo, hi), (n, x, y) in tiers.items():
        print(p, f'{lo}-{hi}', n, f'{x:.15f}', f'{y:.15f}', f'{y-x:+.12e}', sep=', ')
    check(all(r['qualifies'] and r['top2_cells'] == 79 for r in results.values()),
          'Unexpected retrospective result')
    check([results[a]['rank_sum'] for a in ARMS] == [183, 183, 179, 183, 181, 179],
          'Unexpected rank sum')
    check(min(ARMS, key=lambda a: results[a]['means']['nRMSE']) == ARMS[2],
          'Unexpected nRMSE order')
    check(sum(y < x for _, x, y in tiers.values()) == 17, 'Unexpected high-error count')
    n, x, y = tiers['O3', 15, 30]
    check(n == 84541498 and f'{y-x:.3e}' == '1.299e-04', 'Unexpected ozone contrast')


if __name__ == '__main__':
    main()
