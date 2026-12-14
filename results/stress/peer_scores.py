"""Recompute the native-calendar 2024 perturbation tables using Python 3.8+.

Run python -B peer_scores.py from this folder, or pass the path from any
directory. Add --windows to see all 256 window scores and --appendix to
see the three appendix tables combined. Only peer_scores.csv is required.

Source and scope
----------------
Each row is one intervention, system, window and pollutant on the fixed
evaluation mask. These are the eight formal interventions. Clean forecasts
and the feedback-only control are outside this comparison. Ridge-dual uses
half-consensus. STBP uses its original 0.010 rate. These are whole-run
scores. In particular, the two-day delay uses all 335 issues.

The inputs come from the archived physical scoring records for Ridge-dual
and the three online systems. Extraction checked the scenario index,
protocol, score and case hashes as well as the issue dates, masks and
target hashes. This repository provides summary data for aggregation. It
does not include individual predictions or model training records.

Fields in peer_scores.csv
-------------------------
issues and sites give the number of forecasts and fixed eligible grid cells.
count = issues * 30 leads * sites, per pollutant. warm_sd and p90_threshold
use the 2020-2022 calibration period. unit is micrograms per cubic metre
(ug/m3) except for CO, in milligrams per cubic metre (mg/m3).
MSE, RMSE, MAE, MAPE, WAPE, NMB, R2, CORR, IOA, PSNR and SSIM are the
unrounded physical evaluator outputs. MSE uses squared concentration units,
RMSE and MAE use concentration units, MAPE, WAPE and signed NMB are
percentages, PSNR is in dB, and CORR denotes Pearson's R.
sse_by_date_total is the sum of separately accumulated float64 target-day
squared errors. It cross-checks native MSE. The native GPU scorer uses
float32 input tensors and a different reduction, so the two can differ
slightly. The tables use native RMSE divided by warm_sd. nRMSE stores this
ratio and window_nRMSE stores its six-pollutant mean, repeated on each row.
p90_count and p90_abs_error_sum pool observations at or above the cutoff
over leads 1-30. Peer error sums are physical sums. Ridge-dual sums were
converted from standardized sums by multiplying by warm_sd. Divide by the
count in each window before taking the equal-window mean by pollutant.
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

SYSTEMS = ("Ridge-dual", "ADAPT-Z", "COSA", "STBP")
WINDOWS = ("Coast", "Alluvial plain", "Coastal cities", "Lakes",
           "Basin", "Mountains", "River valley", "Plateau")
POLLUTANTS = ("PM2.5", "PM10", "O3", "NO2", "SO2", "CO")
LOWER = ("MSE", "RMSE", "MAE", "MAPE", "WAPE")
HIGHER = ("R2", "CORR", "IOA", "PSNR", "SSIM")
METRICS = LOWER + ("NMB",) + HIGHER
# Columns follow SYSTEMS. Values here are comparison targets at print precision.
CASES = {
    "1. 2-day delay": (335, "0.609 0.760 0.856 1.408"),
    "2. 7-day delay": (330, "0.612 0.780 0.870 1.238"),
    "3. Spatial blocks": (337, "0.602 0.745 0.842 1.324"),
    "4. History gaps": (337, "0.604 0.749 0.834 1.444"),
    "5. Particle outage": (337, "0.603 0.756 0.846 1.287"),
    "6. Gas outage": (337, "0.607 0.748 0.832 1.817"),
    "7. Input noise": (337, "0.602 0.751 0.850 1.502"),
    "8. Input and feedback noise": (337, "0.602 0.751 0.850 1.478"),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=2e-12)


def read_scores():
    rows, sites, scales, support = {}, {}, {}, {}
    max_rel = 0.0
    with Path(__file__).with_name("peer_scores.csv").open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["intervention"], row["system"], row["window"], row["pollutant"])
            case, system, window, pollutant = key
            require(key not in rows, ("Duplicate row", key))
            require(row["unit"] == ("mg/m3" if pollutant == "CO" else "ug/m3"), key)
            for field in ("issues", "sites", "count", "p90_count"):
                row[field] = int(row[field])
            for field in METRICS + ("warm_sd", "nRMSE", "window_nRMSE", "sse_by_date_total",
                                    "p90_threshold", "p90_abs_error_sum"):
                row[field] = float(row[field])
                require(math.isfinite(row[field]), (key, field))
            require(row["issues"] == CASES[case][0], key)
            require(sites.setdefault(window, row["sites"]) == row["sites"], key)
            require(row["count"] == 30 * row["issues"] * sites[window], key)
            scale = row["warm_sd"], row["p90_threshold"]
            require(scale[0] > 0 and scales.setdefault((window, pollutant), scale) == scale, key)
            n = row["p90_count"]
            require(0 < n <= row["count"] and row["p90_abs_error_sum"] >= 0, key)
            require(support.setdefault((case, window, pollutant), n) == n, key)
            require(row["MSE"] > 0 and close(math.sqrt(row["MSE"]), row["RMSE"]), key)
            rel = abs(row["sse_by_date_total"] / row["count"] / row["MSE"] - 1)
            max_rel = max(max_rel, rel)
            require(rel < 1e-6, ("Independent SSE check", key))
            scaled = row["RMSE"] / row["warm_sd"]
            require(close(scaled, row["nRMSE"]), ("Scaled RMSE", key))
            rows[key] = row
    require(set(rows) == set(product(CASES, SYSTEMS, WINDOWS, POLLUTANTS)), "Incomplete design")
    print(f"{len(rows)} rows. Largest relative MSE discrepancy against daily SSE is {max_rel:.3g}.")
    return rows


def ranks(values, metric):
    # The signed NMB has already been averaged across the six pollutants.
    if metric == "NMB":
        losses = list(map(abs, values))
    elif metric in HIGHER:
        losses = [-v for v in values]
    else:
        losses = values
    return [1 + sum(v - other > 1e-12 for other in losses) for v in losses]


def main():
    parser = argparse.ArgumentParser(description="Recompute native-calendar perturbation scores")
    parser.add_argument("--windows", action="store_true", help="show each window nRMSE")
    parser.add_argument("--appendix", action="store_true", help="show ordinary and True P90 scores")
    args = parser.parse_args()
    rows = read_scores()
    window_scores, combined = {}, {}
    all_ranks, exceptions = defaultdict(list), Counter()
    print("Intervention | Issues | " + " | ".join(SYSTEMS))
    for case, (issues, expected) in CASES.items():
        before = len(all_ranks["Ridge-dual"])
        for window in WINDOWS:
            for system in SYSTEMS:
                group = [rows[case, system, window, p] for p in POLLUTANTS]
                normalized = fmean(r["RMSE"] / r["warm_sd"] for r in group)
                require(all(close(normalized, r["window_nRMSE"]) for r in group), (case, system, window))
                means = {k: fmean(r[k] for r in group) for k in METRICS}
                means["nRMSE"] = normalized
                window_scores[case, system, window] = means
            for k in METRICS:
                values = [window_scores[case, m, window][k] for m in SYSTEMS]
                result = ranks(values, k)
                if result[0] != 1:
                    exceptions[k] += 1
                for system, rank in zip(SYSTEMS, result):
                    all_ranks[system].append(rank)
        current = all_ranks["Ridge-dual"][before:]
        require(len(current) == 88 and sum(r <= 2 for r in current) == 85, case)
        for system in SYSTEMS:
            means = {k: fmean(window_scores[case, system, w][k] for w in WINDOWS)
                     for k in ("nRMSE",) + METRICS}
            for p in POLLUTANTS:
                group = [rows[case, system, w, p] for w in WINDOWS]
                means[p] = fmean(r["p90_abs_error_sum"] / r["p90_count"] for r in group)
            combined[case, system] = means
        values = [combined[case, m]["nRMSE"] for m in SYSTEMS]
        require(" ".join(f"{v:.3f}" for v in values) == expected, (case, values))
        require(values[0] < min(values[1:]), case)
        for k in ("MAE", "MAPE", "WAPE", "MSE", "R2"):
            result = ranks([combined[case, m][k] for m in SYSTEMS], k)
            require(result[-1] == (4 if k in ("MSE", "R2") else 2), (case, k))
        print(f"{case} | {issues} | " + " | ".join(f"{v:.9f}" for v in values))

    print("\nSystem | Rank cells | First | Top two | Mean rank")
    for system in SYSTEMS:
        r = all_ranks[system]
        require(len(r) == 704, system)
        print(f"{system} | {len(r)} | {r.count(1)} | {sum(k <= 2 for k in r)} | {fmean(r):.6f}")
    ridge = all_ranks["Ridge-dual"]
    require(ridge.count(1) == 666 and sum(r <= 2 for r in ridge) == 680, "Ridge-dual ranks")
    require(exceptions == {"NMB": 38}, exceptions)
    print("All 38 exceptions to first place for Ridge-dual involve absolute mean NMB.")
    if args.windows:
        print("\nIntervention | Window | " + " | ".join(SYSTEMS))
        for case, window in product(CASES, WINDOWS):
            values = [window_scores[case, m, window]["nRMSE"] for m in SYSTEMS]
            print(f"{case} | {window} | " + " | ".join(f"{v:.9f}" for v in values))
    if args.appendix:
        keys = ("nRMSE",) + METRICS + POLLUTANTS
        labels = ("nRMSE",) + METRICS + tuple("P90 MAE " + p for p in POLLUTANTS)
        print("\nIntervention | System | " + " | ".join(labels))
        for (case, system), values in combined.items():
            print(f"{case} | {system} | " + " | ".join(f"{values[k]:.3f}" for k in keys))


if __name__ == "__main__":
    main()
