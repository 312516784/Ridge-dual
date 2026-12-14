"""Recalculate both clean 2024 roster tables and all 27 rank sums."""
import csv
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent / "diagnostics"
SPECIES = "PM2.5 PM10 O3 NO2 SO2 CO".split()
METRICS = "MSE RMSE MAE MAPE WAPE NMB R2 CORR IOA PSNR SSIM".split()
WINDOWS = {
    "Mountains": "sw/NorthWest", "Basin": "sw/NorthEast",
    "Plateau": "sw/SouthWest", "River valley": "sw/SouthEast",
    "Alluvial plain": "east/NorthWest", "Coast": "east/NorthEast",
    "Lakes": "east/SouthWest", "Coastal cities": "east/SouthEast",
}
LABELS = {
    "Air-DualODE": "Air-DualODE grid", "MGSFormer": "MGSFformer",
    "AirGPT": "AirGPT reconstruction", "KSTGCN": "KST-GCN",
    "TopoFlow": "TopoFlow proxy", "adaptz": "ADAPT-Z", "cosa": "COSA",
    "stbp": "STBP", "ridge_dual": "Ridge-dual",
}
# Each target row contains the scorer key, sum of 88 ranks and the two
# published rows in order (nRMSE, followed by the eleven METRICS).
REFERENCE = """
ridge_dual 179 0.602 176.181 9.313 6.473 17.262 18.455 1.450 0.430 0.661 0.781 33.600 0.927
CauAir 344 0.633 188.442 9.678 6.730 17.924 19.413 1.751 0.361 0.634 0.749 33.060 0.914
STKGformer-CHAP 450 0.645 195.693 9.873 6.912 18.175 19.899 0.263 0.348 0.614 0.724 32.912 0.915
SimpleCNN 686 0.649 200.634 10.009 7.072 19.164 20.180 2.043 0.343 0.598 0.726 32.814 0.906
PatchTST 950 0.661 214.663 10.317 7.331 19.903 20.836 2.079 0.325 0.573 0.708 32.649 0.910
STTRE 942 0.662 207.348 10.192 7.155 18.719 20.549 -0.364 0.321 0.596 0.701 32.619 0.900
PredFormer 978 0.666 208.363 10.235 7.204 18.871 20.668 -0.524 0.317 0.575 0.703 32.627 0.910
ClimaX 794 0.667 201.478 10.060 7.050 18.759 20.653 1.267 0.291 0.597 0.717 32.593 0.906
MGSFormer 831 0.674 224.843 10.577 7.401 19.121 20.704 -0.203 0.307 0.578 0.734 32.781 0.911
Air-DualODE 1063 0.674 210.986 10.267 7.296 19.803 20.988 1.204 0.288 0.570 0.700 32.407 0.908
Time-LLM 1103 0.678 224.153 10.586 7.468 19.590 21.020 0.131 0.299 0.560 0.713 32.597 0.908
AirGPT 1225 0.681 215.767 10.427 7.432 19.978 21.567 -0.667 0.275 0.566 0.687 32.260 0.905
iTransformer 1026 0.682 229.889 10.703 7.464 19.134 20.902 -1.058 0.290 0.567 0.726 32.736 0.910
EncDecRNN 1017 0.683 200.374 10.063 7.079 19.249 21.198 1.112 0.236 0.573 0.695 32.197 0.908
AirDDE 1259 0.687 208.875 10.264 7.246 19.877 21.448 2.985 0.231 0.567 0.698 32.169 0.895
TopoFlow 1078 0.687 210.118 10.321 7.234 19.137 21.294 0.341 0.254 0.577 0.696 32.381 0.910
TimeMixer 1347 0.690 237.438 10.834 7.723 21.407 22.041 2.190 0.267 0.534 0.633 32.118 0.904
PredRNN++ 1220 0.692 205.296 10.235 7.186 19.536 21.372 2.236 0.221 0.566 0.704 32.125 0.894
ConvLSTM 1465 0.702 210.730 10.419 7.376 20.459 22.028 3.797 0.206 0.560 0.699 31.970 0.892
SimVP 1837 0.745 255.730 11.260 8.179 22.531 24.004 2.142 0.120 0.453 0.587 31.122 0.896
adaptz 1816 0.746 262.956 11.476 8.231 22.288 23.435 0.791 0.138 0.489 0.675 31.657 0.895
Earthformer 1934 0.753 266.209 11.520 8.296 22.301 24.196 0.292 0.100 0.437 0.582 31.232 0.888
UniST 1695 0.798 328.952 12.659 8.487 21.256 23.713 -0.575 0.015 0.525 0.713 31.661 0.892
KSTGCN 1881 0.802 307.098 12.355 8.490 22.538 24.220 3.312 -0.024 0.526 0.706 31.441 0.891
SwinLSTM 2192 0.830 318.713 12.723 9.602 27.997 27.835 3.176 -0.062 0.059 0.198 30.144 0.878
cosa 2183 0.845 383.832 13.287 9.905 27.660 27.703 6.964 -0.106 0.478 0.638 30.545 0.883
stbp 1769 1.419 1308.500 20.783 7.793 20.289 22.396 -1.089 -5.319 0.378 0.504 31.242 0.884
"""
EXPECTED = {s: (int(rank), values) for s, rank, *values in
            (line.split() for line in REFERENCE.strip().splitlines())}


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path, *keys):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            require(key not in rows, f"Duplicate {key} in {path.name}")
            rows[key] = row
    return rows


def check(actual, expected, label):
    require(isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-13),
            f"{label} differs: {actual} vs {expected}")


def loss(metric, value):
    if metric == "NMB":
        return abs(value)
    if metric in ("R2", "CORR", "IOA", "PSNR", "SSIM"):
        return -value
    return value


def main():
    rows = load(HERE / "normalized.csv", "window", "system")
    scores = load(DIAG / "window_scores.csv", "window", "system")
    scales = load(DIAG / "scales.csv", "label", "species")
    require(len(EXPECTED) == 27 and len(WINDOWS) == 8, "Reference dimensions")
    require(set(rows) == set(scores) == {(w, s) for w in WINDOWS for s in EXPECTED},
            "Incomplete or unexpected roster")
    require(set(scales) == {(w, c) for w in WINDOWS for c in SPECIES}, "Scale keys")
    sd = {key: float(row["warm_sd"]) for key, row in scales.items()}
    require(all(isfinite(x) and x > 0 for x in sd.values()), "Invalid warm SD")

    nrmse, counts, ranks = {}, {}, {s: [] for s in EXPECTED}
    for (w, s), row in rows.items():
        tag = f"{w} / {s}"
        require(row["method"] == LABELS.get(s, s) and row["region"] == WINDOWS[w], tag)
        n = int(row["pairs_per_species"])
        require(n > 0 and n % (337 * 30) == 0 and counts.setdefault(w, n) == n, tag)
        errors = {c: float(row["RMSE_" + c]) for c in SPECIES}
        require(all(isfinite(x) and x >= 0 for x in errors.values()), tag)
        nrmse[w, s] = fmean(errors[c] / sd[w, c] for c in SPECIES)
        check(nrmse[w, s], float(row["nRMSE"]), tag + " nRMSE")
        check(fmean(errors.values()), float(scores[w, s]["RMSE"]), tag + " RMSE")
        check(fmean(x*x for x in errors.values()), float(scores[w, s]["MSE"]), tag + " MSE")
    require(sum(counts.values()) * 6 == 6810904800, "Total forecast-target pairs")

    for w in WINDOWS:
        for metric in METRICS:
            values = {s: loss(metric, float(scores[w, s][metric])) for s in EXPECTED}
            require(all(map(isfinite, values.values())), f"Invalid {w} {metric}")
            for s, value in values.items():
                ranks[s].append(1 + sum(x < value - 1e-12 for x in values.values()))

    means = {s: fmean(nrmse[w, s] for w in WINDOWS) for s in EXPECTED}
    order = sorted(means, key=means.get)
    require(order == list(EXPECTED), "Order by unrounded nRMSE")
    for s in order:
        totals = [means[s]] + [fmean(float(scores[w, s][m]) for w in WINDOWS) for m in METRICS]
        rank_sum, targets = EXPECTED[s]
        require(len(ranks[s]) == 88 and sum(ranks[s]) == rank_sum, f"{s} rank sum")
        for metric, x, printed in zip(["nRMSE"] + METRICS, totals, targets, strict=True):
            require(f"{x:.3f}" == printed, f"{s} {metric}: {x} vs {printed}")
        print(f"{LABELS.get(s, s):24s}  nRMSE {means[s]:.9f}  mean rank {fmean(ranks[s]):.6f}")
    rd = ranks["ridge_dual"]
    require(rd.count(1) == 78 and sum(x <= 2 for x in rd) == 79, "Rank counts")
    # Check the archived source identifiers and full precision of the extract.
    data = (HERE / "normalized.csv").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == "9e1b3850d5c3a4385ebbeaed30fff8dc82faa5cfc631665538bc9c6e65e79771",
            "The normalized.csv extract changed")
    print("Verified 216 window scores, 324 published values and 27 rank sums.")


if __name__ == "__main__":
    main()

