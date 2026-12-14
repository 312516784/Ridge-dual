"""Recompute the three 2023 tables from case-level reductions. Python 3.9+."""
import csv
import hashlib
import json
import math
from datetime import date, timedelta
from itertools import product
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run Python without -O to enable integrity checks.")
ROOT = Path(__file__).resolve().parent
ARMS = ("slice_anchors0", "slice_anchors4", "whole_anchors0", "whole_anchors4")
SPECIES = ("PM2.5", "PM10", "O3", "NO2", "SO2", "CO")
WINDOWS = tuple("12345678")
POST = ("nonnegative_projection", "half_consensus")
PROBES = {f"probe_{i}": m for i, m in enumerate([2,5,8,11], 1)}
START = date(2022,12,31)
DAY = timedelta(days=1)


def read(name, fields, *axes):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {tuple(row[k] for k in fields.split()): row for row in rows}
    assert len(rows) == len(table) and set(table) == set(product(*axes)), name
    return table


def schedule(clock):
    """Rebuild native learning-order digest, including the order within a day."""
    events = []
    for i,h in product(range(336), range(1,31)):
        origin = START + DAY*i
        target = origin + DAY*h
        if target.month in PROBES.values() and 15 <= target.day <= 28:
            continue
        delivery = target if clock == "slice" else origin + DAY*30
        events.append((delivery.toordinal(), origin.toordinal(), h))
    assert len(events) == 8400
    digest = hashlib.sha256()
    for day,origin,h in sorted(events):
        digest.update((json.dumps([origin,h,day], separators=(",",":"))+"\n").encode())
    return len({i[0] for i in events}), digest.hexdigest()


def check_inputs():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, filename = line.split("  ")
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename
    arms = read("arms", "arm", ARMS)
    assert all(v["development_used_2024"] == "True" for v in arms.values())
    cases = read("cases", "window arm", WINDOWS, ARMS)
    held = read("held", "window arm probe", WINDOWS, ARMS, PROBES)
    assert len({r["result_sha256"] for r in cases.values()}) == 32
    schedules = {clock: schedule(clock) for clock in ("slice","whole")}
    for (w,a),r in cases.items():
        clock,capacity = a.split("_anchors")
        assert r["clock"] == clock and r["max_anchors"] == capacity
        assert (r["method"], r["horizon"], r["lag"]) == ("independent","30","0")
        assert (r["discount"], r["ridge"], r["epsilon"]) == ("0.98","1.0","0.001")
        assert (r["weighted"], r["optimize"], r["validation"]) == ("False","True","False")
        assert r["fit_through"] == str(START)
        assert (int(r["feedback_days"]),r["native_learning_order_sha256"]) == schedules[clock]
        assert r["native_observation_calls"] == "10080" and r["learnable_targets"] == "8400"
        assert r["excluded_probe_targets"] == "1680"
        assert r["held_targets_in_native_learner"] == r["unreleased_targets_delivered"] == "0"
        assert 0 <= int(r["accepted"]) <= int(r["attempts"])
        seals = [START + DAY*(90*i-1) for i in range(1,int(capacity)+1)]
        assert r["seals"] == "|".join(map(str,seals))
        assert int(r["checks"]) == sum((date(2023,12,31)-d).days+1 for d in seals)*6
        assert 0 <= float(r["max_excess"]) <= 1e-9
        assert (int(r["attempts"]) > 0) == (capacity == "4")
        for field in ("checkpoint","training_receipt","training_protocol","registry","preflight",
                      "causal_history","physical_input_cube","driver","pilot"):
            k = field + "_sha256"
            assert r[k] == cases[w,ARMS[0]][k]
        for p,m in PROBES.items():
            row = held[w,a,p]
            assert (row["first"],row["last"]) == (str(date(2023,m,15)),str(date(2023,m,28)))
            assert row["drain"] == str(date(2023,m,28)+29*DAY)
            assert row["pairs"] == "420" and int(row["rows_per_channel"]) == 420*int(r["cells"])
            assert row["addresses_labels_sha256"] == held[w,ARMS[0],p]["addresses_labels_sha256"]
            assert row["drain_moments_sha256"] == row["end_moments_sha256"]
    for arm in ARMS:
        rows = [cases[w,arm] for w in WINDOWS]
        print(arm, "feedback days", rows[0]["feedback_days"], "dual accepts/attempts",
              sum(int(r["accepted"]) for r in rows), "/", sum(int(r["attempts"]) for r in rows))


def compare(label,computed,expected):
    shown = [round(v,3) for v in computed]
    print(label, " ".join(f"{v:.6f}" for v in computed))
    assert shown == expected, (label,shown,expected)


def calculate():
    # Published three-decimal entries serve only as targets in compare().
    forward = read("forward","window arm readout species", WINDOWS, ARMS, POST, SPECIES)
    readouts = read("readouts","window arm probe species", WINDOWS, ARMS, PROBES, SPECIES)
    for (w,a,t,c),r in forward.items():
        assert r["warm_sd"] == forward[w,ARMS[0],POST[0],c]["warm_sd"]
        assert math.isclose(math.sqrt(float(r["mse"])), float(r["rmse"]), rel_tol=1e-12)
    def avg(fn):
        return math.fsum(fn(w,c) for w,c in product(WINDOWS,SPECIES))/48
    scores = {}
    for a,expected in zip(ARMS,[[.685,.681],[.689,.685],[.683,.680],[.693,.689]]):
        scores[a] = [avg(lambda w,c: float(forward[w,a,t,c]["rmse"]) /
                         float(forward[w,a,t,c]["warm_sd"])) for t in POST]
        compare("Forward "+a,scores[a],expected)
    for i in (0,2):
        print(ARMS[i].split("_")[0], "half change",scores[ARMS[i+1]][1]-scores[ARMS[i]][1])
    targets = [
        [[507.765,507.765,501.001,501.001],[579.817,531.871,571.572,514.895],
         [72.052,24.106,-47.946,70.571,13.895,-56.677]],
        [[325.841,327.771,316.049,324.242],[368.859,326.816,359.063,324.916],
         [43.018,-.955,-43.974,43.014,.674,-42.340]],
        [[201.780,213.408,201.062,224.401],[211.704,214.534,205.177,224.561],
         [9.924,1.126,-8.798,4.115,.160,-3.955]],
        [[501.574,482.378,499.658,470.631],[502.802,482.430,498.717,470.823],
         [1.228,.053,-1.176,-.942,.192,1.134]]]
    lower,final = [],[]
    for p,(drain,end,drift) in zip(PROBES,targets):
        x,y = [[1000*avg(lambda w,c: float(readouts[w,a,p,c][k])) for a in ARMS]
               for k in ("drain_mse","end_mse")]
        compare(p+" drain",x,drain)
        compare(p+" end",y,end)
        d = [b-a for a,b in zip(x,y)]
        compare(p+" drift",[v for i in (0,2) for v in (d[i],d[i+1],d[i+1]-d[i])],drift)
        for i in (0,2):
            lower.append(d[i+1] < d[i])
            final.append(y[i+1] < y[i])
            if p == "probe_1":
                print("February reduction (%)",100*(1-d[i+1]/d[i]))
    assert lower == [True]*7+[False] and sum(final) == 6
    print("PASS: 64 displayed values. Lower signed drift",sum(lower),"/ 8. Lower year-end loss",sum(final),"/ 8.")


if __name__ == "__main__":
    check_inputs()
    calculate()

