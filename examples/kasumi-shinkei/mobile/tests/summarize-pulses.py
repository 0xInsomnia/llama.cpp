"""Validate the paired Fast trials, then report both all and clean triplets."""
import csv
import math
from pathlib import Path
import statistics
import sys

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("pulse-chat.csv")
with source.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
orders = ("ADE", "EDA", "DEA", "AED", "EAD", "DAE")
if len(rows) != 36:
    raise ValueError("two sweeps of six triplets required")
runs = []
for sweep in (0, 1):
    for sample in (range(6) if not sweep else reversed(range(6))):
        run = {}
        for mode in orders[sample][::-1 if sweep else 1]:
            row = rows.pop(0)
            if (int(row["pass"]), int(row["sample"]), row["mode"]) != (sweep, sample, mode):
                raise ValueError("unexpected run order")
            n = int(row["groups_per_layer"])
            a, b = int(row["skip3"]), int(row["skip4"])
            f, t = int(row["faults"]), float(row["decode_s"])
            if n != 31*2432 or f < 0 or t <= 0 or not math.isfinite(t):
                raise ValueError("invalid measurement")
            valid = (0 < a <= n and 0 < b <= n) if mode == "E" else (a == b == 0)
            if not valid:
                raise ValueError("invalid skip counters")
            run[mode] = (t, f, a/n, b/n)
        runs.append(run)
for label, selected in (("all", runs), ("clean", [r for r in runs if all(x[1] == 0 for x in r.values())])):
    if not selected:
        continue
    print(label, len(selected))
    for mode in "ADE":
        total = sum(r[mode][0] for r in selected)
        print(mode, "total seconds", round(total, 4))
    for mode in "AD":
        changes = [100*(r["E"][0]/r[mode][0]-1) for r in selected]
        print("E vs", mode, "median %", round(statistics.median(changes), 3),
              "wins", sum(x < 0 for x in changes))
    a, b = (statistics.mean(r["E"][k] for r in selected) for k in (2, 3))
    saved = 23.75*(a+b)
    original = 2*38*210*2560/2**20
    print("L3, L4 %", round(100*a, 3), round(100*b, 3),
          "MiB skipped vs D", round(saved, 3), "vs A", round(original-(47.5-saved), 3))
