#!/usr/bin/env python3
"""Check run order, token parity, timings and page faults in complete pairs of sweeps."""
import csv
from itertools import permutations
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
SAMPLES = (33, 38, 26, 38, 25, 36, 76, 157)
ORDER = list(permutations("ABC")) + [tuple("ABC")] * 2
FIELDS = ("initial", "decode", "total")


def read(path, reverse, ids):
    with open(path, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 24:
        raise ValueError(f"{path} expected 8 complete triples")
    grouped = []
    for sample, prompt in enumerate(SAMPLES, 1):
        order = ORDER[sample-1][::-1] if reverse else ORDER[sample-1]
        triple = {}
        for step, mode in enumerate(order, 1):
            row = rows[3*(sample-1) + step-1]
            n = 24 if sample <= 6 else 80 if sample == 7 else 8
            prefill = 0 if sample == 8 else (prompt-1)//4*4
            expected = (sample, step, prompt, prefill, n)
            actual = tuple(int(row[k]) for k in ("sample", "pass", "prompt", "prefill", "generated"))
            prefix = f"{path} sample {sample} pass {step}"
            if row["mode"] != mode or expected != actual:
                raise ValueError(prefix + " order, prompt, prefill or length mismatch")
            seq = tuple(map(int, row["ids"].split()))
            if len(seq) != n or any(v < 0 or v >= 151936 for v in seq) or ids.setdefault(sample, seq) != seq:
                raise ValueError(prefix + " invalid or different token IDs")
            t = {name: float(row[name]) for name in FIELDS}
            if not all(math.isfinite(x) and x > 0 for x in t.values()) or not math.isclose(
                    t["initial"] + t["decode"], t["total"], abs_tol=1e-8):
                raise ValueError(prefix + " inconsistent time")
            t["faults"] = int(row["faults"])
            if t["faults"] < 0:
                raise ValueError(prefix + " invalid fault count")
            triple[mode] = t
        grouped.append(triple)
    return grouped


def summary(label, triples):
    print(f"{label} ({len(triples)} paired runs)")
    for mode in "ABC":
        stats = []
        for field in FIELDS:
            a = [row["A"][field] for row in triples]
            b = [row[mode][field] for row in triples]
            stats.append(f"{field} {sum(b):.4f}s ({100*(sum(b)/sum(a)-1):+.2f}%)")
            if mode != "A":
                delta = [100*(y/x-1) for x, y in zip(a, b)]
                stats[-1] += f" median {statistics.median(delta):+.2f}% wins {sum(d<0 for d in delta)}"
        faults = sum(row[mode]["faults"] for row in triples)
        print(mode, " | ".join(stats), "major faults", faults)


def earlier():
    """Only timings survived for the first two sweeps. Never impute IDs."""
    with open(HERE / "window-early.csv", newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 48:
        raise ValueError("Incomplete early sweeps")
    groups = []
    for sweep in (1, 2):
        group = []
        for sample, order in enumerate(ORDER, 1):
            triple = {}
            for mode in order if sweep == 1 else reversed(order):
                row = rows.pop(0)
                if (int(row["sweep"]), int(row["sample"]), row["mode"]) != (sweep, sample, mode):
                    raise ValueError("Wrong order in early timings")
                t = dict(initial=float(row["initial"]), decode=float(row["decode"]), faults=int(row["faults"]))
                t["total"] = t["initial"] + t["decode"]
                if not all(math.isfinite(t[k]) and t[k] > 0 for k in FIELDS) or t["faults"] < 0:
                    raise ValueError("Invalid early measurement")
                triple[mode] = t
            group.append(triple)
        groups.append(group)
    return groups


def main(args):
    paths = args or [HERE / "window-live.csv", HERE / "window-reverse.csv"]
    if len(paths) % 2:
        raise ValueError("Supply forward and reverse CSVs in pairs")
    ids = {}
    groups = [read(path, i % 2, ids) for i, path in enumerate(paths)]
    print(f"PASS token IDs across all modes, {sum(map(len, ids.values()))} positions per sweep")
    for path, group in zip(paths, groups):
        summary(Path(path).name, group[:6])
    if not args:
        original = earlier()
        for i, group in enumerate(original, 1):
            summary(f"Early sweep {i}, timings only", group[:6])
        summary("Repeat sweeps only", [t for g in groups for t in g[:6]])
        groups = original + groups
    short = [t for group in groups for t in group[:6]]
    summary("Short prompts", short)
    clean = [t for t in short if all(v["faults"] == 0 for v in t.values())]
    if clean and len(clean) < len(short):
        summary("Short prompts with zero major faults for all three modes", clean)
    summary("Long prompt", [g[6] for g in groups])
    summary("Continuation", [g[7] for g in groups])
    summary("All samples", [t for g in groups for t in g])


if __name__ == "__main__":
    main(sys.argv[1:])
