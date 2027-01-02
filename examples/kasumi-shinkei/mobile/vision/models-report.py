"""Check the model comparison and print the measurements without grading prose."""
from pathlib import Path
import math
import sys


def read(stem, kind, height, width):
    path = root / f"{stem}-{kind}.tsv"
    rows = [s.split("\t") for s in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != height or any(len(r) != width for r in rows):
        raise ValueError(f"Incomplete trial in {path}")
    return rows


def answers(stem, mode):
    result = []
    count = {"fresh": 3, "short": 3, "solo": 1, "role": 1}.get(mode, 13)
    for i, row in enumerate(read(stem, mode, count, 9)):
        idx, text, cap, inputs, reused, layers, steps, skipped, omitted = row
        if int(idx) != i or not text.strip() or not 0 <= int(reused) < int(inputs):
            raise ValueError(row)
        if i in (0, 9) and int(reused):
            raise ValueError("Expected new chat")
        if mode != "events" and any(map(int, (layers, skipped, omitted))):
            raise ValueError("Unexpected pulse activity")
        if cap == "1":
            print(stem, mode, i, "TOKEN LIMIT")
        result.append(text)
    return result


def timings(stem, kind):
    rows = read(stem, kind, 4, 9)
    if "".join(r[0] for r in rows) != "DEED":
        raise ValueError("Expected replay order DEED")
    for mode, steps, elapsed, first, matches, layers, skip, vocab, faults in rows:
        if int(steps) != 16 or not 0 < float(elapsed) < math.inf or not 0 <= int(matches) <= 16:
            raise ValueError("Unexpected replay")
        if mode == "D" and (int(matches) != 16 or any(map(int, (layers, skip, vocab)))):
            raise ValueError("Dense reference differs")
        if mode == "E" and (int(layers) <= 0 or int(skip) <= 0):
            raise ValueError("Inactive pulse path")
    if any(int(r[-1]) != 0 for r in rows):
        print("Faults or unknown counters. Timings excluded.")
        return
    d1, e1, e2, d2 = [float(r[2]) for r in rows]
    print(f"{kind} D {32/(d1+d2):.2f} tok/s, E {32/(e1+e2):.2f} tok/s")
    print(f"Time E/D {(e1+e2)/(d1+d2)-1:+.1%}, pairs {e1/d1-1:+.1%} and {e2/d2-1:+.1%}")
    totals = [float(r[2])+float(r[3]) for r in rows]
    print(f"With startup {(totals[1]+totals[2])/(totals[0]+totals[3])-1:+.1%}")
    for r in rows[1:3]:
        print(f"E {r[4]}/16, up skipped {int(r[6])/(32*9216*16):.1%}, vocab skipped {int(r[7])/(248320*16):.1%}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in ("q4", "hau", "deck"):
        print(name)
        dense = answers(name, "dense")
        events = answers(name, "events")
        for i, (d, e) in enumerate(zip(dense, events)):
            print(i, d, " | ", e)
        print("Identical replies", sum(d == e for d, e in zip(dense, events)), "/13")
        for mode in ("fresh", "short", "solo", "role"):
            print(mode, answers(name, mode))
        print("Vision", read(name, "photo", 1, 3)[0][0])
        for mode in ("bench", "repeat"):
            timings(name, mode)
