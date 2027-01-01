#!/usr/bin/env python3
"""Check the alternating two-pass adaptive attention replay and summarize paired times. Use --prompt for 4 vs 8/4/2."""
import csv
import math
from pathlib import Path
import statistics
import sys


def load(path, reverse, sequences, modes):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 20:
        raise ValueError(f"{path} expected 20 rows")
    pairs = []
    reused = 0
    for turn, length in enumerate((33, 38, 26, 38, 25, 36, 76, 33, 38, 26), 1):
        if turn == 10:
            reused = 0
        prompt = reused + length
        first = modes[int(bool(turn % 2) != reverse)]
        pair = {}
        for mode in modes:
            unit = 2 if mode == '8' else 4
            row = rows.pop(0)
            fields = ('turn', 'reused', 'prompt', 'prefill', 'generated')
            if (row['first'] != first or row['mode'] != mode or
                    tuple(int(row[x]) for x in fields) != (turn, reused, prompt, unit*((length-1)//unit), 16)):
                raise ValueError(f"Bad replay sequence at turn {turn}")
            ids = tuple(map(int, row['ids'].split()))
            if len(ids) != 16 or any(i < 0 or i >= 151936 for i in ids) or sequences.setdefault(turn, ids) != ids:
                raise ValueError(f"Token mismatch at turn {turn}")
            times = {key: float(row[key]) for key in ('initial', 'decode', 'total')}
            if (not all(math.isfinite(x) and x > 0 for x in times.values()) or
                    not math.isclose(times['initial'] + times['decode'], times['total'], abs_tol=1e-8)):
                raise ValueError('Bad timing')
            times['faults'] = int(row['faults'])
            if times['faults'] < 0:
                raise ValueError('Bad fault count')
            pair[mode] = times
        pairs.append(pair)
        reused = prompt + 15
    return pairs


def summarize(label, pairs, modes):
    if not pairs:
        return
    print(label, len(pairs), "pairs")
    for key in ('initial', 'decode', 'total'):
        c = [row[modes[0]][key] for row in pairs]
        d = [row[modes[1]][key] for row in pairs]
        changes = [100*(y/x-1) for x, y in zip(c, d)]
        print(f"{key} {modes[0]} {sum(c):.4f} s, {modes[1]} {sum(d):.4f} s, change {100*(sum(d)/sum(c)-1):+.2f}%, "
              f"median {statistics.median(changes):+.2f}%, {modes[1]} shorter {sum(x < 0 for x in changes)}")


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    prompt = sys.argv[1:2] == ['--prompt']
    modes, name = ('48', 'prompt') if prompt else ('CD', 'adaptive')
    paths = sys.argv[2 if prompt else 1:] or [here / f'{name}-live.csv', here / f'{name}-reverse.csv']
    if len(paths) != 2:
        raise SystemExit('Supply forward and reverse CSVs')
    seq = {}
    a = load(paths[0], False, seq, modes)
    b = load(paths[1], True, seq, modes)
    print("PASS 160 output IDs per sweep and mode")
    summarize('Forward', a, modes)
    summarize('Reverse', b, modes)
    summarize('All', a+b, modes)
    summarize('Zero major faults', [p for p in a+b if not any(r['faults'] for r in p.values())], modes)
    summarize('Crossing or above local threshold', a[1:9]+b[1:9], modes)
    summarize('Below both thresholds', [a[0], a[9], b[0], b[9]], modes)
