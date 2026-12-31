"""Summarize the six-prompt temporal replay. Timings are in ns on disk."""
import csv
import sys
from itertools import product
from statistics import median


def load(path, keys, expected):
    result = {}
    with open(path, newline="") as file:
        for record in csv.DictReader(file):
            row = {k: int(v) for k, v in record.items()}
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"{path} duplicate {key}")
            result[key] = row
    if set(result) != set(product(*expected)):
        raise ValueError(f"{path} incomplete or unexpected grid")
    return result


samples, layers, timed = range(1, 7), range(1, 37), (3, 4, 18, 36)
tokens, rounds = range(2, 33), range(10)
data = load(sys.argv[1], ("layer", "sample"), (layers, samples))
if any(r["n"] != 76 * 31 for r in data.values()):
    raise ValueError("unexpected number of blocks")
print("Percentages by layer: active Jaccard, same code, zero4, same4, same4 with signal, extra per-block ceiling, new scale")
for layer in (0, *timed):
    rows = [r for (l, _), r in data.items() if not layer or layer == l]
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    n = total["n"]
    print(layer or "all", *(f"{v*100:.5f}" for v in (
        total["intersection"]/total["union"], total["equal"]/(128*n),
        total["qzero"]/(32*n), total["qsame"]/(32*n),
        (total["qsame"]-total["bothzero"])/(32*n),
        (total["best"]-total["qzero"])/(32*n), total["newscale"]/n)))

methods = ("dense", "all", "zeros", "delta", "hybrid")
for path in sys.argv[2:]:
    bench = load(path, ("layer", "sample", "token", "round"), (timed, samples, tokens, rounds))
    for l, s, r in product(timed, samples, rounds):
        for metric, reference in (("skip_z", "plan_zero"), ("skip_d", "plan_delta")):
            if sum(bench[l, s, t, r][metric] for t in tokens) != data[l, s][reference]:
                raise ValueError("capture and replay disagree")
    print(path, "mean of per-input medians in us:", *methods, "then % change vs grouped dense")
    for layer in (0, *timed):
        keys = list(product((layer,) if layer else timed, samples, tokens))
        means = [sum(median(bench[key+(i,)][m] for i in rounds) for key in keys)
                 / len(keys) / 1000 for m in methods]
        print(layer or "four", *(f"{v:.2f}" for v in means),
              *(f"{100*(v/means[1]-1):+.2f}" for v in means[2:]))
