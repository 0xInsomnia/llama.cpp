"""Validate the fixed pruning sweep and summarize by prompt and method."""
import csv
import math
import sys
from itertools import product
from statistics import median

modes = "ABCD"
free, scored = range(1, 5), range(1, 7)
rows = {}
with open(sys.argv[1], newline="") as stream:
    for row in csv.DictReader(stream):
        key = (row["type"], int(row["sample"]), row["mode"])
        if key in rows:
            raise ValueError(f"duplicate {key}")
        row["ids"] = [int(x) for x in row["ids"].split()]
        for col in ("pass", "n", "skip3", "skip4"):
            row[col] = int(row[col])
        for col in ("total", "decode", "nll", "klA", "klB"):
            row[col] = float(row[col])
            if not math.isfinite(row[col]):
                raise ValueError(f"nonfinite {key}")
        if len(row["ids"]) != row["n"]+1 or row["n"] < 1:
            raise ValueError(f"length {key}")
        for col in ("skip3", "skip4"):
            if not (0 <= row[col] <= row["n"]*76*32) or (key[2] in "AB" and row[col]):
                raise ValueError(f"invalid skip count {key}")
        rows[key] = row
if set(rows) != set(product(["free"], free, modes)) | set(product(["score"], scored, modes)):
    raise ValueError("unexpected grid")
for kind, samples in (("free", free), ("score", scored)):
    for i in samples:
        a, b, c, d = (rows[kind, i, m] for m in modes)
        if b["ids"] != c["ids"] or c["klB"] != 0 or b["nll"] != c["nll"]:
            raise ValueError("zero skip mismatch")
        if len({x["ids"][0] for x in (a, b, c, d)}) > 1 or len({x["n"] for x in (a,b,c,d)}) > 1:
            raise ValueError("first step or length mismatch")
        if kind == "free" and any(x["n"] != 23 or not 0 < x["decode"] < x["total"] for x in (a,b,c,d)):
            raise ValueError("free timing")
    n = sum(rows[kind, i, "A"]["n"] for i in samples)
    print(kind, "steps", n)
    for m in modes:
        group = [rows[kind, i, m] for i in samples]
        def total(field):
            return sum(r[field] for r in group)
        skip = [round(100*total(k)/(n*76*32), 3) for k in ("skip3","skip4")]
        if kind == "free":
            if sorted(r["pass"] for r in group) != list(free):
                raise ValueError("unbalanced order")
            rel = [100*(r["decode"]/rows[kind,i,"B"]["decode"]-1) for i,r in zip(samples,group)]
            print(m, "skip %", skip, "seconds total/decode", round(total("total"),4),
                  round(total("decode"),4), "median % vs B", round(median(rel),3),
                  "per prompt %", [round(x,2) for x in rel])
        else:
            print(m, "skip %", skip, "mean nll, KL from A, KL from B",
                  *[round(total(k)/n,7) for k in ("nll","klA","klB")])
    for left,right in ("AB","AD","BD","BC"):
        diffs = []
        for i in samples:
            a,b = (rows[kind,i,k]["ids"] for k in (left,right))
            diffs.append([j+1 for j,(x,y) in enumerate(zip(a,b)) if x!=y])
        if kind == "free":
            print(left+right, "first change (0=identical)", [d[0] if d else 0 for d in diffs])
        else:
            print(left+right, "different top choices", sum(map(len,diffs)))
for i in scored:
    a,b,c,d = (rows["score",i,m] for m in modes)
    print("target",i,"n",a["n"],"delta NLL D-B", round((d["nll"]-b["nll"])/b["n"],6))

if len(sys.argv)>2:
    with open(sys.argv[2], newline="") as stream:
        samples = list(csv.DictReader(stream))
    data = {(int(r["layer"]),int(r["token"]),int(r["round"])): r for r in samples}
    steps = range(2,25)
    rounds = range(12)
    if len(samples)!=len(data) or set(data)!=set(product((3,4),steps,rounds)):
        raise ValueError("unexpected kernel timings")
    for layer in (3,4):
        for m in "BCD":
            medians = [median(int(data[layer,t,r][m]) for r in rounds) for t in steps]
            print(layer, m, "mean of medians (us)", round(sum(medians)/len(steps)/1000,3))
            if m=="B":
                base = medians
            else:
                print("delta %",round(100*(sum(medians)/sum(base)-1),3),
                      "wins",sum(x<y for x,y in zip(medians,base)))
