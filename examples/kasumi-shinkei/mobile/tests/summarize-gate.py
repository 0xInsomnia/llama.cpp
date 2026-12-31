"""Validate the FFN study grid and summarize timings, row skips and accuracy."""
import csv
from itertools import product
from math import isfinite
from statistics import median
import sys


def load(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def grid(rows, keys, *values):
    data = {tuple(r[k] for k in keys):r for r in rows}
    expected = {tuple(map(str,x)) for x in product(*values)}
    if len(rows)!=len(data) or set(data)!=expected:
        raise ValueError(f"{keys} missing/duplicate data")
    return data


def aggregate(rows, name):
    v = [float(r[name]) for r in rows]
    if not all(map(isfinite, v)):
        raise ValueError(name)
    return sum(v)


def signals(path, counts):
    layers = range(1,37)
    cal = grid(load(path), ["level","layer"], [1,2], layers)
    zero = grid(load(counts), ["mode","layer"], "CDMZ", layers)
    few = [l for l in layers if float(cal["1",str(l)]["calibration_pct"])>=20]
    print("Selected layers",few)
    for m in "CDMZ":
        active = few if m=="C" else layers
        group = [zero[m,str(i)] for i in active]
        nblocks = aggregate(group,"blocks")
        if nblocks!=len(active)*96*38:
            raise ValueError("unexpected capture size")
        if m in "MZ" and aggregate(group,"changed_blocks"):
            raise ValueError("zero oracle mismatch")
        if m in "CD":
            rows = [cal["1" if m=="C" else "2",str(i)] for i in active]
            print(m,"mean relative L2 %",round(aggregate(rows,"error_pct")/len(rows),5))
        print(m,"omitted %, changed codes %, changed blocks %, changed vectors %",
              *[round(100*aggregate(group,k)/denom,5) for k,denom in (
                  ("omitted",256*nblocks),("changed_codes",256*nblocks),
                  ("changed_blocks",nblocks),("changed_vectors",len(active)*96))])
    return len(few)


def summarize(rows, kind, selected):
    samples, lengths, methods = {
        "free": (range(1,5),[23]*4,"ABCD"),
        "score": (range(1,7),[10,24,6,22,7,19],"ABCD"),
        "long": ([5],[127],"ACD"),
    }[kind]
    data = grid([r for r in rows if r["type"]==kind], ["sample","mode"], samples, methods)
    n = sum(lengths)
    if "B" in methods:
        for i in samples:
            a,b = data[str(i),"A"], data[str(i),"B"]
            if a["ids"]!=b["ids"] or a["nll"]!=b["nll"] or float(b["klA"])!=0:
                raise ValueError("dense control mismatch")
    for m in methods:
        group = [data[str(i),m] for i in samples]
        sk = aggregate(group,"skip")
        tr = aggregate(group,"trim")
        if m in "AB" and sk:
            raise ValueError("dense skipped rows")
        for r,steps in zip(group,lengths):
            if int(r["n"])!=steps or len(r["ids"].split())!=steps+1:
                raise ValueError("token length")
            if not 0<=int(r["skip"])<=steps*9728*(selected if m=="C" else 36):
                raise ValueError("skipped rows")
            if not 0<=int(r["trim"])<=steps*38:
                raise ValueError("trimmed blocks")
        # A Q4_K row is ten 144-byte blocks. A Q6_K block is 210 bytes.
        up = sk*1440/n/2**20
        down = tr*210*2560/n/2**20
        print(kind,m,"row % across all 36, up MiB, down MiB, total MiB, matrix %",
              *[round(v,5) for v in (100*sk/n/9728/36,up,down,up+down,
                                      100*(up+down)*2**20/3384192512)])
        diffs = []
        for i in samples:
            aa,bb = (data[str(i),q]["ids"].split() for q in ("A",m))
            diffs.append([k+1 for k,(a,b) in enumerate(zip(aa,bb)) if a!=b])
            if 1 in diffs[-1]:
                raise ValueError("first token")
        if kind=="score":
            print("mean NLL and KL",*[round(aggregate(group,f)/n,7) for f in ("nll","klA")],
                  "changed top choices", sum(map(len,diffs)), "of", n)
        else:
            if kind=="free" and sorted(int(r["pass"]) for r in group)!=list(samples):
                raise ValueError("order")
            paired = [100*(float(data[str(i),m]["decode"])/float(data[str(i),"A"]["decode"])-1)
                      for i in samples]
            print("first change (0=none)",[d[0] if d else 0 for d in diffs],
                  "seconds incl prompt, decode, faults",
                  *[round(aggregate(group,f),5) for f in ("total","decode","faults")],
                  "paired %", [round(x,3) for x in paired],"median",round(median(paired),3))


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: summarize-gate.py calibration.csv zeros.csv runs.csv")
    selected = signals(sys.argv[1],sys.argv[2])
    rows = load(sys.argv[3])
    if len(rows)!=43:
        raise ValueError("expected 43 runs")
    for kind in ("free","score","long"):
        summarize(rows,kind,selected)
