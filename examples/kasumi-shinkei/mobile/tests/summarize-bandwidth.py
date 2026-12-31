"""Summarize check-bandwidth and both check-shortlist modes. No dependencies."""
import csv
from itertools import product
import math
import statistics
import sys


def load(path):
    with open(path, newline="") as src:
        return list(csv.DictReader(src))


def grid(rows, fields, *ranges):
    data = {tuple(r[k] for k in fields): r for r in rows}
    keys = {tuple(map(str, key)) for key in product(*ranges)}
    if set(data) != keys or len(data) != len(rows):
        raise ValueError(f"duplicate or missing rows in {fields}")
    return data


def total(rows, field):
    values = [float(r[field]) for r in rows]
    if not all(map(math.isfinite, values)):
        raise ValueError(field)
    return sum(values)


def ids(row):
    return [int(i) for i in row["ids"].split()]


def change(a, b):
    return next((i+1 for i,(x,y) in enumerate(zip(ids(a),ids(b))) if x!=y), 0)


def bandwidth(path):
    rows = load(path)
    if len(rows) != 40:
        raise ValueError("expected 40 rows")
    for kind, lengths in (("free", [24]*4), ("score", [11,25,7,23,8,20])):
        subset = [r for r in rows if r["type"] == kind]
        samples = range(1,len(lengths)+1)
        data = grid(subset, ["sample","mode"], samples, "ABCD")
        for m in "ABCD":
            group = [data[str(i),m] for i in samples]
            if any(len(ids(r)) != n or int(r["n"]) != n for r,n in zip(group,lengths)):
                raise ValueError("sequence length")
            if kind=="free":
                if sorted(int(r["pass"]) for r in group) != list(samples):
                    raise ValueError("order")
                print(m, "total, decode, head, faults", *[round(total(group,k),5)
                      for k in ("total","decode","head","faults")],
                      "first difference", [change(data[r["sample"],"A"],r) for r in group])
            else:
                different = sum(a!=b for r in group for a,b in
                                zip(ids(data[r["sample"],"A"]),ids(r)))
                print(m, "NLL, KL", *[round(total(group,k)/sum(lengths),6) for k in ("nll","klA")],
                      "different top choices", different, "max rank", max(int(r["rankA"]) for r in group))


def shortlist(path):
    rows=load(path)
    methods=["q6_K","q4_0","q2_K","q4_K"]
    data=grid(rows, ["input","round","type"], range(1,191), [1,2], methods)
    for m in methods:
        group=[data[str(i),"1",m] for i in range(1,191)]
        for r in group:
            other=data[r["input"],"2",m]
            rank=int(r["rank"])
            if rank < 1 or (rank==1)!=bool(int(r["initial_match"])) or (rank<=64)!=bool(int(r["final_match"])):
                raise ValueError("rank mismatch")
            if any(r[k]!=other[k] for k in ("rank","initial_match","final_match")):
                raise ValueError("nonrepeatable")
        times=[int(r["ns"])/1e6 for r in rows if r["type"]==m]
        print(m,"initial, final, max rank", int(total(group,"initial_match")),
              int(total(group,"final_match")),max(int(r["rank"]) for r in group),
              "median ms", round(statistics.median(times),4))


def live(path):
    rows=load(path)
    data=grid(rows, ["sample","pass"], range(1,5), range(1,5))
    changes=[]
    paired=[]
    for i,order in enumerate(("ABBA","BAAB","ABBA","BAAB"),1):
        block=[data[str(i),str(j)] for j in range(1,5)]
        if "".join(r["mode"] for r in block)!=order or any(len(ids(r))!=24 for r in block):
            raise ValueError("unexpected order or length")
        if ids(block[0])!=ids(block[3]) or ids(block[1])!=ids(block[2]):
            raise ValueError("nonrepeatable")
        changes.append(change(block[0],block[1]))
        for pair in (block[:2],block[2:]):
            a,b=sorted(pair,key=lambda r:r["mode"])
            paired.append(100*(float(b["decode"])/float(a["decode"])-1))
    print("first difference", changes, "median change %",round(statistics.median(paired),3),
          "B wins",sum(x<0 for x in paired),"of",len(paired))
    print("B vs A paired changes %", [round(x,2) for x in paired])
    for field in ("total","decode","head"):
        a,b = ([float(r[field]) for r in rows if r["mode"]==m] for m in "AB")
        if min(a+b)<=0:
            raise ValueError("nonpositive timings")
        if field=="decode":
            by_prompt=[100*(sum(b[i:i+2])/sum(a[i:i+2])-1) for i in range(0,8,2)]
            print("decode change by prompt %", [round(x,3) for x in by_prompt])
        print(field, "change in aggregate %", round(100*(sum(b)/sum(a)-1),3),
              "paired wins",sum(y<x for x,y in zip(a,b)))
    for m in "AB":
        group=[r for r in rows if r["mode"]==m]
        print(m,"total, decode, head, faults, corrections incl repeats",
              *[round(total(group,k),6) for k in ("total","decode","head","faults","corrections")])


if __name__=="__main__":
    if len(sys.argv)!=5:
        raise SystemExit("usage: summarize-bandwidth.py bandwidth.csv shortlist.csv live-q4.csv live-q2.csv")
    for fn,path in zip((bandwidth,shortlist,live,live),sys.argv[1:]):
        print(path)
        fn(path)
