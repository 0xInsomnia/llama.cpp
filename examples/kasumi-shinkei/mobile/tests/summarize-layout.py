"""Validate gate layout replay and live grids. Run with the directory of CSV files."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
LAYERS = (2,3,4)
MIB = 2**20
BASE = 3384192512


def grid(stem, keys, expected):
    with (ROOT / ("layout-"+stem+".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {tuple(r[k] for k in keys.split()):r for r in rows}
    if len(keyed)!=len(rows) or set(keyed)!={tuple(map(str,x)) for x in expected}:
        raise ValueError(f"{stem} missing/duplicate key")
    return keyed


def blocks():
    rows = grid("blocks", "layer set order", product((*LAYERS,36), ("fit","eval"), ("original","learned")))
    counts = [0,0]
    for layer in (*LAYERS,36):
        for split,n in [("fit",16),("eval",96)]:
            pair = [rows[str(layer),split,kind] for kind in ("original","learned")]
            if pair[0]["omitted"]!=pair[1]["omitted"]:
                raise ValueError("mask changed")
            for r in pair:
                if int(r["selected"])!=(layer in LAYERS) or int(r["steps"])!=n:
                    raise ValueError("selection")
                if not 0<=int(r["tail256"])<=int(r["empty256"])<=int(r["omitted"])//256<=n*38:
                    raise ValueError("empty block count")
            if split=="eval":
                vals=[int(r["tail256"]) for r in pair]
                print("layer",layer,"original and learned tail %",*[round(v*100/(n*38),4) for v in vals])
                if layer in LAYERS:
                    counts=[a+b for a,b in zip(counts,vals)]
    print("Selected layers",counts,"of",96*38*len(LAYERS))


def wide():
    rows = grid("wide","layer set order",product(range(1,37),("fit","eval"),("original","learned")))
    totals = [0]*4
    active = []
    for layer in range(1,37):
        raw,ordered = (rows[str(layer),"eval",m] for m in ("original","learned"))
        if any(raw[k]!=ordered[k] for k in ("omitted","ideal256")):
            raise ValueError("order changed skip counts")
        for r in (raw,ordered):
            if not (0<=int(r["tail256"])<=int(r["empty256"])<=int(r["ideal256"])<=96*38):
                raise ValueError("wide grid")
        x = [int(raw["omitted"]),int(raw["tail256"]),int(ordered["tail256"]),int(raw["ideal256"])]
        totals = [a+b for a,b in zip(totals,x)]
        if x[2]:
            active.append(layer)
    print("Wide profile. Nonempty learned suffix on layers",active)
    print("Wide original, learned, ideal MiB avoided at Q6_K prices",
          *[round((totals[0]*1440+k*210*2560)/96/MIB,4) for k in totals[1:]])


def answers():
    keys=list(product(range(1,7), ("A","D6","D8")))
    raw = grid("answers","task mode",keys)
    scored = grid("scored","task mode",keys)
    for mode in ("A","D6","D8"):
        score = 0
        changed = []
        for sample in range(1,7):
            key = str(sample),mode
            sample_ids = raw[key]["ids"].split()
            ref = raw[str(sample),"A"]["ids"].split()
            if not (1<=len(sample_ids)<=24 and sample_ids[0]==ref[0]):
                raise ValueError("answer length or first ID")
            if sample_ids!=ref:
                changed.append(sample)
            ok = int(scored[key]["pass"])
            if ok not in (0,1) or (ok and (len(sample_ids)>=24 or not scored[key]["answer"])):
                raise ValueError("answer score")
            score += ok
        print("Fast",mode,score,"/ 6, differing ID sequences",changed)


def replay(fmt):
    data = grid(fmt+"-block", "layer prompt token", product(LAYERS, range(1,5), range(2,25)))
    for layer in (*LAYERS,0):
        group = [r for r in data.values() if layer in (0,int(r["layer"]))]
        def values(key):
            v = [float(r[key]) for r in group]
            if not all(isfinite(x) and x>0 for x in v):
                raise ValueError(key)
            return v
        print(fmt,layer,"median us A-F",*[round(median(values(m+"_ns"))/1000,2) for m in "ABCDEF"])
        print("median L2 % B/A C/A D/A D/C",*[round(100*median(values(k)),5) for k in ("B_A","C_A","D_A","D_C")])
        for other in "ABCEF":
            ratios = [a/b for a,b in zip(values("D_ns"),values(other+"_ns"))]
            print("D/"+other,"median paired time change %",round(100*(median(ratios)-1),3),
                  "wins",sum(x<1 for x in ratios),"of",len(group))
    return data


def live(fmt):
    specs = {"free":dict.fromkeys(range(1,5),23), "score":dict(enumerate((10,24,6,22,7,19),1)), "long":{5:127}}
    data = grid(fmt, "type sample mode",
                ((k,i,m) for k,v in specs.items() for i,m in product(v,"ABCD")))
    for kind, samples in specs.items():
        n = sum(samples.values())
        for m in "ABCD":
            rows = [data[kind,str(i),m] for i in samples]
            def total(key):
                return sum(float(r[key]) for r in rows)
            changes = []
            for (i,length),r in zip(samples.items(),rows):
                order = ("ABDC","BCAD","CDBA","DACB")[i-1] if kind=="free" else "ABCD"
                if int(r["pass"])!=order.index(m)+1 or int(r["n"])!=length:
                    raise ValueError("run order or length")
                if not all(isfinite(float(r[k])) for k in ("nll","klA","decode","total")):
                    raise ValueError("nonfinite")
                if kind!="score" and not 0<float(r["decode"])<float(r["total"]):
                    raise ValueError("timing")
                if m in "AC" and (int(r["skip"]) or int(r["trim"])):
                    raise ValueError("dense skips")
                if not (0<=int(r["skip"])<=3*length*9728 and 0<=int(r["trim"])<=3*length*38):
                    raise ValueError("sparse counters")
                a,b = (data[kind,str(i),method]["ids"].split() for method in ("A",m))
                if len(a)!=length+1 or len(b)!=length+1 or a[0]!=b[0]:
                    raise ValueError("inconsistent tokens")
                changes.append([j+1 for j,(x,y) in enumerate(zip(a,b)) if x!=y])
            if kind=="score":
                print(fmt,m,"NLL KL",round(total("nll")/n,7),round(total("klA")/n,7),
                      "matches",n-sum(map(len,changes)),"of",n)
                continue
            # One Q6_K block holds 256 codes. Eight Q8_0 blocks hold the same 256.
            block_bytes = 8*34 if fmt=="q8" and m in "CD" else 210
            extra = (block_bytes-210)*2560*38*len(LAYERS)
            up = total("skip")*1440/n
            down = total("trim")*block_bytes*2560/n
            net = up+down-extra
            print(fmt,kind,m,"up %, tail %, up MiB, down MiB, net MiB vs A, net %",
                  *[round(x,4) for x in (100*total("skip")/n/9728/3,100*total("trim")/n/38/3,
                                         up/MIB,down/MIB,net/MIB,100*net/BASE)])
            print("incl prompt, decode, faults",*[round(total(k),5) for k in ("total","decode","faults")],
                  "first change (0=none)",[row[0] if row else 0 for row in changes])
            if m=="D":
                for ref in "ABC":
                    times=[float(data[kind,str(i),ref]["decode"]) for i in samples]
                    print("D vs",ref,"sum time change %",round(100*(total("decode")/sum(times)-1),3),
                          "per prompt %", [round(100*(float(r["decode"])/t-1),3) for r,t in zip(rows,times)])
    return data


if __name__=="__main__":
    blocks()
    wide()
    answers()
    a,b = live("q6"),live("q8")
    for key in a:
        if key[-1] in "AB" and any(a[key][k]!=b[key][k] for k in ("ids","nll","klA","trim","skip")):
            raise ValueError("nonrepeatable controls")
    x,y = replay("q6"),replay("q8")
    if any(x[key]["B_A"]!=y[key]["B_A"] for key in x):
        raise ValueError("inconsistent replay inputs")
    print("PASS")
