"""Validate the full fixture set before reporting any aggregate."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
def read(name, ids, expected):
    with (root/name).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keyed = {tuple(r[k] for k in ids):r for r in rows}
    if set(keyed)!=expected or len(rows)!=len(keyed):
        raise ValueError(f"{name} has missing, extra or duplicate measurements")
    for row in rows:
        if not all(math.isfinite(float(v)) for k,v in row.items() if k not in ids):
            raise ValueError(f"nonfinite measurement in {name}")
    return keyed

modes = ("F","G","H","P30")
cases = tuple(map(str,range(6)))
replay = read("impulse-replay.csv",["case","mode"],{(k,m) for k in cases for m in modes})
layers = tuple(map(str,range(1,37)))
rest = read("impulse-rest.csv",["layer","rest"],{(k,m) for k in layers for m in ("0","1")})
rates = ("17","30","50","70")
products = read("impulse-products.csv",["profile"],
                {("G",),("H",)} | {(p+r,) for p in ("S","P","B4_","B16_","B256_") for r in rates})
for row in replay.values():
    if (int(row["steps"])!=16 or int(row["total_rows"])!=16*36*9728 or
        not 0<=int(row["match_f"])<=16 or not 0<=int(row["omitted"])<=int(row["total_rows"]) or
        float(row["kl_f_per_token"])<0 or float(row["nll_per_token"])<0):
        raise ValueError("invalid replay")
    if row["mode"]=="F" and (int(row["match_f"])!=16 or int(row["omitted"]) or float(row["kl_f_per_token"])):
        raise ValueError("invalid dense control")
for row in rest.values():
    if (int(row["blocks"])!=76*96 or int(row["total_groups"])!=76*96*32 or
        not 0<=int(row["overflow_blocks"])<=int(row["blocks"]) or
        not 0<=4*int(row["skipped_groups"])<=int(row["silent_lanes"])<=4*int(row["total_groups"])):
        raise ValueError("invalid event counts")

print("mode  skip%    MiB   match/96    NLL     KL(F||mode)")
for mode in modes:
    rows = [replay[k,mode] for k in cases]
    skip = sum(int(r["omitted"]) for r in rows)/96
    match = sum(int(r["match_f"]) for r in rows)
    nll,kl = (mean(float(r[key]) for r in rows) for key in ("nll_per_token","kl_f_per_token"))
    print(f"{mode:4} {100*skip/(36*9728):6.2f} {skip*1440/2**20:7.2f} {match:8d} {nll:10.5f} {kl:10.5f}")

for m in ("0","1"):
    rows = [rest[k,m] for k in layers]
    def ratio(r):
        return 100*int(r["skipped_groups"])/int(r["total_groups"])
    best = sorted(rows,key=ratio,reverse=True)[:5]
    print(f"Rest {m} skipped {mean(map(ratio,rows)):.3f}% across all groups")
    print("Top layers",[(r["layer"],round(ratio(r),2)) for r in best])
    print("Fallback blocks",sum(int(r["overflow_blocks"]) for r in rows))
print("profile  skip%  relative L2%")
for (name,),r in products.items():
    print(f"{name:8} {float(r['skipped_pct']):6.2f} {float(r['relative_l2_pct']):7.2f}")
