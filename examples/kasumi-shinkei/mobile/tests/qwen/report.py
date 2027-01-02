"""Recompute the original six-item format score and paired decode report."""
import csv
import math
import re
import sys
from pathlib import Path
from statistics import median, mean

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"
expected = ["136","no","righello","Lia","23,5","RAME"]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def answers(name,n):
    lines=(root/(name+".tsv")).read_text(encoding="utf-8").splitlines()
    require(len(lines)==n,name)
    for k,line in enumerate(lines):
        idx,tokens,stop,raw=line.split("\t",3)
        limit=24 if n==6 else 48
        require(int(idx)==k and stop in ("end","cap","no-final") and
                0<=int(tokens)<=limit and (int(tokens)==limit)==(stop=="cap"),name)
        yield stop,raw.replace("\\n","\n").strip()

def score(k,s):
    s=re.sub("[.!]$","",s).strip()
    if k==2: s=re.sub(r"^il\s+","",s,flags=re.I)
    if k==4: s=s.replace(".",",")
    if k==5: return s==expected[k]
    return s.casefold()==expected[k].casefold()

for name in ("q2-ability","q2-think","q4-ability","q4-events-ability","q35-ability","q35-events-ability"):
    results=[stop=="end" and score(k,s) for k,(stop,s) in enumerate(answers(name,6))]
    print(name,sum(results),"/ 6",["pass" if ok else "miss" for ok in results])
for name in ("q2-free","q4-free","q4-events-free","q35-free","q35-events-free"):
    replies=list(answers(name,8))
    def correct(j,stop,s):
        answer=re.sub("[.!]$","",s).strip()
        if j==3: answer=answer.casefold()
        return stop=="end" and answer==["68","3","freddo","no"][j]
    hits=sum(correct(j,stop,s) for j,(stop,s) in enumerate(replies[4:]))
    print(name,hits,"/ 4","capped across all 8",sum(stop=="cap" for stop,s in replies))

def replay(tag,layers,width):
    print("Qwen3.5-4B fused" if tag=="35" else "Qwen3-4B"+tag)
    require((root/f"verify{tag}.txt").read_text().startswith("PASS 6 positions"),"oracle")
    with (root/f"compare{tag}.csv").open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==12 and {(int(r["case"]),int(r["pass"])) for r in rows}==
            {(k,p) for k in range(6) for p in (0,1)},"paired fixture coverage")
    for r in rows:
        require(all(math.isfinite(float(x)) for x in r.values()),"nonfinite")
        require(int(r["steps"])==16 and (int(r["case"])+int(r["pass"]))%2==int(r["first"]),"order")
        require(0<int(r["skipped"])<=(layers-1)*width*16 and 0<=int(r["match"])<=16,"counts")
        require(1440*int(r["skipped"])<=int(r["bytes"])<=2100*int(r["skipped"]),"row size")
        require(all(float(r[m+t])>0 for m in ("dense","events") for t in ("_prompt","_decode")),"duration")
        peer=next(p for p in rows if p["case"]==r["case"] and p["pass"]!=r["pass"])
        for col in ("skipped","bytes","match","nll_dense","nll_events","kl"):
            require(r[col]==peer[col],"replay mismatch")
    unique=[r for r in rows if r["pass"]=="0"]
    print("Top choices",sum(int(r["match"]) for r in unique),"/ 96")
    skip=sum(int(r["skipped"]) for r in unique)/96
    print("Skipped up rows (%)",100*skip/(layers*width),"eligible only",100*skip/((layers-1)*width))
    print("Logical MiB/step",sum(int(r["bytes"]) for r in unique)/96/2**20)
    for key in ("nll_dense","nll_events","kl"):
        print(key,mean(float(r[key]) for r in unique))
    clean=[r for r in rows if int(r["dense_faults"])==int(r["events_faults"])==0]
    print("Clean decode pairs",len(clean))
    for order in ("0","1","both"):
        group=[r for r in clean if order=="both" or r["first"]==order]
        if not group: continue
        for what in ("decode","prompt","total"):
            def elapsed(r,m):
                fields=["prompt","decode"] if what=="total" else [what]
                return sum(float(r[m+"_"+t]) for t in fields)
            changes=[100*(elapsed(r,"events")/elapsed(r,"dense")-1) for r in group]
            print(order,what,"wins",sum(d<0 for d in changes),"/",len(group),"median time change (%)",round(median(changes),2))

    return [[r[k] for k in ("case","pass","steps","skipped","bytes","match","nll_dense","nll_events","kl")] for r in rows]

before=replay("",36,9728)
after=replay("-fused",36,9728)
require(before==after,"changed predictions or omissions after fusion")
replay("35",32,9216)
