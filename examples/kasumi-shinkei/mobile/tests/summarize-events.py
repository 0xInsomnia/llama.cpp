"""Summarize paired times. Count unique targets once for agreement and scores."""
import csv
from itertools import permutations
import math
from pathlib import Path
from statistics import median
import sys

path = sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('gate-events.csv')
with open(path, newline='') as inp:
    rows = list(csv.DictReader(inp))
grid = {(int(r['pass']), int(r['sample']), r['mode']): r for r in rows}
assert len(rows) == len(grid) == 36
orders = set(permutations('AFG'))
for p in range(2):
    schedule = [tuple(r['mode'] for r in rows if int(r['pass'])==p and int(r['sample'])==s) for s in range(6)]
    assert set(schedule)==orders
    if p:
        assert schedule==[seq[::-1] for seq in forward]
    else:
        forward = schedule
for (p,s,m),r in grid.items():
    assert int(r['total_rows']) == 31*36*9728
    assert (0<int(r['omitted'])<int(r['total_rows'])) if m=='G' else int(r['omitted'])==0
    assert all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ('decode_s','initial_s','nll'))
    assert int(r['faults'])>=0
    for k in ('omitted','nll','kl_a','match_a','match_f'):
        assert grid[0,s,m][k]==r[k]
for m in 'AFG':
    sums = lambda k: sum(float(grid[0,s,m][k]) for s in range(6))
    print(m, 'agree A/F',int(sums('match_a')),int(sums('match_f')), 'of 192',
          'NLL %.5f KL %.5f'%(sums('nll')/192,sums('kl_a')/192),
          'skipped %.3f%% %.2f MiB'%(100*sums('omitted')/sums('total_rows'),sums('omitted')*1440/2**20/186))
pairs = [(p,s) for p in range(2) for s in range(6)]
clean = [(p,s) for p,s in pairs if all(int(grid[p,s,m]['faults'])==0 for m in 'AFG')]
for name,keys in [('forward',pairs[:6]),('reverse',pairs[6:]),('all',pairs),('clean',clean)]:
    if not keys:
        continue
    print(name,len(keys))
    for k in ('decode_s','initial_s'):
        values = {m:[float(grid[p,s,m][k]) for p,s in keys] for m in 'AFG'}
        print(k,'sums A F G',*(round(sum(values[m]),3) for m in 'AFG'))
        for m,b in ('FA','GA','GF'):
            times = [a/t for a,t in zip(values[m],values[b])]
            print(m,b,'median time %+.2f%%, throughput %+.2f%%, faster %d/%d'%(
                100*(median(times)-1),100*(median(1/t for t in times)-1),sum(t<1 for t in times),len(times)))
