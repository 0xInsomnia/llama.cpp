"""Recompute the saved smoke tests. One host run cannot rank phone speed."""
import csv, sys
from pathlib import Path
from statistics import median

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'/'series'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

all_times=[]
for mode in ('dense','events'):
    data=read(mode)
    assert len(data)==12
    pairs=[]
    for i in range(1,7):
        pair={r['kind']:r for r in data if int(r['turn'])==i}
        a,b=pair['cold'],pair['reuse']
        assert a['answer']==b['answer'] and a['input']==b['input']
        assert int(a['reused'])==0 and 0<=int(b['reused'])<int(b['input'])
        if i==1: continue
        assert int(b['reused'])>0
        pairs.append((float(a['first_s']),float(b['first_s']),int(a['faults'])+int(b['faults'])))
    all_times+=pairs
    print(mode,'medians cold / reuse', median(x for x,y,f in pairs),median(y for x,y,f in pairs))
for clean in (False,True):
    times=[(x,y) for x,y,f in all_times if not clean or f==0]
    if times:
        print('clean only' if clean else 'all followups',len(times),'median paired time change %',round(median(100*(y/x-1) for x,y in times),2))
for case in ('bench','reverse'):
    data=read(case)
    assert len(data)==6
    assert all(int(r['steps'])==48 for r in data)
    assert len({(r['rows_skipped'],r['match']) for r in data if r['mode']!='D'})==1
    groups={m:[float(r['decode_s']) for r in data if r['mode']==m] for m in 'DSB'}
    assert all(len(group)==2 for group in groups.values())
    if any(int(r['major_decode'])!=0 for r in data):
        print(case,'faults, excluded')
        continue
    for m in 'SB':
        print(case,m,'time vs dense %',[round(100*(x/y-1),2) for x,y in zip(groups[m],groups['D'])])
    r=next(r for r in data if r['mode']=='B')
    print(case,'up rows skipped %',round(100*int(r['rows_skipped'])/(48*32*9216),2),'matches',r['match'])
