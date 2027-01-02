"""Summarize paired smoke tests without interpreting time on a shared host."""
from pathlib import Path
import csv
expected=['Blu','Rosso','K97','Z42','2','4','3','1 2 5 9']
answers=[]
for mode in ('-1','.12'):
    rows=list(csv.reader(Path('result'+mode).open(),delimiter='\t',quoting=csv.QUOTE_NONE))
    assert len(rows)==len(expected)
    scores=[]
    total=steps=0
    for i,(name,answer,tokens,cap,layers,omitted,n,first,elapsed,faults) in enumerate(rows):
        assert name==(f'fixture{i+1}.ppm' if i<6 else '-')
        assert int(cap) in (0,1) and int(n)==int(tokens)-int(cap)
        assert 0<=int(layers)<=31 and 0<=int(omitted)<=9216*int(n)*int(layers)
        if mode=='-1': assert not int(layers) and not int(omitted)
        total+=int(omitted)
        steps+=int(n)
        scores.append(answer.strip().rstrip('.').casefold()==expected[i].casefold() and not int(cap))
    assert steps and (mode=='-1' or total)
    print(mode, 'images',sum(scores[:6]),'/6 text',sum(scores[6:]),'/2')
    print('skipped',total,'/',steps*32*9216,'%.2f%%'%(100*total/(steps*32*9216)))
    answers.append([(r[1],r[3]) for r in rows])
print('Same answer and stop status',sum(a==b for a,b in zip(*answers)),'/8')
