"""Export the public Shinkei prompts verbatim, keeping the original order."""
from pathlib import Path
import re, json, sys

root=Path(__file__).resolve().parents[1]
free=(root/'CheckImpulseItalian.java').read_text(encoding="utf-8").split('case "tone":')[1].split('if (!tone')[0]
cases=re.findall(r'^\s+"(.+?)"[,}]',free,re.M)
fixed=(root/'CheckPulseInputs.java').read_text(encoding="utf-8")
pairs=[json.loads('['+s+']') for s in re.findall(r'^\s*\{(".+?")\}',fixed,re.M)]
if len(cases)!=8 or len(pairs)!=6:
    raise ValueError("fixture changed")
if sys.argv[1]=='free':
    for q in cases: print(q)
elif sys.argv[1]=='fixed':
    for q,a in pairs: print(q+'\t'+a.replace('\n','\\n'))
elif sys.argv[1]=='ability':
    tasks=(root.parents[0]/'Ability.java').read_text(encoding="utf-8")
    questions=re.findall(r'^\s*\{"[^"]+","([^"]+)","[^"]+"\}',tasks,re.M)
    if len(questions)!=6: raise ValueError('ability fixture changed')
    for q in questions: print(q)
else: raise ValueError('free, ability or fixed')
