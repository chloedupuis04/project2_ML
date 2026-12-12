#!/usr/bin/env python3
"""Run from repo root; collects completed evals and base metadata, without torch."""
import csv,json
from pathlib import Path
bundle=Path(__file__).resolve().parent
root=Path('results/tikmix/final_v1')
rows=[]
for r in json.loads((bundle/'manifest.json').read_text()):
    out=root/r['id']; ev=out/'eval.json'; meta=out/'base_meta.json'
    row={k:r[k] for k in ('id','phases','fineweb','finemath','codeparrot')}
    row['status']='missing'
    if meta.exists(): row['base_bpb']=json.loads(meta.read_text()).get('val_bpb');row['status']='base_done'
    if ev.exists():
        e=json.loads(ev.read_text()); s=e['summary']; row['status']='complete';row['score']=s['final_score']
        row.update({k:v['accuracy'] for k,v in s['subsets'].items()});row['flops']=e['budget']['total_flops']
    rows.append(row)
fields=['id','status','phases','fineweb','finemath','codeparrot','base_bpb','score','code/mbpp_easy','code/python_math','math/arithmetic','math/gsm8k_easy','flops']
root.mkdir(parents=True,exist_ok=True)
with (root/'comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
for r in sorted(rows,key=lambda r:r.get('score',-1),reverse=True): print(r['id'],r['status'],f"{100*r['score']:.2f}%" if 'score' in r else '-')
