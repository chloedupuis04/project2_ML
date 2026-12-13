#!/usr/bin/env python3
"""Collect the corrected SFT campaign without changing final_v1."""
import csv,json
from pathlib import Path
bundle=Path(__file__).resolve().parent
root=Path('results/tikmix/final_sft8')
rows=[]
for i,id in enumerate((bundle/'manifest.tsv').read_text().splitlines()+['2d_free_matched_static']):
    out=root/id; ev=out/'eval.json'; base=out/'base_meta.json'; sft=out/'sft_meta.json'
    r={'index':i,'id':id,'status':'missing'}
    if base.exists():
        m=json.loads(base.read_text()); r.update(m.get('mixture',{})); r.update(base_bpb=m['val_bpb'],status='base_done')
    if sft.exists():
        m=json.loads(sft.read_text()); r.update(sft_steps=m['step'],sft_mixture=m['user_config']['mixture'],status='sft_done')
    if ev.exists():
        e=json.loads(ev.read_text()); s=e['summary']; r.update(score=s['final_score'],status='complete',flops=e['budget']['total_flops']); r.update({k:v['accuracy'] for k,v in s['subsets'].items()})
    rows.append(r)
fields=['index','id','status','fineweb','finemath','codeparrot','base_bpb','sft_steps','sft_mixture','score','code/mbpp_easy','code/python_math','math/arithmetic','math/gsm8k_easy','flops']
root.mkdir(parents=True,exist_ok=True)
with (root/'comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
for r in sorted(rows,key=lambda r:r.get('score',-1),reverse=True): print(r['index'],r['id'],r['status'],f"{100*r['score']:.2f}%" if 'score' in r else '-')
