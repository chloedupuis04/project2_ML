from pathlib import Path
import csv,json
root=Path('results/tikmix/d14_final'); root.mkdir(parents=True,exist_ok=True)
ids=Path('tikmix_d14_bundle/manifest.txt').read_text().splitlines()
rows=[]
for i,name in enumerate(ids):
    d=root/name; p=d/'eval.json'
    r={'id':i,'experiment':name,'status':'missing'}
    if p.is_file():
        a=json.loads(p.read_text()); s=a['summary']; b=a['budget']
        r.update(status='completed',final_score=s['final_score'],code=s['families']['code'],math=s['families']['math'],flops=b['total_flops'],within_budget=b['within_budget'])
        for key,v in s['subsets'].items(): r[key]=v['accuracy']
        for fn,key in [('base_meta.json','base_bpb'),('sft_meta.json','sft_bpb')]:
            if (d/fn).is_file():
                m=json.loads((d/fn).read_text()); r[key]=m['val_bpb']; r[key.replace('bpb','steps')]=m['step']
    rows.append(r)
fields=list(dict.fromkeys(k for r in rows for k in r))
with (root/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
for r in sorted(rows,key=lambda r:r.get('final_score',-1),reverse=True): print(r['id'],r['experiment'],f"{100*r['final_score']:.2f}%" if 'final_score' in r else r['status'])
