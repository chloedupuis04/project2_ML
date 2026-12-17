"""Collect completed seed runs and summarize their variability."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path('results/tikmix/d14_native_final')


def main():
    rows=[]
    for seed in (42,123):
        p=ROOT/f'seed{seed}'
        if not (p/'eval.json').is_file():
            print(f'Seed {seed}: not evaluated yet'); continue
        ev=json.loads((p/'eval.json').read_text())
        s=json.loads((p/'summary.json').read_text())
        meta=json.loads((p/'base_meta.json').read_text())
        assert meta['user_config']['seed']==seed and meta['step']==4936
        row={'seed':seed,'final_score_pct':100*ev['summary']['final_score'],
             'final_bpb':meta['val_bpb'], 'training_flops':ev['budget']['total_flops'],
             'data_flops_estimate':s['data_flops_estimate'],
             'average_finemath':s['scheduled_average']['finemath'],
             'average_codeparrot':s['scheduled_average']['codeparrot']}
        for k,v in ev['summary']['subsets'].items(): row[k]=100*v['accuracy']
        for step in (494,2471,3459):
            d=json.loads((p/f'decision_{step:06d}.json').read_text())
            row[f'finemath_after_{step}']=d['selected']['finemath']
        rows.append(row); print(f"Seed {seed}: {row['final_score_pct']:.4f}%")
    if not rows: return
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    vals=[r['final_score_pct'] for r in rows]
    agg={'n':len(vals),'mean_pct':statistics.mean(vals), 'sample_sd_pp':statistics.stdev(vals) if len(vals)>1 else None}
    (ROOT/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
    print(json.dumps(agg,indent=2))


if __name__=='__main__': main()
