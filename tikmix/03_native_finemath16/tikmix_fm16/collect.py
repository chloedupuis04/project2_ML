"""Collect available completed evaluation results without opening model weights."""
import csv
import json
from pathlib import Path

root=Path("results/tikmix/d14_fm16")
rows=[]
for run in ("A","B","C","static"):
    d=root/run
    p=d/"eval.json"
    if not (d/"completed.done").is_file() or not p.is_file():
        print(f"{run}: no completed evaluation yet")
        continue
    e=json.loads(p.read_text())
    s=e["summary"]
    r={"run":run,"score_pct":100*s["final_score"],
       "code_pct":100*s["families"]["code"],"math_pct":100*s["families"]["math"],
       "mean_inference_tokens":s["inference_tokens_per_problem"]["mean"],
       "train_flops":e["budget"]["total_flops"],"data_flops":e["budget"].get("data_flops",0)}
    for name,sub in s["subsets"].items():
        r[name.split("/")[-1]+"_pct"]=100*sub["accuracy"]
    for step in (494,2471,3459,4936):
        meta=d/f"meta_{step:06d}.json"
        if meta.is_file(): r[f"bpb_{step}"]=json.loads(meta.read_text())["val_bpb"]
        dec=d/f"decision_{step:06d}.json"
        if dec.is_file(): r[f"finemath16_after_{step}_pct"]=100*json.loads(dec.read_text())["selected"]["finemath16"]
        elif run=="static" and step<4936: r[f"finemath16_after_{step}_pct"]=70.
    summary=d/"summary.json"
    if summary.is_file(): r["scheduled_avg_finemath16_pct"]=100*json.loads(summary.read_text())["scheduled_average"]["finemath16"]
    rows.append(r)
    print(f"{run:6} score={r['score_pct']:.2f}%  math={r['math_pct']:.2f}%  code={r['code_pct']:.2f}%  tokens={r['mean_inference_tokens']:.1f}")
if rows:
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (root/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(root/"comparison.csv")
