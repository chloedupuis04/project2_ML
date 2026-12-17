# Native d14 TiKMiX-D-inspired, two independent seeds

This package is separate from all previous runners. Submit from the repository root, on the existing `lise/tikmix_final` branch. Each seed trains a fresh 14-layer model, 4936 steps, batch 512, context 1024, device batch 16, L attention, no FP8. Initial and fixed validation mixture 70/30 FineMath/CodeParrot. Live influence analyses at 494, 2471, 3459 use the *actual* checkpoint; only the future schedule changes. Resume the model and optimizer, keep the global learning-rate horizon. RNG state for PyTorch is restored; data cursor resumption remains approximate (row-group granularity, buffer discarded). Not bitwise deterministic.

Seeds 42 and 123 control initialization and the training-data file/row order. The local seeded loader retains the original best-fit packing and fetched-token targeting. No new datasets, no shared source modifications. Validation stays unchanged. The influence sampler is the existing `nanochat.dataloader_tikmix.pure_loader`, with fixed analysis seed 1729 in both runs. At checkpoint 494 it hashes exact gradient and curvature sample batches to verify they are identical across three diagnostic estimators: alignment (no Hessian), Hessian+CG lambda 10, Hessian+CG lambda 5. Only lambda 5 determines the training mixture. At the later two checkpoints compute lambda 5 only. If a required solve fails or hashes differ, stop rather than silently switch methods; retain the checkpoint and logs. Gradient 512 batches per domain/split, curvature 32 batches per domain, batch 1, tolerance .05, max CG 30. Domain loss, not downstream or SFT examples. Estimated completed gradient/HVP FLOPs including diagnostics and accounted failed attempts reported as C_data; operations interrupted before the next accounting write may not be captured.

Guarded objective: alpha=beta=gamma=1, delta=2 squared distance from 70/30, math in [55%,85%], code complement, sign-safe row max normalization, strict Pareto diagnostic only. HVP+CG is NOT EK-FAC. No cross-scale or separate proxy trajectory transfer. No guarantee of optimal mixture or better accuracy.

SFT: `gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0`, maximum 85 steps, global batch 512, device batch 16. Expected actual steps about 31. Same existing SFT and evaluation scripts for both seeds; no SFT seed modification. Budget checked in metadata and evaluation. Per-lineage full budget, not combined GPU-hours allocation. Existing historical 28% reference needs matching architecture, token count, training recipe and evaluation; a pair of static seeds is ideal for comparison.

## Run on Kuma

```
cd ~/project2_ML_clean
source .venv/bin/activate
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat_tikmix_final"
mkdir -p results/tikmix/d14_native_final/slurm
# Verify no jobs need the old d8 checkpoints, and back up all result logs/metadata first.
python tikmix_d14_native_final/cleanup_d8.py           # dry-run only
# python tikmix_d14_native_final/cleanup_d8.py --apply # interactive irreversible deletion
sbatch --job-name=tikmix_native_s42 --account=cs-433 --partition=l40s --qos=academic --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=14:00:00 --array=0 --export=ALL,NANOCHAT_BASE_DIR="$NANOCHAT_BASE_DIR" --output=results/tikmix/d14_native_final/slurm/%A_%a.out --error=results/tikmix/d14_native_final/slurm/%A_%a.err tikmix_d14_native_final/run.sh
```

Monitor `tail -f results/tikmix/d14_native_final/seed42/run.log` (Ctrl+C exits tail only). Check `seed42/damping_comparison.json` and `seed42/decision_000494.json`, and verify training resumes past step 494 before launching the second seed (same sbatch command, job-name `tikmix_native_s123`, array `1`). Separate model tags `d14_tikmix_native_final_seed42` and `d14_tikmix_native_final_seed123`; separate result directories. Each job needs all stage checkpoints until completion. Do not delete any native checkpoint mid-run. Wall time and memory not tested on d14 HVP. If it hits time limit, same submission restarts from the last confirmed stage, but any unmarked/partial checkpoint must be inspected first. Git commit must be unchanged. A failed partial phase may need repeating; account for it as required by course rules.

Run `python tikmix_d14_native_final/collect.py` and export `results/tikmix/d14_native_final/`. It writes comparison.csv and aggregate.json. Save individual predictions, logs, schedules, decisions, metadata and influence reports; no model weights are required for analysis. `cleanup_d8.py` only targets direct d8/d8_* model_*.pt and optim_*.pt in personal home and the designated scratch base/SFT checkpoints; skips symlinks and leaves JSONs and all data/d14 files intact. No automatic deletion occurs. Inspect storage separately with `df`, `du`, and quota report; shared free space is not a personal quota.
