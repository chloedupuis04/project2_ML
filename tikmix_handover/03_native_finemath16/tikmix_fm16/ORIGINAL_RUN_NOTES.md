# FineMath-16 native TiKMiX campaign

Final depth-14 comparison using the RegMix team's FineMath-16 data configuration, not the original five-shard FineMath source. Start from the repository root with the project's existing environment and prepared CodeParrot, tokenizer and SFT datasets.

## Experiments

| Run | Initialization | Mixture updates | Reference penalty | FineMath-16 bounds |
|---|---|---|---|---|
| A | Seed 42 | 494, 2471, 3459 | 2 | 55–85% |
| B | Seed 123 | 494, 2471, 3459 | 2 | 55–85% |
| C | A at step 494 | 494, 2471, 3459 | 0 | Probability simplex |
| static | A at step 494 | None; 70/30 throughout | — | — |

All runs start at 70% FineMath-16 and 30% CodeParrot. The static control uses the same phase checkpoints and resume procedure as A and C. A and C independently estimate the influence at their shared first checkpoint. B changes model initialization only; the original loader uses the same deterministic document order across seeds. No hard Pareto constraint is imposed.

All models: d14, context 1024, full attention, 4936 pretraining steps, global batch 512, device batch 8, 2.588B training tokens. Default project architecture, optimizer and learning-rate schedule; global training horizon is not reset between phases. Pretraining FLOPs ≈ 2.949e18. SFT uses the official `scripts.chat_sft` with `gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:0`, 16 steps, batch 512/device batch 8, inherited optimizer and normal LR warmdown. This duration matches the existing 42,468-row SFT mixture measured on Kuma. No TinyGSM-100k. Training total ≈ 2.959e18 FLOPs, within the 3e18 budget per model. Evaluation uses the unchanged official solver.

The native trainer is a separate copy of the project's pretraining loop with live curriculum/checkpoint support. It imports the **original** `nanochat.dataloader` (no seeded file/row reshuffling), original architecture and optimizer; no shared project Python files are modified. Restoring data cursors is approximate at row-group granularity and drops the old buffer. The original static script does not support native mixture updates; retaining the same segmented trainer for all four experiments controls for this difference. Hence this is not an exact one-variable replication of the older five-shard campaign.

Influence uses domain validation language-model loss, 512 gradient batches per source/split, 32 curvature batches per source, sequence length 1024, microbatch 1, HVP + conjugate gradient (lambda 5, max 30 iterations, relative residual ≤ 0.05). Analysis seed 1729; sample hashes and CG diagnostics saved. Objective: normalized influence std − sum − entropy + quadratic reference penalty; alpha=beta=gamma=1. No EK-FAC claim. Influence costs reported separately as estimated C_data. Nonconverged solves stop that adaptive run rather than silently changing method. The earlier lambda/alignment diagnostic comparisons are omitted to save time.

## Files

- `data.json` / `prepare.sh`: official data pipeline for FineMath-16, with existing CodeParrot/SFT/tokenizer reused through links; raw and new prepared FineMath files live on scratch.
- `submit.sh` / `run.sh`: submit dependent jobs, train or resume the four lineages, run SFT and evaluate.
- `base_train_native.py`: native segmented trainer with original loader and full-horizon LR.
- `influence.py` / `plan.py`: Hessian influence estimation, objective, schedule and provenance validation.
- `collect.py`: comparison CSV from completed runs.
- `cleanup_old.py`: optional dry-run pruning of old d14 intermediate checkpoints; never touches the new campaign.

## Kuma quick start

From the repository root:

```bash
source .venv/bin/activate
squeue -u "$USER"
python tikmix_fm16/cleanup_old.py
# Only after checking the preview and ensuring old jobs do not need intermediate weights:
python tikmix_fm16/cleanup_old.py --apply

bash tikmix_fm16/submit.sh
```

Defaults: old root `/scratch/$USER/nanochat_tikmix_final`, new root `/scratch/$USER/nanochat_tikmix_fm16`, account `cs-433`, partition `l40s`, QoS `academic`. Override `FM16_OLD_BASE` / `FM16_BASE` if needed. Since Kuma lists GPU partitions only, preparation defaults to requesting one GPU slot (the actual preparation runs on CPU). If CPU-only jobs are accepted on a partition, use `PREP_GRES=none`; optionally set `PREP_PARTITION` to another authorized partition. Training defaults to L40S because its SDPA fallback is compatible with the Hessian analysis. Don't switch to H100 without testing the second-order attention backend. Job IDs are written to `results/tikmix/d14_fm16/jobs_*.tsv`.

Dependency order: prepare → shared warmup and B; warmup → A, C, static. All four can run concurrently when slots are available. B and warmup have no dependency on one another. Allow roughly 27–30 GPU-hours of total training plus analysis, data prep and queue time; with two simultaneous slots the total wall time may exceed one night. Keep the same Git checkout while jobs are queued/running. To resume a failed phase, resubmit its `run.sh` mode with the original Slurm options; inspect unconfirmed partial checkpoints before retrying. Nothing overwrites an existing unconfirmed checkpoint. If a dependency fails, resubmit affected downstream jobs with a new dependency, not the whole campaign blindly.

Results: `results/tikmix/d14_fm16/{A,B,C,static}/`. Weights: new scratch root under `base_checkpoints/d14_fm16_*` and `chatsft_checkpoints/d14_fm16_*`. Do not delete intermediate weights while jobs are active. Data manifests and per-phase metadata, decisions, raw reports, logs and evaluation outputs are retained.

```bash
python tikmix_fm16/collect.py
tar -czf d14_fm16_results.tar.gz results/tikmix/d14_fm16
```

The archive contains no large checkpoint weights. Report all completed results, even those worse than the reference. Four lineages are exploratory experiments, not one combined submitted training budget. The matched static control is the primary within-campaign comparison; the colleague's model still has an unverified exact SFT recipe.
