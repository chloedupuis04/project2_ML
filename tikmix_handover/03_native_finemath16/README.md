# 03 — Native d14 adaptation with FineMath-16

## Objective

The initial native experiments used only five shards of FineMath, unlike
the strongest static model. This final experiment aligns the pretraining
source and the known training settings with the static reference, while
retaining matched native training and static controls. It would have been
preferable to establish this matched-data baseline before interpreting
the earlier dynamic experiments.

| Run | Initialization | Updates | Objective |
|---|---|---|---|
| A | Seed 42 | 494, 2471, 3459 | Guarded |
| B | Seed 123 | 494, 2471, 3459 | Guarded |
| C | A at 494 | 494, 2471, 3459 | Unregularized, no artificial bounds |
| Static | A at 494 | None | Fixed 70/30 |

All start at 70% FineMath-16 / 30% CodeParrot. FineMath-16 is prepared using
the official pipeline and the 16-shard configuration; the original
CodeParrot, tokenizer and SFT data are reused. Model: d14, full attention,
context 1,024, 4,936 pretraining updates, global batch 512, device batch 8.
The native loop imports the original project dataloader and keeps the
global training horizon; the same checkpoint boundaries are used for
all four lineages. B changes initialization but not the deterministic
document order of the original loader.

The objective and Hessian settings are unchanged from A/B/C in campaign
02, except for the omission of the initial extra damping comparisons.
SFT uses the official `scripts.chat_sft` with
`gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:0`, 16 steps,
global/device batch 512/8 and LR warmdown over those 16 steps.
Evaluation is through the unmodified official solver. This matches the
reported reference recipe and known parameters, although the exact
winning colleague's SFT configuration has not been independently
verified. The segmented trainer also differs from the unsegmented
standard pretraining runner.

## Files

The `tikmix_fm16/` package contains:

- `data.json`, `prepare.sh`: prepare the new FineMath-16 source.
- `submit.sh`: schedule preparation, warmup, and the four training lineages.
- `run.sh`: initial training, mixture updates, SFT and evaluation.
- `recover.sh`: recovery runner for the confirmed step-2471 checkpoints,
  with pruning of superseded weights only after validation.
- `base_train_native.py`, `influence.py`, `plan.py`: training and
  influence-based mixture optimization.
- `collect.py`: gather completed evaluations.
- `cleanup_old.py`: optional dry-run-first pruning of previous campaigns.

## Execution status — 17 December 2026

Data preparation and the shared warmup succeeded. The original four
training jobs stopped at the step-3459 checkpoint write, with step 2471
confirmed. Recovery was submitted under jobs 5361011 (static), 5361012 (A),
5361013 (B) and 5361014 (C). The jobs were seen running. Kuma subsequently
became inaccessible due to maintenance before final results could be
retrieved. Completion and scores remain **unverified**; the maintenance
message does not establish whether running jobs finished or were interrupted.

Once access returns, check accounting and the existing output directories
before starting any further training:

```bash
cd ~/project2_ML_clean
source .venv/bin/activate
sacct -j 5361011,5361012,5361013,5361014 --format=JobID,JobName,State,ExitCode,Elapsed
find results/tikmix/d14_fm16 -name completed.done -o -name eval.json
python tikmix_fm16/collect.py
tar -czf d14_fm16_results.tar.gz results/tikmix/d14_fm16
```

Expected local result archive: `d14_fm16_results.tar.gz` (not retrieved
at handover). The relevant outputs are under
`results/tikmix/d14_fm16/{A,B,C,static}/`. Check the completion marker and
final evaluation JSON for each run. Partial BPB values are not final
downstream scores. Use this campaign to compare native adaptation with
its matched static control once the evaluations are available.

For a fresh reproduction, use the isolated worktree in
[REPRODUCTION.md](../REPRODUCTION.md) with campaign `fm16`. Commit the
replay code there, prepare the project environment, select a fresh scratch
root and run `bash tikmix_fm16/submit.sh`. See the package's
`ORIGINAL_RUN_NOTES.md` for storage, Slurm and model settings. Do not
pull a new Git commit on the running/recovering Kuma checkout:
the scripts verify the commit recorded at preparation.
