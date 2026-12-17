# 02 — Native d14 adaptation with original FineMath

## Method

To avoid the proxy-transfer assumption, we estimated influence on the
currently trained d14 checkpoint. All lineages started from 70% FineMath,
30% CodeParrot, and used 4,936 pretraining steps, context 1,024 and batch
512 (device batch 16). The fixed validation mixture was 70/30. These runs
used the original five-shard FineMath source (`finemath`), not the
16-shard source (`finemath16`) used for the strongest static reference.

| Run | Initialization | Mixture updates | Objective |
|---|---|---|---|
| A | Seed 42 | 494, 2471, 3459 | Guarded |
| B | Seed 123 | 494, 2471, 3459 | Guarded |
| C | A at 494 | 494, 2471, 3459 | No reference penalty or artificial bounds |
| D | Static control at 2471 | 2471, 3459 | Guarded, delayed adaptation |
| Static | A at 494 | None | Fixed 70/30 |

Guarded: alpha = beta = gamma = 1, delta = 2, FineMath between 55% and 85%;
no hard Pareto constraint. C sets delta = 0 and uses the unconstrained
two-domain probability simplex. A/B use distinct initialization and
training-data ordering. Curvature is estimated by HVP + conjugate gradients
with damping lambda = 5; the validation criterion is domain language
modelling loss. The learning-rate horizon is maintained between phases;
data-cursor resumption is approximate.

## Results

| Model | Original final score | SFT 8:8:1 / 31-step rerun |
|---|---:|---:|
| A | 14.41% | 12.25% |
| B | 7.59% | 12.81% |
| C | 10.90% | 10.41% |
| D | 13.28% | 13.28% |
| Static | 8.64% | Not completed |

The original SFT used GSM8K:8, MBPP:8, TinyGSM:1, requested 85 steps but
completed 31. Later reruns tested different recipes and corrected the LR
decay horizon. The 4:8:0.5 recipe with a 16-step horizon produced 9.92%
for the static control; neither that nor separate optimizer and microbatch
diagnostics resolved the poor arithmetic accuracy.

A and B have nearly the same final pretraining BPB (0.6991 and 0.6988)
but scores differ by 6.82 percentage points. All these lineages, including
the static control, showed late BPB deterioration. BPB is not sufficient
to predict downstream mathematical reasoning quality in this setting.
C's large mixture changes did not yield an improvement over A, and D's
delayed update did not beat A either. Several adaptive models scored above
the matched static control, but the substantial seed variability, low
absolute scores and limited number of seeds constrain the conclusions.

The team's strongest static model scores 32.72%, but is **not a matched
baseline**: it uses FineMath-16, different SFT configuration/duration and
the standard pretraining path. The exact winning SFT run's configuration
has not been independently reproduced. Differences in score cannot be
attributed to dynamic mixing or seed alone. The results here support
within-campaign comparisons and qualitative observations about influence,
mixtures and BPB, rather than a definitive ranking against that best model.
This mismatch motivates the final FineMath-16 campaign.

## Scripts and reproduction

- `tikmix_d14_native_final/run.sh` — runs A (42) and B (123).
- `runC_free.sh` — branches from A's confirmed step 494.
- `run_static70_control.sh` — branches from A's confirmed step 494.
- `runD_late.sh` — branches from static's confirmed step 2471.
- `tikmix_d14_native_final/{base_train_native,seeded_loader,influence,plan}.py`
  — trainer, seeded loader, Hessian estimates and schedule optimization.
- `run_sft_v2.sh` — changes SFT to GSM8K:4, MBPP:8, TinyGSM:0.5
  (85-step requested horizon). `run_sft_decay.sh` and
  `run_sft_v2_decay.sh` reconstruct the 31-step and 16-step horizon
  follow-ups from the recorded command substitutions.
- `tikmix_d14_native_final/collect.py` — summarizes the original runs.
  `verified_evaluations.csv` records recovered evaluation JSONs. The original
  static 8.64% score was read from Kuma and is recorded above.

The original A/B/C/D result metadata records Git commit
`aa15f29c322dbe01a583aca30cabfc52882a20b8`. Use the isolated worktree described in
[REPRODUCTION.md](../REPRODUCTION.md) with campaign `native`.
The original loader required by the native estimator is included in
campaign 01 and is installed automatically in the separate worktree.
See `ORIGINAL_RUN_NOTES.md` for original Slurm flags and compute controls.
Complete A's warmup before C or static; finish static's step 2471
before D. Do not delete branch checkpoints before dependent jobs complete.
Old intermediate checkpoints were pruned after the experiments; replay
may require regenerating them.

## Result archives

| Local file | Contents |
|---|---|
| `tikmix_native_ABC_results.zip` | A, B, C; original scores, influences, schedules, logs |
| `runC_results.zip` | Separate C export (also present in ABC archive) |
| `runD_results.zip` | D, original results |
| `d14_sft_decay_results.tar.gz` | 8:8:1 rerun with 31-step LR horizon |
| `sft_diagnostic_results.tar.gz` | SFT optimizer and microbatch diagnostic results, static 16-step evaluation |

On Kuma, the original evaluations are under
`results/tikmix/d14_native_final/{seed42,seed123,runC_free_seed42,runD_late_seed42,static70_seed42}/eval.json`.
Other SFT result directories are `results/tikmix/d14_sft_v2/`,
`results/tikmix/d14_sft_decay/` and `results/tikmix/d14_sft_v2_decay/`.
If not already saved locally, archive these separately after access returns.
