# 01 — Offline influence optimization and proxy transfer

## Method

The initial TiKMiX experiments estimated group influences on static
depth-8 models, using domain validation loss. The CPU optimization produced
schedules for later, independently trained models. The d8 campaign explored
two domains (FineMath, CodeParrot) and three domains (also FineWeb), warmup,
mixture constraints, regularization, and the number of updates.

- `initial_tikmix/`: original influence/training/optimization scripts, smoke
  test, full runner, custom `dataloader_tikmix.py`, and mixture configurations.
  The `runs/*_pc.sh` variants supplied at handover differ from the recovered
  runners: the full runner defaults to packed mixtures and SmolTalk weight 1;
  the smoke test uses step 500, environment sync and the packed loader.
  Both versions are preserved; campaign runners retain their own explicit
  settings.
- `tikmix_final_bundle/`: reports, generated schedules, 19 d8 experiments,
  CPU parameter sweeps, array runner and the corrected SFT follow-up
  (including a 20th matched-static control).
- `tikmix_d14_bundle/`: final four d14 transfer/static comparisons.
- `verified_evaluations.csv`: scores read from the corrected d8 and d14
  result archives. The bundle's own `summary.csv` describes the schedules,
  not measured accuracy.

The d8 runs used 1,908 updates, batch 256, context 1,024. The d14
transfer runs used 4,936 updates, batch 512, context 1,024 and the
same prepared data sources. The initial d8 SFT recipe was
`gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0`; the follow-up and d14 transfer used
`gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0` (85 requested steps, possibly fewer
when the dataset is exhausted). All use ordinary TinyGSM.
The d14 schedule transfers proportions and scaled change points, not weights.

## Results and interpretation

| d14 pretraining configuration | Final validation score |
|---|---:|
| d8 sparse dynamic schedule transferred to d14 | 11.27% |
| Static control with the same scheduled average | 17.78% |
| Best two-domain static mixture in this campaign | 22.54% |
| Best three-domain static mixture in this campaign | 15.38% |

The d8 transfer candidate achieved 14.14% under the corrected SFT recipe;
the best corrected d8 static controls reached 16.59% (two-domain) and
16.33% (three-domain). The transferred d14 schedule did not outperform its
matched static control. Rank invariance of influence estimates across depths,
training horizons and trajectories was not established; the measured transfer
was unreliable. The comparison does not prove that influence rankings never
transfer (a direct cross-scale rank-correlation test would be needed).
It motivates computing the influences directly on the training model.

A scheduled average controls nominal source proportions, not exact packed
tokens. Results from different domain families also use different damping
values. Treat these as exploratory ablations, not precise causal estimates.

## Reproduction

Use the isolated worktree described in [REPRODUCTION.md](../REPRODUCTION.md)
with campaign `proxy`. The snapshot includes `nanochat/dataloader_tikmix.py`
and the original experiment-specific modules; the utility restores their
historical paths only inside the separate worktree. It does not change
the main checkout. Use the appropriate data/tokenizer and a fresh scratch
root for any new training.

The original Slurm settings and detailed instructions are in each package's
`ORIGINAL_RUN_NOTES.txt`. Run from the repository root on allocated GPUs:

- d8 original campaign: `tikmix_final_bundle/run_array.sh`, indices 0–18.
- corrected d8 SFT: `tikmix_final_bundle/run_sft8.sh`, indices 0–19;
  reuses confirmed base checkpoints except the two newly trained models.
- d14 transfer: `tikmix_d14_bundle/run_array.sh`, indices 0–3.
- collection: `python tikmix_final_bundle/collect.py`,
  `python tikmix_final_bundle/collect_sft8.py`,
  `python tikmix_d14_bundle/collect.py`.

## Result archives

| Local file | Original result directory / contents |
|---|---|
| `final_v1.zip` | `results/tikmix/final_v1/` — original d8 campaign |
| `final_sft8.zip` | `results/tikmix/final_sft8/` — corrected d8 evaluation |
| `d14_final.zip` | `results/tikmix/d14_final/` — four d14 comparisons |
| `d8_tikmix_3domains_1908.zip` | Early three-domain run |
| `metadata_3domains_static.zip`, `metadata_3domains_optimized.zip` | Early checkpoint metadata |
| `slurm_d8_2domains_5278137.out` | Earlier failed two-domain job log |

The corrected d8 and d14 archives were recovered and used to generate the
evaluation CSV; the other archive names are retained from the project
history. Keep raw result archives separately from this code snapshot.
