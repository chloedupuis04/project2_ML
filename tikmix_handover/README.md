# Dynamic data mixtures — experiment handover

AI was used to formulate this final tikmix handout.

This directory documents the three TiKMiX-inspired experiment campaigns for
the compute-limited language model project. Read them in order:

| Campaign | Directory | Purpose |
|---|---|---|
| Offline proxy | [01_proxy_transfer](01_proxy_transfer/README.md) | d8 mixture ablations and transfer to d14 |
| Native adaptation | [02_native_finemath](02_native_finemath/README.md) | d14 A–D and static control with the original five-shard FineMath source |
| Matched-data follow-up | [03_native_finemath16](03_native_finemath16/README.md) | d14 A–C and static control with FineMath-16 |

All experimental code is stored under this directory, including the original
TiKMiX loader and the two variants of the initial full and smoke-test runners.
Nothing needs to be placed in the project's existing `scripts/`, `nanochat/`,
`runs/` or configuration directories when committing the handover.

For reproduction, the original runners still expect repository-root paths and
module imports. Use the optional `prepare_replay.py` utility to create a
separate Git worktree with the selected experiment's snapshot at its original
paths. This leaves the main checkout's code untouched. See
[REPRODUCTION.md](REPRODUCTION.md). The project environment, prepared datasets
and tokenizer are external. Never change the Git checkout of active Kuma jobs.

The schedules, influence reports, scripts and small evaluation summaries
are included. Large checkpoints, raw data, predictions and full logs stay
outside Git. Each README lists the local result archives. The
`verified_evaluations.csv` files are extracted from available evaluation JSONs;
other values explicitly identified in the narrative were previously reported
from Kuma. The two SFT decay launchers are reconstructed from the recorded
recipe/iteration changes, not recovered byte-for-byte from Kuma.

**Status (17 December 2026):** the initial campaigns have final evaluation
results. The last FineMath-16 campaign had a checkpoint-write interruption;
recovery jobs were launched. Kuma subsequently became inaccessible for
maintenance, so completion and final scores could not be verified at handover.

The code is inspired by TiKMiX (Wang et al., arXiv:2508.17677), not an exact
reproduction: our experiments use damped HVP/CG instead of EK-FAC, different
objective constraints, and a limited compute budget.
