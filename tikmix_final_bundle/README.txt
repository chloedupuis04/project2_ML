Final TiKMiX-inspired ablation bundle (d8, 1908 steps)
======================================================
Copy this directory into the repo root on Kuma. It contains the exact 12
influence reports extracted from the supplied files, 19 generated schedules,
summary.csv, manifest.tsv (array index = line number - 1), CPU sweeps,
generate.py, run_array.sh and collect.py. The original project code is unchanged.

generate.py was run locally with numpy/scipy; all SLSQP solutions were checked
for feasibility. The schedules are already generated. Re-running it is optional.
No new influence analysis is needed. Damping differs between the two domain
families (10 vs 1); compare ablations primarily within each family.

Each job trains from scratch, uses the original loader, 256 sequences x 1024
per update, device batch 32, 1908 updates, and the original SFT recipe/cap
(85 requested, previously stopped at 62 due to one pass). The only checkpoint
storage change is to save final base and SFT checkpoints, rather than periodic
checkpoints. The base optimizer must remain available for SFT. The scripts
are not GPU-tested in this environment. Check cluster quota before submitting.

Recommended new scratch root (assuming existing data/tokenizer at default path):
  OLD="$HOME/.cache/nanochat"
  NEW="/scratch/$USER/nanochat_tikmix_final"
  mkdir -p "$NEW"
  ln -s "$OLD/data" "$NEW/data"          # only if not already present
  ln -s "$OLD/tokenizer" "$NEW/tokenizer" # only if not already present
  export NANOCHAT_BASE_DIR="$NEW"
Do not rebuild data or tokenizer. No previous checkpoints are used by the runner.
If you have a different existing data directory, change OLD accordingly.

From repo root, activate .venv and mkdir -p results/tikmix/final_v1/slurm.
First run a pilot (array index 4 = 2d_guard_mean). Then submit remaining indices
0-3,5-18%2. Each task requests one GPU; concurrency 2 is optional.
Use --account=cs-433 --partition=l40s --qos=academic --gres=gpu:1
--cpus-per-task=8 --mem=16G --time=01:30:00 and Slurm output/error paths
results/tikmix/final_v1/slurm/%A_%a.out and .err.
Use bash run_array.sh only on an allocated GPU (argument is array index).

Run python tikmix_final_bundle/collect.py from repo root to collect results.
Results are in results/tikmix/final_v1; model tensors are in the scratch root.
No file deletion is automatic. Existing uncertain checkpoints cause an explicit
error instead of overwriting. If an eval alone fails, rerunning that index can
reuse completed base/SFT stages, provided the .done markers exist.

Interpretation: scheduled, not actual packed-token fractions. The original
loader counts fetched document tokens, crops documents, and restarts at phase
boundaries. Static matched controls therefore isolate nominal distribution, not
perfectly identical consumed tokens. No claim of exact paper reproduction:
fixed intervals, offline reference trajectories, relaxed/removed strict Pareto,
regularization and caps are our own experimental modifications.
