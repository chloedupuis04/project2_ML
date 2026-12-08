# TiKMiX-D inspired offline curriculum

Run on one GPU for influence analysis, with the original tokenizer and authorized train/val parquet files available. Install SciPy in the environment if missing (`uv pip install scipy`).

## 1. Analyze existing checkpoints

```bash
mkdir -p results/tikmix
for STEP in 250 500 750 1000 1500 2000 2500; do
  python -m scripts.base_train_tikmix --num-iterations 3000 \
    --init-from d6_A_static:$STEP \
    --mixture configs/mixtures/tikmix_static.json \
    --influence-output results/tikmix/S_${STEP}.json \
    --influence-method hessian || break
done
```

First try a single checkpoint with `--influence-method alignment` to check data and model access. Do not mix alignment and Hessian reports. The Hessian mode uses double backward, which may fail with custom attention kernels; math SDPA is requested but does not override custom Flash Attention. Increase damping or CG steps if the residual/curvature check fails. Reduce curvature batch size or count if memory is insufficient. Defaults are pilot settings, not paper settings. Check convergence and sensitivity to sample size/damping before trusting the schedule. The analysis uses equal token counts per domain, and math/code held-out corpus losses by default, not official benchmark data. Add `--influence-targets fineweb,finemath,codeparrot` for a 3x3 matrix. A fresh step-zero analysis is possible without `--init-from` using matching architecture and seed; otherwise the baseline is used until the first accepted change.

## 2. Optimize

```bash
python -m scripts.optimize_tikmix results/tikmix/S_*.json --steps 3000 \
  --output configs/mixtures/tikmix_optimized.json
```

SLSQP uses the paper's objective, positive benefit sign, absolute row-max normalization (sign-safe adaptation), a 1% minimum source weight, and Pareto constraints by default. Phase changes require total variation >= 0.10, objective gain >= 0.001, and at least 250 steps between changes. These are heuristics. The diagnostics JSON contains all candidates, including rejected ones. Use `--no-pareto` for an explicitly separate experiment. Static-trajectory influence is local and does not guarantee the final dynamic trajectory is optimal.

## 3. Train from scratch and compare

```bash
for EXP in static optimized; do
  python -m scripts.base_train_tikmix --depth 6 --num-iterations 3000 \
    --batch-size 256 --mixture configs/mixtures/tikmix_${EXP}.json \
    --model-tag d6_tikmix_${EXP} --save-every 250 --packed-mixture || break
done
```

Both runs must use the same loader. `--packed-mixture` selects pure-domain rows to match actual target-token shares; it changes packing behavior compared with original baseline. Omit it on both runs to compare with the original sampling mechanism instead. Phase changes reset loader counters and recreate streams with approximate parquet cursor resume, potentially skipping buffered documents. Checkpoint `dataloader_state_dict.tokens` counts phase-local target tokens in packed mode, not whole-run totals. Original validation loader remains unchanged, with a fixed mixture for both runs. Model/optimizer/LR and standard training ledger remain intact. Run identical SFT and evaluation afterward. Analysis reports record token counts and rough FLOP estimates; declare separately if course staff confirm classification. Proxy training, solver vector arithmetic and tokenization are not included in those estimates. No final weights are changed by analysis mode.

## Validation status
Python compilation and synthetic SLSQP checks performed; no full nanochat/GPU execution in this environment. Hessian implementation is a damped sampled Hessian CG approximation, not a reproduction of the paper's curvature implementation. At nonstationary checkpoints the influence-function assumptions are approximate. Check data splits, attention backend, solver convergence, and actual cost on Kuma.
