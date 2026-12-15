# Results

One json per evaluated model (scores + budget report), and `<name>_outputs.jsonl` with every answer.
Mixtures are FineWeb / FineMath / CodeParrot shares; `mXX` = row of `configs/mixtures/regmix.csv`.

| Folder | Runs | File names | Script |
|---|---|---|---|
| `baseline/` | staff baseline, d12 on FineWeb only | `d12_baseline` | `runs/baseline.sh` |
| `d8_proxies/sft_no_smoltalk/` | first 17 d8 RegMix proxies, our first SFT (baseline without SmolTalk) | `mXX` | `runs/d8mixtures.sh`, earlier version |
| `d8_proxies/sft_baseline/` | 28 d8 RegMix proxies, baseline SFT | `mXX_bsft` | `runs/d8mixtures.sh` |
| `d10_proxies/sft_baseline/` | the same 28 mixtures at d10, baseline SFT | `mXX_d10` | `runs/d10mixtures.sh` |
| `d10_proxies/sft_c04/` | the same d10 models, tuned SFT (c04) | `mXX_d10_c04` | `runs/d10_aftersft_pretrain_opt_check.sh` |
| `d12_short/` | d12 on 35% of the budget: `opt` = 0/0.7/0.3, `m16` = 0.1/0.8/0.1 (`d12_m16`: SFT without SmolTalk) | `d12_<mixture>` | `runs/d12regmix.sh` |
| `d12_short_sft_sweep/` | SFT recipes on the `d12_opt` checkpoint; s01-s15, c01-c06, g01-g04 = rows of `configs/sft/grid.txt` | `d12_opt_<recipe>` | `runs/sftsweep.sh` |
| `d12_full_budget/` | d12 on the whole budget: `opt` = 0/0.7/0.3, `unc` = 0/0.594/0.406, `c20` = 0/0.8/0.2, `m16` = 0.1/0.8/0.1 | `d12full_<mixture>[_<recipe>]` | `runs/d12full.sh`, `runs/d12full_uncapped_opt.sh`, `runs/sftsweep.sh` |
| `d14_full_budget/` | d14 on the whole budget, 0/0.7/0.3 | `d14full_opt[_<recipe>]` | `runs/d14full.sh`, `runs/sftsweep.sh` |
| `figures/` | RegMix heatmaps | `regmix_*` | `scripts/regmix.py --plot` |

No recipe in the name = baseline SFT. Repeated recipes: c05 = s06, c06 = c04, g02 = g01, g04 = g03.
