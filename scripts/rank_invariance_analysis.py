import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# Selected mixtures
mixtures = ["m01", "m03", "m07", "m14", "m16", "m23"]

# Experimental configurations
configs = {
    "d8 - 500M": "results/{m}_bsft.json",
    "d12 - 500M": "results/rank_invariance/d12_500M_{m}_bsft.json",
    "d8 - 1.32B": "results/rank_invariance/d8_5040steps_{m}_bsft.json",
    "d12 - 1.32B": "results/rank_invariance/d12_5040steps_{m}_bsft.json",
}

# Collect evaluation scores
scores = {}

for config, pattern in configs.items():
    values = []

    for m in mixtures:
        path = Path(pattern.format(m=m))

        if path.exists():
            with open(path) as f:
                data = json.load(f)

            values.append(data["summary"]["final_score"])
        else:
            values.append(np.nan)

    scores[config] = np.array(values)

# Print evaluation scores
print("\nEvaluation scores (%)\n")

print(f"{'Mixture':<10}", end="")
for config in configs:
    print(f"{config:>16}", end="")
print()

for i, m in enumerate(mixtures):
    print(f"{m:<10}", end="")

    for config in configs:
        score = scores[config][i]
        print(f"{100 * score:>16.2f}", end="")

    print()

# Select completed configurations
completed = [
    config for config in configs
    if np.all(np.isfinite(scores[config]))
]

print("\nCompleted configurations:", completed)

if len(completed) < 2:
    print("Not enough completed configurations.")
    exit()

# Compute Spearman correlation matrix
n = len(completed)
R = np.full((n, n), np.nan)

for i in range(n):
    for j in range(n):
        R[i, j] = spearmanr(
            scores[completed[i]],
            scores[completed[j]]
        ).statistic

print("\nSpearman correlation matrix:")
print(R)

# Plot correlation matrix
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(R, cmap="coolwarm", vmin=-1, vmax=1)

ax.set_xticks(range(n), labels=completed, rotation=30)
ax.set_yticks(range(n), labels=completed)

for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{R[i, j]:.2f}",
                ha="center", va="center")

fig.colorbar(im, ax=ax, label="Spearman correlation")
ax.set_title("Rank invariance across model configurations")

plt.tight_layout()

output = Path("results/rank_invariance")
output.mkdir(parents=True, exist_ok=True)

plt.savefig(output / "spearman_correlation.png", dpi=300)
plt.close()
# ==========================================
# Optimal mixture transferability
# ==========================================

opt_configs = {
    "d8 - 500M": "d8_1908steps_m29_bsft.json",
    "d12 - 500M": "d12_1908steps_m29_bsft.json",
    "d8 - 1.32B": "d8_5040steps_m29_bsft.json",
    "d12 - 1.32B": "d12_5040steps_m29_bsft.json",
}

best_scores = []
opt_scores = []
valid_configs = []

print("\nOptimal mixture transferability\n")

print(f"{'Configuration':<18} {'Best mixture':>14} "
      f"{'Best (%)':>10} {'Opt (%)':>10} "
      f"{'Gap (pp)':>10} {'Relative (%)':>14}")

for config in configs:

    path = output / opt_configs[config]

    if not path.exists() or config not in completed:
        print(f"{config:<18} Pending")
        continue

    with open(path) as f:
        data = json.load(f)

    opt_score = data["summary"]["final_score"]

    # Find the best observed mixture, including m29
    all_scores = np.append(scores[config], opt_score)
    all_mixtures = mixtures + ["m29"]

    best_idx = np.argmax(all_scores)
    best_score = all_scores[best_idx]
    best_mixture = all_mixtures[best_idx]

    # Optimality gap and relative performance
    gap = 100 * (best_score - opt_score)
    relative = 100 * opt_score / best_score if best_score > 0 else np.nan

    print(f"{config:<18} {best_mixture:>14} "
          f"{100 * best_score:>10.2f} "
          f"{100 * opt_score:>10.2f} "
          f"{gap:>10.2f} {relative:>14.2f}")

    best_scores.append(100 * best_score)
    opt_scores.append(100 * opt_score)
    valid_configs.append(config)

# Plot optimal mixture transferability
if valid_configs:

    x = np.arange(len(valid_configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(x - width / 2, best_scores, width,
           label="Best observed mixture")

    ax.bar(x + width / 2, opt_scores, width,
           label="RegMix predicted optimum")

    ax.set_xticks(x, valid_configs, rotation=20)
    ax.set_ylabel("Validation score (%)")
    ax.set_title("Optimal mixture transferability")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output / "optimality_gap.png", dpi=300)
    plt.close()
