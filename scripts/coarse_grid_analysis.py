import json
from pathlib import Path
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/coarse_grid")

depths = [8, 10, 12, 14, 16, 20]
iterations = [37757, 11389, 7309, 4952, 3483, 943]
batch_sizes = [256, 512, 512, 512, 512, 1024]

scores = []
budget_fractions = []
within_budget = []

subsets = {
    "math/arithmetic": [],
    "math/gsm8k_easy": [],
    "code/python_math": [],
    "code/mbpp_easy": [],
}
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42
})

# Extract results
print(
    f"{'Depth':>5} {'Width':>6} {'Tokens (B)':>12} "
    f"{'Score (%)':>10} {'Budget (%)':>12} {'Valid':>7}"
)
print("-" * 65)

for n, k, b in zip(depths, iterations, batch_sizes):

    path = RESULTS_DIR / f"d{n}_grid_full_c04.json"

    with open(path) as f:
        data = json.load(f)

    score = 100 * data["summary"]["final_score"]
    budget = 100 * data["budget"]["fraction_of_budget"]
    valid = data["budget"]["within_budget"]

    D = k * b * 1024

    scores.append(score)
    budget_fractions.append(budget)
    within_budget.append(valid)

    for name in subsets:
        accuracy = data["summary"]["subsets"][name]["accuracy"]
        subsets[name].append(100 * accuracy)

    print(
        f"{n:5d} {64*n:6d} {D/1e9:12.3f} "
        f"{score:10.2f} {budget:12.4f} {str(valid):>7}"
    )

# Best observed configuration
best_idx = scores.index(max(scores))

print("\nBest observed configuration:")
print(f"Depth: {depths[best_idx]}")
print(f"Score: {scores[best_idx]:.2f}%")
print(f"All models within budget: {all(within_budget)}")

# Figure 1: Final score versus depth
fig, ax = plt.subplots(figsize=(3.5, 2.6))

ax.plot(
    depths, scores, "o-",
    color="tab:blue",
    markersize=4,
    linewidth=1.5
)

ax.scatter(
    depths[best_idx],
    scores[best_idx],
    marker="*",
    s=100,
    color="tab:blue",
    zorder=5
)

for n, score in zip(depths, scores):
    ax.annotate(
        f"{score:.2f}%",
        (n, score),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_xlabel("Model depth")
ax.set_ylabel("Validation score (%)")
ax.set_xticks(depths)
ax.set_ylim(14, 30)
ax.set_xlim(7, 21)

ax.grid(alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "score_vs_depth.pdf",
    bbox_inches="tight",
    pad_inches=0.02
)

plt.close()

