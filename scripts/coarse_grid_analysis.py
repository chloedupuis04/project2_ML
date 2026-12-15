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
plt.figure(figsize=(7, 4.5))

plt.plot(depths, scores, "o-", label="Validation score")

plt.scatter(
    depths[best_idx],
    scores[best_idx],
    marker="*",
    s=180,
    label="Best observed configuration"
)

for n, score in zip(depths, scores):
    plt.annotate(
        f"{score:.2f}%",
        (n, score),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center"
    )

plt.xlabel("Model depth")
plt.ylabel("Validation score (%)")
plt.xticks(depths)
plt.ylim(14, 30)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "score_vs_depth.png",
    dpi=300
)
plt.close()

# Figure 2: Individual benchmark accuracies
plt.figure(figsize=(7, 4.5))

for name, accuracies in subsets.items():
    plt.plot(
        depths,
        accuracies,
        "o-",
        label=name.split("/")[-1]
    )

plt.xlabel("Model depth")
plt.ylabel("Accuracy (%)")
plt.xticks(depths)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "benchmark_vs_depth.png",
    dpi=300
)
plt.close()
