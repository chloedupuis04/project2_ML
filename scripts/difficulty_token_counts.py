import json
import os
from pathlib import Path
from nanochat.tokenizer import get_tokenizer

tokenizer = get_tokenizer()

base = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data/sft"

datasets = [
    "gsm8k",
    "mbpp",
    "tinygsm100k",
    "gsm8k_easy",
    "mbpp_easy",
    "tinygsm_easy",
    "gsm8k_moderate",
    "mbpp_moderate",
    "tinygsm_moderate",
]

results = {}

for name in datasets:
    path = base / name / "train.jsonl"

    if not path.exists():
        print(f"{name}: not built yet")
        continue

    n = 0
    total_tokens = 0
    supervised_tokens = 0

    with open(path) as f:
        for line in f:
            conversation = json.loads(line)

            ids, mask = tokenizer.render_conversation(
                conversation, max_tokens=1025
            )

            n += 1
            total_tokens += len(ids)
            supervised_tokens += sum(mask)

    results[name] = {
        "examples": n,
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "mean_tokens": total_tokens / n,
    }

    print(f"\n===== {name} =====")
    print(f"Examples: {n:,}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Supervised tokens: {supervised_tokens:,}")
    print(f"Mean tokens: {total_tokens / n:.2f}")


# Compute new repetition factors

reference = {
    "gsm8k": 8,
    "mbpp": 8,
    "tinygsm100k": 1,
}

for variant in ["easy", "moderate"]:
    mixture = []

    for name, repetitions in reference.items():
        source = name.replace("100k", "")
        filtered = f"{source}_{variant}"

        if name not in results or filtered not in results:
            break

        old_tokens = results[name]["total_tokens"]
        new_tokens = results[filtered]["total_tokens"]

        new_repetitions = repetitions * old_tokens / new_tokens

        mixture.append(f"{filtered}:{new_repetitions:.4f}")

    if len(mixture) == 3:
        print(f"\n{variant.upper()} MIXTURE:")
        print(",".join(mixture))

output = Path("results/difficulty/token_counts.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(results, indent=2))
