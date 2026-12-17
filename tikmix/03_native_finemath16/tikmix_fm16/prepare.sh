#!/usr/bin/env bash
# Build the extra FineMath source on scratch, using the official data pipeline.
set -euo pipefail
export USER="${USER:-$(id -un)}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
OLD="${FM16_OLD_BASE:-/scratch/$USER/nanochat_tikmix_final}"
export NANOCHAT_BASE_DIR="${FM16_BASE:-/scratch/$USER/nanochat_tikmix_fm16}"
NEW="$NANOCHAT_BASE_DIR"
OUT="$PWD/results/tikmix/d14_fm16"
[[ "$NEW" = /scratch/"$USER"/* && "$NEW" != "$OLD" ]] || { echo "Choose a separate scratch base"; exit 1; }
[[ ! -L "$NEW" ]] || { echo "Refusing symlinked new root"; exit 1; }
mkdir -p "$NEW" "$OUT"
exec 9>"$OUT/prepare.lock"
flock -n 9 || { echo "Preparation already running"; exit 1; }
[[ ! -L "$NEW/data" && ! -L "$NEW/raw" ]] || { echo "Refusing home-backed data/raw directory"; exit 1; }
mkdir -p "$NEW/data" "$NEW/raw" "$NEW/base_checkpoints" "$NEW/chatsft_checkpoints"
link_dir() {
    local src="$1" dst="$2"
    [[ -d "$src" ]] || { echo "Missing $src"; exit 1; }
    if [[ -L "$dst" ]]; then
        [[ "$(readlink -f "$src")" == "$(readlink -f "$dst")" ]] || { echo "Wrong symlink $dst"; exit 1; }
    elif [[ -e "$dst" ]]; then
        echo "Refusing to replace existing $dst"; exit 1
    else
        ln -s "$src" "$dst"
    fi
}
link_dir "$OLD/data/codeparrot" "$NEW/data/codeparrot"
link_dir "$OLD/data/sft" "$NEW/data/sft"
link_dir "$OLD/tokenizer" "$NEW/tokenizer"
link_dir "$OLD/task_data" "$NEW/task_data"
[[ ! -L "$NEW/data/finemath16" ]] || { echo "FineMath16 must be built on the new scratch root"; exit 1; }
COMMIT=$(git rev-parse HEAD)
if [[ -s "$OUT/prepared.git" ]]; then
    [[ "$(cat "$OUT/prepared.git")" = "$COMMIT" ]] || { echo "Commit changed since data preparation; verify before resuming"; exit 1; }
fi
df -h "$NEW"; df -i "$NEW"
# Only this new source is built; no tokenizer retraining or SFT dataset rebuilding.
python -m scripts.prepare_data --config tikmix_fm16/data.json --num-workers 4
python - "$OUT" <<'PY'
import os, json, sys, shutil
from pathlib import Path
from nanochat.dataset import list_parquet_files
root = Path(os.environ["NANOCHAT_BASE_DIR"])
out = Path(sys.argv[1])
for name in ("finemath16", "codeparrot"):
    m = root/"data"/name/"manifest.json"
    assert m.is_file(), m
    assert all(list_parquet_files(name, split) for split in ("train","val")), name
    d=json.loads(m.read_text())
    if name=="finemath16":
        spec=d.get("spec",{})
        # Pipeline schemas have varied. An explicit conflicting spec is always fatal.
        if isinstance(spec,dict) and "num_shards" in spec:
            assert int(spec["num_shards"])==16, spec
        if isinstance(spec,dict) and "registry" in spec:
            assert spec["registry"]=="finemath",spec
        print("FineMath16 manifest:",json.dumps(d,indent=2))
    shutil.copyfile(m,out/f"manifest_{name}.json")
for name in ("gsm8k","mbpp","tinygsm","smoltalk"):
    for split in ("train","val"):
        p=root/"data"/"sft"/name/f"{split}.jsonl"
        assert p.is_file() and p.stat().st_size>0,p
    m=root/"data"/"sft"/name/"manifest.json"
    assert m.is_file(),m
    shutil.copyfile(m,out/f"manifest_sft_{name}.json")
assert (root/"tokenizer"/"tokenizer.pkl").is_file()
assert (root/"tokenizer"/"token_bytes.pt").is_file()
print("Dataset and tokenizer checks passed.")
PY
printf '%s\n' "$COMMIT" > "$OUT/prepared.git"
touch "$OUT/prepared.done"
