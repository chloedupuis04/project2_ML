"""Dry-run by default: prune only intermediate weights in known old d14 runs."""
import argparse
import getpass
import json
import os
import re
from pathlib import Path

BASE_TAGS = {
    "d14_tikmix_native_final_seed42",
    "d14_tikmix_native_final_seed123",
    "d14_tikmix_native_free_seed42",
    "d14_tikmix_native_late_seed42",
    "d14_tikmix_static_control_seed42",
    "d14_tikmix_final_3d_best_static",
    "d14_tikmix_final_2d_sparse_transfer",
    "d14_tikmix_final_2d_sparse_matched_static",
    "d14_tikmix_final_2d_best_static",
}
SFT_SUFFIXES = ("", "_sft_v2", "_sft_decay", "_sft_v2_decay",
                "_diag_microbatch8", "_diag_fresh_optimizer")
PATTERN = re.compile(r"(?:model_(\d+)\.pt|optim_(\d+)_rank\d+\.pt)$")


def candidates(root):
    for kind, tags in (
        ("base_checkpoints", BASE_TAGS),
        ("chatsft_checkpoints", {t+s for t in BASE_TAGS for s in SFT_SUFFIXES}),
    ):
        parent = root/kind
        if parent.is_symlink() or not parent.is_dir():
            print("Skipping missing or symlinked parent:", parent)
            continue
        for tag in sorted(tags):
            d = parent/tag
            if d.is_symlink() or not d.is_dir():
                continue
            models = sorted((int(m.group(1)),p) for p in d.iterdir()
                            if not p.is_symlink() and p.is_file()
                            and (m := re.fullmatch(r"model_(\d+)\.pt",p.name)))
            if not models:
                continue
            step, final_model = models[-1]
            meta = d/f"meta_{step:06d}.json"
            optim = d/f"optim_{step:06d}_rank0.pt"
            # Incomplete model directories are left untouched.
            if (kind=="base_checkpoints" and step!=4936
                    or any(p.is_symlink() or not p.is_file() or p.stat().st_size==0
                           for p in (final_model,meta,optim))):
                print("Skipping without complete final checkpoint:", d)
                continue
            try:
                if json.loads(meta.read_text())["step"] != step:
                    raise ValueError("step mismatch")
            except (ValueError,KeyError,OSError):
                print("Skipping invalid metadata:", d)
                continue
            for p in sorted(d.iterdir()):
                m = PATTERN.fullmatch(p.name)
                if m and not p.is_symlink() and p.is_file() and int(m.group(1) or m.group(2)) < step:
                    yield p


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true")
    a=p.parse_args()
    root=Path(f"/scratch/{getpass.getuser()}/nanochat_tikmix_final")
    if root.is_symlink() or not root.is_dir():
        raise SystemExit(f"Expected old, non-symlink scratch base: {root}")
    items=list(candidates(root))
    sizes=sum(p.stat().st_size for p in items)
    for p in items:
        print(f"{p.stat().st_size/2**30:6.2f} GiB  {p}")
    print(f"{len(items)} files; {sizes/2**30:.2f} GiB logical size.")
    print("Keeps all final weights, final optimizers, metadata, results and datasets.")
    if a.apply and items:
        print("Ensure no running or queued job needs the OLD intermediate checkpoints.")
        if input('Type DELETE INTERMEDIATE to proceed: ') != "DELETE INTERMEDIATE":
            raise SystemExit("Cancelled")
        for f in items:
            if f.is_symlink() or not f.is_file():
                raise SystemExit(f"Candidate changed: {f}")
            f.unlink()
        print("Removed listed intermediate checkpoints.")
    else:
        print("Dry-run; no files deleted.")


if __name__=="__main__":
    main()
