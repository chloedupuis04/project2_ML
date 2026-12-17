"""Restore one campaign in a separate Git worktree; never launch training."""
import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PROXY = HERE / "01_proxy_transfer"
NATIVE = HERE / "02_native_finemath"
FM16 = HERE / "03_native_finemath16"

def git(project, *args, capture=False):
    return subprocess.run(
        ["git", "-C", str(project), *map(str, args)], check=True,
        text=True, stdout=subprocess.PIPE if capture else None,
    ).stdout

def files_in(source, destination):
    for path in sorted(source.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            yield path, destination / path.relative_to(source)

def overlay(campaign):
    if campaign == "proxy":
        yield from files_in(PROXY / "initial_tikmix", Path("."))
        for folder in ("tikmix_final_bundle", "tikmix_d14_bundle"):
            yield from files_in(PROXY / folder, Path(folder))
    elif campaign == "native":
        yield (PROXY / "initial_tikmix/nanochat/dataloader_tikmix.py",
               Path("nanochat/dataloader_tikmix.py"))
        yield from files_in(NATIVE / "tikmix_d14_native_final",
                            Path("tikmix_d14_native_final"))
        for script in sorted(NATIVE.glob("*.sh")):
            yield script, Path(script.name)
    else:
        yield from files_in(FM16 / "tikmix_fm16", Path("tikmix_fm16"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("proxy", "native", "fm16"))
    parser.add_argument("destination", type=Path,
                        help="new directory outside the main project checkout")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--revision", default="HEAD",
                        help="historical project Git commit or ref")
    args = parser.parse_args()
    project = Path(git(args.project.resolve(), "rev-parse", "--show-toplevel",
                       capture=True).strip()).resolve()
    dest = args.destination.resolve()
    if dest.exists() or dest.is_relative_to(project):
        parser.error("destination must not exist and must be outside the project")
    if not dest.parent.is_dir():
        parser.error("destination parent directory must already exist")
    revision = git(project, "rev-parse", "--verify", args.revision + "^{commit}",
                   capture=True).strip()
    manifest = list(overlay(args.campaign))
    if not manifest or not all(src.is_file() for src, _ in manifest):
        parser.error("incomplete handover snapshot")
    git(project, "worktree", "add", "--detach", dest, revision)
    for src, rel in manifest:
        target = dest / rel
        if not target.resolve().is_relative_to(dest):
            raise RuntimeError(f"Refusing path outside the replay worktree: {target}")
        if target.is_symlink():
            raise RuntimeError(f"Refusing to replace a symlink: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    print(f"Experiment {args.campaign}: {dest}")
    print(f"Base Git commit: {revision}")
    print("No jobs submitted, no datasets or checkpoints touched.")
    print("Inspect and commit the changes in this new worktree before training.")

if __name__ == "__main__":
    main()
