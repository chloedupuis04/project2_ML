# Replaying an experiment in isolation

The handover itself belongs entirely under `tikmix_handover/`. Adding it to
Git does not change any of the project's original training or evaluation files.

The historical launchers are preserved instead of rewriting their paths or
training parameters. They expect to run from a repository root. If a fresh
reproduction is needed, use the optional utility to create a separate Git
worktree outside the main project directory. The utility installs the
selected experiment's files in that new checkout only; it never trains,
submits jobs, installs dependencies, or deletes any data.

Run from the main project repository:

```bash
python tikmix_handover/prepare_replay.py proxy ../tikmix_proxy_replay
python tikmix_handover/prepare_replay.py native ../tikmix_native_replay --revision aa15f29c322dbe01a583aca30cabfc52882a20b8
python tikmix_handover/prepare_replay.py fm16 ../tikmix_fm16_replay
```

Choose only the campaign you need. For exact historical reproduction, select
the revision recorded by that campaign using `--revision <commit>`. The
destination must be a new directory outside the project. Git tracks the
additional worktree, but the main checkout, index and branch remain unchanged.

The replay starts detached at the selected commit. In the *new* worktree,
review `git status` and `git diff`, create a uniquely named replay branch,
commit the experiment-specific changes, and set up the project's Python
environment (see the project README). The archived runners check commit
consistency; use a new run rather than attempting to resume old jobs from a
new commit. The `*_pc.sh` files are separately preserved historical variants,
not replacements for the recorded campaign launchers.

For fresh GPU runs, configure an independent scratch location and prepared
data/tokenizer. Several legacy launchers default to historic scratch paths;
the SFT follow-up launchers also set their path explicitly. Review these
settings in the replay checkout so that a new run cannot collide with saved
checkpoints. For FineMath-16, use `FM16_BASE` to select a new scratch
directory and `FM16_OLD_BASE` for the prepared-source root. Do not run a
cleanup script against data still used by another job.

The original running jobs on Kuma should remain completely untouched.
Use their existing project checkout and result directories to collect final
evaluations, not this replay facility. No GPU run is required to push the
handover.
