"""Preview or delete only d8 checkpoint weight/optimizer files; keep metadata."""
import argparse
import os
from pathlib import Path


def candidates(roots):
    seen = set()
    for root in roots:
        for category in ('base_checkpoints', 'chatsft_checkpoints'):
            parent = root / category
            if not parent.is_dir() or parent.is_symlink():
                continue
            for run in sorted(parent.iterdir()):
                if not run.is_dir() or run.is_symlink() or not (run.name == 'd8' or run.name.startswith('d8_')):
                    continue
                for f in sorted(run.iterdir()):
                    if (f.is_symlink() or not f.is_file() or f.suffix != '.pt' or
                            not f.name.startswith(('model_', 'optim_'))):
                        continue
                    # Avoid double counting if roots point to the same directory.
                    path = f.resolve()
                    if path in seen:
                        continue
                    seen.add(path)
                    yield f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true', help='Actually delete after explicit confirmation')
    args = p.parse_args()
    home = Path.home()/'.cache/nanochat'
    scratch = Path(os.environ.get('NANOCHAT_BASE_DIR', f'/scratch/{os.environ["USER"]}/nanochat_tikmix_final'))
    expected = Path('/scratch')/os.environ['USER']/'nanochat_tikmix_final'
    if scratch.resolve() != expected.resolve():
        p.error(f'Expected NANOCHAT_BASE_DIR={expected}; got {scratch}. Refusing cleanup.')
    files = list(candidates([home, scratch]))
    sizes = {}
    for f in files:
        sizes[f.parent] = sizes.get(f.parent, 0) + f.stat().st_size
    for run, size in sizes.items():
        print(f'{size/2**30:8.2f} GiB  {run}')
    print(f'{len(files)} files; {sum(sizes.values())/2**30:.2f} GiB logical bytes. Metadata and logs stay intact.')
    if not args.apply or not files:
        print('Dry run: nothing deleted.' if not args.apply else 'Nothing to delete.')
        return
    print('Only proceed if ALL listed d8 weights and optimizer states are obsolete, no jobs need them, and results are backed up.')
    if input('Type DELETE-D8 to proceed: ') != 'DELETE-D8':
        print('Cancelled.'); return
    for f in files:
        if f.is_symlink() or not f.is_file():
            raise RuntimeError(f'File changed during cleanup: {f}')
        f.unlink()
    print(f'Deleted {len(files)} d8 model/optimizer files. All metadata, d14 runs and data were left alone.')


if __name__ == '__main__':
    main()
