"""Pure-domain packed rows; mixture weights refer to actual target tokens."""
import torch
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as original
from nanochat.dataset import list_parquet_files


def pure_loader(tokenizer, B, T, split, name, device, resume=None):
    if not list_parquet_files(name, split):
        raise ValueError(f'Missing {split} data for {name}')
    return original(tokenizer, B, T, split=split, mixture=[(name, 1.)],
                    device=device, resume_state_dict=resume)


def packed_mixture_loader(tokenizer, B, T, split, mixture, device, resume_state_dict=None):
    # Each row has exactly T targets from one domain, including BOS targets.
    # Deficit scheduling makes the realized proportions track requested weights.
    names = [n for n, _ in mixture]
    weights = dict(mixture)
    resume = resume_state_dict or {'sources': {}, 'tokens': {}}
    states = dict(resume['sources'])
    counts = {n: int(resume['tokens'].get(n, 0)) for n in names}
    loaders = {n: pure_loader(tokenizer, 1, T, split, n, device,
               {'sources': {n: states[n]}, 'tokens': {n: 0}} if n in states else None)
               for n in names}
    x = torch.empty((B,T), dtype=torch.long, device=device)
    y = torch.empty_like(x)
    while True:
        for r in range(B):
            total = sum(counts.values())
            n = max(names, key=lambda n: weights[n]*(total+T)-counts[n])
            a,b,s = next(loaders[n])
            x[r].copy_(a[0]); y[r].copy_(b[0])
            states[n] = s['sources'][n]
            counts[n] += T
        yield x,y,{'sources': {n: dict(s) for n,s in states.items()}, 'tokens': dict(counts)}
