"""TiKMiX-D inspired group influence, with explicit damped Hessian approximation."""
import json
from pathlib import Path
import numpy as np
import torch
from nanochat.dataloader_tikmix import pure_loader


def estimate(model, tokenizer, device, T, prior, args, step):
    if args.fp8:
        raise ValueError('Influence mode does not support FP8')
    model.eval()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    names = list(prior)
    targets = args.influence_targets.split(',')
    if not set(targets) <= set(names) or len(set(targets)) != len(targets):
        raise ValueError('Targets must be distinct mixture source names')
    if min(args.influence_batches,args.influence_curvature_batches,args.influence_batch_size,args.influence_cg_steps) <= 0 or args.influence_damping <= 0:
        raise ValueError('Influence counts and damping must be positive')
    B = args.influence_batch_size
    tokens = {'gradient': 0, 'curvature': 0}
    def batches(name, split, count, skip=0):
        loader = pure_loader(tokenizer,B,T,split,name,device)
        for _ in range(skip): next(loader)
        for _ in range(count):
            x,y,_ = next(loader)
            yield x.clone(),y.clone()
    def flat(gs):
        return torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().reshape(-1) for p,g in zip(params,gs)])
    def grad(data, kind):
        acc = None; n=0
        for x,y in data:
            g=flat(torch.autograd.grad(model(x,y),params,allow_unused=True))
            acc = g if acc is None else acc.add_(g)
            n+=1; tokens[kind]+=x.numel()
        return acc/n
    train = [grad(batches(n,'train',args.influence_batches),'gradient') for n in names]
    val = [grad(batches(n,'val',args.influence_batches),'gradient') for n in targets]
    # Fixed curvature samples, separate from the initial training gradient samples.
    curvature = [(prior[n]/args.influence_curvature_batches,x,y) for n in names
                 for x,y in batches(n,'train',args.influence_curvature_batches,args.influence_batches)]
    def hv(v):
        out=torch.zeros_like(v)
        for weight,x,y in curvature:
            # Math SDPA supports double backward; custom attention kernels may not.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                g=torch.autograd.grad(model(x,y),params,create_graph=True,allow_unused=True)
                offset=0; terms=[]
                for p,gi in zip(params,g):
                    vi=v[offset:offset+p.numel()].view_as(p); offset+=p.numel()
                    if gi is not None and gi.requires_grad: terms.append((gi.float()*vi).sum())
                h=torch.autograd.grad(sum(terms),params,allow_unused=True)
            out.add_(flat(h),alpha=weight); tokens['curvature']+=x.numel()
        return out
    def solve(b):
        # CG requires positive definite damped Hessian; fail rather than silently use invalid scores.
        x=torch.zeros_like(b); r=b.clone(); p=r.clone(); rr=torch.dot(r,r); norm=rr.sqrt().item()
        if norm==0: return x,0.,0
        for k in range(args.influence_cg_steps):
            ap=hv(p)+args.influence_damping*p
            pap=torch.dot(p,ap)
            if not torch.isfinite(pap) or pap.item()<=0:
                raise RuntimeError('Nonpositive curvature: increase --influence-damping or use --influence-method alignment for a diagnostic only')
            a=rr/pap; x.add_(p*a); r.sub_(ap*a); new=torch.dot(r,r)
            if new.sqrt().item()/norm <= args.influence_tol: break
            p=r+p*(new/rr); rr=new
        residual=(hv(x)+args.influence_damping*x-b).norm().item()/norm
        if not np.isfinite(residual) or residual>args.influence_tol:
            raise RuntimeError(f'CG residual {residual:.3g} exceeds tolerance; increase iterations/damping')
        return x,residual,k+1
    S=[]; diagnostics=[]
    for g in val:
        if args.influence_method=='hessian':
            try: u,res,it=solve(g)
            except RuntimeError as e: raise RuntimeError(f'Hessian solve failed: {e}. Double backward may require disabling custom attention or using a compatible GPU/backend.') from e
        else: u,res,it=g,None,0
        S.append([torch.dot(u,h).item() for h in train]); diagnostics.append({'relative_residual':res,'iterations':it})
    if not np.isfinite(S).all(): raise RuntimeError('Nonfinite influence scores')
    result={'step':step,'sources':names,'targets':targets,'prior':prior,'S':S,'method':args.influence_method,
            'damping':args.influence_damping,'diagnostics':diagnostics,'tokens_processed':tokens,
            'sequence_length':T,'batch_size':B,'gradient_batches':args.influence_batches,
            'curvature_batches_per_domain':args.influence_curvature_batches,
            'gradient_flops_estimate':tokens['gradient']*model.estimate_flops(),
            'curvature_flops_estimate_rough':tokens['curvature']*2*model.estimate_flops()}
    path=Path(args.influence_output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
