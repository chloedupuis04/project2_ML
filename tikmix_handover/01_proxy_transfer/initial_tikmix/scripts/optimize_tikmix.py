"""Offline TiKMiX-D optimization and threshold-based phase selection."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize


def optimize(S,prior,alpha=1.,beta=1.,gamma=1.,floor=0.0,pareto=True): # optimization objective function
    S=np.asarray(S,dtype=float); prior=np.asarray(prior,dtype=float)
    # Paper Eq. 9 uses row maximum. Absolute max is a sign-safe extension
    # for rows with entirely nonpositive scores.
    scale=np.maximum(np.max(np.abs(S),axis=1),1e-8)
    A=S/scale[:,None]
    def objective(w):
        p=A@w; entropy=-np.sum(w*np.log(np.maximum(w,1e-15)))
        return alpha*np.std(p)-beta*np.sum(p)-gamma*entropy
    constraints=[{'type':'eq','fun':lambda w:w.sum()-1}]
    if pareto: constraints.append({'type':'ineq','fun':lambda w:A@(w-prior)})
    if np.any(prior<floor): raise ValueError('Prior violates minimum weight')
    r=minimize(objective,prior,method='SLSQP',bounds=[(floor,1)]*len(prior),constraints=constraints,options={'ftol':1e-11,'maxiter':500})
    if not r.success or abs(r.x.sum()-1)>1e-7 or np.min(r.x)<floor-1e-8 or (pareto and np.min(A@(r.x-prior))<-1e-7):
        raise RuntimeError(f'SLSQP failed: {r.message}')
    return r.x,objective(prior)-objective(r.x)


def main():
    p=argparse.ArgumentParser(); p.add_argument('reports',nargs='+'); p.add_argument('--steps',type=int,required=True); p.add_argument('--output',required=True)
    p.add_argument('--alpha',type=float,default=1); p.add_argument('--beta',type=float,default=1); p.add_argument('--gamma',type=float,default=1)
    p.add_argument('--floor',type=float,default=0.0); p.add_argument('--threshold',type=float,default=.10); p.add_argument('--min-gain',type=float,default=.001); p.add_argument('--min-phase-steps',type=int,default=250); p.add_argument('--no-pareto',action='store_true'); a=p.parse_args()
    reports=sorted([json.loads(Path(f).read_text()) for f in a.reports],key=lambda r:r['step']); first=reports[0]; names=first['sources']; baseline=np.array([first['prior'][n] for n in names]); current=baseline.copy(); start=0; phases=[]; diagnostics=[]
    if a.steps<=0 or not 0<=a.floor<1/len(names) or a.min_phase_steps<1 or not 0<=a.threshold<=1: raise ValueError('Invalid schedule settings')
    seen=set()
    for r in reports:
        t=r['step']; S=np.array(r['S']);
        if t in seen or not 0<=t<=a.steps or r['sources']!=names or r['targets']!=first['targets'] or r['method']!=first['method'] or r['prior']!=first['prior'] or r['damping']!=first['damping'] or r['sequence_length']!=first['sequence_length'] or S.shape!=(len(first['targets']),len(names)) or not np.isfinite(S).all(): raise ValueError('Inconsistent reports')
        seen.add(t)
        w,gain=optimize(S,current,a.alpha,a.beta,a.gamma,a.floor,not a.no_pareto); distance=float(np.abs(w-current).sum()/2)
        change=t<a.steps and (t==0 or t-start>=a.min_phase_steps) and a.steps-t>=a.min_phase_steps and distance>=a.threshold and gain>=a.min_gain
        diagnostics.append({'step':t,'candidate':dict(zip(names,w.tolist())),'distance':distance,'objective_gain':gain,'accepted':bool(change)})
        if change:
            if t>start: phases.append({'start':start/a.steps,'end':t/a.steps,'sources':dict(zip(names,current.tolist()))})
            current=w; start=t
    phases.append({'start':start/a.steps,'end':1.,'sources':dict(zip(names,current.tolist()))})
    out={'comment':'Offline TiKMiX-D inspired schedule; boundaries use threshold heuristic','schedule':phases,'validation_sources':dict(zip(names,baseline.tolist()))}
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(out,indent=2)); path.with_suffix('.diagnostics.json').write_text(json.dumps(diagnostics,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
