#!/usr/bin/env python3
"""Offline, duration-weighted TiKMiX-inspired ablations; no GPU needed."""
import json, csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent
T=1908
FULL=[191,573,955,1337,1719]
SPARSE=[191,955,1337]

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')

def solve(reports, *, init=False, sparse=False, guard=False, cap_only=False,
          matched=False, alpha=1.,beta=1.,gamma=1.,delta=2.,web_cap=.10,epsilon=None):
    names=reports[0]['sources']; prior=np.array([reports[0]['prior'][n] for n in names]); n=len(names)
    points=([0] if init else [])+(SPARSE if sparse else FULL)
    matrices={r['step']:np.array(r['S']) for r in reports}
    ends=points[1:]+[T]; durations=np.array(ends)-points; d=durations/T
    A=np.stack([matrices[t]/np.maximum(np.max(np.abs(matrices[t]),axis=1),1e-8)[:,None] for t in points]); fixed=points[0]/T
    bounds=[(0.,1.)]*n
    if guard:
        bounds[names.index('finemath')]=(.55,.85)
    if (guard or cap_only) and 'fineweb' in names:
        bounds[names.index('fineweb')]=(0.,.15)
    def mean(x): return fixed*prior+d@x.reshape(-1,n)
    def loss(x):
        w=x.reshape(-1,n); p=np.einsum('kij,kj->ki',A,w)
        entropy=-np.sum(w*np.log(np.maximum(w,1e-15)),axis=1)
        return float(d@(alpha*np.std(p,axis=1)-beta*np.sum(p,axis=1)-gamma*entropy+(delta if guard else 0)*np.sum((w-prior)**2,axis=1)))
    cons=[{'type':'eq','fun':lambda x: x.reshape(-1,n).sum(axis=1)-1}]
    if matched:
        # Drop last coordinate: redundant with the phase simplex constraints.
        cons.append({'type':'eq','fun':lambda x:(mean(x)-prior)[:-1]})
    elif (guard or cap_only) and 'fineweb' in names:
        cons.append({'type':'ineq','fun':lambda x:web_cap-mean(x)[names.index('fineweb')]})
    if epsilon is not None:
        cons.append({'type':'ineq','fun':lambda x: (np.einsum('kij,kj->ki',A,x.reshape(-1,n)-prior)+epsilon).ravel()})
    x0=np.tile(prior,len(points))
    result=minimize(loss,x0,method='SLSQP',bounds=bounds*len(points),constraints=cons,options={'ftol':1e-11,'maxiter':1500})
    if not result.success: raise RuntimeError(result.message)
    for c in cons:
        v=np.asarray(c['fun'](result.x)); assert (np.max(np.abs(v)) if c['type']=='eq' else max(0,-np.min(v)))<1e-7
    assert all(lo-1e-7<=v<=hi+1e-7 for v,(lo,hi) in zip(result.x,bounds*len(points)))
    # Keep warmup and fixed checkpoint boundaries. Merge exactly equivalent adjacent phases only.
    phases=[]
    def add(a,b,w):
        w=np.maximum(w,0); w=w/w.sum()
        if phases and np.max(np.abs(np.array(list(phases[-1]['sources'].values()))-w))<1e-8:
            phases[-1]['end']=b/T
        else: phases.append({'start':a/T,'end':b/T,'sources':dict(zip(names,w.tolist()))})
    if fixed: add(0,points[0],prior)
    for a,b,w in zip(points,ends,result.x.reshape(-1,n)): add(a,b,w)
    out={'comment':'Final offline TiKMiX-inspired ablation; fixed checkpoint intervals, no strict Pareto constraint', 'schedule':phases,'validation_sources':dict(zip(names,prior.tolist()))}
    return out,{'objective':loss(result.x),'prior_objective':loss(x0),'parameters':dict(init=init,sparse=sparse,guard=guard,cap_only=cap_only,matched=matched,alpha=alpha,beta=beta,gamma=gamma,delta=delta if guard else 0,web_cap=web_cap,epsilon=epsilon)}

def average(cfg):
    return {n:sum((round(p['end']*T)-round(p['start']*T))*p['sources'][n] for p in cfg['schedule'])/T for n in cfg['schedule'][0]['sources']}

def main():
    rows=[]
    def save(name,cfg,notes,details=None):
        avg=average(cfg); dump(ROOT/'configs'/f'{name}.json',cfg)
        rows.append({'id':name,'phases':len(cfg['schedule']),'fineweb':avg.get('fineweb',0),'finemath':avg['finemath'],'codeparrot':avg['codeparrot'],'notes':notes,'details':details or {}})
    for group in ('2d','3d'):
        reports=[json.loads(p.read_text()) for p in (ROOT/'reports'/group).glob('S_*.json')]; reports.sort(key=lambda r:r['step'])
        assert [r['step'] for r in reports]==[0]+FULL
        for r in reports:
            assert r['sources']==reports[0]['sources'] and r['targets']==reports[0]['targets'] and r['prior']==reports[0]['prior'] and r['method']=='hessian' and r['damping']==reports[0]['damping'] and np.isfinite(r['S']).all()
        cases=[('free_init',dict(init=True),'Unconstrained reference including initialization'),('free_warm',{},'Static first 191 steps; otherwise free'),('guard_warm',dict(guard=True),'Warmup, prior penalty, math bounds, web caps if applicable'),('guard_mean',dict(guard=True,matched=True),'Same as guard_warm, exact original scheduled average'),('guard_sparse',dict(guard=True,sparse=True),'Same as guard_warm, three influence checkpoints'),('guard_coeff',dict(guard=True,alpha=.5,beta=2.,gamma=.1),'Same as guard_warm, alternative objective coefficients'),('guard_relax',dict(guard=True,epsilon=.10),'Guarded warmup with relaxed Pareto vs fixed reference')]
        if group=='3d': cases.extend([('cap_warm',dict(cap_only=True),'Same as free_warm but only FineWeb caps added'),('guard_web5',dict(guard=True,web_cap=.05),'Guarded warmup, tighter 5% overall FineWeb cap')])
        for key,kwargs,notes in cases:
            cfg,details=solve(reports,**kwargs); save(f'{group}_{key}',cfg,notes,details)
            if key=='guard_warm':
                matched={'comment':'Static control for guarded dynamic schedule','schedule':[{'start':0.,'end':1.,'sources':average(cfg)}],'validation_sources':cfg['validation_sources']}
                save(f'{group}_guard_static',matched,'Matched static control for guard_warm')
        # One-factor objective sensitivity on CPU, not additional GPU jobs.
        sweep={}
        for param,values in [('alpha',[0.,.5,2.]),('beta',[.5,2.,4.]),('gamma',[0.,.1,.5]),('delta',[.5,1.,5.])]:
            for val in values:
                cfg,details=solve(reports,guard=True,**{param:val}); sweep[f'{param}_{val}']={'average':average(cfg),'schedule':cfg['schedule'],'details':details}
        dump(ROOT/f'{group}_cpu_sweep.json',sweep)
    old=json.loads((ROOT/'reports'/'3d_original_schedule.json').read_text()); save('3d_original_static',{'comment':'Static control for original failed dynamic schedule','schedule':[{'start':0.,'end':1.,'sources':average(old)}],'validation_sources':old['validation_sources']},'Matched static control for original 8.43% TiKMiX')
    dump(ROOT/'manifest.json',rows)
    with (ROOT/'manifest.tsv').open('w') as f:
        for r in rows: f.write(r['id']+'\n')
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','phases','fineweb','finemath','codeparrot','notes'],extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    for r in rows: print(r['id'],r['phases'],*[f"{r[n]*100:.2f}%" for n in ('fineweb','finemath','codeparrot')])
if __name__=='__main__': main()
