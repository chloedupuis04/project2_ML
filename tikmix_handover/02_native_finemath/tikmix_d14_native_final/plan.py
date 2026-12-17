"""Deterministic per-stage TiKMiX-D-inspired optimization and validation."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

STEPS = 4936
BOUNDARIES = (0, 494, 2471, 3459, STEPS)
NAMES = ('finemath', 'codeparrot')
REFERENCE = np.array([.7, .3])
RECIPE = 'gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def weights(w):
    return dict(zip(NAMES, map(float, w)))


def init():
    return {'comment': 'Native d14: future phases are placeholders until their live influence report',
            'validation_sources': weights(REFERENCE),
            'schedule': [{'start': a/STEPS, 'end': b/STEPS, 'sources': weights(REFERENCE)}
                         for a,b in zip(BOUNDARIES, BOUNDARIES[1:])]}


def vec(d):
    if set(d) != set(NAMES):
        raise ValueError('Wrong domains')
    v = np.array([d[k] for k in NAMES], dtype=float)
    if not np.isfinite(v).all() or not np.isclose(v.sum(), 1) or (v <= 0).any():
        raise ValueError('Invalid mixture')
    return v


def optimize(S, prior):
    # Keep our best corrected d8 sparse variant: sign-safe row normalization,
    # alpha=beta=gamma=1, fixed reference penalty delta=2, math in [0.55,0.85].
    # This is intentionally not the paper's hard Pareto constraint, which froze d8.
    S = np.asarray(S, dtype=float)
    if S.shape != (2,2) or not np.isfinite(S).all():
        raise ValueError('Invalid influence matrix')
    A = S/np.maximum(np.max(np.abs(S), axis=1), 1e-8)[:,None]
    def objective(w):
        p = A @ w
        entropy = -np.sum(w*np.log(np.maximum(w, 1e-15)))
        return float(np.std(p)-np.sum(p)-entropy+2*np.sum((w-REFERENCE)**2))
    r = minimize(objective, prior, method='SLSQP', bounds=[(.55,.85),(.15,.45)],
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],
                 options={'ftol':1e-11,'maxiter':500})
    if not r.success or abs(r.x.sum()-1)>1e-7 or not .55-1e-7<=r.x[0]<=.85+1e-7:
        raise RuntimeError(f'Optimization failed: {r.message}')
    w = np.array([float(np.clip(r.x[0], .55, .85)), 0.])
    w[1] = 1-w[0]
    if objective(w)>objective(prior)+1e-8:
        raise RuntimeError('Optimizer worsened objective')
    # Diagnostic only: exact strict Pareto feasible interval in this 2-domain case.
    slopes = S[:,0]-S[:,1]
    lo = prior[0] if (slopes>0).any() else 0.
    hi = prior[0] if (slopes<0).any() else 1.
    return w, {'normalized_S': A.tolist(), 'previous_objective': objective(prior),
               'new_objective': objective(w), 'objective_gain': objective(prior)-objective(w),
               'normalized_influence_change': (A@(w-prior)).tolist(),
               'strict_pareto_feasible_math_interval': [float(lo),float(hi)],
               'strict_pareto_satisfied': bool((S@(w-prior)>=-1e-10).all()),
               'total_variation': float(np.abs(w-prior).sum()/2),
               'alpha':1,'beta':1,'gamma':1,'delta':2,'math_bounds':[.55,.85]}


def update(cfg, report, step):
    i = BOUNDARIES.index(step)
    if i not in (1,2,3):
        raise ValueError('Not an influence boundary')
    prior = vec(cfg['schedule'][i-1]['sources'])
    if report['step'] != step or report['method'] != 'hessian':
        raise ValueError('Wrong influence checkpoint/method')
    if report['sources'] != list(NAMES) or report['targets'] != list(NAMES):
        raise ValueError('Wrong source/target order')
    if not np.allclose(vec(report['prior']),prior,rtol=0,atol=1e-9):
        raise ValueError('Influence prior must be the previous actual phase mixture')
    if report['damping'] != 5 or report.get('analysis_seed') != 1729:
        raise ValueError('Expected lambda 5 and fixed analysis seed 1729')
    if report['sequence_length'] != 1024 or report['batch_size'] != 1 or report['gradient_batches'] != 512 or report['curvature_batches_per_domain'] != 32 or len(report['diagnostics']) != 2:
        raise ValueError('Unexpected influence settings')
    if any(d['relative_residual'] is None or not 0<=d['relative_residual']<=.05 for d in report['diagnostics']):
        raise ValueError('Unconverged Hessian solve')
    w, diagnostic = optimize(report['S'], prior)
    diagnostic.update(step=step, previous=weights(prior), selected=weights(w), damping=report['damping'])
    # Future phases are provisional copies; never alter already-trained phases.
    for phase in cfg['schedule'][i:]:
        phase['sources'] = weights(w)
    return cfg,diagnostic


def validate_meta(meta, cfg, step, seed):
    assert meta['step']==step and meta['model_config']['n_layer']==14 and meta['batch_size']==512
    assert meta['device_batch_size']==16 and meta['max_seq_len']==1024
    assert meta['user_config']['seed']==seed and meta['user_config']['data_seed']==seed
    assert meta['native_rng_state']['cpu'] and meta['native_rng_state']['cuda']
    assert meta['user_config']['num_iterations']==STEPS and meta['user_config']['init_from'] is None
    assert meta['validation_mixture']==cfg['validation_sources']
    assert len(meta['mixture_schedule'])==4
    for a,b,p,q in zip(BOUNDARIES, BOUNDARIES[1:],cfg['schedule'],meta['mixture_schedule']):
        assert (q['start_step'],q['end_step'])==(a,b)
        assert np.allclose(vec(p['sources']),vec(q['sources']),rtol=0,atol=1e-10)
    f=meta['compute_ledger']['train_flops']
    assert f>0 and f* (STEPS+85)/step<=3e18, 'Maximum planned training exceeds budget'
    return f


def compare(alignment, old, new):
    reports = [alignment, old, new]
    labels = ['alignment', 'hessian_lambda10', 'hessian_lambda5']
    if [(r['method'],r['damping']) for r in reports] != [('alignment',5),('hessian',10),('hessian',5)]:
        raise ValueError('Wrong diagnostic methods')
    if any(r['step']!=494 or r['sources']!=list(NAMES) or r['targets']!=list(NAMES) or r.get('analysis_seed')!=1729 for r in reports):
        raise ValueError('Wrong diagnostic checkpoint, domains or seed')
    if len({r['sample_sha256'] for r in reports}) != 1:
        raise ValueError('Diagnostic sample batches differ: comparison invalid')
    prior=vec(new['prior'])
    if any(not np.allclose(vec(r['prior']),prior,atol=1e-9,rtol=0) for r in reports):
        raise ValueError('Diagnostic priors differ')
    out={}
    for label,r in zip(labels,reports):
        if r['method']=='hessian' and any(d['relative_residual'] is None or not 0<=d['relative_residual']<=.05 for d in r['diagnostics']):
            raise ValueError('Unconverged diagnostic')
        w,d=optimize(r['S'],prior)
        out[label]={'S':r['S'], 'proposed_mixture':weights(w), **d, 'cg':r['diagnostics'],
                    'elapsed_seconds':r['elapsed_seconds'],'peak_allocated_bytes':r['peak_allocated_bytes']}
    base=np.asarray(out['alignment']['normalized_S'])
    for label in labels:
        out[label]['normalized_distance_from_alignment']=float(np.linalg.norm(np.asarray(out[label]['normalized_S'])-base))
    return {'sample_sha256':new['sample_sha256'],'selected_method':'hessian_lambda5','methods':out}


def summary(out, cfg):
    avg=sum((b-a)*vec(p['sources']) for a,b,p in zip(BOUNDARIES,BOUNDARIES[1:],cfg['schedule']))/STEPS
    reports=[read(out/f'influence_{s:06d}.json') for s in BOUNDARIES[1:-1]]
    accounts=[read(p) for p in sorted(out.glob('attempts/*/report.json.account.json'))]
    data_flops=sum(r['gradient_flops_estimate']+r['curvature_flops_estimate_rough'] for r in accounts)
    selected_flops=sum(r['gradient_flops_estimate']+r['curvature_flops_estimate_rough'] for r in reports)
    assert len(accounts)>=5 and np.isfinite(data_flops) and data_flops>=selected_flops>0
    write(out/'mixture.json', cfg)
    write(out/'summary.json', {'scheduled_average':weights(avg), 'data_flops_estimate':data_flops,
        'selected_method_flops_estimate':selected_flops,'accounted_attempts':accounts,
        'note':'Approximate completed gradient/HVP FLOPs, includes diagnostics and recorded failed attempts; partial operations before interruption may be missing. Check final data card accounting.',
        'boundaries':list(BOUNDARIES), 'sft_recipe':RECIPE})
    return data_flops


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('init'); a.add_argument('output')
    a=sub.add_parser('prior'); a.add_argument('config'); a.add_argument('step',type=int)
    a=sub.add_parser('update'); a.add_argument('config'); a.add_argument('report'); a.add_argument('step',type=int); a.add_argument('output'); a.add_argument('diagnostics')
    a=sub.add_parser('validate'); a.add_argument('meta'); a.add_argument('config'); a.add_argument('step',type=int); a.add_argument('seed',type=int)
    a=sub.add_parser('compare'); a.add_argument('alignment'); a.add_argument('old'); a.add_argument('new'); a.add_argument('output')
    a=sub.add_parser('summary'); a.add_argument('out'); a.add_argument('config')
    args=p.parse_args()
    if args.cmd=='init': write(args.output,init())
    elif args.cmd=='prior':
        d=read(args.config)['schedule'][BOUNDARIES.index(args.step)-1]['sources']; vec(d)
        print(','.join(f'{n}:{d[n]:.17g}' for n in NAMES))
    elif args.cmd=='update':
        cfg,d=update(read(args.config),read(args.report),args.step)
        write(args.output,cfg); write(args.diagnostics,d); print(json.dumps(d,indent=2))
    elif args.cmd=='validate': print('Verified cumulative pretraining FLOPs:',validate_meta(read(args.meta),read(args.config),args.step,args.seed))
    elif args.cmd=='compare':
        d=compare(read(args.alignment),read(args.old),read(args.new)); write(args.output,d); print(json.dumps(d,indent=2))
    elif args.cmd=='summary': print(f'{summary(Path(args.out),read(args.config)):.17g}')

if __name__=='__main__': main()
