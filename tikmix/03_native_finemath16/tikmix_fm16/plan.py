"""Mixture optimization and checkpoint provenance for the FineMath-16 campaign."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

STEPS = 4936
BOUNDARIES = (0, 494, 2471, 3459, STEPS)
NAMES = ("finemath16", "codeparrot")
REFERENCE = np.array([0.7, 0.3])
RECIPE = "gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:0"
PRETRAIN_FLOPS = 2.9490085400621875e18
SFT_FLOPS = 9.55918489485312e15


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def weights(w):
    return dict(zip(NAMES, map(float, w)))


def vec(d):
    if set(d) != set(NAMES):
        raise ValueError(f"Unexpected domains: {d}")
    w = np.array([d[k] for k in NAMES], dtype=float)
    if not np.isfinite(w).all() or not np.isclose(w.sum(), 1) or (w <= 0).any():
        raise ValueError(f"Invalid mixture: {w}")
    return w


def initial():
    return {
        "validation_sources": weights(REFERENCE),
        "schedule": [{"start": a / STEPS, "end": b / STEPS,
                      "sources": weights(REFERENCE)}
                     for a, b in zip(BOUNDARIES, BOUNDARIES[1:])],
    }


def optimize(S, prior, free=False):
    S = np.asarray(S, dtype=float)
    if S.shape != (2, 2) or not np.isfinite(S).all():
        raise ValueError("Invalid influence matrix")
    A = S / np.maximum(np.max(np.abs(S), axis=1), 1e-8)[:, None]
    lo, hi, delta = (0., 1., 0.) if free else (.55, .85, 2.)
    def obj(p):
        w = np.array([p, 1 - p])
        q = A @ w
        entropy = -np.sum(w * np.log(np.maximum(w, 1e-15)))
        return float(np.std(q) - np.sum(q) - entropy + delta * np.sum((w - REFERENCE)**2))
    fit = minimize_scalar(obj, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-12, "maxiter": 500})
    if not fit.success:
        raise RuntimeError(fit.message)
    # Explicitly assess the endpoints too, so constrained optima can lie on bounds.
    p = min((p for p in (float(fit.x), lo, hi, float(prior[0]))
             if lo <= p <= hi), key=obj)
    w = np.array([p, 1-p])
    if (w <= 0).any() or obj(p) > obj(prior[0]) + 1e-8:
        raise RuntimeError("Degenerate or worsened optimization")
    slopes = S[:, 0] - S[:, 1]
    return w, {
        "normalized_S": A.tolist(),
        "previous_objective": obj(prior[0]), "new_objective": obj(p),
        "objective_gain": obj(prior[0]) - obj(p),
        "normalized_influence_change": (A @ (w-prior)).tolist(),
        "strict_pareto_feasible_math_interval": [
            float(prior[0]) if (slopes > 0).any() else 0.,
            float(prior[0]) if (slopes < 0).any() else 1.],
        "strict_pareto_satisfied": bool((S @ (w-prior) >= -1e-10).all()),
        "total_variation": float(np.abs(w-prior).sum()/2),
        "alpha": 1, "beta": 1, "gamma": 1, "delta": delta,
        "math_bounds": [lo, hi],
    }


def update(cfg, report, step, free):
    i = BOUNDARIES.index(step)
    assert i in (1, 2, 3)
    prior = vec(cfg["schedule"][i-1]["sources"])
    assert report["step"] == step and report["method"] == "hessian"
    assert report["sources"] == list(NAMES) and report["targets"] == list(NAMES)
    assert np.allclose(vec(report["prior"]), prior, rtol=0, atol=1e-9)
    assert report["damping"] == 5 and report["analysis_seed"] == 1729
    assert report["sequence_length"] == 1024 and report["batch_size"] == 1
    assert report["gradient_batches"] == 512 and report["curvature_batches_per_domain"] == 32
    assert len(report["diagnostics"]) == 2
    assert all(0 <= r["relative_residual"] <= .05 for r in report["diagnostics"])
    w, diag = optimize(report["S"], prior, free)
    for p in cfg["schedule"][i:]:
        p["sources"] = weights(w)
    diag.update(step=step, previous=weights(prior), selected=weights(w), damping=5)
    return cfg, diag


def validate(meta, cfg, step, seed, tag):
    assert meta["step"] == step and meta["batch_size"] == 512
    assert meta["max_seq_len"] == 1024 and meta["device_batch_size"] == 8
    m = meta["model_config"]
    assert (m["n_layer"], m["n_embd"], m["n_head"], m["sequence_len"], m["window_pattern"]) == (14, 896, 7, 1024, "L")
    args = meta["user_config"]
    assert args["seed"] == seed and args["model_tag"] == tag
    assert args["num_iterations"] == STEPS and args["init_from"] is None
    assert meta["native_rng_state"]["cpu"] and meta["native_rng_state"]["cuda"]
    assert meta["validation_mixture"] == cfg["validation_sources"]
    assert len(meta["mixture_schedule"]) == 4
    for a,b,p,q in zip(BOUNDARIES, BOUNDARIES[1:], cfg["schedule"], meta["mixture_schedule"]):
        assert (q["start_step"], q["end_step"]) == (a,b)
        assert np.allclose(vec(p["sources"]), vec(q["sources"]), rtol=0, atol=1e-9)
    f = meta["compute_ledger"]["train_flops"]
    assert np.isclose(f, PRETRAIN_FLOPS * step / STEPS, rtol=1e-6)
    assert PRETRAIN_FLOPS + SFT_FLOPS <= 3e18
    print(f"Verified checkpoint {tag}:{step}, cumulative FLOPs {f:.6e}")


def branch(source_out, source_base, out, base, tag):
    source_out, source_base, out, base = map(Path, (source_out, source_base, out, base))
    mark = out / "stage_000494.done"
    cfg = read(source_out / "schedule_000000.json")
    files = ["model_000494.pt", "optim_000494_rank0.pt", "meta_000494.json"]
    if mark.exists():
        assert all((base/n).is_file() and (base/n).stat().st_size for n in files)
        validate(read(base/files[2]), cfg, 494, 42, tag)
        return
    assert (source_out/"stage_000494.done").is_file(), "Shared warmup is not complete"
    assert not base.exists(), f"Unconfirmed branch directory: {base}"
    assert all((source_base/n).is_file() and (source_base/n).stat().st_size for n in files)
    meta = read(source_base/files[2])
    assert meta == read(source_out/"meta_000494.json")
    validate(meta, cfg, 494, 42, "d14_fm16_A")
    base.parent.mkdir(parents=True, exist_ok=True)
    tmp = base.with_name(base.name + ".branch_tmp")
    tmp.mkdir()
    for n in files[:2]:
        shutil.copyfile(source_base/n, tmp/n)
    write(out/"source_meta_000494.json", meta)
    meta["user_config"]["model_tag"] = tag
    write(tmp/files[2], meta)
    validate(meta, cfg, 494, 42, tag)
    write(out/"schedule_000000.json", cfg)
    write(out/"meta_000494.json", meta)
    write(out/"branch_provenance.json", {
        "parent": "d14_fm16_A:494", "new_tag": tag,
        "shared_pretraining_flops": meta["compute_ledger"]["train_flops"],
        "source_commit": (source_out/"git_commit.txt").read_text().strip(),
    })
    tmp.rename(base)
    mark.touch()


def summarize(out, cfg, static):
    out = Path(out)
    avg = sum((b-a)*vec(p["sources"]) for a,b,p in zip(BOUNDARIES,BOUNDARIES[1:],cfg["schedule"])) / STEPS
    accounts = [read(p) for p in sorted(out.glob("attempts/*/report.json.account.json"))]
    cost = sum(r["gradient_flops_estimate"] + r["curvature_flops_estimate_rough"] for r in accounts)
    if not static:
        assert all((out/f"influence_{s:06d}.json").is_file() for s in BOUNDARIES[1:-1])
        assert len(accounts) >= 3 and np.isfinite(cost) and cost > 0
    else:
        assert not accounts
    write(out/"mixture.json", cfg)
    write(out/"summary.json", {"scheduled_average": weights(avg), "data_flops_estimate": cost,
                               "boundaries": list(BOUNDARIES), "sft_recipe": RECIPE,
                               "accounted_attempts": accounts})
    print(f"{cost:.17g}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("out")
    a = sub.add_parser("prior"); a.add_argument("cfg"); a.add_argument("step",type=int)
    a = sub.add_parser("update"); a.add_argument("cfg"); a.add_argument("report"); a.add_argument("step",type=int); a.add_argument("out"); a.add_argument("decision"); a.add_argument("--free", action="store_true")
    a = sub.add_parser("validate"); a.add_argument("meta"); a.add_argument("cfg"); a.add_argument("step",type=int); a.add_argument("seed",type=int); a.add_argument("tag")
    a = sub.add_parser("branch"); a.add_argument("source_out"); a.add_argument("source_base"); a.add_argument("out"); a.add_argument("base"); a.add_argument("tag")
    a = sub.add_parser("summary"); a.add_argument("out"); a.add_argument("cfg"); a.add_argument("--static",action="store_true")
    x = p.parse_args()
    if x.cmd == "init": write(x.out, initial())
    elif x.cmd == "prior":
        w = vec(read(x.cfg)["schedule"][BOUNDARIES.index(x.step)-1]["sources"])
        print(",".join(f"{n}:{v:.17g}" for n,v in zip(NAMES,w)))
    elif x.cmd == "update":
        cfg,d = update(read(x.cfg), read(x.report),x.step,x.free)
        write(x.out,cfg); write(x.decision,d); print(json.dumps(d,indent=2))
    elif x.cmd == "validate": validate(read(x.meta),read(x.cfg),x.step,x.seed,x.tag)
    elif x.cmd == "branch": branch(x.source_out,x.source_base,x.out,x.base,x.tag)
    elif x.cmd == "summary": summarize(x.out,read(x.cfg),x.static)

if __name__ == "__main__":
    main()
