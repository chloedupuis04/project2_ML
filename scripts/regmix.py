"""
RegMix: predict the best pretraining mixture from small proxy runs (Liu et al., 2025, arXiv:2407.01492).

The method of the paper, at our scale:
  1. train many small proxy models, each on a different mixture        (runs/d8mixtures.sh, configs/mixtures/regmix.csv)
  2. fit a regression: mixture weights -> target metric                  (here)
  3. simulate: predict the target for many random mixtures, average the top-k as the optimum   (here)
  4. train the large model on that optimum, assuming the ranking of mixtures carries over (rank invariance)

Differences with the paper, because we have ~17 proxies instead of 512:
  - regression: linear, quadratic (Scheffé) and Gaussian-kernel ridge models, instead of LightGBM (too few points for trees)
  - target: the official validation score (or one subset, or the SFT validation bpb, the closest to the paper's
    validation loss), not a pretraining loss
  - uncertainty: bootstrap over the proxy runs, to see how stable the optimum is

    python -m scripts.regmix                                   # score, old SFT results (results/mXX.json)
    python -m scripts.regmix --suffix _bsft                    # results with the baseline SFT (results/mXX_bsft.json)
    python -m scripts.regmix --target sft_bpb                  # SFT validation bpb, read from logs/d8mixtures
    python -m scripts.regmix --target math --cap codeparrot:0.3
    python -m scripts.regmix --suffix _bsft --cap codeparrot:0.3 --plot results/regmix_bsft.png
Exploration only: it reads results and logs, trains nothing, costs no budget.
"""

import os
import re
import csv
import json
import glob
import argparse

import numpy as np

SUBSETS = ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]
TARGETS = ["score", "math", "code", "sft_bpb"] + SUBSETS

parser = argparse.ArgumentParser(description="RegMix regression over the d8 proxy runs")
parser.add_argument("--mixtures", default="configs/mixtures/regmix.csv", help="csv: id, then one weight column per source")
parser.add_argument("--results", default="results", help="directory of the evaluation json files (<id><suffix>.json)")
parser.add_argument("--logs", default="logs/d8mixtures", help="directory of the run logs (for --target sft_bpb)")
parser.add_argument("--suffix", default="", help="results of an SFT variant, e.g. _bsft")
parser.add_argument("--target", default="score", choices=TARGETS)
parser.add_argument("--samples", type=int, default=1_000_000, help="random mixtures simulated")
parser.add_argument("--top", type=int, default=100, help="the optimum is the mean of the top-k simulated mixtures (as the paper)")
parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples of the proxy runs (0 = off)")
parser.add_argument("--cap", default="", help="upper bounds on shares, e.g. codeparrot:0.3 (data available for the large run)")
parser.add_argument("--compare", default="m16", help="a proxy id to compare with the optimum")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--plot", default="", help="save a ternary heatmap of the fitted surface and the measured runs (png path)")
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

# -----------------------------------------------------------------------------
# Data: mixtures and their measured target

with open(args.mixtures, newline="") as f:
    rows = list(csv.DictReader(f))
sources = [k for k in rows[0] if k != "id"]


def sft_bpb_from_logs(sft_tag):
    """Last 'Minimum validation bpb' of the log whose SFT checkpoint is sft_tag (the SFT val set is the same for all runs)."""
    for path in sorted(glob.glob(os.path.join(args.logs, "*.log"))):
        text = open(path, errors="replace").read()
        if f"/chatsft_checkpoints/{sft_tag}/" in text:
            found = re.findall(r"Minimum validation bpb: ([\d.]+)", text)
            if found:
                return float(found[-1])
    return None


def target_of(run_id):
    if args.target == "sft_bpb":
        return sft_bpb_from_logs(f"d8_{run_id}{args.suffix}")
    path = os.path.join(args.results, f"{run_id}{args.suffix}.json")
    if not os.path.exists(path):
        return None
    s = json.load(open(path))["summary"]
    if args.target == "score":
        return 100 * s["final_score"]
    if args.target in ("math", "code"):
        return 100 * s["families"][args.target]
    return 100 * s["subsets"][f"{'math' if args.target in ('arithmetic', 'gsm8k_easy') else 'code'}/{args.target}"]["accuracy"]


ids, W, y = [], [], []
for r in rows:
    v = target_of(r["id"])
    if v is None:
        print(f"skip {r['id']}: no result for target '{args.target}' (suffix '{args.suffix}')")
        continue
    w = np.array([float(r[s]) for s in sources])
    ids.append(r["id"]); W.append(w / w.sum()); y.append(v)
W, y = np.array(W), np.array(y)
n, k = W.shape
sign = -1.0 if args.target == "sft_bpb" else 1.0  # we maximize sign * target
prec = 4 if args.target == "sft_bpb" else 2
assert n >= 2 * k, f"only {n} runs with a result: too few to fit"
print(f"{n} proxy runs, target '{args.target}'{' (lower is better)' if sign < 0 else ''}, sources {sources}")

# -----------------------------------------------------------------------------
# Regression models on the simplex
#   linear:    y = sum_s b_s w_s (Scheffé: no intercept, the weights sum to 1). Its optimum is always a corner (one source).
#   quadratic: + b_st w_s w_t for each pair, with ridge on those terms. Can put the optimum inside the simplex.
#   rbf:       kernel ridge regression with a Gaussian kernel: smooth and nonlinear, our stand-in for the paper's
#              LightGBM, which needs hundreds of runs.
# Hyperparameters (ridge, kernel width) are chosen by leave-one-out error, then the model with the lowest error wins.

pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
GRID = {"linear": [None], "quadratic": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
        "rbf": [(bw, lam) for bw in (0.1, 0.2, 0.3, 0.5) for lam in (0.3, 1.0, 3.0)]}


def poly(W, kind):
    return W if kind == "linear" else np.hstack([W] + [W[:, [i]] * W[:, [j]] for i, j in pairs])


def rbf(A, B, bw):
    return np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / (2 * bw ** 2))


def fit(W, y, kind, hp):
    """Returns a function: mixtures (m, k) -> predictions (m,)."""
    if kind == "mean":
        return lambda Q: np.full(len(Q), y.mean())
    if kind == "rbf":
        bw, lam = hp
        mu = y.mean()
        a = np.linalg.solve(rbf(W, W, bw) + lam * np.eye(len(y)), y - mu)
        return lambda Q: np.concatenate([np.einsum("ij,j->i", rbf(Q[i:i + 50_000], W, bw), a) for i in range(0, len(Q), 50_000)]) + mu
    X = poly(W, kind)
    penalty = np.diag([0.0] * k + [hp or 0.0] * (X.shape[1] - k))  # linear terms are not shrunk
    b = np.linalg.solve(X.T @ X + penalty + 1e-9 * np.eye(X.shape[1]), X.T @ y)
    return lambda Q: np.einsum("ij,j->i", poly(Q, kind), b)


def ranks(a):
    return np.argsort(np.argsort(a)).astype(float)


def leave_one_out(kind, hp):
    pred = np.array([fit(W[np.arange(n) != i], y[np.arange(n) != i], kind, hp)(W[i:i + 1])[0] for i in range(n)])
    rho = float(np.corrcoef(ranks(pred), ranks(y))[0, 1]) if kind != "mean" else float("nan")
    return float(np.sqrt(np.mean((pred - y) ** 2))), rho


print("\nLeave-one-out (fit on n-1 runs, predict the last one; Spearman = rank agreement, as in the paper):")
cv = {}
for kind in ["mean", "linear", "quadratic", "rbf"]:
    rmse, rho, hp = min((leave_one_out(kind, hp) + (hp,) for hp in GRID.get(kind, [None])), key=lambda t: t[0])
    cv[kind] = (rmse, hp)
    print(f"  {kind:>9s}: RMSE {rmse:7.3f} | Spearman {rho:+.2f}" + (f" | hyperparameters {hp}" if hp else "")
          + ("   <- predicting the average of the others" if kind == "mean" else ""))
best = min(["linear", "quadratic", "rbf"], key=lambda m: cv[m][0])
hp = cv[best][1]
useful = cv[best][0] < cv["mean"][0]
print(f"  -> best model: {best}" + ("" if useful else "  (WARNING: no better than the average: the optimum below is not reliable)"))

# -----------------------------------------------------------------------------
# Simulation: many random mixtures, optimum = mean of the top-k predictions

caps = np.ones(k)
for item in filter(None, args.cap.split(",")):
    name, value = item.split(":")
    caps[sources.index(name)] = float(value)


def candidates(m):
    C = rng.dirichlet(np.ones(k), size=m)
    return C[(C <= caps).all(axis=1)]


C = candidates(args.samples)


def optimum(W, y, kind, hp):
    model = fit(W, y, kind, hp)
    top = np.argsort(sign * model(C))[-args.top:]
    return C[top].mean(axis=0), model


opt, model = optimum(W, y, best, hp)
predict = lambda w: float(model(np.atleast_2d(w))[0])
print(f"\nOptimum ({best}; mean of the top {args.top} of {len(C):,} simulated mixtures):")
print("  " + "  ".join(f"{s}={v:.3f}" for s, v in zip(sources, opt)) + f"   predicted {args.target}: {predict(opt):.{prec}f}")

if args.bootstrap > 0:
    boots = []
    for _ in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        if len(set(idx)) > 2 * k:
            boots.append(optimum(W[idx], y[idx], best, hp)[0])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, 10, axis=0), np.percentile(boots, 90, axis=0)
    print(f"  bootstrap over the runs ({len(boots)} resamples), 10-90% range of each share:")
    print("  " + "  ".join(f"{s} {a:.2f}-{b:.2f}" for s, a, b in zip(sources, lo, hi)))

if args.compare in ids:
    i = ids.index(args.compare)
    dist = 0.5 * np.abs(W[i] - opt).sum()
    print(f"\n{args.compare}: " + "  ".join(f"{s}={v:.3f}" for s, v in zip(sources, W[i]))
          + f"   measured {y[i]:.{prec}f}, predicted {predict(W[i]):.{prec}f}")
    print(f"  distance to the optimum: {dist:.3f} (share of tokens that would move between sources)")

order = np.argsort(sign * y)[::-1]
print(f"\nMeasured, best first:")
for i in order:
    print(f"  {ids[i]:>4s}  " + " ".join(f"{v:.2f}" for v in W[i]) + f"   {y[i]:7.{prec}f}   predicted {predict(W[i]):7.{prec}f}")

# -----------------------------------------------------------------------------
# Plot: ternary heatmap (3 sources only). Background = fitted model, dots = measured runs, same colour scale.
# Left: the whole simplex. Right: zoom on the corner where the good mixtures are.

if args.plot and k == 3:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    import matplotlib.patheffects as pe

    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # sources[0], sources[1], sources[2]
    xy = lambda M: np.atleast_2d(M) @ corners
    g = 150
    grid = np.array([(i / g, j / g, (g - i - j) / g) for i in range(g + 1) for j in range(g + 1 - i)])
    surface = model(grid)
    levels = np.linspace(min(surface.min(), y.min()), max(surface.max(), y.max()), 25)
    cmap = plt.get_cmap("viridis_r" if sign < 0 else "viridis")
    norm = matplotlib.colors.BoundaryNorm(levels, cmap.N)
    P, D, o = xy(grid), xy(W), xy(opt)[0]
    tri = mtri.Triangulation(P[:, 0], P[:, 1])
    outline = [pe.withStroke(linewidth=2.2, foreground="black")]

    def line(ax, a, t, **kw):
        """Line where source a has share t."""
        b, c = [s for s in range(3) if s != a]
        e = np.zeros((2, 3)); e[:, a] = t; e[0, b] = 1 - t; e[1, c] = 1 - t
        ax.plot(*xy(e).T, **kw)

    def draw(ax, zoom):
        cf = ax.tricontourf(tri, surface, levels=levels, cmap=cmap, norm=norm)
        for t in np.linspace(0.1, 0.9, 9):
            for a in range(3):
                line(ax, a, t, color="white", lw=0.5, alpha=0.4)
        ax.plot(*np.vstack([corners, corners[:1]]).T, color="black", lw=1)
        for a in np.where(caps < 1)[0]:
            line(ax, a, caps[a], color="red", ls="--", lw=1.3, label=f"cap {sources[a]} <= {caps[a]:.2f}")
        ax.scatter(D[:, 0], D[:, 1], c=y, cmap=cmap, norm=norm, s=110 if zoom else 60,
                   edgecolors="white", linewidths=1.3, zorder=3)
        groups = []  # runs closer than 0.04 (near-copies) share one label
        for i in range(n):
            g_ = next((g_ for g_ in groups if np.hypot(*(D[g_[0]] - D[i])) < 0.04), None)
            g_.append(i) if g_ else groups.append([i])
        for i, ((px, py), name, v) in enumerate(zip(D, ids, y)):
            twin = any(np.hypot(*(D[j] - D[i])) < 0.03 for j in range(i))  # near-copy: put its label on the other side
            if zoom:  # "id value" lines, centred above the group
                if not any(g_[0] == i for g_ in groups):
                    continue
                members = next(g_ for g_ in groups if g_[0] == i)
                fmt = lambda j: f"{y[j]:.{1 if prec == 2 else 3}f}"
                text = "\n".join(f"{ids[j]} {fmt(j)}" for j in members) if len(members) > 1 else f"{name}\n{fmt(i)}"
                edge = W[members, 0].min() < 0.005  # on the edge without source 0: label to the right
                ax.annotate(text, D[members].mean(axis=0), xytext=(10, 0) if edge else (0, 9), textcoords="offset points",
                            ha="left" if edge else "center", va="center" if edge else "bottom", fontsize=7.5,
                            color="white", zorder=4, path_effects=outline)
            else:
                ax.annotate(name, (px, py), xytext=(-7, -11) if twin else (7, 4), textcoords="offset points",
                            ha="right" if twin else "left", fontsize=6.5, color="white", zorder=4, path_effects=outline)
        ax.scatter(*o, marker="*", s=450, color="red", edgecolors="white", linewidths=1.3, zorder=5,
                   label="optimum " + "/".join(f"{v:.2f}" for v in opt))
        if args.compare in ids:
            ax.scatter(*D[ids.index(args.compare)], marker="s", s=220, facecolors="none", edgecolors="red",
                       linewidths=2, zorder=5, label=args.compare)
        ax.set_aspect("equal"); ax.axis("off")
        if zoom:  # region with at most 40% of source 0 and of source 2
            box = xy(np.array([[0.4, 0.6, 0], [0, 1, 0], [0, 0.6, 0.4], [0.4, 0.2, 0.4]]))
            ax.set_xlim(box[:, 0].min() - 0.02, box[:, 0].max() + 0.1); ax.set_ylim(-0.06, box[:, 1].max() + 0.02)
            x0 = box[:, 0].min() - 0.02
            for t in (0, 0.1, 0.2, 0.3):  # share ticks: source 2 on the left (its lines are horizontal), source 0 below
                ax.text(x0 - 0.005, xy([0, 1 - t, t])[0][1], f"{sources[2]} {t:.0%}", fontsize=7, va="center", ha="right")
                ax.text(*xy([t, 1 - t, 0])[0] + [0, -0.035], f"{sources[0]} {t:.0%}", fontsize=7, ha="center")
            ax.set_title(f"zoom: {sources[1]} >= 60%", fontsize=10)
        else:
            for (cx, cy), name, (dx, dy, ha) in zip(corners, sources, [(0, -0.07, "center"), (0, -0.07, "center"), (0.07, -0.01, "left")]):
                ax.text(cx + dx, cy + dy, f"{name} 100%", ha=ha, fontsize=11, weight="bold")
            ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.1, 0.95)
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
            ax.set_title("all mixtures", fontsize=10)
        return cf

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1, 1.1]})
    draw(a1, False)
    cf = draw(a2, True)
    fig.colorbar(cf, ax=[a1, a2], shrink=0.8, pad=0.01, ticks=np.round(np.linspace(levels[0], levels[-1], 9), 2),
                 label=args.target + (" (lower is better)" if sign < 0 else "") + ": background = model, dots = measured")
    fig.suptitle(f"RegMix d8 proxies, {args.target}{' (' + args.suffix.strip('_') + ')' if args.suffix else ''}: "
                 f"{best} model, leave-one-out RMSE {cv[best][0]:.2f} (predicting the mean: {cv['mean'][0]:.2f})", fontsize=12)
    os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
    fig.savefig(args.plot, dpi=150, bbox_inches="tight")
    print(f"\nplot saved to {args.plot}")
