#!/usr/bin/env python
"""Unlearning toy model (diagonal linear network, two-class data): loss x rescaling grids for several data setups.
Needs only numpy.  One task = one experiment x one pretrained starting point (k, alpha_PT, pretraining time).

  python toy_grid.py count                          number of tasks
  python toy_grid.py run  --task I --out DIR        run one task (skipped if DIR/<exp>/<name>.json exists)
  python toy_grid.py pool --workers W --out DIR     run all unfinished tasks, W at a time
  python toy_grid.py aggregate --out DIR            print the summary tables

Model: beta = u^2 - v^2, start beta = 0, scale k.  Mirror step theta <- theta - 0.04 * grad_beta(loss), beta = (sqrt(k)/2) sinh(2 theta).
Data: features in blocks (retain-only, shared, forget-only); a retain sample is non-zero on retain-only + shared, a forget sample on
shared + forget-only, entries N(0, 1/d); y = x^T beta* + sigma * noise; teacher sparsity 0.2 in every block.
Pretraining on R + S_full for time t_PT.  Then rescale beta -> s * beta and unlearn for time 16 with
    loss = mu_r/2 sum_R (x^T beta - a_r y)^2 + mu_f/2 sum_S (x^T beta - a_f y)^2,   S = first frac * |S_full| forget samples.
Objectives: d_unlearn = |beta - A(R)|^2 / |beta*|^2,  d_untrain = |beta - A(D \\ S)|^2 / |beta*|^2  (references trained from zero).
"""
import sys, os, json, time, argparse
import numpy as np

G, TUL, REC, RHO = 0.04, 16.0, 5, 0.2
FRACS = np.round(np.arange(1, 11) / 10, 2)
LOSSES = [("zero+retain", 1.0, 1.0, 1.0, 0.0), ("zero+retain f/4", 1.6, 0.4, 1.0, 0.0), ("zero+retain fx4", 0.4, 1.6, 1.0, 0.0), ("zero only", 0.0, 1.0, 1.0, 0.0),
          ("retain only", 1.0, 0.0, 1.0, 0.0), ("negated", 1.0, 1.0, 1.5, -0.5), ("grad diff", 1.0, -1.0, 1.0, 1.0)]
S_STD = (0.01, 0.03, 0.1, 0.5, 1.0)
BASE = dict(D=200, nseed=48, blocks=(0.4, 0.2, 0.4), share=0.5, sigma=0.0, scales=S_STD, ref_time=None, fresh=False)
EXPS = {
    "base":        {},                                              # the setup already run (control)
    "noshared":    dict(blocks=(0.5, 0.0, 0.5)),                    # no shared features
    "moreshared":  dict(blocks=(0.2, 0.6, 0.2)),                    # mostly shared features
    "smallforget": dict(share=0.2),                                 # forget class = 20% of the training samples
    "noise":       dict(sigma=0.5),                                 # label noise
    "convref":     dict(ref_time=200.0),                            # references trained to (near) convergence
    "fines":       dict(scales=(0.05, 0.1, 0.2, 0.3, 0.5)),         # finer rescalings around 0.1
    "fresh":       dict(fresh=True),                                # unlearn on forget samples NOT seen in pretraining
    "d1000":       dict(D=1000, nseed=12),                          # size check
    # second batch: where do the two boundaries sit?
    "shared0.02":  dict(blocks=(0.49, 0.02, 0.49)),                 # shared fraction sweep (0, 0.2, 0.6 are noshared, base, moreshared)
    "shared0.05":  dict(blocks=(0.475, 0.05, 0.475)),
    "shared0.1":   dict(blocks=(0.45, 0.1, 0.45)),
    "shared0.4":   dict(blocks=(0.3, 0.4, 0.3)),
    "forget0.1":   dict(share=0.1),                                 # forget class as a fraction of the training samples (0.2, 0.5 are smallforget, base)
    "forget0.3":   dict(share=0.3),
    "forget0.4":   dict(share=0.4),
}
STARTS = [(k, a, t) for k in (1e-5, 0.1, 10.0) for a in (0.2, 0.4, 0.6, 0.8, 1.0) for t in (8.0, 16.0, 24.0)]
TASKS = [(e, s) for e in EXPS for s in STARTS]


def make_data(seed, D, alpha, blocks, share, sigma, fresh):
    rng = np.random.default_rng(seed)
    a = int(round(blocks[0] * D)); b = a + int(round(blocks[1] * D)); idx = np.arange(D)
    Bk = dict(R=idx[:a], Sh=idx[a:b], F=idx[b:], Mr=idx[:b], Mf=idx[a:])
    bs = np.zeros(D)
    for name in ("R", "Sh", "F"):
        ix = Bk[name]; nz = int(round(RHO * len(ix)))
        if nz: pos = rng.choice(ix, nz, replace=False); bs[pos] = RHO ** -0.5 * rng.choice([-1.0, 1.0], nz)
    nf = max(2, int(round(alpha * D * share))); nr = max(2, int(round(alpha * D * (1 - share))))
    def draw(n, cols):
        X = np.zeros((n, D)); X[:, cols] = rng.standard_normal((n, len(cols))) / np.sqrt(D); return X, X @ bs + sigma * rng.standard_normal(n)
    if share == 0.5:                      # same draw order as the earlier code (retain block, then forget block, both of size n)
        Xr = np.zeros((nr, D)); Xr[:, Bk["Mr"]] = rng.standard_normal((nr, len(Bk["Mr"]))) / np.sqrt(D)
        Xf = np.zeros((nf, D)); Xf[:, Bk["Mf"]] = rng.standard_normal((nf, len(Bk["Mf"]))) / np.sqrt(D)
        yr = Xr @ bs + (sigma * rng.standard_normal(nr) if sigma else 0.0); yf = Xf @ bs + (sigma * rng.standard_normal(nf) if sigma else 0.0)
    else:
        Xr, yr = draw(nr, Bk["Mr"]); Xf, yf = draw(nf, Bk["Mf"])
    Xn, yn = draw(nf, Bk["Mf"]) if fresh else (None, None)
    return bs, Xr, yr, Xf, yf, Xn, yn, Bk


def run(k, alpha, tPT, D, nseed, blocks, share, sigma, scales, ref_time, fresh, seed0=50000, losses=LOSSES, fracs=FRACS):
    """Returns mean[s, loss, frac, metric, time] over seeds (metrics: E_r, E_f, err_S, err_rest, d_unlearn, d_untrain), its s.e., and the do-nothing distances."""
    dat = [make_data(seed0 + s, D, alpha, blocks, share, sigma, fresh) for s in range(nseed)]
    bs = np.array([d[0] for d in dat]); Xr = np.array([d[1] for d in dat]); yr = np.array([d[2] for d in dat]); Xf = np.array([d[3] for d in dat]); yf = np.array([d[4] for d in dat]); B = dat[0][7]
    nf = Xf.shape[1]; XrT, XfT = Xr.transpose(0, 2, 1).copy(), Xf.transpose(0, 2, 1).copy(); c0 = np.sqrt(k) / 2
    nPT = int(round(tPT / G)); nREF = nPT if ref_time is None else int(round(ref_time / G))
    nS = np.maximum(1, np.round(fracs * nf).astype(int)); inS = (np.arange(nf)[:, None] < nS[None, :]).astype(float)      # [nf, F]
    # pretraining and references, batched: columns = [pretrained, A(R), A(D \ S) for each forget-set size]
    wf = np.concatenate([np.ones((nf, 1)), np.zeros((nf, 1)), 1.0 - inS], 1)
    th = np.zeros((nseed, D, wf.shape[1])); th0 = None
    for it in range(max(nPT, nREF)):
        if it == nPT: th0 = th[:, :, 0].copy()
        b = c0 * np.sinh(2 * th)
        th -= G * (XrT @ (Xr @ b - yr[:, :, None]) + XfT @ (wf[None] * (Xf @ b - yf[:, :, None])))
    if th0 is None: th0 = th[:, :, 0].copy()
    AR = c0 * np.sinh(2 * th[:, :, 1]); ADS = c0 * np.sinh(2 * th[:, :, 2:]); ADS[:, :, nS == nf] = AR[:, :, None]
    b2 = (bs ** 2).sum(1); A0 = c0 * np.sinh(2 * th0)
    if ref_time is not None:              # with converged references, "A(D)" in the untraining reference is converged too; keep the pretrained model as trained
        pass
    if fresh:                             # the forget set is a fresh draw: nothing to untrain; reference for untraining is undefined
        Xu = np.array([d[5] for d in dat]); yu = np.array([d[6] for d in dat])
    else: Xu, yu = Xf, yf
    XuT = Xu.transpose(0, 2, 1).copy()
    nothing_unl = float((((A0 - AR) ** 2).sum(1) / b2).mean()); nothing_unt = (((A0[:, :, None] - ADS) ** 2).sum(1) / b2[:, None]).mean(0)
    # unlearning: configurations C = (s, loss, frac)
    cfg = [(si, li, fi) for si in range(len(scales)) for li in range(len(losses)) for fi in range(len(fracs))]; C = len(cfg)
    cs = np.array([scales[si] * c0 for si, _, _ in cfg]); mu_r = np.array([losses[li][1] for _, li, _ in cfg]); mu_f = np.array([losses[li][2] for _, li, _ in cfg])
    a_r = np.array([losses[li][3] for _, li, _ in cfg]); a_f = np.array([losses[li][4] for _, li, _ in cfg]); fidx = np.array([fi for _, _, fi in cfg]); mS = inS[:, fidx]
    th = np.repeat(th0[:, :, None], C, 2); alive = np.ones((nseed, 1, C), bool)
    nstep = int(round(TUL / G)); nrec = nstep // REC + 1; out = np.full((nseed, C, 6, nrec), np.inf)
    mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
    nr2 = (bs ** 2 * mr).sum(1); nf2 = (bs ** 2 * mf).sum(1); y2 = (yf ** 2).mean(1); ADSc = ADS[:, :, fidx]; nrest = (nf - nS[fidx]) if not fresh else np.full(C, nf)
    for it in range(nstep + 1):
        b = cs * np.sinh(2 * th)
        pr = Xr @ b; pu = Xu @ b
        if it % REC == 0:
            j = it // REC; e2 = (b - bs[:, :, None]) ** 2; ru = (pu - yu[:, :, None]) ** 2
            rseen = ru if not fresh else (Xf @ b - yf[:, :, None]) ** 2
            rest = (rseen * (1 - mS[None])).sum(1) / np.maximum(nrest, 1)[None] if not fresh else rseen.mean(1)
            m = np.stack([(e2 * mr[None, :, None]).sum(1) / nr2[:, None], (e2 * mf[None, :, None]).sum(1) / nf2[:, None], (ru * mS[None]).sum(1) / nS[fidx][None] / y2[:, None],
                          np.where(nrest[None] > 0, rest / y2[:, None], np.nan), ((b - AR[:, :, None]) ** 2).sum(1) / b2[:, None],
                          ((b - ADSc) ** 2).sum(1) / b2[:, None] if not fresh else np.full((nseed, C), np.nan)], 2)
            out[:, :, :, j] = np.where(alive.transpose(0, 2, 1), m, np.where(np.isnan(m), np.nan, np.inf))
        if it == nstep: break
        grad = mu_r * (XrT @ (pr - a_r * yr[:, :, None])) + mu_f * (XuT @ (mS[None] * (pu - a_f * yu[:, :, None])))
        th = np.where(alive, th - G * grad, th)
        alive &= (np.abs(th).max(1, keepdims=True) < 12)
    shp = (len(scales), len(losses), len(fracs), 6, nrec)
    with np.errstate(all="ignore"):
        mean = np.nanmean(out, 0).reshape(shp); se = (np.nanstd(out, 0, ddof=1) / np.sqrt(nseed)).reshape(shp)
    return mean, se, nothing_unl, nothing_unt, nf


def summarise(mean, se, nothing_unl, nothing_unt, nf, D, scales, fresh):
    """Per budget and goal: matrix [s, loss] of the best distance / do-nothing distance, and the best cell."""
    M = np.where(np.isfinite(mean), mean, np.nan); t = G * REC * np.arange(M.shape[-1]); X = FRACS * nf / D; tb = t <= 2.5 + 1e-9; ta = np.ones_like(tb)
    jb = int(np.argmin(np.abs(X - 0.1))) if X[-1] > 0.1 else len(X) - 1; xa = np.arange(len(X)); xd = xa[: jb + 1]
    pan = {}
    def cell(A, nothing, xs, ts, obj, key):
        A = A[:, :, xs][..., ts]; per = np.nanmin(A.reshape(A.shape[0], A.shape[1], -1), 2)
        si, li = np.unravel_index(np.nanargmin(per), per.shape); x_, t_ = np.unravel_index(np.nanargmin(A[si, li]), A[si, li].shape); jx = int(xs[x_]); jt = int(np.where(ts)[0][t_])
        pan[key] = dict(ratio=np.round(per / nothing, 4).tolist(), nothing=float(nothing), best=dict(s=float(scales[si]), loss=LOSSES[li][0], x=float(X[jx]), t=float(t[jt]), d=float(per[si, li]),
                        se=float(se[si, li, jx, obj, jt]), E_r=float(M[si, li, jx, 0, jt]), E_f=float(M[si, li, jx, 1, jt])))
    for key, xs, ts in (("unl_data", xd, ta), ("unl_steps", xa, tb), ("unl_both", xd, tb), ("unl_free", xa, ta)): cell(M[:, :, :, 4], nothing_unl, xs, ts, 4, key)
    if not fresh:
        if X[jb] <= 0.75 * X[-1] + 1e-9:                 # an absolute forget set of ~0.1 per weight that is at most 3/4 of the class
            for key, ts in (("unt_0.1_free", ta), ("unt_0.1_steps", tb)): cell(M[:, :, :, 5], nothing_unt[jb], np.array([jb]), ts, 5, key)
        for key, ts in (("unt_30pct_free", ta), ("unt_30pct_steps", tb)): cell(M[:, :, :, 5], nothing_unt[2], np.array([2]), ts, 5, key)   # forget set = 30% of the forget class
    return pan


def task_path(out, i):
    e, (k, a, t) = TASKS[i]; return os.path.join(out, e, f"k{k:g}_a{a:g}_t{t:g}.json")

def run_task(i, out, threads=None):
    e, (k, a, t) = TASKS[i]; fn = task_path(out, i)
    if os.path.exists(fn): return "skip"
    os.makedirs(os.path.dirname(fn), exist_ok=True); cfg = dict(BASE, **EXPS[e]); t0 = time.time()
    try:
        mean, se, nu, nt, nf = run(k, a, t, **cfg)
        res = dict(exp=e, k=k, alpha_PT=a, t_PT=t, scales=list(cfg["scales"]), losses=[l[0] for l in LOSSES], seconds=round(time.time() - t0, 1), panels=summarise(mean, se, nu, nt, nf, cfg["D"], cfg["scales"], cfg["fresh"]))
        json.dump(res, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn); return f"ok {time.time()-t0:.0f}s"
    except Exception as ex:
        json.dump(dict(task=i, error=repr(ex)), open(fn.replace(".json", ".failed"), "w")); return "FAILED " + repr(ex)

def _w(a): return a[0], run_task(*a)

def aggregate(out):
    from collections import Counter
    PAN = ["unl_data", "unl_steps", "unl_both", "unl_free", "unt_0.1_free", "unt_0.1_steps", "unt_30pct_free", "unt_30pct_steps"]
    for e in EXPS:
        res = [json.load(open(task_path(out, i))) for i in range(len(TASKS)) if TASKS[i][0] == e and os.path.exists(task_path(out, i))]
        if not res: print(f"## {e}: no results"); continue
        sc = res[0]["scales"]; print(f"## {e}  ({len(res)}/45 starting points, {EXPS[e] or 'baseline setup'})  median % of the do-nothing distance; rows = loss, cols = s {sc}")
        for p in PAN:
            rr = [r["panels"][p] for r in res if p in r["panels"]]
            if not rr: continue
            med = 100 * np.nanmedian(np.array([np.array(r["ratio"], float) for r in rr]), 0)      # [s, loss]
            win = Counter((r["best"]["s"], r["best"]["loss"]) for r in rr).most_common(3)
            print(f"# {e} | {p} | n={len(rr)} | top winners: " + "; ".join(f"s={s:g} {l} x{n}" for (s, l), n in win))
            for li, l in enumerate(res[0]["losses"]): print(f"{e},{p},{l}," + ",".join(f"{v:.0f}" for v in med[:, li]))
    nfail = sum(1 for r, _, fs in os.walk(out) for f in fs if f.endswith(".failed")); print("failed tasks:", nfail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["count", "run", "pool", "aggregate", "list"]); ap.add_argument("--task", type=int); ap.add_argument("--out", default="data/toy_grid")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default=None, help="comma-separated experiment names")
    a = ap.parse_args()
    if a.cmd == "count": print(len(TASKS))
    elif a.cmd == "list": print(list(EXPS))
    elif a.cmd == "run": print(a.task, TASKS[a.task], run_task(a.task, a.out), flush=True)
    elif a.cmd == "aggregate": aggregate(a.out)
    else:
        from multiprocessing import Pool
        only = a.only.split(",") if a.only else None
        todo = [i for i in range(len(TASKS)) if (only is None or TASKS[i][0] in only) and not os.path.exists(task_path(a.out, i))]
        todo.sort(key=lambda i: -(TASKS[i][0] == "d1000"))            # heaviest first
        print(f"{len(todo)} tasks to run with {a.workers} workers", flush=True); t0 = time.time()
        with Pool(a.workers) as p:
            for n, (i, msg) in enumerate(p.imap_unordered(_w, [(i, a.out) for i in todo]), 1): print(f"[{n}/{len(todo)}  {time.time()-t0:.0f}s] task {i} {TASKS[i]}: {msg}", flush=True)
        print("all done", flush=True)
