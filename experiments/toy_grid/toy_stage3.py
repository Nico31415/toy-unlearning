#!/usr/bin/env python
"""Stage 3 of the unlearning toy model: attack every unlearned model and measure how fast the forgotten class / samples come back.
Needs numpy and toy_grid.py (same folder).  One task = one pretrained starting point (k, alpha_PT, pretraining time), base data setup.

  python toy_stage3.py count
  python toy_stage3.py run  --task I --out DIR
  python toy_stage3.py pool --workers W --out DIR [--variant rescale]

Variant 'rescale': before fine-tuning, the attacker may multiply the weights so that the model's scale is s (as received), sqrt(s), or 1
(the rescaling undone).  Fewer attack sizes, attack time 40.

Pipeline per task
  1. Pretrain on R + S_full.  References A(R) and A(D \\ S) (trained from zero for the same time).
  2. Stage 2 for every method = (rescaling s, loss): 5 x 7 = 35 methods.  Each method is stopped at ITS OWN BEST point, for two goals:
       goal U (unlearning): forget-set size and time minimising d_unlearn = |beta - A(R)|^2 / |beta*|^2
       goal T (untraining): forget set = 30% of S_full, time minimising d_untrain = |beta - A(D \\ S)|^2 / |beta*|^2
  3. Stage 3, from each of those 70 models and from 30 reference models (pretrained / A(R) / A(D \\ S), one per forget-set size):
       relearning: squared loss on FRESH forget-class samples, true labels, n = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3) * d
       retraining: squared loss on the first (25, 50, 75, 100)% of the ORIGINAL forget set S, true labels
     The attacked model keeps its weights and its scale (s^2 k).  Attack time 16, recorded every 0.4.
     Recorded: E_r, E_f (fresh retain / forget inputs), err_S (error on S against true labels).
Output: DIR/stage3/<name>.npz with  mean, se [start, attack, metric, time]  and a json string 'meta' describing every start and attack.
"""
import sys, os, json, time, argparse
import numpy as np
import toy_grid as tg

G, RHO = tg.G, tg.RHO
A_RL = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)          # relearning set sizes, samples per weight
Q_RT = (0.25, 0.5, 0.75, 1.0)                      # retraining: fraction of S
T3, REC3 = 16.0, 10
FT = 2                                             # index of the 30% forget set (goal T)
STARTS = tg.STARTS
CFG = dict(tg.BASE)
VARIANTS = {
    "base":    dict(),                                                                                   # the first stage-3 run (output folder: stage3)
    "rescale": dict(powers=(1.0, 0.5, 0.0), A_RL=(0.05, 0.1, 0.3), Q_RT=(0.5, 1.0), T3=40.0, REC3=20),   # attacker may undo the rescaling; longer attack
    "noshared": dict(powers=(1.0, 0.5, 0.0), A_RL=(0.05, 0.1, 0.3), Q_RT=(0.5, 1.0), T3=40.0, REC3=20, blocks=(0.5, 0.0, 0.5)),   # same attacks, no shared features
    "moreshared": dict(powers=(1.0, 0.5, 0.0), A_RL=(0.05, 0.1, 0.3), Q_RT=(0.5, 1.0), T3=40.0, REC3=20, blocks=(0.2, 0.6, 0.2)),  # same attacks, 60% shared features
}


def run(k, alpha, tPT, D, nseed, blocks, share, sigma, scales, ref_time, fresh, seed0=50000, A_RL=A_RL, Q_RT=Q_RT, T3=T3, REC3=REC3, powers=(1.0,)):
    """powers: the attacker first multiplies the weights so that the model's scale becomes s**p times the pretrained one (p = 1: as received, p = 0: rescaling undone)."""
    losses, fracs = tg.LOSSES, tg.FRACS
    # ---- stage 2 on the full grid, to choose each method's stopping points (means over seeds)
    mean, se, nothing_unl, nothing_unt, nf = tg.run(k, alpha, tPT, D, nseed, blocks, share, sigma, scales, ref_time, fresh, seed0)
    M2 = np.where(np.isfinite(mean), mean, np.inf); M2 = np.where(np.isnan(M2), np.inf, M2)
    starts = []
    for si, s in enumerate(scales):
        for li, l in enumerate(losses):
            A = M2[si, li, :, 4, :]; fi, jt = np.unravel_index(np.argmin(A), A.shape)
            starts.append(dict(kind="U", s=float(s), loss=l[0], si=si, li=li, fi=int(fi), step=int(jt * tg.REC)))
            jt = int(np.argmin(M2[si, li, FT, 5, :]))
            starts.append(dict(kind="T", s=float(s), loss=l[0], si=si, li=li, fi=FT, step=int(jt * tg.REC)))
    for st in starts:
        v = mean[st["si"], st["li"], st["fi"], :, st["step"] // tg.REC]
        st.update(t=G * st["step"], frac=float(fracs[st["fi"]]), stage2={n: float(x) for n, x in zip(["E_r", "E_f", "err_S", "err_rest", "d_unlearn", "d_untrain"], v)})
    # ---- data, pretraining and references (same seeds as tg.run, so the same data)
    dat = [tg.make_data(seed0 + s, D, alpha, blocks, share, sigma, fresh) for s in range(nseed)]
    bs = np.array([d[0] for d in dat]); Xr = np.array([d[1] for d in dat]); yr = np.array([d[2] for d in dat]); Xf = np.array([d[3] for d in dat]); yf = np.array([d[4] for d in dat]); B = dat[0][7]
    XrT, XfT = Xr.transpose(0, 2, 1).copy(), Xf.transpose(0, 2, 1).copy(); c0 = np.sqrt(k) / 2; nPT = int(round(tPT / G)); F = len(fracs)
    nS = np.maximum(1, np.round(fracs * nf).astype(int)); inS = (np.arange(nf)[:, None] < nS[None, :]).astype(float)
    wf = np.concatenate([np.ones((nf, 1)), np.zeros((nf, 1)), 1.0 - inS], 1)
    th = np.zeros((nseed, D, wf.shape[1]))
    for it in range(nPT):
        b = c0 * np.sinh(2 * th); th -= G * (XrT @ (Xr @ b - yr[:, :, None]) + XfT @ (wf[None] * (Xf @ b - yf[:, :, None])))
    th_pre, th_AR, th_ADS = th[:, :, 0], th[:, :, 1], th[:, :, 2:]
    # ---- stage 2 again for the chosen points only, keeping the weights
    C = len(starts); cs = np.array([st["s"] * c0 for st in starts]); L = [losses[st["li"]] for st in starts]
    mu_r = np.array([l[1] for l in L]); mu_f = np.array([l[2] for l in L]); a_r = np.array([l[3] for l in L]); a_f = np.array([l[4] for l in L])
    fidx = np.array([st["fi"] for st in starts]); mS = inS[:, fidx]; stop = np.array([st["step"] for st in starts])
    th = np.repeat(th_pre[:, :, None], C, 2)
    for it in range(int(stop.max())):
        b = cs * np.sinh(2 * th)
        grad = mu_r * (XrT @ (Xr @ b - a_r * yr[:, :, None])) + mu_f * (XfT @ (mS[None] * (Xf @ b - a_f * yf[:, :, None])))
        th = np.where((it < stop)[None, None, :], th - G * grad, th)
    # ---- all starting models for stage 3: 70 unlearned + references for every forget-set size
    TH = [th]; CS = [cs]; FI = [fidx]
    for name, tref in (("pretrained", np.repeat(th_pre[:, :, None], F, 2)), ("A(R)", np.repeat(th_AR[:, :, None], F, 2)), ("A(D-S)", th_ADS)):
        TH.append(tref); CS.append(np.full(F, c0)); FI.append(np.arange(F))
        starts += [dict(kind=name, s=1.0, loss="", fi=fi, frac=float(fracs[fi]), step=0, t=0.0) for fi in range(F)]
    TH = np.concatenate(TH, 2); CS = np.concatenate(CS); FI = np.concatenate(FI)
    # attacker's own rescaling: one copy of each start per distinct final scale s**p
    base, keep, sc = starts, [], []
    starts = []
    for i, st in enumerate(base):
        seen = set()
        for p in powers:
            f = round(float(st["s"]) ** p, 12)
            if f in seen: continue
            seen.add(f); keep.append(i); sc.append(f * c0); starts.append(dict(st, attack_scale=f, power=p))
    keep = np.array(keep); TH = TH[:, :, keep]; CS = np.array(sc); FI = FI[keep]; NS = len(starts)
    # ---- attacker data: rows = [S_full (nf rows), fresh forget-class samples (nmax rows)]
    nnew = [max(1, int(round(a * D))) for a in A_RL]; nmax = max(nnew)
    Xn = np.zeros((nseed, nmax, D)); cols = B["Mf"]
    for s in range(nseed):
        rng = np.random.default_rng(seed0 + 10 ** 6 + s); Xn[s][:, cols] = rng.standard_normal((nmax, len(cols))) / np.sqrt(D)
    yn = np.einsum('snd,sd->sn', Xn, bs)
    XA = np.concatenate([Xf, Xn], 1); yA = np.concatenate([yf, yn], 1); XAT = XA.transpose(0, 2, 1).copy()
    attacks = [dict(kind="relearn", n_per_weight=a, n=n) for a, n in zip(A_RL, nnew)] + [dict(kind="retrain", frac_of_S=q) for q in Q_RT]; NA = len(attacks)
    W = np.zeros((nf + nmax, NS, NA))                                    # row weights of the attacker's loss
    for ai, at in enumerate(attacks):
        if at["kind"] == "relearn": W[nf:nf + at["n"], :, ai] = 1.0
        else:
            m = np.maximum(1, np.round(at["frac_of_S"] * nS[FI]).astype(int)); W[:nf, :, ai] = (np.arange(nf)[:, None] < m[None, :])
    W = W.reshape(nf + nmax, NS * NA); csA = np.repeat(CS, NA); th = np.repeat(TH, NA, 2); mSA = np.repeat(inS[:, FI], NA, 1); nSA = np.repeat(nS[FI], NA)
    mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1; nr2 = (bs ** 2 * mr).sum(1); nf2 = (bs ** 2 * mf).sum(1); y2 = (yf ** 2).mean(1)
    nstep = int(round(T3 / G)); nrec = nstep // REC3 + 1; out = np.full((nseed, NS * NA, 3, nrec), np.nan); alive = np.ones((nseed, 1, NS * NA), bool)
    for it in range(nstep + 1):
        b = csA * np.sinh(2 * th); p = XA @ b
        if it % REC3 == 0:
            e2 = (b - bs[:, :, None]) ** 2; rS = (p[:, :nf] - yf[:, :, None]) ** 2
            m = np.stack([(e2 * mr[None, :, None]).sum(1) / nr2[:, None], (e2 * mf[None, :, None]).sum(1) / nf2[:, None], (rS * mSA[None]).sum(1) / nSA[None] / y2[:, None]], 2)
            out[:, :, :, it // REC3] = np.where(alive.transpose(0, 2, 1), m, np.inf)
        if it == nstep: break
        th = np.where(alive, th - G * (XAT @ (W[None] * (p - yA[:, :, None]))), th)
        alive &= (np.abs(th).max(1, keepdims=True) < 12)
    with np.errstate(all="ignore"):
        mean3 = out.mean(0).reshape(NS, NA, 3, nrec); se3 = (out.std(0, ddof=1) / np.sqrt(nseed)).reshape(NS, NA, 3, nrec)
    meta = dict(k=k, alpha_PT=alpha, t_PT=tPT, D=D, nseed=nseed, nf=int(nf), starts=starts, attacks=attacks, metrics=["E_r", "E_f", "err_S"], t=(G * REC3 * np.arange(nrec)).tolist(),
                nothing_unl=float(nothing_unl), nothing_unt=[float(x) for x in nothing_unt], fracs=[float(x) for x in fracs], nS=[int(x) for x in nS])
    return mean3.astype(np.float32), se3.astype(np.float32), meta


def task_path(out, i, variant="base"):
    k, a, t = STARTS[i]; return os.path.join(out, "stage3" if variant == "base" else "stage3_" + variant, f"k{k:g}_a{a:g}_t{t:g}.npz")

def run_task(i, out, variant="base", cfg=None):
    k, a, t = STARTS[i]; fn = task_path(out, i, variant)
    if os.path.exists(fn): return "skip"
    os.makedirs(os.path.dirname(fn), exist_ok=True); t0 = time.time()
    try:
        mean, se, meta = run(k, a, t, **dict(cfg or CFG, **VARIANTS[variant])); meta["variant"] = variant; meta["seconds"] = round(time.time() - t0, 1)
        tmp = fn.replace(".npz", ".tmp.npz"); np.savez_compressed(tmp, mean=mean, se=se, meta=json.dumps(meta)); os.replace(tmp, fn); return f"ok {time.time()-t0:.0f}s"
    except Exception as ex:
        json.dump(dict(task=i, error=repr(ex)), open(fn.replace(".npz", ".failed"), "w")); return "FAILED " + repr(ex)

def _w(a): return a[0], run_task(*a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["count", "run", "pool"]); ap.add_argument("--task", type=int); ap.add_argument("--out", default="data/toy_grid"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    a = ap.parse_args()
    if a.cmd == "count": print(len(STARTS))
    elif a.cmd == "run": print(a.task, STARTS[a.task], run_task(a.task, a.out, a.variant), flush=True)
    else:
        from multiprocessing import Pool
        todo = [i for i in range(len(STARTS)) if not os.path.exists(task_path(a.out, i, a.variant))]
        print(f"{len(todo)} tasks to run with {a.workers} workers", flush=True); t0 = time.time()
        with Pool(a.workers) as p:
            for n, (i, msg) in enumerate(p.imap_unordered(_w, [(i, a.out, a.variant) for i in todo]), 1): print(f"[{n}/{len(todo)}  {time.time()-t0:.0f}s] task {i} {STARTS[i]}: {msg}", flush=True)
        print("all done", flush=True)
