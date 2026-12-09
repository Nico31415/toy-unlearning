"""Diagonal-network unlearning grid: pretraining regimes x fine-tuning choices, with the dynamics of every error.

Model.  f(x) = x . beta,  beta = u*u - v*v, trained by gradient flow on the squared loss (sum over samples), simulated
in the mirror coordinate theta (u = a e^theta, v = a e^-theta):  d theta/dt = -X^T (X beta - y),  beta = c sinh(2 theta),
with Euler steps of size DT = 0.04 (time t = DT x steps).  Rich initialisation: k = 16 u^2 v^2 = K, c = sqrt(K)/2.
Rescaling by s multiplies the function by s (u, v times sqrt(s)): c -> s c with theta unchanged.

Data (as experiments/diagonal and the project notes).  D features in three blocks: retain-only | shared | forget-only
(0.4, 0.2, 0.4).  A retain sample is N(0, 1/D) on retain-only + shared, a forget sample on shared + forget-only.
Teacher beta*: a fraction RHO of each block non-zero, +-RHO^-1/2.  Labels y = x . beta* + xi, xi ~ N(0, sigma2 * V),
V = the clean label variance (the same noise for retain and forget samples).  Pretraining data D = R + F_full, with
|R| = |F_full| = alpha_PT * D / 2.  The forget set F is the first n_F samples of F_full, n_F = share * |F_full|.

Pretraining (one condition = alpha_PT, t_PT, sigma2; NSEED seeds batched):  A(D), A(R) and A(D minus F) for every
share, all from the same rich initialisation for time t_PT.

Fine-tuning from s * A(D), for time T_FT, on
    L(beta) = mu_r/2 sum_{i in R'} (x_i.beta - y_i)^2 + mu_f/2 sum_{j in F} (x_j.beta - g_j)^2,
    w = mu_f / (|mu_r| + |mu_f|),  mu_r = 1 - |w|,  mu_f = w,  g = 0 if w >= 0 else y  (ascent on the true labels).
Retain rows R': goal 'untrain' draws them from D minus F (R and the rest of F_full), goal 'unlearn' from R only;
|R'| = n_F (1 - p) / p for a forget proportion p = |F| / (|F| + |R'|), or the whole pool for p = 'all'.

Recorded (pretraining of A(D) and every fine-tuning configuration, at log-spaced times):
  E_f, E_r      test error on fresh forget / retain inputs against the clean teacher, ||(beta-beta*)_M||^2/||beta*_M||^2
  err_F         train error on F against its (noisy) training labels: sum (x.beta - y)^2 / sum y^2
  err_rest      the same on F_full minus F (seen in pretraining, not given to the method)
  err_R         the same on R
  err_Ffull     the same on all of F_full (added after the first 72-file run; absent there)
  d_ul, d_ut    ||beta - beta_ref||^2 / ||beta*||^2 to A(R) and to A(D minus F)
Diverged runs (|theta| > 12) are frozen; t_div records when (inf if never). Their records after t_div are NaN and
leave the means, so a mean at time t is over runs still finite at t. Ascent (w < 0) always diverges in finite time.
"""
import argparse, itertools, os, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np

D, K, DT, RHO, FRACS = 200, 1e-3, 0.04, 0.2, (0.4, 0.2, 0.4)
ALPHAS = (0.1, 0.3, 0.5, 1.0, 2.0, 4.0)
TPTS = (2.0, 8.0, 32.0, 128.0)              # pretraining time: train error on R ~0.25-0.9 at t=2, ~0 by t=60 for every alpha
SIGMA2 = (0.0, 0.1, 0.5)
SHARES = (0.1, 0.3, 0.6, 1.0)              # n_F / |F_full|
WS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
PS = (0.1, 0.3, 0.5, "all")                # |F| / (|F| + |R'|)
SS = (0.01, 0.1, 0.3, 1.0, 3.0)
GOALS = ("untrain", "unlearn")
T_FT, NREC = 32.0, 41
METRICS = ("E_f", "E_r", "err_F", "err_rest", "err_R", "d_ul", "d_ut", "err_Ffull")
PT_METRICS = ("E_f", "E_r", "err_R", "err_Ffull") + tuple(f"err_F@{s:g}" for s in SHARES) + tuple(f"err_rest@{s:g}" for s in SHARES)


def conditions():
    return list(itertools.product(ALPHAS, TPTS, SIGMA2))


def blocks(d):
    a = int(round(FRACS[0] * d)); b = a + int(round(FRACS[1] * d)); idx = np.arange(d)
    return dict(R=idx[:a], Sh=idx[a:b], F=idx[b:], Mr=idx[:b], Mf=idx[a:])


def make_data(seed, alpha, sigma2, d=D):
    """beta*, X_r, y_r (noisy), X_f, y_f (noisy) for one seed; the clean labels are X @ beta*."""
    rng = np.random.default_rng(seed); B = blocks(d); bs = np.zeros(d)
    for name in ("R", "Sh", "F"):
        ix = B[name]; nz = int(round(RHO * len(ix)))
        bs[rng.choice(ix, nz, replace=False)] = RHO ** -0.5 * rng.choice([-1.0, 1.0], nz)
    n = max(2, int(round(alpha * d / 2)))
    Xr = np.zeros((n, d)); Xr[:, B["Mr"]] = rng.standard_normal((n, len(B["Mr"]))) / np.sqrt(d)
    Xf = np.zeros((n, d)); Xf[:, B["Mf"]] = rng.standard_normal((n, len(B["Mf"]))) / np.sqrt(d)
    V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / d          # clean label variance
    nr, nf = rng.standard_normal(n), rng.standard_normal(n)                      # drawn always: sigma2 only scales them
    return bs, Xr, Xr @ bs + np.sqrt(sigma2 * V) * nr, Xf, Xf @ bs + np.sqrt(sigma2 * V) * nf, B


def rec_steps(T):
    n = int(round(T / DT))
    return np.unique(np.concatenate([[0], np.round(np.geomspace(1, n, NREC - 1)).astype(int)]))


def n_forget(n):
    return [max(1, int(round(s * n))) for s in SHARES]


def configs(n):
    """Fine-tuning configurations for |R| = |F_full| = n: list of dicts, and the row coefficients over [R; F_full]."""
    nFs = n_forget(n); rng = np.random.default_rng(12345)
    perm_R = rng.permutation(n)                                                  # fixed order for drawing R'
    out, A, TC = [], [], []
    for w, p, (si, nF), s, goal in itertools.product(WS, PS, enumerate(nFs), SS, GOALS):
        mu_r, mu_f = 1.0 - abs(w), w
        rr = [("R", i) for i in perm_R]
        if goal == "untrain":   # interleave R and F_full minus F in proportion, so any prefix of the pool mixes both
            ff = [("F", nF + j) for j in np.random.default_rng(777 + nF).permutation(n - nF)]
            pos = np.concatenate([np.arange(len(rr)) / len(rr), np.arange(len(ff)) / max(len(ff), 1)])
            pool = [(rr + ff)[i] for i in np.argsort(pos, kind="stable")]
        else:
            pool = rr
        m = len(pool) if p == "all" else min(len(pool), int(round(nF * (1 - p) / p)))
        a = np.zeros(2 * n); tc = np.zeros(2 * n)
        for kind, i in pool[:m]:
            j = i if kind == "R" else n + i
            a[j] += mu_r; tc[j] += mu_r
        a[n:n + nF] += mu_f
        if w < 0: tc[n:n + nF] += mu_f                                           # g = y: ascent on the true labels
        out.append(dict(w=w, p=p, share=SHARES[si], share_idx=si, n_F=nF, n_Rp=m,
                        p_actual=nF / (nF + m) if (nF + m) else float("nan"), s=s, goal=goal))
        A.append(a); TC.append(tc)
    return out, np.array(A), np.array(TC)


def set_err(pred, y, mask):
    """sum over masked rows of (pred - y)^2 / sum y^2, batched: pred [S, rows, C], y [S, rows], mask [rows] or [rows, C]."""
    m = mask if mask.ndim == 2 else mask[:, None]
    num = ((pred - y[:, :, None]) ** 2 * m[None]).sum(1); den = (y[:, :, None] ** 2 * m[None]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def run_condition(alpha, tpt, sigma2, nseed, seed0=1000, t_ft=T_FT, quick=None):
    """quick: optional dict overriding WS/PS/SS/GOALS for tests."""
    global WS, PS, SS, GOALS
    saved = (WS, PS, SS, GOALS)
    if quick: WS, PS, SS, GOALS = quick.get("WS", WS), quick.get("PS", PS), quick.get("SS", SS), quick.get("GOALS", GOALS)
    try:
        data = [make_data(seed0 + i, alpha, sigma2) for i in range(nseed)]
        B = data[0][5]; n = data[0][1].shape[0]; nFs = n_forget(n)
        bs = np.array([d[0] for d in data]); X = np.array([np.vstack([d[1], d[3]]) for d in data]); y = np.array([np.concatenate([d[2], d[4]]) for d in data])
        XT = X.transpose(0, 2, 1).copy(); c0 = np.sqrt(K) / 2
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
        nr2 = (bs ** 2 * mr).sum(1); nf2 = (bs ** 2 * mf).sum(1); b2 = (bs ** 2).sum(1)
        rowR = np.r_[np.ones(n), np.zeros(n)]; rowFF = np.r_[np.zeros(n), np.ones(n)]
        rowF = [np.r_[np.zeros(n), (np.arange(n) < k).astype(float)] for k in nFs]
        rowRest = [np.r_[np.zeros(n), (np.arange(n) >= k).astype(float)] for k in nFs]

        def test_err(b):   # b [S, D, C]
            e2 = (b - bs[:, :, None]) ** 2
            return (e2 * mf[None, :, None]).sum(1) / nf2[:, None], (e2 * mr[None, :, None]).sum(1) / nr2[:, None]

        # ---- pretraining: columns A(D), A(R), A(D minus F) for each share
        wcol = np.stack([rowR + rowFF, rowR] + [rowR + r for r in rowRest], 1)          # [rows, 2 + nshares]
        th = np.zeros((nseed, D, wcol.shape[1])); npt = int(round(tpt / DT)); rs = set(rec_steps(tpt).tolist())
        pt_curve, pt_t = [], []
        for it in range(npt + 1):
            b = c0 * np.sinh(2 * th)
            if it in rs:
                b0 = b[:, :, :1]; pred = X @ b0; Ef, Er = test_err(b0)
                row = [Ef[:, 0], Er[:, 0], set_err(pred, y, rowR)[:, 0], set_err(pred, y, rowFF)[:, 0]]
                row += [set_err(pred, y, r)[:, 0] for r in rowF] + [set_err(pred, y, r)[:, 0] for r in rowRest]
                pt_curve.append(np.stack(row, 1)); pt_t.append(it * DT)
            if it == npt: break
            th -= DT * (XT @ (wcol[None] * (X @ b - y[:, :, None])))
        th_AD = th[:, :, 0]; b_AR = c0 * np.sinh(2 * th[:, :, 1]); b_ADF = c0 * np.sinh(2 * th[:, :, 2:])
        b_pre = c0 * np.sinh(2 * th); pred_pre = X @ b_pre; Ef, Er = test_err(b_pre)
        refs = dict(E_f=Ef, E_r=Er, err_R=set_err(pred_pre, y, rowR), err_Ffull=set_err(pred_pre, y, rowFF))   # [S, 2 + nshares]

        # ---- fine-tuning
        cfg, A, TC = configs(n); C = len(cfg)
        cs = np.array([c["s"] for c in cfg]) * c0; si = np.array([c["share_idx"] for c in cfg])
        mF = np.stack([rowF[i] for i in si], 1); mRest = np.stack([rowRest[i] for i in si], 1)       # [rows, C]
        bUT = b_ADF[:, :, si]                                                                       # [S, D, C]
        th = np.repeat(th_AD[:, :, None], C, 2); alive = np.ones((nseed, 1, C), bool); t_div = np.full((nseed, C), np.inf)
        nft = int(round(t_ft / DT)); rsf = rec_steps(t_ft); out = np.full((nseed, C, len(METRICS), len(rsf)), np.nan); j = 0
        At, TCt = A.T[None], TC.T[None]                                                             # [1, rows, C]
        for it in range(nft + 1):
            b = cs * np.sinh(2 * th); pred = X @ b
            if it == rsf[j]:
                Ef, Er = test_err(b)
                m = np.stack([Ef, Er, set_err(pred, y, mF), set_err(pred, y, mRest), set_err(pred, y, rowR),
                              ((b - b_AR[:, :, None]) ** 2).sum(1) / b2[:, None], ((b - bUT) ** 2).sum(1) / b2[:, None], set_err(pred, y, rowFF)], 2)
                out[:, :, :, j] = np.where(alive.transpose(0, 2, 1), m, np.nan); j += 1
            if it == nft: break
            grad = XT @ (At * pred - TCt * y[:, :, None])
            with np.errstate(all="ignore"):
                th = np.where(alive, th - DT * grad, th)
            ok = np.isfinite(th).all(1, keepdims=True) & (np.abs(th).max(1, keepdims=True) < 12)
            t_div[(alive & ~ok)[:, 0, :]] = (it + 1) * DT; alive &= ok
        diverged = (~alive[:, 0, :]).mean(0)
        with np.errstate(all="ignore"):
            res = dict(mean=np.nanmean(out, 0), se=np.nanstd(out, 0, ddof=1) / np.sqrt(np.isfinite(out).sum(0)),
                       median=np.nanmedian(out, 0), final=out[:, :, :, -1], diverged=diverged, t_div=t_div,
                       pt_mean=np.mean(pt_curve, 1).T, pt_se=np.std(pt_curve, 1, ddof=1).T / np.sqrt(nseed),
                       pt_times=np.array(pt_t), ft_times=rsf * DT, refs={k: v for k, v in refs.items()},
                       theta_pre=th_AD, beta_AR=b_AR, beta_ADF=b_ADF, beta_star=bs)
        return cfg, res
    finally:
        WS, PS, SS, GOALS = saved


def save(path, alpha, tpt, sigma2, nseed, cfg, res):
    keys = ("w", "p", "share", "n_F", "n_Rp", "p_actual", "s", "goal")
    np.savez_compressed(path, alpha_PT=alpha, t_PT=tpt, sigma2=sigma2, nseed=nseed, D=D, k=K, dt=DT, T_FT=T_FT,
                        metrics=np.array(METRICS), pt_metrics=np.array(PT_METRICS),
                        cfg=np.array([[str(c[k]) for k in keys] for c in cfg]), cfg_keys=np.array(keys),
                        mean=res["mean"].astype(np.float32), se=res["se"].astype(np.float32), median=res["median"].astype(np.float32),
                        final=res["final"].astype(np.float32), diverged=res["diverged"].astype(np.float32), t_div=res["t_div"].astype(np.float32),
                        ft_times=res["ft_times"], pt_times=res["pt_times"], pt_mean=res["pt_mean"].astype(np.float32),
                        pt_se=res["pt_se"].astype(np.float32),
                        **{f"ref_{k}": v.astype(np.float32) for k, v in res["refs"].items()},
                        theta_pre=res["theta_pre"].astype(np.float32), beta_AR=res["beta_AR"].astype(np.float32),
                        beta_ADF=res["beta_ADF"].astype(np.float32), beta_star=res["beta_star"].astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=None, help="index into conditions() (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--nseed", type=int, default=24)
    ap.add_argument("--out", default="data/dln_grid")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    conds = conditions()
    if a.list:
        for i, c in enumerate(conds): print(i, c)
        raise SystemExit
    tasks = [a.task] if a.task is not None else range(len(conds))
    os.makedirs(a.out, exist_ok=True)
    for t in tasks:
        alpha, tpt, s2 = conds[t]; fn = os.path.join(a.out, f"cond_a{alpha:g}_t{tpt:g}_s{s2:g}.npz")
        if os.path.exists(fn): print("exists", fn); continue
        t0 = time.time(); cfg, res = run_condition(alpha, tpt, s2, a.nseed)
        save(fn + ".tmp.npz", alpha, tpt, s2, a.nseed, cfg, res); os.replace(fn + ".tmp.npz", fn)
        print(f"{fn}  {len(cfg)} configs  diverged {res['diverged'].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
