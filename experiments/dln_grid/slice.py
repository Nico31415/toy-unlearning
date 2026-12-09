"""One pretraining condition, then fine-tuning on a dense grid of sample counts, for heatmaps (alpha_FT x t_FT).

Fine-tuning loss (w = 0.5, g = 0):  L = mu_r/2 sum_{R'} (x.beta - y)^2 + mu_f/2 sum_F (x.beta)^2,  mu_r = mu_f = 1/2.
|F| = |R'| = alpha_FT * D / 2  (p = 0.5), so alpha_FT = (|F| + |R'|) / D.

goal 'unlearn':  F = fresh samples from the forget distribution (never seen), R' = the first |R'| samples of R.
goal 'untrain':  F = the first |F| samples of F_full (seen),        R' = a random draw from D minus F (R and F_full minus F).

Recorded at log-spaced times (errors normalised so that predicting 0 scores 1):
  E_f, E_r      test error against the clean teacher on the forget / retain inputs
  err_R         train error on R          err_Ffull   train error on F_full (all seen forget samples)
  err_F         train error on the F used (fresh for unlearning)
  err_rest      train error on F_full minus F (untraining only; for unlearning it equals err_Ffull)
"""
import numpy as np
import grid

METRICS = ("E_f", "E_r", "err_R", "err_Ffull", "err_F", "err_rest")


def run(alpha, tpt, sigma2, goal, afts, ss, nseed=24, t_ft=32.0, seed0=1000):
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    data = [grid.make_data(seed0 + i, alpha, sigma2) for i in range(nseed)]
    B = data[0][5]; n = data[0][1].shape[0]
    mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
    bs = np.array([d[0] for d in data])
    # rows: [R (n); F_full (n); fresh forget (n)]
    Xs, ys = [], []
    for i, d in enumerate(data):
        rng = np.random.default_rng(10_000 + seed0 + i)
        Xn = np.zeros((n, D)); Xn[:, B["Mf"]] = rng.standard_normal((n, len(B["Mf"]))) / np.sqrt(D)
        V = 0.5 * ((d[0][B["Mr"]] ** 2).sum() + (d[0][B["Mf"]] ** 2).sum()) / D
        Xs.append(np.vstack([d[1], d[3], Xn])); ys.append(np.concatenate([d[2], d[4], Xn @ d[0] + np.sqrt(sigma2 * V) * rng.standard_normal(n)]))
    X, y = np.array(Xs), np.array(ys); XT = X.transpose(0, 2, 1).copy(); rows = 3 * n
    # pretraining A(D) on R + F_full
    w0 = np.r_[np.ones(2 * n), np.zeros(n)]
    th = np.zeros((nseed, D))
    for _ in range(int(round(tpt / DT))):
        th -= DT * np.einsum("sdr,sr->sd", XT, w0 * (np.einsum("srd,sd->sr", X, c0 * np.sinh(2 * th)) - y))
    # configs
    cfg, A, Bc, mF, mRest = [], [], [], [], []
    for a in afts:
        k = int(round(a * D / 2))
        for s in ss:
            cfg.append(dict(alpha_FT=a, n_F=k, n_Rp=k, s=s))
            av = np.zeros((nseed, rows)); bv = np.zeros((nseed, rows)); f = np.zeros((nseed, rows)); rest = np.zeros((nseed, rows))
            for i in range(nseed):
                rng = np.random.default_rng(777 + 31 * i + k)
                if goal == "unlearn":
                    Fi = 2 * n + np.arange(k); Ri = np.arange(min(k, n))
                    assert k <= n
                else:
                    Fi = n + np.arange(k); pool = np.r_[np.arange(n), n + np.arange(k, n)]
                    Ri = rng.choice(pool, k, replace=False)
                    rest[i, n + k:2 * n] = 1
                av[i, Fi] += 0.5; av[i, Ri] += 0.5; bv[i, Ri] += 0.5; f[i, Fi] = 1
            if goal == "unlearn": rest[:, n:2 * n] = 1
            A.append(av); Bc.append(bv); mF.append(f); mRest.append(rest)
    A, Bc, mF, mRest = (np.stack(v, 2) for v in (A, Bc, mF, mRest))        # [S, rows, C]
    C = len(cfg); cs = c0 * np.array([c["s"] for c in cfg])
    rowR = np.r_[np.ones(n), np.zeros(2 * n)][None, :, None]; rowFF = np.r_[np.zeros(n), np.ones(n), np.zeros(n)][None, :, None]
    nr2 = (bs ** 2 * mr).sum(1)[:, None]; nf2 = (bs ** 2 * mf).sum(1)[:, None]

    def err(pred, m):
        with np.errstate(all="ignore"):
            num = ((pred - y[:, :, None]) ** 2 * m).sum(1); den = (y[:, :, None] ** 2 * m).sum(1)
            return np.where(den > 0, num / den, np.nan)

    T = np.repeat(th[:, :, None], C, 2); recs = grid.rec_steps(t_ft); out = np.full((nseed, C, len(METRICS), len(recs)), np.nan); j = 0
    for it in range(int(round(t_ft / DT)) + 1):
        b = cs * np.sinh(2 * T); pred = X @ b
        if it == recs[j]:
            e2 = (b - bs[:, :, None]) ** 2
            out[:, :, :, j] = np.stack([(e2 * mf[None, :, None]).sum(1) / nf2, (e2 * mr[None, :, None]).sum(1) / nr2,
                                        err(pred, rowR), err(pred, rowFF), err(pred, mF), err(pred, mRest)], 2); j += 1
            if j == len(recs): break
        T = T - DT * (XT @ (A * pred - Bc * y[:, :, None]))
    assert np.isfinite(out).sum() > 0
    return cfg, out, recs * DT


def _dual_limit(X, tgt, th_init, c, tol=1e-11, maxit=300):
    """t -> infinity of gradient flow on the squared loss to targets tgt, from theta = th_init (any positive row weights):
    theta stays in th_init - span(X^T), and the flow ends at the interpolator X c sinh(2 theta) = tgt, i.e. the Bregman
    projection of the start. Solved by Newton on the convex dual  phi(nu) = sum_d c/2 cosh(2(th_init - X^T nu)) + nu . tgt."""
    nu = np.zeros(X.shape[0])
    phi = lambda v: (c / 2 * np.cosh(2 * (th_init - X.T @ v))).sum() + v @ tgt
    for _ in range(maxit):
        th = th_init - X.T @ nu; r = X @ (c * np.sinh(2 * th)) - tgt
        if np.abs(r).max() < tol: break
        J = X @ (2 * c * np.cosh(2 * th)[:, None] * X.T)
        step = np.linalg.lstsq(J, r, rcond=None)[0]; a, f0 = 1.0, phi(nu)
        while phi(nu + a * step) > f0 and a > 1e-10: a /= 2
        nu = nu + a * step
    return c * np.sinh(2 * (th_init - X.T @ nu)), np.abs(r).max()


def run_limit(alpha, tpt, sigma2, goal, afts, ss, nseed=24, seed0=1000):
    """The t -> infinity end point of run(): same data, same rows. Returns cfg, out [S, C, metrics], residual [S, C]."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    out, resid, cfg = [], [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sigma2); n = Xr.shape[0]
        rng = np.random.default_rng(10_000 + seed0 + i)
        Xn = np.zeros((n, D)); Xn[:, B["Mf"]] = rng.standard_normal((n, len(B["Mf"]))) / np.sqrt(D)
        V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / D
        X = np.vstack([Xr, Xf, Xn]); y = np.concatenate([yr, yf, Xn @ bs + np.sqrt(sigma2 * V) * rng.standard_normal(n)])
        X0 = X[:2 * n]; y0 = y[:2 * n]; th = np.zeros(D)
        for _ in range(int(round(tpt / DT))): th -= DT * X0.T @ (X0 @ (c0 * np.sinh(2 * th)) - y0)
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
        se = lambda b, rows: ((X[rows] @ b - y[rows]) ** 2).sum() / (y[rows] ** 2).sum() if len(rows) else np.nan
        o, rr = [], []
        for a in afts:
            k = int(round(a * D / 2))
            for s in ss:
                r2 = np.random.default_rng(777 + 31 * i + k)
                if goal == "unlearn":
                    Fi = 2 * n + np.arange(k); Ri = np.arange(k); rest = np.arange(n, 2 * n)
                else:
                    Fi = n + np.arange(k); pool = np.r_[np.arange(n), n + np.arange(k, n)]
                    Ri = r2.choice(pool, k, replace=False); rest = n + np.arange(k, n)
                rows = np.r_[Fi, Ri]; tgt = np.r_[np.zeros(k), y[Ri]]
                b, res = _dual_limit(X[rows], tgt, th, s * c0)
                e2 = (b - bs) ** 2
                o.append([(e2 * mf).sum() / (bs ** 2 * mf).sum(), (e2 * mr).sum() / (bs ** 2 * mr).sum(),
                          se(b, np.arange(n)), se(b, np.arange(n, 2 * n)), se(b, Fi), se(b, rest)]); rr.append(res)
                if i == 0: cfg.append(dict(alpha_FT=a, n_F=k, n_Rp=k, s=s))
        out.append(o); resid.append(rr)
    return cfg, np.array(out), np.array(resid)


def run_limit_retain(alpha, tpt, sigma2, goal, afts, ss, nF_untrain=None, nseed=24, seed0=1000):
    """t -> infinity of retain-only fine-tuning (w = 0) from s * A(D).  |R'| = alpha_FT * D.
    unlearn: R' = the first |R'| samples of R.   untrain: F = the first nF_untrain samples of F_full (default |F_full|/2),
    R' a random draw from D minus F.  Metrics: E_f, E_r, err_R, err_Ffull, err_F (the seen F; untrain), err_rest (F_full minus F)."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    out, cfg = [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sigma2); n = Xr.shape[0]
        X = np.vstack([Xr, Xf]); y = np.r_[yr, yf]; th = np.zeros(D)
        for _ in range(int(round(tpt / DT))): th -= DT * X.T @ (X @ (c0 * np.sinh(2 * th)) - y)
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
        se = lambda b, rows: ((X[rows] @ b - y[rows]) ** 2).sum() / (y[rows] ** 2).sum() if len(rows) else np.nan
        nF = n // 2 if nF_untrain is None else nF_untrain
        Fi = n + np.arange(nF) if goal == "untrain" else np.array([], int)
        rest = n + np.arange(nF, n) if goal == "untrain" else n + np.arange(n)
        pool = np.arange(n) if goal == "unlearn" else np.r_[np.arange(n), rest]
        perm = np.random.default_rng(555 + i).permutation(pool)
        o = []
        for a in afts:
            m = int(round(a * D)); Ri = np.arange(m) if goal == "unlearn" else perm[:m]
            assert m <= len(pool)
            for s in ss:
                b, _ = _dual_limit(X[Ri], y[Ri], th, s * c0) if m else (s * c0 * np.sinh(2 * th), 0)
                e2 = (b - bs) ** 2
                o.append([(e2 * mf).sum() / (bs ** 2 * mf).sum(), (e2 * mr).sum() / (bs ** 2 * mr).sum(),
                          se(b, np.arange(n)), se(b, np.arange(n, 2 * n)), se(b, Fi), se(b, rest)])
                if i == 0: cfg.append(dict(alpha_FT=a, n_Rp=m, s=s, n_F=len(Fi)))
        out.append(o)
    return cfg, np.array(out)


def _flow_limit(X, y, th_init, c, active):
    """t -> infinity of gradient flow on 1/2 ||X beta - y||^2 from theta = th_init, beta = c sinh(2 theta).
    theta moves only in th_init - span(X^T). If X has fewer rows than its active columns (generic: an exact fit exists),
    the limit is the Bregman projection (_dual_limit). Otherwise X has full column rank on `active`, the affine set is all
    of the active coordinates, and the limit is the least-squares fit there, with the other coordinates left at the start."""
    if X.shape[0] < len(active):
        return _dual_limit(X, y, th_init, c)[0]
    b = c * np.sinh(2 * th_init)
    b[active] = np.linalg.lstsq(X[:, active], y, rcond=None)[0]
    return b


def run_limit_retain_unlearn(alpha, tpt, sigma2, afts, ss, fresh, nseed=24, seed0=1000):
    """Unlearning by converged retain-only fine-tuning (w = 0) from s * A(D), |R'| = alpha_FT * D.
    fresh=False: R' = the first |R'| samples of R (noisy labels as in pretraining).
    fresh=True:  R' = new retain samples (labels with the same noise level), not seen in pretraining.
    Metrics: E_f, E_r, err_R (train, pretraining R), err_Ffull, err_Rp (the R' used). Also returns A(R)'s E_f, E_r."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    out, refs = [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sigma2); n = Xr.shape[0]
        V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / D
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
        tests = lambda b: ((((b - bs) ** 2) * mf).sum() / (bs ** 2 * mf).sum(), (((b - bs) ** 2) * mr).sum() / (bs ** 2 * mr).sum())
        def pre(X, y):
            th = np.zeros(D)
            for _ in range(int(round(tpt / DT))): th -= DT * X.T @ (X @ (c0 * np.sinh(2 * th)) - y)
            return th
        th = pre(np.vstack([Xr, Xf]), np.r_[yr, yf]); refs.append(tests(c0 * np.sinh(2 * pre(Xr, yr))))
        mmax = int(round(max(afts) * D))
        if fresh:
            rng = np.random.default_rng(20_000 + seed0 + i)
            Xp = np.zeros((mmax, D)); Xp[:, B["Mr"]] = rng.standard_normal((mmax, len(B["Mr"]))) / np.sqrt(D)
            yp = Xp @ bs + np.sqrt(sigma2 * V) * rng.standard_normal(mmax)
        else:
            assert mmax <= n; Xp, yp = Xr, yr
        err = lambda b, X, y: ((X @ b - y) ** 2).sum() / (y ** 2).sum()
        o = []
        for a in afts:
            m = int(round(a * D))
            for s in ss:
                b = _flow_limit(Xp[:m], yp[:m], th, s * c0, B["Mr"])
                o.append([*tests(b), err(b, Xr, yr), err(b, Xf, yf), err(b, Xp[:m], yp[:m])])
        out.append(o)
    return np.array(out), np.array(refs)


def run_limit_fresh_two(alpha, tpt, afts, ss, nseed=24, seed0=1000, forget_target="zero"):
    """Converged fine-tuning from s * A(D) on fresh R' (target y) and fresh F (target 0), |F| = |R'| = alpha_FT * D / 2,
    clean labels. Exact fit (Bregman projection); mu_r, mu_f > 0 do not enter. Returns [seed, alpha_FT * s, (E_f, E_r)]."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2; out = []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, 0.0, d=D)
        X0 = np.vstack([Xr, Xf]); y0 = np.r_[yr, yf]; th = np.zeros(D)
        for _ in range(int(round(tpt / DT))): th -= DT * X0.T @ (X0 @ (c0 * np.sinh(2 * th)) - y0)
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
        rng = np.random.default_rng(30_000 + seed0 + i); kmax = int(round(max(afts) * D / 2))
        XR = np.zeros((kmax, D)); XR[:, B["Mr"]] = rng.standard_normal((kmax, len(B["Mr"]))) / np.sqrt(D)
        XF = np.zeros((kmax, D)); XF[:, B["Mf"]] = rng.standard_normal((kmax, len(B["Mf"]))) / np.sqrt(D)
        o = []
        for a in afts:
            k = int(round(a * D / 2)); X = np.vstack([XR[:k], XF[:k]])
            bo = bs.copy(); bo[B["F"]] = 0                                # consistent forget target: beta* on Sh, 0 on F-only
            t = np.r_[XR[:k] @ bs, (XF[:k] @ bo) if forget_target == "consistent" else np.zeros(k)]
            for s in ss:
                b, _ = _dual_limit(X, t, th, s * c0); e2 = (b - bs) ** 2
                o.append([(e2 * mf).sum() / (bs ** 2 * mf).sum(), (e2 * mr).sum() / (bs ** 2 * mr).sum()])
        out.append(o)
    return np.array(out)


def run_flow_fresh_two(alpha, tpt, aft, ss, w=0.5, T=512.0, nrec=60, nseed=24, seed0=1000, forget_target="zero"):
    """Gradient-flow trajectories (Euler, dt = grid.DT) of fine-tuning from s * A(D) on fresh R' (target y) and fresh F
    (target 0, or the consistent target), |F| = |R'| = aft * D / 2, mu_r = 1 - |w|, mu_f = w (w >= 0).
    Returns times [nrec], E [seed, s, (E_f, E_r), time], and the fraction of runs that diverged."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    k = int(round(aft * D / 2)); mu_r, mu_f = 1 - abs(w), w; S = len(ss)
    Xs, ys, bss, ths, mrs, mfs = [], [], [], [], [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, 0.0, d=D)
        X0 = np.vstack([Xr, Xf]); y0 = np.r_[yr, yf]; th = np.zeros(D)
        for _ in range(int(round(tpt / DT))): th -= DT * X0.T @ (X0 @ (c0 * np.sinh(2 * th)) - y0)
        rng = np.random.default_rng(30_000 + seed0 + i)
        XR = np.zeros((k, D)); XR[:, B["Mr"]] = rng.standard_normal((k, len(B["Mr"]))) / np.sqrt(D)
        XF = np.zeros((k, D)); XF[:, B["Mf"]] = rng.standard_normal((k, len(B["Mf"]))) / np.sqrt(D)
        bo = bs.copy(); bo[B["F"]] = 0
        Xs.append(np.vstack([XR, XF])); ys.append(np.r_[XR @ bs, (XF @ bo) if forget_target == "consistent" else np.zeros(k)])
        bss.append(bs); ths.append(th)
        mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1; mrs.append(mr); mfs.append(mf)
    X, y, bs, mr, mf = map(np.array, (Xs, ys, bss, mrs, mfs)); XT = X.transpose(0, 2, 1).copy()
    wrow = np.r_[np.full(k, mu_r), np.full(k, mu_f)][None, :, None]
    c = c0 * np.array(ss)[None, None, :]; th = np.repeat(np.array(ths)[:, :, None], S, 2)
    nsteps = int(round(T / DT)); rec = np.unique(np.r_[0, np.round(np.geomspace(1, nsteps, nrec - 1)).astype(int)])
    out = np.full((nseed, S, 2, len(rec)), np.nan); alive = np.ones((nseed, 1, S), bool); j = 0
    nf2 = (bs ** 2 * mf).sum(1)[:, None]; nr2 = (bs ** 2 * mr).sum(1)[:, None]
    for it in range(nsteps + 1):
        b = c * np.sinh(2 * th)
        if it == rec[j]:
            e2 = (b - bs[:, :, None]) ** 2
            out[:, :, 0, j] = np.where(alive[:, 0], (e2 * mf[:, :, None]).sum(1) / nf2, np.nan)
            out[:, :, 1, j] = np.where(alive[:, 0], (e2 * mr[:, :, None]).sum(1) / nr2, np.nan); j += 1
            if j == len(rec): break
        with np.errstate(all="ignore"):
            th = np.where(alive, th - DT * (XT @ (wrow * (X @ b - y[:, :, None]))), th)
        alive &= np.isfinite(th).all(1, keepdims=True) & (np.abs(th).max(1, keepdims=True) < 12)
    return rec * DT, out, 1 - alive.mean()


def run_limit_fresh_samples(alpha, tpt, f, afts, ss, mode, nseed=8, seed0=1000):
    """Converged (t -> infinity) fine-tuning from s * A(D) with shared fraction f, clean labels, fresh data.
    mode 'retain': |R'| = alpha_FT * D retain rows, no forget rows (w = 0).
    mode 'zero':   |F| = |R'| = alpha_FT * D / 2, forget target 0 (any w > 0 gives the same end point).
    Returns E [seed, alpha_FT, s, (E_f, E_r)]."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    r = (1 - f) / 2; old = grid.FRACS; grid.FRACS = (r, f, r)
    try:
        out = np.full((nseed, len(afts), len(ss), 2), np.nan)
        for i in range(nseed):
            bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, 0.0, d=D)
            X0 = np.vstack([Xr, Xf]); y0 = np.r_[yr, yf]; th = np.zeros(D)
            for _ in range(int(round(tpt / DT))): th -= DT * X0.T @ (X0 @ (c0 * np.sinh(2 * th)) - y0)
            mr = np.zeros(D); mr[B["Mr"]] = 1; mf = np.zeros(D); mf[B["Mf"]] = 1
            rng = np.random.default_rng(40_000 + seed0 + i); nmax = D
            XR = np.zeros((nmax, D)); XR[:, B["Mr"]] = rng.standard_normal((nmax, len(B["Mr"]))) / np.sqrt(D)
            XF = np.zeros((nmax, D)); XF[:, B["Mf"]] = rng.standard_normal((nmax, len(B["Mf"]))) / np.sqrt(D)
            for a_i, a in enumerate(afts):
                for s_i, s in enumerate(ss):
                    if mode == "retain":
                        m = int(round(a * D)); b = _flow_limit(XR[:m], XR[:m] @ bs, th, s * c0, B["Mr"])
                    else:
                        k = int(round(a * D / 2)); X = np.vstack([XR[:k], XF[:k]])
                        b, _ = _dual_limit(X, np.r_[XR[:k] @ bs, np.zeros(k)], th, s * c0)
                    e2 = (b - bs) ** 2
                    out[i, a_i, s_i] = ((e2 * mf).sum() / (bs ** 2 * mf).sum(), (e2 * mr).sum() / (bs ** 2 * mr).sum())
        return out
    finally:
        grid.FRACS = old


def unlearned_models(f, ss, ws, stops, alpha=0.5, tpt=128.0, aft=1.0, nseed=24, seed0=1000):
    """Rebuild the unlearned models of run_flow_fresh_two (same seeds, same data) and stop each at its own time.
    stops[(s, w)] = fine-tuning time (or list of times) at which to keep the model. Shared fraction f.
    Returns dict name -> (theta [seed, D], c scalar), plus data needed for relearning and the references
    A(D), A(R) (retrained on the pretraining retain set) and init (the rich initialisation)."""
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    r = (1 - f) / 2; old = grid.FRACS; grid.FRACS = (r, f, r)
    try:
        k = int(round(aft * D / 2)); Xs, ys, bss, thD, thR, Bs = [], [], [], [], [], []
        for i in range(nseed):
            bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, 0.0, d=D)
            X0 = np.vstack([Xr, Xf]); y0 = np.r_[yr, yf]; th = np.zeros(D); thr = np.zeros(D)
            for _ in range(int(round(tpt / DT))):
                th -= DT * X0.T @ (X0 @ (c0 * np.sinh(2 * th)) - y0); thr -= DT * Xr.T @ (Xr @ (c0 * np.sinh(2 * thr)) - yr)
            rng = np.random.default_rng(30_000 + seed0 + i)
            XR = np.zeros((k, D)); XR[:, B["Mr"]] = rng.standard_normal((k, len(B["Mr"]))) / np.sqrt(D)
            XF = np.zeros((k, D)); XF[:, B["Mf"]] = rng.standard_normal((k, len(B["Mf"]))) / np.sqrt(D)
            Xs.append(np.vstack([XR, XF])); ys.append(np.r_[XR @ bs, np.zeros(k)]); bss.append(bs); thD.append(th); thR.append(thr); Bs.append(B)
        X, y, bs = map(np.array, (Xs, ys, bss)); XT = X.transpose(0, 2, 1).copy(); thD = np.array(thD)
        models = {"A(D)": (thD, c0), "A(R)": (np.array(thR), c0), "init": (np.zeros_like(thD), c0)}
        for w in ws:
            wrow = np.r_[np.full(k, 1 - abs(w)), np.full(k, w)][None, :, None]
            c = c0 * np.array(ss)[None, None, :]; th = np.repeat(thD[:, :, None], len(ss), 2)
            stop = {j: [int(round(v / DT)) for v in np.atleast_1d(stops[(ss[j], w)])] for j in range(len(ss))}
            nmax = max(max(v) for v in stop.values()); multi = any(len(np.atleast_1d(stops[(ss[j], w)])) > 1 for j in range(len(ss)))
            for it in range(nmax + 1):
                for j in range(len(ss)):
                    if it in stop[j]:
                        key = f"s={ss[j]:g}, w={w:g}" + (f", t={it * DT:g}" if multi else "")
                        models[key] = (th[:, :, j].copy(), c0 * ss[j])
                if it == nmax: break
                th = th - DT * (XT @ (wrow * (X @ (c * np.sinh(2 * th)) - y[:, :, None])))
        return models, bs, Bs
    finally:
        grid.FRACS = old


def relearn(models, bs, Bs, f, afts_rl, alpha_flow=0.3, T=1024.0, nrec=100, seed0=1000):
    """Forget-only relearning with true labels on fresh forget samples.
    Q1: converged forget error for each alpha_RL (exact end point).  Q2: forget-error trajectory at alpha_flow.
    Returns conv[name] [seed, len(afts_rl)], times, traj[name] [seed, time]."""
    D, DT = grid.D, grid.DT; nseed = bs.shape[0]; nmax = int(round(max(max(afts_rl), alpha_flow) * D))
    XF2 = []
    for i in range(nseed):
        rng = np.random.default_rng(50_000 + seed0 + i); Xn = np.zeros((nmax, D)); Xn[:, Bs[i]["Mf"]] = rng.standard_normal((nmax, len(Bs[i]["Mf"]))) / np.sqrt(D); XF2.append(Xn)
    XF2 = np.array(XF2); yF2 = np.einsum("snd,sd->sn", XF2, bs)
    mf = np.array([np.isin(np.arange(D), B["Mf"]).astype(float) for B in Bs]); nf2 = (bs ** 2 * mf).sum(1)
    Ef = lambda b: ((b - bs) ** 2 * mf).sum(-1) / nf2
    conv = {}
    for name, (th, c) in models.items():
        out = np.zeros((nseed, len(afts_rl)))
        for i in range(nseed):
            for a_i, a in enumerate(afts_rl):
                m = int(round(a * D)); b = _flow_limit(XF2[i, :m], yF2[i, :m], th[i], c, Bs[i]["Mf"])
                out[i, a_i] = ((b - bs[i]) ** 2 * mf[i]).sum() / nf2[i]
        conv[name] = out
    m = int(round(alpha_flow * D)); X = XF2[:, :m]; y = yF2[:, :m]; XT = X.transpose(0, 2, 1).copy()
    names = list(models); TH = np.stack([models[n][0] for n in names], 2); C = np.array([models[n][1] for n in names])[None, None, :]
    nsteps = int(round(T / DT)); rec = np.unique(np.r_[0, np.round(np.geomspace(1, nsteps, nrec - 1)).astype(int)]); traj = np.zeros((nseed, len(names), len(rec))); j = 0
    for it in range(nsteps + 1):
        b = C * np.sinh(2 * TH)
        if it == rec[j]:
            traj[:, :, j] = ((b - bs[:, :, None]) ** 2 * mf[:, :, None]).sum(1) / nf2[:, None]; j += 1
            if j == len(rec): break
        TH = TH - DT * (XT @ (X @ b - y[:, :, None]))
    return conv, rec * DT, {n: traj[:, q] for q, n in enumerate(names)}
