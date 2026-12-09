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
