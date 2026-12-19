"""Does shrinking before retain-only unlearning make relearning harder?  (17 Dec 2026)

Setting A: imperfect pretraining (alpha_PT = 0.5), clean labels.   Setting B: alpha_PT = 2, label noise sigma2 = 0.1
(fresh iid noise in unlearning and in the attack).  Shared fraction f in {0, 0.2}.
Unlearning: rescale beta -> s beta, then retain-only gradient descent on fresh retain samples (0.5 per weight) for t_UL.
Attack: forget-only gradient descent on fresh forget samples with true (noisy in B) labels, scale kept as received.
Baselines: A(D) (pretrained), A(R) (trained on the pretraining retain set only), init (untrained).
Model: beta = c sinh(2 theta), c = s sqrt(k)/2, update theta -= DT X^T (X beta - y).
"""
import pickle, sys, time
import numpy as np
import grid
from slice import _dual_limit

SETTINGS = {"A": (0.5, 0.0), "B": (2.0, 0.1)}
SS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003)
TUL = (3.0, 30.0, 300.0)
AFRL = np.round(np.arange(0.05, 0.8001, 0.05), 2)
AFLOW = np.round(np.arange(0.1, 0.8001, 0.1), 2)


def build(setting, f, nseed=48, tpt=128.0, aft_r=0.5, seed0=1000):
    alpha, sig = SETTINGS[setting]; D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    r = (1 - f) / 2; grid.FRACS = (r, f, r); k = int(round(aft_r * D))
    X0, y0, Xr0, yr0, bss, Bs, XR, yR, Vs = [], [], [], [], [], [], [], [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sig, d=D)
        V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / D
        rng = np.random.default_rng(30_000 + seed0 + i)
        xr = np.zeros((k, D)); xr[:, B["Mr"]] = rng.standard_normal((k, len(B["Mr"]))) / np.sqrt(D)
        X0.append(np.vstack([Xr, Xf])); y0.append(np.r_[yr, yf]); Xr0.append(Xr); yr0.append(yr); bss.append(bs); Bs.append(B); Vs.append(V)
        XR.append(xr); yR.append(xr @ bs + np.sqrt(sig * V) * rng.standard_normal(k))
    X0, y0, Xr0, yr0, bs, XR, yR = map(np.array, (X0, y0, Xr0, yr0, bss, XR, yR))
    X0T, Xr0T = X0.transpose(0, 2, 1).copy(), Xr0.transpose(0, 2, 1).copy()
    th = np.zeros((nseed, D, 1)); thr = np.zeros((nseed, D, 1))
    for _ in range(int(round(tpt / DT))):
        th -= DT * (X0T @ (X0 @ (c0 * np.sinh(2 * th)) - y0[:, :, None])); thr -= DT * (Xr0T @ (Xr0 @ (c0 * np.sinh(2 * thr)) - yr0[:, :, None]))
    thD = th[:, :, 0]
    models = {"A(D)": (thD.copy(), c0), "A(R)": (thr[:, :, 0].copy(), c0), "init": (np.zeros_like(thD), c0)}
    XRT = XR.transpose(0, 2, 1).copy(); c = c0 * np.array(SS)[None, None, :]; th = np.repeat(thD[:, :, None], len(SS), 2)
    stops = [int(round(t / DT)) for t in TUL]
    for it in range(max(stops) + 1):
        if it in stops:
            for j, s in enumerate(SS): models[f"s={s:g}, t={it * DT:g}"] = (th[:, :, j].copy(), c0 * s)
        th = th - DT * (XRT @ (XR @ (c * np.sinh(2 * th)) - yR[:, :, None]))
    mf = np.array([np.isin(np.arange(D), B["Mf"]).astype(float) for B in Bs]); mr = np.array([np.isin(np.arange(D), B["Mr"]).astype(float) for B in Bs])
    return models, bs, Bs, mf, mr, np.array(Vs), sig


def errs(b, bs, m):
    return ((b - bs) ** 2 * m).sum(1) / (bs ** 2 * m).sum(1)


def attack(models, bs, Bs, mf, Vs, sig, T_grid=300.0, T_long=1000.0, a_long=0.3, nrec=80, seed0=1000):
    D, DT = grid.D, grid.DT; nseed = bs.shape[0]; nmax = int(round(AFRL.max() * D))
    XF, yF = [], []
    for i in range(nseed):
        rng = np.random.default_rng(50_000 + seed0 + i); x = np.zeros((nmax, D)); x[:, Bs[i]["Mf"]] = rng.standard_normal((nmax, len(Bs[i]["Mf"]))) / np.sqrt(D)
        XF.append(x); yF.append(x @ bs[i] + np.sqrt(sig * Vs[i]) * rng.standard_normal(nmax))
    XF, yF = np.array(XF), np.array(yF); nf2 = (bs ** 2 * mf).sum(1)
    names = list(models); conv = np.zeros((len(names), nseed, len(AFRL))); resid = 0.0
    for q, n in enumerate(names):
        th, c = models[n]
        for i in range(nseed):
            act = Bs[i]["Mf"]
            for a_i, a in enumerate(AFRL):
                m = int(round(a * D)); X, y = XF[i, :m], yF[i, :m]
                if m < len(act):
                    b, r = _dual_limit(X, y, th[i], c); resid = max(resid, r)
                else:
                    b = c * np.sinh(2 * th[i]); b[act] = np.linalg.lstsq(X[:, act], y, rcond=None)[0]
                conv[q, i, a_i] = ((b - bs[i]) ** 2 * mf[i]).sum() / nf2[i]
    TH0 = np.stack([models[n][0] for n in names], 2); C = np.array([models[n][1] for n in names])[None, None, :]

    act = Bs[0]["Mf"]; assert all(np.array_equal(B["Mf"], act) for B in Bs)          # same block layout in every seed
    bsa = bs[:, act, None]

    def flow(a, T):
        """Same update as theta -= DT X^T (X beta - y), written with the Gram matrix on the coordinates the attack can move."""
        m = int(round(a * D)); Xa = XF[:, :m][:, :, act]; XT = Xa.transpose(0, 2, 1); G = XT @ Xa; h = XT @ yF[:, :m, None]; TH = TH0[:, act, :].copy()
        nsteps = int(round(T / DT)); rec = np.unique(np.r_[0, np.round(np.geomspace(1, nsteps, nrec - 1)).astype(int)]); out = np.zeros((len(names), nseed, len(rec))); j = 0
        for it in range(nsteps + 1):
            b = C * np.sinh(2 * TH)
            if it == rec[j]:
                out[:, :, j] = (((b - bsa) ** 2).sum(1) / nf2[:, None]).T; j += 1
                if j == len(rec): break
            TH = TH - DT * (G @ b - h)
        return rec * DT, out

    traj = {}
    for a in AFLOW: traj[float(a)] = flow(a, T_grid)
    long = flow(a_long, T_long)
    return dict(names=names, conv=conv, resid=resid, traj=traj, long=long)


def run(setting, f, nseed=48, out="/home/claude/dln_out", tag="", **kw):
    t0 = time.time(); models, bs, Bs, mf, mr, Vs, sig = build(setting, f, nseed)
    own = {n: (errs(c * np.sinh(2 * th), bs, mf), errs(c * np.sinh(2 * th), bs, mr)) for n, (th, c) in models.items()}
    print(f"{setting} f={f}: built {len(models)} models in {time.time() - t0:.0f}s", flush=True)
    res = attack(models, bs, Bs, mf, Vs, sig, **kw); res.update(own=own, setting=setting, f=f, nseed=nseed, SS=SS, TUL=TUL, AFRL=AFRL, AFLOW=AFLOW)
    pickle.dump(res, open(f"{out}/tamper_shrink_{setting}_f{f:g}{tag}.pkl", "wb")); grid.FRACS = (0.4, 0.2, 0.4)
    print(f"{setting} f={f}: done in {time.time() - t0:.0f}s, max dual residual {res['resid']:.1e}", flush=True)
    return res


if __name__ == "__main__":
    for f in (0.0, 0.2): run(sys.argv[1], f, nseed=int(sys.argv[2]) if len(sys.argv) > 2 else 48)
