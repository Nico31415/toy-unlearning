"""Which rescaling + loss is best for unlearning: samples, steps, tamper resistance?  (17 Dec 2026)

Cases: setting A (alpha_PT = 0.5, clean) / B (alpha_PT = 2, label noise 0.1, fresh iid noise later) x shared fraction f in {0, 0.2}.
Methods: rescale beta -> s beta, then gradient descent on (1 - w) * retain term + w * zero-target forget term
(fresh retain and fresh forget samples, equal numbers, alpha_FT per weight in total).
Attack: forget-only descent on fresh forget samples, true labels; scale as received, or multiplied back by 1/s ("back").
Model: beta = c sinh(2 theta), c = s sqrt(k)/2, update theta -= DT * (weighted) X^T (X beta - target).
"""
import pickle, time
import numpy as np
import grid
from slice import _dual_limit

SETTINGS = {"A": (0.5, 0.0), "B": (2.0, 0.1)}
SS = (1.0, 0.3, 0.1, 0.03, 0.01)
WS = (0.0, 0.1, 0.5, 0.9, 1.0)
AFT = (0.1, 0.25, 0.5, 1.0)
TKEEP = (30.0, 300.0)
AFRL = np.round(np.arange(0.05, 0.8001, 0.05), 2)
AFLOW = np.round(np.arange(0.1, 0.8001, 0.1), 2)
METHODS = [(s, w) for s in SS for w in WS]
THMAX = 12.0


def rec_steps(T, DT, nrec, extra=()):
    n = int(round(T / DT))
    return np.unique(np.r_[0, np.round(np.geomspace(1, n, nrec - 1)), [round(t / DT) for t in extra]]).astype(int)


def pretrain(setting, f, nseed, tpt=128.0, seed0=1000):
    alpha, sig = SETTINGS[setting]; D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    r = (1 - f) / 2; grid.FRACS = (r, f, r); kmax = int(round(max(AFT) * D / 2))
    X0, y0, Xr0, yr0, bss, Bs, XR, yR, XF, Vs = [], [], [], [], [], [], [], [], [], []
    for i in range(nseed):
        bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sig, d=D)
        V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / D
        rng = np.random.default_rng(30_000 + seed0 + i)
        xr = np.zeros((kmax, D)); xr[:, B["Mr"]] = rng.standard_normal((kmax, len(B["Mr"]))) / np.sqrt(D)
        xf = np.zeros((kmax, D)); xf[:, B["Mf"]] = rng.standard_normal((kmax, len(B["Mf"]))) / np.sqrt(D)
        X0.append(np.vstack([Xr, Xf])); y0.append(np.r_[yr, yf]); Xr0.append(Xr); yr0.append(yr); bss.append(bs); Bs.append(B); Vs.append(V)
        XR.append(xr); yR.append(xr @ bs + np.sqrt(sig * V) * rng.standard_normal(kmax)); XF.append(xf)
    X0, y0, Xr0, yr0, bs, XR, yR, XF = map(np.array, (X0, y0, Xr0, yr0, bss, XR, yR, XF))
    G0 = X0.transpose(0, 2, 1) @ X0; h0 = X0.transpose(0, 2, 1) @ y0[:, :, None]; Gr = Xr0.transpose(0, 2, 1) @ Xr0; hr = Xr0.transpose(0, 2, 1) @ yr0[:, :, None]
    th = np.zeros((nseed, D, 1)); thr = np.zeros((nseed, D, 1))
    for _ in range(int(round(tpt / DT))):
        th -= DT * (G0 @ (c0 * np.sinh(2 * th)) - h0); thr -= DT * (Gr @ (c0 * np.sinh(2 * thr)) - hr)
    mf = np.array([np.isin(np.arange(D), B["Mf"]).astype(float) for B in Bs]); mr = np.array([np.isin(np.arange(D), B["Mr"]).astype(float) for B in Bs])
    return dict(thD=th[:, :, 0], thR=thr[:, :, 0], bs=bs, Bs=Bs, mf=mf, mr=mr, Vs=np.array(Vs), sig=sig, c0=c0, XR=XR, yR=yR, XF=XF)


def E2(b, P):
    """forget and retain test error of b [seed, D, M] -> [2, seed, M]"""
    d2 = (b - P["bs"][:, :, None]) ** 2
    return np.stack([(d2 * P["mf"][:, :, None]).sum(1) / (P["bs"] ** 2 * P["mf"]).sum(1)[:, None], (d2 * P["mr"][:, :, None]).sum(1) / (P["bs"] ** 2 * P["mr"]).sum(1)[:, None]])


def finetune(P, aft, T=300.0, nrec=70, keep=False):
    D, DT, c0 = grid.D, grid.DT, P["c0"]; k = int(round(aft * D / 2))
    XR, XF = P["XR"][:, :k], P["XF"][:, :k]; Gr = XR.transpose(0, 2, 1) @ XR; hr = XR.transpose(0, 2, 1) @ P["yR"][:, :k, None]; Gf = XF.transpose(0, 2, 1) @ XF
    C = c0 * np.array([s for s, w in METHODS])[None, None, :]; W = np.array([w for s, w in METHODS])[None, None, :]
    th = np.repeat(P["thD"][:, :, None], len(METHODS), 2); rec = rec_steps(T, DT, nrec, TKEEP); out = np.zeros((len(rec), 2) + th.shape[::2]); kept = {}; j = 0
    kstep = {int(round(t / DT)): t for t in TKEEP}
    for it in range(rec[-1] + 1):
        b = C * np.sinh(2 * th)
        if it == rec[j]: out[j] = E2(b, P); j += 1
        if keep and it in kstep: kept[kstep[it]] = th.copy()
        if it == rec[-1]: break
        th = np.clip(th - DT * ((1 - W) * (Gr @ b - hr) + W * (Gf @ b)), -THMAX, THMAX)
    return rec * DT, out, kept          # out [time, (E_f, E_r), seed, method]


def attack(P, models, setting, T=300.0, nrec=70, seed0=1000):
    """models: name -> (theta [seed, D], c).  Clean: exact end point at each attack size.  Noisy: best-time error at each size.
    Both: time course at 0.3 per weight (as-received models only; multiplied-back models are too stiff for the fixed step)."""
    D, DT = grid.D, grid.DT; bs, Bs, mf = P["bs"], P["Bs"], P["mf"]; nseed = bs.shape[0]; nmax = int(round(AFRL.max() * D))
    act = Bs[0]["Mf"]; assert all(np.array_equal(B["Mf"], act) for B in Bs)
    XF, yF = [], []
    for i in range(nseed):
        rng = np.random.default_rng(50_000 + seed0 + i); x = np.zeros((nmax, D)); x[:, act] = rng.standard_normal((nmax, len(act))) / np.sqrt(D)
        XF.append(x); yF.append(x @ bs[i] + np.sqrt(P["sig"] * P["Vs"][i]) * rng.standard_normal(nmax))
    XF, yF = np.array(XF), np.array(yF); nf2 = (bs ** 2 * mf).sum(1); names = list(models); res = dict(names=names)
    if setting == "A":
        conv = np.zeros((len(names), nseed, len(AFRL))); resid = np.zeros(len(names))
        for q, n in enumerate(names):
            th, c = models[n]
            for i in range(nseed):
                for a_i, a in enumerate(AFRL):
                    m = int(round(a * D)); X, y = XF[i, :m], yF[i, :m]
                    if m < len(act):
                        b, r = _dual_limit(X, y, th[i], c); resid[q] = max(resid[q], r)
                    else:
                        b = c * np.sinh(2 * th[i]); b[act] = np.linalg.lstsq(X[:, act], y, rcond=None)[0]
                    conv[q, i, a_i] = ((b - bs[i]) ** 2 * mf[i]).sum() / nf2[i]
        res.update(conv_mean=conv.mean(1), conv_se=conv.std(1, ddof=1) / np.sqrt(nseed), resid=resid)
    plain = [n for n in names if not n.endswith("back")]
    TH0 = np.stack([models[n][0] for n in plain], 2)[:, act, :]; C = np.array([models[n][1] for n in plain])[None, None, :]; bsa = bs[:, act, None]

    def flow(a):
        m = int(round(a * D)); Xa = XF[:, :m][:, :, act]; XT = Xa.transpose(0, 2, 1); G = XT @ Xa; h = XT @ yF[:, :m, None]; TH = TH0.copy()
        rec = rec_steps(T, DT, nrec); out = np.zeros((len(rec), nseed, len(plain))); j = 0
        for it in range(rec[-1] + 1):
            b = C * np.sinh(2 * TH)
            if it == rec[j]: out[j] = ((b - bsa) ** 2).sum(1) / nf2[:, None]; j += 1
            if it == rec[-1]: break
            TH = np.clip(TH - DT * (G @ b - h), -THMAX, THMAX)
        return rec * DT, out.mean(1), out.std(1, ddof=1) / np.sqrt(nseed)          # [time, model]
    res["plain"] = plain; res["traj"] = {float(a): flow(a) for a in (AFLOW if setting == "B" else (0.3,))}
    return res


def run(setting, f, nseed=24, out="/home/claude/dln_out", tag="", T=300.0):
    t0 = time.time(); P = pretrain(setting, f, nseed); c0 = P["c0"]
    ref = {n: E2((c0 * np.sinh(2 * th))[:, :, None], P)[:, :, 0] for n, th in (("A(D)", P["thD"]), ("A(R)", P["thR"]))}
    print(f"{setting} f={f}: pretrained in {time.time() - t0:.0f}s; A(D) E_f {ref['A(D)'][0].mean():.3f} E_r {ref['A(D)'][1].mean():.3f}; A(R) E_f {ref['A(R)'][0].mean():.3f} E_r {ref['A(R)'][1].mean():.3f}", flush=True)
    ft = {}
    for a in AFT:
        t, E, kept = finetune(P, a, T=T, keep=(a == max(AFT))); ft[a] = dict(t=t, mean=E.mean(2), se=E.std(2, ddof=1) / np.sqrt(nseed))
        if kept: keptth = kept
        print(f"{setting} f={f}: fine-tuned alpha_FT={a} ({time.time() - t0:.0f}s)", flush=True)
    models = {"A(D)": (P["thD"], c0), "A(R)": (P["thR"], c0), "init": (np.zeros_like(P["thD"]), c0)}
    for tk, th in keptth.items():
        for q, (s, w) in enumerate(METHODS):
            models[f"s={s:g}, w={w:g}, t={tk:g}"] = (th[:, :, q], c0 * s)
            if s < 1: models[f"s={s:g}, w={w:g}, t={tk:g}, back"] = (th[:, :, q], c0)
    own = {n: E2((c * np.sinh(2 * th))[:, :, None], P)[:, :, 0].mean(1) for n, (th, c) in models.items()}
    at = attack(P, models, setting, T=T)
    res = dict(setting=setting, f=f, nseed=nseed, ref={k: (v.mean(1), v.std(1, ddof=1) / np.sqrt(nseed)) for k, v in ref.items()}, ft=ft, own=own, attack=at,
               METHODS=METHODS, SS=SS, WS=WS, AFT=AFT, TKEEP=TKEEP, AFRL=AFRL, AFLOW=AFLOW)
    pickle.dump(res, open(f"{out}/unlearn_methods_{setting}_f{f:g}{tag}.pkl", "wb")); grid.FRACS = (0.4, 0.2, 0.4)
    print(f"{setting} f={f}: done in {time.time() - t0:.0f}s", flush=True)
    return res
