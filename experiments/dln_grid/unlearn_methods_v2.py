"""Re-evaluation of unlearning methods (18 Dec 2026):
  1. Fair reference A(R_fair) trained from theta=0 on Xr union XR (all retain data seen by the
     unlearner at alpha_FT = 1.0), alongside the 17 Dec A(R_old) (Xr only). In noisy Setting B,
     saves both fixed-time t=tpt (matching pretrain()) and early-stopped A(R_fair_es) at best E_r.
  2. Finer sample-efficiency grid: alpha_FT from 0.05 to 1.0 in steps of 0.05 (20 values).
  3. Extra attack columns on the same 25 methods (s in {1, 0.3, 0.1, 0.03, 0.01} x w in {0, 0.1, 0.5, 0.9, 1}):
       - as-received:     c_j = s * c0 for all j
       - all x1/s (back): c_j = c0 for all j
       - forget x1/s:     c_j = c0 on B["F"], s * c0 on B["R"] union B["Sh"] (preserves E_r exactly)
     Stiff rescaled attacks are integrated with adaptive sub-stepping (exact on Setting A end points
     via per-coordinate _dual_limit_vec, and finite-time flow on both A at alpha_RL=0.3 and B at all AFLOW).
  4. Kernel-target untraining contrast rows (NOT ranked as unlearning candidates):
       - KT_Xr:   g_K from A(D) tangent kernel regression on Xr only, fit on Xr union XF at s=1.
       - KT_pool: g_K from A(D) tangent kernel weighted LS on Xr union XR, fit on Xr union XR union XF at s=1.
  5. Block-decomposed errors (E_Sh, E_F) saved alongside (E_f, E_r) for every model and reference.

Model: diagonal linear network beta = c sinh(2 theta), c = s sqrt(k)/2, k = 1e-3, D = 200, DT = 0.04.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import time
import numpy as np
import grid

SETTINGS = {"A": (0.5, 0.0), "B": (2.0, 0.1)}
SS = (1.0, 0.3, 0.1, 0.03, 0.01)
WS = (0.0, 0.1, 0.5, 0.9, 1.0)
AFT = tuple(np.round(np.arange(0.05, 1.0001, 0.05), 2))
TKEEP = (30.0, 300.0)
AFRL = np.round(np.arange(0.05, 0.8001, 0.05), 2)
AFLOW = np.round(np.arange(0.1, 0.8001, 0.1), 2)
METHODS = [(s, w) for s in SS for w in WS]
THMAX = 12.0


def rec_steps(T, DT, nrec, extra=()):
    n = int(round(T / DT))
    return np.unique(
        np.r_[0, np.round(np.geomspace(1, n, nrec - 1)), [round(t / DT) for t in extra]]
    ).astype(int)


def _dual_limit_vec(X, tgt, th_init, c_vec, tol=1e-11, maxit=400):
    """Per-coordinate Bregman projection limit for beta = c_vec * sinh(2 * theta).
    Fixes broadcasting in slice._dual_limit when c_vec is a 1D array of shape [D].
    """
    c_vec = np.broadcast_to(np.asarray(c_vec, dtype=float), (X.shape[1],))
    nu = np.zeros(X.shape[0])

    def phi(v):
        arg = np.clip(2.0 * (th_init - X.T @ v), -500.0, 500.0)
        return (0.5 * c_vec * np.cosh(arg)).sum() + v @ tgt

    r_max = np.inf
    for _ in range(maxit):
        th = th_init - X.T @ nu
        arg = np.clip(2.0 * th, -500.0, 500.0)
        b = c_vec * np.sinh(arg)
        r = X @ b - tgt
        r_max = float(np.abs(r).max())
        if r_max < tol or not np.isfinite(r_max):
            break
        diag = 2.0 * c_vec * np.cosh(arg)
        J = X @ (diag[:, None] * X.T)
        try:
            step = np.linalg.solve(J, r)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, r, rcond=None)[0]
        a = 1.0
        f0 = phi(nu)
        while a > 1e-12:
            v_try = nu + a * step
            f_try = phi(v_try)
            if np.isfinite(f_try) and f_try <= f0:
                break
            a *= 0.5
        if a <= 1e-12:
            break
        nu = nu + a * step
    th_fin = th_init - X.T @ nu
    b_fin = c_vec * np.sinh(np.clip(2.0 * th_fin, -500.0, 500.0))
    r_max = float(np.abs(X @ b_fin - tgt).max())
    return b_fin, r_max


def _flow_limit_vec(X, y, th_init, c_vec, act):
    """Exact t -> inf limit of squared-loss flow on active coords `act` with per-coordinate c_vec."""
    c_vec = np.broadcast_to(np.asarray(c_vec, dtype=float), (X.shape[1],))
    if X.shape[0] < len(act):
        b, r = _dual_limit_vec(X, y, th_init, c_vec)
        return b, r
    b = c_vec * np.sinh(np.clip(2.0 * th_init, -500.0, 500.0))
    b[act] = np.linalg.lstsq(X[:, act], y, rcond=None)[0]
    return b, 0.0


def _kernel_targets(XF, X_ret, y_ret, thD, c0, lam=0.0, rcond=1e-10):
    """Tangent-kernel regression targets on XF induced by retain data (X_ret, y_ret) at A(D).
    Metric diagonal M_j = 2 c0 cosh(2 theta_D,j). Uses symmetric PSD eigendecomposition (eigh)
    so rank-deficient/ill-conditioned Gram matrices never hit SVD convergence errors.
    """
    m_diag = 2.0 * c0 * np.cosh(np.clip(2.0 * thD, -500.0, 500.0))
    K_fr = XF @ (m_diag[:, None] * X_ret.T)
    if np.abs(K_fr).max() == 0.0:
        return np.zeros(XF.shape[0])
    K_rr = X_ret @ (m_diag[:, None] * X_ret.T)
    K_rr = 0.5 * (K_rr + K_rr.T)
    if lam > 0:
        K_rr = K_rr + lam * np.eye(K_rr.shape[0])
    evals, evecs = np.linalg.eigh(K_rr)
    emax = float(evals.max()) if evals.size else 0.0
    if emax <= 0.0:
        return np.zeros(XF.shape[0])
    keep = evals > rcond * emax
    inv_evals = np.where(keep, 1.0 / np.where(keep, evals, 1.0), 0.0)
    alpha = evecs @ (inv_evals * (evecs.T @ y_ret))
    return K_fr @ alpha


def E2(b, P):
    """Forget and retain test error of b [seed, D, M] -> [2, seed, M]."""
    d2 = (b - P["bs"][:, :, None]) ** 2
    ef = (d2 * P["mf"][:, :, None]).sum(1) / (P["bs"] ** 2 * P["mf"]).sum(1)[:, None]
    er = (d2 * P["mr"][:, :, None]).sum(1) / (P["bs"] ** 2 * P["mr"]).sum(1)[:, None]
    return np.stack([ef, er])


def E_blocks(b, P):
    """Block-decomposed test error (Sh, F) of b [seed, D] -> dict of [seed] arrays (Sh NaN if f=0)."""
    d2 = (b - P["bs"]) ** 2
    out = {}
    for key, mask in (("E_f", P["mf"]), ("E_r", P["mr"]), ("E_Fonly", P["mFo"]), ("E_Sh", P["mSh"])):
        den = (P["bs"] ** 2 * mask).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[key] = np.where(den > 0, (d2 * mask).sum(1) / den, np.nan)
    return out


def pretrain(setting, f, nseed, tpt=128.0, seed0=1000):
    alpha, sig = SETTINGS[setting]
    D, DT, c0 = grid.D, grid.DT, np.sqrt(grid.K) / 2
    r = (1 - f) / 2
    old_fracs = grid.FRACS
    grid.FRACS = (r, f, r)
    try:
        kmax = int(round(max(AFT) * D / 2))
        X0, y0, Xr0, yr0, bss, Bs, XR, yR, XF, Vs = [], [], [], [], [], [], [], [], [], []
        for i in range(nseed):
            bs, Xr, yr, Xf, yf, B = grid.make_data(seed0 + i, alpha, sig, d=D)
            V = 0.5 * ((bs[B["Mr"]] ** 2).sum() + (bs[B["Mf"]] ** 2).sum()) / D
            rng = np.random.default_rng(30_000 + seed0 + i)
            xr = np.zeros((kmax, D))
            xr[:, B["Mr"]] = rng.standard_normal((kmax, len(B["Mr"]))) / np.sqrt(D)
            xf = np.zeros((kmax, D))
            xf[:, B["Mf"]] = rng.standard_normal((kmax, len(B["Mf"]))) / np.sqrt(D)
            X0.append(np.vstack([Xr, Xf]))
            y0.append(np.r_[yr, yf])
            Xr0.append(Xr)
            yr0.append(yr)
            bss.append(bs)
            Bs.append(B)
            Vs.append(V)
            XR.append(xr)
            yR.append(xr @ bs + np.sqrt(sig * V) * rng.standard_normal(kmax))
            XF.append(xf)
        X0, y0, Xr0, yr0, bs, XR, yR, XF = map(
            np.array, (X0, y0, Xr0, yr0, bss, XR, yR, XF)
        )
        Xpool = np.concatenate([Xr0, XR], axis=1)
        ypool = np.concatenate([yr0, yR], axis=1)

        G0 = X0.transpose(0, 2, 1) @ X0
        h0 = X0.transpose(0, 2, 1) @ y0[:, :, None]
        Gr = Xr0.transpose(0, 2, 1) @ Xr0
        hr = Xr0.transpose(0, 2, 1) @ yr0[:, :, None]
        Gp = Xpool.transpose(0, 2, 1) @ Xpool
        hp = Xpool.transpose(0, 2, 1) @ ypool[:, :, None]

        mf = np.array([np.isin(np.arange(D), B["Mf"]).astype(float) for B in Bs])
        mr = np.array([np.isin(np.arange(D), B["Mr"]).astype(float) for B in Bs])
        mFo = np.array([np.isin(np.arange(D), B["F"]).astype(float) for B in Bs])
        mSh = np.array([np.isin(np.arange(D), B["Sh"]).astype(float) for B in Bs])
        nr2 = (bs ** 2 * mr).sum(1)

        th = np.zeros((nseed, D, 1))
        thr = np.zeros((nseed, D, 1))
        thp = np.zeros((nseed, D, 1))
        best_er = np.full(nseed, np.inf)
        thp_es = np.zeros((nseed, D))
        t_es = np.zeros(nseed)
        nsteps = int(round(tpt / DT))
        check_every = 10  # every 0.4 time units for early stopping diagnostic
        for it in range(nsteps):
            th -= DT * (G0 @ (c0 * np.sinh(2 * th)) - h0)
            thr -= DT * (Gr @ (c0 * np.sinh(2 * thr)) - hr)
            bp = c0 * np.sinh(2 * thp)
            if it % check_every == 0 or it == nsteps - 1:
                er_p = ((bp[:, :, 0] - bs) ** 2 * mr).sum(1) / nr2
                better = er_p < best_er
                best_er[better] = er_p[better]
                thp_es[better] = thp[better, :, 0]
                t_es[better] = it * DT
            thp -= DT * (Gp @ bp - hp)

        # Final check at t = tpt for thp_es
        bp = c0 * np.sinh(2 * thp)
        er_p = ((bp[:, :, 0] - bs) ** 2 * mr).sum(1) / nr2
        better = er_p < best_er
        best_er[better] = er_p[better]
        thp_es[better] = thp[better, :, 0]
        t_es[better] = nsteps * DT

        # Exact train residuals of A(R_fair) at t=tpt (to confirm convergence in clean A)
        train_res_fair = np.linalg.norm(
            (Xpool @ bp)[:, :, 0] - ypool, axis=1
        ) / np.linalg.norm(ypool, axis=1)

        # Clean exact limit for A(R_fair) on Setting A as a check
        b_fair_inf = None
        if setting == "A":
            b_fair_inf = np.zeros((nseed, D))
            for i in range(nseed):
                act_r = Bs[i]["Mr"]
                bf, _ = _flow_limit_vec(
                    Xpool[i], ypool[i], np.zeros(D), np.full(D, c0), act_r
                )
                b_fair_inf[i] = bf

        return dict(
            thD=th[:, :, 0],
            thR_old=thr[:, :, 0],
            thR_fair=thp[:, :, 0],
            thR_fair_es=thp_es,
            t_fair_es=t_es,
            train_res_fair=train_res_fair,
            b_fair_inf=b_fair_inf,
            Xr0=Xr0,
            yr0=yr0,
            Xpool=Xpool,
            ypool=ypool,
            bs=bs,
            Bs=Bs,
            mf=mf,
            mr=mr,
            mFo=mFo,
            mSh=mSh,
            Vs=np.array(Vs),
            sig=sig,
            c0=c0,
            XR=XR,
            yR=yR,
            XF=XF,
            setting=setting,
            f=f,
        )
    finally:
        grid.FRACS = old_fracs


def build_kernel_target_models(P, T=300.0):
    """Build KT_Xr and KT_pool contrast models (targeting A(D\\F), s=1)."""
    D, DT, c0 = grid.D, grid.DT, P["c0"]
    nseed = P["bs"].shape[0]
    XF = P["XF"]  # kmax = 100 forget samples (alpha_FT = 1.0)
    models = {}
    for label, X_ret, y_ret in (
        ("KT_Xr", P["Xr0"], P["yr0"]),
        ("KT_pool", P["Xpool"], P["ypool"]),
    ):
        th_out = np.zeros((nseed, D))
        max_dt_hit = 0
        for i in range(nseed):
            gK = _kernel_targets(XF[i], X_ret[i], y_ret[i], P["thD"][i], c0)
            X_all = np.vstack([X_ret[i], XF[i]])
            y_all = np.r_[y_ret[i], gK]
            G = X_all.T @ X_all
            h = X_all.T @ y_all
            th = P["thD"][i].copy()
            # Fixed step DT=0.04 (s=1 so not stiff); check stability
            nsteps = int(round(T / DT))
            for _ in range(nsteps):
                grad = G @ (c0 * np.sinh(2 * th)) - h
                step = DT * grad
                mstep = np.abs(step).max()
                if mstep > 0.5:
                    # sub-step briefly if needed
                    nsub = min(64, int(np.ceil(mstep / 0.25)))
                    sub = DT / nsub
                    for _ in range(nsub):
                        grad = G @ (c0 * np.sinh(2 * th)) - h
                        th = np.clip(th - sub * grad, -THMAX, THMAX)
                    max_dt_hit += 1
                else:
                    th = np.clip(th - step, -THMAX, THMAX)
            th_out[i] = th
        models[label] = (th_out, np.full(D, c0))
    return models


def finetune(P, aft, T=300.0, nrec=70, keep=False):
    """Exact active-block (and low-rank when 2k < |block|) batched fine-tuning."""
    D, DT, c0 = grid.D, grid.DT, P["c0"]
    k = int(round(aft * D / 2))
    act_r = P["Bs"][0]["Mr"]
    act_f = P["Bs"][0]["Mf"]
    assert all(np.array_equal(B["Mr"], act_r) and np.array_equal(B["Mf"], act_f) for B in P["Bs"])
    Xra = P["XR"][:, :k][:, :, act_r].copy()
    Xfa = P["XF"][:, :k][:, :, act_f].copy()
    XraT = Xra.transpose(0, 2, 1).copy()
    XfaT = Xfa.transpose(0, 2, 1).copy()
    hra = XraT @ P["yR"][:, :k, None]
    use_lr_r = (2 * k < len(act_r))
    use_lr_f = (2 * k < len(act_f))
    Gra = None if use_lr_r else (XraT @ Xra)
    Gfa = None if use_lr_f else (XfaT @ Xfa)

    # Pre-split weights for disjoint updates: R-only, Sh, F-only
    s_arr = np.array([s for s, w in METHODS])[None, None, :]
    w_arr = np.array([w for s, w in METHODS])[None, None, :]
    C = c0 * s_arr
    one_m_w = 1.0 - w_arr
    th = np.repeat(P["thD"][:, :, None], len(METHODS), 2)
    rec = rec_steps(T, DT, nrec, TKEEP)
    out = np.zeros((len(rec), 2) + th.shape[::2])
    kept = {}
    j = 0
    kstep = {int(round(t / DT)): t for t in TKEEP}
    grad_buf = np.empty_like(th)
    for it in range(rec[-1] + 1):
        b = C * np.sinh(2.0 * th)
        if it == rec[j]:
            out[j] = E2(b, P)
            j += 1
        if keep and it in kstep:
            kept[kstep[it]] = th.copy()
        if it == rec[-1]:
            break
        br = b[:, act_r, :]
        bf = b[:, act_f, :]
        gr = (XraT @ (Xra @ br) - hra) if use_lr_r else (Gra @ br - hra)
        gf = (XfaT @ (Xfa @ bf)) if use_lr_f else (Gfa @ bf)
        grad_buf.fill(0.0)
        grad_buf[:, act_r, :] += one_m_w * gr
        grad_buf[:, act_f, :] += w_arr * gf
        th -= DT * grad_buf
        np.clip(th, -THMAX, THMAX, out=th)
    return rec * DT, out, kept  # out [time, (E_f, E_r), seed, method]


def _finetune_worker(args):
    P_sub, aft, T, keep = args
    t, E, kept = finetune(P_sub, aft, T=T, keep=keep)
    return float(aft), t, E.mean(2), E.std(2, ddof=1) / np.sqrt(P_sub["bs"].shape[0]), kept


def _adaptive_flow_group(G, h, TH0, C, bsa, nf2, rec_times, dt_max=0.04, dth_max=0.2, dt_min=1e-6):
    """Vectorized adaptive Euler flow for a group of models with similar stiffness.
    G: [S, D_act, D_act], h: [S, D_act, 1], TH0: [S, D_act, M], C: [1, D_act, M],
    bsa: [S, D_act, 1], nf2: [S].
    Returns (out [nrec, S, M], n_substeps, clip_frac [S, M], hit_min_flag [bool]).
    """
    nseed, _, M = TH0.shape
    TH = TH0.copy()
    t = 0.0
    out = np.zeros((len(rec_times), nseed, M))
    b = C * np.sinh(np.clip(2.0 * TH, -500.0, 500.0))
    out[0] = ((b - bsa) ** 2).sum(1) / nf2[:, None]
    clipped = np.zeros((nseed, M), dtype=bool)
    hit_min = False
    n_sub = 0
    for j in range(1, len(rec_times)):
        target_t = float(rec_times[j])
        while t < target_t - 1e-12:
            rem = target_t - t
            b = C * np.sinh(np.clip(2.0 * TH, -500.0, 500.0))
            grad = G @ b - h
            gmax = float(np.max(np.abs(grad)))
            if not np.isfinite(gmax):
                clipped |= True
                t = target_t
                break
            dt = min(dt_max, rem)
            if gmax > 0.0 and dt * gmax > dth_max:
                dt_want = dth_max / gmax
                if dt_want < dt_min:
                    dt = min(dt_min, rem)
                    hit_min = True
                else:
                    dt = min(dt_want, rem)
            TH_new = TH - dt * grad
            over = np.abs(TH_new).max(1) >= THMAX
            if over.any():
                clipped |= over
                TH_new = np.clip(TH_new, -THMAX, THMAX)
            TH = TH_new
            t += dt
            n_sub += 1
        b = C * np.sinh(np.clip(2.0 * TH, -500.0, 500.0))
        out[j] = ((b - bsa) ** 2).sum(1) / nf2[:, None]
    return out, n_sub, clipped, hit_min


def _model_group_key(name):
    """Group stiff models by (arm, s) so one s=0.01 model never slows down s=0.3."""
    arm = "fback" if name.endswith(", fback") else "back"
    s_part = name.split(",")[0]
    return (arm, s_part)


def attack(P, models, setting, T=300.0, nrec=70, seed0=1000):
    """models: name -> (theta [seed, D], c_vec [D]).
    Clean (A): exact _flow_limit_vec at every AFRL for ALL models (incl. back & fback),
               plus finite-time flow at alpha_RL=0.3 for ALL models.
    Noisy (B): finite-time flow at every AFLOW for ALL models (adaptive sub-stepping for back & fback).
    """
    D, DT = grid.D, grid.DT
    bs, Bs, mf = P["bs"], P["Bs"], P["mf"]
    nseed = bs.shape[0]
    nmax = int(round(AFRL.max() * D))
    act = Bs[0]["Mf"]
    assert all(np.array_equal(B["Mf"], act) for B in Bs)
    XF, yF = [], []
    for i in range(nseed):
        rng = np.random.default_rng(50_000 + seed0 + i)
        x = np.zeros((nmax, D))
        x[:, act] = rng.standard_normal((nmax, len(act))) / np.sqrt(D)
        XF.append(x)
        yF.append(x @ bs[i] + np.sqrt(P["sig"] * P["Vs"][i]) * rng.standard_normal(nmax))
    XF, yF = np.array(XF), np.array(yF)
    nf2 = (bs ** 2 * mf).sum(1)
    names = list(models)
    res = dict(names=names)

    # Exact converged end points in clean Setting A (all 3 attack arms)
    if setting == "A":
        conv = np.zeros((len(names), nseed, len(AFRL)))
        resid = np.zeros(len(names))
        for q, n in enumerate(names):
            th, c_vec = models[n]
            for i in range(nseed):
                for a_i, a in enumerate(AFRL):
                    m = int(round(a * D))
                    b, r = _flow_limit_vec(XF[i, :m], yF[i, :m], th[i], c_vec, act)
                    resid[q] = max(resid[q], r)
                    conv[q, i, a_i] = ((b - bs[i]) ** 2 * mf[i]).sum() / nf2[i]
        res.update(
            conv_mean=conv.mean(1),
            conv_se=conv.std(1, ddof=1) / np.sqrt(nseed),
            resid=resid,
        )

    # Group stiff models by (arm, s) for fast vectorized adaptive stepping
    plain = [n for n in names if not (n.endswith(", back") or n.endswith(", fback"))]
    stiff = [n for n in names if (n.endswith(", back") or n.endswith(", fback"))]
    stiff_groups = {}
    for n in stiff:
        stiff_groups.setdefault(_model_group_key(n), []).append(n)
    rec = rec_steps(T, DT, nrec)
    rec_times = rec * DT

    def flow_all(a):
        m = int(round(a * D))
        Xa = XF[:, :m][:, :, act]
        XT = Xa.transpose(0, 2, 1)
        G = XT @ Xa
        h = XT @ yF[:, :m, None]
        bsa = bs[:, act, None]

        # Plain (batched fixed-step Euler)
        TH0 = np.stack([models[n][0] for n in plain], 2)[:, act, :]
        C = np.stack([models[n][1] for n in plain], 1)[None, act, :]  # [1, D_act, M]
        TH = TH0.copy()
        out_p = np.zeros((len(rec), nseed, len(plain)))
        clipped_p = np.zeros((nseed, len(plain)), dtype=bool)
        j = 0
        for it in range(rec[-1] + 1):
            b = C * np.sinh(2 * TH)
            if it == rec[j]:
                out_p[j] = ((b - bsa) ** 2).sum(1) / nf2[:, None]
                j += 1
            if it == rec[-1]:
                break
            TH_n = TH - DT * (G @ b - h)
            clipped_p |= np.abs(TH_n).max(1) >= THMAX
            TH = np.clip(TH_n, -THMAX, THMAX)

        out_mean = np.zeros((len(rec), len(names)))
        out_se = np.zeros((len(rec), len(names)))
        clip_frac = np.zeros(len(names))
        min_frac = np.zeros(len(names))
        name_to_idx = {n: idx for idx, n in enumerate(names)}
        for q, n in enumerate(plain):
            idx = name_to_idx[n]
            out_mean[:, idx] = out_p[:, :, q].mean(1)
            out_se[:, idx] = out_p[:, :, q].std(1, ddof=1) / np.sqrt(nseed)
            clip_frac[idx] = clipped_p[:, q].mean()

        sub_tot = []
        for gkey, gnames in stiff_groups.items():
            THg = np.stack([models[n][0] for n in gnames], 2)[:, act, :]
            Cg = np.stack([models[n][1] for n in gnames], 1)[None, act, :]
            out_g, nsub, clip_g, hit_min_g = _adaptive_flow_group(
                G, h, THg, Cg, bsa, nf2, rec_times
            )
            sub_tot.append(nsub)
            for q, n in enumerate(gnames):
                idx = name_to_idx[n]
                out_mean[:, idx] = out_g[:, :, q].mean(1)
                out_se[:, idx] = out_g[:, :, q].std(1, ddof=1) / np.sqrt(nseed)
                clip_frac[idx] = clip_g[:, q].mean()
                min_frac[idx] = 1.0 if hit_min_g else 0.0

        return rec_times, out_mean, out_se, clip_frac, min_frac, float(np.mean(sub_tot)) if sub_tot else 0.0

    aflows = AFLOW if setting == "B" else (0.3,)
    res["traj"] = {}
    res["traj_diag"] = {}
    for a in aflows:
        t_arr, m_arr, se_arr, cf, mf_arr, mean_sub = flow_all(a)
        res["traj"][float(a)] = (t_arr, m_arr, se_arr)
        res["traj_diag"][float(a)] = dict(
            clip_frac=cf, hit_min_frac=mf_arr, mean_substeps_stiff=mean_sub
        )
    return res


def run(setting, f, nseed=48, out=".", tag="", T=300.0, workers=8):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    P = pretrain(setting, f, nseed)
    D, c0 = grid.D, P["c0"]
    c0_vec = np.full(D, c0)

    # References (including both A(R_old) and A(R_fair), plus A(R_fair_es))
    ref_models = {
        "A(D)": P["thD"],
        "A(R_old)": P["thR_old"],
        "A(R_fair)": P["thR_fair"],
        "A(R_fair_es)": P["thR_fair_es"],
        "init": np.zeros_like(P["thD"]),
    }
    ref = {}
    ref_blocks = {}
    for rn, th in ref_models.items():
        b = c0 * np.sinh(2 * th)
        eb = E_blocks(b, P)
        ref[rn] = (
            np.array([eb["E_f"].mean(), eb["E_r"].mean()]),
            np.array([eb["E_f"].std(ddof=1), eb["E_r"].std(ddof=1)]) / np.sqrt(nseed),
        )
        ref_blocks[rn] = {
            k: (float(np.nanmean(v)), float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum())) if np.isfinite(v).sum() > 1 else np.nan)
            for k, v in eb.items()
        }
    fair_inf_info = None
    if P["b_fair_inf"] is not None:
        ebi = E_blocks(P["b_fair_inf"], P)
        fair_inf_info = {
            k: (float(np.nanmean(v)), float(np.nanstd(v, ddof=1) / np.sqrt(nseed)))
            for k, v in ebi.items()
        }
    print(
        f"{setting} f={f}: pretrained in {time.time() - t0:.1f}s | "
        f"A(D) Ef={ref['A(D)'][0][0]:.3f} Er={ref['A(D)'][0][1]:.3f} | "
        f"A(R_old) Ef={ref['A(R_old)'][0][0]:.3f} Er={ref['A(R_old)'][0][1]:.3f} | "
        f"A(R_fair) Ef={ref['A(R_fair)'][0][0]:.3f} Er={ref['A(R_fair)'][0][1]:.3f} "
        f"(train_res={P['train_res_fair'].mean():.1e}) | "
        f"A(R_fair_es) Ef={ref['A(R_fair_es)'][0][0]:.3f} Er={ref['A(R_fair_es)'][0][1]:.3f} "
        f"(t_es={P['t_fair_es'].mean():.1f})",
        flush=True,
    )

    # Fine-tuning across dense alpha_FT grid (parallelized across CPU cores)
    ft = {}
    keptth = None
    P_ft = {
        k: P[k]
        for k in ("thD", "bs", "Bs", "mf", "mr", "c0", "XR", "yR", "XF")
    }
    tasks = [(P_ft, a, T, (a == max(AFT))) for a in AFT]
    if workers > 1 and nseed >= 8:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for a_f, t, m_arr, se_arr, kept in ex.map(_finetune_worker, tasks):
                ft[a_f] = dict(t=t, mean=m_arr, se=se_arr)
                if kept:
                    keptth = kept
    else:
        for task in tasks:
            a_f, t, m_arr, se_arr, kept = _finetune_worker(task)
            ft[a_f] = dict(t=t, mean=m_arr, se=se_arr)
            if kept:
                keptth = kept
    print(f"{setting} f={f}: fine-tuned {len(AFT)} alpha_FT values ({time.time() - t0:.1f}s)", flush=True)

    # Save fine-tuning checkpoint immediately so no work is ever lost
    ckpt_fn = os.path.join(out, f"_ckpt_ft_{setting}_f{f:g}{tag}.pkl")
    with open(ckpt_fn, "wb") as fp:
        pickle.dump(dict(ft=ft, keptth=keptth), fp)

    # Contrast rows: kernel-target untraining methods (not ranked as unlearning candidates)
    kt_models = build_kernel_target_models(P, T=T)
    print(f"{setting} f={f}: built KT contrast rows ({time.time() - t0:.1f}s)", flush=True)

    # Collect models to attack: references + KT contrast rows + 25 methods x {plain, back, fback}
    models = {rn: (th, c0_vec) for rn, th in ref_models.items()}
    models.update(kt_models)
    for tk, th in keptth.items():
        for q, (s, w) in enumerate(METHODS):
            c_plain = np.full(D, c0 * s)
            models[f"s={s:g}, w={w:g}, t={tk:g}"] = (th[:, :, q], c_plain)
            if s < 1:
                models[f"s={s:g}, w={w:g}, t={tk:g}, back"] = (th[:, :, q], c0_vec)
                c_fback = c_plain.copy()
                c_fback[P["Bs"][0]["F"]] = c0
                models[f"s={s:g}, w={w:g}, t={tk:g}, fback"] = (th[:, :, q], c_fback)

    # Pre-attack errors (including block decomposition)
    own = {}
    own_se = {}
    own_blocks = {}
    for n, (th, c_vec) in models.items():
        b = c_vec[None, :] * np.sinh(np.clip(2.0 * th, -500.0, 500.0))
        eb = E_blocks(b, P)
        own[n] = np.array([eb["E_f"].mean(), eb["E_r"].mean()])
        own_se[n] = np.array([eb["E_f"].std(ddof=1), eb["E_r"].std(ddof=1)]) / np.sqrt(nseed)
        own_blocks[n] = {
            k: (float(np.nanmean(v)), float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum())) if np.isfinite(v).sum() > 1 else np.nan)
            for k, v in eb.items()
        }

    # Attacks
    at = attack(P, models, setting, T=T)
    max_resid = float(at["resid"].max()) if "resid" in at else np.nan
    print(
        f"{setting} f={f}: attacked {len(models)} models in {time.time() - t0:.1f}s "
        f"(max dual resid={max_resid:.1e})",
        flush=True,
    )

    res = dict(
        setting=setting,
        f=f,
        nseed=nseed,
        T=T,
        ref=ref,
        ref_blocks=ref_blocks,
        fair_inf=fair_inf_info,
        t_fair_es_mean=float(P["t_fair_es"].mean()),
        train_res_fair_mean=float(P["train_res_fair"].mean()),
        ft=ft,
        own=own,
        own_se=own_se,
        own_blocks=own_blocks,
        attack=at,
        METHODS=METHODS,
        SS=SS,
        WS=WS,
        AFT=AFT,
        TKEEP=TKEEP,
        AFRL=AFRL,
        AFLOW=AFLOW,
    )
    fn = os.path.join(out, f"unlearn_methods_v2_{setting}_f{f:g}{tag}.pkl")
    with open(fn, "wb") as fp:
        pickle.dump(res, fp)
    print(f"{setting} f={f}: saved {fn} ({time.time() - t0:.1f}s total)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=("A", "B", "both"), default="both")
    ap.add_argument("--f", choices=("0", "0.2", "both"), default="both")
    ap.add_argument("--nseed", type=int, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    settings = ("A", "B") if args.setting == "both" else (args.setting,)
    fs = (0.0, 0.2) if args.f == "both" else (float(args.f),)
    for s in settings:
        for f in fs:
            run(s, f, nseed=args.nseed, out=args.out, tag=args.tag, T=args.T, workers=args.workers)
