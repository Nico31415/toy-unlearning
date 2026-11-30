"""Two-class setup: trajectory equations (DMFT with feature blocks and sample groups) against direct simulation.

Blocks b in (retain-only, shared, forget-only), fractions pi_b.  Class r lives on M_r = retain-only + shared, class f on M_f = shared + forget-only.
Sample groups a: R (class r), S (class f, used in unlearning), rest = S_full \\ S (class f).  alpha_a = n_a / d.
Stage 1 (steps < T1): squared loss on all groups, labels y, from beta = 0.  At T1: beta -> s beta (theta kept, k -> s^2 k).
Stage 2: loss mu_r/2 sum_R (f - a_r y)^2 + mu_f/2 sum_S (f - a_f y)^2.

Equations (per class c, per block b; everything else as in the one-class case):
  sample of class c :  f_t = zeta_t - sum_{s<t} chi_c(t,s) g_s,   chi_c = sum_{b in M_c} pi_b chi_b,
                       Cov(zeta_t, zeta_s) = sum_{b in M_c} pi_b E_b[beta_t beta_s],  Cov(zeta_t, y) = sum_{b in M_c} pi_b E_b[beta_t beta*]
                       g_t = w_a(t) (f_t - b_a(t) y)   =>   g = A_a zeta + c_a y
  coordinate in b   :  G_t = -eta_t + sum_{s<=t} K_b(t,s) beta_s + c_b(t) beta*,   K_b = sum_{a: b in M_c(a)} alpha_a A_a,  c_b likewise,
                       Cov(eta) = sum_{a: b in M_c(a)} alpha_a E[g_a g_a^T]
References A(R), A(D \\ S) are separate systems driven by the SAME random fields, which gives the joint law needed for the distances.
"""
import sys, json, time
import numpy as np

G, RHO = 0.04, 0.2
LOSSES = {"zero+retain": (1.0, 1.0, 1.0, 0.0), "zero+retain f/4": (1.6, 0.4, 1.0, 0.0), "zero only": (0.0, 1.0, 1.0, 0.0),
          "retain only": (1.0, 0.0, 1.0, 0.0), "negated": (1.0, 1.0, 1.5, -0.5), "grad diff": (1.0, -1.0, 1.0, 1.0)}
NAMES = ["E_r", "E_f", "err_S", "err_rest", "d_unlearn", "d_untrain"]


def layout(D, pis, rng):
    a = int(round(pis[0] * D)); b = a + int(round(pis[1] * D))
    blk = np.zeros(D, int); blk[a:b] = 1; blk[b:] = 2
    bs = np.zeros(D)
    for j in range(3):
        ix = np.where(blk == j)[0]; nz = int(round(RHO * len(ix)))
        if nz: pos = rng.choice(ix, nz, replace=False); bs[pos] = RHO ** -0.5 * rng.choice([-1.0, 1.0], nz)
    return blk, bs, (blk <= 1).astype(float), (blk >= 1).astype(float)


def schedules(alpha, frac, T1, T, loss, kind):
    """Groups (name, alpha, class, weight w[t], target multiple b[t]) for the unlearned model or a reference."""
    on1 = (np.arange(T) < T1).astype(float); on2 = 1 - on1; one = np.ones(T); zero = np.zeros(T)
    aR, aS, aN = alpha / 2, frac * alpha / 2, (1 - frac) * alpha / 2
    if kind == "main":
        mr, mf, ar, af = LOSSES[loss]
        return [("R", aR, "r", on1 + mr * on2, on1 + ar * on2), ("S", aS, "f", on1 + mf * on2, on1 + af * on2), ("rest", aN, "f", on1, one)]
    if kind == "A(R)":
        return [("R", aR, "r", on1, one), ("S", aS, "f", zero, one), ("rest", aN, "f", zero, one)]
    return [("R", aR, "r", on1, one), ("S", aS, "f", zero, one), ("rest", aN, "f", on1, one)]            # A(D \ S)


def simulate(D, pis, alpha, frac, k, s, loss, T1, T, seed):
    rng = np.random.default_rng(seed)
    blk, bs, mr, mf = layout(D, pis, rng)
    n = int(round(alpha * D / 2)); nS = int(round(frac * n))
    Xr = rng.standard_normal((n, D)) / np.sqrt(D) * mr; Xf = rng.standard_normal((n, D)) / np.sqrt(D) * mf
    yr, yf = Xr @ bs, Xf @ bs
    def train(kind):
        gs = schedules(alpha, frac, T1, T, loss, kind)
        th = np.zeros(D); out = np.zeros((4, T)); hist = np.zeros((T, D))
        for t in range(T):
            c = np.sqrt(k) / 2 * (s if (t >= T1 and kind == "main") else 1.0)
            b = c * np.sinh(2 * th); hist[t] = b; e2 = (b - bs) ** 2
            pr, pf = Xr @ b, Xf @ b; rf = (pf - yf) ** 2
            out[:, t] = [(e2 * mr).sum() / (bs ** 2 * mr).sum(), (e2 * mf).sum() / (bs ** 2 * mf).sum(),
                         rf[:nS].mean() / (yf ** 2).mean(), rf[nS:].mean() / (yf ** 2).mean()]
            wS = np.concatenate([np.full(nS, gs[1][3][t]), np.full(n - nS, gs[2][3][t])]); bS = np.concatenate([np.full(nS, gs[1][4][t]), np.full(n - nS, gs[2][4][t])])
            th = th - G * (Xr.T @ (gs[0][3][t] * (pr - gs[0][4][t] * yr)) + Xf.T @ (wS * (pf - bS * yf)))
        return out, hist
    out, hist = train("main"); _, hR = train("A(R)"); _, hD = train("A(D-S)")
    b2 = (bs ** 2).sum()
    return np.vstack([out, ((hist - hR[T1 - 1]) ** 2).sum(1) / b2, ((hist - hD[T1 - 1]) ** 2).sum(1) / b2])


def dmft(M, pis, alpha, frac, k, s, loss, T1, T, seed):
    rng = np.random.default_rng(seed)
    blk, bs, mr, mf = layout(M, pis, rng); mask = {"r": mr, "f": mf}
    Gam = [rng.standard_normal((M, M)) / np.sqrt(M) for _ in range(3)]          # one random field per sample group, shared by all systems
    def solve(kind, Tend):
        gs = schedules(alpha, frac, T1, T, loss, kind); ng = 3
        th = np.zeros(M); Bh = np.zeros((M, Tend)); rho_r = np.zeros((M, Tend, Tend), np.float32); kap = np.zeros((M, Tend))
        A = np.zeros((ng, Tend, Tend)); cc = np.zeros((ng, Tend)); Kb = np.zeros((3, Tend, Tend)); cb = np.zeros((3, Tend))
        Z = np.zeros((ng, M, Tend)); yh = [Gam[a] @ (mask[gs[a][2]] * bs) for a in range(ng)]
        Q = {c: np.zeros((Tend, Tend)) for c in "rf"}; R = {c: np.zeros(Tend) for c in "rf"}; q = {c: np.mean(mask[c] * bs ** 2) for c in "rf"}
        chi = {c: np.zeros((Tend, Tend)) for c in "rf"}
        out = np.zeros((4, Tend))
        for n in range(Tend):
            c0 = np.sqrt(k) / 2 * (s if (n >= T1 and kind == "main") else 1.0)
            beta = c0 * np.sinh(2 * th); Bh[:, n] = beta
            speed = np.sqrt(4 * c0 ** 2 + 4 * beta ** 2)
            if n > 0: rho_r[:, n, :n] = (kap[:, :n] * speed[:, None]).astype(np.float32)
            for c in "rf":
                Q[c][n, :n + 1] = (mask[c] * beta) @ Bh[:, :n + 1] / M; Q[c][:n + 1, n] = Q[c][n, :n + 1]
                R[c][n] = np.mean(mask[c] * beta * bs)
                if n > 0: chi[c][n, :n] = (mask[c][:, None] * rho_r[:, n, :n]).mean(0)
                out[0 if c == "r" else 1, n] = np.mean(mask[c] * (beta - bs) ** 2) / q[c]
            eta = np.zeros(M)
            for a, (name, al, c, w, b) in enumerate(gs):
                Bf = -chi[c][n, :n] @ A[a, :n, :n + 1]; Bf[n] += 1.0
                sf = -chi[c][n, :n] @ cc[a, :n]
                if a > 0:
                    r = sf - 1.0
                    out[1 + a, n] = (Bf @ Q[c][:n + 1, :n + 1] @ Bf + 2 * r * (Bf @ R[c][:n + 1]) + r * r * q[c]) / q[c]
                A[a, n, :n + 1] = w[n] * Bf; cc[a, n] = w[n] * (sf - b[n])
                Z[a][:, n] = Gam[a] @ (mask[c] * beta)
                if w[n] != 0 and al > 0:
                    eta += mask[c] * np.sqrt(al) * (Z[a][:, :n + 1] @ A[a, n, :n + 1] + cc[a, n] * yh[a])
                for j in range(3):
                    if (c == "r" and j <= 1) or (c == "f" and j >= 1):
                        Kb[j, n, :n + 1] += al * A[a, n, :n + 1]; cb[j, n] += al * cc[a, n]
            Kp = Kb[blk, n, :n + 1]                                             # [M, n+1], each path uses its block's kernel
            Gr = -eta + np.einsum('pm,pm->p', Bh[:, :n + 1], Kp) + cb[blk, n] * bs
            if n > 0:
                kap[:, :n] -= G * np.einsum('pl,plm->pm', Kp[:, 1:].astype(np.float32), rho_r[:, 1:n + 1, :n])
            kap[:, n] = G
            th = th - G * Gr
        return out, Bh
    out, Bh = solve("main", T); _, BR = solve("A(R)", T1); _, BD = solve("A(D-S)", T1)
    b2 = (bs ** 2).sum()
    return np.vstack([out, ((Bh - BR[:, -1:]) ** 2).sum(0) / b2, ((Bh - BD[:, -1:]) ** 2).sum(0) / b2])


if __name__ == "__main__":
    k, alpha, frac, s = (float(a) for a in sys.argv[1:5]); loss = sys.argv[5]
    tPT, tUL = float(sys.argv[6]), float(sys.argv[7]); pis = tuple(float(a) for a in sys.argv[8].split(","))
    D, nsim, M, nth = int(sys.argv[9]), int(sys.argv[10]), int(sys.argv[11]), int(sys.argv[12])
    T1 = int(round(tPT / G)); T = T1 + int(round(tUL / G)); t0 = time.time()
    S = np.array([simulate(D, pis, alpha, frac, k, s, loss, T1, T, 100 + i) for i in range(nsim)]); t1 = time.time()
    Th = np.array([dmft(M, pis, alpha, frac, k, s, loss, T1, T, 7 + i) for i in range(nth)])
    sm, ss = S.mean(0), S.std(0, ddof=1) / np.sqrt(nsim); tm, ts = Th.mean(0), Th.std(0, ddof=1) / np.sqrt(nth)
    tag = f"k{k:g}_a{alpha:g}_f{frac:g}_s{s:g}_{loss.replace(' ', '').replace('/', 'o')}_p{sys.argv[8]}"
    json.dump(dict(k=k, alpha=alpha, frac=frac, s=s, loss=loss, tPT=tPT, tUL=tUL, pis=pis, D=D, nsim=nsim, M=M, nth=nth, T1=T1, names=NAMES,
                   t=(G * np.arange(T)).tolist(), sim=sm.tolist(), sim_se=ss.tolist(), th=tm.tolist(), th_se=ts.tolist()), open(f"bd_{tag}.json", "w"))
    print(f"{tag}   sim {t1-t0:.0f}s, theory {time.time()-t1:.0f}s")
    L = T - T1; idx = [T1 // 2, T1 - 1, T1, T1 + L // 8, T1 + L // 4, T1 + L // 2, T - 1]
    print("   time            :", " ".join(f"{G*j:8.2f}" for j in idx))
    z = np.abs(tm - sm) / np.sqrt(ss ** 2 + ts ** 2 + 1e-300)
    for i, name in enumerate(NAMES):
        print(f"  {name:10s} sim   :", " ".join(f"{sm[i,j]:8.4f}" for j in idx))
        print(f"  {'':10s} theory:", " ".join(f"{tm[i,j]:8.4f}" for j in idx), f"| stage 2 max gap {np.abs(tm[i,T1:]-sm[i,T1:]).max():.4f}, within 2 s.e. {np.mean(z[i,T1:]<2)*100:.0f}%")
