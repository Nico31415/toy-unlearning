"""Large-D replica theory for the block DLN (claude/data_generating_process.tex, multi-block theorem), applied to
(i) pretraining from the rich initialisation and (ii) retain-only fine-tuning on FRESH retain samples from s * A(D).

Model: beta = c sinh(2 theta), mirror potential Q_c with Q_c'(beta) = arcsinh(beta / c) / 2, c = sqrt(k) / 2.
Gradient flow from beta_0 to zero loss ends at  argmin sum_i [Q_c(beta_i) - h_i beta_i]  s.t.  X beta = targets,
h = Q_c'(beta_0).  Rescaling by s gives c -> s c and leaves h = theta_PT unchanged.

Block theorem (replica symmetric). Coordinate groups g (fraction p_g of D); row types a with n_a = alpha_a D rows,
inputs N(0, 1/D) on the groups in M_a, targets X_a b^a + sigma_a xi. A coordinate of group g is the solution of
    beta + th_g Q'(beta) = th_g h + sum_{a seen by g} w_ag (b^a + z_a),   z_a ~ N(0, tau_a^2) independent,
    1/th_g = sum_a alpha_a / V_a,   w_ag = th_g alpha_a / V_a,
    V_a = sum_{g in M_a} p_g th_g E[1 / (1 + th_g Q''(beta_g))],
    tau_a^2 = (sigma_a^2 + sum_{g in M_a} p_g E (beta_g - b^a)^2) / alpha_a.
Stage 2 uses a design independent of stage 1, so each coordinate's (beta*, theta_PT) is a draw from the stage-1
channel (exact for fresh fine-tuning data).
"""
import numpy as np
from scipy.optimize import root

RHO, AMP = 0.2, 0.2 ** -0.5
P = {"R": 0.4, "Sh": 0.2, "F": 0.4}
GQ_N = 32
_x, _w = np.polynomial.hermite_e.hermegauss(GQ_N); _w = _w / _w.sum()       # E over N(0,1)
ATOMS = np.array([0.0, AMP]); PA = np.array([1 - RHO, RHO])                  # channel is odd: |beta*| suffices


def chan(x, th, c, h=0.0, iters=60):
    """Solve beta + th * asinh(beta/c)/2 = th*h + x for beta, in u = asinh(beta/c): c sinh u + th u / 2 = rhs."""
    rhs = x + th * h; a1, a2 = np.arcsinh(rhs / c), 2 * rhs / th              # each term alone would reach rhs
    pos = rhs >= 0
    lo = np.where(pos, 0.0, np.maximum(a1, a2)); hi = np.where(pos, np.minimum(a1, a2), 0.0); u = 0.5 * (lo + hi)
    for _ in range(iters):
        f = c * np.sinh(u) + th * u / 2 - rhs; fp = c * np.cosh(u) + th / 2
        un = u - f / fp; bad = (un < lo) | (un > hi) | ~np.isfinite(un)
        un = np.where(bad, 0.5 * (lo + hi), un)
        fn = c * np.sinh(un) + th * un / 2 - rhs
        lo = np.where(fn < 0, un, lo); hi = np.where(fn >= 0, un, hi); u = un
    beta = c * np.sinh(u); dQ2 = 1 / (2 * np.sqrt(beta ** 2 + c ** 2))       # Q''
    return beta, u / 2, 1 / (1 + th * dQ2)                                     # beta, theta = Q'(beta), d beta / d x


def stage1(alpha_PT, k=1e-3, sigma2=0.0):
    """Pretraining on R (rows on R+Sh) and F_full (rows on Sh+F), alpha_a = alpha_PT/2 each, targets beta* + noise.
    Returns a sampler of the per-group joint law: dict g -> (weights, beta*, beta_PT, theta_PT) on a quadrature grid."""
    c = np.sqrt(k) / 2; aR = aF = alpha_PT / 2; s2 = sigma2 * 0.6                # noise variance in units of the label variance 0.6
    Z = _x
    def grids(lv):                                                               # lv = log V_R, log V_F, log tau_R, log tau_F
        VR, VF, tR, tF = np.exp(lv); out = {}
        for g, types in (("R", ("R",)), ("Sh", ("R", "F")), ("F", ("F",))):
            al = {"R": aR / VR, "F": aF / VF}; th = 1 / sum(al[a] for a in types); w = {a: th * al[a] for a in types}
            if g == "Sh":
                zr, zf = np.meshgrid(Z, Z, indexing="ij"); W2 = np.outer(_w, _w)
                b = ATOMS[:, None, None]; x = w["R"] * (b + tR * zr) + w["F"] * (b + tF * zf); ww = PA[:, None, None] * W2
            else:
                t = tR if g == "R" else tF; b = ATOMS[:, None]; x = b + t * Z[None]; ww = PA[:, None] * _w[None]
            beta, theta, dx = chan(x, th, c)
            out[g] = (ww, np.broadcast_to(b, beta.shape), beta, theta, th, dx)
        return out
    def eqs(lv):
        VR, VF, tR, tF = np.exp(lv); G = grids(lv)
        V = {"R": 0.0, "F": 0.0}; E = {"R": s2, "F": s2}
        for g, types in (("R", ("R",)), ("Sh", ("R", "F")), ("F", ("F",))):
            ww, b, beta, theta, th, dx = G[g]
            for a in types:
                V[a] += P[g] * th * (ww * dx).sum(); E[a] += P[g] * (ww * (beta - b) ** 2).sum()
        return [np.log(V["R"] / VR), np.log(V["F"] / VF), np.log(E["R"] / aR / tR ** 2), np.log(E["F"] / aF / tF ** 2)]
    best = None
    for v0, t0 in ((0.5, 1.0), (0.2, 0.5), (1.0, 2.0), (0.05, 0.2)):
        sol = root(eqs, np.log([v0, v0, t0, t0]), method="hybr", options=dict(xtol=1e-12))
        r = np.abs(eqs(sol.x)).max()
        if best is None or r < best[1]: best = (sol.x, r)
        if r < 1e-9: break
    return grids(best[0]), best[1]


def errors(G, beta_key=2):
    pe = {g: (G[g][0] * (G[g][beta_key] - G[g][1]) ** 2).sum() for g in G}
    pb = {g: (G[g][0] * G[g][1] ** 2).sum() for g in G}
    Ef = (P["Sh"] * pe["Sh"] + P["F"] * pe["F"]) / (P["Sh"] * pb["Sh"] + P["F"] * pb["F"])
    Er = (P["R"] * pe["R"] + P["Sh"] * pe["Sh"]) / (P["R"] * pb["R"] + P["Sh"] * pb["Sh"])
    return Ef, Er


def stage2_retain_fresh(G1, alpha_FT, s, k=1e-3, sigma2=0.0):
    """Retain-only fine-tuning on alpha_FT * D fresh retain rows (on R+Sh), from s * A(D). Requires alpha_FT < 0.6.
    Returns (E_f, E_r, residual)."""
    c = s * np.sqrt(k) / 2; s2 = sigma2 * 0.6
    def grids(lv):
        V, t = np.exp(lv); th = V / alpha_FT; out = {}
        for g in ("R", "Sh"):
            ww, b, beta1, theta1, _, _ = G1[g]
            x = b[..., None] + t * _x; W = ww[..., None] * _w
            beta, _, dx = chan(x, th, c, h=theta1[..., None])
            out[g] = (W, np.broadcast_to(b[..., None], beta.shape), beta, th, dx)
        return out
    def eqs(lv):
        V, t = np.exp(lv); G = grids(lv)
        Vn = sum(P[g] * G[g][3] * (G[g][0] * G[g][4]).sum() for g in G)
        En = s2 + sum(P[g] * (G[g][0] * (G[g][2] - G[g][1]) ** 2).sum() for g in G)
        return [np.log(Vn / V), np.log(En / alpha_FT / t ** 2)]
    best = None
    for v0, t0 in ((0.3, 0.5), (0.05, 0.2), (1.0, 1.0), (0.01, 0.05)):
        sol = root(eqs, np.log([v0, t0]), method="hybr", options=dict(xtol=1e-12)); r = np.abs(eqs(sol.x)).max()
        if best is None or r < best[1]: best = (sol.x, r)
        if r < 1e-9: break
    G = grids(best[0])
    pe = {g: (G[g][0] * (G[g][2] - G[g][1]) ** 2).sum() for g in G}
    pb = {g: (G[g][0] * G[g][1] ** 2).sum() for g in G}
    wwF, bF, betaF = G1["F"][0], G1["F"][1], G1["F"][2]
    eF = (wwF * (s * betaF - bF) ** 2).sum(); bbF = (wwF * bF ** 2).sum()             # forget-only block: untouched, s * beta_PT
    Ef = (P["Sh"] * pe["Sh"] + P["F"] * eF) / (P["Sh"] * pb["Sh"] + P["F"] * bbF)
    Er = (P["R"] * pe["R"] + P["Sh"] * pe["Sh"]) / (P["R"] * pb["R"] + P["Sh"] * pb["Sh"])
    return Ef, Er, best[1]


def stage2_two_types(G1, aR, aF, s, k=1e-3, forget_target="zero"):
    """Fine-tuning from s * A(D) on two FRESH row types, converged (exact fit; any mu_r, mu_f > 0 give the same end point):
    R' (aR * D rows on R+Sh, target beta*) and F (aF * D rows on Sh+F). forget_target 'zero': target vector 0;
    'consistent': beta* on Sh and 0 on F-only (A(R)'s outputs in the large-sample limit). Returns (E_f, E_r, residual).
    In each group the inputs sum_a w_ag (b^a + z_a) are one Gaussian: mean sum_a w_ag b^a, variance sum_a w_ag^2 tau_a^2."""
    c = s * np.sqrt(k) / 2; al = {"R": aR, "F": aF}; seen = {"R": ("R",), "Sh": ("R", "F"), "F": ("F",)}
    def grids(lv):
        VR, VF, tR, tF = np.exp(lv); V = {"R": VR, "F": VF}; tau = {"R": tR, "F": tF}; out = {}
        for g in ("R", "Sh", "F"):
            ww, b, beta1, theta1, _, _ = G1[g]
            th = 1 / sum(al[a] / V[a] for a in seen[g]); w = {a: th * al[a] / V[a] for a in seen[g]}
            bF = b if (forget_target == "consistent" and g == "Sh") else 0.0 * b
            mean = w.get("R", 0.0) * b + w.get("F", 0.0) * bF           # target vectors: beta* for R'; 0 or beta*_Sh for F
            sd = np.sqrt(sum(w[a] ** 2 * tau[a] ** 2 for a in seen[g]))
            x = mean[..., None] + sd * _x; W = ww[..., None] * _w
            beta, _, dx = chan(x, th, c, h=theta1[..., None])
            out[g] = (W, np.broadcast_to(b[..., None], beta.shape), beta, th, dx)
        return out
    def eqs(lv):
        VR, VF, tR, tF = np.exp(lv); G = grids(lv); V = {"R": 0.0, "F": 0.0}; E = {"R": 0.0, "F": 0.0}
        for g in G:
            W, b, beta, th, dx = G[g]
            for a in seen[g]:
                V[a] += P[g] * th * (W * dx).sum()
                tgt = b if (a == "R" or (forget_target == "consistent" and g == "Sh")) else 0.0
                E[a] += P[g] * (W * (beta - tgt) ** 2).sum()
        return [np.log(V["R"] / VR), np.log(V["F"] / VF), np.log(E["R"] / aR / tR ** 2), np.log(E["F"] / aF / tF ** 2)]
    best = None
    for v0, t0 in ((0.3, 0.5), (0.1, 0.3), (0.6, 1.0), (0.03, 0.1)):
        sol = root(eqs, np.log([v0, v0, t0, t0]), method="hybr", options=dict(xtol=1e-12)); r = np.abs(eqs(sol.x)).max()
        if best is None or r < best[1]: best = (sol.x, r)
        if r < 1e-9: break
    G = grids(best[0])
    pe = {g: (G[g][0] * (G[g][2] - G[g][1]) ** 2).sum() for g in G}; pb = {g: (G[g][0] * G[g][1] ** 2).sum() for g in G}
    Ef = (P["Sh"] * pe["Sh"] + P["F"] * pe["F"]) / (P["Sh"] * pb["Sh"] + P["F"] * pb["F"])
    Er = (P["R"] * pe["R"] + P["Sh"] * pe["Sh"]) / (P["R"] * pb["R"] + P["Sh"] * pb["Sh"])
    return Ef, Er, best[1]
