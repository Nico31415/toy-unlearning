#!/usr/bin/env python
"""Size test for the trajectory equations of the two-class setup: is the theory-simulation offset at small k a finite-size effect?
Needs numpy and block_dmft.py (same folder).

  python toy_sizetest.py count | pool --workers W --out DIR | aggregate --out DIR

Setting: alpha_PT = 1.0, pretraining to t = 8, then unlearning (no rescaling, zero target + retain, |S| = half of S_full) to t = 12.
For k in (1e-5, 0.1):  simulation at d = 1000, 2000, 4000, 8000  and theory with M = 500, 1000, 2000, 4000 paths, 16/16/12/8 independent runs each.
If the offset is finite size, simulation and theory should approach each other as d and M grow.
"""
import sys, os, time, argparse
import numpy as np
import block_dmft as bd

PIS, ALPHA, FRAC, S, LOSS, TPT, TUL = (0.4, 0.2, 0.4), 1.0, 0.5, 1.0, "zero+retain", 8.0, 4.0
T1 = int(round(TPT / bd.G)); T = T1 + int(round(TUL / bd.G))
SIZES = {"sim": [(1000, 16), (2000, 16), (4000, 12), (8000, 8)], "theory": [(500, 16), (1000, 16), (2000, 12), (4000, 8)]}
TASKS = [(k, kind, n, r) for k in (1e-5, 0.1) for kind in ("sim", "theory") for n, runs in SIZES[kind] for r in range(runs)]
TASKS.sort(key=lambda t: -t[2] * (3 if t[1] == "theory" else 1))                      # heaviest first

def path(out, t): k, kind, n, r = t; return os.path.join(out, "sizetest", f"k{k:g}_{kind}_{n}_{r}.npy")

def run_task(i, out):
    t = TASKS[i]; fn = path(out, t)
    if os.path.exists(fn): return "skip"
    os.makedirs(os.path.dirname(fn), exist_ok=True); k, kind, n, r = t; t0 = time.time()
    try:
        res = bd.simulate(n, PIS, ALPHA, FRAC, k, S, LOSS, T1, T, 1000 + r) if kind == "sim" else bd.dmft(n, PIS, ALPHA, FRAC, k, S, LOSS, T1, T, 2000 + r)
        np.save(fn + ".tmp.npy", res.astype(np.float32)); os.replace(fn + ".tmp.npy", fn); return f"ok {time.time()-t0:.0f}s"
    except Exception as ex:
        open(fn.replace(".npy", ".failed"), "w").write(repr(ex)); return "FAILED " + repr(ex)

def _w(a): return a[0], run_task(*a)

def aggregate(out):
    pts = [(T1 // 2, "t=4"), (T1 - 1, "t=8 (end of pretraining)"), (T1 + (T - T1) // 4, "t=9"), (T - 1, "t=12")]
    for k in (1e-5, 0.1):
        for mi, name in enumerate(bd.NAMES):
            print(f"\n# k={k:g}  {name}   mean +- s.e. over runs")
            for kind in ("sim", "theory"):
                for n, runs in SIZES[kind]:
                    A = [np.load(path(out, (k, kind, n, r))) for r in range(runs) if os.path.exists(path(out, (k, kind, n, r)))]
                    if not A: continue
                    A = np.array(A)[:, mi]; m = A.mean(0); se = A.std(0, ddof=1) / np.sqrt(len(A))
                    print(f"{kind:6s} {('d' if kind == 'sim' else 'M')}={n:<5d} runs={len(A):2d} | " + " | ".join(f"{lab}: {m[j]:.4f} +- {se[j]:.4f}" for j, lab in pts))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["count", "pool", "aggregate"]); ap.add_argument("--out", default="data/toy_grid"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "count": print(len(TASKS))
    elif a.cmd == "aggregate": aggregate(a.out)
    else:
        from multiprocessing import Pool
        todo = [i for i in range(len(TASKS)) if not os.path.exists(path(a.out, TASKS[i]))]; print(f"{len(todo)} tasks, {a.workers} workers", flush=True); t0 = time.time()
        with Pool(a.workers) as p:
            for n, (i, msg) in enumerate(p.imap_unordered(_w, [(i, a.out) for i in todo], chunksize=1), 1): print(f"[{n}/{len(todo)} {time.time()-t0:.0f}s] {TASKS[i]}: {msg}", flush=True)
        print("all done", flush=True)
