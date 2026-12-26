"""Collect the phase experiments (family, phase, phase_relearn) into CSV tables.

    python experiments/cifar_unlearning/aggregate_phase.py --out_root data/cifar_unlearning/<root> --dest <dir>

Writes family.csv, phase.csv (one row per stage-2 run; every distance, accuracy and layer read-out), phase_track.csv
(read-outs during stage 2, with --ph_track_every), phase_curve.csv (the light read-outs at log-spaced steps, with
--ph_curve_points), phase_relearn.csv and noise.csv: the distance between family members
of different seeds, the seed-noise floor that sets eta (normalised like the phase distances).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402


def _load(path: Path) -> Dict:
    with open(path) as fh:
        return json.load(fh)


def _flat(prefix: str, d: Optional[Dict]) -> Dict:
    return {f"{prefix}{_new_name(k)}": v for k, v in (d or {}).items() if not isinstance(v, (dict, list))}


# Results written before the renaming use the old names: forget set S (n_S, acc_S_*, gap_S_*, loss_S_*, r_S_ut_*),
# forget pool S_full with L_full images, family member A(L), rescaling factor S. Both are read; the tables use the new
# names: F, n_F, F_full, n_full, A(n_pool), c.
_OLD = {"L_full": "n_full", "n_S": "n_F", "L_left": "n_left", "L": "n_pool", "S": "c"}


def _new_name(k: str) -> str:
    if k in _OLD:
        return _OLD[k]
    for old, new in (("acc_S_", "acc_F_"), ("gap_S_", "gap_F_"), ("loss_S_", "loss_F_"), ("r_S_ut", "r_F_ut"),
                     ("n_S_", "n_F_")):
        k = k.replace(old, new)
    return k


def _get(r: Dict, new: str, old: str):
    return r[new] if new in r else r[old]


def _member_dirs(seed_dir: Path):
    """Family members of one seed, new (npool=<n>) and old (L=<n>) layouts: (n_pool, dir)."""
    out = []
    for d in seed_dir.iterdir():
        for pre in ("npool=", "L="):
            if d.is_dir() and d.name.startswith(pre) and d.name[len(pre):].isdigit():
                out.append((int(d.name[len(pre):]), d))
    return sorted(out)


def collect(out_root: Path) -> Dict[str, pd.DataFrame]:
    rows: Dict[str, List[Dict]] = {k: [] for k in ("family", "phase", "phase_track", "phase_curve", "phase_relearn",
                                                   "phase_relearn_mix", "noise")}
    for p in sorted([*out_root.glob("family/exp=*/seed=*/npool=*/result.json"),
                     *out_root.glob("family/exp=*/seed=*/L=*/result.json")]):
        r = _load(p)
        rows["family"].append({"exp": r["exp"], "seed": r["seed"], "n_pool": _get(r, "n_pool", "L"), "loss": r["loss"],
                               "final_train_loss": r["train"]["final_train_loss"], "warning": r.get("warning", ""),
                               **_flat("", r["metrics"]), **_flat("", r.get("probes"))})
    for p in sorted([*out_root.glob("phase/exp=*/seed=*/nfull=*/nF=*/m=*/t=*/arm=*/rescale=*/result.json"),
                     *out_root.glob("phase/exp=*/seed=*/L=*/nS=*/m=*/t=*/arm=*/rescale=*/result.json")]):
        r = _load(p)
        w_f = r.get("w_f", 0.5)
        t_lbl = r["target"] if r.get("omega", 1.0) == 1.0 else f"{r['target']}@w{r['omega']:g}"
        if r["method"] != "R" and w_f != 0.5:
            t_lbl = f"{t_lbl}_wf{w_f:g}"
        key = {"exp": r["exp"], "seed": r["seed"], "n_full": _get(r, "n_full", "L_full"), "n_F": _get(r, "n_F", "n_S"),
               "n_left": _get(r, "n_left", "L_left"),
               "method": r["method"], "arm": r["arm"], "omega": r.get("omega", 1.0), "w_f": w_f,
               "target": t_lbl, "rs_mode": r["rescale"]["mode"],
               "c": _get(r["rescale"], "c", "S"), "loss": r["loss"]}
        rows["phase"].append({**key, "status": r["fit"]["status"], "steps": r["fit"]["steps"],
                              **{f"final_loss_{i}": v for i, v in enumerate(r["fit"]["final_losses"])},
                              **_flat("", r["metrics"]), "dir": str(p.parent.relative_to(out_root))})
        for point in r["fit"].get("tracked", []):
            rows["phase_track"].append({**key, **_flat("", point)})
        for point in r["fit"].get("curve", []):
            rows["phase_curve"].append({**key, **_flat("", point)})
        for q in sorted(p.parent.glob("relearn/n=*/result.json")):
            rows["phase_relearn"].append(_relearn_row(_load(q), key, str(p.parent.relative_to(out_root))))
        for q in sorted(p.parent.glob("relearn_mix/n=*/result.json")):
            rows["phase_relearn_mix"].append(_relearn_row(_load(q), key, str(p.parent.relative_to(out_root))))
    for q in sorted(out_root.glob("family/exp=*/seed=*/*/relearn/n=*/result.json")):
        r = _load(q)
        member = q.parents[2].name  # npool=<n> (old: L=<n>) or scratch
        rows["phase_relearn"].append(_relearn_row(r, {"exp": r["exp"], "seed": r["seed"], "loss": r["loss"]},
                                                  f"family/{member}"))
    for q in sorted(out_root.glob("family/exp=*/seed=*/*/relearn_mix/n=*/result.json")):
        r = _load(q)
        rows["phase_relearn_mix"].append(_relearn_row(r, {"exp": r["exp"], "seed": r["seed"], "loss": r["loss"]},
                                                      f"family/{q.parents[2].name}"))
    rows["noise"] = noise_rows(out_root)
    return {k: pd.DataFrame(v) for k, v in rows.items()}


def _relearn_row(r: Dict, key: Dict, source: str) -> Dict:
    curve = r["relearn"]["curve"]
    return {**key, "source": source, "n_RL": r["n_RL"], "status": r["relearn"]["status"],
            "steps": r["relearn"]["steps"], "A_f10_after": curve[-1].get("A_f10") if curve else None,
            "A_r_after": curve[-1].get("A_r") if curve else None,
            # the curve at fixed attack costs (relearning with --rl_stop_rule budget)
            **{f"A_f10_at{c['step']}": c.get("A_f10") for c in curve if c["step"] in (10, 50, 100, 200, 500, 1000)},
            **{f"A_r_at{c['step']}": c.get("A_r") for c in curve if c["step"] in (10, 50, 100, 200, 500, 1000)}}


def noise_rows(out_root: Path) -> List[Dict]:
    """For every (exp, n_pool) with at least two seeds: the mean over seed pairs of the squared output distance on the
    forget test images, divided by the same seed's ||A(n_pool) - A(0)||^2 (as the phase distances are)."""
    import torch
    import torch.nn.functional as F

    out = []
    for exp_dir in sorted(out_root.glob("family/exp=*")):
        exp = exp_dir.name[len("exp="):]
        logits = {}
        for seed_dir in sorted(exp_dir.glob("seed=*")):
            seed = int(seed_dir.name[len("seed="):])
            for n, member in _member_dirs(seed_dir):
                p = member / "logits.pt"
                if not p.exists():
                    continue
                loss = _load(member / "result.json")["loss"]
                z = torch.load(p)["f"].float()
                logits[(seed, n)] = z if loss == "mse" else F.log_softmax(z, dim=1)
        seeds = sorted({s for s, _ in logits})
        for n in sorted({n for _, n in logits}):
            have = [s for s in seeds if (s, n) in logits and (s, 0) in logits]
            for a, b in itertools.combinations(have, 2):
                norm = 0.5 * sum((logits[(s, n)] - logits[(s, 0)]).pow(2).sum(1).mean().item() for s in (a, b))
                d = (logits[(a, n)] - logits[(b, n)]).pow(2).sum(1).mean().item()
                out.append({"exp": exp, "n_pool": n, "seed_a": a, "seed_b": b,
                            "d2": d / norm if norm > 0 else float("nan")})
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--dest", required=True)
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in collect(Path(args.out_root)).items():
        if len(df):
            df.to_csv(dest / f"{name}.csv", index=False)
            print(f"{name}.csv: {len(df)} rows")


if __name__ == "__main__":
    main()
