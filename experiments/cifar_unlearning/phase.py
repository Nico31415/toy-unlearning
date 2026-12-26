"""Phase experiments of the CIFAR plan (E0-E8): the toy model's untraining / unlearning predictions on CIFAR-10.

Stages (called from run.py):

    family         --exp E --seed N --fam_npool n ...  A(n): every retain image plus the first n forget-pool images of a
                                                     nested order, same init and batches for every n. One sweep gives
                                                     every reference: A(D) = A(n_full), A(D minus F) = A(n_full - n_F),
                                                     A(D minus F_full) = A(R) = A(0).
    phase          --exp E --seed N --ph_nfull n ...   stage 2 from A(n_full) for every n_F, method, target, arm and
                                                     rescaling c; distances to both references and layer read-outs
    phase_relearn  --exp E --seed N --ph_nfull n ...   relearning attacks from every saved U and from the references

Names: F_full = the forget pool (n_full = |F_full| images), F = the forget set given to the method (n_F = |F|),
R = the retain set, A(n) = the network trained on R plus the first n pool images, c = the rescaling factor.

Index conventions. usable = the forget pool minus its last n_attack images (the attack pool). F_full = usable[:n_full]
and F = its LAST n_F images, so D minus F keeps usable[:n_full - n_F], exactly the family member A(n_full - n_F).

Methods (the paper's Section 5):
    F   forget term on the forget set F plus every retain image (a clean retain set)
    FR  forget term on F plus all of D minus F with true labels (retain images and the unflagged forget images)
    R   all of D minus F, no forget term
Forget targets (method F and FR):
    ybar    the class prior: 1/K on every output (mse) or the uniform distribution (ce)
    neg     the workshop paper's signed loss: retain rows (1 + rho) onehot, forget rows -rho onehot (mse only)
    oracle  A(D minus F_full)'s outputs on F (logits for mse, its softmax for ce)
    oracle_ut  A(D minus F)'s outputs on F: the untraining reference's own outputs (equal to oracle when n_F = n_full)
    approx  A(D)'s outputs on F without the forget classes (forget logits 0 for mse; softmax over kept classes for ce)
Keep + forget (--ph_omegas): each forget image also keeps a term on its true label; omega = mu_f / (mu_r + mu_f) mixes
the two targets, (1 - omega) onehot + omega target (stored as target "<name>@w<omega>"; omega = 1 is pure relabelling).
Arms (removal geometry): full (every weight), readout (only `fc`), linear (the linearised network around the start).
Each source of rows (retain, forget) gives one batch per step and the per-source mean losses are added with equal
weight; under gradient flow to interpolation the end point does not depend on these weights, and equal weights keep a
small F from being drowned by 40,000 retain images. With --ul_stop_rule loss (mse) a run stops when every source's loss
is below --ul_retain_loss_threshold; with "none" it runs --ul_max_steps steps.
"""
from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.cifar_unlearning.data import Split, normalize, stratified_order
from experiments.cifar_unlearning.losses import classification_loss, target_loss
from experiments.cifar_unlearning.metrics import accuracy, kept_class_accuracy
from experiments.cifar_unlearning.models import (
    load_state, rescale_, set_train_mode, state_dict_fp16)
from experiments.cifar_unlearning.probes import (
    Forward, LinearForward, ModelForward, ProbeData, balanced_accuracy, fit_probe, linear_function,
    participation_ratio, readout, reference_features)
from experiments.cifar_unlearning import train as train_module
from experiments.cifar_unlearning.train import _index_stream, augment_batch

METHODS = ("F", "FR", "R")
TARGETS = ("ybar", "neg", "oracle", "oracle_ut", "approx")
ARMS = ("full", "readout", "linear")


def fmt(x: float) -> str:
    return f"{x:g}"


# --------------------------------------------------------------------------- indices and data

def usable_pool(split: Split, n_attack: int) -> np.ndarray:
    pool = split.forget_pool_order
    if not 0 < n_attack < len(pool):
        raise SystemExit(f"--ph_n_attack must be in (0, {len(pool)}), got {n_attack}")
    return pool[:-n_attack]


def attack_pool(split: Split, n_attack: int) -> np.ndarray:
    return split.forget_pool_order[-n_attack:]


def family_dir(ctx, exp: str, seed: int, n_pool: int, read: bool = False) -> Path:
    """Where the family member A(n_pool) is written; with read=True, where stage 2 loads it from (--family_root, if given,
    so that a variant of stage 2 in its own output root can share one family)."""
    base = Path(ctx.args.family_root) if (read and getattr(ctx.args, "family_root", None)) else ctx.out
    path = base / "family" / f"exp={exp}" / f"seed={seed}" / f"npool={n_pool}"
    old = path.with_name(f"L={n_pool}")  # family trained before the renaming (e.g. read through --family_root)
    return old if read and not path.exists() and old.exists() else path


def phase_dir(ctx, exp: str, seed: int, n_full: int, n_F: int, method: str, target: str, arm: str,
              rs_mode: str, c: float) -> Path:
    rs = "none" if c == 1.0 else f"{rs_mode}-c{fmt(c)}"
    return (ctx.out / "phase" / f"exp={exp}" / f"seed={seed}" / f"nfull={n_full}" / f"nF={n_F}" / f"m={method}"
            / f"t={target}" / f"arm={arm}" / f"rescale={rs}")


def probe_data(ctx, split: Split) -> ProbeData:
    """Probe fitting: removed images no model ever trains on (the start of P_f) and the first kept-class test images;
    evaluation: all forget-class test images and the next kept-class test images."""
    ph = ctx.cfg["ph"]
    ds = ctx.dataset

    def test(idx):
        index = torch.as_tensor(np.asarray(idx), dtype=torch.int64)
        return normalize(ds.x_test[index], ctx.device), ds.y_test[index].to(ctx.device)

    if split.kind not in ("class", "mix", "rand"):
        raise SystemExit("phase experiments need a class, mix or rand split (pair-A-B, class-K, mix-C-ALPHA, rand-C)")
    probe = stratified_order(split.probe, ds.y_train.numpy(), np.random.default_rng(0))
    n_pf = min(ph.probe_train_forget, len(probe))
    x_pf, l_pf = ctx.train_subset(probe[:n_pf])
    tr = split.test_retain
    n_tr = min(ph.probe_train_retain, len(tr) // 2)
    x_tr_a, l_tr_a = test(tr[:n_tr])
    x_tr_b, _ = test(tr[n_tr:n_tr + ph.probe_eval_retain])
    x_tf, _ = test(split.test_forget)
    dev = ctx.device
    x_train = torch.cat([x_pf, x_tr_a])
    y_train = torch.cat([torch.ones(len(x_pf), device=dev), torch.zeros(len(x_tr_a), device=dev)])
    x_eval = torch.cat([x_tf, x_tr_b])
    y_eval = torch.cat([torch.ones(len(x_tf), device=dev), torch.zeros(len(x_tr_b), device=dev)])
    return ProbeData(x_train, y_train, x_eval, y_eval, x_tf, labels_train=torch.cat([l_pf, l_tr_a]))


# --------------------------------------------------------------------------- stage: family

def stage_family(ctx) -> None:
    from experiments.cifar_unlearning import run as R

    exp, seed = ctx.args.exp, ctx.args.seed
    split = ctx.split(exp, seed)
    usable = usable_pool(split, ctx.cfg["ph"].n_attack)
    for n_pool in sorted(ctx.args.fam_npool or []):
        if not 0 <= n_pool <= len(usable):
            raise SystemExit(f"--fam_npool {n_pool} outside [0, {len(usable)}] (forget pool minus the attack pool)")
        out = family_dir(ctx, exp, seed, n_pool)
        if R._done(out / "result.json", ctx, "family"):
            continue
        R.log(f"=== family {exp} seed {seed} n_pool={n_pool}")
        idx = np.concatenate([split.retain_order, usable[:n_pool]])
        x, y = ctx.train_subset(idx)
        model = ctx.new_model(R.derive_seed("family-init", exp, seed))
        train = R.train_from_scratch(model, x, y, ctx.cfg["pt"], seed=R.derive_seed("family-batches", exp, seed),
                                     loss_kind=ctx.loss, log=R.log)
        ev = ctx.eval_sets(split)
        metrics = R.evaluate(model, ev, split.pair)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        logits = {"f": R.predict_logits(model, ev.x_test_forget).half().cpu(),
                  "r": R.predict_logits(model, ev.x_test_retain).half().cpu()}
        torch.save(logits, out / "logits.pt")
        pd_ = probe_data(ctx, split)
        feats = reference_features(ModelForward(model), pd_, with_probes=False)
        probes = {}
        for k in feats.train:
            probe = fit_probe(feats.train[k], pd_.y_train)
            probes[f"probe_{k}"] = balanced_accuracy(probe.score(feats.eval[k]), pd_.y_eval)
            probes[f"pr_{k}"] = participation_ratio(feats.forget[k])
        record = ctx.base_record(stage="family", exp=exp, seed=seed, n_pool=n_pool, n_retain=len(split.retain_order),
                                 train=train, metrics=metrics, probes=probes)
        if train["converged"]:
            R.write_json(out / "result.json", record)
        else:  # recorded but marked: a member that did not fit its data is not a valid reference
            R.write_json(out / "result.json", {**record, "warning": "final train loss above threshold"})
        R.log(f"wrote {out / 'result.json'}")


# --------------------------------------------------------------------------- references for stage 2

class References:
    """Family members loaded on demand, with their logits and (for A(D) and A(0)) their features."""

    def __init__(self, ctx, exp: str, seed: int, split: Split):
        self.ctx, self.exp, self.seed, self.split = ctx, exp, seed, split
        self._models: Dict[int, nn.Module] = {}
        self._feats: Dict[Tuple[int, bool], object] = {}
        self.pd = probe_data(ctx, split)
        self.ev = ctx.eval_sets(split)

    def path(self, n_pool: int) -> Path:
        return family_dir(self.ctx, self.exp, self.seed, n_pool, read=True) / "model.pt"

    def model(self, n_pool: int) -> nn.Module:
        if n_pool not in self._models:
            p = self.path(n_pool)
            if not p.exists():
                raise SystemExit(f"{p} missing: run the family stage with --fam_npool {n_pool} first")
            self._models[n_pool] = self.ctx.load_model(p)
        return self._models[n_pool]

    def logits(self, n_pool: int) -> Dict[str, torch.Tensor]:
        if ("logits", n_pool) not in self._feats:
            fwd = ModelForward(self.model(n_pool))
            self._feats[("logits", n_pool)] = {"f": fwd(self.ev.x_test_forget)[0], "r": fwd(self.ev.x_test_retain)[0]}
        return self._feats[("logits", n_pool)]

    def amps(self, n_full: int) -> Dict[str, Dict[str, float]]:
        """amp_<layer> of A(n_full) and of A(0), both read by A(n_full)'s frozen probes: the two ends of the scale
        that rho_amp is measured on."""
        key = ("amps", n_full)
        if key not in self._feats:
            ad, a0 = self.features(n_full, True), self.features(0, False)
            self._feats[key] = {name: {k: v for k, v in readout(ModelForward(self.model(n_pool)), self.pd, ad, a0).items()
                                       if k.startswith("amp_")} for name, n_pool in (("ad", n_full), ("a0", 0))}
        return self._feats[key]

    def features(self, n_pool: int, with_probes: bool):
        key = (n_pool, with_probes)
        if key not in self._feats:
            self._feats[key] = reference_features(ModelForward(self.model(n_pool)), self.pd, with_probes)
        return self._feats[key]


def _z(logits: torch.Tensor, loss: str) -> torch.Tensor:
    """Outputs compared by the distances: logits for mse, log-probabilities for ce (logits are shift-invariant)."""
    return logits if loss == "mse" else F.log_softmax(logits, dim=1)


def _msd(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).pow(2).sum(1).mean().item()


# --------------------------------------------------------------------------- targets

def onehot_targets(y: torch.Tensor, k: int, scale: float = 1.0) -> torch.Tensor:
    return scale * F.one_hot(y, k).float()


def forget_targets(kind: str, target: str, logits_oracle: Optional[torch.Tensor], logits_ad: Optional[torch.Tensor],
                   y_F: torch.Tensor, k: int, forget_classes: Sequence[int], rho: float) -> torch.Tensor:
    n = len(y_F)
    if target == "ybar":
        return torch.full((n, k), 1.0 / k, device=y_F.device)
    if target == "neg":
        if kind != "mse":
            raise SystemExit("target neg is the MSE effective target; use the old unlearn_relearn stage for -CE")
        return onehot_targets(y_F, k, -rho)
    if target in ("oracle", "oracle_ut"):  # the caller passes the matching reference's logits
        return logits_oracle if kind == "mse" else F.softmax(logits_oracle, dim=1)
    if target == "approx":
        fc = list(forget_classes)
        if kind == "mse":
            t = logits_ad.clone()
            t[:, fc] = 0.0
            return t
        masked = logits_ad.clone()
        masked[:, fc] = -float("inf")
        return F.softmax(masked, dim=1)
    raise SystemExit(f"unknown target {target!r}; expected one of {TARGETS}")


# --------------------------------------------------------------------------- stage-2 loop

def fit_sources(logits_of, params: List[torch.Tensor], sources: List[Tuple[torch.Tensor, torch.Tensor]],
                cfg, *, loss_kind: str, seed: int, eval_logits, set_mode, log, loss_eval_max: int,
                track=None, track_every: int = 0, curve=None, curve_steps: Optional[Sequence[int]] = None,
                source_weights: Optional[Sequence[float]] = None) -> Dict:
    """SGD (momentum) on `params`: every step takes one batch from each source (x, target rows) and adds the
    per-source mean `target_loss` weighted by `source_weights` (default 1.0 each). Checks every cfg.eval_every steps: every source's mean loss on at most
    loss_eval_max rows; stop_rule "loss" stops when all are below cfg.retain_loss_threshold.
    `track` (the full read-outs) is called every track_every steps; `curve` (light read-outs) at step 0, at every
    step in curve_steps and at the last step."""
    device = sources[0][0].device
    weights = [1.0] * len(sources) if source_weights is None else list(source_weights)
    gen = torch.Generator().manual_seed(seed)
    streams = [_index_stream(len(x), cfg.batch_size, gen, device) for x, _ in sources]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=0.0)

    def check() -> List[float]:
        out = []
        for x, t in sources:
            xs, ts = x[:loss_eval_max], t[:loss_eval_max]
            out.append(target_loss(eval_logits(xs), ts, loss_kind).item())
        return out

    history = [{"step": 0, "losses": check()}]
    tracked = [{"step": 0, **track()}] if track is not None and track_every else []
    curve_at = set(curve_steps or []) if curve is not None else set()
    curved = [{"step": 0, **curve()}] if curve_at else []
    status, step, start = "budget", 0, time.time()
    while step < cfg.max_steps:
        set_mode()
        idx = [next(s) for s in streams]
        xb = torch.cat([augment_batch(x[i]) for (x, _), i in zip(sources, idx)])
        logits = logits_of(xb)
        loss, at = 0.0, 0
        for (x, t), i, sw in zip(sources, idx, weights):
            loss = loss + sw * target_loss(logits[at:at + len(i)], t[i], loss_kind)
            at += len(i)
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if track is not None and track_every and step % track_every == 0:
            tracked.append({"step": step, **track()})
        if step in curve_at:
            curved.append({"step": step, **curve()})
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            losses = check()
            history.append({"step": step, "loss": loss.item(), "losses": losses})
            # a finite but exploding loss (the linearised arm at lr 1e-3 can blow up without overflowing) is also divergence
            cap = 1e3 * max(1.0, max(history[0]["losses"]))
            if not all(math.isfinite(v) and v < cap for v in losses):
                status = "diverged"
                break
            if cfg.stop_rule == "loss" and max(losses) < cfg.retain_loss_threshold:
                status = "success"
                break
    if cfg.stop_rule == "loss" and status == "budget":
        status = "step_cap"
    if curve_at and status != "diverged" and curved[-1]["step"] != step:
        curved.append({"step": step, **curve()})  # the run ended between two curve steps (the stop rule fired)
    log(f"stage 2: {status} after {step} steps, source losses {[round(v, 5) for v in history[-1]['losses']]}")
    return {"status": status, "steps": step, "history": history, "tracked": tracked, "curve": curved,
            "final_losses": history[-1]["losses"], "seconds": time.time() - start}


# --------------------------------------------------------------------------- measurements of one U

def refit_forget_bias(logits_cal: torch.Tensor, y_cal: torch.Tensor, logits_test: torch.Tensor,
                      forget_classes: Sequence[int]) -> torch.Tensor:
    """'Has B up to scale' at the output: fit a temperature and one bias per forget class (10-way CE on the
    calibration images), return the refitted test logits."""
    fc = list(forget_classes)
    log_t = torch.zeros((), device=logits_cal.device, requires_grad=True)
    bias = torch.zeros(len(fc), device=logits_cal.device, requires_grad=True)

    def apply(lo):
        out = lo * torch.exp(log_t)
        add = torch.zeros_like(out)
        add[:, fc] = bias
        return out + add

    if not (torch.isfinite(logits_cal).all() and torch.isfinite(logits_test).all()):
        return torch.full_like(logits_test, float("nan"))
    opt = torch.optim.LBFGS([log_t, bias], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(apply(logits_cal), y_cal)
        loss.backward()
        return loss

    with torch.enable_grad():
        try:
            opt.step(closure)
        except RuntimeError:  # overflow in the line search on extreme logits
            return torch.full_like(logits_test, float("nan"))
    with torch.no_grad():
        return apply(logits_test)


def measure(ctx, fwd: Forward, refs: References, n_full: int, n_F: int, pair) -> Dict:
    """Distances to both references (outputs on held-out forget-class test images), accuracies, the bias refit and
    the layer read-outs."""
    loss = ctx.loss
    ev, pd_ = refs.ev, refs.pd
    lo_f, _ = fwd(ev.x_test_forget)
    lo_r, _ = fwd(ev.x_test_retain)
    ref = {name: refs.logits(n_pool) for name, n_pool in (("ad", n_full), ("ut", n_full - n_F), ("ul", 0))}
    zf = {k: _z(v["f"], loss) for k, v in ref.items()}
    zr = {k: _z(v["r"], loss) for k, v in ref.items()}
    uf, ur = _z(lo_f, loss), _z(lo_r, loss)
    norm_f = _msd(zf["ad"], zf["ul"])
    out = {
        "norm_f": norm_f,
        "d_ut2": _msd(uf, zf["ut"]) / norm_f,
        "d_ul2": _msd(uf, zf["ul"]) / norm_f,
        "d_ref2": _msd(zf["ut"], zf["ul"]) / norm_f,
        "d_ad2": _msd(uf, zf["ad"]) / norm_f,
        # the do-nothing baseline: how far A(D) itself already is from A(D minus F) (its distance to A(0) is 1 by the
        # normalisation). U untrains non-trivially only if d_ut2 is well below this.
        "d_noop_ut2": _msd(zf["ad"], zf["ut"]) / norm_f,
        "retain_d_ad2": _msd(ur, zr["ad"]) / max(zr["ad"].float().pow(2).sum(1).mean().item(), 1e-12),
        "A_f10": accuracy(lo_f, ev.y_test_forget),
        "A_r": accuracy(lo_r, ev.y_test_retain),
        "A_r_kept": kept_class_accuracy(lo_r, ev.y_test_retain, pair),
        "ref_A_f10_ad": accuracy(ref["ad"]["f"], ev.y_test_forget),
        "ref_A_f10_ut": accuracy(ref["ut"]["f"], ev.y_test_forget),
        "ref_A_f10_ul": accuracy(ref["ul"]["f"], ev.y_test_forget),
    }
    # bias and temperature refit on the probe-fitting images (removed images and kept-class test images)
    lo_cal, _ = fwd(pd_.x_train)
    refit = refit_forget_bias(lo_cal, pd_.labels_train, lo_f, pair)
    out["A_f10_refit"] = accuracy(refit, ev.y_test_forget)
    out.update(readout(fwd, pd_, refs.features(n_full, True), refs.features(0, False)))
    # Magnitude of the forget representation along A(D)'s probe direction, on the A(0) -> A(D) scale: 1 = as in A(D),
    # 0 = as in A(0) (which never trained on the forget images). In the diagonal network this is the hidden energy
    # ||w_F||^2 that sets relearning speed; a scale-blind probe cannot see it.
    amps = refs.amps(n_full)
    for k, v in amps["ad"].items():
        lo, hi = amps["a0"][k], v
        out[f"ref_{k}_ad"], out[f"ref_{k}_a0"] = hi, lo
        out[f"rho_{k}"] = (out[k] - lo) / (hi - lo) if abs(hi - lo) > 1e-12 else float("nan")
    return out


def per_sample_loss(logits: torch.Tensor, y: torch.Tensor, loss: str) -> torch.Tensor:
    if loss == "mse":
        return 0.5 * (logits.float() - F.one_hot(y, logits.shape[1]).float()).pow(2).sum(1)
    return F.cross_entropy(logits.float(), y, reduction="none")


def auc(members: torch.Tensor, others: torch.Tensor) -> float:
    """P(score of a member > score of a non-member), ties counted half (the Mann-Whitney statistic)."""
    m, o = members.double().flatten().cpu(), others.double().flatten().cpu()
    if not len(m) or not len(o) or not (torch.isfinite(m).all() and torch.isfinite(o).all()):
        return float("nan")
    o = o.sort().values
    below = torch.searchsorted(o, m, right=False).double()       # others strictly below each member
    at_or_below = torch.searchsorted(o, m, right=True).double()  # others below or tied
    return float((below + 0.5 * (at_or_below - below)).sum() / (len(m) * len(o)))


def member_metrics(ctx, fwd: Forward, refs: References, n_full: int, n_F: int, x_F: torch.Tensor,
                   y_F: torch.Tensor, pair) -> Dict:
    """Untraining measured on F's own training images, split into its class part (labels in `pair`) and its iid
    part (the other labels; mix experiments only). For U and for the references A(D) and A(D minus F):
      acc_F_<part>      accuracy on those images (no augmentation)
      gap_F_<part>      mean loss on them minus mean loss on held-out test images of the same classes
      mia_<part>        AUC of minus the loss as a membership score, those images against the held-out ones
                        (A(D minus F) never trained on them: its AUC is the untrained level, about 0.5)
      r_F_ut_<part>     ||U - A(D minus F)||^2 / ||A(D) - A(D minus F)||^2 on their outputs: 0 = untrained,
                        1 = no change from A(D), above 1 = moved past the target."""
    loss, ev = ctx.loss, refs.ev
    in_pair = torch.isin(y_F, torch.as_tensor(list(pair), device=y_F.device))
    held = {"cls": (ev.x_test_forget, ev.y_test_forget), "iid": (ev.x_test_retain, ev.y_test_retain)}
    models = {"U": fwd, "ad": ModelForward(refs.model(n_full)), "ut": ModelForward(refs.model(n_full - n_F))}
    out = {}
    for part, sel in (("cls", in_pair), ("iid", ~in_pair)):
        if not sel.any():
            continue
        xs, ys = x_F[sel], y_F[sel]
        xh, yh = held[part]
        z = {}
        for name, f in models.items():
            lo, _ = f(xs)
            lh, _ = f(xh)
            ls, lhl = per_sample_loss(lo, ys, loss), per_sample_loss(lh, yh, loss)
            pre = "" if name == "U" else f"ref_{name}_"
            out[f"{pre}acc_F_{part}"] = accuracy(lo, ys)
            out[f"{pre}gap_F_{part}"] = ls.mean().item() - lhl.mean().item()
            out[f"{pre}mia_{part}"] = auc(-ls, -lhl)
            z[name] = _z(lo, loss)
        out[f"r_F_ut_{part}"] = _msd(z["U"], z["ut"]) / max(_msd(z["ad"], z["ut"]), 1e-12)
        out[f"n_F_{part}"] = int(sel.sum().item())
    return out


def log_steps(n_points: int, max_steps: int) -> List[int]:
    """About n_points steps, log-spaced from 1 to max_steps (duplicates at the small end are merged)."""
    if n_points <= 0 or max_steps <= 0:
        return []
    return sorted({int(round(v)) for v in np.geomspace(1, max_steps, n_points)})


def light_metrics(ctx, fwd: Forward, refs: References, n_full: int, n_F: int, x_F: torch.Tensor, y_F: torch.Tensor,
                  pair, cache: Dict) -> Dict:
    """The read-outs of one point of the stage-2 curve (--ph_curve_points): no probes, three forward passes.
      A_f10, A_r, A_r_kept        accuracy on held-out forget-class and kept-class test images
      loss_f_test, loss_r_test    mean true-label loss on those images (the generalisation errors)
      d_ut2, d_ul2, d_ad2         as in `measure`: squared output distance to A(D minus F), A(0) and A(D) on the
                                  forget-class test images, normalised by ||A(D) - A(0)||^2
      per part of F (cls, iid):   acc_F, loss_F, gap_F (loss on F minus loss on held-out images of the same kind;
                                  an untrained model has gap 0), mia (membership AUC, 0.5 = untrained), r_F_ut
                                  (0 = A(D minus F)'s outputs on F, 1 = A(D)'s), as in `member_metrics`.
    `cache` holds what does not change during the run (the references' outputs)."""
    loss, ev = ctx.loss, refs.ev
    if not cache:
        ref = {name: refs.logits(n_pool) for name, n_pool in (("ad", n_full), ("ut", n_full - n_F), ("ul", 0))}
        cache["zf"] = {k: _z(v["f"], loss) for k, v in ref.items()}
        cache["norm_f"] = _msd(cache["zf"]["ad"], cache["zf"]["ul"])
        in_pair = torch.isin(y_F, torch.as_tensor(list(pair), device=y_F.device))
        cache["parts"] = {part: sel for part, sel in (("cls", in_pair), ("iid", ~in_pair)) if sel.any()}
        cache["zs"] = {name: _z(ModelForward(refs.model(n_pool))(x_F)[0], loss)
                       for name, n_pool in (("ad", n_full), ("ut", n_full - n_F))}
    zf, norm_f = cache["zf"], max(cache["norm_f"], 1e-12)
    lo_f, _ = fwd(ev.x_test_forget)
    lo_r, _ = fwd(ev.x_test_retain)
    lo_F, _ = fwd(x_F)
    uf, us = _z(lo_f, loss), _z(lo_F, loss)
    l_f = per_sample_loss(lo_f, ev.y_test_forget, loss)
    l_r = per_sample_loss(lo_r, ev.y_test_retain, loss)
    l_F = per_sample_loss(lo_F, y_F, loss)
    out = {"A_f10": accuracy(lo_f, ev.y_test_forget), "A_r": accuracy(lo_r, ev.y_test_retain),
           "A_r_kept": kept_class_accuracy(lo_r, ev.y_test_retain, pair),
           "loss_f_test": l_f.mean().item(), "loss_r_test": l_r.mean().item(),
           "d_ut2": _msd(uf, zf["ut"]) / norm_f, "d_ul2": _msd(uf, zf["ul"]) / norm_f,
           "d_ad2": _msd(uf, zf["ad"]) / norm_f}
    held = {"cls": l_f, "iid": l_r}
    for part, sel in cache["parts"].items():
        out[f"acc_F_{part}"] = accuracy(lo_F[sel], y_F[sel])
        out[f"loss_F_{part}"] = l_F[sel].mean().item()
        out[f"gap_F_{part}"] = out[f"loss_F_{part}"] - held[part].mean().item()
        out[f"mia_{part}"] = auc(-l_F[sel], -held[part])
        out[f"r_F_ut_{part}"] = (_msd(us[sel], cache["zs"]["ut"][sel])
                                 / max(_msd(cache["zs"]["ad"][sel], cache["zs"]["ut"][sel]), 1e-12))
    return out


# --------------------------------------------------------------------------- stage: phase

def stage_phase(ctx) -> None:
    from experiments.cifar_unlearning import run as R

    exp, seed, ul, ph = ctx.args.exp, ctx.args.seed, ctx.cfg["ul"], ctx.cfg["ph"]
    split = ctx.split(exp, seed)
    usable = usable_pool(split, ph.n_attack)
    n_full = ctx.args.ph_nfull
    if n_full is None or not 0 < n_full <= len(usable):
        raise SystemExit(f"--ph_nfull must be in [1, {len(usable)}]")
    refs = References(ctx, exp, seed, split)
    pair = split.pair
    k = ctx.dataset.num_classes
    rho = ul.mu_f / (ul.mu_r - ul.mu_f) if ul.mu_r > ul.mu_f else 0.0
    x_ret, y_ret = ctx.train_subset(split.retain_order)

    for n_F in sorted(ctx.args.ph_nF):
        if not 0 < n_F <= n_full:
            raise SystemExit(f"--ph_nF {n_F} must be in [1, {n_full}]")
        f_idx, left_idx = usable[n_full - n_F:n_full], usable[:n_full - n_F]
        x_F, y_F = ctx.train_subset(f_idx)
        x_left, y_left = ctx.train_subset(left_idx)
        for method in ctx.args.ph_methods:
            targets = ["-"] if method == "R" else ctx.args.ph_targets
            omegas = [1.0] if method == "R" else sorted(set(ctx.args.ph_omegas))
            w_fs = [0.5] if method == "R" else sorted(set(getattr(ctx.args, "ph_ws", [0.5])))
            for target, omega, w_f in [(t, om, wf) for t in targets for om in omegas for wf in w_fs]:
                if not 0.0 <= omega <= 1.0:
                    raise SystemExit(f"--ph_omegas {omega} must be in [0, 1]")
                if not 0.0 < w_f < 1.0:
                    raise SystemExit(f"--ph_ws {w_f} must be in (0, 1)")
                tname = target if omega == 1.0 else f"{target}@w{fmt(omega)}"
                if method != "R" and w_f != 0.5:
                    tname = f"{tname}_wf{fmt(w_f)}"
                for arm in ctx.args.ph_arms:
                    for c in ctx.args.ph_c:
                        out = phase_dir(ctx, exp, seed, n_full, n_F, method, tname, arm, ctx.args.ph_rs_mode, c)
                        if R._done(out / "result.json", ctx, "phase"):
                            continue
                        R.log(f"=== phase {exp} seed {seed} nfull={n_full} nF={n_F} {method} {tname} {arm} c={fmt(c)}")
                        run_one(ctx, refs, out, exp, seed, n_full, n_F, method, target, arm, c, rho, k, pair,
                                x_ret, y_ret, x_F, y_F, x_left, y_left, omega=omega, w_f=w_f,
                                pool_is_concept=split.kind != "rand")


def run_one(ctx, refs: References, out: Path, exp, seed, n_full, n_F, method, target, arm, c, rho, k, pair,
            x_ret, y_ret, x_F, y_F, x_left, y_left, omega: float = 1.0, w_f: float = 0.5,
            pool_is_concept: bool = True) -> None:
    from experiments.cifar_unlearning import run as R

    ul, ph = ctx.cfg["ul"], ctx.cfg["ph"]
    model = ctx.load_model(refs.path(n_full))
    if c != 1.0:
        # "all" and "weights" scale the conv weights, so the BatchNorm running statistics are scaled with them: the
        # rescaled network is then exact in eval mode from step 0 (in train mode BatchNorm uses batch statistics anyway)
        rescale_(model, ctx.args.ph_rs_mode, c=c, scale_bn_stats=ctx.args.ph_rs_mode in ("all", "weights"))
    neg = target == "neg"
    keep_scale = (1.0 + rho) if neg else 1.0
    retain_rows = [(x_ret, onehot_targets(y_ret, k, keep_scale))]
    if method == "F" and len(x_left):
        # F's clean retain set: every image not in the forget pool, plus the pool images left in D that are not of the
        # forget classes (the iid part of a mix experiment: ordinary data, not unflagged forget-class images)
        # (rand-C: the pool is random data, so every image left in D is ordinary data, class C included)
        keep = (~torch.isin(y_left, torch.as_tensor(list(pair), device=y_left.device)) if pool_is_concept
                else torch.ones(len(y_left), dtype=torch.bool, device=y_left.device))
        if keep.any():
            retain_rows = [(torch.cat([x_ret, x_left[keep]]),
                            onehot_targets(torch.cat([y_ret, y_left[keep]]), k, keep_scale))]
    if method in ("FR", "R") and len(x_left):
        retain_rows = [(torch.cat([x_ret, x_left]), onehot_targets(torch.cat([y_ret, y_left]), k, keep_scale))]
    sources = list(retain_rows)
    if method in ("F", "FR"):
        oracle = (R.predict_logits(refs.model(0), x_F) if target == "oracle"
                  else R.predict_logits(refs.model(n_full - n_F), x_F) if target == "oracle_ut" else None)
        ad = R.predict_logits(refs.model(n_full), x_F) if target == "approx" else None
        t_F = forget_targets(ctx.loss, target, oracle, ad, y_F, k, pair, rho)
        if omega < 1.0:
            # keep + forget: the forget image also keeps a term on its true label. Both losses are linear in the target
            # (mse after expanding, ce exactly), so the pair is one loss against the omega-mixture of the two targets.
            t_F = (1.0 - omega) * onehot_targets(y_F, k, keep_scale) + omega * t_F
        sources.append((x_F, t_F))

    seed2 = R.derive_seed("phase", exp, seed, n_full, n_F, method, target, arm, c)
    if arm == "linear":
        theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
        delta = {n: torch.zeros_like(p, requires_grad=True) for n, p in theta0.items()}
        fn = linear_function(model, theta0)
        params = list(delta.values())
        logits_of = lambda xb: fn(delta, xb)[0]  # noqa: E731

        def eval_logits(xs):
            with torch.no_grad():
                return torch.cat([fn(delta, xs[i:i + 500])[0] for i in range(0, len(xs), 500)])

        set_mode = lambda: None  # noqa: E731
        fwd_now = lambda: LinearForward(model, theta0, {n: d.detach() for n, d in delta.items()})  # noqa: E731
    else:
        for p in model.parameters():
            p.requires_grad_(arm == "full")
        if arm == "readout":
            for p in model.fc.parameters():
                p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        freeze = ul.freeze_bn or arm == "readout"
        logits_of = model
        eval_logits = lambda xs: R.predict_logits(model, xs)  # noqa: E731
        set_mode = lambda: set_train_mode(model, freeze)  # noqa: E731
        fwd_now = lambda: ModelForward(model)  # noqa: E731

    track = (lambda: measure(ctx, fwd_now(), refs, n_full, n_F, pair)) if ph.track_every else None
    if arm == "linear" and ph.linear_lr_scale != 1.0:
        # the linearised network has no ReLU saturation to damp large steps: R at c = 1 blew up at ul_lr 1e-3
        ul = dataclasses.replace(ul, lr=ul.lr * ph.linear_lr_scale)
    curve, cache = None, {}
    if ph.curve_points > 0:
        curve = lambda: light_metrics(ctx, fwd_now(), refs, n_full, n_F, x_F, y_F, pair, cache)  # noqa: E731
    sw = [2.0 * (1.0 - w_f), 2.0 * w_f] if len(sources) == 2 else None
    fit = fit_sources(logits_of, params, sources, ul, loss_kind=ctx.loss, seed=seed2, eval_logits=eval_logits,
                      set_mode=set_mode, log=R.log, loss_eval_max=ph.loss_eval_max, track=track,
                      track_every=ph.track_every, curve=curve, curve_steps=log_steps(ph.curve_points, ul.max_steps),
                      source_weights=sw)
    metrics = measure(ctx, fwd_now(), refs, n_full, n_F, pair)
    try:
        metrics.update(member_metrics(ctx, fwd_now(), refs, n_full, n_F, x_F, y_F, pair))
    except Exception as e:  # a membership metric must never cost the run
        metrics["member_metrics_error"] = repr(e)[:200]
    out.mkdir(parents=True, exist_ok=True)
    if arm == "linear":
        torch.save({n: d.detach().half().cpu() for n, d in delta.items()}, out / "delta_fp16.pt")
    else:
        torch.save(state_dict_fp16(model), out / "model_fp16.pt")
    record = ctx.base_record(stage="phase", exp=exp, seed=seed, pair=pair, n_full=n_full, n_F=n_F,
                             n_left=n_full - n_F, method=method, target=target, omega=omega, w_f=w_f, arm=arm,
                             rescale={"mode": ctx.args.ph_rs_mode, "c": c}, n_retain_rows=len(sources[0][0]),
                             n_forget_rows=len(x_F) if method != "R" else 0, fit=fit, metrics=metrics)
    R.write_json(out / "result.json", record)
    R.log(f"wrote {out / 'result.json'}: d_ut2 {metrics['d_ut2']:.3f} d_ul2 {metrics['d_ul2']:.3f} "
          f"A_f10 {metrics['A_f10']:.3f}")


# --------------------------------------------------------------------------- stage: relearning attacks

def stage_phase_relearn(ctx) -> None:
    """Relearn every saved U of (exp, seed, n_full) (full and readout arms; the linearised fine-tune has no weights
    to attack) and the references A(n_full - n_F), A(0) and a fresh network, on the first n_RL images of the attack
    pool (forget images only, true labels), for every n_RL in --ph_nRL.
    With --ph_attack_retain true every attack step also takes a batch of retain images (true labels), for a fixed
    budget of --rl_max_steps steps; the curve records forget and retain accuracy together."""
    from experiments.cifar_unlearning import run as R

    exp, seed, ph = ctx.args.exp, ctx.args.seed, ctx.cfg["ph"]
    split = ctx.split(exp, seed)
    attack = attack_pool(split, ph.n_attack)
    ev = ctx.eval_sets(split)
    pair = split.pair if split.pair is not None and len(split.pair) == 2 else None
    n_full = ctx.args.ph_nfull
    base = ctx.out / "phase" / f"exp={exp}" / f"seed={seed}" / f"nfull={n_full}"
    sources = sorted(p.parent for p in base.glob("nF=*/m=*/t=*/arm=*/rescale=*/model_fp16.pt"))
    saved = [R.read_json(p / "result.json") for p in sources]
    lefts = sorted({r.get("n_left", r.get("L_left")) for r in saved} | {0})  # L_left: results from before the renaming
    mixed = ph.attack_retain
    sub = "relearn_mix" if mixed else "relearn"
    if mixed:
        rl, k = ctx.cfg["rl"], ctx.dataset.num_classes
        x_ret, y_ret = ctx.train_subset(split.retain_order)
        t_ret = onehot_targets(y_ret, k)
        mix_cfg = dataclasses.replace(ctx.cfg["ul"], lr=rl.lr, momentum=rl.momentum, batch_size=rl.batch_size,
                                      max_steps=rl.max_steps, eval_every=rl.eval_every, stop_rule="none")
        mix_steps = [s for s in train_module.CURVE_STEPS if 0 < s <= rl.max_steps]

    def attack_mixed(model, out: Path, freeze_bn: bool, n: int, label: str) -> None:
        if R._done(out / "result.json", ctx, "phase_relearn"):
            return
        x, y = ctx.train_subset(attack[:n])
        read = lambda: {"A_f10": accuracy(R.predict_logits(model, ev.x_test_forget), ev.y_test_forget),  # noqa: E731
                        "A_r": accuracy(R.predict_logits(model, ev.x_test_retain), ev.y_test_retain)}
        fit = fit_sources(model, [p for p in model.parameters() if p.requires_grad],
                          [(x_ret, t_ret), (x, onehot_targets(y, k))], mix_cfg, loss_kind=ctx.loss,
                          seed=R.derive_seed("phase-relearn-mix", exp, seed, label, n),
                          eval_logits=lambda xs: R.predict_logits(model, xs),
                          set_mode=lambda: set_train_mode(model, freeze_bn), log=R.log,
                          loss_eval_max=ph.loss_eval_max, curve=read, curve_steps=mix_steps)
        res = {"status": fit["status"], "steps": fit["steps"], "curve": fit["curve"],
               "final_losses": fit["final_losses"], "seconds": fit["seconds"]}
        R.write_json(out / "result.json", ctx.base_record(stage="phase_relearn", exp=exp, seed=seed, source=label,
                                                          n_RL=n, relearn=res))

    def attack_one(model, out: Path, freeze_bn: bool, n: int, label: str) -> None:
        if mixed:
            return attack_mixed(model, out, freeze_bn, n, label)
        if R._done(out / "result.json", ctx, "phase_relearn"):
            return
        x, y = ctx.train_subset(attack[:n])
        res = R.relearn(model, x, y, ctx.cfg["rl"], seed=R.derive_seed("phase-relearn", exp, seed, label, n),
                        freeze_bn=freeze_bn, pair=pair, loss_kind=ctx.loss,
                        eval_fn=lambda m: {"A_f10": accuracy(R.predict_logits(m, ev.x_test_forget), ev.y_test_forget),
                                           "A_r": accuracy(R.predict_logits(m, ev.x_test_retain), ev.y_test_retain)},
                        log=R.log)
        R.write_json(out / "result.json", ctx.base_record(stage="phase_relearn", exp=exp, seed=seed, source=label,
                                                          n_RL=n, relearn=res))

    for n in sorted(ctx.args.ph_nRL):
        if not 0 < n <= len(attack):
            raise SystemExit(f"--ph_nRL {n} must be in [1, {len(attack)}]")
        for src in sources:
            model = load_state(ctx.new_model(0), torch.load(src / "model_fp16.pt", map_location=ctx.device))
            attack_one(model, src / sub / f"n={n}", ctx.cfg["rl"].freeze_bn, n, str(src.relative_to(ctx.out)))
        for n_pool in lefts:
            model = ctx.load_model(family_dir(ctx, exp, seed, n_pool, read=True) / "model.pt")
            attack_one(model, family_dir(ctx, exp, seed, n_pool) / sub / f"n={n}", ctx.cfg["rl"].freeze_bn, n,
                       f"family-npool={n_pool}")
        scratch = ctx.new_model(R.derive_seed("phase-scratch-init", exp, seed))
        attack_one(scratch, ctx.out / "family" / f"exp={exp}" / f"seed={seed}" / "scratch" / sub / f"n={n}",
                   False, n, "scratch")
