"""Hyperparameters for the CIFAR unlearning and relearning experiments.

Each dataclass groups one stage. `add_config_args` turns every field into a
command-line flag with the group's prefix (for example `--ul_lr`), and every run
saves its resolved configs in result.json, so changing a default here never loses
track of what an earlier run used.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from typing import Any, Dict

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_FRACTIONS = (0.01, 0.03, 0.1, 0.3, 1.0)
DEFAULT_MU_F = (0.25, 0.5, 0.75)


@dataclass
class DataConfig:
    data_root: str = "data/cifar10"
    # Random split: the number of removed images. mix-C-ALPHA: the size of the iid part of the forget pool.
    # The class split removes every training image of the pair.
    n_forget: int = 10000
    # Removed images held out of unlearning and relearning; used for evaluation only.
    n_probe: int = 2000
    # Tests only: replace CIFAR-10 by a small, learnable synthetic set.
    synthetic: bool = False
    synthetic_train_per_class: int = 40
    synthetic_test_per_class: int = 20


@dataclass
class ModelConfig:
    arch: str = "resnet18"  # "resnet18" (CIFAR stem) or "tiny" (tests only)
    num_classes: int = 10


@dataclass
class ScratchConfig:
    """Training from random init: Pretrain and Retrain."""
    epochs: int = 60
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 128
    # Linear warm-up of the learning rate over this many steps (0 = none). Networks without normalisation
    # (vgg11_plain) diverge in the first few SGD steps at any useful lr without it.
    warmup_steps: int = 0
    # Stop after this many steps (0 = run all epochs). The lr schedule is unchanged; used by the preflight check.
    max_steps: int = 0
    # The run is marked failed (non-zero exit) if the final train loss is above this.
    max_final_train_loss: float = 1e-2


@dataclass
class UnlearnConfig:
    mu_r: float = 1.0
    mu_f: float = 0.5
    lr: float = 0.01
    momentum: float = 0.9
    batch_size: int = 128
    max_steps: int = 5000
    # Ascent can blow up within tens of steps, so the stop rule is checked often.
    eval_every: int = 10
    # The stop rule's retain loss is measured on at most this many of the n_r images
    # (a stratified prefix), to keep frequent checks cheap at large n_r.
    retain_eval_max: int = 2000
    retain_loss_threshold: float = 1e-2
    forget_acc_threshold: float = 0.01
    # "loss" (MSE only): stop when effective retain + forget loss < retain_loss_threshold (convergence).
    # "none": no early stop, exactly max_steps steps (fixed-budget runs, e.g. mu_f = 0).
    # "both": stop when forget accuracy <= forget_acc_threshold AND retain loss <
    # retain_loss_threshold (the agreed rule). "forget": stop as soon as forget
    # accuracy <= forget_acc_threshold; retain damage is then a measured outcome.
    stop_rule: str = "both"
    # Safety net for plain -CE, which can blow up: if the retain loss at a check exceeds
    # this (well above chance, ln 10 = 2.3), roll back to the previous check and stop
    # with status "collapsed".
    retain_loss_abort: float = 5.0
    # CE only: clip each forget image's CE at this value (0 = plain -CE). An image above the
    # clip adds no gradient, so the ascent is bounded and can settle instead of blowing up.
    forget_clip: float = 0.0
    freeze_bn: bool = True


@dataclass
class RelearnConfig:
    lr: float = 0.01
    momentum: float = 0.9
    batch_size: int = 128
    max_steps: int = 5000
    eval_every: int = 25
    loss_threshold: float = 1e-2
    # Scratch ignores this and always trains BatchNorm normally.
    freeze_bn: bool = True
    # "loss": stop once the relearning set's loss is below loss_threshold (or at max_steps). "budget": always run
    # max_steps steps, so every model gets the same attack and the curve compares them step for step.
    stop_rule: str = "loss"
    # Loss of a class-split attack: "pair" = 2-way on the two forget logits (the original protocol); "all" = the
    # ordinary 10-way loss (what a forget-class attack with true labels is in the theory).
    classes: str = "pair"


@dataclass
class RescaleConfig:
    """Rescaling applied to Pretrained before unlearning. Identity by default."""
    mode: str = "none"  # none | all | weights | body_head
    S: float = 1.0  # factor for "all" and "weights"
    alpha_body: float = 1.0  # "body_head": factor on every conv weight
    alpha_head: float = 1.0  # "body_head": factor on the final linear layer
    # Recompute BatchNorm running statistics on the n_r retain images after rescaling.
    recalibrate_bn: bool = False
    # Exact alternative to recalibrate_bn that needs no data: every BatchNorm follows a bias-free conv, so scaling that conv
    # by c scales its pre-BN activations by c; multiply the running mean by c and the running variance by c^2.
    scale_bn_stats: bool = False


@dataclass
class RepresentationConfig:
    """Post-hoc representation analysis (the `represent` stage)."""
    knn_k: int = 20
    # k-NN support for the kept classes: at most this many kept training images
    # (a stratified prefix of D_r).
    max_support_retain: int = 5000


@dataclass
class PhaseConfig:
    """The phase experiments (E0-E8 of the CIFAR plan): pretraining family, stage-2 grid, read-outs."""
    # The last n_attack images of the forget pool are reserved for relearning attacks; the pretraining family
    # draws its forget images from the rest, so attack images are never in any model's training set.
    n_attack: int = 1000
    # Probe fitting: this many removed images never trained on (P_f) plus this many kept-class test images.
    probe_train_forget: int = 1000
    probe_train_retain: int = 1000
    # Probe evaluation: every forget-class test image plus at most this many other kept-class test images.
    probe_eval_retain: int = 2000
    # Stage 2 checks every source's loss on at most this many of its rows.
    loss_eval_max: int = 2000
    # Read-outs (probes, distances) every this many stage-2 steps (0 = only at the end).
    track_every: int = 0
    # Light read-outs (errors on held-out test images and on S's own training images, membership, distances to the
    # references; no probes) at about this many log-spaced stage-2 steps, plus step 0 and the last step (0 = off).
    # They give the dynamics of stage 2 and, after the fact, any early-stopping rule. Written to fit["curve"].
    curve_points: int = 0
    # Relearning attack with retain data: every attack step also takes a batch of retain images with their true
    # labels. Without it, an attack on one forget class is degenerate: any network, even an untrained one, learns to
    # answer that class for every input within a few steps (forget accuracy 1, retain accuracy 0). Results go to
    # relearn_mix/ and phase_relearn_mix.csv.
    attack_retain: bool = False
    # The linearised arm runs stage 2 at ul_lr times this.
    linear_lr_scale: float = 0.1


# group name -> (dataclass, flag prefix)
GROUPS = {
    "data": (DataConfig, ""),
    "model": (ModelConfig, ""),
    "pt": (ScratchConfig, "pt_"),
    "ul": (UnlearnConfig, "ul_"),
    "rl": (RelearnConfig, "rl_"),
    "rs": (RescaleConfig, "rs_"),
    "rep": (RepresentationConfig, "rep_"),
    "ph": (PhaseConfig, "ph_"),
}


def _str2bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("1", "true", "yes", "y"):
        return True
    if lowered in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def add_config_args(parser: argparse.ArgumentParser) -> None:
    for cls, prefix in GROUPS.values():
        for field in dataclasses.fields(cls):
            kind = _str2bool if isinstance(field.default, bool) else type(field.default)
            parser.add_argument(f"--{prefix}{field.name}", type=kind, default=field.default)


def build_configs(args: argparse.Namespace) -> Dict[str, Any]:
    configs = {}
    for name, (cls, prefix) in GROUPS.items():
        values = {f.name: getattr(args, f"{prefix}{f.name}") for f in dataclasses.fields(cls)}
        configs[name] = cls(**values)
    return configs


def configs_to_dict(configs: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {name: dataclasses.asdict(cfg) for name, cfg in configs.items()}
