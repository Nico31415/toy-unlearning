"""SLURM array definitions built on the repository's `ArgparseArray`.

    python experiments/cifar_unlearning/launch.py <stage> --count       # number of array tasks
    python experiments/cifar_unlearning/launch.py <stage> <array_id>    # run one task

Any further flags are passed through to run.py (for example `--pt_epochs 30`).
Stages after select_pairs read the experiments from <out_root>/pilot_pairs.json
plus the random split; `--exps` overrides that list and `--all_pairs` uses all 45
pairs. Unlike `ArgparseArray.call_script`, the task runs in-process, so a failed
run gives a failed SLURM task and stops dependent jobs.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from functions.array_training import ArgparseArray  # noqa: E402

from experiments.cifar_unlearning import run  # noqa: E402
from experiments.cifar_unlearning.config import DEFAULT_FRACTIONS, DEFAULT_MU_F, DEFAULT_SEEDS  # noqa: E402

ARRAY_STAGES = ("pretrain", "pretrain_curve", "select_pairs", "retrain", "unlearn_relearn", "relearn_sweep", "references",
                "reeval", "represent", "family", "phase", "phase_relearn")


def experiments(out_root: Path, exps: Optional[List[str]], all_pairs: bool, num_classes: int = 10) -> List[str]:
    if exps:
        return list(exps)
    if all_pairs:
        pairs = [f"pair-{a}-{b}" for a, b in itertools.combinations(range(num_classes), 2)]
    else:
        path = out_root / "pilot_pairs.json"
        if not path.exists():
            raise SystemExit(f"{path} not found: run the select_pairs stage first, or pass --exps")
        pairs = run.read_json(path)["pairs"]
    return pairs + ["random"]


def build_array(stage: str, exps: List[str], mu_fs: Optional[List[float]] = None,
                seeds: Optional[List[int]] = None, fam_npools: Optional[List[int]] = None,
                nfulls: Optional[List[int]] = None, methods: Optional[List[str]] = None) -> ArgparseArray:
    """Phase stages: family is one task per (exp, seed, n_pool); phase one task per (exp, seed, n_full, method),
    looping over the n_F, targets, arms and rescalings c given as run.py flags; phase_relearn one task per
    (exp, seed, n_full)."""
    seeds = list(seeds or DEFAULT_SEEDS)
    if stage == "family":
        return ArgparseArray(posarg0="family", exp=exps, seed=seeds, fam_npool=list(fam_npools or [0]))
    if stage == "phase":
        return ArgparseArray(posarg0="phase", exp=exps, seed=seeds, ph_nfull=list(nfulls or [1000]),
                             ph_methods=list(methods or ["F"]))
    if stage == "phase_relearn":
        return ArgparseArray(posarg0="phase_relearn", exp=exps, seed=seeds, ph_nfull=list(nfulls or [1000]))
    fractions = list(DEFAULT_FRACTIONS)
    if stage == "pretrain":
        return ArgparseArray(posarg0="pretrain", seed=seeds)
    if stage == "pretrain_curve":
        return ArgparseArray(posarg0="pretrain_curve", seed=seeds, niarg_fractions=fractions)
    if stage == "select_pairs":
        return ArgparseArray(posarg0="select_pairs", niarg_seeds=seeds)
    if stage == "retrain":
        return ArgparseArray(posarg0="retrain", exp=exps, seed=seeds)
    if stage == "unlearn_relearn":
        return ArgparseArray(posarg0="unlearn_relearn", exp=exps, seed=seeds, ul_mu_f=list(mu_fs or DEFAULT_MU_F),
                             niarg_fractions=fractions)
    if stage == "reeval":
        return ArgparseArray(posarg0="reeval", exp=exps, seed=seeds)
    if stage == "relearn_sweep":
        return ArgparseArray(posarg0="relearn_sweep", exp=exps, seed=seeds, ul_mu_f=list(mu_fs or DEFAULT_MU_F))
    if stage == "references":
        return ArgparseArray(posarg0="references", exp=exps, seed=seeds, niarg_fractions=fractions)
    if stage == "represent":
        return ArgparseArray(posarg0="represent", exp=exps, seed=seeds)
    raise ValueError(f"unknown stage {stage!r}")


def task_count(array: ArgparseArray) -> int:
    return len(list(itertools.product(*array.array_args.values())))


def to_argv(args: Dict) -> List[str]:
    """Same conventions as ArgparseArray.call_script: positionals first, then flags."""
    argv = [str(args[k]) for k in sorted(k for k in args if k.startswith("posarg"))]
    for key, value in args.items():
        if key.startswith("posarg"):
            continue
        if isinstance(value, bool):
            if value:
                argv.append(f"--{key}")
        elif isinstance(value, (list, tuple)):
            argv += [f"--{key}"] + [str(v) for v in value]
        else:
            argv += [f"--{key}", str(value)]
    return argv


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=ARRAY_STAGES)
    parser.add_argument("array_id", type=int, nargs="?")
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--check", action="store_true", help="parse every task's flags, run nothing")
    parser.add_argument("--loss", default="ce")
    parser.add_argument("--out_root", default=None)
    parser.add_argument("--exps", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="the seeds of the array (default all five); e.g. --seeds 0 for a quick round")
    parser.add_argument("--mu_fs", type=float, nargs="+", default=None,
                        help="unlearn_relearn: the mu_f values of the array (default 0.25 0.5 0.75)")
    parser.add_argument("--all_pairs", action="store_true")
    parser.add_argument("--fam_npools", "--fam_Ls", dest="fam_npools", type=int, nargs="+", default=None,
                        help="family: one task per n_pool (old name --fam_Ls)")
    parser.add_argument("--nfulls", "--Lfulls", dest="nfulls", type=int, nargs="+", default=None,
                        help="phase, phase_relearn: one task per n_full (old name --Lfulls)")
    parser.add_argument("--methods", nargs="+", default=None, help="phase: one task per method (F, FR, R)")
    args, passthrough = parser.parse_known_args(argv)
    out_root = Path(args.out_root or f"data/cifar_unlearning/{args.loss}")

    needs_exps = args.stage in ("retrain", "unlearn_relearn", "relearn_sweep", "references", "reeval", "represent",
                                "family", "phase", "phase_relearn")
    if args.stage in ("family", "phase", "phase_relearn") and not args.exps:
        raise SystemExit(f"{args.stage} needs --exps (e.g. pair-1-7 or class-1)")
    exps = experiments(out_root, args.exps, args.all_pairs) if needs_exps else []
    array = build_array(args.stage, exps, args.mu_fs, args.seeds, args.fam_npools, args.nfulls, args.methods)
    if args.count:
        print(task_count(array))
        return
    if args.check:
        n = task_count(array)
        for i in range(n):
            run.main(to_argv(array.get_args(i)) + ["--loss", args.loss, "--out_root", str(out_root)] + passthrough,
                     check_only=True)
        print(f"{args.stage}: {n} tasks, flags ok")
        return
    if args.array_id is None:
        raise SystemExit("give an array_id or --count")
    n = task_count(array)
    if not 0 <= args.array_id < n:
        raise SystemExit(f"array_id {args.array_id} out of range for {n} tasks")
    run_argv = to_argv(array.get_args(args.array_id)) + ["--loss", args.loss, "--out_root", str(out_root)]
    run.main(run_argv + passthrough)


if __name__ == "__main__":
    main()
