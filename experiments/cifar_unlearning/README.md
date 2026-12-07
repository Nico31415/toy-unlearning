# CIFAR-10 unlearning and relearning

Pretrain, Unlearn, Relearn on CIFAR-10 with ResNet-18 (CIFAR stem), scored against a
Retrain control. The design is in the "Implementation plan: CIFAR-10 unlearning and
relearning" doc. Nothing outside this folder is modified; `functions/array_training.py`
is imported for the SLURM arrays.

## Pipeline

| Stage | Command (from the repo root) | Tasks |
| --- | --- | --- |
| download | `$PY experiments/cifar_unlearning/run.py download` (login node) | 1 |
| pretrain | `launch.sh pretrain` | 5 seeds |
| select_pairs | `launch.sh select_pairs` | 1 |
| retrain | `launch.sh retrain` | experiments x seeds |
| unlearn_relearn | `launch.sh unlearn_relearn` | experiments x seeds x 3 mu_f |
| references | `launch.sh references` | experiments x seeds |
| represent | `launch.sh represent` | experiments x seeds |

Experiments are the pilot pairs in `<out_root>/pilot_pairs.json` plus `random`.
`launch.py STAGE --count` prints the array size.

`launch.sh` follows the repo's other CSD3 scripts: it runs the `mtl_ft` conda Python
by absolute path (`/home/na658/.conda/envs/mtl_ft/bin/python`, override with `PY=...`),
takes the repo root from the submit directory, and writes to `logs/`. It differs in
using the A100 GPU partition (`ampere`, one GPU per task, 12-hour SL3 limit), which
needs one edit: replace `CHANGEME-SL3-GPU` with your GPU project (`mybalance` lists
it; it ends in `-GPU`). Each task first checks that torch can see the GPU and stops
if not.

Before the first submit, on a login node, check that `mtl_ft` has a CUDA build of
torch and torchvision; the second number printed must not be `None`:

```bash
/home/na658/.conda/envs/mtl_ft/bin/python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda)"
```

Compute nodes have no internet, so `download` runs on the login node. Then, from the
repo root:

```bash
mkdir -p logs
PY=${PY:-/home/na658/.conda/envs/mtl_ft/bin/python}
L=experiments/cifar_unlearning/launch.py
S=experiments/cifar_unlearning/launch.sh
n() { echo $(( $($PY $L "$1" --count) - 1 )); }

$PY experiments/cifar_unlearning/run.py download
PT=$(sbatch --parsable --array=0-$(n pretrain) $S pretrain)
SP=$(sbatch --parsable --dependency=afterok:$PT --array=0-0 $S select_pairs)
# after select_pairs has finished (the array sizes below read pilot_pairs.json):
RT=$(sbatch --parsable --array=0-$(n retrain) $S retrain)
UR=$(sbatch --parsable --array=0-$(n unlearn_relearn) $S unlearn_relearn)
RF=$(sbatch --parsable --dependency=afterok:$RT --array=0-$(n references) $S references)
sbatch --dependency=afterok:$UR:$RF --array=0-$(n represent) $S represent
```

`unlearn_relearn` needs only Pretrain; `references` needs Retrain; `represent` reads
the saved checkpoints of both and can be rerun at any time. Every run skips
work whose `result.json` exists, so failed or timed-out arrays can be resubmitted
unchanged. A run that fails a check (for example Pretrain not reaching train loss
1e-2) writes `failed.json` and exits non-zero.

Extra flags after the stage name go to `run.py`, for example
`sbatch ... $S unlearn_relearn --ul_lr 0.005`. Every hyperparameter is a flag; see
`config.py` for defaults and `$PY experiments/cifar_unlearning/run.py --help`.

## Outputs

```
data/cifar10/cifar10_uint8.pt                       cached dataset
data/cifar_unlearning/<loss>/
    pretrain/seed=S/{model.pt,result.json}
    pilot_pairs.json                                all 45 pairs ranked by confusion
    retrain/exp=E/seed=S/{model.pt,result.json}
    unlearn/exp=E/seed=S/mu_f=M/rescale=R/f=F/
        model_fp16.pt                               after unlearning
        model_relearned_fp16.pt                     after relearning
        result.json, representation.json
    references/exp=E/seed=S/{before.json,representation_before.json}
    references/exp=E/seed=S/model={pretrained,retrain,scratch}/f=F/
        model_fp16.pt                               after relearning
        result.json, representation.json
```

Every model is kept: the pilot (4 experiments, 5 seeds, 3 mu_f, 5 fractions) stores
about 900 fp16 checkpoints of about 22 MB, roughly 20 GB. If your home quota is
smaller, point `--out_root` at your RDS project space.

## Representation analysis

`represent` follows "Are We Truly Forgetting?" (Kim, Cha & Kim, 2025) on the
penultimate (512-d) features: linear CKA to Retrain and to Pretrained on T_f and T_r
(on T_f also within-class, since two classes alone make plain CKA close to 1),
k-NN accuracy on the forgotten classes (support: the probe images; query: T_f) and on
the kept classes. Real unlearning should move CKA toward Retrain and away from
Pretrained; edits confined to the final layer leave the features, and CKA to
Pretrained, unchanged. Results go to representation.csv.

Then:

```bash
$PY experiments/cifar_unlearning/aggregate.py   # CSVs in data/processed/cifar_unlearning/<loss>/
$PY experiments/cifar_unlearning/plot.py        # PNGs in figures/cifar_unlearning/<loss>/
```

## Unlearning stop rule and safety net

Plain -CE ascent has no minimum, so `unlearn` checks every `--ul_eval_every` steps:

- `--ul_stop_rule both` (default, as agreed): stop when 10-way accuracy on the n_f
  forget images is at most 1% and retain CE is below 1e-2.
- `--ul_stop_rule forget`: stop as soon as forget accuracy is at most 1%; retain
  damage is then a measured outcome.
- If retain CE exceeds `--ul_retain_loss_abort` (default 5, above chance at 2.3), the
  model is rolled back to the previous check and the run ends with status
  `collapsed`. A non-finite loss gives status `diverged`, with the same rollback.

Check `ul_status` in unlearn.csv before reading any result: only `success` runs met
the stop rule.

## Options kept for later

- Rescaling before unlearning: `--rs_mode {all,weights,body_head} --rs_S ... --rs_alpha_body ... --rs_alpha_head ... --rs_recalibrate_bn true`.
  Runs land in their own `rescale=` folder.
- MSE instead of cross-entropy for every stage: `--loss mse` (separate output root).
- Smaller fractions: `--fractions 0.001 0.003 ...`; all 45 pairs: `launch.py ... --all_pairs`.

## Tests

```bash
python -m pytest experiments/cifar_unlearning/tests -q
```

Synthetic data, CPU, about 30 seconds. They cover the splits, BatchNorm freezing,
rescaling, losses, metrics, the stop rule and rollback, every stage end to end
(including ResNet-18), aggregation, plots and the SLURM array mapping.

## Rounds on blackwell (one command, results on GitHub)

On a blackwell shell (`srun -p cbl -A divf --time=02:00:00 --pty bash`), from the repo:

    bash experiments/cifar_unlearning/round.sh <name>

pulls the code, sources `rounds/<name>.sh` (its `submit ...` lines are `sbatch` calls on cbl), and queues a
final job that waits for them, runs `publish.sh`: every output root under `data/cifar_unlearning/` is
aggregated into `<root>/*.csv` on the `results` branch, with a job report in `rounds/<name>.txt` (states,
and the log tails of tasks that did not complete). The results branch lives in a separate worktree
(`/var/tmp/na658/results-wt`), so the code checkout is never touched. `rounds/publish_only.sh` submits
nothing and only publishes what is on disk. Pushing needs a git credential on blackwell (a fine-grained
token with Contents read/write on this repository, stored with `git config --global credential.helper store`).

## Phase experiments (the CIFAR plan, E0-E8)

Code: `phase.py` (stages `family`, `phase`, `phase_relearn`), `probes.py` (layer read-outs), `aggregate_phase.py`,
`plot_phase.py`. Rounds: `rounds/ph_*.sh` with shared settings in `rounds/_phase.sh` (root `mseaug_ph`, pair-1-7, MSE,
augmentation, BatchNorm unfrozen in stages 2 and 3). Run them in this order:

    bash experiments/cifar_unlearning/round.sh ph_quick   # 3 family members + one cell of everything, seed 0 (~4 GPU-h)
    bash experiments/cifar_unlearning/round.sh ph_e0      # the pretraining family, 16 L x 3 seeds (E0, E1)
    bash experiments/cifar_unlearning/round.sh ph_e2      # after ph_e0: phase diagram of the forget loss (E2, E8 dynamics)
    bash experiments/cifar_unlearning/round.sh ph_e3      # which loss: F, FR, R (E3)
    bash experiments/cifar_unlearning/round.sh ph_e4      # rescaling, incl. the homogeneous VGG-11 without BatchNorm (E4)
    bash experiments/cifar_unlearning/round.sh ph_e5      # three single classes, targets ybar / oracle / approx (E5)
    bash experiments/cifar_unlearning/round.sh ph_e6      # full, readout-only and linearised removal (E6)
    bash experiments/cifar_unlearning/round.sh ph_e7      # after the stage-2 rounds: relearning attacks (E7)
    bash experiments/cifar_unlearning/round.sh ph_e9      # iid deletion to class removal: mix-7-ALPHA (E9), own family
    bash experiments/cifar_unlearning/round.sh ph_e10     # keep + forget loss, omega sweep (E10); needs ph_e0
    bash experiments/cifar_unlearning/round.sh uu_quick   # unlearning a class vs untraining 10%: quick check (~2 GPU-h)
    bash experiments/cifar_unlearning/round.sh uu         # the full round; predictions in rounds/uu_predictions.md
    bash experiments/cifar_unlearning/round.sh uu2        # class vs 3000 random images on the SAME data D, every parameter
                                                          # rescaled; predictions in rounds/uu2_predictions.md

`rand-C` (setting 2 of uu2): the training data are exactly those of `mix-C-1` for the same seed (every other-class image
plus the class-C images left after P_f and the attack pool); the forget pool is `--n_forget` images of that data in
stratified order, from every class. Method F keeps every pool image left in D, class C included.

Names (renamed 7 December 2026): F_full is the forget pool with n_full images (`--ph_nfull`, `--nfulls`; old
`--ph_Lfull`, `--Lfulls`), F the forget set with n_F images (`--ph_nF`; old `--ph_nS`), A(n) the network trained on
the retain set plus the first n pool images (`--fam_npool`, `--fam_npools`, folders `npool=<n>`; old `--fam_L`,
`--fam_Ls`, `L=<n>`), c the rescaling factor (`--ph_c`; old `--ph_S`). Output folders `nfull=<n>/nF=<n>/` and
`rescale=<mode>-c<c>`; table columns n_pool, n_full, n_F, n_left, c, acc_F_*, gap_F_*, loss_F_*, r_F_ut_*. The old
flags still parse, old folders are still read (family through --family_root too), and the aggregator writes old
results with the new column names. `--ph_rs_mode` now defaults to `all`; older rounds name `function` explicitly. Target `oracle_ut`
uses A(D minus F)'s own outputs on F for every n_F (`oracle` uses A(D minus F_full)'s).

`--ph_curve_points N` records light read-outs (test errors, the error on S's own images, membership AUC, distances to
both references; no probes) at about N log-spaced stage-2 steps, into `phase_curve.csv`: the dynamics of stage 2, from
which any early-stopping rule can be read afterwards. With `--ph_rs_mode all` or `weights` the BatchNorm running
statistics are scaled with the conv weights, so the rescaled network is exact in eval mode from step 0.

The probes (E8) run inside every `phase` job. Results land on the `results` branch under `<root>/phase/`: family.csv,
phase.csv, phase_relearn.csv, noise.csv and figures (phase maps on axes in units of n_learn, residual decodability per
layer, relearning cost against residual decodability).

Design. The pretraining family A(L) trains on every retain image plus the first L images of a nested forget order (the
last `--ph_n_attack` images of the forget pool are reserved for attacks and never trained on). F is the last n_F of
F_full = the first n_full, so A(D minus F) = A(n_full - n_F) and A(D minus F_full) = A(0) are family members. Distances
are measured on held-out forget-class test images (logits for MSE, log-probabilities for CE), normalised by the distance
between A(D) and A(0). `--ph_rs_mode function` scales the network's function by S: only the head in a BatchNorm ResNet,
every weight by S^(1/L) in the homogeneous `vgg11_plain` (a ResNet is not homogeneous: its skips bypass the residual
branches). See phase.py's docstring for the methods, targets and arms.
