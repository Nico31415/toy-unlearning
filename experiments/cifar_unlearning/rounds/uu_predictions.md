# Predictions for the `uu` round (written 1 December 2026, before the round was run)

From the diagonal-network toy model (project docs `toy_model_one_pager_2026-11-30`, `conclusions_2026-11-30`). The toy
numbers are forget error / retain error on fresh samples, normalised so that 1 = predicting zero; they are there to fix
the direction and rough size of each effect, not to be matched.

Reading the CIFAR tables: `phase_curve.csv` has one row per (run, step). Setting 1 uses `A_f10`, `loss_f_test`
(forget-class test images), `A_r`, `loss_r_test`, `d_ul2` (0 = the model that never saw the class). Setting 2 uses
`gap_S_iid` (loss on S minus loss on held-out images; 0 = untrained), `mia_iid` (0.5 = untrained), `r_S_ut_iid`
(0 = retrained without S, 1 = no change) and `loss_r_test`.

Rescaling: `function` multiplies the logits by S, the toy's s. `all` multiplies every parameter by c (the
finetune_scaling of Anguita et al. 2026); the logits then scale roughly as c^2, so c = 0.5 and 0.25 correspond to
s of about 0.25 and 0.06.

## Setting 1: unlearning a class (mix-7-1; reference A(0))

| # | Prediction | Toy evidence |
|---|---|---|
| U1 | At a short budget, shrinking gets most of the way to the reference and no shrinking does not. Curves: after shrinking both errors jump, the retain error recovers quickly, the forget error stays high. | 0.72 / 0.41 against 0.41 / 0.32 at 60 steps |
| U2 | Without shrinking, forgetting grows with n_S. With shrinking it is nearly flat in n_S and works with a retain-only loss (R). | no shrink 0.54 to 0.83, shrink 0.69 to 0.77 (30% to all, 400 steps) |
| U3 | With all forget images and a long budget, shrinking no longer helps: the curves cross. | 0.83 against 0.77 |
| U4 | R without shrinking does not forget. R after shrinking does. | 0.34 flat against 0.73 |
| U5 | After shrinking, a forget term barely changes forgetting but costs retain accuracy; the cost falls on the classes most confusable with the forgotten one. | weight x1/4: 0.72 / 0.41; x4: 0.83 / 0.66 |
| U6 | Forget accuracy saturates at 0 for almost every method (a class is one logit). The differences show in `d_ul2`, the layer read-outs and relearning. | not a toy result; expected from the architecture |

## Setting 2: untraining 10% of the data (mix-7-0; reference A(L_full - n_S))

| # | Prediction | Toy evidence (single distribution, F = random 10%) |
|---|---|---|
| T1 | R (training on what is left) does nothing when pretraining interpolates: `gap_S` and `mia` stay at A(D)'s values. | error on F 0.00 after 200 steps |
| T2 | F (target ybar) without rescaling passes through the untrained state: `gap_S_iid` crosses 0 early, and at that step `r_S_ut_iid` is small. | error on F 0.33 at the crossing, reference 0.35 |
| T3 | At the crossing the test error has risen by less than the reference's own loss from having 10% less data. | +0.04 against +0.08 |
| T4 | Past the crossing S is over-forgotten (`gap_S` far above 0, `mia` below 0.5) and the test error ends above the reference's. | error on F 0.95; test 0.43 against 0.37 |
| T5 | Shrinking hurts at the same stopping rule (higher test error at the crossing). | 0.38 against 0.32 |
| T6 | Smaller n_S: the crossing comes sooner and with less damage; larger n_S: more damage. | toy: forget set forgotten 9x / 4.5x / 3x / 2.5x faster than the rest at 10 / 30 / 50 / 80% |
| T7 | With the oracle target (the reference's own outputs on S) no early stopping is needed. | not simulated; follows from the effective-teacher argument |

The untraining target is small here: A(D)'s accuracy on S is near 100% and the reference's is near test accuracy, so
the read-outs to trust are the loss gap and the membership AUC, not accuracy.

## Relearning (setting 1; `phase_relearn.csv`, `A_f10_at*` against n_RL)

| # | Prediction | Toy evidence (forget error after an attack with 0.1 samples per weight) |
|---|---|---|
| R1 | Any unlearning is far harder to relearn from than A(D). | 0.53 to 0.56 against 0.28 |
| R2 | Strong shrinking tracks A(0) for small attack sets, then falls behind as n_RL grows. | 0.76 against 0.78 |
| R3 | With a forget term in the loss, moderate shrinking adds little over no shrinking. With R, resistance grows steadily with shrinking. | 0.56 against 0.53; R: 0.28, 0.54, 0.76 |

The quick round of 18 November already points the same way for R1 to R3 on pair-1-7: after 100 attack images,
forget accuracy was 0.59 with S = 0.1 against 0.94 without rescaling (one seed).

## Not predicted here

Pretraining with less data or fewer epochs (a later round). The toy says: with more pretraining data the untraining
target shrinks and the crossing comes sooner; with less pretraining compute the same, and stage 2 then also acts as
continued training, so the reference must be given the same total number of steps.
