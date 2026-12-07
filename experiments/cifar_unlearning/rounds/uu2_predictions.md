# Predictions for the `uu2` round (written 7 December 2026, before the round was run)

From the diagonal-network model and the `uu` round (`claude/cifar_uu_round_results_2026-12-01.md`). Notation: D the
48,000 pretraining images, F_full the 3000-image forget pool, F the n_F images given to the method, A(X) a network
trained from scratch on X, c the factor on every parameter (logits scale by about c^2). Setting 1: F_full = the horse
class (mix-7-1). Setting 2: F_full = 3000 stratified random images of D (rand-7). Both settings pretrain on the same D.

Fine-tuning runs 5000 steps (the uu numbers quoted below are at 3000).

| # | Prediction | Basis |
|---|---|---|
| E1 | With R at c <= 0.25, accuracy on the retained classes keeps recovering after 3000 steps and ends within about 1 point of A(R) by 5000, while A_f stays at 0. | uu: 0.83 at step 1000, 0.877 at 3000 and rising; no horse data to relearn from |

## Setting 1: unlearning the horse class (reference A(R), never saw a horse)

| # | Prediction | Basis |
|---|---|---|
| A1 | Retain-only (R): forget-class test accuracy A_f falls monotonically with c. At c = 1 it stays near 0.6 after 3000 steps; at c <= 0.25 it is 0 within 250 steps. | uu: c = 0.5 gave 0.15, c = 0.25 gave 0.00; toy: shrinking is what lets retain-only forget |
| A2 | The price of shrinking is retain accuracy at a fixed budget: about 3 points at c = 0.25 (uu: 0.877 against 0.908), more at c = 0.125, recovering with steps. | toy: after shrinking the retain error jumps and recovers |
| A3 | With a forget term (F/ybar), A_f is about 0 at every c and every n_F, including n_F = 100. | uu, U2 failed: a class is pinned by very few images |
| A4 | The linear probe on stage-4 features moves toward A(R)'s 0.886 as c falls: about 0.96 at c = 1, 0.93 at 0.25, lower at 0.125. Logit-level forgetting and feature-level forgetting separate: A_f is 0 long before the probe drops. | uu: 0.96 at c = 1, 0.93 at c = 0.25 |
| A5 | d_ul2 (0 = A(R)) is smallest for R at small c, and F/neg overshoots (d_ul2 > 1) at every c. | uu: R shrunk 0.28 to 0.31, F/neg 1.07 |

## Setting 2: untraining 3000 random images (reference A(D minus F))

| # | Prediction | Basis |
|---|---|---|
| B1 | R does nothing at c = 1: the loss gap on F and the membership AUC stay at A(D)'s values. | uu T1 |
| B2 | Shrinking (c < 1) with R partly untrains F, because the network refits D minus F from a smaller start: the gap moves toward 0, but test accuracy drops by more than the reference's, increasingly as c falls. | toy: shrinking pulls toward a retrain, at a cost at finite budget; uu T5 (c = 0.5 hurt) |
| B3 | F/ybar overshoots: the gap crosses 0 and keeps going; it crosses sooner for smaller n_F. | uu T2, T4, T6 |
| B4 (not run) | F/oracle_ut converges to the reference without early stopping for every n_F: r_F_ut well below 1 and falling, no overshoot. | uu T7 (shown only for n_F = all) |
| B5 (not run) | Shrinking does not help F/oracle_ut: the target already fixes the end point, and shrinking only adds the retain-accuracy cost. | toy: with the right target the start matters little |

## Comparing the settings (same D, same n_F)

| # | Prediction | Basis |
|---|---|---|
| C1 | The untraining target is much smaller in setting 2: A(D) and A(D minus F) differ little on test images, while in setting 1 A(D) and A(R) differ by a whole class. | the class is shared structure; random images are not |
| C2 | Shrinking helps setting 1 (removing a class) and hurts setting 2 (removing random images), at the same c and n_F. | toy: unlearning and untraining want opposite things from rescaling |

## Growing the weights (c > 1; added 7 December, before the round)

c > 1 multiplies the outputs by about c^2 (100 at c = 10) and slows every convolution relative to its size by c^2: the
toy model's large-initialisation (lazy) side, where fine-tuning moves the weights little.

| # | Prediction | Basis |
|---|---|---|
| D1 | Setting 1: growing makes unlearning harder. With R, A_f stays at least as high as at c = 1; with F/ybar it still reaches about 0 (the head alone can do it), but the stage-4 probe stays at A(D)'s value. | toy: lazy fine-tuning changes the features least |
| D2 | Setting 2: growing does not help untraining. R still does nothing; F/oracle_ut converges more slowly than at c = 1, because the outputs start far from every target. | toy: in the lazy limit forget-to-zero untrains in function space, but here every output starts c^2 too large |
| D3 | At c = 5 and 10 the loss starts about c^4 times higher; some runs may diverge at lr 1e-3 (the run is then marked diverged and kept in the table). Retain accuracy at a fixed budget falls with c on this side as well. | the loss is quadratic in the outputs |

## Relearning (setting 1; every attack step mixes a horse batch and a retain batch)

| # | Prediction | Basis |
|---|---|---|
| R1 | After the same attack, every unlearned model sits between the two references in A_f: below A(D) attacked, above A(R) attacked (except possibly R at the smallest c). | toy |
| R2 | R at c <= 0.25 relearns about as slowly as A(R) for small n_RL (10 to 100), and falls behind A(R) at large n_RL. | toy: strong shrinking tracks A(R) for small attacks |
| R3 | With a forget term, A_f after the attack is close to the unshrunk value at c = 0.5 and improves only at c <= 0.25. | toy: moderate shrinking adds little once there is a forget term |
| R4 | Models whose features still separate horses (probe near 0.96) relearn fastest: relearning speed tracks the probe, not A_f before the attack. | uu: hidden, not removed |
| R5 | Growing (c > 1) relearns fastest, at least as fast as A(D) itself. | toy: lazy fine-tuning leaves the pretrained solution in place |
