# Pre-registered predictions: `toy_transfer_r18` (ResNet-18, CIFAR-10, MSE + aug)

Written before running `rounds/toy_transfer_r18.sh`.

## Setup
- **Model:** ResNet-18 (CIFAR stem), MSE + augmentation, 3 seeds (`0 1 2`).
- **Task:** `exp=mix-7-1` (unlearn 3000 horses from 48,000 CIFAR-10 images; $A(R) = A(0)$ never saw a horse).
- **Stage 2:** $n_F \in \{300, 3000\}$, rescaling `all` $c \in \{0.1, 0.3, 1, 3\}$, losses `R` ($w = 0$), `ybar` ($w \in \{0.1, 0.5\}$), `oracle` ($w \in \{0.1, 0.5\}$), 5000 steps, 36 log-spaced curve points (`A_f10`, `A_r`, `loss_f_test`, `loss_r_test`, `d_ul2`).
- **Stage 3:** retain-mixed relearning attack (`--ph_attack_retain true`), $n_{\mathrm{RL}} \in \{10, 30, 100, 300, 1000\}$, full curve up to 1000 steps.

## Predictions from the Diagonal-Network Theory
1. **Rescaling $c < 1$ (`0.1–0.3`) beats $c = 1$ and $c = 3$:** faster Stage-2 forgetting (`d_ul2` and `A_f10` drop earlier) and slower Stage-3 relearning; $c = 3$ degrades retain and/or recovers faster. *(Note: BatchNorm on ResNet-18 rescales effective conv LR by $1/c^2$; we will verify whether `vgg11_plain` confirms the pure scale effect afterwards.)*
2. **Retain-only (`R`, $w = 0$) is pure hiding:** shrinking lowers `A_f10`, but Stage-3 relearning recovers horse accuracy faster than `ybar` and $A(R)$, and penultimate linear probe stays high.
3. **Under `ybar` (uniform $1/K$, our $g_i = 0$ proxy):** small $w = 0.1$ preserves higher retain accuracy `A_r` than $w = 0.5$ (shared visual features between horse and deer/dog), while `ybar` trained to 5000 steps achieves stronger Stage-3 resistance than `R` and approaches/beats $A(R)$.
4. **Under `oracle` ($A(R)$'s logits):** $w = 0.5$ has minimal retain penalty compared to `ybar` ($w = 0.5$) and converges closer to $A(R)$ (`d_ul2` lower), while matching (rather than exceeding) $A(R)$'s Stage-3 relearning resistance.
