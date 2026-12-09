# DLN unlearning grid

`grid.py` simulates gradient flow (Euler, dt = 0.04) on a diagonal linear network, beta = u*u - v*v, with rich initialisation k = 1e-3, D = 200, 24 seeds. The model, data and metrics are defined in the docstring. Run: `python grid.py --task i --out DIR` (`--list` shows the 72 conditions).

**Pretraining conditions (72 files)**
- alpha_PT: 0.1, 0.3, 0.5, 1, 2, 4. alpha_PT = 1 (alpha_PT·D samples = D features) is the interpolation peak: with sigma^2 = 0.5 converged, A(𝒟) has E_f ≈ 2.6. alpha_PT = 2 and 4 sit past it.
- t_PT: 2, 8, 32, 128. Train error on R is 0.25–0.9 at t = 2 and about 0 by t = 60 for every alpha.
- sigma^2: 0, 0.1, 0.5. Label-noise variance relative to the clean label variance; the same for retain and forget samples.

**Fine-tuning configurations (1280 per file)**, all starting from s·A(D):
- w = mu_f/(|mu_r|+|mu_f|): -1, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1. The forget target is g = 0 for w ≥ 0 and g = y for w < 0.
- p = |F|/(|F|+|R'|): 0.1, 0.3, 0.5, all
- n_F/|F_full|: 0.1, 0.3, 0.6, 1
- s: 0.01, 0.1, 0.3, 1, 3
- goal:
  - untrain: R' is drawn from 𝒟∖F; the reference is A(𝒟∖F).
  - unlearn: R' is drawn from R; the reference is A(R).
- Fine-tuning runs to T_FT = 32, with 36 log-spaced records.

**File `cond_a{alpha}_t{tPT}_s{sigma2}.npz`**
| key | shape | content |
|---|---|---|
| cfg, cfg_keys | [1280, 8] | w, p, share, n_F, n_Rp, p_actual, s, goal (strings) |
| mean, se, median | [1280, 7, 36] | over seeds, for E_f, E_r, err_F, err_rest, err_R, d_ul, d_ut, at times ft_times |
| final | [24, 1280, 7] | per-seed value at T_FT |
| diverged, t_div | [1280], [24, 1280] | fraction diverged; per-seed divergence time (inf if never) |
| pt_mean, pt_se | [12, 33] | pretraining curves of A(𝒟) for pt_metrics, at pt_times |
| ref_E_f, ref_E_r, ref_err_R, ref_err_Ffull | [24, 6] | columns A(𝒟), A(R), A(𝒟∖F) for share 0.1, 0.3, 0.6, 1 |
| theta_pre, beta_AR, beta_ADF, beta_star | per seed | pretrained weights (mirror coordinate), references, teacher |

**Notes**
- err_rest is NaN at share 1, because F_full∖F is empty.
- At share 1, untrain and unlearn coincide.
- Means at time t are over the runs still finite at t. Ascent (w < 0) diverges in finite time, with median t_div of about 2.5 at w = -1 and about 5 at w = -0.5.
