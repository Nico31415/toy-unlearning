# toy_transfer_r18_ce: minimal ResNet-18 CE counterpart of toy_transfer_r18.sh.
# Same grid (n_F, c, w, targets, n_RL) and full learning dynamics, with cross-entropy loss (pt_lr=0.1, ul/rl_lr=1e-3).
ROOT=data/cifar_unlearning/ceaug_toy_r18
source experiments/cifar_unlearning/rounds/_phase.sh
A="--loss ce --augment --pt_lr 0.1 --pt_epochs 100 --out_root $ROOT --n_probe 1000 --n_forget 3000"
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 5000 --ph_curve_points 36 $BN"
RS="--ph_arms full --ph_rs_mode all --ph_c 0.1 0.3 1 3"
NS="--ph_nF 300 3000"
ns=$(echo $SEEDS | wc -w)

# Stage 1: CE pretraining family A(D)=A(3000), A(R)=A(0), A(D\F)=A(2700)
submit --array=0-$((3 * ns - 1)) $L family $A --exps mix-7-1 --seeds $SEEDS --fam_npools 0 2700 3000
DEP=(--dependency=afterok:$LAST)

# Stage 2: retain-only (R, w=0), uniform target (ybar, w in {0.1, 0.5}), oracle softmax target (oracle, w in {0.1, 0.5})
submit --array=0-$((2 * ns - 1)) "${DEP[@]}" $L phase $A --family_root $ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F R $NS --ph_targets ybar oracle --ph_ws 0.1 0.5 $RS $DYN
P1=$LAST

# Stage 3: retain-mixed relearning attack across sample sizes n_RL in {10, 30, 100, 300, 1000} (full curve to 1000 steps)
if [[ "${RELEARN:-1}" == "1" ]]; then
  submit --array=0-$((ns - 1)) --dependency=afterok:$P1 $L phase_relearn $A --family_root $ROOT --exps mix-7-1 \
    --seeds $SEEDS --nfulls 3000 --ph_nRL 10 30 100 300 1000 --ph_attack_retain true $RL
fi
