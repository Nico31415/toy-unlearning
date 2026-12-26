# toy_transfer_r18: minimal ResNet-18 test of the toy model's (s, w, target) predictions with full learning dynamics.
# Predictions: rounds/toy_transfer_r18_predictions.md
# Reuses mseaug_uu's pretraining family (exp=mix-7-1, 3000 horses) when present on blackwell.
ROOT=data/cifar_unlearning/mseaug_toy_r18
OLD=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 3000"
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 5000 --ph_curve_points 36 $BN"
RS="--ph_arms full --ph_rs_mode all --ph_c 0.1 0.3 1 3"
NS="--ph_nF 300 3000"
ns=$(echo $SEEDS | wc -w)

# Stage 1: pretraining family A(D)=A(3000), A(R)=A(0), A(D\F)=A(2700)
FAM_ROOT=$ROOT; DEP=()
if [[ -d $OLD/family/exp=mix-7-1 ]]; then
  FAM_ROOT=$OLD
  echo "toy_transfer_r18: reading family from $OLD"
else
  submit --array=0-$((3 * ns - 1)) $L family $A --exps mix-7-1 --seeds $SEEDS --fam_npools 0 2700 3000
  DEP=(--dependency=afterok:$LAST)
fi

# Stage 2: retain-only (R, w=0), uniform target (ybar, w in {0.1, 0.5}), oracle target (oracle, w in {0.1, 0.5})
submit --array=0-$((2 * ns - 1)) ${DEP[@]+"${DEP[@]}"} $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F R $NS --ph_targets ybar oracle --ph_ws 0.1 0.5 $RS $DYN
P1=$LAST

# Stage 3: retain-mixed relearning attack across sample sizes n_RL in {10, 30, 100, 300, 1000} (full curve to 1000 steps)
if [[ "${RELEARN:-1}" == "1" ]]; then
  submit --array=0-$((ns - 1)) --dependency=afterok:$P1 $L phase_relearn $A --family_root $FAM_ROOT --exps mix-7-1 \
    --seeds $SEEDS --nfulls 3000 --ph_nRL 10 30 100 300 1000 --ph_attack_retain true $RL
fi
