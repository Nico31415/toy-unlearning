# toy_transfer_r18_sweep: follow-up fine c sweep (0.15, 0.2, 0.5) + small n_F sweep (10, 30, 100) for MSE.
# Appends to data/cifar_unlearning/mseaug_toy_r18, reusing all existing checkpoints and family root.
ROOT=data/cifar_unlearning/mseaug_toy_r18
OLD=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 3000"
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 5000 --ph_curve_points 36 $BN"
ns=$(echo $SEEDS | wc -w)

FAM_ROOT=$ROOT
if [[ -d $OLD/family/exp=mix-7-1 ]]; then
  FAM_ROOT=$OLD
  echo "toy_transfer_r18_sweep: using family root $OLD"
fi
A_FAM="${A/--out_root $ROOT/--out_root $FAM_ROOT}"

# Stage 1 (for Sweep B): extra pretraining family members A(2900), A(2970), A(2990)
submit --array=0-$((3 * ns - 1)) $L family $A_FAM --exps mix-7-1 --seeds $SEEDS --fam_npools 2900 2970 2990
FAM=$LAST

# Sweep A: fine c in {0.15, 0.2, 0.5} at n_F=3000 (starts immediately; A(3000) & A(0) already exist)
submit --array=0-$((ns - 1)) $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F --ph_nF 3000 --ph_targets oracle --ph_ws 0.5 --ph_arms full --ph_rs_mode all --ph_c 0.15 0.2 0.5 $DYN
PA1=$LAST
submit --array=0-$((ns - 1)) $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F --ph_nF 3000 --ph_targets ybar --ph_ws 0.1 --ph_arms full --ph_rs_mode all --ph_c 0.15 0.2 0.5 $DYN
PA2=$LAST
submit --array=0-$((ns - 1)) $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods R --ph_nF 3000 --ph_arms full --ph_rs_mode all --ph_c 0.15 0.2 0.5 $DYN
PA3=$LAST

# Sweep B: small n_F in {10, 30, 100} at c in {0.3, 1, 3} (waits for FAM)
submit --array=0-$((ns - 1)) --dependency=afterok:$FAM $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F --ph_nF 10 30 100 --ph_targets oracle --ph_ws 0.5 --ph_arms full --ph_rs_mode all --ph_c 0.3 1 3 $DYN
PB1=$LAST
submit --array=0-$((ns - 1)) --dependency=afterok:$FAM $L phase $A --family_root $FAM_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F --ph_nF 10 30 100 --ph_targets ybar --ph_ws 0.1 --ph_arms full --ph_rs_mode all --ph_c 0.3 1 3 $DYN
PB2=$LAST

# Stage 3: retain-mixed relearning attack on all newly added checkpoints (skips existing)
if [[ "${RELEARN:-1}" == "1" ]]; then
  submit --array=0-$((ns - 1)) --dependency=afterok:$PA1:$PA2:$PA3:$PB1:$PB2 $L phase_relearn $A --family_root $FAM_ROOT --exps mix-7-1 \
    --seeds $SEEDS --nfulls 3000 --ph_nRL 10 30 100 300 1000 --ph_attack_retain true $RL
fi
