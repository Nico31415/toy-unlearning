# uu2: unlearning a class against untraining random images, on the SAME pretraining data, rescaling every parameter.
# Predictions: rounds/uu2_predictions.md (written before the round). Changes from uu:
#   - both settings pretrain on the same 48,000 images D (45,000 non-horse + 3000 horses; 1000 horses held out for
#     probes and 1000 for attacks, as before). They differ only in which 3000 images of D are the forget pool F_full:
#       setting 1, mix-7-1  the 3000 horses (the class)
#       setting 2, rand-7   3000 images of D drawn stratified from all ten classes (300 per class, horses included)
#   - the same forget-set sizes in both: n_F in {100, 300, 1000, 3000}
#   - rescaling: every parameter times c (mode all, Anguita et al.'s c_FT), c in {0.125, 0.25, 0.35, 0.5, 1, 1.5, 2,
#     5, 10}: shrinking and growing; no logit-only rescaling
#   - setting 2's oracle target is oracle_ut: the untraining reference A(D minus F)'s own outputs, for every n_F
#   - relearning attacks (setting 1) mix a retain batch into every step (the uu_relearn fix)
# Setting 1's pretraining family is identical to uu's (same split, same recipe), so it is read from uu's root when it
# is there (--family_root) and trained here otherwise. Setting 2's family is trained here.
ROOT=data/cifar_unlearning/mseaug_uu2
OLD=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 3000"
# 5000 fine-tuning steps (uu had 3000): enough to see whether accuracy on the retained classes recovers after shrinking
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 5000 --ph_curve_points 36 $BN"
RS="--ph_arms full --ph_rs_mode all --ph_c 0.125 0.25 0.35 0.5 1 1.5 2 5 10"
NS="--ph_nF 100 300 1000 3000"
ns=$(echo $SEEDS | wc -w)

# pretraining families: A(D) = A(3000), A(R) = A(0) and A(D minus F) = A(3000 - n_F) for every n_F
FAM1_ROOT=$ROOT; DEP1=()
if [[ -d $OLD/family/exp=mix-7-1 ]]; then
  FAM1_ROOT=$OLD
  echo "uu2: setting 1 family read from $OLD"
else
  submit --array=0-$((5 * ns - 1)) $L family $A --exps mix-7-1 --seeds $SEEDS --fam_npools 0 2000 2700 2900 3000
  DEP1=(--dependency=afterok:$LAST)
fi
submit --array=0-$((5 * ns - 1)) $L family $A --exps rand-7 --seeds $SEEDS --fam_npools 0 2000 2700 2900 3000
FAM2=$LAST

# setting 1: unlearning the horse class. Losses: R, F with the uniform target, F with the signed loss.
submit --array=0-$((2 * ns - 1)) ${DEP1[@]+"${DEP1[@]}"} $L phase $A --family_root $FAM1_ROOT --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --methods F R $NS --ph_targets ybar neg $RS $DYN
P1=$LAST

# setting 2: untraining 3000 random images. Losses: R, F with the uniform target, F with the reference's outputs.
submit --array=0-$((2 * ns - 1)) --dependency=afterok:$FAM2 $L phase $A --exps rand-7 --seeds $SEEDS \
  --nfulls 3000 --methods F R $NS --ph_targets ybar oracle_ut $RS $DYN

# relearning attacks on every setting-1 model, its references and a fresh network: horse + retain batches, 1000 steps.
# RELEARN=0 skips them (unlearning only); running the round again later with RELEARN=1 adds them, since every finished
# run is skipped.
if [[ "${RELEARN:-1}" == "1" ]]; then
  submit --array=0-$((ns - 1)) --dependency=afterok:$P1 $L phase_relearn $A --family_root $FAM1_ROOT --exps mix-7-1 \
    --seeds $SEEDS --nfulls 3000 --ph_nRL 10 30 100 300 1000 --ph_attack_retain true $RL
fi
