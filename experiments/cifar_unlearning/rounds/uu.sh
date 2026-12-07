# uu: unlearning a class against untraining 10% of the data, with the dynamics of stage 2 and relearning attacks.
# The toy model's predictions for this round are in rounds/uu_predictions.md (written before any of it was run).
#
# Two settings in one root (mseaug_uu), same pipeline, same pretraining recipe ("perfect" pretraining: every image,
# trained to interpolation):
#   setting 1, mix-7-1  the forget pool is the horse class (3000 usable images; horses appear nowhere else).
#                       Unlearning reference: A(0), which never saw a horse. S is the last n_S of the pool.
#   setting 2, mix-7-0  the forget pool is 4500 iid images of the other nine classes: 10% of the training set
#                       (40,500 retain + 4,500). Untraining reference: A(L_full - n_S); n_S = 4500 removes all of it.
# Stage 2 runs a fixed budget (no stop rule) and records the light read-outs at 30 log-spaced steps
# (--ph_curve_points): test errors, the error on S's own images, membership AUC and the distances to both references.
# Every early-stopping rule can then be read off the curve afterwards.
#   losses      R (retain only), F with target ybar (the toy's zero target), F with target neg (the signed loss),
#               and in setting 2 also F with target oracle (the reference's own outputs on S)
#   rescaling   function: the logits times S (head only in a BatchNorm ResNet), S in {1, 0.3, 0.1, 0.03}
#               all: every parameter times c, the finetune_scaling of Lippl & Lindsey used in Anguita et al. (2026)
#               (logits scale roughly as c^2), c in {0.5, 0.25}
#   forget set  n_S in {100, 300, 1000, 3000} of 3000 (setting 1); {450, 1500, 4500} of 4500 (setting 2)
# Relearning (setting 1): every saved stage-2 model and the references, attacked with 10, 100 and 1000 horse images
# never trained on, 1000 steps each.
ROOT=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 4500"
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 3000 --ph_curve_points 30 $BN"
ns=$(echo $SEEDS | wc -w)

# pretraining families: A(L_full), A(0) and A(L_full - n_S) for every n_S
submit --array=0-$((5 * ns - 1)) $L family $A --exps mix-7-1 --seeds $SEEDS --fam_npools 0 2000 2700 2900 3000
FAM1=$LAST
submit --array=0-$((4 * ns - 1)) $L family $A --exps mix-7-0 --seeds $SEEDS --fam_npools 0 3000 4050 4500
FAM2=$LAST

# setting 1: unlearning a class
submit --array=0-$((2 * ns - 1)) --dependency=afterok:$FAM1 $L phase $A --exps mix-7-1 --seeds $SEEDS --nfulls 3000 \
  --methods F R --ph_nF 100 300 1000 3000 --ph_targets ybar neg --ph_arms full --ph_rs_mode function --ph_c 1 0.3 0.1 0.03 $DYN
P1=$LAST
submit --array=0-$((2 * ns - 1)) --dependency=afterok:$FAM1 $L phase $A --exps mix-7-1 --seeds $SEEDS --nfulls 3000 \
  --methods F R --ph_nF 100 300 1000 3000 --ph_targets ybar --ph_arms full --ph_rs_mode all --ph_c 0.5 0.25 $DYN
P1ALL=$LAST

# setting 2: untraining 10% of the data
submit --array=0-$((2 * ns - 1)) --dependency=afterok:$FAM2 $L phase $A --exps mix-7-0 --seeds $SEEDS --nfulls 4500 \
  --methods F R --ph_nF 450 1500 4500 --ph_targets ybar oracle --ph_arms full --ph_rs_mode function --ph_c 1 0.3 0.1 $DYN
submit --array=0-$((2 * ns - 1)) --dependency=afterok:$FAM2 $L phase $A --exps mix-7-0 --seeds $SEEDS --nfulls 4500 \
  --methods F R --ph_nF 450 1500 4500 --ph_targets ybar --ph_arms full --ph_rs_mode all --ph_c 0.5 $DYN

# relearning attacks on the class models (setting 1)
submit --array=0-$((ns - 1)) --dependency=afterok:$P1:$P1ALL $L phase_relearn $A --exps mix-7-1 --seeds $SEEDS \
  --nfulls 3000 --ph_nRL 10 100 1000 $RL
