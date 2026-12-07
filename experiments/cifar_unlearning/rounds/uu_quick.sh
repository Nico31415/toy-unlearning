# Quick version of uu.sh (read that file for the design): seed 0, two forget-set sizes per setting, target ybar,
# S in {1, 0.1} (function) and c = 0.25 (all), relearning with 10 and 1000 images. About 2 GPU-hours.
# Same root and settings as uu.sh, so the full round skips everything done here.
ROOT=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 4500"
DYN="--ul_stop_rule none --ul_lr 1e-3 --ul_eval_every 100 --ul_max_steps 3000 --ph_curve_points 30 $BN"

submit --array=0-2 $L family $A --exps mix-7-1 --seeds 0 --fam_npools 0 2700 3000
FAM1=$LAST
submit --array=0-2 $L family $A --exps mix-7-0 --seeds 0 --fam_npools 0 4050 4500
FAM2=$LAST

submit --array=0-1 --dependency=afterok:$FAM1 $L phase $A --exps mix-7-1 --seeds 0 --nfulls 3000 \
  --methods F R --ph_nF 300 3000 --ph_targets ybar --ph_arms full --ph_rs_mode function --ph_c 1 0.1 $DYN
P1=$LAST
submit --array=0-1 --dependency=afterok:$FAM1 $L phase $A --exps mix-7-1 --seeds 0 --nfulls 3000 \
  --methods F R --ph_nF 300 3000 --ph_targets ybar --ph_arms full --ph_rs_mode all --ph_c 0.25 $DYN
P1ALL=$LAST

submit --array=0-1 --dependency=afterok:$FAM2 $L phase $A --exps mix-7-0 --seeds 0 --nfulls 4500 \
  --methods F R --ph_nF 450 4500 --ph_targets ybar --ph_arms full --ph_rs_mode function --ph_c 1 0.1 $DYN

submit --array=0-0 --dependency=afterok:$P1:$P1ALL $L phase_relearn $A --exps mix-7-1 --seeds 0 \
  --nfulls 3000 --ph_nRL 10 1000 $RL
