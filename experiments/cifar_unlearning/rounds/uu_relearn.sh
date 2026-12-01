# uu_relearn: the relearning attacks of the uu round again, with retain data in the attack (needs uu).
# The first attack trained on horse images only. With one forget class that is degenerate: every network, even one
# trained from scratch, answers "horse" for every input within 50 steps (forget accuracy 1, retain accuracy 0).
# Here every attack step takes a batch of horse images (the first n_RL of the attack pool, never trained on) and a
# batch of retain images, both with true labels, for 1000 steps. The curve records forget and retain accuracy
# together, so "relearned" means the class is back while the other nine are still classified.
# Attacked: every saved stage-2 model of setting 1 (mix-7-1), A(L_full - n_S), A(0) and a fresh network.
# Results: phase_relearn_mix.csv. About 2 GPU-hours per seed.
ROOT=data/cifar_unlearning/mseaug_uu
source experiments/cifar_unlearning/rounds/_phase.sh
A="$A --n_probe 1000 --n_forget 4500"
ns=$(echo $SEEDS | wc -w)
submit --array=0-$((ns - 1)) $L phase_relearn $A --exps mix-7-1 --seeds $SEEDS --Lfulls 3000 \
  --ph_nRL 10 30 100 300 1000 --ph_attack_retain true $RL
