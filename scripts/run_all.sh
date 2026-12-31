#!/usr/bin/env bash
# Full experiment sweep: 4 algorithms x 3 seeds (3 agents), then scalability (5 agents, 1 seed).
# Optional: EXTRA="--sort_obs --shaping 0.2" TAG=_best bash scripts/run_all.sh
#   EXTRA = extra train.py flags, TAG = suffix that keeps these results separate (evaluate/plot get --tag too)
set -e
EXTRA=${EXTRA:-}
TAG=${TAG:-}
for seed in 0 1 2; do
  for algo in iql vdn qmix mappo; do
    python train.py --algo $algo --seed $seed --n_agents 3 --tag "$TAG" $EXTRA &
  done
  wait
done
python evaluate.py --n_agents 3 --tag "$TAG" && python plot_results.py --n_agents 3 --tag "$TAG"
for algo in iql vdn qmix mappo; do python train.py --algo $algo --seed 0 --n_agents 5 --tag "$TAG" $EXTRA & done; wait
python evaluate.py --n_agents 5 --tag "$TAG" && python plot_results.py --n_agents 5 --tag "$TAG"
