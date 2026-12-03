#!/usr/bin/env bash
# Full experiment sweep: 4 algorithms x 3 seeds (3 agents), then scalability (5 agents, 1 seed).
set -e
for seed in 0 1 2; do
  for algo in iql vdn qmix mappo; do
    python train.py --algo $algo --seed $seed --n_agents 3 &
  done
  wait
done
python evaluate.py --n_agents 3 && python plot_results.py --n_agents 3
for algo in iql vdn qmix mappo; do python train.py --algo $algo --seed 0 --n_agents 5 & done; wait
python evaluate.py --n_agents 5 && python plot_results.py --n_agents 5
