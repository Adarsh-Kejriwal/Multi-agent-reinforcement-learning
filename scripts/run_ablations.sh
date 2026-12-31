#!/usr/bin/env bash
# Ablations from the README (3 seeds each). Usage: ALGO=mappo bash scripts/run_ablations.sh   (ALGO=qmix etc. also works)
# Each variant writes results/<algo><tag>_n3_s<seed>.* ; compare with:  python evaluate.py --tag <tag>
set -e
ALGO=${ALGO:-mappo}
EPISODES=${EPISODES:-1000}
run() {  # run <tag> <extra flags...>
  tag=$1; shift
  for seed in 0 1 2; do python train.py --algo $ALGO --seed $seed --episodes $EPISODES --tag "$tag" "$@" & done
  wait
  python evaluate.py --n_agents 3 --tag "$tag" && python plot_results.py --n_agents 3 --tag "$tag"
}
run _noid      --no_agent_id                 # no agent-id input (shared net cannot specialise)
run _nocoll    --collision_penalty 0         # no collision penalty
run _nowait    --waiting_cost 0              # no waiting cost
run _shape      --shaping 0.2                 # progress bonus (reward shaping); returns stay comparable
run _sortobs    --sort_obs                    # sorted observation with distances
run _best      --sort_obs --shaping 0.2      # both improvements
run _noteam    --no_teammates                # no teammate positions (communication ablation)
