# Multi-Agent RL for Collaborative Decision Support (SIH26176)

Cooperative responders learn to dispatch themselves to prioritised incidents on a grid.
Critical incidents (priority 3) need **two** responders at once, so coordination is required.

## Layout
```
marl/envs/dispatch_env.py   custom environment (shared team reward, partial observations, global state)
marl/algos/qlearning.py     IQL, VDN, QMIX (parameter sharing, double-Q, replay)
marl/algos/mappo.py         MAPPO (shared actor, centralised critic, GAE)
marl/baselines.py           random and greedy-nearest reference policies
train.py                    train one algorithm/seed -> results/<name>.csv + results/models/<name>.pt
evaluate.py                 baselines vs trained models -> results/comparison_n<N>.csv
plot_results.py             mean +/- std learning curves -> results/curves_n<N>.png
scripts/demo_gif.py         GIF of a trained policy
scripts/run_all.sh          full sweep (4 algos x 3 seeds, then 5-agent scalability)
scripts/sanity_simple_spread.py   optional PettingZoo check
docs/report_outline.md      report skeleton
```

## Quick start
```bash
pip install -r requirements.txt
python train.py --algo mappo --episodes 1000      # ~90 s on CPU
python train.py --algo qmix  --episodes 1500      # ~10 min on CPU (update every env step)
python evaluate.py --n_agents 3
python plot_results.py --n_agents 3
python scripts/demo_gif.py --algo qmix
bash scripts/run_all.sh                           # everything
```
Useful flags: `--n_agents`, `--grid`, `--max_incidents`, `--ep_len`, `--seed`, `--tag` (for ablations).

## Environment summary
- Actions (discrete, 5): stay, up, down, left, right.
- Observation per agent: own position, every incident slot relative to the agent
  (active, dx, dy, priority, agents needed, time left), relative positions of teammates.
- Global state (critic / mixer only): all agent positions + all incident slots.
- Team reward: +priority on resolve, -0.5*priority on expiry, -0.01*open priority per step,
  -0.1 per collision (agents sharing a cell with no incident there).
- Metrics: return, resolve rate, expired, collisions, response time, resolved priority value.

## Status and honest notes
- Smoke-tested: all four algorithms run end to end. A 1000-episode MAPPO run improved
  from about -11 to about -2 return (random baseline is about -8), but it had **not converged**.
- The greedy-nearest baseline resolves about 99% of incidents (return about +8 to +10) yet causes 200+
  collisions per episode because all agents chase the same target. Learned policies should aim to
  match its resolve rate while cutting collisions. Expect to need the full episode budget and some
  tuning (learning rate, epsilon schedule, reward weights) to get there.
- Full multi-seed results have **not** been produced yet; run `scripts/run_all.sh`.

## Suggested ablations (use `--tag`)
1. Independent (IQL) vs mixed (VDN/QMIX) vs actor-critic (MAPPO)
2. Remove the agent-id input / separate networks vs parameter sharing
3. Reward variants: no collision penalty, no waiting cost
4. Scalability: `--n_agents 3, 5, 8`
5. Remove teammate positions from observations (communication ablation)
