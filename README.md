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
scripts/run_ablations.sh    ablation sweep (agent id, collision penalty, waiting cost, teammate positions)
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
Useful flags: `--n_agents`, `--grid`, `--max_incidents`, `--ep_len`, `--seed`, `--tag`, `--target_every`.

Ablation flags (give each variant its own `--tag`; every trained model also saves a `.json` with its settings,
so `evaluate.py`, `plot_results.py` and `demo_gif.py` rebuild the right env/network when passed the same `--tag`):
```bash
python train.py --algo mappo --tag _nocoll --collision_penalty 0     # also: --waiting_cost 0
python train.py --algo mappo --tag _noid   --no_agent_id             # drop one-hot agent id
python train.py --algo mappo --tag _noteam --no_teammates            # hide teammate positions
python evaluate.py --n_agents 3 --tag _nocoll
python plot_results.py --n_agents 3 --tag _nocoll
```
Returns are only comparable between runs with the same reward settings.

## Environment summary
- Actions (discrete, 5): stay, up, down, left, right.
- Observation per agent: own position, every incident slot relative to the agent
  (active, dx, dy, priority, agents needed, time left), relative positions of teammates.
- Global state (critic / mixer only): all agent positions + all incident slots.
- Team reward: +priority on resolve, -0.5*priority on expiry, -0.01*open priority per step,
  -0.1 per collision (agents sharing a cell with no incident there).
- Metrics: return, resolve rate, expired, collisions, response time, resolved priority value.

## Status and honest notes
- **Fixed:** the collision penalty used to be charged when two agents jointly resolved a critical incident
  (the incident was already closed when collisions were checked), i.e. it penalised the coordination the task
  needs. Collisions are now judged against the incidents that were open when the agents arrived. Numbers from
  before this fix are not comparable (greedy return was about +10.7, now about +14.5).
- Smoke-tested: all four algorithms run end to end. A 1000-episode MAPPO run (seed 0) reaches only about
  -1 to -5 return and ~0.4-0.5 resolve rate (random is about -7 to -9), with very few collisions: it has
  **not converged** and mostly learned to avoid collisions rather than to chase incidents.
- The greedy-nearest baseline resolves about 99% of incidents (return about +14) yet causes about 170
  collisions per episode because all agents chase the same target and then stack on one cell. Learned policies
  should aim to match its resolve rate while cutting collisions. Expect to need the full episode budget and some
  tuning (learning rate, epsilon schedule, reward weights) to get there.
- **QMIX fix:** QMIX used to diverge (Q_tot above 1e4 while true returns are of order 10) because the target
  network was synced every 200 gradient updates, i.e. every ~2 episodes. `--target_every` now defaults to 2000
  for QMIX (200 for IQL/VDN, unchanged). In 650-episode diagnostic runs (1 seed, compressed schedule) QMIX now
  learns steadily (eval return about -5, resolve about 0.37) but is still behind VDN (about -1.8, resolve about 0.48);
  the full 1500-episode, 3-seed run is still needed to see where it ends up.
- Known simplification: the 100-step time limit is treated as a terminal state (no bootstrapping at the end).
- Full multi-seed results have **not** been produced yet; run `scripts/run_all.sh`.

## Suggested ablations (use `--tag`)
1. Independent (IQL) vs mixed (VDN/QMIX) vs actor-critic (MAPPO)
2. Remove the agent-id input (`--no_agent_id`). Separate per-agent networks are not implemented.
3. Reward variants: no collision penalty, no waiting cost (`--collision_penalty 0`, `--waiting_cost 0`)
4. Scalability: `--n_agents 3, 5, 8`
5. Remove teammate positions from observations (`--no_teammates`, communication ablation)

`bash scripts/run_ablations.sh` runs 2, 3 and 5 for one algorithm with 3 seeds (`ALGO=qmix` etc.).
