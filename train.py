"""Train one algorithm on the dispatch env.  e.g.  python train.py --algo qmix --seed 0"""
import argparse, json, os, time
import numpy as np, torch

from marl.common import set_seed, make_env, env_config, evaluate, CSVLogger
from marl.algos.qlearning import QLearner
from marl.algos.mappo import MAPPO

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["iql", "vdn", "qmix", "mappo"], default="qmix")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--episodes", type=int, default=1500)
p.add_argument("--n_agents", type=int, default=3)
p.add_argument("--grid", type=int, default=8)
p.add_argument("--max_incidents", type=int, default=4)
p.add_argument("--ep_len", type=int, default=100)
p.add_argument("--eval_every", type=int, default=50)
p.add_argument("--eval_episodes", type=int, default=20)
p.add_argument("--target_every", type=int, default=None,
               help="Q-learners: gradient updates between target-network syncs "
                    "(default 200 for iql/vdn, 2000 for qmix; qmix diverges at 200)")
p.add_argument("--rollout_episodes", type=int, default=8, help="MAPPO: episodes per PPO update")
p.add_argument("--tag", default="", help="suffix for output names, e.g. _nocoll (used by evaluate/plot --tag)")
# ablation switches
p.add_argument("--collision_penalty", type=float, default=0.1, help="0 = no collision penalty")
p.add_argument("--waiting_cost", type=float, default=0.01, help="0 = no waiting cost")
p.add_argument("--shaping", type=float, default=0.0,
               help="progress bonus per cell of distance gained towards an open incident (x priority); 0 = off. "
                    "Used for training only: logged/evaluated returns exclude it")
p.add_argument("--sort_obs", action="store_true",
               help="observation: incidents ordered nearest-first per agent, plus an explicit distance feature")
p.add_argument("--no_teammates", action="store_true", help="hide teammate positions from observations")
p.add_argument("--no_agent_id", action="store_true", help="do not append one-hot agent id to the network input")
args = p.parse_args()

torch.set_num_threads(1)
set_seed(args.seed)
env = make_env(args, seed=args.seed)
nA = env.n_actions
if args.algo == "mappo":
    agent = MAPPO(args.n_agents, env.obs_dim, env.state_dim, nA, use_id=not args.no_agent_id)
else:
    # one update per env step => 200 updates is only ~2 episodes. IQL/VDN tolerate that, but QMIX's mixer
    # (state-dependent bias fed back through its own bootstrapped target) diverges: Q_tot reached >1e4 vs
    # true returns of order 10. A slower target sync keeps it bounded.
    target_every = args.target_every or (2000 if args.algo == "qmix" else 200)
    agent = QLearner(args.algo, args.n_agents, env.obs_dim, env.state_dim, nA, target_every=target_every,
                     eps_decay_steps=int(0.6 * args.episodes * args.ep_len), use_id=not args.no_agent_id)
name = f"{args.algo}{args.tag}_n{args.n_agents}_s{args.seed}"
log = CSVLogger(f"results/{name}.csv")
env_fn = lambda s: make_env(args, seed=s)
t0, train_ret = time.time(), []

for ep in range(1, args.episodes + 1):
    obs, state = env.reset(); done, ret = False, 0.0
    while not done:
        if args.algo == "mappo":
            a, logp, v = agent.act(obs, state, explore=True)
            obs2, state2, r, done, info = env.step(a)
            agent.store(obs, state, a, logp, r, done, v)
        else:
            a = agent.act(obs, explore=True)
            obs2, state2, r, done, info = env.step(a)
            agent.store(obs, state, a, r, obs2, state2, done)
            agent.update()
        obs, state, ret = obs2, state2, ret + info["task_reward"]
    train_ret.append(ret)
    if args.algo == "mappo" and ep % args.rollout_episodes == 0:
        agent.update()
    if ep % args.eval_every == 0:
        m = evaluate(env_fn, lambda e, o: agent.act(o), args.eval_episodes)
        row = dict(episode=ep, train_return=float(np.mean(train_ret[-args.eval_every:])),
                   eval_return=m["return"], **{k: v for k, v in m.items() if k != "return"},
                   time=round(time.time() - t0, 1))
        if args.algo != "mappo":
            row["epsilon"] = round(agent.epsilon, 3)
        log.log(row)
        print(f"[{name}] ep {ep:5d}  eval_ret {m['return']:7.2f}  resolve {m['resolve_rate']:.2f}  "
              f"coll {m['collisions']:.1f}  ({row['time']}s)", flush=True)

os.makedirs("results/models", exist_ok=True)
torch.save(agent.state_dict(), f"results/models/{name}.pt")
# the config lets evaluate.py / demo_gif.py rebuild exactly the env and network this model was trained with
json.dump(dict(algo=args.algo, use_id=not args.no_agent_id, **env_config(args)),
          open(f"results/models/{name}.json", "w"), indent=2)
