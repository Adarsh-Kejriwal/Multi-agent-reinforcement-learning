"""Compare baselines + trained models. Usage: python evaluate.py --n_agents 3 [--episodes 50]"""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch

from marl.common import make_env, evaluate
from marl import baselines
from marl.algos.qlearning import AgentQNet
from marl.algos.mappo import mlp
from marl.common import agent_inputs

p = argparse.ArgumentParser()
p.add_argument("--n_agents", type=int, default=3)
p.add_argument("--grid", type=int, default=8)
p.add_argument("--max_incidents", type=int, default=4)
p.add_argument("--ep_len", type=int, default=100)
p.add_argument("--episodes", type=int, default=50)
args = p.parse_args()
env_fn = lambda s: make_env(args, seed=s)
e0 = env_fn(0)
rows = {"random": evaluate(env_fn, baselines.make_random(), args.episodes),
        "greedy-nearest": evaluate(env_fn, baselines.greedy, args.episodes)}

def load_policy(path, algo):
    sd = torch.load(path)
    if algo == "mappo":
        net = mlp(e0.obs_dim + args.n_agents, e0.n_actions); net.load_state_dict(sd["actor"])
    else:
        net = AgentQNet(e0.obs_dim + args.n_agents, e0.n_actions); net.load_state_dict(sd["q"])
    return lambda env, obs: net(torch.as_tensor(agent_inputs(obs))).argmax(-1).detach().numpy()

for algo in ["iql", "vdn", "qmix", "mappo"]:
    per_seed = []
    for path in sorted(glob.glob(f"results/models/{algo}_n{args.n_agents}_s*.pt")):
        per_seed.append(evaluate(env_fn, load_policy(path, algo), args.episodes))
    if per_seed:
        rows[algo] = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}
        rows[algo]["return_std_over_seeds"] = float(np.std([m["return"] for m in per_seed]))
        rows[algo]["n_seeds"] = len(per_seed)

df = pd.DataFrame(rows).T.round(3)
print(df.to_string())
os.makedirs("results", exist_ok=True)
df.to_csv(f"results/comparison_n{args.n_agents}.csv")
