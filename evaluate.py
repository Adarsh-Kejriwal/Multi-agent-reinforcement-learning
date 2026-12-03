"""Compare baselines + trained models.
Usage: python evaluate.py --n_agents 3 [--episodes 50] [--tag _nocoll]

Each model is evaluated in the environment it was trained in (read from its results/models/<name>.json);
older models without a json fall back to the CLI settings. Baselines run in the same environment as the
first model found, or the CLI settings if there is none."""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch

from marl.common import make_env, evaluate, agent_inputs
from marl import baselines
from marl.algos.qlearning import AgentQNet
from marl.algos.mappo import mlp

p = argparse.ArgumentParser()
p.add_argument("--n_agents", type=int, default=3)
p.add_argument("--grid", type=int, default=8)
p.add_argument("--max_incidents", type=int, default=4)
p.add_argument("--ep_len", type=int, default=100)
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--tag", default="", help="evaluate runs trained with the same --tag")
args = p.parse_args()
cli_cfg = dict(grid=args.grid, n_agents=args.n_agents, max_incidents=args.max_incidents, ep_len=args.ep_len)


def model_paths(algo):
    return sorted(glob.glob(f"results/models/{algo}{args.tag}_n{args.n_agents}_s*.pt"))


def model_cfg(path):
    j = path[:-3] + ".json"
    cfg = dict(cli_cfg, use_id=True)
    if os.path.exists(j):
        cfg.update(json.load(open(j)))
    return cfg


def env_cfg(cfg):
    return {k: v for k, v in cfg.items() if k not in ("algo", "use_id")}


def load_policy(path, algo, cfg):
    sd = torch.load(path)
    e0 = make_env(env_cfg(cfg), seed=0)
    in_dim = e0.obs_dim + (cfg["n_agents"] if cfg["use_id"] else 0)
    if algo == "mappo":
        net = mlp(in_dim, e0.n_actions); net.load_state_dict(sd["actor"])
    else:
        net = AgentQNet(in_dim, e0.n_actions); net.load_state_dict(sd["q"])
    return lambda env, obs: net(torch.as_tensor(agent_inputs(obs, cfg["use_id"]))).argmax(-1).detach().numpy()


ALGOS = ["iql", "vdn", "qmix", "mappo"]
first = next((model_paths(a)[0] for a in ALGOS if model_paths(a)), None)
base_cfg = env_cfg(model_cfg(first)) if first else cli_cfg
base_env_fn = lambda s: make_env(base_cfg, seed=s)
rows = {"random": evaluate(base_env_fn, baselines.make_random(), args.episodes),
        "greedy-nearest": evaluate(base_env_fn, baselines.greedy, args.episodes)}

for algo in ALGOS:
    per_seed = []
    for path in model_paths(algo):
        cfg = model_cfg(path)
        env_fn = lambda s, c=env_cfg(cfg): make_env(c, seed=s)
        per_seed.append(evaluate(env_fn, load_policy(path, algo, cfg), args.episodes))
    if per_seed:
        rows[algo] = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}
        rows[algo]["return_std_over_seeds"] = float(np.std([m["return"] for m in per_seed]))
        rows[algo]["n_seeds"] = len(per_seed)

df = pd.DataFrame(rows).T.round(3)
print(df.to_string())
os.makedirs("results", exist_ok=True)
df.to_csv(f"results/comparison{args.tag}_n{args.n_agents}.csv")
