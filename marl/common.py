import csv, os, random
import numpy as np
import torch

from marl.envs.dispatch_env import DispatchEnv


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def make_env(args, seed=None):
    return DispatchEnv(grid=args.grid, n_agents=args.n_agents, max_incidents=args.max_incidents,
                       ep_len=args.ep_len, seed=seed)


def agent_inputs(obs):
    """Append a one-hot agent id so parameter-shared networks can specialise. obs: [..., n, od]"""
    n = obs.shape[-2]
    eye = np.broadcast_to(np.eye(n, dtype=np.float32), obs.shape[:-1] + (n,))
    return np.concatenate([obs, eye], axis=-1)


def evaluate(env_fn, act_fn, episodes=20, seed0=10_000):
    """act_fn(env, obs[n,od]) -> actions[n]. Returns dict of mean metrics over episodes."""
    rows = []
    for ep in range(episodes):
        env = env_fn(seed0 + ep)
        obs, _ = env.reset(); done, ret = False, 0.0
        while not done:
            obs, _, r, done, _ = env.step(act_fn(env, obs)); ret += r
        m = env.episode_metrics(); m["return"] = ret; rows.append(m)
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


class CSVLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f, self.w = open(path, "w", newline=""), None

    def log(self, row):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row)); self.w.writeheader()
        self.w.writerow(row); self.f.flush()
