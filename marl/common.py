import csv, os, random
import numpy as np
import torch

from marl.envs.dispatch_env import DispatchEnv


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


ENV_KEYS = ("grid", "n_agents", "max_incidents", "ep_len", "collision_penalty", "waiting_cost", "no_teammates", "shaping", "sort_obs")


def env_config(args):
    """Env-defining settings from an argparse namespace or dict (missing keys fall back to env defaults)."""
    d = args if isinstance(args, dict) else vars(args)
    return {k: d[k] for k in ENV_KEYS if k in d}


def make_env(args, seed=None):
    return DispatchEnv(**env_config(args), seed=seed)


def agent_inputs(obs, use_id=True):
    """Append a one-hot agent id so parameter-shared networks can specialise. obs: [..., n, od]
    use_id=False (ablation) returns the observation unchanged."""
    if not use_id:
        return obs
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
            obs, _, r, done, info = env.step(act_fn(env, obs)); ret += info.get("task_reward", r)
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
