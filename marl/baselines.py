"""Non-learning reference policies (act_fn signature: (env, obs) -> actions)."""
import numpy as np


def make_random(seed=0):
    rng = np.random.default_rng(seed)
    return lambda env, obs: rng.integers(0, 5, size=env.n_agents)


def _step_toward(delta):
    if delta[0] == 0 and delta[1] == 0:
        return 0
    if abs(delta[0]) >= abs(delta[1]):
        return 4 if delta[0] > 0 else 3
    return 2 if delta[1] > 0 else 1


def greedy(env, obs):
    """Each agent independently heads for its nearest open incident (no coordination)."""
    idx = np.where(env.active)[0]
    if len(idx) == 0:
        return np.zeros(env.n_agents, dtype=int)
    out = []
    for a in range(env.n_agents):
        d = np.abs(env.pos[idx] - env.apos[a]).sum(1)
        out.append(_step_toward(env.pos[idx[d.argmin()]] - env.apos[a]))
    return np.array(out)
