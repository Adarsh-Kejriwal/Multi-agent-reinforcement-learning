"""Collaborative Dispatch Environment (grid world).

Responders (agents) move on an N x N grid. Incidents appear at random cells with a
priority (1-3) and a time-to-live. Priority-3 (critical) incidents need TWO responders
on the cell at the same time, so agents must coordinate; priority 1-2 need one.

Reward is a single shared team reward (cooperative):
  + priority * resolve_bonus       when an incident is resolved
  - priority * expire_penalty      when an incident expires
  - waiting_cost * sum(priority)   per step for all open incidents
  - collision_penalty              per pair of agents sharing a cell with no incident there
                                   (incidents resolved this very step still count as 'there')

Optional progress bonus (shaping > 0, default off, used for TRAINING only):
  + shaping * priority * (d_before - d_after)   for every incident that is still open after the step,
    where d = mean Manhattan distance of the `need` closest agents to that incident. A step that brings the
    team closer to an open incident earns a small bonus; stepping back costs the same, so dithering nets zero
    and the bonus telescopes to at most shaping * priority * (starting distance) per incident. Only the agent(s)
    closest to an incident change its distance, so agents are not rewarded for crowding onto one target.
info["task_reward"] is the reward WITHOUT the bonus; evaluation and logged returns use it, so returns stay
comparable between runs with and without shaping.

Optional observation layout (sort_obs=True, default off): each agent sees the incident slots ordered by
distance to itself (nearest first, inactive slots last) with one extra feature per slot, the normalised
Manhattan distance. Slot order is otherwise arbitrary, so without this the network has to work out
"which incident is nearest to me" from raw coordinates. The global state is unchanged.
"""
import numpy as np

MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])  # stay, up, down, left, right


class DispatchEnv:
    n_actions = 5

    def __init__(self, grid=8, n_agents=3, max_incidents=4, ep_len=100, spawn_prob=0.2,
                 ttl=25, resolve_bonus=1.0, expire_penalty=0.5, waiting_cost=0.01,
                 collision_penalty=0.1, no_teammates=False, shaping=0.0, sort_obs=False, seed=None):
        self.grid, self.n_agents, self.M = grid, n_agents, max_incidents
        self.ep_len, self.spawn_prob, self.ttl = ep_len, spawn_prob, ttl
        self.rb, self.ep, self.wc, self.cp = resolve_bonus, expire_penalty, waiting_cost, collision_penalty
        self.rng = np.random.default_rng(seed)
        self.no_teammates, self.shaping, self.sort_obs = no_teammates, shaping, sort_obs
        self.obs_dim = 2 + (7 if sort_obs else 6) * self.M + (0 if no_teammates else 2 * (n_agents - 1))
        self.state_dim = 2 * n_agents + 6 * self.M
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _spawn(self):
        free = np.where(~self.active)[0]
        if len(free) and self.rng.random() < self.spawn_prob:
            i = self.rng.choice(free)
            self.active[i] = True
            self.pos[i] = self.rng.integers(0, self.grid, size=2)
            self.prio[i] = self.rng.choice([1, 2, 3], p=[0.4, 0.35, 0.25])
            self.need[i] = 2 if self.prio[i] == 3 else 1
            self.life[i] = self.ttl

    def _dist(self, i, apos):
        """Mean Manhattan distance of the need[i] closest agents to incident i."""
        d = np.sort(np.abs(apos - self.pos[i]).sum(axis=1))
        return float(d[:self.need[i]].mean())

    def _inc_features(self, origin=None, sort=False):
        """Per-slot features: active, (x, y) absolute or relative to `origin`, prio, need, ttl
        (+ normalised distance to `origin` when sort=True, with slots ordered nearest first)."""
        g, f = self.grid, []
        order = range(self.M)
        if sort:
            dist = np.where(self.active, np.abs(self.pos - origin).sum(axis=1), 10 ** 6)
            order = np.argsort(dist, kind="stable")
        for i in order:
            xy = (self.pos[i] - (0 if origin is None else origin)) / g
            f += [float(self.active[i]), *(xy * self.active[i]),
                  self.prio[i] / 3 * self.active[i], self.need[i] / 2 * self.active[i],
                  self.life[i] / self.ttl * self.active[i]]
            if sort:
                f.append(float(dist[i]) / (2 * (g - 1)) * self.active[i])
        return f

    def _obs(self):
        g = self.grid
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        for a in range(self.n_agents):
            f = [*(self.apos[a] / g)] + self._inc_features(self.apos[a], sort=self.sort_obs)
            for b in range(self.n_agents):
                if b != a and not self.no_teammates:
                    f += [*((self.apos[b] - self.apos[a]) / g)]
            obs[a] = f
        return obs

    def _state(self):
        f = list((self.apos / self.grid).ravel()) + self._inc_features()
        return np.array(f, dtype=np.float32)

    # ---------------------------------------------------------------------- API
    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        self.apos = self.rng.integers(0, self.grid, size=(self.n_agents, 2))
        self.active = np.zeros(self.M, dtype=bool)
        self.pos = np.zeros((self.M, 2), dtype=int)
        self.prio = np.zeros(self.M, dtype=int)
        self.need = np.zeros(self.M, dtype=int)
        self.life = np.zeros(self.M, dtype=int)
        self.stats = dict(resolved=0, expired=0, resolved_value=0, collisions=0, response_time=0)
        self._spawn()
        return self._obs(), self._state()

    def step(self, actions):
        self.t += 1
        d_before = {i: self._dist(i, self.apos) for i in np.where(self.active)[0]} if self.shaping else {}
        self.apos = np.clip(self.apos + MOVES[np.asarray(actions)], 0, self.grid - 1)
        r = 0.0
        open_before = self.active.copy()   # incidents open when agents arrived (before resolution)
        for i in np.where(self.active)[0]:
            n_here = int((self.apos == self.pos[i]).all(axis=1).sum())
            if n_here >= self.need[i]:
                r += self.rb * self.prio[i]
                self.stats["resolved"] += 1
                self.stats["resolved_value"] += int(self.prio[i])
                self.stats["response_time"] += self.ttl - self.life[i]
                self.active[i] = False
            else:
                self.life[i] -= 1
                if self.life[i] <= 0:
                    r -= self.ep * self.prio[i]
                    self.stats["expired"] += 1
                    self.active[i] = False
        r -= self.wc * float((self.prio * self.active).sum())
        for a in range(self.n_agents):  # collisions: same cell, no open incident there
            for b in range(a + 1, self.n_agents):
                if (self.apos[a] == self.apos[b]).all():
                    on_inc = (open_before & (self.pos == self.apos[a]).all(axis=1)).any()
                    if not on_inc:
                        r -= self.cp
                        self.stats["collisions"] += 1
        task_r = float(r)
        if self.shaping:  # progress bonus on incidents that are still open (not resolved/expired this step)
            for i, d0 in d_before.items():
                if self.active[i]:
                    r += self.shaping * self.prio[i] * (d0 - self._dist(i, self.apos))
        self._spawn()
        done = self.t >= self.ep_len
        return self._obs(), self._state(), float(r), done, dict(self.stats, task_reward=task_r)

    def episode_metrics(self):
        s = self.stats
        total = max(s["resolved"] + s["expired"], 1)
        return dict(resolve_rate=s["resolved"] / total, resolved=s["resolved"], expired=s["expired"],
                    collisions=s["collisions"], value=s["resolved_value"],
                    mean_response=s["response_time"] / max(s["resolved"], 1))
