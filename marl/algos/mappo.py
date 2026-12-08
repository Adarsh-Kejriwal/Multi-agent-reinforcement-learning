"""MAPPO: shared decentralised actor (obs + agent id), centralised critic V(global state)."""
import numpy as np
import torch, torch.nn as nn

from marl.common import agent_inputs


def mlp(i, o, hid=128):
    return nn.Sequential(nn.Linear(i, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, o))


class MAPPO:
    def __init__(self, n_agents, obs_dim, state_dim, n_actions, lr=3e-4, gamma=0.97, lam=0.95,
                 clip=0.2, epochs=8, minibatches=4, ent_coef=0.01, vf_coef=0.5, grad_clip=10.0, use_id=True):
        self.n, self.gamma, self.lam, self.clip, self.use_id = n_agents, gamma, lam, clip, use_id
        self.epochs, self.mb, self.ent, self.vf, self.gc = epochs, minibatches, ent_coef, vf_coef, grad_clip
        self.actor, self.critic = mlp(obs_dim + (n_agents if use_id else 0), n_actions), mlp(state_dim, 1)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.reset_buffer()

    def reset_buffer(self):
        self.B = {k: [] for k in ("o", "s", "a", "logp", "r", "d", "v")}

    @torch.no_grad()
    def act(self, obs, state=None, explore=False):
        dist = torch.distributions.Categorical(logits=self.actor(torch.as_tensor(agent_inputs(obs, self.use_id))))
        a = dist.sample() if explore else dist.probs.argmax(-1)
        if not explore:
            return a.numpy()
        v = self.critic(torch.as_tensor(state)).item()
        return a.numpy(), dist.log_prob(a).numpy(), v

    def store(self, obs, state, a, logp, r, done, v):
        for k, x in zip(("o", "s", "a", "logp", "r", "d", "v"), (agent_inputs(obs, self.use_id), state, a, logp, r, float(done), v)):
            self.B[k].append(x)

    def update(self):
        B = {k: np.array(v, dtype=np.float32 if k != "a" else np.int64) for k, v in self.B.items()}
        T = len(B["r"]); adv = np.zeros(T, np.float32); last = 0.0
        for t in reversed(range(T)):                       # GAE; terminal (time-limit) bootstraps with 0
            nv = 0.0 if (t == T - 1 or B["d"][t] > 0) else B["v"][t + 1]
            delta = B["r"][t] + self.gamma * nv - B["v"][t]
            last = delta + self.gamma * self.lam * (0.0 if B["d"][t] > 0 else last)
            adv[t] = last
        ret = adv + B["v"]
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        o, s, a = map(torch.as_tensor, (B["o"], B["s"], B["a"]))
        logp_old, adv_t, ret_t = map(torch.as_tensor, (B["logp"], adv_n, ret))
        for _ in range(self.epochs):
            perm = np.random.permutation(T)
            for idx in np.array_split(perm, self.mb):
                idx = torch.as_tensor(idx)
                dist = torch.distributions.Categorical(logits=self.actor(o[idx]))
                logp = dist.log_prob(a[idx])                               # [b, n]
                ratio = torch.exp(logp - logp_old[idx])
                A = adv_t[idx].unsqueeze(1)
                pl = -torch.min(ratio * A, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * A).mean()
                vl = ((self.critic(s[idx]).squeeze(-1) - ret_t[idx]) ** 2).mean()
                loss = pl + self.vf * vl - self.ent * dist.entropy().mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"], self.gc); self.opt.step()
        self.reset_buffer()
        return pl.item(), vl.item()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}
