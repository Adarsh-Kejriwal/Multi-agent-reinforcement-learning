"""Value-based cooperative MARL with parameter sharing: IQL, VDN, QMIX.

IQL : every agent does its own TD update towards the shared team reward (no mixing).
VDN : Q_tot = sum_i Q_i                          (centralised training, decentralised execution)
QMIX: Q_tot = f(Q_1..Q_n; state), monotonic mixing network with hypernetworks.
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from marl.common import agent_inputs


class AgentQNet(nn.Module):
    def __init__(self, in_dim, n_actions, hid=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, n_actions))

    def forward(self, x):
        return self.net(x)


class QMixer(nn.Module):
    def __init__(self, n_agents, state_dim, embed=32, hyper=64):
        super().__init__()
        self.n, self.e = n_agents, embed
        self.w1 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, n_agents * embed))
        self.b1 = nn.Linear(state_dim, embed)
        self.w2 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, embed))
        self.b2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):                      # q: [B, n], s: [B, state_dim]
        B = q.shape[0]
        w1 = torch.abs(self.w1(s)).view(B, self.n, self.e)   # abs() => monotonic in each Q_i
        h = F.elu(torch.bmm(q.unsqueeze(1), w1) + self.b1(s).unsqueeze(1))
        w2 = torch.abs(self.w2(s)).view(B, self.e, 1)
        return (torch.bmm(h, w2) + self.b2(s).unsqueeze(1)).view(B)


class Replay:
    def __init__(self, cap, n, in_dim, state_dim):
        self.cap, self.i, self.size = cap, 0, 0
        self.o = np.zeros((cap, n, in_dim), np.float32); self.o2 = np.zeros_like(self.o)
        self.s = np.zeros((cap, state_dim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros((cap, n), np.int64); self.r = np.zeros(cap, np.float32); self.d = np.zeros(cap, np.float32)

    def add(self, o, s, a, r, o2, s2, d):
        i = self.i
        self.o[i], self.s[i], self.a[i], self.r[i], self.o2[i], self.s2[i], self.d[i] = o, s, a, r, o2, s2, d
        self.i = (i + 1) % self.cap; self.size = min(self.size + 1, self.cap)

    def sample(self, B):
        idx = np.random.randint(0, self.size, B)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.o), t(self.s), t(self.a), t(self.r), t(self.o2), t(self.s2), t(self.d)


class QLearner:
    def __init__(self, mode, n_agents, obs_dim, state_dim, n_actions, lr=5e-4, gamma=0.97,
                 buffer=50_000, batch=128, target_every=200, eps_start=1.0, eps_end=0.05,
                 eps_decay_steps=30_000, grad_clip=10.0, use_id=True):
        assert mode in ("iql", "vdn", "qmix")
        self.mode, self.n, self.nA, self.gamma, self.use_id = mode, n_agents, n_actions, gamma, use_id
        in_dim = obs_dim + (n_agents if use_id else 0)
        self.q = AgentQNet(in_dim, n_actions)
        self.q_t = AgentQNet(in_dim, n_actions); self.q_t.load_state_dict(self.q.state_dict())
        params = list(self.q.parameters())
        if mode == "qmix":
            self.mix, self.mix_t = QMixer(n_agents, state_dim), QMixer(n_agents, state_dim)
            self.mix_t.load_state_dict(self.mix.state_dict()); params += list(self.mix.parameters())
        self.opt = torch.optim.Adam(params, lr=lr)
        self.buf = Replay(buffer, n_agents, in_dim, state_dim)
        self.batch, self.target_every, self.clip = batch, target_every, grad_clip
        self.eps0, self.eps1, self.eps_steps, self.steps, self.updates = eps_start, eps_end, eps_decay_steps, 0, 0

    @property
    def epsilon(self):
        return max(self.eps1, self.eps0 - (self.eps0 - self.eps1) * self.steps / self.eps_steps)

    @torch.no_grad()
    def act(self, obs, explore=False):
        greedy = self.q(torch.as_tensor(agent_inputs(obs, self.use_id))).argmax(-1).numpy()
        if not explore:
            return greedy
        rnd = np.random.randint(0, self.nA, self.n)             # independent epsilon-greedy per agent
        return np.where(np.random.rand(self.n) < self.epsilon, rnd, greedy)

    def store(self, obs, s, a, r, obs2, s2, done):
        self.buf.add(agent_inputs(obs, self.use_id), s, a, r, agent_inputs(obs2, self.use_id), s2, float(done)); self.steps += 1

    def update(self):
        if self.buf.size < self.batch * 5:
            return None
        o, s, a, r, o2, s2, d = self.buf.sample(self.batch)
        q = self.q(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)           # [B, n]
        with torch.no_grad():                                            # double-Q target
            a2 = self.q(o2).argmax(-1, keepdim=True)
            q2 = self.q_t(o2).gather(-1, a2).squeeze(-1)
        if self.mode == "iql":
            tgt = r.unsqueeze(1) + self.gamma * (1 - d).unsqueeze(1) * q2
            loss = F.smooth_l1_loss(q, tgt)
        else:
            tot = q.sum(1) if self.mode == "vdn" else self.mix(q, s)
            with torch.no_grad():
                tot2 = q2.sum(1) if self.mode == "vdn" else self.mix_t(q2, s2)
                tgt = r + self.gamma * (1 - d) * tot2
            loss = F.smooth_l1_loss(tot, tgt)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], self.clip)
        self.opt.step(); self.updates += 1
        if self.updates % self.target_every == 0:
            self.q_t.load_state_dict(self.q.state_dict())
            if self.mode == "qmix":
                self.mix_t.load_state_dict(self.mix.state_dict())
        return loss.item()

    def state_dict(self):
        return {"q": self.q.state_dict()}
