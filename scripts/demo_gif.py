"""Render a GIF of a trained policy.  python scripts/demo_gif.py --algo qmix --seed 0"""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from marl.common import make_env, agent_inputs
from marl.algos.qlearning import AgentQNet
from marl.algos.mappo import mlp

p = argparse.ArgumentParser()
p.add_argument("--algo", default="qmix"); p.add_argument("--seed", type=int, default=0); p.add_argument("--tag", default="")
p.add_argument("--n_agents", type=int, default=3); p.add_argument("--grid", type=int, default=8)
p.add_argument("--max_incidents", type=int, default=4); p.add_argument("--ep_len", type=int, default=100)
args = p.parse_args()
name = f"{args.algo}{args.tag}_n{args.n_agents}_s{args.seed}"
cfg_path = f"results/models/{name}.json"
cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
use_id = cfg.pop("use_id", True); cfg.pop("algo", None)
env = make_env({**vars(args), **cfg}, seed=123); obs, _ = env.reset()
args.grid, args.ep_len = env.grid, env.ep_len
sd = torch.load(f"results/models/{name}.pt")
in_dim = env.obs_dim + (env.n_agents if use_id else 0)
if args.algo == "mappo":
    net = mlp(in_dim, 5); net.load_state_dict(sd["actor"])
else:
    net = AgentQNet(in_dim, 5); net.load_state_dict(sd["q"])
frames = []
for _ in range(args.ep_len):
    frames.append((env.apos.copy(), env.pos[env.active].copy(), env.prio[env.active].copy(), env.t))
    a = net(torch.as_tensor(agent_inputs(obs, use_id))).argmax(-1).detach().numpy()
    obs, _, _, done, _ = env.step(a)
fig, ax = plt.subplots(figsize=(5, 5))
def draw(i):
    ax.clear(); ap, ip, pr, t = frames[i]
    ax.set_xlim(-.5, args.grid - .5); ax.set_ylim(args.grid - .5, -.5); ax.set_xticks(range(args.grid)); ax.set_yticks(range(args.grid)); ax.grid(alpha=.3)
    if len(ip): ax.scatter(ip[:, 0], ip[:, 1], s=120 * pr, c=pr, cmap="autumn_r", vmin=0, vmax=3, marker="*", label="incident (size=priority)")
    ax.scatter(ap[:, 0], ap[:, 1], s=200, c="tab:blue", edgecolors="k", label="responder")
    ax.set_title(f"{args.algo.upper()}  step {t}")
FuncAnimation(fig, draw, frames=len(frames)).save(f"results/demo_{args.algo}{args.tag}.gif", writer=PillowWriter(fps=6))
print(f"saved results/demo_{args.algo}{args.tag}.gif")
