"""Learning curves (mean +/- std across seeds). Usage: python plot_results.py --n_agents 3 [--tag _nocoll]"""
import argparse, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(); p.add_argument("--n_agents", type=int, default=3); p.add_argument("--tag", default=""); args = p.parse_args()
metrics = [("eval_return", "Team return"), ("resolve_rate", "Resolve rate"), ("collisions", "Collisions / episode")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for algo in ["iql", "vdn", "qmix", "mappo"]:
    dfs = [pd.read_csv(f) for f in sorted(glob.glob(f"results/{algo}{args.tag}_n{args.n_agents}_s*.csv"))]
    if not dfs: continue
    n = min(len(d) for d in dfs); x = dfs[0]["episode"][:n]
    for ax, (col, title) in zip(axes, metrics):
        arr = np.stack([d[col].values[:n] for d in dfs]); m, s = arr.mean(0), arr.std(0)
        ax.plot(x, m, label=f"{algo.upper()} ({len(dfs)} seeds)"); ax.fill_between(x, m - s, m + s, alpha=0.2)
        ax.set_title(title); ax.set_xlabel("Training episodes")
axes[0].legend(); plt.tight_layout(); plt.savefig(f"results/curves{args.tag}_n{args.n_agents}.png", dpi=150)
print(f"saved results/curves{args.tag}_n{args.n_agents}.png")
