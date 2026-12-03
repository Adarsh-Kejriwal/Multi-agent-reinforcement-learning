"""Optional: check that PettingZoo MPE works on your machine (pip install pettingzoo[mpe]) before
reusing the same algorithms on a standard benchmark."""
try:
    from pettingzoo.mpe import simple_spread_v3
except ImportError:
    raise SystemExit("pip install 'pettingzoo[mpe]' (or mpe2) first")
env = simple_spread_v3.parallel_env(N=3, max_cycles=25); obs, _ = env.reset(seed=0)
total = 0
while env.agents:
    obs, rew, term, trunc, _ = env.step({a: env.action_space(a).sample() for a in env.agents})
    total += sum(rew.values())
print("random-policy team return:", round(total, 2), "| obs dim:", len(obs) and None)
