"""Sanity-check all bodies: mass, stability, and whether a dumb open-loop oscillation can move them."""
import numpy as np
from morph_env import MorphEnv, BODIES

for b in BODIES:
    env = MorphEnv(b)
    mass = env.model.body_subtreemass[1]
    # random actions
    env.reset(seed=0); xr = []
    for seed in range(3):
        env.reset(seed=seed)
        for _ in range(env.max_steps):
            _, _, _, trunc, info = env.step(env.action_space.sample())
        xr.append(info["x"])
    # open-loop sine at different frequencies (best of the sweep)
    best = (-9, None)
    for f in [0.5, 1, 2, 3, 4]:
        for sign in [1, -1]:
            env.reset(seed=0)
            for k in range(env.max_steps):
                a = sign * np.sin(2*np.pi*f*k*env.dt) * np.ones(env.model.nu)
                _, _, _, trunc, info = env.step(a)
            if info["x"] > best[0]: best = (info["x"], (f, sign))
    ok = np.isfinite(env.data.qpos).all()
    print(f"{b:8s} mass={mass:.2f}kg nu={env.model.nu} finite={ok}  random_x={np.mean(xr):+.2f}m  "
          f"best_sine_x={best[0]:+.2f}m (f={best[1][0]}Hz, sign={best[1][1]:+d})")
