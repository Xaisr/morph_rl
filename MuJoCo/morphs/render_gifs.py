"""Render one GIF per morphology: random policy."""
import os
os.environ['MUJOCO_GL'] = 'glfw'
import numpy as np
from PIL import Image
from morph_env import MorphEnv, BODIES

os.makedirs('gifs', exist_ok=True)

def rollout_gif(env, policy_fn, name, safety=2000):
    env.reset(seed=0)
    frames = []
    done = False
    k = 0
    while not done and k < safety:
        a = policy_fn(k, env)
        _, _, _, trunc, _ = env.step(a)
        done = trunc
        frames.append(env.render())
        k += 1
    ims = [Image.fromarray(f) for f in frames]
    path = f'gifs/{name}.gif'
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=40, loop=0)
    print(f'{name}: {len(frames)} frames -> {path}')

for body in BODIES:
    env = MorphEnv(body, render_mode='rgb_array')
    rng = np.random.default_rng(0)
    rollout_gif(env, lambda k, e: rng.uniform(-1, 1, e.model.nu), f'{body}_random')
    if env._renderer is not None:
        env._renderer.close()
