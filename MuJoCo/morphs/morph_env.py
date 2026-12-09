"""One Gymnasium env, four bodies: MorphEnv(body="laptop" | "lamp" | "stapler" | "cabinet").

Reward = forward velocity - small control cost. Same for every body, so only the
morphology differs. Observation includes a sin/cos phase clock and the previous
action, which helps single-joint bodies find a rhythm.
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = ["laptop", "lamp", "stapler", "cabinet"]


class MorphEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, body="stapler", episode_seconds=10.0, frame_skip=4,
                 ctrl_cost=0.01, phase_period=0.8, render_mode=None):
        assert body in BODIES, f"body must be one of {BODIES}"
        self.body = body
        self.model = mujoco.MjModel.from_xml_path(os.path.join(HERE, f"{body}.xml"))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.max_steps = int(episode_seconds / self.dt)
        self.ctrl_cost = ctrl_cost
        self.phase_period = phase_period
        self.render_mode = render_mode
        self._renderer = None
        nu = self.model.nu
        # obs = qpos[1:] (skip x so the policy can't depend on position), qvel, phase, prev action
        obs_dim = (self.model.nq - 1) + self.model.nv + 2 + nu
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, (nu,), np.float32)
        self._prev_action = np.zeros(nu)
        self._t = 0

    def _obs(self):
        phase = 2 * np.pi * self.data.time / self.phase_period
        return np.concatenate([
            self.data.qpos[1:], self.data.qvel,
            [np.sin(phase), np.cos(phase)], self._prev_action,
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # small random start so policies can't memorise one trajectory
        self.data.qpos[:] += self.np_random.uniform(-0.005, 0.005, self.model.nq)
        mujoco.mj_forward(self.model, self.data)
        self._prev_action[:] = 0
        self._t = 0
        return self._obs(), {}
    
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1, 1)
        x0 = self.data.qpos[0]
        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        vel = (self.data.qpos[0] - x0) / self.dt
        reward = vel - self.ctrl_cost * float(np.sum(np.square(action)))
        self._prev_action = np.array(action, dtype=np.float64)
        self._t += 1
        truncated = self._t >= self.max_steps
        info = {"x": float(self.data.qpos[0]), "x_vel": float(vel)}
        return self._obs(), reward, False, truncated, info

    def render(self, camera="track"):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=360, width=640)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()
