# Reinforcement Learning — From Tabular Methods to Custom MuJoCo Morphologies

A hands-on RL repository built algorithm-first: every method was implemented from scratch in PyTorch before touching a library. It doubles as a guided path through classical RL — tabular methods → value-based deep RL → policy gradients → actor-critics → PPO — ending on custom MuJoCo morphologies (a lamp, a stapler, a laptop, a cabinet) trained to locomote with one actuator each.

The through-line is deliberate: **understand the algorithm before trusting the
library, then use the library to go further.** Each notebook is self-contained
and runs top-to-bottom, so the repo works as a step-by-step curriculum — read
the code, run the cells, watch the failures (there are several, documented)
before reaching the results. Stable-Baselines3 appears only in the final
project, as a baseline and an accelerator — not as a substitute for the
implementations that came before it.

<img width="600" height="400" alt="bipedal_trained" src="https://github.com/user-attachments/assets/cac2f401-ec71-4415-ae4c-50c57687399e" />

---

## Results

| Algorithm | Environment | Type | Final eval | Status |
|---|---|---|---|---|
| Q-Learning / SARSA | CartPole-v1 | tabular | **500.0** (max) | solved |
| DQN | CartPole-v1 | value-based, neural | ~150 (unstable) | partial — target-network/tuning issues visible in logs |
| REINFORCE | CartPole-v1 | policy gradient | **500.0** mean eval length | solved |
| A2C | LunarLander-v3 | actor-critic | **−72.2** (max −49.1) | failed — collapsed; motivated the move to PPO |
| DDQN | LunarLander-v3 | value-based, neural | ~−20 | failed — off-policy instability on a continuous-ish control task |
| PPO (from scratch) | LunarLander-v3 | policy gradient | **+257.8** (max +274.3) | solved (~340k frames) |
| PPO (from scratch) | BipedalWalker-v3 | continuous control | **+292.2** peak, ~+280 plateau | solved (~557k frames) |
| PPO (SB3) | Lamp (custom MuJoCo) | continuous, 1 actuator | **+274.4 ± 12.2** | locomotion learned |
| PPO (SB3) | Cabinet (custom MuJoCo) | continuous, 1 actuator | **+108.1 ± 10.0** | locomotion learned (drawer-ratchet gait) |
| PPO (SB3) | Laptop (custom MuJoCo) | continuous, 1 actuator | **+47.9 ± 0.5** | marginal locomotion |
| PPO (SB3) | Stapler (custom MuJoCo) | continuous, 1 actuator | low single digits | borderline — morphology near the edge of tabula-rasa PPO |

All results are deterministic-policy evals unless noted. Training curves and
per-run logs are embedded as cell outputs in each notebook.

---

## Repository layout

```
rl/
├── pytorch_primer.ipynb      # tensors, autograd, training-loop fundamentals
├── value_based/
│   ├── sarsa_qlearning.ipynb # tabular methods on CartPole
│   ├── dqn_learning.ipynb     # DQN on CartPole
│   └── ddqn_learning.ipynb    # DDQN on LunarLander-v3
├── REINFORCE/
│   └── REINFORCE_practice.ipynb
├── A2C/
│   ├── a2c_learning.ipynb
│   └── A2C_LunarLander_analysis.md   # post-mortem of the collapse
├── PPO/
│   ├── ppo_learning.ipynb     # LunarLander + BipedalWalker, hand-rolled PPO
│   ├── bipedal_trained.gif
│   └── gifs/
└── MuJoCo/
    ├── mujoco_gallery.ipynb   # random-policy + pretrained-agent gallery
    ├── morph_rl.ipynb         # the capstone: PPO on 4 custom morphologies
    ├── morphs/                # XML models + MorphEnv wrapper + GIFs
    │   ├── laptop.xml  lamp.xml  stapler.xml  cabinet.xml
    │   ├── morph_env.py       # unified Gymnasium env for all four bodies
    │   └── gifs/              # random + trained rollout GIFs
    ├── checkpoints/           # saved SB3 policies + VecNormalize stats
    └── morph_gifs/
```

---

## Part I — Foundations

### `pytorch_primer.ipynb`
Tensors, autograd, device handling, and the anatomy of a training loop. Written
before any RL code, because every algorithm below is the same loop with a
different objective.

### `value_based/` — learning what actions are worth

- **`sarsa_qlearning.ipynb`** — tabular SARSA and Q-learning on CartPole-v1.
  The baseline everything else is measured against. Solved to the 500-step
  ceiling.
- **`dqn_learning.ipynb`** — Deep Q-Network on CartPole-v1: experience replay,
  target network, ε-greedy exploration. Reaches ~500 peak eval but is visibly
  unstable — eval swings between 150 and 500 late in training. A useful first
  exposure to off-policy instability.
- **`ddqn_learning.ipynb`** — Double DQN on LunarLander-v3. Fails to solve
  (~−20 eval). LunarLander's shaped dense reward and 3-discrete-action
  continuous-ish dynamics punish naive off-policy methods; this failure is what
  makes the later on-policy results legible.

### `REINFORCE/REINFORCE_practice.ipynb`
Monte-Carlo policy gradient on CartPole-v1. High variance, no baseline, no
clipping — solved CartPole but only because CartPole is easy. This is the
algorithm whose variance problem PPO exists to fix.

### `A2C/` — the actor-critic that taught us something

`a2c_learning.ipynb` implements Advantage Actor-Critic on LunarLander-v3 from
scratch: shared or separate networks, n-step returns, entropy regularization.

**It failed** — eval collapsed to −72 while training returns looked plausible.
`A2C_LunarLander_analysis.md` is the post-mortem: the critic couldn't keep up
with LunarLander's reward scale, and without PPO's clipping mechanism the
policy took destructive steps it couldn't recover from. This failure directly
motivated the PPO implementation — a rare case where a negative result earned
its keep.

---

## Part II — PPO from scratch

### `PPO/ppo_learning.ipynb`

Hand-rolled PPO with generalized advantage estimation, clipped surrogate
objective, vectorized rollouts, running observation normalization, and
deterministic evaluation. Two environments:

- **LunarLander-v3** — solved at ~340k frames, final eval +257.8 (peak +274.3).
  Hyperparameters follow the SB3-Zoo reference point (γ=0.999, λ=0.98,
  clip=0.2, entropy=0.01, lr=3e-4, 4 epochs, minibatch 256).
- **BipedalWalker-v3** — continuous control, Gaussian policy with learnable
  log-std. Solved at ~557k frames, peak eval +292.2 vs. the SB3-Zoo tuned
  reference of 288.3 — reached in roughly a ninth of the reference frame
  budget. Plateaued ~+280 for the final 3.5M frames.

Notable observations preserved in the notebook outputs:

- **The learned gait is a kneel.** The agent walks on its rear knee — stable,
  cheap on the action penalty, and fully legal under the reward function. The
  reward specifies forward velocity, survival, and efficiency; it says nothing
  about posture. A miniature specification-gaming result.
- **Env-seed variance exceeds hardware variance.** Two identical runs (Colab
  vs. local CPU) differed by ~35 eval points purely from environment seeds —
  the code has no device-dependent behavior.
- **clip_fraction is a plateau diagnostic.** It climbed to ~0.5 sustained in
  the final third of BipedalWalker training — the policy was still proposing
  clipped updates while returns stagnated.

---

## Part III — Custom morphologies (capstone)

### `MuJoCo/mujoco_gallery.ipynb`
A survey of built-in MuJoCo environments — random-policy GIFs for eight envs
(InvertedPendulum through Pusher), plus optional pretrained SB3 agents from
HuggingFace for reference footage.

### `MuJoCo/morphs/` — four bodies, one brain

Four household objects were modeled as planar MuJoCo bodies, each with a
planar root (x, z, pitch), exactly **one actuator**, and no termination on
falling — episodes always run 500 steps. All share one reward:

```
reward = x_velocity − 0.01 · action²
```

The morphology is the only variable. `morph_env.py` wraps each XML as a
Gymnasium env with a phase clock and previous action in the observation —
inputs designed to help single-joint bodies find rhythms.

| Body | Mechanics | Sine-wave baseline | PPO eval | What it learned |
|---|---|---|---|---|
| **Lamp** | Pendular arm, one-sided hinge (−90°..0°) | +2.1 m | **+274** | Resonant rocking gait — easiest morphology, solved fast |
| **Cabinet** | Tall box + one-way drawer slide (0..0.1 m) | ~0 m | **+108** | Drawer-ratchet / mass-shifter locomotion — the surprise result |
| **Laptop** | Screen hinge ±80°, light base | +0.04 m | **+48** | Marginal inching — mechanical disadvantage (0.4 kg screen vs 0.6 kg base) |
| **Stapler** | Jaw hinge 0..110°, stable base | +0.09 m | **low single digits** | Borderline — deceptive exploration, likely needs shaping or more frames |

GIFs: `MuJoCo/morphs/gifs/*_trained.gif` — rendered from a fixed world camera
against a checkerboard floor so displacement is directly measurable.

#### Notes on the physics

- **Locomotion is friction, not muscle.** None of these bodies can move their
  own center of mass; every gait is an internal-motion → friction-impulse
  conversion. The cabinet's drawer is 30% of its mass — the largest internal
  mass-shifter of the four, and it delivered the second-best result.
- **The reward specifies velocity only.** Nothing penalizes falling, tipping,
  or degenerate gaits. The lamp's waddle and the cabinet's possible
  tipped-over shuffle are both legal optima — specification gaming at
  toy scale, consistent with the BipedalWalker kneel.
- **Orientation matters less than mechanics.** The stapler's arm was mirrored
  180° mid-project on intuition; the env rewards +x velocity regardless of
  which way the "mouth" faces. The honest conclusion: morphology changes the
  *difficulty landscape*, not the direction of travel.
<img width="640" height="360" alt="laptop_run" src="https://github.com/user-attachments/assets/2c4adee6-6997-42db-a803-a2d58f46aa8d" />
<img width="640" height="360" alt="lamp_run" src="https://github.com/user-attachments/assets/df0c2a4a-b3cd-4b47-872c-49268d5ffbfe" />
<img width="640" height="360" alt="cabinet_run" src="https://github.com/user-attachments/assets/3c57d88b-e59e-4002-97e8-09b14178f47e" />

---

## Setup

```bash
python -m venv .venv          # or use the existing rl/Scripts environment
pip install -r requirements.txt
```

`requirements.txt`: torch, gymnasium, mujoco, stable_baselines3, numpy,
pandas, polars, matplotlib.

Notebooks are plain Jupyter `.ipynb` files — open in VS Code/Windsurf or
`jupyter lab`. The morph project additionally needs `MUJOCO_GL` unset or set
to `glfw` on Windows for offscreen rendering.

---

## What this project demonstrates

1. **Algorithms from first principles.** Q-learning → DQN → DDQN → REINFORCE →
   A2C → PPO, each implemented before the corresponding library function was
   used. The A2C failure and its written post-mortem are part of the record.
2. **PPO validated against reference.** Hand-rolled PPO matched SB3-Zoo tuned
   scores on BipedalWalker (292 vs 288 reference) — independent verification,
   not library trust.
3. **Reward specification is the real engineering.** Every surprising behavior
   — the kneeling walker, the cabinet's ratchet, the lamp's fall-tolerant
   waddle — traces to what the reward did *not* say.
4. **Morphology as the experiment variable.** Four objects, one actuator, one
   reward: the spread of outcomes (274 → 5) maps the boundary of what
   tabula-rasa PPO can discover through contact-rich underactuated dynamics.

