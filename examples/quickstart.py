"""Tour of the main features: physics, environment, baselines, training and evaluation.

    python examples/quickstart.py

Trains a small agent for ~1M steps (about 30 s on a laptop CPU). For a full
agent run `pendulum-train` instead.
"""

import numpy as np

from ai_pendulum import (
    CartPendulumEnv,
    evaluate_batch,
    lqr_policy,
    model_policy,
)
from ai_pendulum.evaluate import report
from ai_pendulum.train import Config, train

# 1. Step the environment by hand: no control, the pendulum falls in well under a second.
env = CartPendulumEnv()
obs = env.reset()
done = False
while not done:
    obs, reward, done = env.step(0.0)
print(f"No control: fell after {env.time_up:.2f} s")

# 2. Baselines, evaluated on many random starts in parallel.
report("No control", evaluate_batch(lambda o: np.zeros(len(o)), n_episodes=200))
report("LQR controller", evaluate_batch(lqr_policy(), n_episodes=200))

# 3. A short PPO run. Checkpoints are written to checkpoints/quickstart/.
model = train(Config(steps=1_000_000, out="checkpoints/quickstart", eval_every=20))
report("PPO agent after 1M steps", evaluate_batch(model_policy(model), n_episodes=200))
