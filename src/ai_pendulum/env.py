"""Balancing environments: a single one for evaluation and a batched one for training."""

import numpy as np

from .physics import CartDoublePendulum

DT = 0.02  # simulation time step, seconds


def wrap(a):
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_obs(state):
    """Observation [x, cos th1, sin th1, cos th2, sin th2, dx, dth1, dth2] for one state or a batch."""
    x, th1, th2, dx, dth1, dth2 = np.moveaxis(np.asarray(state), -1, 0)
    return np.stack([x, np.cos(th1), np.sin(th1), np.cos(th2), np.sin(th2), dx, dth1, dth2], axis=-1).astype(np.float32)


def compute_reward(state, action):
    """Reward for staying upright and near the track centre. 1.0 per step at best."""
    x, th1, th2 = state[..., 0], state[..., 1], state[..., 2]
    upright = 0.5 * (np.cos(th1) + np.cos(th2))
    return upright - 0.05 * x**2 - 0.001 * np.asarray(action) ** 2


def is_fallen(state, x_limit, fall_angle):
    """True where the cart left the track or either link passed fall_angle."""
    x, th1, th2 = state[..., 0], state[..., 1], state[..., 2]
    return (np.abs(x) >= x_limit) | (np.abs(wrap(th1)) > fall_angle) | (np.abs(wrap(th2)) > fall_angle)


class CartPendulumEnv:
    """Single environment. An episode ends when the pendulum falls (either link
    passes fall_angle from upright), the cart leaves the track, or max_steps
    (1000 steps = 20 s) is reached."""

    def __init__(self, max_steps=1000, max_force=15.0, x_limit=2.4, init_angle=0.3, fall_angle=np.pi / 2):
        self.physics = CartDoublePendulum()
        self.max_steps = max_steps
        self.max_force = max_force
        self.x_limit = x_limit
        self.init_angle = init_angle
        self.fall_angle = fall_angle
        self.state = None
        self.step_count = 0

    def reset(self, state=None):
        if state is None:
            th1 = np.random.uniform(-self.init_angle, self.init_angle)
            th2 = np.random.uniform(-self.init_angle, self.init_angle)
            state = [0.0, th1, th2, 0.0, 0.0, 0.0]
        self.state = np.array(state, dtype=np.float64)
        self.step_count = 0
        return self._get_obs()

    def _get_obs(self):
        return make_obs(self.state)

    @property
    def time_up(self):
        return self.step_count * DT

    def step(self, action):
        action = float(np.clip(action, -1.0, 1.0))
        self.state = self.physics.step(self.state, action * self.max_force, DT)
        self.step_count += 1
        reward = float(compute_reward(self.state, action))
        fallen = bool(is_fallen(self.state, self.x_limit, self.fall_angle))
        done = fallen or self.step_count >= self.max_steps
        return self._get_obs(), reward, done


class VecCartPendulumEnv:
    """N environments stepped together with batched physics, for training.
    Finished environments reset themselves. step() returns
    (obs, reward, terminated, truncated, final_obs) where final_obs holds the
    last observation of any episode that ended this step (used for bootstrapping
    truncated episodes)."""

    def __init__(
        self, n_envs=64, max_steps=1000, max_force=15.0, x_limit=2.4, init_angle=0.3, fall_angle=np.pi / 2, seed=None
    ):
        self.physics = CartDoublePendulum()
        self.n = n_envs
        self.max_steps = max_steps
        self.max_force = max_force
        self.x_limit = x_limit
        self.init_angle = init_angle
        self.fall_angle = fall_angle
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros((n_envs, 6))
        self.steps = np.zeros(n_envs, dtype=np.int64)

    def _reset_idx(self, idx):
        k = len(idx)
        self.state[idx] = 0.0
        self.state[idx, 1] = self.rng.uniform(-self.init_angle, self.init_angle, k)
        self.state[idx, 2] = self.rng.uniform(-self.init_angle, self.init_angle, k)
        self.steps[idx] = 0

    def reset(self):
        self._reset_idx(np.arange(self.n))
        return make_obs(self.state)

    def step(self, actions):
        actions = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.n), -1, 1)
        self.state = self.physics.step(self.state, actions * self.max_force, DT)
        self.steps += 1
        reward = compute_reward(self.state, actions).astype(np.float32)
        terminated = is_fallen(self.state, self.x_limit, self.fall_angle)
        truncated = (self.steps >= self.max_steps) & ~terminated
        final_obs = make_obs(self.state)
        done_idx = np.flatnonzero(terminated | truncated)
        if len(done_idx):
            self._reset_idx(done_idx)
        return make_obs(self.state), reward, terminated, truncated, final_obs
