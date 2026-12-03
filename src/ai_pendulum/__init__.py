"""Reinforcement-learning agent that balances a double inverted pendulum on a cart."""

from .agent import ActorCritic
from .env import DT, CartPendulumEnv, VecCartPendulumEnv
from .evaluate import evaluate_batch, lqr_policy, model_policy
from .physics import CartDoublePendulum

__all__ = [
    "DT",
    "ActorCritic",
    "CartDoublePendulum",
    "CartPendulumEnv",
    "VecCartPendulumEnv",
    "evaluate_batch",
    "lqr_policy",
    "model_policy",
]
__version__ = "0.1.0"
