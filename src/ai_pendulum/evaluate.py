"""Measure how long a policy keeps the pendulum up, and compare with the goals.

pendulum-evaluate                       # evaluate the trained agent
pendulum-evaluate --baseline lqr        # hand-tuned LQR controller, for comparison
pendulum-evaluate --baseline none       # no control at all
"""

import argparse

import numpy as np
import torch

from .env import DT, is_fallen, make_obs
from .physics import CartDoublePendulum

GOALS = [
    ("Stage 1: average over 2 s", lambda r: r["mean_time"] >= 2.0),
    ("Stage 2: average over 5 s", lambda r: r["mean_time"] >= 5.0),
    ("Stage 3: full 20 s in >= 50% of episodes", lambda r: r["success_rate"] >= 0.5),
    ("Stage 4: full 20 s in >= 90% of episodes", lambda r: r["success_rate"] >= 0.9),
]


def initial_states(n_episodes, init_angle, seed):
    """Starting states used by evaluate_batch: both links within ±init_angle."""
    rng = np.random.default_rng(seed)
    state = np.zeros((n_episodes, 6))
    state[:, 1] = rng.uniform(-init_angle, init_angle, n_episodes)
    state[:, 2] = rng.uniform(-init_angle, init_angle, n_episodes)
    return state


def evaluate_batch(
    policy_fn,
    n_episodes=500,
    init_angle=0.3,
    max_steps=1000,
    max_force=15.0,
    x_limit=2.4,
    fall_angle=np.pi / 2,
    seed=12345,
):
    """Run all episodes in parallel and return time-up statistics in seconds.

    policy_fn maps an (N, 8) observation array to (N,) actions in [-1, 1].
    """
    physics = CartDoublePendulum()
    state = initial_states(n_episodes, init_angle, seed)
    alive = np.ones(n_episodes, dtype=bool)
    steps = np.zeros(n_episodes, dtype=np.int64)

    for _ in range(max_steps):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        a = np.clip(policy_fn(make_obs(state[idx])), -1, 1)
        state[idx] = physics.step(state[idx], a * max_force, DT)
        steps[idx] += 1
        alive[idx] = ~is_fallen(state[idx], x_limit, fall_angle)

    times = steps * DT
    return {
        "mean_time": float(times.mean()),
        "median_time": float(np.median(times)),
        "success_rate": float((steps >= max_steps).mean()),
        "times": times,
    }


def model_policy(model):
    """Deterministic (mean-action) batch policy from an ActorCritic."""

    def fn(obs):
        with torch.no_grad():
            return model.dist(torch.as_tensor(obs)).mean[:, 0].numpy()

    return fn


def lqr_gain(physics=None, Q=None, R=None):
    """LQR gain K (u = -K s, in newtons) for the system linearized about upright."""
    from scipy.linalg import solve_continuous_are

    p = physics or CartDoublePendulum()
    Q = np.diag([1, 10, 10, 1, 1, 1]) if Q is None else Q
    R = np.array([[0.1]]) if R is None else R
    eps, s0 = 1e-5, np.zeros(6)
    A = np.stack(
        [(p.derivatives(s0 + eps * e, 0) - p.derivatives(s0 - eps * e, 0)) / (2 * eps) for e in np.eye(6)],
        axis=1,
    )
    B = ((p.derivatives(s0, eps) - p.derivatives(s0, -eps)) / (2 * eps))[:, None]
    return np.linalg.solve(R, B.T @ solve_continuous_are(A, B, Q, R))[0]


def lqr_policy(max_force=15.0):
    """Batch policy for the LQR baseline, with actions scaled to [-1, 1]."""
    K = lqr_gain()

    def fn(obs):
        x, c1, s1, c2, s2, dx, d1, d2 = obs.T
        st = np.stack([x, np.arctan2(s1, c1), np.arctan2(s2, c2), dx, d1, d2], axis=1)
        return -(st @ K) / max_force

    return fn


def report(name, r):
    """Print time-up statistics and which goals were met."""
    print(f"\n{name}")
    print(f"  mean time up:   {r['mean_time']:6.2f} s")
    print(f"  median time up: {r['median_time']:6.2f} s")
    print(f"  full 20 s:      {r['success_rate'] * 100:6.1f} % of episodes")
    for label, check in GOALS:
        print(f"  [{'x' if check(r) else ' '}] {label}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="default: checkpoints/best.pt if present, else models/best.pt")
    ap.add_argument("--baseline", choices=["lqr", "none"])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--init-angle", type=float, default=0.3)
    args = ap.parse_args(argv)

    if args.baseline == "lqr":
        name, fn = "LQR baseline", lqr_policy()
    elif args.baseline == "none":
        name, fn = "No control", lambda obs: np.zeros(len(obs))
    else:
        from .agent import ActorCritic, default_checkpoint

        path = args.checkpoint or default_checkpoint()
        model, _ = ActorCritic.load(path)
        name, fn = f"Agent ({path})", model_policy(model)

    r = evaluate_batch(fn, args.episodes, args.init_angle)
    report(f"{name}, {args.episodes} episodes, start angles within ±{args.init_angle} rad", r)


if __name__ == "__main__":
    main()
