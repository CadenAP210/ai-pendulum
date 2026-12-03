"""Watch the agent balance the pendulum.

pendulum-visualize                        # random start, trained agent
pendulum-visualize --baseline lqr         # watch the LQR controller instead
pendulum-visualize --save run.gif         # write a GIF instead of opening a window
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .env import DT, CartPendulumEnv


def rollout(policy_fn, seed=None):
    """Run one episode; returns per-step states, applied forces and the env."""
    if seed is not None:
        np.random.seed(seed)
    env = CartPendulumEnv()
    obs = env.reset()
    states, forces = [env.state.copy()], [0.0]
    done = False
    while not done:
        a = float(policy_fn(obs[None])[0])
        obs, _, done = env.step(a)
        states.append(env.state.copy())
        forces.append(np.clip(a, -1, 1) * env.max_force)
    return np.array(states), np.array(forces), env


def animate(states, forces, env, save=None):
    """Show the episode in a window, or save it (e.g. as a GIF) if save is a path."""
    l1, l2 = env.physics.l1, env.physics.l2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_xlim(-env.x_limit - 0.3, env.x_limit + 0.3)
    ax.set_ylim(-1.4, 1.5)
    ax.set_aspect("equal")
    ax.axhline(0, color="0.6", lw=1)
    for s in (-1, 1):
        ax.axvline(s * env.x_limit, color="tab:red", lw=1, ls="--")
    cart = plt.Rectangle((0, -0.1), 0.4, 0.2, fc="0.25")
    ax.add_patch(cart)
    (rods,) = ax.plot([], [], "-o", lw=3, ms=8, color="tab:blue")
    (force_line,) = ax.plot([], [], color="tab:orange", lw=3)
    text = ax.text(0.02, 0.95, "", transform=ax.transAxes, va="top", family="monospace")

    def frame(i):
        x, t1, t2 = states[i, :3]
        p1 = (x + l1 * np.sin(t1), l1 * np.cos(t1))
        p2 = (p1[0] + l2 * np.sin(t2), p1[1] + l2 * np.cos(t2))
        cart.set_x(x - 0.2)
        rods.set_data([x, p1[0], p2[0]], [0, p1[1], p2[1]])
        force_line.set_data([x, x + forces[i] / env.max_force * 0.6], [-0.2, -0.2])
        text.set_text(f"t = {i * DT:5.2f} s")
        return cart, rods, force_line, text

    anim = FuncAnimation(fig, frame, frames=len(states), interval=DT * 1000, blit=True)
    if save:
        anim.save(save, fps=int(1 / DT))
        print(f"saved {save}")
    else:
        plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="default: checkpoints/best.pt if present, else models/best.pt")
    ap.add_argument("--baseline", choices=["lqr"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--save")
    args = ap.parse_args(argv)

    if args.baseline == "lqr":
        from .evaluate import lqr_policy

        fn = lqr_policy()
    else:
        from .agent import ActorCritic, default_checkpoint
        from .evaluate import model_policy

        path = args.checkpoint or default_checkpoint()
        model, _ = ActorCritic.load(path)
        fn = model_policy(model)

    states, forces, env = rollout(fn, args.seed)
    print(f"Pendulum stayed up for {(len(states) - 1) * DT:.2f} s")
    animate(states, forces, env, args.save)


if __name__ == "__main__":
    main()
