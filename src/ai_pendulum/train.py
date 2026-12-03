"""Train the agent with PPO.

    pendulum-train                       # default run (~5 min on a laptop CPU)
    pendulum-train --steps 20000000      # longer run

Training starts with the pendulum close to upright and widens the starting
angles (curriculum) as the agent improves, up to the full ±0.3 rad.
Checkpoints go to checkpoints/: latest.pt every evaluation, best.pt whenever
the full-range evaluation improves.
"""

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from .agent import ActorCritic
from .env import DT, VecCartPendulumEnv
from .evaluate import evaluate_batch, model_policy


@dataclass
class Config:
    steps: int = 10_000_000
    n_envs: int = 64
    rollout: int = 256
    epochs: int = 10
    minibatch: int = 4096
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    start_angle: float = 0.05
    final_angle: float = 0.3
    eval_every: int = 10  # updates between evaluations
    eval_episodes: int = 500
    out: str = "checkpoints"
    seed: int = 0
    verbose: bool = True


@dataclass
class Rollout:
    obs: torch.Tensor  # (T, N, 8)
    act: torch.Tensor  # (T, N, 1)
    logp: torch.Tensor  # (T, N)
    rew: torch.Tensor  # (T, N)
    done: torch.Tensor  # (T, N)
    val: torch.Tensor  # (T, N)
    last_obs: np.ndarray  # (N, 8) observation after the last step
    episode_lengths: list  # lengths (steps) of episodes that ended during the rollout


def collect_rollout(model, env, obs, ep_len, T, gamma):
    """Step all envs T times with the current policy. Observation-normalizer
    statistics are not changed here, so stored log-probs match what the PPO
    update recomputes."""
    N = env.n
    buf = Rollout(
        obs=torch.zeros(T, N, 8),
        act=torch.zeros(T, N, 1),
        logp=torch.zeros(T, N),
        rew=torch.zeros(T, N),
        done=torch.zeros(T, N),
        val=torch.zeros(T, N),
        last_obs=None,
        episode_lengths=[],
    )
    for t in range(T):
        o = torch.as_tensor(obs)
        a, logp, v = model.act(o)
        obs, r, term, trunc, final_obs = env.step(a[:, 0].numpy())
        r = torch.as_tensor(r)
        # Bootstrap episodes cut off by the time limit rather than by falling.
        if trunc.any():
            with torch.no_grad():
                r[trunc] += gamma * model.value(torch.as_tensor(final_obs[trunc]))
        buf.obs[t], buf.act[t], buf.logp[t], buf.val[t] = o, a, logp, v
        buf.rew[t] = r
        buf.done[t] = torch.as_tensor(term | trunc, dtype=torch.float32)

        ep_len += 1
        for i in np.flatnonzero(term | trunc):
            buf.episode_lengths.append(int(ep_len[i]))
            ep_len[i] = 0
    buf.last_obs = obs
    return buf


def compute_gae(buf, next_value, gamma, lam):
    """Generalized advantage estimates and returns for a rollout."""
    T, N = buf.rew.shape
    adv = torch.zeros(T, N)
    last = torch.zeros(N)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else buf.val[t + 1]
        nonterm = 1.0 - buf.done[t]
        delta = buf.rew[t] + gamma * nv * nonterm - buf.val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + buf.val


def ppo_update(model, opt, buf, adv, ret, cfg):
    """Clipped-objective PPO update over several epochs of minibatches."""
    b_obs, b_act = buf.obs.reshape(-1, 8), buf.act.reshape(-1, 1)
    b_logp, b_val = buf.logp.reshape(-1), buf.val.reshape(-1)
    b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
    size = b_obs.shape[0]
    for _ in range(cfg.epochs):
        perm = torch.randperm(size)
        for s in range(0, size, cfg.minibatch):
            mb = perm[s : s + cfg.minibatch]
            d = model.dist(b_obs[mb])
            logp = d.log_prob(b_act[mb]).sum(-1)
            ratio = (logp - b_logp[mb]).exp()
            a_mb = b_adv[mb]
            a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
            pg_loss = -torch.min(ratio * a_mb, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_mb).mean()
            v = model.value(b_obs[mb])
            v_clip = b_val[mb] + (v - b_val[mb]).clamp(-cfg.clip, cfg.clip)
            v_loss = 0.5 * torch.max((v - b_ret[mb]) ** 2, (v_clip - b_ret[mb]) ** 2).mean()
            loss = pg_loss + 0.5 * v_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()


def train(cfg: Config):
    """Run PPO training; returns the trained model."""
    log = print if cfg.verbose else (lambda *a, **k: None)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)

    env = VecCartPendulumEnv(cfg.n_envs, init_angle=cfg.start_angle, seed=cfg.seed)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    T, N = cfg.rollout, cfg.n_envs
    n_updates = max(1, cfg.steps // (T * N))
    obs = env.reset()
    model.obs_norm.update(obs)
    ep_len = np.zeros(N, dtype=np.int64)
    recent_lens = []
    best = -1.0
    t0 = time.time()

    for update in range(1, n_updates + 1):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - (update - 1) / n_updates)

        buf = collect_rollout(model, env, obs, ep_len, T, cfg.gamma)
        obs = buf.last_obs
        recent_lens = (recent_lens + buf.episode_lengths)[-200:]
        with torch.no_grad():
            next_v = model.value(torch.as_tensor(obs))
        adv, ret = compute_gae(buf, next_v, cfg.gamma, cfg.lam)
        ppo_update(model, opt, buf, adv, ret, cfg)
        # Update normalizer statistics only between rollouts.
        model.obs_norm.update(buf.obs.reshape(-1, 8))

        if update % cfg.eval_every == 0 or update == n_updates:
            model.eval()
            fn = model_policy(model)
            cur = evaluate_batch(fn, min(200, cfg.eval_episodes), env.init_angle, seed=update)
            full = evaluate_batch(fn, cfg.eval_episodes, cfg.final_angle, seed=999)
            model.train()

            mean_len = np.mean(recent_lens) * DT if recent_lens else 0.0
            log(
                f"update {update:4d}/{n_updates} | steps {update * T * N / 1e6:6.2f}M | "
                f"{time.time() - t0:6.0f}s | train-angle ±{env.init_angle:.2f} "
                f"train ep {mean_len:5.2f}s | eval@train {cur['success_rate'] * 100:5.1f}% | "
                f"eval@±{cfg.final_angle}: mean {full['mean_time']:5.2f}s "
                f"full-20s {full['success_rate'] * 100:5.1f}% | std {model.log_std.exp().item():.3f}",
                flush=True,
            )

            if cur["success_rate"] >= 0.9 and env.init_angle < cfg.final_angle:
                env.init_angle = min(cfg.final_angle, env.init_angle + 0.05)
                log(f"  curriculum: start angles widened to ±{env.init_angle:.2f} rad")

            score = full["success_rate"] + full["mean_time"] / 1000
            model.save(os.path.join(cfg.out, "latest.pt"), update=update, eval=full["success_rate"])
            if score > best:
                best = score
                model.save(
                    os.path.join(cfg.out, "best.pt"),
                    update=update,
                    eval=full["success_rate"],
                    mean_time=full["mean_time"],
                )
                log(f"  new best: {full['success_rate'] * 100:.1f}% full 20 s, mean {full['mean_time']:.2f} s")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = Config()
    for name, value in vars(defaults).items():
        if name == "verbose":
            continue
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    torch.set_num_threads(4)
    train(Config(**vars(ap.parse_args(argv))))


if __name__ == "__main__":
    main()
