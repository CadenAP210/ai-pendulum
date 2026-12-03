import numpy as np
import torch

from ai_pendulum.agent import ActorCritic
from ai_pendulum.env import VecCartPendulumEnv
from ai_pendulum.train import Config, Rollout, collect_rollout, compute_gae, train


def test_stored_log_probs_match_policy_after_rollout():
    # Regression: the normalizer used to change mid-rollout, so the PPO ratio
    # was not 1 before the first gradient step.
    torch.manual_seed(0)
    model = ActorCritic()
    env = VecCartPendulumEnv(8, seed=0)
    obs = env.reset()
    model.obs_norm.update(obs)
    buf = collect_rollout(model, env, obs, np.zeros(8, dtype=np.int64), T=130, gamma=0.99)
    with torch.no_grad():
        logp = model.dist(buf.obs.reshape(-1, 8)).log_prob(buf.act.reshape(-1, 1)).sum(-1)
    torch.testing.assert_close(logp, buf.logp.reshape(-1))


def make_buf(rew, done, val):
    T, N = rew.shape
    z = torch.zeros(T, N)
    return Rollout(z, z[..., None], z, rew, done, val, None, [])


def test_gae_lambda_one_gives_discounted_returns():
    rew = torch.tensor([[1.0], [2.0], [3.0]])
    buf = make_buf(rew, torch.zeros(3, 1), torch.zeros(3, 1))
    _, ret = compute_gae(buf, next_value=torch.tensor([10.0]), gamma=0.5, lam=1.0)
    expected = [1 + 0.5 * 2 + 0.25 * 3 + 0.125 * 10, 2 + 0.5 * 3 + 0.25 * 10, 3 + 0.5 * 10]
    torch.testing.assert_close(ret[:, 0], torch.tensor(expected))


def test_gae_stops_at_episode_end():
    rew = torch.tensor([[1.0], [2.0]])
    buf = make_buf(rew, torch.tensor([[1.0], [0.0]]), torch.zeros(2, 1))
    _, ret = compute_gae(buf, next_value=torch.tensor([10.0]), gamma=0.5, lam=1.0)
    torch.testing.assert_close(ret[:, 0], torch.tensor([1.0, 2.0 + 5.0]))


def test_short_training_run_writes_loadable_checkpoints(tmp_path):
    cfg = Config(
        steps=2 * 8 * 32,
        n_envs=8,
        rollout=32,
        minibatch=64,
        epochs=2,
        eval_every=1,
        eval_episodes=4,
        out=str(tmp_path),
        verbose=False,
    )
    train(cfg)
    for name in ("best.pt", "latest.pt"):
        model, ckpt = ActorCritic.load(tmp_path / name)
        assert "eval" in ckpt
