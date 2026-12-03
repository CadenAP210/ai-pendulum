import numpy as np
import torch

from ai_pendulum.agent import ActorCritic, RunningNorm


def test_running_norm_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, size=(1000, 8))
    norm = RunningNorm(8)
    for chunk in np.array_split(data, 7):
        norm.update(chunk)
    np.testing.assert_allclose(norm.mean.numpy(), data.mean(0), rtol=1e-6)
    np.testing.assert_allclose(norm.var.numpy(), data.var(0), rtol=1e-5)


def test_act_log_prob_matches_gaussian_formula():
    torch.manual_seed(0)
    model = ActorCritic()
    obs = torch.randn(5, 8)
    a, logp, v = model.act(obs)
    assert a.shape == (5, 1) and logp.shape == (5,) and v.shape == (5,)
    with torch.no_grad():
        mu, std = model.actor(model.obs_norm(obs)), model.log_std.exp()
    expected = -((a - mu) ** 2) / (2 * std**2) - torch.log(std) - 0.5 * np.log(2 * np.pi)
    torch.testing.assert_close(logp, expected.sum(-1))


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = ActorCritic()
    model.obs_norm.update(np.random.default_rng(1).normal(size=(100, 8)))
    path = tmp_path / "m.pt"
    model.save(path, update=3)
    loaded, ckpt = ActorCritic.load(path)
    obs = torch.randn(4, 8)
    torch.testing.assert_close(loaded.dist(obs).mean, model.dist(obs).mean)
    torch.testing.assert_close(loaded.value(obs), model.value(obs))
    assert ckpt["update"] == 3
