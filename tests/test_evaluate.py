import numpy as np
import pytest

from ai_pendulum.env import CartPendulumEnv
from ai_pendulum.evaluate import GOALS, evaluate_batch, initial_states, lqr_gain, lqr_policy, main
from ai_pendulum.physics import CartDoublePendulum


def sequential_times(policy_fn, n, init_angle, seed):
    """Reference implementation: one episode at a time with the single env."""
    times = []
    for s0 in initial_states(n, init_angle, seed):
        env = CartPendulumEnv()
        obs = env.reset(state=s0)
        done = False
        while not done:
            obs, _, done = env.step(policy_fn(obs[None])[0])
        times.append(env.time_up)
    return np.array(times)


@pytest.mark.parametrize("policy", [lambda o: np.zeros(len(o)), lqr_policy()], ids=["none", "lqr"])
def test_batch_evaluation_matches_sequential(policy):
    r = evaluate_batch(policy, n_episodes=6, init_angle=0.3, seed=7)
    np.testing.assert_allclose(r["times"], sequential_times(policy, 6, 0.3, 7))


def test_no_control_falls_quickly():
    r = evaluate_batch(lambda o: np.zeros(len(o)), n_episodes=100)
    assert r["success_rate"] == 0
    assert 0.3 < r["mean_time"] < 1.0


def test_lqr_closed_loop_is_stable():
    p = CartDoublePendulum()
    K = lqr_gain(p)
    eps, s0 = 1e-6, np.zeros(6)
    A = np.stack(
        [(p.derivatives(s0 + eps * e, 0) - p.derivatives(s0 - eps * e, 0)) / (2 * eps) for e in np.eye(6)], axis=1
    )
    B = ((p.derivatives(s0, eps) - p.derivatives(s0, -eps)) / (2 * eps))[:, None]
    assert np.all(np.linalg.eigvals(A - B @ K[None]).real < 0)


def test_lqr_balances_small_starts():
    r = evaluate_batch(lqr_policy(), n_episodes=20, init_angle=0.05)
    assert r["success_rate"] == 1.0


def test_goals():
    checks = [c for _, c in GOALS]
    r = {"mean_time": 6.0, "success_rate": 0.6}
    assert [c(r) for c in checks] == [True, True, True, False]


def test_cli_baseline(capsys):
    # Console scripts call sys.exit(main()), so main must return None (exit code 0).
    assert main(["--baseline", "none", "--episodes", "10"]) is None
    assert "No control" in capsys.readouterr().out


def test_bundled_model_meets_stage_3():
    from pathlib import Path

    from ai_pendulum.agent import ActorCritic
    from ai_pendulum.evaluate import model_policy

    model, _ = ActorCritic.load(Path(__file__).parent.parent / "models" / "best.pt")
    r = evaluate_batch(model_policy(model), n_episodes=1000)
    assert r["success_rate"] >= 0.5
