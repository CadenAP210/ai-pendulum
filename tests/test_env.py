import numpy as np
import pytest

from ai_pendulum.env import CartPendulumEnv, VecCartPendulumEnv, compute_reward, is_fallen, make_obs, wrap


def test_make_obs_layout():
    s = np.array([0.1, 0.2, -0.3, 0.4, 0.5, 0.6])
    expected = [0.1, np.cos(0.2), np.sin(0.2), np.cos(-0.3), np.sin(-0.3), 0.4, 0.5, 0.6]
    np.testing.assert_allclose(make_obs(s), expected, rtol=1e-6)
    assert make_obs(np.zeros((5, 6))).shape == (5, 8)


def test_wrap():
    np.testing.assert_allclose(wrap(np.array([0.0, 2 * np.pi + 0.1, -np.pi - 0.1])), [0.0, 0.1, np.pi - 0.1])


def test_reward_is_one_when_upright_centred_and_idle():
    assert compute_reward(np.zeros(6), 0.0) == pytest.approx(1.0)
    s = np.array([1.0, np.pi, 0.0, 0, 0, 0])
    assert compute_reward(s, 1.0) == pytest.approx(0.5 * (-1 + 1) - 0.05 - 0.001)


def test_is_fallen():
    assert not is_fallen(np.zeros(6), 2.4, np.pi / 2)
    assert is_fallen(np.array([0, 1.7, 0, 0, 0, 0]), 2.4, np.pi / 2)
    assert is_fallen(np.array([0, 0, -1.7, 0, 0, 0]), 2.4, np.pi / 2)
    assert is_fallen(np.array([2.5, 0, 0, 0, 0, 0]), 2.4, np.pi / 2)
    assert not is_fallen(np.array([0, 2 * np.pi + 0.1, 0, 0, 0, 0]), 2.4, np.pi / 2)  # wrapped


def test_reset_samples_within_init_angle():
    env = CartPendulumEnv(init_angle=0.1)
    for _ in range(50):
        env.reset()
        assert np.all(np.abs(env.state[1:3]) <= 0.1)
        assert np.all(env.state[[0, 3, 4, 5]] == 0)


def test_balanced_upright_runs_until_time_limit():
    env = CartPendulumEnv(max_steps=50)
    env.reset(state=np.zeros(6))
    for i in range(50):
        _, reward, done = env.step(0.0)
        assert reward == pytest.approx(1.0)
        assert done == (i == 49)
    assert env.time_up == pytest.approx(1.0)


def test_episode_ends_when_pendulum_falls():
    env = CartPendulumEnv()
    env.reset(state=[0, 0.2, 0.2, 0, 0, 0])
    done = False
    while not done:
        _, _, done = env.step(0.0)
    assert env.step_count < env.max_steps
    assert np.abs(wrap(env.state[1:3])).max() > np.pi / 2


def test_vec_env_terminated_vs_truncated_and_autoreset():
    env = VecCartPendulumEnv(n_envs=2, max_steps=3, init_angle=0.05, seed=0)
    env.reset()
    env.state[0] = 0.0  # balanced exactly: only the time limit can end it
    env.state[1] = [0, 1.6, 0, 0, 0, 0]  # already past 90 degrees
    _, _, term, trunc, final = env.step(np.zeros(2))
    assert term.tolist() == [False, True] and trunc.tolist() == [False, False]
    assert final[1, 2] > np.sin(1.5)  # final obs is the fallen state, not the reset one
    assert env.steps[1] == 0 and abs(env.state[1, 1]) <= 0.05  # auto-reset

    env.step(np.zeros(2))
    _, _, term, trunc, _ = env.step(np.zeros(2))
    assert trunc[0] and not term[0]
