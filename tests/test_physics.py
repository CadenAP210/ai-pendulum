"""Physics checks against analytic results and conservation laws."""

import numpy as np
import pytest

from ai_pendulum.physics import CartDoublePendulum


def linearize(p, s0):
    eps = 1e-6
    return np.stack(
        [(p.derivatives(s0 + eps * e, 0.0) - p.derivatives(s0 - eps * e, 0.0)) / (2 * eps) for e in np.eye(6)],
        axis=1,
    )


def energy_and_momentum(p, s):
    """Total energy and horizontal momentum, written independently of physics.py."""
    x, t1, t2, dx, d1, d2 = s
    v1x, v1y = dx + p.l1 * np.cos(t1) * d1, -p.l1 * np.sin(t1) * d1
    v2x, v2y = v1x + p.l2 * np.cos(t2) * d2, v1y - p.l2 * np.sin(t2) * d2
    kinetic = 0.5 * p.M * dx**2 + 0.5 * p.m1 * (v1x**2 + v1y**2) + 0.5 * p.m2 * (v2x**2 + v2y**2)
    potential = p.m1 * p.g * p.l1 * np.cos(t1) + p.m2 * p.g * (p.l1 * np.cos(t1) + p.l2 * np.cos(t2))
    return kinetic + potential, p.M * dx + p.m1 * v1x + p.m2 * v2x


def test_energy_and_momentum_conserved_without_force():
    p = CartDoublePendulum()
    s = np.array([0.0, 2.0, -1.0, 0.3, 1.0, -2.0])  # large, chaotic motion
    e0, p0 = energy_and_momentum(p, s)
    for _ in range(1000):
        s = p.step(s, 0.0, dt=0.002)
    e1, p1 = energy_and_momentum(p, s)
    assert abs(e1 - e0) / abs(e0) < 1e-4
    assert abs(p1 - p0) < 1e-6


def test_force_changes_momentum_by_impulse():
    p = CartDoublePendulum()
    s = np.array([0.0, 0.1, -0.2, 0.0, 0.0, 0.0])
    _, p0 = energy_and_momentum(p, s)
    for _ in range(500):
        s = p.step(s, 3.0, dt=0.002)
    _, p1 = energy_and_momentum(p, s)
    assert p1 - p0 == pytest.approx(3.0 * 1.0, rel=1e-6)  # impulse = F * t


@pytest.mark.parametrize("theta", [0.0, np.pi])
def test_upright_and_hanging_are_equilibria(theta):
    p = CartDoublePendulum()
    s = np.array([0.5, theta, theta, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(p.derivatives(s, 0.0), 0.0, atol=1e-12)


def test_fixed_base_double_pendulum_normal_modes():
    # With a very heavy cart the base is fixed. For equal masses and lengths the
    # small-oscillation frequencies are w^2 = (g/l)(2 ± sqrt 2).
    p = CartDoublePendulum(M=1e9, m1=0.3, m2=0.3, l1=0.6, l2=0.6)
    eig = np.linalg.eigvals(linearize(p, np.array([0, np.pi, np.pi, 0, 0, 0])))
    w = np.sort(np.abs(eig.imag[eig.imag > 1e-6]))
    expected = np.sqrt(p.g / p.l1 * np.array([2 - np.sqrt(2), 2 + np.sqrt(2)]))
    np.testing.assert_allclose(w, expected, rtol=1e-5)

    # Upright, the same modes are unstable with growth rates lambda^2 = (g/l)(2 ± sqrt 2).
    eig = np.linalg.eigvals(linearize(p, np.zeros(6)))
    lam = np.sort(eig.real[eig.real > 1e-6])
    np.testing.assert_allclose(lam, expected, rtol=1e-5)


def test_cart_pendulum_limit_frequency():
    # With a negligible second link, the hanging pendulum on a free cart oscillates at
    # w^2 = (g/l1)(M + m1)/M.
    p = CartDoublePendulum(M=1.0, m1=0.3, m2=1e-7, l1=0.6, l2=0.6)
    eig = np.linalg.eigvals(linearize(p, np.array([0, np.pi, np.pi, 0, 0, 0])))
    w = np.abs(eig.imag[eig.imag > 1e-6])
    expected = np.sqrt(p.g / p.l1 * (p.M + p.m1) / p.M)
    assert np.min(np.abs(w - expected)) < 1e-4 * expected


def test_push_moves_cart_forward_and_tips_pendulum_back():
    p = CartDoublePendulum()
    d = p.derivatives(np.zeros(6), 10.0)
    assert d[3] > 0  # cart accelerates in the force direction
    assert d[4] < 0  # lower link tips the other way


def test_batch_matches_single():
    p = CartDoublePendulum()
    rng = np.random.default_rng(0)
    states, forces = rng.normal(size=(8, 6)), rng.normal(size=8)
    batched = p.step(states, forces)
    single = np.stack([p.step(states[i], forces[i]) for i in range(8)])
    np.testing.assert_allclose(batched, single, rtol=1e-12)


def test_rk4_is_fourth_order():
    p = CartDoublePendulum()
    s0 = np.array([0.0, 0.5, -0.3, 0.0, 0.2, 0.1])

    def run(dt, total=0.4):
        s = s0.copy()
        for _ in range(round(total / dt)):
            s = p.step(s, 1.0, dt)
        return s

    ref = run(0.4 / 1024)
    e1 = np.linalg.norm(run(0.02) - ref)
    e2 = np.linalg.norm(run(0.01) - ref)
    assert 12 < e1 / e2 < 20  # halving dt should cut the error ~16x
