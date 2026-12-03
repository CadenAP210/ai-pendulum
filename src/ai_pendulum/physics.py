"""Equations of motion for a cart carrying a two-link inverted pendulum."""

import numpy as np


class CartDoublePendulum:
    """Cart with two point-mass pendulum links. Angles are absolute, 0 = upright.

    State is [x, th1, th2, dx, dth1, dth2]. All methods accept a single state of
    shape (6,) or a batch of shape (N, 6) with a matching force of shape (N,).
    """

    def __init__(self, M=1.0, m1=0.3, m2=0.3, l1=0.6, l2=0.6, g=9.81):
        self.M = M
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g

    def derivatives(self, state, force):
        state = np.asarray(state, dtype=np.float64)
        single = state.ndim == 1
        s = np.atleast_2d(state)
        f = np.broadcast_to(np.asarray(force, dtype=np.float64), s.shape[:1])

        x, th1, th2, dx, dth1, dth2 = s.T
        s1, c1 = np.sin(th1), np.cos(th1)
        s2, c2 = np.sin(th2), np.cos(th2)
        s12, c12 = np.sin(th1 - th2), np.cos(th1 - th2)

        M, m1, m2, l1, l2, g = self.M, self.m1, self.m2, self.l1, self.l2, self.g
        n = s.shape[0]

        mat = np.empty((n, 3, 3))
        mat[:, 0, 0] = M + m1 + m2
        mat[:, 0, 1] = mat[:, 1, 0] = (m1 + m2) * l1 * c1
        mat[:, 0, 2] = mat[:, 2, 0] = m2 * l2 * c2
        mat[:, 1, 1] = (m1 + m2) * l1**2
        mat[:, 1, 2] = mat[:, 2, 1] = m2 * l1 * l2 * c12
        mat[:, 2, 2] = m2 * l2**2

        b = np.stack(
            [
                f + (m1 + m2) * l1 * dth1**2 * s1 + m2 * l2 * dth2**2 * s2,
                (m1 + m2) * g * l1 * s1 - m2 * l1 * l2 * dth2**2 * s12,
                m2 * g * l2 * s2 + m2 * l1 * l2 * dth1**2 * s12,
            ],
            axis=1,
        )

        q_ddot = np.linalg.solve(mat, b[..., None])[..., 0]
        out = np.concatenate([s[:, 3:], q_ddot], axis=1)
        return out[0] if single else out

    def step(self, state, force, dt=0.02):
        k1 = self.derivatives(state, force)
        k2 = self.derivatives(state + dt / 2 * k1, force)
        k3 = self.derivatives(state + dt / 2 * k2, force)
        k4 = self.derivatives(state + dt * k3, force)
        return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
