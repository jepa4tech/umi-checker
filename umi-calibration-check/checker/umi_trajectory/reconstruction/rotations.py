"""Integrate angular velocities and keep xyzw signs consistent."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def hemisphere(q):
    jumps = np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0)
    return q * np.r_[1.0, np.cumprod(jumps)][:, None]


def gyro(t, w):
    step = R.from_rotvec((w[1:] + w[:-1]) * 0.5 * np.diff(t)[:, None]).as_matrix()
    a = np.empty((len(t), 3, 3))
    a[0] = np.eye(3)
    for i, m in enumerate(step):
        a[i + 1] = a[i] @ m
    return R.from_matrix(a)
