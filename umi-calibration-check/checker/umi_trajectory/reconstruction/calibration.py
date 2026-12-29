"""Estimate metric scale of each joint map using inertial constraints. Camera clock in seconds."""

import numpy as np
from numpy.linalg import norm
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .rotations import gyro

DT = 1001 / 60000
# Camera right/down/forward to the unpermuted HERO13 ZXY payload.
T = R.from_matrix([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])


def integral(t, x):
    return cumulative_trapezoid(x, t, axis=0, initial=0)


def second(t, x, k):
    z = integral(t, x)
    return interp1d(t, integral(t, z), axis=0)(k)


def calibrate(z, im):
    """Estimate time offset, mounting rotation, accelerometer bias, lever arm and scale."""
    z = z[(z[:, 0] * DT >= im[0, 0] + 0.05) & (z[:, 0] * DT <= im[-1, 0] - 0.09) & (z[:, 8] >= 30)]
    t = z[:, 0] * DT
    if len(z) < 22:
        raise ValueError("Insufficient visual overlap with IMU")
    cam = R.from_quat(z[:, 4:8])
    rot = Slerp(im[:, 0], gyro(im[:, 0], im[:, 1:4]))
    close = np.diff(t) < 0.21
    if close.sum() < 15:
        raise ValueError("Need at least 15 adjacent pairs of anchors")
    pair = cam[:-1].inv() * cam[1:]

    def err(x):
        u = R.from_rotvec(x[:3]) * T
        w = rot(t + x[3]) * u
        return (pair.inv() * (w[:-1].inv() * w[1:])).as_rotvec()

    def fun(x):
        return np.r_[err(x)[close].ravel(), x[:3] * 0.15, (x[3] - 0.03) * 0.15]

    sol = least_squares(
        fun,
        [0, 0, 0, 0.03],
        loss="soft_l1",
        f_scale=0.004,
        bounds=([-0.12] * 3 + [-0.04], [0.12] * 3 + [0.075]),
    )
    if not sol.success:
        raise ValueError("Mount fit failed to converge")
    e = norm(err(sol.x), axis=1)
    bad = np.r_[False, (e > 0.065)] & np.r_[(e > 0.065), False]
    keep = ~bad
    mount = R.from_rotvec(sol.x[:3]) * T
    dt = sol.x[3]
    z, t, cam = z[keep], t[keep], cam[keep]
    q = rot(t + dt)
    alignment = cam * mount.inv() * q.inv()
    u = im[:, 0] - dt
    grid = np.union1d(u[(u > t[0]) & (u < t[-1])], t)
    orient = Slerp(t, alignment)(grid) * rot(grid + dt)
    A = orient.as_matrix()
    force = orient.apply(interp1d(u, im[:, 4:7], axis=0)(grid))
    F = second(grid, force, t)
    B = second(grid, A, t)
    L = A[np.searchsorted(grid, t)]
    terms = []
    contiguous = (np.diff(t) < 0.21) & ((alignment[:-1].inv() * alignment[1:]).magnitude() < 0.055)
    # Symmetric second differences cancel unknown initial velocity. The
    # design jointly solves metric scale, gravity, accelerometer bias and
    # lever arm without crossing missing observations.
    for width in [1, 2, 3, 4, 5]:
        ticks = z[:, 0].astype(int)
        span = width * 12
        centers = np.where((ticks % 12 == 6) & np.isin(ticks - span, ticks) & np.isin(ticks + span, ticks))[0]
        left, right = [np.searchsorted(ticks, ticks[centers] + sign * span) for sign in [-1, 1]]
        gaps = np.r_[0, np.cumsum(~contiguous)]
        keep = gaps[left] == gaps[right]
        ix = centers[keep]
        if len(ix) < 5:
            continue

        differences = [(x[left[keep]] + x[right[keep]] - 2 * x[ix]) / (DT * span) ** 2 for x in (z[:, 1:4], F, B, L)]
        terms.append((width, *differences))
    if not terms:
        raise ValueError("No regularly spaced observations to estimate scale")
    if max(norm(term[1], axis=1).max() for term in terms) < 1.0e-8:
        raise ValueError("No translational excitation")

    def fit(terms):
        def res(x):
            s, g, b, l = x[0], x[1:4], x[4:7], x[7:]
            return np.vstack(
                [(s * P - f + g + B @ b - L @ l) / (0.12 + 0.004 / (0.2 * w) ** 2) for w, P, f, B, L in terms]
            )

        def fn(x):
            return np.r_[
                res(x).ravel(),
                (norm(x[1:4]) - 9.81) / 0.01,
                x[4:7] / 0.15,
                x[7:] / 0.025,
            ]

        x0 = np.r_[1.0, np.median(terms[0][2], axis=0), np.zeros(6)]
        fit = least_squares(fn, x0, loss="soft_l1", f_scale=1.0)
        if not fit.success:
            raise ValueError("Inertial fit failed to converge")
        return fit.x, np.percentile(norm(res(fit.x), axis=1), [50, 90])

    x, res = fit(terms)
    scales = {str(w): fit([term])[0][0] for term in terms for w in [term[0]]}
    meta = {
        "count": len(z),
        "dt": dt,
        "mount": sol.x[:3].tolist(),
        "degree_error": np.degrees(np.percentile(e[close], [50, 90, 99])).tolist(),
        "bias": x[4:7].tolist(),
        "up": x[1:4].tolist(),
        "lever": x[7:].tolist(),
        "scale": x[0],
        "individual": scales,
        "normalized_error": res.tolist(),
    }
    return meta, z, alignment


def screen(tracks):
    union = np.vstack(tracks)
    if not np.isfinite(union).all():
        raise ValueError("Nonfinite SfM")
    center = np.median(union[:, 1:4], axis=0)
    radius = np.median(np.linalg.norm(union[:, 1:4] - center, axis=1))
    if radius <= 1e-9:
        raise ValueError("No identifiable spatial scale")
    selected = [z[np.linalg.norm(z[:, 1:4] - center, axis=1) <= 10 * radius] for z in tracks]
    if any(len(s) < 0.9 * len(z) for s, z in zip(selected, tracks)):
        raise ValueError("Unstable map")
    return selected


def stable(t, alignment, points):
    q = alignment.as_quat()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0))[:, None]
    deviations = []
    for i, h in enumerate(t):
        ids = np.flatnonzero(abs(t - h) < 2.5)
        bins = np.floor((t[ids] - h) / 0.25).astype(int)
        locations = [np.median(q[ids[bins == b]], axis=0) for b in np.unique(bins)]
        median = R.from_quat(np.median(locations, axis=0))
        deviations.append(np.degrees((median.inv() * alignment[i]).magnitude()))
    return (np.asarray(deviations) < 2.25) & (points >= 40)


def quality(scales, g):
    size = norm(g, axis=1)
    scale = scales.mean()
    if min(size) < 1.0:
        raise ValueError("Invalid gravity estimate")
    angle = np.degrees(np.arccos(np.clip(g[0] @ g[1] / np.prod(size), -1, 1)))
    spread = np.ptp(scales) / max(scale, 1.0e-10)
    valid = bool(min(scales) > 0 and spread < 0.08 and angle < 2.0 and np.max(abs(size - 9.81)) < 0.5)
    return {
        "scale": scale,
        "up_diff_deg": angle,
        "scale_spread": spread,
        "valid": valid,
    }
