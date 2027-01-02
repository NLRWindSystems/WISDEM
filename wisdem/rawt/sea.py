"""Waves, their loads on upright cylinders, and the drag of the water in random motion.

The theory is linear: loads act up to the still water line.  Motions vary as exp(i w t).  Heights z are 0 at the still water and negative below.
"""

import numpy as np
from scipy.special import ellipe, ellipk, hankel2


def wave_number(w, depth, gravity=9.80665):
    """Wave numbers (1/m) for angular frequencies w (rad/s)."""
    w = np.asarray(w, float)
    k0 = w**2 / gravity * depth
    x = np.where(k0 > 1, k0, np.sqrt(np.maximum(k0, 0)))  # k times depth
    for _ in range(50):
        t = np.tanh(x)
        slope = t + x * (1 - t**2)
        step = np.where(k0 > 0, (x * t - k0) / np.where(slope > 0, slope, 1.0), 0.0)
        x = x - step
        if np.all(np.abs(step) <= 1e-14 * np.maximum(x, 1e-300)):
            break
    return x / depth


def spectrum(f, wave):
    """One-sided spectrum (m^2/Hz) of the elevation for `rawt.turbine.Waves`: Pierson-Moskowitz or JONSWAP as in IEC 61400-3."""
    f = np.asarray(f, float)
    kind = str(wave.spectrum).upper()
    fp = 1 / wave.period
    if kind in ("PM", "PIERSON-MOSKOWITZ"):
        g = 1.0
    elif kind == "JONSWAP":
        g = wave.gamma
        if g is None:
            ratio = wave.period / np.sqrt(wave.height) if wave.height > 0 else np.inf
            g = 5.0 if ratio <= 3.6 else 1.0 if ratio > 5 else np.exp(5.75 - 1.15 * ratio)
    else:
        raise ValueError("unknown wave spectrum {}: use JONSWAP or PM".format(wave.spectrum))
    S = np.zeros(f.shape)
    at = f > 0
    x = f[at] / fp
    width = np.where(x <= 1, 0.07, 0.09)
    S[at] = 0.3125 * wave.height**2 / fp * x**-5 * np.exp(-1.25 * x**-4) * (1 - 0.287 * np.log(g)) * g ** np.exp(-0.5 * ((x - 1) / width) ** 2)
    return S


def velocity(w, k, z, depth):
    """Horizontal velocity (1/s) of the water at heights z for waves of 1 m amplitude: (w, z)."""
    k, z = k[:, None], np.asarray(z)[None, :]
    # w cosh(k (z + h)) / sinh(k h) without large numbers
    return w[:, None] * (np.exp(k * z) + np.exp(-k * (z + 2 * depth))) / -np.expm1(-2 * k * depth)


def element_velocity(w, k, lower, upper, depth):
    """The same averaged over intervals of height."""
    x, c = np.polynomial.legendre.leggauss(4)
    return sum(0.5 * b * velocity(w, k, 0.5 * (lower + upper) + 0.5 * a * (upper - lower), depth) for a, b in zip(x, c))


def kinematics(w, k, r, heading, depth, rho=1025.0, gravity=9.80665, derivative=False):
    """Velocity of the water, and pressure, at positions r (n, 3) for a wave of 1 m amplitude: (w, n, 4).

    heading (rad) is the direction of travel.  The phase is that at the origin.  With `derivative`, also the derivatives with respect to r: (w, n, 4, 3).
    """
    e = np.array([np.cos(heading), np.sin(heading)])
    K, z = k[:, None], r[None, :, 2]
    phase = np.exp(-1j * K * (r[:, :2] @ e)[None, :])
    up, down = np.exp(K * z), np.exp(-K * (z + 2 * depth))
    one = w[:, None] / -np.expm1(-2 * K * depth)
    p0 = rho * gravity / (1 + np.exp(-2 * K * depth))
    c, s = one * (up + down) * phase, 1j * one * (up - down) * phase
    p = p0 * (up + down) * phase
    y = np.stack((c * e[0], c * e[1], s, p), axis=2)
    if not derivative:
        return y
    across = -1j * K[:, :, None] * y
    dz = np.stack((K * one * (up - down) * phase * e[0], K * one * (up - down) * phase * e[1], 1j * K * one * (up + down) * phase, K * p0 * (up - down) * phase), axis=2)
    return y, np.stack((across * e[0], across * e[1], dz), axis=3)


def diffraction(x, derivative=False):
    """MacCamy and Fuchs: inertia coefficient of an upright cylinder for x = wave number times radius.  Complex, 2 for long waves.

    The load per length is density times area times this times the acceleration of the undisturbed water at the axis.
    """
    x = np.asarray(x, float)
    small = x < 1e-4
    y = np.where(small, 1.0, x)
    H0, H1 = hankel2(0, y), hankel2(1, y)
    d = H0 - H1 / y  # slope of H1
    c = np.where(small, 2.0, -4j / (np.pi * y**2 * d))
    if not derivative:
        return c
    second = -d / y - (1 - 1 / y**2) * H1
    return c, np.where(small, 0.0, -c * (2 / y + second / d))


def drag_damping(C, derivative=False):
    """Linear damping that takes the place of quadratic drag |u| u in random motion, by least squares of the error.

    Parameters
    ----------
    C : (n, 3)
        variances xx, yy and covariance xy of the velocity u, which has a normal distribution with zero mean

    Returns
    -------
    b : (n, 3)
        mean of the derivative of |u| u with respect to u: xx, yy and xy.  In one direction it is sqrt(8 / pi) times the standard deviation.
    J : (n, 3, 3), optional
        derivatives of b with respect to C
    """
    C = np.asarray(C, float)
    mean, half, xy = 0.5 * (C[:, 0] + C[:, 1]), 0.5 * (C[:, 0] - C[:, 1]), C[:, 2]
    size = np.hypot(half, xy)
    big = mean + size
    still = big <= 0
    p1 = np.where(still, 1.0, big)
    # the log of the ellipse's axes has no value for motion in only one direction
    p2 = np.clip(np.where(still, 1.0, mean - size), 1e-14 * p1, p1)
    m = 1 - p2 / p1
    E, K = ellipe(m), ellipk(m)
    s, q = np.sqrt(2 * p1 / np.pi), p2 / p1
    # mean of |u| is s E.  Along the axes of the ellipse: b_i = mean of |u| + mean of u_i^2 / |u|
    near = m < 1e-3  # series, as the parts cancel
    mm = np.where(near, 1.0, m)
    A1 = np.where(near, np.pi / 4 * (1 + m / 8 + 3 * m**2 / 64), (E - q * K) / mm)  # integral of cos^2 / sqrt(1 - m sin^2)
    A2 = np.where(near, np.pi / 4 * (1 + 3 * m / 8 + 15 * m**2 / 64), (K - E) / mm)  # of sin^2
    b1, b2 = s * (E + A1), s * (E + q * A2)
    # back to x and y
    circle = size <= 1e-9 * p1
    r = np.where(circle, 1.0, size)
    c2, s2 = np.where(circle, 1.0, half / r), np.where(circle, 0.0, xy / r)
    bm, bh = 0.5 * (b1 + b2), 0.5 * (b1 - b2)
    b = np.where(still[:, None], 0.0, np.stack((bm + bh * c2, bm - bh * c2, bh * s2), axis=1))
    if not derivative:
        return b
    # with respect to the principal variances.  b is homogeneous of degree 1/2, and its matrix of derivatives is symmetric
    dE, dK = np.where(near, -np.pi / 8 * (1 + 3 * m / 8), (E - K) / (2 * mm)), np.where(near, np.pi / 8 * (1 + 9 * m / 8), (E - q * K) / (2 * mm * q))
    dA2 = np.where(near, np.pi / 4 * (3 / 8 + 15 * m / 32), (dK - dE - A2) / mm)
    d22 = s * (-dE / p1 + A2 / p1 - q * dA2 / p1)
    # b2 at fixed p1; m changes by p2 / p1^2 with p1
    d21 = 0.5 * b2 / p1 + s * (dE * q / p1 - q / p1 * A2 + q * dA2 * q / p1)
    d11 = (0.5 * b1 - p2 * d21) / p1
    D = np.zeros((len(C), 3, 3))
    R = np.where(circle, 0.5 * (d11 + d22 - 2 * d21), bh / r)  # turn of the axes
    total, across, skew = 0.25 * (d11 + d22 + 2 * d21), 0.25 * (d11 - d22), 0.25 * (d11 + d22 - 2 * d21)
    # changes of mean, half and xy of C -> of bm and of the two parts of bh
    dm = np.stack((np.full(len(C), 0.5), np.full(len(C), 0.5), np.zeros(len(C))), axis=1)
    dh = np.stack((np.full(len(C), 0.5), np.full(len(C), -0.5), np.zeros(len(C))), axis=1)
    dx = np.stack((np.zeros(len(C)), np.zeros(len(C)), np.ones(len(C))), axis=1)
    along, turn = c2[:, None] * dh + s2[:, None] * dx, -s2[:, None] * dh + c2[:, None] * dx
    dbm = 2 * total[:, None] * dm + 2 * across[:, None] * along
    dbh = 2 * across[:, None] * dm + 2 * skew[:, None] * along
    db_c, db_s = c2[:, None] * dbh - (s2 * R)[:, None] * turn, s2[:, None] * dbh + (c2 * R)[:, None] * turn
    D[:, 0], D[:, 1], D[:, 2] = dbm + db_c, dbm - db_c, db_s
    return b, np.where(still[:, None, None], 0.0, D)
