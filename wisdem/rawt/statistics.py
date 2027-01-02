"""Statistics of a random response from the moments of its spectrum, with derivatives.

The moments are m_n = integral of f^n S(f) df for n = 0, 1, 2 and 4, with f in Hz and one-sided S.
"""

import numpy as np
from scipy.special import gamma, hyp1f1

ORDERS = (0, 1, 2, 4)
EULER = 0.5772156649015329


def _shape(m):
    """Peaks per second, and D1, Q, D2, R, D3 of Dirlik's distribution of ranges.

    With the range over 2 sqrt(m0), D1 is the share of an exponential distribution with the mean Q, and D2 and D3 are those of Rayleigh distributions with the
    sizes R and 1.  If all energy is at one frequency, only the last one is left.  Works for complex moments.
    """
    m0, m1, m2, m4 = m
    g = m2 / np.sqrt(m0 * m4)
    narrow = np.real(g) > 1 - 1e-6
    with np.errstate(all="ignore"):
        x = m1 / m0 * np.sqrt(m2 / m4)
        D1 = 2 * (x - g**2) / (1 + g**2)
        R = (g - x - D1**2) / (1 - g - D1 + D1**2)
        D2 = (1 - g - D1 + D1**2) / (1 - R)
        D3 = 1 - D1 - D2
        Q = 1.25 * (g - D3 - D2 * R) / D1
        size = np.where(np.real(R) < 0, -R, R)
        peaks = np.where(narrow, np.sqrt(m2 / m0), np.sqrt(m4 / m2))
    at = lambda v, other: np.where(narrow, other, v)
    return peaks, at(D1, 0.0), at(Q, 1.0), at(D2, 0.0), at(size, 1.0), at(D3, 1.0)


def _dirlik(m, k):
    """log of the mean of (range^k) per second from Dirlik's formula.  Works for complex moments."""
    peaks, D1, Q, D2, R, D3 = _shape(m)
    terms = D1 * Q**k * gamma(1 + k) + 2 ** (k / 2) * gamma(1 + k / 2) * (D2 * R**k + D3)
    return np.log(peaks * terms) + 0.5 * k * np.log(4 * m[0])


def damage_equivalent(m, k, frequency=1.0, derivatives=False):
    """Range of a load of constant amplitude with the same fatigue damage.

    Parameters
    ----------
    m : (4, ...)
        moments of order 0, 1, 2 and 4
    k : float
        slope of the S-N curve
    frequency : float
        cycles per second of the equivalent load
    derivatives : bool
        also return those with respect to m
    """
    m = np.asarray(m, float)
    shape = m.shape
    m = m.reshape(4, -1)
    still = m[0] <= 0
    safe = np.where(still, np.array([1.0, 1.0, 1.1, 2.0])[:, None], m)

    def value(y):
        return np.exp((_dirlik(y, k) - np.log(frequency)) / k)

    d = np.where(still, 0.0, value(safe)).reshape(shape[1:])
    if not derivatives:
        return d
    J = np.empty_like(m)
    for i in range(4):
        y = safe.astype(complex)
        y[i] += 1e-30j * safe[i]
        J[i] = np.where(still, 0.0, value(y).imag / (1e-30 * safe[i]))
    return d, J.reshape(shape)


def peak_factor(m, duration, derivatives=False):
    """Expected largest value during a time (s), in standard deviations (Davenport)."""
    m = np.asarray(m, float)
    still = m[0] <= 0
    m0, m2 = np.where(still, 1.0, m[0]), np.where(still, 1.0, m[2])
    n = np.maximum(np.sqrt(m2 / m0) * duration, 2.0)  # crossings of the mean
    a = np.sqrt(2 * np.log(n))
    g = np.where(still, 0.0, a + EULER / a)
    if not derivatives:
        return g
    dn = np.where(still | (np.sqrt(m2 / m0) * duration <= 2.0), 0.0, (1 - EULER / a**2) / a)  # d g / d log n
    return g, np.array([-0.5 * dn / m0, 0 * m0, 0.5 * dn / m2, 0 * m0])


def damage_equivalent_mixed(m, d, k, frequency=1.0, derivatives=False):
    """`damage_equivalent` for a random load with moments m plus loads that repeat regularly with moments d (4, ...).

    The formula of Dirlik takes everything as random.  That is corrected by the ratio of the mean of the k-th power of the size of a slowly
    varying sine wave with random parts (Rice distribution) to that of a random load with the same variance.  It is exact for a random load of narrow band, and
    for a single sine wave.  Counted cycles of simulated signals differ by up to 7%.
    """
    m, d = np.asarray(m, float), np.asarray(d, float)
    m = np.maximum(m, 1e-12 * d)
    D = damage_equivalent(m + d, k, frequency, derivatives)
    m0, d0 = np.where(m[0] + d[0] > 0, m[0], 1.0), d[0]
    K = d0 / m0
    F = hyp1f1(-k / 2, 1, -K)
    y = F / (1 + K) ** (k / 2)
    if not derivatives:
        return D * y ** (1 / k)
    D, J = D
    factor = y ** (1 / k)
    dF = k / 2 * hyp1f1(1 - k / 2, 2, -K)
    slope = factor * (dF / F - k / 2 / (1 + K)) / k  # by K
    by_m, by_d = J * factor, J * factor
    by_m[0] -= D * slope * K / m0
    by_d[0] += D * slope / m0
    return D * factor, by_m, by_d
