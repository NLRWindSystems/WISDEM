"""Turbulent wind: spectrum and coherence of IEC 61400-1, and what the blades of a turning rotor see of it.

Only the longitudinal component is used.  The Kaimal model of the standard gives no coherence for the other two, so that they
nearly average out over a rotor.
"""

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.interpolate import CubicSpline

CLASSES = {"A+": 0.18, "A": 0.16, "B": 0.14, "C": 0.12}


def deviation(U, turbulence):
    """Standard deviation (m/s) of the longitudinal wind, for a turbulence intensity or a class (normal turbulence model)."""
    if isinstance(turbulence, str):
        if turbulence not in CLASSES:
            raise ValueError("unknown turbulence class {}: use {} or an intensity".format(turbulence, ", ".join(CLASSES)))
        return CLASSES[turbulence] * (0.75 * U + 5.6)
    return float(turbulence) * U


def scale(height):
    """Longitudinal turbulence scale parameter (m)."""
    return 0.7 * min(height, 60.0)


def kaimal(f, U, sigma, height):
    """One-sided spectrum ((m/s)^2/Hz) of the longitudinal component at frequencies f (Hz)."""
    x = 8.1 * scale(height) / U
    return 4 * sigma**2 * x / (1 + 6 * np.abs(f) * x) ** (5 / 3)


def coherence(f, distance, U, height):
    """Square root of the coherence: the correlation of the Fourier coefficients at two points."""
    return np.exp(-12 * distance * np.sqrt((f / U) ** 2 + (0.12 / (8.1 * scale(height))) ** 2))


def _coarse(top):
    return np.concatenate(([0.0], np.geomspace(1e-4, top, 90)))


class Interpolated:
    """A smooth function of frequency, from values at a few of them.  Even in f."""

    def __init__(self, f, values):
        self._s = CubicSpline(np.log(f + 1e-3), values, axis=0)

    def __call__(self, f):
        return self._s(np.log(np.abs(f) + 1e-3))


class SpeedChanges:
    """What random changes of the speed of the rotor do to loads at multiples of its speed.

    The azimuth of the rotor is a steady rotation and a random angle p(t), so that a load at n times the speed has the factor exp(i n p(t)).
    Its amplitude changes too, by the factor 1 + m e(t), if it is proportional to the power m of the speed and e is the relative change of
    speed.  For normally distributed changes that are independent of the wind at the blades, this multiplies the correlation function of the load by

        exp(-n^2 D / 2) ((1 + i m n D' / (2 W))^2 + m^2 D'' / (2 W^2))

    where W is the mean speed, D(t) the variance of the change of p in the time t, and D' and D'' its derivatives.  Loads then spread around
    their frequencies, whether the changes of speed are slow or fast, and are larger above them than below.

    Parameters
    ----------
    spectrum : callable
        one-sided spectrum of the speed ((rad/s)^2/Hz) at frequencies (Hz)
    top : float
        highest frequency (Hz) of the loads
    mean : float
        speed (rad/s)
    step, high : float
        distance of the frequencies (Hz), and the highest one of the changes of speed that count
    """

    def __init__(self, spectrum, top, mean, step=5e-4, high=1.0):
        half = next_fast_len(int(np.ceil(1.05 * top / step)))
        self.step, self.n = step, 2 * half
        self.f = step * np.arange(-half, half)  # Hz
        g = step * np.arange(1, min(half, int(high / step)))
        S = spectrum(g)
        w = 2 * np.pi * g
        transform = lambda x: fft(np.concatenate(([0.0], x * step, np.zeros(self.n - len(g) - 1))))
        time = np.fft.fftfreq(self.n) / step
        # and the changes slower than the first frequency
        slow = 0.5 * step * S[0]
        self.variance = 2 * (np.sum(S / w**2) * step - transform(S / w**2).real) + slow * time**2  # D
        self.first = (-transform(S / w).imag + slow * time) / mean  # D' / (2 W)
        self.second = (transform(S).real + slow) / mean**2  # D'' / (2 W^2): the correlation function of e

    def factor(self, order, power):
        """Of the correlation function, for loads at a multiple `order` of the speed that are proportional to a power of it."""
        return np.exp(-0.5 * order**2 * self.variance) * ((1 + 1j * power * order * self.first) ** 2 + power**2 * self.second)

    def __call__(self, order, values):
        """Spectrum at the frequencies `f` around a multiple `order` of the speed, from that at constant speed.  The forces on a blade by
        changes of the wind are proportional to the speed."""
        factor = self.factor(order, 1)
        return np.fft.fftshift(fft(ifft(np.fft.ifftshift(values, axes=0), axis=0) * factor.reshape((-1,) + (1,) * (values.ndim - 1)), axis=0), axes=0)

    def line(self, order, power=1):
        """Part of the power of a periodic load that stays at its frequency, and the density of the rest at the frequencies `f`."""
        factor = self.factor(order, power)
        rest = np.mean(factor[3 * self.n // 8:self.n // 2].real)
        return rest, np.maximum(np.fft.fftshift(fft(factor - rest).real) / (self.n * self.step), 0)

    def at(self, f, values):
        """Values for the frequencies `f` of this object at others."""
        x = np.clip((np.asarray(f) - self.f[0]) / self.step, 0, self.n - 1.001)
        i = x.astype(int)
        x = (x - i).reshape((-1,) + (1,) * (values.ndim - 1))
        return values[i] * (1 - x) + values[i + 1] * x


def disk_loads(f, gains, r, blades, turns, U, sigma, height, multiples=4, n_angles=64, changes=None):
    """Spectrum of the loads at the hub from a turbulent field that the blades of a rotor pass through.

    The wind on a circle of radius r is a sum of harmonics around the circle, which are independent of each other.  A blade that
    turns through harmonic n sees it at a frequency shifted by n times the speed of the rotor.  After the sum over the blades, only shifts
    by multiples of the number of blades remain in the fixed frame.

    Parameters
    ----------
    f : (n_f,) Hz
    gains : complex (3, n_loads, n_r)
        load of one blade for a wind of 1 m/s at each radius (not per length), as a sum over j = -1, 0, 1 of gains[j + 1] exp(i j azimuth).
        Or (5, ...) for j = -2 ... 2
    turns : float
        speed of the rotor (Hz)
    multiples : int
        highest shift in multiples of the number of blades
    changes : callable, optional
        gives `SpeedChanges` for the highest frequency; by default the speed is constant

    Returns
    -------
    S : complex (n_f, n_loads, n_loads), one-sided, S = E[F F^H]
    """
    r = np.asarray(r)
    a = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
    distance = np.sqrt(np.maximum(r[:, None, None] ** 2 + r[None, :, None] ** 2 - 2 * r[:, None, None] * r[None, :, None] * np.cos(a), 0))
    top = np.max(f) + multiples * blades * turns
    fc = _coarse(top)
    reach = len(gains) // 2
    steps = range(-reach, reach + 1)
    pairs = {(k, j): k * blades - j for k in range(-multiples, multiples + 1) for j in steps}
    orders = sorted({abs(n) for n in pairs.values()})
    cosines = np.cos(np.outer(a, orders)) / n_angles
    c = np.array([coherence(x, distance, U, height) @ cosines for x in fc])  # (f, r, r, order)
    S = np.zeros((len(f), gains.shape[1], gains.shape[1]), complex)
    changes = changes(top) if changes is not None else None
    a, b = np.triu_indices(S.shape[1])  # S is Hermitian
    upper = np.zeros((len(f), len(a)), complex)
    for k in range(multiples + 1):
        values = np.zeros((len(fc), len(a)), complex)
        for j in steps:
            g = gains[j + reach]
            part = np.einsum("ar,frs->fas", g, c[..., orders.index(abs(pairs[k, j]))], optimize=True)
            values += (part @ g.conj().T)[:, a, b]
        spectrum = lambda x: Interpolated(fc, values)(x) * (blades**2 * kaimal(np.abs(x), U, sigma, height))[:, None]
        shift = k * blades * turns
        if k == 0:
            upper += spectrum(f)
        elif changes is None:
            upper += spectrum(f - shift) + spectrum(-f - shift).conj()  # the second part is that of -k, since all loads are real
        else:
            wide = changes(k * blades, spectrum(changes.f))
            upper += changes.at(f - shift, wide) + changes.at(-f - shift, wide).conj()
    S[:, a, b] = upper
    S[:, b, a] = upper.conj()
    return S


def ring_coherence(f, r, blades, turns, U, sigma, height, multiples=3, reach=2, n_angles=64):
    """What `disk_loads` needs of the wind, for loads whose gains depend on a design.

    With gains[j] (load, r) for j = -reach ... reach, the spectrum of the loads is the sum over the shifts k and over j of

        basis[k] (f, coarse f) applied to gains[j] coherence[k][j] (coarse f, r, r) gains[j]^H.

    The gains are here those for the sum over all blades.
    """
    a = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
    distance = np.sqrt(np.maximum(r[:, None, None] ** 2 + r[None, :, None] ** 2 - 2 * r[:, None, None] * r[None, :, None] * np.cos(a), 0))
    fc = _coarse(np.max(f) + multiples * blades * turns)
    shifts = np.arange(-multiples, multiples + 1)
    orders = np.abs(shifts[:, None] * blades - np.arange(-reach, reach + 1))
    use, place = np.unique(orders, return_inverse=True)
    c = np.array([coherence(x, distance, U, height) @ (np.cos(np.outer(a, use)) / n_angles) for x in fc])
    c = np.moveaxis(c, 3, 0)[place.reshape(orders.shape)]
    spline = Interpolated(fc, np.eye(len(fc)))
    at = [f - k * blades * turns for k in shifts]
    return fc, c, [spline(x) * kaimal(x, U, sigma, height)[:, None] * blades**2 for x in at]


def line_loads(f, z, U, sigma, height):
    """Spectrum of the wind along a vertical line: (n_f, n_z, n_z).  Loads are products with the gains of each point."""
    d = np.abs(z[:, None] - z[None, :])
    fc = _coarse(np.max(f))
    c = Interpolated(fc, np.array([coherence(x, d, U, height) for x in fc]))(f)
    return c * kaimal(f, U, sigma, height)[:, None, None]
