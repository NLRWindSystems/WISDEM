"""Slow forces of the waves of second order, from the differences of the frequencies in a random sea.

Two waves with amplitudes a_1, a_2 and angular frequencies w_1, w_2 cause the force Re(a_1 conj(a_2) T(w_1, w_2) exp(i (w_1 - w_2) t)).  The coefficients T
(quadratic transfer function) come from a panel method, or from `rawt.slender`.  T(w_2, w_1) is the conjugate of T(w_1, w_2), and T(w, w) is the mean drift in a regular wave.

In a random sea with the one-sided spectrum S(f) of the elevation, with normal distribution, these forces are not correlated with those of first order.
Their mean is 2 integral of S(f) T(f, f) df, and their one-sided spectrum 8 integral of S(f + d) S(f) T(f + d, f) T(f + d, f)^H df at the frequency d.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from . import sea


class SlowForces:
    """Coefficients at pairs of frequencies.

    Parameters
    ----------
    omega : (n,)
        angular frequencies (rad/s) of the waves
    headings : (m,)
        directions of the waves (deg).  Both waves of a pair have the same one
    table : (n, n, m, 6) complex
        forces and moments about the origin for waves of 1 m amplitude (N, Nm), for the time factor exp(+i w t)
    highest : float
        largest frequency (Hz) of the slow forces; above, the spectrum is zero
    """

    def __init__(self, omega, headings, table, highest=0.12):
        self.omega, self.headings = np.asarray(omega, float), np.asarray(headings, float)
        self.table, self.highest = np.asarray(table, complex), highest
        self._last = None
        n = len(self.omega)
        if self.table.shape != (n, n, len(self.headings), 6):
            raise ValueError("the table must have the shape (frequencies, frequencies, headings, 6)")
        self._basis = CubicSpline(self.omega, np.eye(n))
        # frequencies of the waves (Hz)
        self.f = np.arange(max(0.5 * self.omega[0] / (2 * np.pi), 0.01), self.omega[-1] / (2 * np.pi), 0.002)

    @classmethod
    def read(cls, path, rho=1025.0, gravity=9.80665, length=1.0, **options):
        """From a file of WAMIT with forces of difference frequencies: .12d, or .10d or .11d."""
        x = np.loadtxt(path, ndmin=2)
        x = x[x[:, 2] == x[:, 3]]
        omega, headings = np.unique(2 * np.pi / x[:, 0]), np.unique(x[:, 2])
        at = lambda y, values: np.argmin(np.abs(np.asarray(values)[:, None] - y), axis=0)
        i, j, h, m = at(2 * np.pi / x[:, 0], omega), at(2 * np.pi / x[:, 1], omega), at(x[:, 2], headings), x[:, 4].astype(int) - 1
        T = np.full((len(omega), len(omega), len(headings), 6), np.nan, complex)
        value = rho * gravity * length ** np.where(m < 3, 1, 2) * (x[:, 7] + 1j * x[:, 8])
        T[j, i, h, m] = value.conj()
        T[i, j, h, m] = value
        for d in range(len(omega)):
            T[d, d] = T[d, d].real
        if np.any(np.isnan(T)):
            raise ValueError("{} does not have all pairs of its frequencies".format(path))
        return cls(omega, headings, T, **options)

    def _heading(self, wave):
        turn = np.abs((self.headings - wave.heading + 180) % 360 - 180)
        k = int(np.argmin(turn))
        if turn[k] > 5:
            raise ValueError("there are no slow forces for waves with the heading {}".format(wave.heading))
        return k

    def mean(self, wave):
        """Mean force (6,) in a sea."""
        B = self._basis(np.clip(2 * np.pi * self.f, self.omega[0], self.omega[-1]))
        T = np.einsum("fa,abm,fb->fm", B, self.table[:, :, self._heading(wave)], B).real
        return 2 * (self.f[1] - self.f[0]) * sea.spectrum(self.f, wave) @ T

    def spectrum(self, f, wave):
        """Spectrum (f, 6, 6) of the forces at the frequencies f (Hz) in a sea."""
        out = np.zeros((len(f), 6, 6), complex)
        table, S = self.table[:, :, self._heading(wave)], sea.spectrum(self.f, wave)
        low = np.tensordot(self._basis(np.clip(2 * np.pi * self.f, self.omega[0], self.omega[-1])), table, (1, 1))  # (f, w_1, m)
        for i in np.flatnonzero(np.asarray(f) < self.highest):
            up = self.f + f[i]
            T = np.einsum("fa,fam->fm", self._basis(np.clip(2 * np.pi * up, self.omega[0], self.omega[-1])), low)
            out[i] = 8 * (self.f[1] - self.f[0]) * (T.T * (S * sea.spectrum(up, wave))) @ T.conj()
        return out


    def reverse_mean(self, weights, wave):
        """Weights (count, n, n, 6) of the table for weights (count, 6) of the mean force.  The table must have one direction."""
        B = self._basis(np.clip(2 * np.pi * self.f, self.omega[0], self.omega[-1]))
        share = 2 * (self.f[1] - self.f[0]) * (B.T * sea.spectrum(self.f, wave)) @ B
        return share[:, :, None] * weights[:, None, None, :]

    def reverse_spectrum(self, f, weights, transfer, wave):
        """Weights (n, n, 6) of the table for the sum over the frequencies of weights (f,) times h S h^H, with the transfer function h (f, 6) from the forces."""
        last = self._last  # only one access, for load cases in parallel
        if last is None or last[1] != wave or not np.array_equal(last[0], f):
            use = np.flatnonzero(np.asarray(f) < self.highest)
            up, S = self.f + f[use][:, None], sea.spectrum(self.f, wave)
            low = self._basis(np.clip(2 * np.pi * self.f, self.omega[0], self.omega[-1]))
            high = self._basis(np.clip(2 * np.pi * up, self.omega[0], self.omega[-1]))  # (f, w_1, n)
            T = np.einsum("fla,abm,lb->flm", high, self.table[:, :, 0], low, optimize=True)
            self._last = last = np.array(f), wave, use, low, np.swapaxes(high, 1, 2), T, 16 * (self.f[1] - self.f[0]) * S * sea.spectrum(up, wave)
        _, _, use, low, high, T, density = last
        h = transfer[use]
        y = weights[use, None] * density * np.einsum("flm,fm->fl", T, h).conj()
        return np.tensordot(high @ (y[:, :, None] * low), h, ((0,), (0,)))


class SeaForces:
    """Slow forces in one sea of several independent systems of waves; the forces by two waves of different systems are left out.

    forces: `SlowForces` for each system.  sources: the models that they come from, if they change with the design."""

    def __init__(self, forces, waves, sources=None):
        self.forces, self.waves, self.sources = forces, waves, sources
        self.mean = sum((q.mean(x) for q, x in zip(forces, waves)), np.zeros(6))
        self._last = None

    def spectrum(self, f):
        last = self._last
        if last is None or not np.array_equal(last[0], f):
            self._last = last = np.array(f), sum((q.spectrum(f, x) for q, x in zip(self.forces, self.waves)), np.zeros((len(f), 6, 6), complex))
        return last[1]

    def reverse_spectrum(self, f, weights, transfer):
        """See `SlowForces.reverse_spectrum`: weights of the table of each system."""
        return [q.reverse_spectrum(f, weights, transfer, x) for q, x in zip(self.forces, self.waves)]
