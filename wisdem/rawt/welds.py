"""Fatigue of welds in tubes with the S-N curves of DNVGL-RP-C203 (2016): two slopes, size effect, and stress concentrations.

The stress is random, with the distribution of ranges by Dirlik from the moments of its spectrum, see `statistics`.  For a narrow band this is the closed form
of DNV for a Rayleigh distribution, equation (F.12-7).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma, gammainc, gammaincc

from .statistics import _shape

# log10 of a for stress ranges in MPa: above the knee in air, above it in sea water with cathodic protection, below it in both, and for all stresses in free
# corrosion.  Then the exponent of the thickness without and with corrosion.  Tables 2-1, 2-2 and 2-4 of DNVGL-RP-C203
TABLE = {
    "B1": (15.117, 14.917, 17.146, 12.436, 0.00, 0.00),
    "B2": (14.885, 14.685, 16.856, 12.262, 0.00, 0.00),
    "C": (12.592, 12.192, 16.320, 12.115, 0.05, 0.15),
    "C1": (12.449, 12.049, 16.081, 11.972, 0.10, 0.15),
    "C2": (12.301, 11.901, 15.835, 11.824, 0.15, 0.15),
    "D": (12.164, 11.764, 15.606, 11.687, 0.20, 0.20),
    "E": (12.010, 11.610, 15.350, 11.533, 0.20, 0.20),
    "F": (11.855, 11.455, 15.091, 11.378, 0.25, 0.25),
    "F1": (11.699, 11.299, 14.832, 11.222, 0.25, 0.25),
    "F3": (11.546, 11.146, 14.576, 11.068, 0.25, 0.25),
    "G": (11.398, 10.998, 14.330, 10.921, 0.25, 0.25),
    "W1": (11.261, 10.861, 14.101, 10.784, 0.25, 0.25),
    "W2": (11.107, 10.707, 13.845, 10.630, 0.25, 0.25),
    "W3": (10.970, 10.570, 13.617, 10.493, 0.25, 0.25),
}
ENVIRONMENTS = ("air", "seawater", "corrosion")
REFERENCE = 0.025  # m, thickness without size effect
INHERENT = 0.05  # misalignment over the thickness that is part of the S-N curves


def _above(a, x):
    """Integral of t^(a - 1) exp(-t) from x to infinity, also for x with a small imaginary part."""
    r = np.real(x)
    y = gamma(a) * gammaincc(a, r)
    return y - 1j * np.imag(x) * r ** (a - 1) * np.exp(-r) if np.iscomplexobj(x) else y


def _below(a, x):
    """The same from 0 to x."""
    r = np.real(x)
    y = gamma(a) * gammainc(a, r)
    return y + 1j * np.imag(x) * r ** (a - 1) * np.exp(-r) if np.iscomplexobj(x) else y


@dataclass(frozen=True)
class Curve:
    """S-N curve with two slopes: N = a1 / S^m1 cycles for stress ranges S (Pa) above the knee, and a2 / S^m2 below it.

    knee : stress range (Pa) where the slope changes
    thickness_exponent : for walls of more than 25 mm the stress counts more, by (t / 25 mm)^thickness_exponent
    """

    a1: float
    m1: float
    a2: float
    m2: float
    knee: float
    thickness_exponent: float = 0.0

    @classmethod
    def dnv(cls, detail="D", environment="air"):
        """Curve of DNVGL-RP-C203 for a class of details: D for a butt weld around a tube from both sides, E if it is made on the site.

        environment : "air", "seawater" with cathodic protection, or "corrosion" in sea water without it
        """
        if detail not in TABLE or environment not in ENVIRONMENTS:
            raise ValueError("no S-N curve for the class {} in {}: choose from {} and {}".format(detail, environment, ", ".join(TABLE), ", ".join(ENVIRONMENTS)))
        air, sea, _, corrosion, k, k_corrosion = TABLE[detail]
        if environment == "corrosion":  # one slope for all stresses
            a = 10.0 ** (corrosion + 18)
            return cls(a, 3.0, a, 3.0, 1e6, k_corrosion)
        m, cycles = 4.0 if detail.startswith("B") else 3.0, 1e7 if environment == "air" else 1e6
        knee = 1e6 * (10.0 ** (air if environment == "air" else sea) / cycles) ** (1 / m)
        # the third column of the table is this curve through the knee, but rounded
        return cls(cycles * knee**m, m, cycles * knee**5, 5.0, knee, k)

    def size_factor(self, t):
        """Factor on the stress for the thickness t (m)."""
        return np.where(np.real(t) > REFERENCE, (t / REFERENCE) ** self.thickness_exponent, 1.0)

    def damage(self, m):
        """Mean damage per second from the moments (4, ...) of the spectrum of the stress (Pa^2 Hz^n).  Works for complex m."""
        m = np.asarray(m)
        still = np.real(m[0]) <= 0
        m = np.where(still, _example(m.ndim), m)
        peaks, D1, Q, D2, R, D3 = _shape(m)
        s = 2 * np.sqrt(m[0])
        z = self.knee / s
        total = 0.0
        for a, k, part in ((self.a1, self.m1, _above), (self.a2, self.m2, _below)):
            waves = D2 * R**k * part(1 + k / 2, z**2 / (2 * R**2)) + D3 * part(1 + k / 2, z**2 / 2)
            total = total + s**k / a * (D1 * Q**k * part(1 + k, z / Q) + 2 ** (k / 2) * waves)
        return np.where(still, 0.0, peaks * total)

    def damage_derivatives(self, m):
        """`damage`, and its derivatives with respect to m."""
        m = np.asarray(m, float)
        J = np.zeros_like(m)
        for i in range(4):
            size = np.where(m[i] > 0, m[i], 1.0)
            y = m.astype(complex)
            y[i] += 1e-30j * size
            J[i] = np.imag(self.damage(y)) / (1e-30 * size)
        return self.damage(m), J

    def utilization(self, m, seconds, derivatives=False):
        """Stress over the one that causes failure at the end of the lifetime: the damage is 1 if all stresses are divided by it.

        Unlike the damage it is proportional to the stress.

        Parameters
        ----------
        m : (4, case, ...)
            moments of the spectrum of the stress in each load case
        seconds : (case,)
            time in each load case during the lifetime
        derivatives : bool
            also return those with respect to m and, with the shape (case, ...), to seconds
        """
        m, seconds = np.asarray(m, float), np.asarray(seconds, float)
        seconds = seconds.reshape((-1,) + (1,) * (m.ndim - 2))
        still = np.all(m[0] <= 0, axis=0)
        m = np.where(still, _example(m.ndim) * self.knee**2, m)

        def parts(x):
            scale = np.exp(-2 * x)
            d, J = self.damage_derivatives(m * scale)
            return scale, d, J, np.sum(seconds * d, axis=0), 2 * scale * np.sum(seconds * np.sum(J * m, axis=0), axis=0)

        x = 0.5 * np.log(np.max(m[0], axis=0)) - np.log(self.knee)  # log of the result
        for _ in range(100):  # Newton's method for the log of the damage, which has a slope between those of the S-N curve
            _, _, _, total, slope = parts(x)
            total = np.maximum(total, 1e-300)
            step = np.clip(np.log(total) / np.clip(slope / total, self.m1, self.m2), -5.0, 5.0)
            x = x + step
            if np.all(np.abs(step) < 1e-13):
                break
        u = np.where(still, 0.0, np.exp(x))
        if not derivatives:
            return u
        scale, d, J, _, slope = parts(x)
        by = np.where(still, 0.0, np.exp(x) / slope)
        return u, by * seconds * scale * J, by * d


def _example(ndim):
    """Moments of some spectrum, in place of those without a load."""
    return np.array([1.0, 1.0, 1.1, 2.0]).reshape((4,) + (1,) * (ndim - 1))


def _positive(x, size):
    """About x if that is positive and 0 otherwise, but smooth within size, and never less."""
    return 0.5 * (x + np.sqrt(x**2 + size**2))


def wall_factor(D, wall, other, misalignment=INHERENT):
    """Stress concentration in a wall at a butt weld around a tube, where the next part has the wall `other`: equations (3.3.4) and (3.3.5) of DNVGL-RP-C203.

    The walls are flush on one side, and the thicker one has a slope of 1:4 on the other side.  Only the thinner wall has more stress by the step.  The result is
    smooth where the walls are the same, and up to 1% larger there.

    D : outer diameter (m)
    misalignment : offset of the middle of the walls by the fabrication, over the thickness
    """
    step = _positive(other / wall - 1, 0.005)
    log = np.log10(D / wall)
    share = 1 / (1 + (1 + step) ** (1.5 - 1 / log + 3 / log**2))
    alpha = 1.82 * 4 * step * np.sqrt(wall / D) * share
    return 1 + 6 * (0.5 * step + max(misalignment - INHERENT, 0.0)) * share * np.exp(-alpha)


def cone_factor(D, wall, other, kink):
    """Stress concentration in a wall where the slope of the wall changes, without a ring stiffener: equations (3.3.12) and (3.3.13) of DNVGL-RP-C203.

    The result is smooth where the slope stays the same, and up to 1% larger there.

    D : diameter at the joint (m)
    kink : tangent of the angle between the walls
    """
    return 1 + 0.6 * np.sqrt(D * (wall + other)) / wall * np.sqrt(kink**2 + 5e-4**2)
