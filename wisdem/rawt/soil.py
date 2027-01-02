"""Linear stiffness of the soil around a pile, as in WISDEM (`MonopileSoil`)."""

import numpy as np

EXPONENT = {"uniform": 0.0, "parabolic": 0.5, "linear": 1.0}


def pile_springs(D, depths, G, nu, profile="uniform", factor=2.0):
    """Springs of the soil.  Also for a complex diameter D.

    Sideways, the stiffness per length at a depth z below the sea floor is factor * E_s * (z / D)^n with E_s = 2 G (1 + nu), where n is 0, 0.5
    or 1 for a uniform, parabolic or linear profile and G is the shear modulus at a depth of one diameter.  The vertical and the torsional spring at the
    tip stand for the whole pile (Arya, O'Neill and Pincus, 1979).

    Parameters
    ----------
    depths : (n + 1,)
        of the nodes of the pile below the sea floor, from the tip up to 0

    Returns
    -------
    k : (n, 2)
        N/m^2 at the lower and upper end of each element, with the mean and first moment of the true curve
    k_z, k_phi : N/m, Nm/rad
    """
    if profile not in EXPONENT:
        raise ValueError("unknown soil profile {}: use {}".format(profile, ", ".join(EXPONENT)))
    n, a, b = EXPONENT[profile], np.asarray(depths[:-1], float), np.asarray(depths[1:], float)
    size = a - b
    mean = (a ** (n + 1) - b ** (n + 1)) / ((n + 1) * size)
    first = (a ** (n + 2) - b ** (n + 2)) / ((n + 2) * size)
    half = 6 * (first - 0.5 * (a + b) * mean) / size
    k = factor * 2 * G * (1 + nu) / D**n * np.stack((mean + half, mean - half), axis=1)
    r = 0.5 * D
    return k, 4 * G * r * (1 + 0.6 * (1 - nu) * depths[0] / r) / (1 - nu), 16 * G * r**3 / 3
