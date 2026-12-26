import wisdem.commonse.cnumpy as np

from wisdem.commonse.constants import eps
from wisdem.commonse.utilities import smooth_max, smooth_min, cubic_spline_eval


def hoopStressEurocode(d, t, L_reinforced, hoop):
    """default method for scaling hoop stress using Eurocode method
    GB 06/21/2018: Ansys comparisons for submerged case suggests this over-compensates for stiffener
                   I'm not even sure the Eurocode is implemented correctly here.  Suggest using the standard
                   hoop stress expression above or API's handling of ring stiffeners below.
    """

    r = d / 2.0 - t / 2.0  # radius of cylinder middle surface
    omega = L_reinforced / np.sqrt(r * t)

    C_theta = 1.5  # clamped-clamped
    k_w = 0.46 * (1.0 + 0.1 * np.sqrt(C_theta / omega * r / t))
    k_w, _, _ = smooth_max(k_w, 0.65)
    k_w, _, _ = smooth_min(k_w, 1.0)
    return k_w * hoop

def YieldCriterionEurocode(sigma_x, sigma_z, tau, gamma, sigma_y):
    """Yield criterion from EN1993 1-1 (6.1)
    """

    a = (sigma_x*gamma/sigma_y)**2
    b = (sigma_z*gamma/sigma_y)**2
    c = (sigma_x*gamma/sigma_y)*(sigma_z*gamma/sigma_y)
    d = 3*(tau*gamma/sigma_y)**2

    # stress margin   
    stress_utilization = a+b-c+d

    return stress_utilization


def bucklingGL(d, t, Fz, Myy, tower_height, E, sigma_y, gamma_f=1.2, gamma_b=1.1):
    # other factors
    alpha = 0.21  # buckling imperfection factor
    beta = 1.0  # bending coefficient
    sk_factor = 2.0  # fixed-free
    tower_height = tower_height * sk_factor

    # geometry
    A = np.pi * d * t
    I = np.pi * (d / 2.0) ** 3 * t
    Wp = I / (d / 2.0)

    # applied loads
    Nd = -Fz * gamma_f
    Md = Myy * gamma_f

    # plastic resistance
    Np = A * sigma_y / gamma_b
    Mp = Wp * sigma_y / gamma_b

    # factors
    Ne = np.pi**2 * (E * I) / (1.1 * tower_height**2)
    lambda_bar = np.sqrt(Np * gamma_b / Ne)
    phi = 0.5 * (1 + alpha * (lambda_bar - 0.2) + lambda_bar**2)
    kappa = np.ones(A.shape)
    idx = lambda_bar > 0.2
    kappa[idx] = 1.0 / (phi[idx] + np.sqrt(phi[idx] ** 2 - lambda_bar[idx] ** 2))
    delta_n = 0.25 * kappa * lambda_bar**2
    delta_n = np.minimum(delta_n, 0.1)

    GL_utilization = Nd / (kappa * Np) + beta * Md / Mp + delta_n  # this is utilization must be <1

    return GL_utilization


def _piecewise(x, pieces, last):
    """Values of the first piece, (upper end, value), that x is not above, or last.  All arguments may be arrays."""
    for end, value in reversed(pieces):
        last = np.where(np.real(x) <= np.real(end), value, last)
    return last


def shellBucklingEurocode(d, t, sigma_z, sigma_t, tau_zt, L_reinforced, E, sigma_y, gamma_f=1.2, gamma_b=1.1):
    """
    Estimate shell buckling utilization along tower, from EN 1993-1-6.

    All sections, and load cases if there are more dimensions, are evaluated at once.

    Arguments:
    d - diameters at the nodes, one more than there are sections
    t - thickness of each section
    sigma_z - axial stress
    sigma_t - azimuthal stress
    tau_zt - shear stress (z, theta)
    L_reinforced - reinforcement length
    E - modulus of elasticity
    sigma_y - yield stress
    gamma_f - safety factor for stresses
    gamma_b - safety factor for buckling

    Returns:
    EU_utilization: - array of shell buckling utilizations.  Each utilization must be < 1 to avoid failure.
    """
    return _shell_buckling(d[:-1], d[1:], t, sigma_z, sigma_t, tau_zt, E, sigma_y, L_reinforced, gamma_f, gamma_b)


def shellBucklingEurocode_partials(d, t, sigma_z, sigma_t, tau_zt, L_reinforced, E, sigma_y, gamma_f=1.2, gamma_b=1.1):
    """
    Derivatives of shellBucklingEurocode, whose sections do not depend on each other.

    Returns a dictionary with arrays of the shape of the utilization, for d_lower and d_upper (the diameters at both ends of
    each section), t, sigma_z, sigma_t, tau_zt, E and sigma_y.
    """
    names = ("d_lower", "d_upper", "t", "sigma_z", "sigma_t", "tau_zt", "E", "sigma_y")
    x = np.broadcast_arrays(d[:-1], d[1:], t, sigma_z, sigma_t, tau_zt, E, sigma_y)
    step = 1e-30
    # One evaluation with a copy of all sections for each argument
    moved = [v + 1j * step * (np.arange(len(x)) == i).reshape((-1,) + (1,) * v.ndim) for i, v in enumerate(x)]
    return dict(zip(names, np.imag(_shell_buckling(*moved, L_reinforced, gamma_f, gamma_b)) / step))


def _cxsmooth(omega, rovert):
    Cxb = 6.0  # clamped-clamped
    constant = 1 + 1.83 / 1.7 - 2.07 / 1.7**2

    ptL1 = 1.7 - 0.25
    ptR1 = 1.7 + 0.25

    ptL2 = 0.5 * rovert - 1.0
    ptR2 = 0.5 * rovert + 1.0

    ptL3 = (0.5 + Cxb) * rovert - 1.0
    ptR3 = (0.5 + Cxb) * rovert + 1.0

    short = lambda x: constant - 1.83 / x + 2.07 / x**2
    long = lambda x: 1 + 0.2 / Cxb * (1 - 2.0 * x / rovert)
    slope = -0.4 / Cxb / rovert
    return _piecewise(
        omega,
        [
            (ptL1, short(omega)),
            (ptR1, cubic_spline_eval(ptL1, ptR1, short(ptL1), 1.0, 1.83 / ptL1**2 - 4.14 / ptL1**3, 0.0, omega)),
            (ptL2, 1.0),
            (ptR2, cubic_spline_eval(ptL2, ptR2, 1.0, long(ptR2), 0.0, slope, omega)),
            (ptL3, long(omega)),
            (ptR3, cubic_spline_eval(ptL3, ptR3, long(ptL3), 0.6, slope, 0.0, omega)),
        ],
        0.6,
    )


def _sigmasmooth(omega, E, rovert):
    Ctheta = 1.5  # clamped-clamped

    ptL = 1.63 * rovert * Ctheta - 1
    ptR = 1.63 * rovert * Ctheta + 1

    offset = 10.0 / (20 * Ctheta) ** 2 - 5 / (20 * Ctheta) ** 3
    Cthetas = 1.5 + 10.0 / omega**2 - 5 / omega**3 - offset

    alpha1 = 0.92 / 1.63 - 2.03 / 1.63**4
    medium = lambda x: 0.92 * E * Ctheta / x / rovert
    long = lambda x: E * (1.0 / rovert) ** 2 * (alpha1 + 2.03 * (Ctheta / x * rovert) ** 4)
    gL = -0.92 * E * Ctheta / rovert / ptL**2
    gR = -E * (1.0 / rovert) * 2.03 * 4 * (Ctheta / ptR * rovert) ** 3 * Ctheta / ptR**2
    return _piecewise(
        omega,
        [
            (20.0 * Ctheta, 0.92 * E * Cthetas / omega / rovert),
            (ptL, medium(omega)),
            (ptR, cubic_spline_eval(ptL, ptR, medium(ptL), long(ptR), gL, gR, omega)),
        ],
        long(omega),
    )


def _tausmooth(omega, rovert):
    ptL1 = 9.0
    ptR1 = 11.0

    ptL2 = 8.7 * rovert - 1
    ptR2 = 8.7 * rovert + 1

    fL = np.sqrt(1.0 + 42.0 / ptL1**3 - 42.0 / 10**3)
    long = lambda x: 1.0 / 3.0 * np.sqrt(x / rovert) + 1 - np.sqrt(8.7) / 3
    # The value under the root is only negative for lengths of another piece
    short = np.sqrt(np.maximum(1.0 + 42.0 / omega**3 - 42.0 / 10**3, 0.1))
    return _piecewise(
        omega,
        [
            (ptL1, short),
            (ptR1, cubic_spline_eval(ptL1, ptR1, fL, 1.0, -63.0 / ptL1**4 / fL, 0.0, omega)),
            (ptL2, 1.0),
            (ptR2, cubic_spline_eval(ptL2, ptR2, 1.0, long(ptR2), 0.0, 1.0 / 6 / np.sqrt(ptR2 * rovert), omega)),
        ],
        long(omega),
    )


def _power(x, k):
    """x**k for x >= 0 and k > 1, also with complex k, for which NumPy has no value at zero."""
    zero = x == 0.0
    return np.where(zero, 0.0, np.where(zero, 1.0, x) ** k)


def _shell_buckling(d_lower, d_upper, t, sigma_z, sigma_t, tau_zt, E, sigma_y, h, gamma_f, gamma_b):
    """
    Shell buckling utilization of tapered cylindrical shell sections, for arrays of any shape.

    Arguments:
    d_lower, d_upper - outer diameters at the bottom and top
    t - shell thickness
    sigma_z - axial stress component
    sigma_t - azimuthal stress component
    tau_zt - shear stress component (z, theta)
    E - modulus of elasticity
    sigma_y - yield stress
    h - height of conical section
    gamma_f - safety factor for stresses
    gamma_b - buckling reduction safety factor
    """
    r1 = d_lower / 2.0 - t / 2.0
    r2 = d_upper / 2.0 - t / 2.0

    # TODO: the following is non-smooth, although in general its probably OK
    # change to magnitudes and add safety factor
    sigma_z = gamma_f * np.abs(sigma_z)
    sigma_t = gamma_f * np.abs(sigma_t)
    tau_zt = gamma_f * np.abs(tau_zt)

    # NOTE: definition of r1, r2 switched from Eurocode document to be consistent with FEM.

    # ----- geometric parameters, for axial and hoop stress --------
    beta = np.arctan2(r1 - r2, h)
    le = h / np.cos(beta)
    re = 0.5 * (r1 + r2) / np.cos(beta)
    omega = le / np.sqrt(re * t)
    rovert = re / t

    # ------------- axial stress -------------
    # critical axial buckling stress
    sigma_z_Rcr = 0.605 * E * _cxsmooth(omega, rovert) / rovert

    # compute buckling reduction factors
    Q = 25.0  # quality parameter - high
    delta_wk = 1.0 / Q * np.sqrt(rovert) * t
    alpha_z = 0.62 / (1 + 1.91 * (delta_wk / t) ** 1.44)
    chi_z = _buckling_reduction_factor(alpha_z, 0.6, 0.2, np.sqrt(sigma_y / sigma_z_Rcr))

    # design buckling stress
    sigma_z_Rd = chi_z * sigma_y / gamma_b

    # ---------------- hoop stress ------------------
    # critical hoop buckling stress
    sigma_t_Rcr = np.maximum(eps, _sigmasmooth(omega, E, rovert))

    # buckling reduction factor, high fabrication quality
    chi_theta = _buckling_reduction_factor(0.65, 0.6, 0.4, np.sqrt(sigma_y / sigma_t_Rcr))
    sigma_t_Rd = chi_theta * sigma_y / gamma_b

    # ----------------- shear stress ----------------------
    # length parameter
    rho = np.sqrt((r1 + r2) / (2.0 * r2))
    re = (1.0 + rho - 1.0 / rho) * r2 * np.cos(beta)
    omega = h / np.sqrt(re * t)
    rovert = re / t

    tau_zt_Rcr = 0.75 * E * _tausmooth(omega, rovert) * np.sqrt(1.0 / omega) / rovert

    # reduction factor, high fabrication quality
    chi_tau = _buckling_reduction_factor(0.65, 0.6, 0.4, np.sqrt(sigma_y / np.sqrt(3) / tau_zt_Rcr))
    tau_zt_Rd = chi_tau * sigma_y / np.sqrt(3) / gamma_b

    # buckling interaction parameters
    k_z = 1.25 + 0.75 * chi_z
    k_theta = 1.25 + 0.75 * chi_theta
    k_tau = 1.75 + 0.25 * chi_tau
    k_i = (chi_z * chi_theta) ** 2

    # shell buckling utilization, which must be < 1 to avoid failure
    return (
        _power(sigma_z / sigma_z_Rd, k_z)
        + _power(sigma_t / sigma_t_Rd, k_theta)
        - k_i * (sigma_z * sigma_t / sigma_z_Rd / sigma_t_Rd)
        + _power(tau_zt / tau_zt_Rd, k_tau)
    )


def _buckling_reduction_factor(alpha, beta, lambda_0, lambda_bar):
    """
    Computes a buckling reduction factor used in Eurocode shell buckling formula, with an interaction exponent eta of 1.
    """

    lambda_p = np.sqrt(alpha / (1.0 - beta))

    ptL = 0.9 * lambda_0
    ptR = 1.1 * lambda_0

    slope = -beta / (lambda_p - lambda_0)
    plastic = lambda x: 1.0 + slope * (x - lambda_0)
    return _piecewise(
        lambda_bar,
        [
            (ptL, 1.0),
            (ptR, cubic_spline_eval(ptL, ptR, 1.0, plastic(ptR), 0.0, slope, lambda_bar)),
            (lambda_p, plastic(lambda_bar)),
        ],
        alpha / lambda_bar**2,
    )


class memberBuckling:
    """
    Buckling of members with a thin-walled rectangular section under compression and bending about both axes, from
    EN 1993-1-1, 6.3.3 and Annex A, for elastic cross sections (class 3).

    Side a is along x and side b along y.  Moments are taken as uniform along the member, which is on the safe side.
    """

    def __init__(self, a, b, t, l, A, Ixx, Iyy, E=200e9, G=79.3e9, sigma_y=345e6, gamma_m=1.1, k=0.5, alpha_imperf=0.49):
        """
        Parameters
        ----------
        a, b, t : side lengths and wall thickness (m)
        l : length of the member (m)
        A, Ixx, Iyy : area and moments of inertia of the section
        E, G, sigma_y : Young's modulus, shear modulus and yield strength (Pa)
        gamma_m : partial factor for the resistance to instability
        k : buckling length over member length, 0.5 with both ends clamped
        alpha_imperf : imperfection factor
        """
        Wx, Wy = 2.0 * Ixx / b, 2.0 * Iyy / a
        self.N_rd, self.Mx_rd, self.My_rd = (v * sigma_y / gamma_m for v in (A, Wx, Wy))
        self.Ncrx, self.Ncry = (np.pi**2 * E * I / (k * l) ** 2 for I in (Ixx, Iyy))
        self.Chi_x, self.Chi_y = (self._reduction_factor(np.sqrt(A * sigma_y / N), alpha_imperf) for N in (self.Ncrx, self.Ncry))

        # Lateral-torsional buckling: bending about one axis with buckling about the other one, and no warping stiffness
        t = np.minimum(t, 0.5 * np.minimum(a, b))  # solid sections, such as bulkheads
        I_T = 2.0 * t * (a - t) ** 2 * (b - t) ** 2 / (a + b - 2.0 * t)
        Mcrx, Mcry = (np.sqrt(N * G * I_T) for N in (self.Ncry, self.Ncrx))
        self.Chi_LTx, self.Chi_LTy = (
            self._reduction_factor(np.sqrt(W * sigma_y / M), alpha_imperf) for W, M in ((Wx, Mcrx), (Wy, Mcry))
        )

    @staticmethod
    def _reduction_factor(slenderness, alpha_imperf):
        Phi = 0.5 * (1.0 + alpha_imperf * (slenderness - 0.2) + slenderness**2)
        return np.minimum(1.0 / (Phi + np.sqrt(Phi**2 - slenderness**2)), 1.0)

    def utilization(self, Fz, Mxx, Myy):
        """Largest utilization of both axes for an axial force Fz (negative in compression) and moments, with load factors."""
        N = np.maximum(-Fz, 0.0)
        nx, ny = N / self.Ncrx, N / self.Ncry
        reserve_x, reserve_y = np.maximum(1.0 - nx, 1e-2), np.maximum(1.0 - ny, 1e-2)  # below zero after Euler buckling
        Cmx, Cmy = 1.0 + 0.36 * 0.67 * nx, 1.0 + 0.36 * 0.67 * ny
        bending = Cmx * np.abs(Mxx) / (self.Chi_LTx * self.Mx_rd * reserve_x) + Cmy * np.abs(Myy) / (self.Chi_LTy * self.My_rd * reserve_y)
        mux, muy = reserve_x / np.maximum(1.0 - self.Chi_x * nx, 1e-2), reserve_y / np.maximum(1.0 - self.Chi_y * ny, 1e-2)
        return np.maximum(N / (self.Chi_x * self.N_rd) + mux * bending, N / (self.Chi_y * self.N_rd) + muy * bending)
