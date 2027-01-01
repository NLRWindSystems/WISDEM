import wisdem.commonse.cnumpy as np
from wisdem.commonse.solvers import newton


class CylinderBuckling:
    """
    Class for calculating cylinder buckling strengths based on DNV-RP-C202.

    Supports the following cylinder configurations:
    - Ring stiffened
    - Longitudinal stiffened
    - Orthogonally stiffened

    Calculates:
    - Shell buckling (3.1 to 3.6)
    - Column buckling (3.8)
    """

    def __init__(
        self,
        l,
        d,
        t,
        ring_stiffeners=False,
        num_longitudinal=0,
        E=200e9,
        G=79.3e9,
        sigma_y=345e6,
        gamma=0.0,
        mod_length=0.0,
        length=None,
        k=2.0,
        gamma_f=1.0,
        **kwargs,
    ):
        """
        Creates an instance of `CylinderBuckling`.

        Parameters
        ----------
        z : np.array | list
            Section positions (m).
        d : np.array | list
            Diameters at cylinder points defined in L (m2).
        t : np.array | list
            Thicknesses at cylinder points defined in L (m2).
        ring_stiffeners : bool
            If there are ring stiffeners: the general method for the local strength in column buckling.
            Default: False
        num_longitudinal : int
            Number of longitudinal stiffeners.
            Default: 0
        E : int | float
            Isotropic Young's modulus (Pa).
            Default: 200e9
        G : int | float
            Shear modulus (Pa).
            Default: 79.39e9
        sigma_y : int | float
            Yield Stress (Pa).
            Default: 345e6
        gamma : int | float
            Safety factor for all stresses together: that of the material, times that of the loads if the loads are without it.  If zero, the material factor of
            DNV, which depends on the slenderness.
        mod_length : float
            Difference of the sum of l and the length of the member (m).
        length : float | np.array
            Length for column buckling (m), for all sections or for each of them.  If not given, the sum of l, without mod_length.
        k : float
            Effective length factor: 2 if one end is free and the other one fixed.
        gamma_f : float
            The part of gamma for the loads, for the growth of the bending by the axial force.
        """

        self._l = np.array(l)
        self._d = np.array(d)
        self._t = np.array(t)
        self.E = E
        self.G = G
        self.sigma_y = sigma_y
        self.gamma = gamma
        self.mod_length = mod_length
        self.length = self._l.sum() - mod_length if length is None else length  # for column buckling
        self.k, self.gamma_f = k, gamma_f

        self.A = kwargs.get("A", np.zeros(len(self.t)))
        self.I = kwargs.get("I", np.zeros(len(self.t)))

        self._ring = ring_stiffeners
        self._long = num_longitudinal

    @property
    def d(self):
        """Section diameters at midpoints (m)."""
        if self._d.size == self._l.size + 1:
            return 0.5 * (self._d[1:] + self._d[:-1])
        elif self._d.size == self._l.size:
            return self._d
        else:
            raise ValueError(f"Incompatible size for diameter. Expected: {self._t.size + 1} vs {self._d.size}")

    @property
    def r(self):
        """Section radii at midpoints (m)."""

        return 0.5 * self.d

    @property
    def t(self):
        """Section thicknesses at midpoints (m)."""
        if self._l.size == self._t.size:
            return self._t
        elif self._l.size + 1 == self._t.size:
            return 0.5 * (self._t[1:] + self._t[:-1])
        else:
            raise ValueError(f"Incompatible size for thickness. Expected: {self._d.size - 1} vs {self._t.size}")

    @property
    def te(self):
        """Equivalent section thickness (m). Only applicable for longitudinal membrane stress."""

        if self.s is False:
            return self.t

        return self.t + self.A / self.s

    @property
    def Ac(self):
        """Cross sectional area of complete cylinder section"""
        Ac = (self.d**2 - (self.d - 2 * self.te) ** 2) * np.pi / 4.0
        Ac[self.A>0] = self.A[self.A>0]
        return Ac

    @property
    def Ic(self):
        """Cross sectional area of complete cylinder section"""
        Ic = (self.d**4 - (self.d - 2 * self.te) ** 4) * np.pi / 64.0
        Ic[self.I>0] = self.I[self.I>0]
        return Ic

    @property
    def s(self):
        """Section distance between longitudinal stiffeners (m)."""

        if self._long == 0:
            return False

        return np.pi * self.d / self._long

    @property
    def l(self):
        """Section heights (m)."""
        return self._l

    @property
    def v(self):
        """Poisson ratio for isotropic materials."""

        return 0.5 * self.E / self.G - 1.0

    @property
    def curvature_parameter(self):
        """"""

        if self._long:
            return ((self.s**2) / (self.r * self.t)) * np.sqrt(1 - self.v**2)

        else:
            return ((self.l**2) / (self.r * self.t)) * np.sqrt(1 - self.v**2)

    @property
    def Z(self):
        """Shorthand for `self.curvature_parameter`."""

        return self.curvature_parameter

    ## Buckling Coefficients
    # Ring Stiffened (unstiffened cylinder)
    def _C_axial_unstiffened(self):
        """See Section 3.4, Table 3-2."""

        psi = 1
        xi = 0.702 * self.Z
        rho = 0.5 * (1 + self.r / (150. * self.t)) ** -0.5
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_bending_unstiffened(self):
        """See Section 3.4, Table 3-2."""

        psi = 1
        xi = 0.702 * self.Z
        rho = 0.5 * (1 + self.r / (300. * self.t)) ** -0.5
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_torsion_unstiffened(self):
        """See Section 3.4, Table 3-2."""

        psi = 5.34
        xi = 0.856 * self.Z**0.75
        rho = 0.6
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_lateral_unstiffened(self):
        """See Section 3.4, Table 3-2."""

        psi = 4
        xi = 1.04 * np.sqrt(self.Z)
        rho = 0.6
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_hydrostatic_unstiffened(self):
        """See Section 3.4, Table 3-2."""

        psi = 2
        xi = 1.04 * np.sqrt(self.Z)
        rho = 0.6
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    # Longitudinal Stiffened and Orthongonally Stiffened
    def _C_axial_longitudinal(self):
        """See Section 3.3, Table 3-1."""

        if self.s is False:
            raise ValueError("Cylinder is not longitudinally stiffened. Incorrect use of this equation.")

        psi = 4
        xi = 0.702 * self.Z
        rho = 0.5 * (1 + self.r / (150.0 * self.t)) ** -0.5
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_shear_longitudinal(self):
        """See Section 3.3, Table 3-1."""

        if self.s is False:
            raise ValueError("Cylinder is not longitudinally stiffened. Incorrect use of this equation.")

        psi = 5.34 + 4 * (self.s / self.l) ** 2
        xi = 0.856 * np.sqrt(self.s / self.l) * self.Z**0.75
        rho = 0.6
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    def _C_compression_longitudinal(self):
        """See Section 3.3, Table 3-1."""

        if self.s is False:
            raise ValueError("Cylinder is not longitudinally stiffened. Incorrect use of this equation.")

        psi = (1 + (self.s / self.l) ** 2) ** 2
        xi = 1.04 * (self.s / self.l) * np.sqrt(self.Z)
        rho = 0.6
        return psi * np.sqrt(1 + (rho * xi / psi) ** 2)

    # Strength Calculations
    @property
    def fea(self):
        """Characteristic buckling strength due to axial loads."""

        if self._long:
            return self._shell_buckling_strength(self._C_axial_longitudinal())

        else:
            return self._shell_buckling_strength(self._C_axial_unstiffened())

    @property
    def fem(self):
        """Characteristic buckling strength due to bending loads."""

        if self._long:
            return self._shell_buckling_strength(self._C_axial_longitudinal())

        else:
            return self._shell_buckling_strength(self._C_bending_unstiffened())

    @property
    def fet(self):
        """Characteristic buckling strength due to torsion."""

        if self._long:
            return self._shell_buckling_strength(self._C_shear_longitudinal())

        else:
            return self._shell_buckling_strength(self._C_torsion_unstiffened())

    @property
    def feh(self):
        """Charcteristic buckling strength due to circumferntial compression."""

        if self._long:
            return self._shell_buckling_strength(self._C_compression_longitudinal())

        else:
            return self._shell_buckling_strength(self._C_lateral_unstiffened())

    def _shell_buckling_strength(self, C):
        """"""

        if self._long:
            return ((C * np.pi**2 * self.E) / (12 * (1 - self.v**2))) * (self.t / self.s) ** 2

        else:
            return ((C * np.pi**2 * self.E) / (12 * (1 - self.v**2))) * (self.t / self.l) ** 2

    def von_mises(self, axial, hoop, shear):
        a = ((axial + hoop) / 2.0) ** 2
        b = ((axial - hoop) / 2.0) ** 2
        c = shear**2

        return np.sqrt(a + 3.0 * (b + c))

    # Utilizations
    def run_buckling_checks(self, Fz, M, sigma_h, sigma_t):
        """

        Parameters
        ----------
        sigma_a :
        sigma_h :
        sigma_t :
        """

        # Axial stress contributions
        sigma_a, sigma_m = self.axial_stresses(Fz, M)

        shell_utilization = self.utilization_shell(sigma_a, sigma_m, sigma_h, sigma_t)
        fak = self.get_fak(sigma_a, sigma_m, sigma_h, sigma_t)
        global_utilization = self.utilization_global(sigma_a, sigma_m, fak)

        return {"Shell": shell_utilization, "Global": global_utilization}

    def axial_stresses(self, Fz, M):
        """Stresses from the axial force and from bending"""
        return Fz / (2 * np.pi * self.r * self.te), M * self.r / self.Ic

    def utilization_shell(self, _axial, _bending, _hoop, _shear):
        # Set Positive Stresses Equal to 0. See 3.2.4 - 3.2.6
        axial = np.abs(np.minimum(_axial, 0.0))
        # Bending comes in as a vector magnitude and is always positive
        bending = np.abs(_bending) #np.abs(np.minimum(_bending, 0.0))
        hoop = np.abs(np.minimum(_hoop, 0.0))
        shear = np.abs(_shear)
        
        eps = 1e-7
        vm = self.von_mises(axial + bending, hoop, shear) + eps

        lambda_s = np.sqrt((self.sigma_y / vm) * (axial / self.fea + bending / self.fem + hoop / self.feh + shear / self.fet))

        # Use DNV gamma unless specified by user
        gamma_m = 0.85 + 0.6 * lambda_s
        gamma_m[lambda_s < 0.5] = 1.15
        gamma_m[lambda_s >= 1.0] = 1.45
        gamma = self.gamma if self.gamma > 0.0 else gamma_m

        fks = self.sigma_y / np.sqrt(1 + lambda_s**4.0)
        fksd = fks / np.array(gamma)

        shell_util = vm / fksd

        return shell_util

    def get_fak(self, axial, bending, hoop, shear):
        """Local buckling strength for the check of column buckling, see 3.8.2.  In general it is the axial stress at which the shell buckles together with the
        other stresses.  The standard has a simpler method without the bending stress for shells without stiffeners."""
        if not (self._ring or self._long):
            return self.unstiffened_limit(hoop)
        # Using mean here instead of min for more stable performance in an optimization
        return self.mean_limit(self.axial_limit(np.mean(bending), np.mean(hoop), np.mean(shear)))

    def unstiffened_limit(self, hoop):
        """Local buckling strength of each section without stiffeners, equations (3.8.8) to (3.8.11), with the hoop stress positive in tension."""
        fy, fa, fh = self.sigma_y, self.fea, self.feh
        a = 1.0 + (fy / fa) ** 2
        b = (2.0 * fy**2 / (fa * fh) - 1.0) * hoop
        c = hoop**2 + (fy * hoop / fh) ** 2 - fy**2
        # Without a solution the hoop stress alone is too large
        none = np.real(c) >= 0.0
        c = np.where(none, -(fy**2), c)
        fak = (b + np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
        least = 0.01 * fy
        return np.where(none | (np.real(fak) < np.real(least)), least, fak)

    def mean_limit(self, fak):
        # Using mean instead of min here for more stable performance in optimization
        return np.maximum(np.abs(fak).mean(), 0.01 * np.mean(self.sigma_y))

    def axial_limit(self, bending_m, hoop_m, shear_m):
        """Axial stress where shell buckling occurs in each section (according the DNV standard) given the bending, hoop, shear"""

        # DNV's analytical solution for simple cases is our starting point
        a = 1 + (self.sigma_y / self.fea)**2
        b = hoop_m * (2 * self.sigma_y**2 / self.fea / self.feh - 1.0)
        c = hoop_m**2 + (self.sigma_y * hoop_m / self.feh)**2 - self.sigma_y**2
        axial_max0 = (b + np.sqrt(b**2 - 4*a*c)) / (2*a)
        
        margin = lambda axial: self._fak_wrapper(axial, bending_m, hoop_m, shear_m)
        fak = newton(margin, -axial_max0)

        # The other stresses alone may be too large already, and then nothing is left for the axial stress
        return np.where(np.real(margin(np.zeros(axial_max0.shape))) >= 0.0, 0.0, fak)

    def _fak_wrapper(self, axial, *data):
        bending, hoop, shear = data
        util = self.utilization_shell(axial, bending, hoop, shear)

        return util - 1

    def utilization_global(self, _sigma_a, sigma_m, fak):
        """Column buckling, equations (3.8.2) to (3.8.7), with the local buckling strength fak"""
        sigma_a = np.abs(np.minimum(_sigma_a, 0.0))

        # Euler buckling strength
        kL = self.k * self.length
        fE = (np.pi**2 * self.E * self.Ic) / (kL**2 * self.Ac)
        lambda_s = np.sqrt(fak / fE)

        # Material factor of DNV for the slenderness of the shell, unless specified by the user
        gamma = self.gamma
        if not gamma > 0.0:
            slender = np.sqrt(self.sigma_y / self.fea)
            gamma = 0.85 + 0.6 * slender
            gamma = np.where(np.real(slender) < 0.5, 1.15, np.where(np.real(slender) > 1.0, 1.45, gamma))

        fkc = np.where(np.real(lambda_s) > 1.34, 0.9 / lambda_s**2, 1.0 - 0.28 * lambda_s**2) * fak

        # The bending grows without limit at the Euler load, and has no meaning beyond it
        left = 1.0 - self.gamma_f * sigma_a / fE
        left = np.where(np.real(left) > 0.01, left, 0.01)
        return gamma * (sigma_a / fkc + sigma_m / left / fak)
