""" This module contains:
  - Polar: class to represent a polar (computes steady/unsteady parameters, corrections etc.)
  - blend: function to blend two polars
  - thicknessinterp_from_one_set: interpolate polars at different thickeness based on one set of polars
  - PolarSet: polars of one airfoil at different Reynolds numbers
  - read_polar, write_ccblade_jl: polar files
  - unsteady_coefficients: coefficients for AeroDyn 15
  - xfoil_flap: airfoil coordinates with a flap
"""

import copy
import logging
import os
import subprocess
import tempfile

import wisdem.commonse.cnumpy as np

logger = logging.getLogger(__name__)


class NoCrossingException(Exception):
    pass
class NoStallDetectedException(Exception):
    pass


class Polar(object):
    """
    Defines section lift, drag, and pitching moment coefficients as a
    function of angle of attack at a particular Reynolds number.
    Different parameters may be computed and different corrections applied.

    Available routines:
        - cl_interp         : cl at given alpha values
        - cd_interp         : cd at given alpha values
        - cm_interp         : cm at given alpha values
        - cn_interp         : cn at given alpha values
        - fs_interp       : separation function (compared to fully separated polar)
        - cl_fs_interp      : cl fully separated at given alpha values
        - cl_inv_interp     : cl inviscid at given alpha values
        - correction3D      : apply 3D rotatational correction
        - extrapolate       : extend polar data set using Viterna's method
        - unsteadyParams    : computes unsteady params e.g. needed by AeroDyn15
        - unsteadyparam     : same but (old)
        - plot              : plots the polar
        - alpha0            : computes and returns alpha0, also stored in _alpha0
        - linear_region     : determines the alpha and cl values in the linear region
        - cl_max            : cl_max
        - cl_linear_slope   : linear slope and the linear region
        - cl_fully_separated: fully separated cl
    """

    def __init__(self, filename=None, alpha=None, cl=None, cd=None, cm=None, Re=None,
            compute_params=False, radians=None, cl_lin_method='max'):
        """Constructor

        Parameters
        ----------
        filename: string
            If provided, the polar will be read from this file, see `read_polar`
        Re : float
            Reynolds number
        alpha : ndarray (deg)
            angle of attack
        cl : ndarray
            lift coefficient
        cd : ndarray
            drag coefficient
        cm : ndarray
            moment coefficient
        radians : bool
            unit of alpha; by default this is guessed from the values

        """
        # --- Potentially-locked properties
        # Introducing locks so that some properties become readonly if prescribed by user
        self._fs_lock     = False
        self._cl_fs_lock  = False
        self._cl_inv_lock = False
        # TODO lock _alpha0 and cl_alpha
        self.fs = None  # steady separation function
        self.cl_fs = None  # cl_fully separated
        self.cl_inv = None  # cl inviscid/linear/potential flow
        self._alpha0 = None
        self._linear_slope = None

        # Read polar according to fileformat, if filename provided
        if filename is not None:
            data = read_polar(filename)
            alpha = data['alpha']
            cl, cd, cm = data.get('cl'), data.get('cd'), data.get('cm')
            if Re is None:
                Re = data['Re']
            if radians and np.mean(np.abs(alpha)) > np.pi / 2:
                alpha = np.radians(alpha)
            for name in ('fs', 'cl_fs', 'cl_inv'):
                if name in data:
                    logger.debug('Using {} from input file.'.format(name))
                    setattr(self, name, data[name])
                    setattr(self, '_{}_lock'.format(name), True)
            nLocks = sum([self._fs_lock, self._cl_fs_lock, self._cl_inv_lock])
            if nLocks>0 and nLocks<3:
                raise Exception("For now, input files are assumed to have all or none of the columns: (fs, cl_fs, and cl_inv). Otherwise, we\'ll have to ensure consitency, and so far we dont...")

        self.Re = Re
        self.alpha = np.array(alpha)
        if cl is None:
            cl = np.zeros_like(self.alpha)
        if cd is None:
            cd = np.zeros_like(self.alpha)
        if cm is None:
            cm = np.zeros_like(self.alpha)
        self.cl = np.array(cl)
        self.cd = np.array(cd)
        self.cm = np.array(cm)
        if radians is None:
            # If the max alpha is above pi, most likely we are in degrees
            self._radians = np.mean(np.abs(self.alpha)) <= np.pi / 2
        else:
            self._radians = radians

        # NOTE: method needs to be in harmony for linear_slope and the one used in cl_fully_separated
        if compute_params:
            self._linear_slope, self._alpha0 = self.cl_linear_slope(method=cl_lin_method)
            if not self._cl_fs_lock:
                self.cl_fully_separated(method=cl_lin_method)
            if not self._cl_inv_lock:
                self.cl_inv = self._linear_slope * (self.alpha - self._alpha0)

    def __repr__(self):
        s='<{} object>:\n'.format(type(self).__name__)
        sunit = 'deg'
        if self._radians:
            sunit = 'rad'
        s+='Parameters:\n'
        s+=' - alpha, cl, cd, cm  : arrays of size {}\n'.format(len(self.alpha))
        s+=' - Re     :            {} \n'.format(self.Re)
        s+=' - _radians:           {} (True if alpha in radians)\n'.format(self._radians)
        s+=' - _alpha0:            {} [{}]\n'.format(self._alpha0, sunit)
        s+=' - _linear_slope:      {} [1/{}]\n'.format(self._linear_slope, sunit)
        s+='Derived parameters:\n'
        s+=' * cl_inv             : array of size {} \n'.format(len(self.alpha))
        s+=' * cl_fs              : array of size {} \n'.format(len(self.alpha))
        s+=' * fs                 : array of size {} \n'.format(len(self.alpha))
        s+=' * cl_lin (UNSURE)    : array of size {} \n'.format(len(self.alpha))
        s+='Functional parameters:\n'
        s+=' * alpha0 :            {} [{}]\n'.format(self.alpha0(),sunit)
        s+=' * cl_linear_slope :   {} [1/{}]\n'.format(self.cl_linear_slope()[0],sunit)
        s+=' * cl_max :            {} \n'.format(self.cl_max())
        s+=' * unsteadyParams :    {} \n'.format(self.unsteadyParams())
        s+='Useful functions:   cl_interp, cd_interp, cm_interp, fs_interp \n'
        s+='                    cl_fs_interp, cl_inv_interp,                 \n'
        s+='                    interpolant \n'
        s+='                    plot, extrapolate\n'
        return s


    # --- Potential read only properties
    @property
    def cl_inv(self):
        if self._cl_inv is None:
            self.cl_fully_separated() # computes cl_fs, cl_inv and fs
        return self._cl_inv
    @cl_inv.setter
    def cl_inv(self, cl_inv):
        if self._cl_inv_lock:
            raise Exception('Cl_inv was set by user, cannot modify it')
        else:
            self._cl_inv = cl_inv

    @property
    def cl_fs(self):
        if self._cl_fs is None:
            self.cl_fully_separated() # computes cl_fs, cl_inv and fs
        return self._cl_fs
    @cl_fs.setter
    def cl_fs(self, cl_fs):
        if self._cl_fs_lock:
            raise Exception('cl_fs was set by user, cannot modify it')
        else:
            self._cl_fs = cl_fs

    @property
    def fs(self):
        if self._fs is None:
            self.cl_fully_separated() # computes fs, cl_inv and fs
        return self._fs
    @fs.setter
    def fs(self, fs):
        if self._fs_lock:
            raise Exception('fs was set by user, cannot modify it')
        else:
            self._fs = fs


    # --- Interpolants
    def cl_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cl)

    def cd_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cd)

    def cm_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cm)

    def cn_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cn)

    def fs_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.fs)

    def cl_fs_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cl_fs)

    def cl_inv_interp(self, alpha):
        return np.interp(alpha, self.alpha, self.cl_inv)

    def interpolant(self, variables=['cl', 'cd', 'cm'], radians=None):
        """
        Create an interpolant `f` for a set of requested variables with alpha as input variable:
            var_array = f(alpha)

        This is convenient to quickly interpolate multiple polar variables at once.
        The interpolant returns an array corresponding to the interpolated values of the
        requested `variables`, in the same order as they are requested.

        When alpha is a scalar, f(alpha) is of length nVar = len(variables)
        When alpha is an array of length n, f(alpha) is of shape (nVar x n)

        INPUTS:
          - variables: list of variables that will be returned by the interpolant
                    Allowed values: ['alpha', 'cl', 'cd', 'cm', 'fs', 'cl_inv', 'cl_fs']
          - radians: enforce whether `alpha` is in radians or degrees

        OUTPUTS:
         - f: interpolant

        """
        from scipy.interpolate import interp1d

        MAP = {'alpha':self.alpha, 'cl':self.cl, 'cd':self.cd, 'cm':self.cm,
                'cl_inv':self.cl_inv, 'cl_fs':self.cl_fs, 'fs':self.fs}

        if radians is None:
            radians = self._radians

        # Create a Matrix with columns requested by user
        #polCols = polar.columns.values[1:]
        M = self.alpha # we start by alpha for convenience
        for v in variables:
            v = v.lower().strip()
            if v not in MAP.keys():
                raise Exception('Polar: cannot create an interpolant for variable `{}`, allowed variables: {}'.format(v, MAP.keys()))
            M = np.column_stack( (M, MAP[v]) )
        # We remove alpha
        M = M[:,1:]
        # Determine the "x" value for the interpolant (alpha in rad or deg)
        if radians == self._radians:
            alpha = self.alpha # the user requested the same as what we have
        else:
            if radians:
                alpha = np.radians(self.alpha)
            else:
                alpha = np.degrees(self.alpha)
        # Create the interpolant for requested variables with alpha as "x" axis
        f = interp1d(alpha, M.T)
        return f

    @property
    def cn(self):
        """ returns  : Cl cos(alpha) +  Cd      sin(alpha)
                  NOT: Cl cos(alpha) + (Cd-Cd0) sin(alpha)
        """
        if self._radians:
            return self.cl * np.cos(self.alpha) + self.cd * np.sin(self.alpha)
        else:
            return self.cl * np.cos(self.alpha * np.pi / 180) + self.cd * np.sin(self.alpha * np.pi / 180)

    @property
    def cl_lin(self): # TODO consider removing
        logger.debug('[WARN] Polar: cl_lin is a bit of a weird property. Not sure if it will be kept')
        if self.cl_inv is None:
            self.cl_fully_separated() # computes cl_fs, cl_inv and fs
        return self.cl_inv
        #if (self._linear_slope is None) and (self._alpha0 is None):
        #    self._linear_slope,self._alpha0=self.cl_linear_slope()
        #return self._linear_slope*(self.alpha-self._alpha0)

    def correction3D(
        self,
        r_over_R,
        chord_over_r,
        tsr,
        lift_method="DuSelig",
        drag_method="None",
        blending_method="linear_25_45",
        max_cl_corr=0.25,
        alpha_max_corr=None,
        alpha_linear_min=None,
        alpha_linear_max=None,
    ):
        """Applies 3-D corrections for rotating sections from the 2-D data.

        Parameters
        ----------
        r_over_R : float
            local radial position / rotor radius
        chord_over_r : float
            local chord length / local radial location
        tsr : float
            tip-speed ratio
        lift_method : string, optional
            flag switching between Du-Selig and Snel corrections
        drag_method : string, optional
            Eggers, DuSelig or None
        blending_method: string:
             blending method used to blend from 3D to 2D polar: 'linear_25_45' (default), 'heaviside' or
             'quadratic' (AirfoilPrep)
        max_cl_corr: float, optional
             maximum correction allowed, default is 0.25.  None: no limit
        alpha_max_corr : float, optional (deg)
            maximum angle of attack to apply full correction
        alpha_linear_min : float, optional (deg)
            angle of attack where linear portion of lift curve slope begins
        alpha_linear_max : float, optional (deg)
            angle of attack where linear portion of lift curve slope ends

        Returns
        -------
        polar : Polar
            A new Polar object corrected for 3-D effects

        Notes
        -----
        The Du-Selig method :cite:`Du1998A-3-D-stall-del` is used to correct lift, and
        the Eggers method :cite:`Eggers-Jr2003An-assessment-o` is used to correct drag.

        """

        if self._radians:
            return self.to_degrees().correction3D(r_over_R, chord_over_r, tsr, lift_method, drag_method, blending_method,
                                                  max_cl_corr, alpha_max_corr, alpha_linear_min, alpha_linear_max)
        if alpha_max_corr is None and alpha_linear_min is None and alpha_linear_max is None:
            alpha_linear_region, _, cl_slope, alpha0 = self.linear_region()
            alpha_linear_min = alpha_linear_region[0]
            alpha_linear_max = alpha_linear_region[-1]
            _, alpha_max_corr = self.cl_max()
            find_linear_region = False
        elif None in (alpha_max_corr, alpha_linear_min, alpha_linear_max):
            raise Exception(
                "Define all or none of the keyword arguments alpha_max_corr, alpha_linear_min, and alpha_linear_max"
            )
        else:
            find_linear_region = True

        # rename and convert units for convenience
        alpha = np.radians(self.alpha)
        cl_2d = self.cl
        cd_2d = self.cd
        alpha_max_corr = np.radians(alpha_max_corr)
        alpha_linear_min = np.radians(alpha_linear_min)
        alpha_linear_max = np.radians(alpha_linear_max)

        # parameters in Du-Selig model
        a = 1
        b = 1
        d = 1
        lam = tsr / (1 + tsr ** 2) ** 0.5  # modified tip speed ratio
        if np.abs(r_over_R)>1e-4:
            expon = d / lam / r_over_R
        else:
            expon = d / lam / 1e-4

        # find linear region with numpy polyfit
        if find_linear_region:
            idx = np.logical_and(alpha >= alpha_linear_min, alpha <= alpha_linear_max)
            p = np.polyfit(alpha[idx], cl_2d[idx], 1)
            cl_slope = p[0]
            alpha0 = -p[1] / cl_slope
        else:
            cl_slope = np.degrees(cl_slope)
            alpha0 = np.radians(alpha0)

        if lift_method == "DuSelig":
            # Du-Selig correction factor
            if np.abs(cl_slope)>1e-4:
                fcl = (
                    1.0
                    / cl_slope
                    * (1.6 * chord_over_r / 0.1267 * (a - chord_over_r ** expon) / (b + chord_over_r ** expon) - 1)
                )
                # Force fcl to stay non-negative
                if fcl < 0.:
                    fcl = 0.
            else:
                fcl=0.0
        elif lift_method == "Snel":
            # Snel correction
            fcl = 3.0 * chord_over_r ** 2.0
        else:
            raise Exception("The keyword argument lift_method (3d correction for lift) can only be DuSelig or Snel.")

        # 3D correction for lift
        cl_linear = cl_slope * (alpha - alpha0)
        cl_corr = fcl * (cl_linear - cl_2d)
        # Bound correction +/- max_cl_corr
        if max_cl_corr is not None:
            cl_corr = np.clip(cl_corr, -max_cl_corr, max_cl_corr)
        # Blending
        if blending_method == "linear_25_45":
            # We adjust fully between +/- 25 deg, linearly to +/- 45
            adj_alpha = np.radians([-180, -45, -25, 25, 45, 180])
            adj_value = np.array([0, 0, 1, 1, 0, 0])
            adj = np.interp(alpha, adj_alpha, adj_value)
        elif blending_method == "heaviside":
            # Apply (arbitrary!) smoothing function to smoothen the 3D corrections and zero them out away from alpha_max_corr
            delta_corr = 10
            y1 = 1.0 - smooth_heaviside(alpha, k=1, rng=(alpha_max_corr, alpha_max_corr + np.deg2rad(delta_corr)))
            y2 = smooth_heaviside(alpha, k=1, rng=(0.0, np.deg2rad(delta_corr)))
            adj = y1 * y2
        elif blending_method == "quadratic":
            # AirfoilPrep: full correction up to alpha_max_corr, none at 90 deg
            adj = ((np.pi / 2 - alpha) / (np.pi / 2 - alpha_max_corr)) ** 2
            adj[alpha <= alpha_max_corr] = 1.0
        else:
            raise NotImplementedError("blending :", blending_method)
        cl_3d = cl_2d + cl_corr * adj

        # Eggers 2003 correction for drag
        if drag_method == "Eggers":
            delta_cd = cl_corr * (np.sin(alpha) - 0.12 * np.cos(alpha)) / (np.cos(alpha) + 0.12 * np.sin(alpha)) * adj
        elif drag_method == "DuSelig":
            half = chord_over_r ** (expon / 2)
            fcd = (1.6 * chord_over_r / 0.1267 * (a - half) / (b + half) - 1) / cl_slope if np.abs(cl_slope) > 1e-4 else 0.0
            delta_cd = fcd * (cd_2d - np.interp(0.0, alpha, cd_2d))
        elif drag_method in ("None", None):
            delta_cd = 0.0
        else:
            raise Exception("The keyword argument drag_method (3d correction for drag) can only be Eggers, DuSelig or None.")

        cd_3d = cd_2d + delta_cd

        return type(self)(Re=self.Re, alpha=np.degrees(alpha), cl=cl_3d, cd=cd_3d, cm=self.cm, radians=False)

    def extrapolate(self, cdmax, AR=None, cdmin=0.001, nalpha=15):
        """Extrapolates force coefficients up to +/- 180 degrees using Viterna's method
        :cite:`Viterna1982Theoretical-and`.

        Parameters
        ----------
        cdmax : float
            maximum drag coefficient
        AR : float, optional
            aspect ratio = (rotor radius / chord_75% radius)
            if provided, cdmax is computed from AR
        cdmin: float, optional
            minimum drag coefficient.  used to prevent negative values that can sometimes occur
            with this extrapolation method
        nalpha: int, optional
            number of points to add in each segment of Viterna method

        Returns
        -------
        polar : Polar
            a new Polar object

        Notes
        -----
        If the current polar already supplies data beyond 90 degrees then
        this method cannot be used in its current form and will just return itself.

        If AR is provided, then the maximum drag coefficient is estimated as

        >>> cdmax = 1.11 + 0.018*AR


        """

        if cdmin < 0:
            raise Exception("cdmin cannot be < 0")
        if self._radians:
            return self.to_degrees().extrapolate(cdmax, AR=AR, cdmin=cdmin, nalpha=nalpha)

        # lift coefficient adjustment to account for assymetry
        cl_adj = 0.7

        # estimate CD max
        if AR is not None:
            cdmax = 1.11 + 0.018 * AR
        self.cdmax = max(max(self.cd), cdmax)

        # extract matching info from ends
        alpha_high = np.radians(self.alpha[-1])
        cl_high = self.cl[-1]
        cd_high = self.cd[-1]
        cm_high = self.cm[-1]

        alpha_low = np.radians(self.alpha[0])
        cl_low = self.cl[0]
        cd_low = self.cd[0]

        if alpha_high > np.pi / 2:
            raise Exception("alpha[-1] > pi/2")
        if alpha_low < -np.pi / 2:
            raise Exception("alpha[0] < -pi/2")

        # parameters used in model
        sa = np.sin(alpha_high)
        ca = np.cos(alpha_high)
        self.A = (cl_high - self.cdmax * sa * ca) * sa / ca ** 2
        self.B = (cd_high - self.cdmax * sa * sa) / ca

        # alpha_high <-> 90
        alpha1 = np.linspace(alpha_high, np.pi / 2, nalpha)
        alpha1 = alpha1[1:]  # remove first element so as not to duplicate when concatenating
        cl1, cd1 = self.__Viterna(alpha1, 1.0)

        # 90 <-> 180-alpha_high
        alpha2 = np.linspace(np.pi / 2, np.pi - alpha_high, nalpha)
        alpha2 = alpha2[1:]
        cl2, cd2 = self.__Viterna(np.pi - alpha2, -cl_adj)

        # 180-alpha_high <-> 180
        alpha3 = np.linspace(np.pi - alpha_high, np.pi, nalpha)
        alpha3 = alpha3[1:]
        cl3, cd3 = self.__Viterna(np.pi - alpha3, 1.0)
        cl3 = (alpha3 - np.pi) / alpha_high * cl_high * cl_adj  # override with linear variation

        if alpha_low <= -alpha_high:
            alpha4 = []
            cl4 = []
            cd4 = []
            alpha5max = alpha_low
        else:
            # -alpha_high <-> alpha_low
            # Note: this is done slightly differently than AirfoilPrep for better continuity
            alpha4 = np.linspace(-alpha_high, alpha_low, nalpha)
            alpha4 = alpha4[1:-2]  # also remove last element for concatenation for this case
            cl4 = -cl_high * cl_adj + (alpha4 + alpha_high) / (alpha_low + alpha_high) * (cl_low + cl_high * cl_adj)
            cd4 = cd_low + (alpha4 - alpha_low) / (-alpha_high - alpha_low) * (cd_high - cd_low)
            alpha5max = -alpha_high

        # -90 <-> -alpha_high
        alpha5 = np.linspace(-np.pi / 2, alpha5max, nalpha)
        alpha5 = alpha5[1:]
        if alpha_low == -alpha_high:
            alpha5 = alpha5[:-1]
        cl5, cd5 = self.__Viterna(-alpha5, -cl_adj)

        # -180+alpha_high <-> -90
        alpha6 = np.linspace(-np.pi + alpha_high, -np.pi / 2, nalpha)
        alpha6 = alpha6[1:]
        cl6, cd6 = self.__Viterna(alpha6 + np.pi, cl_adj)

        # -180 <-> -180 + alpha_high
        alpha7 = np.linspace(-np.pi, -np.pi + alpha_high, nalpha)
        cl7, cd7 = self.__Viterna(alpha7 + np.pi, 1.0)
        cl7 = (alpha7 + np.pi) / alpha_high * cl_high * cl_adj  # linear variation

        alpha = np.concatenate((alpha7, alpha6, alpha5, alpha4, np.radians(self.alpha), alpha1, alpha2, alpha3))
        cl = np.concatenate((cl7, cl6, cl5, cl4, self.cl, cl1, cl2, cl3))
        cd = np.concatenate((cd7, cd6, cd5, cd4, self.cd, cd1, cd2, cd3))

        cd = np.maximum(cd, cdmin)  # don't allow negative drag coefficients

        # Setup alpha and cm to be used in extrapolation
        cm1_alpha = np.floor(self.alpha[0] / 10.0) * 10.0
        cm2_alpha = np.ceil(self.alpha[-1] / 10.0) * 10.0
        alpha_num = np.abs(int((-180.0 - cm1_alpha) / 10.0 - 1))
        alpha_cm1 = np.linspace(-180.0, cm1_alpha, alpha_num)
        alpha_cm2 = np.linspace(cm2_alpha, 180.0, int((180.0 - cm2_alpha) / 10.0 + 1))
        if cm1_alpha == self.alpha[0]:
            alpha_cm1 = alpha_cm1[:-1]
        if cm2_alpha == self.alpha[-1]:
            alpha_cm2 = alpha_cm2[1:]
        alpha_cm = np.concatenate(
            (alpha_cm1, self.alpha, alpha_cm2)
        )  # Specific alpha values are needed for cm function to work
        cm1 = np.zeros(len(alpha_cm1))
        cm2 = np.zeros(len(alpha_cm2))
        cm_ext = np.concatenate((cm1, self.cm, cm2))
        if np.count_nonzero(self.cm) > 0:
            cmCoef = self.__CMCoeff(cl_high, cd_high, cm_high)  # get cm coefficient
            cl_cm = np.interp(alpha_cm, np.degrees(alpha), cl)  # get cl for applicable alphas
            cd_cm = np.interp(alpha_cm, np.degrees(alpha), cd)  # get cd for applicable alphas
            alpha_low_deg = self.alpha[0]
            alpha_high_deg = self.alpha[-1]
            for i in range(len(alpha_cm)):
                cm_new = self.__getCM(i, cmCoef, alpha_cm, cl_cm, cd_cm, alpha_low_deg, alpha_high_deg)
                if cm_new is None:
                    pass  # For when it reaches the range of cm's that the user provides
                else:
                    cm_ext[i] = cm_new
        cm = np.interp(np.degrees(alpha), alpha_cm, cm_ext)
        return type(self)(Re=self.Re, alpha=np.degrees(alpha), cl=cl, cd=cd, cm=cm, radians=False)

    def to_degrees(self):
        """The same polar with alpha in degrees."""
        alpha = np.degrees(self.alpha) if self._radians else self.alpha
        return type(self)(Re=self.Re, alpha=alpha, cl=self.cl, cd=self.cd, cm=self.cm, radians=False)

    def blend(self, other, weight):
        """Blend with another polar; weight 0 is this polar, 1 the other one."""
        return blend(self, other, weight)


    def __Viterna(self, alpha, cl_adj):
        """private method to perform Viterna extrapolation"""

        alpha = np.maximum(alpha, 0.0001)  # prevent divide by zero

        cl = self.cdmax / 2 * np.sin(2 * alpha) + self.A * np.cos(alpha) ** 2 / np.sin(alpha)
        cl = cl * cl_adj

        cd = self.cdmax * np.sin(alpha) ** 2 + self.B * np.cos(alpha)

        return cl, cd

    def __CMCoeff(self, cl_high, cd_high, cm_high):
        """private method to obtain CM0 and CMCoeff"""

        found_zero_lift = False

        for i in range(len(self.cm) - 1):
            if np.abs(self.alpha[i]) < 20.0 and self.cl[i] <= 0 and self.cl[i + 1] >= 0:
                p = -self.cl[i] / (self.cl[i + 1] - self.cl[i])
                cm0 = self.cm[i] + p * (self.cm[i + 1] - self.cm[i])
                found_zero_lift = True
                break

        if not found_zero_lift:
            p = -self.cl[0] / (self.cl[1] - self.cl[0])
            cm0 = self.cm[0] + p * (self.cm[1] - self.cm[0])
        self.cm0 = cm0
        alpha_high = np.radians(self.alpha[-1])
        XM = (-cm_high + cm0) / (cl_high * np.cos(alpha_high) + cd_high * np.sin(alpha_high))
        cmCoef = (XM - 0.25) / np.tan((alpha_high - np.pi / 2))
        return cmCoef

    def __getCM(self, i, cmCoef, alpha, cl_ext, cd_ext, alpha_low_deg, alpha_high_deg):
        """private method to extrapolate Cm"""

        cm_new = 0
        if alpha[i] >= alpha_low_deg and alpha[i] <= alpha_high_deg:
            return
        if alpha[i] > -165 and alpha[i] < 165:
            if np.abs(alpha[i]) < 0.01:
                cm_new = self.cm0
            else:
                if alpha[i] > 0:
                    x = cmCoef * np.tan(np.radians(alpha[i]) - np.pi / 2) + 0.25
                    cm_new = self.cm0 - x * (
                        cl_ext[i] * np.cos(np.radians(alpha[i])) + cd_ext[i] * np.sin(np.radians(alpha[i]))
                    )
                else:
                    x = cmCoef * np.tan(-np.radians(alpha[i]) - np.pi / 2) + 0.25
                    cm_new = -(
                        self.cm0
                        - x * (-cl_ext[i] * np.cos(-np.radians(alpha[i])) + cd_ext[i] * np.sin(-np.radians(alpha[i])))
                    )
        else:
            if alpha[i] == 165:
                cm_new = -0.4
            elif alpha[i] == 170:
                cm_new = -0.5
            elif alpha[i] == 175:
                cm_new = -0.25
            elif alpha[i] == 180:
                cm_new = 0
            elif alpha[i] == -165:
                cm_new = 0.35
            elif alpha[i] == -170:
                cm_new = 0.4
            elif alpha[i] == -175:
                cm_new = 0.2
            elif alpha[i] == -180:
                cm_new = 0
            else:
                logger.debug("Angle encountered for which there is no CM table value " "(near +/-180 deg). Program will stop.")
        return cm_new

    def unsteadyParams(self, window_offset=None, nMin=720):
        """Unsteady aerodynamic parameters for AeroDyn input files.

        Parameters
        ----------
        window_offset : array_like of 2 values
            the linear region is looked for between these offsets from the angle of zero normal force;
            by default -5 and 10 deg.  Same unit as alpha.
        nMin : int
            interpolate polars with fewer points than this

        Returns
        -------
        alpha0 : float
            angle of attack at zero lift.  All angles are in degrees.
        alpha1, alpha2 : float
            angles of attack above and below alpha0 where the separation function is 0.7, which is about stall
        cnSlope : float
            slope of the normal force coefficient (1/rad)
        Cn1, Cn2 : float
            critical normal force coefficients of leading edge separation at positive and negative angles of attack
        Cd0, Cm0 : float
            drag and moment coefficients at zero lift

        Notes
        -----
        The angles of zero lift and of zero normal force are usually within 0.005 deg of each other, more at the root of a blade.
        """
        if window_offset is None:
            dwin = np.radians([-5, 10]) if self._radians else np.array([-5, 10])
        else:
            dwin = np.asarray(window_offset)
        cl = np.where(np.abs(self.cl) < 1e-10, 0.0, self.cl)
        cd = self.cd
        alpha = self.alpha

        if len(alpha)<nMin:
            #print('[INFO] Polar: unsteady params, interpolating polar data to have sufficient number of points')
            # we interpolate
            alpha_lin = np.linspace(np.min(alpha), np.max(alpha), nMin)
            alpha = np.unique(np.sort(np.concatenate((alpha, alpha_lin))))
            cl = self.cl_interp(alpha)
            cd = self.cd_interp(alpha)

        if self._radians:
            cn = cl * np.cos(alpha) + cd * np.sin(alpha)
        else:
            cn = cl * np.cos(alpha * np.pi / 180) + cd * np.sin(alpha * np.pi / 180)

        # --- Zero lift
        alpha0 = self.alpha0()
        cd0 = self.cd_interp(alpha0)
        cm0 = self.cm_interp(alpha0)

        # --- Zero cn
        if self._radians:
            window = [np.radians(-20), np.radians(20)]
        else:
            window = [-20, 20]
        try:
            alpha0cn = _find_alpha0(alpha, cn, window, direction='up', value_if_constant = 0.)
        except NoCrossingException:
            logger.debug("[WARN] Polar: Cn unsteady, cannot find zero crossing with up direction, trying down direction")
            alpha0cn = _find_alpha0(alpha, cn, window, direction='down')

        # checks for inppropriate data (like cylinders)
        if np.all(np.isclose(cl, cl[0], atol=1e-9)):
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        # --- cn "inflection" or "Max" points
        # These point are detected from slope changes of cn, positive of negative inflections
        # The upper stall point is the first point after alpha0 with a "hat" inflection
        # The lower stall point is the first point below alpha0 with a "v" inflection
        try:
            a_MaxUpp, cn_MaxUpp, a_MaxLow, cn_MaxLow = _find_max_points(alpha, cn, alpha0, method="inflections")
        except NoStallDetectedException:
            logger.debug('[WARN] Polar: Cn unsteady, cannot find stall based on inflections, using min and max')
            a_MaxUpp, cn_MaxUpp, a_MaxLow, cn_MaxLow = _find_max_points(alpha, cn, alpha0, method="minmax")

        # --- cn slope
        # Different method may be used. The max method ensures the the curve is always below its tangent
        # Leastsquare fit in the region alpha0cn+window_offset
        cnSlope_poly, a0cn_poly = _find_slope(alpha, cn, window=alpha0cn + dwin, method="leastsquare", x0=alpha0cn)
        #cnSlope_poly, a0cn_poly = _find_slope(alpha, cn, window=alpha0cn + dwin, method="leastsquare")
        # Max (KEEP ME)
        # cnSlope_max,a0cn_max = _find_slope(alpha, cn, window=[alpha0cn,a_StallUpp], method='max', xi=alpha0cn)
        # Optim
        # cnSlope_optim,a0cn_optim = _find_slope(alpha, cn, window=[alpha0-5,alpha0+20], method='optim', x0=alpha0cn)
        ## FiniteDiff
        # cnSlope_FD,a0cn_FD = _find_slope(alpha, cn, method='finitediff_1c', xi=alpha0cn)
        # slopesRel=np.array([cnSlope_poly,cnSlope_max,cnSlope_optim,cnSlope_FD])*180/np.pi/(2*np.pi)
        cnSlope = cnSlope_poly

        # --- cn at "stall onset" (Trailling Edge Separation) locations, when cn deviates from the linear region
        a_TSELow, a_TSEUpp = _find_TSE_region(alpha, cn, cnSlope, alpha0cn, deviation=0.05)
        cn_TSEUpp_lin = cnSlope * (a_TSEUpp - alpha0cn)
        cn_TSELow_lin = cnSlope * (a_TSELow - alpha0cn)
        cn_TSEUpp = np.interp(a_TSEUpp, alpha, cn)
        cn_TSELow = np.interp(a_TSELow, alpha, cn)

        # --- cn at points where f=0.7
        cn_f = cnSlope * (alpha - alpha0cn) * ((1 + np.sqrt(0.7)) / 2) ** 2
        xInter, _ = _intersections(alpha, cn_f, alpha, cn)
        #fig,ax = plt.subplots(1, 1, sharey=False, figsize=(6.4,4.8)) # (6.4,4.8)
        #fig.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.11, hspace=0.20, wspace=0.20)
        #ax.plot(alpha, cn_f    , label='cn_f')
        #ax.plot(alpha, cn    , label='cn')
        #ax.set_xlabel('')
        #ax.set_ylabel('')
        #ax.legend()
        #plt.show()
        if len(xInter) == 3:
            a_f07_Upp = xInter[2]
            a_f07_Low = xInter[0]
        else:
            logger.debug('[WARN] Polar: Cn unsteady, cn_f does not intersect cn 3 times. Intersections:{}.'.format(xInter))
            a_f07_Upp =  np.abs(xInter[0])
            a_f07_Low = -np.abs(xInter[0])

        # --- DEBUG plot
        #         import matplotlib.pyplot as plt
        #         plt.plot(alpha, cn,label='cn')
        #         plt.xlim([-50,50])
        #         plt.ylim([-3,3])
        #         plt.plot([alpha0-5,alpha0-5]  ,[-3,3],'k--')
        #         plt.plot([alpha0+10,alpha0+10],[-3,3],'k--')
        #         plt.plot([alpha0,alpha0],[-3,3],'r-')
        #         plt.plot([alpha0cn,alpha0cn],[-3,3],'b-')
        #
        #         plt.plot(alpha, cn_f,label='cn_f')
        #         plt.plot(a_f07_Upp,self.cn_interp(a_f07_Upp),'d',label='Cn f07 Up')
        #         plt.plot(a_f07_Low,self.cn_interp(a_f07_Low),'d',label='Cn f07 Low')
        #         plt.plot(a_TSEUpp,cn_TSEUpp,'o',label='Cn TSEUp')
        #         plt.plot(a_TSELow,cn_TSELow,'o',label='Cn TSELow')
        #         plt.plot(a_TSEUpp,cn_TSEUpp_lin,'+',label='Cn TSEUp lin')
        #         plt.plot(a_TSELow,cn_TSELow_lin,'+',label='Cn TSELow lin')
        #         plt.plot(alpha,cnSlope *(alpha-alpha0cn),'--',  label ='Linear')
        # #         plt.plot(a_MaxUpp,cnMaxUpp,'o',label='Cn MaxUp')
        # #         plt.plot(a_MaxLow,cnMaxLow,'o',label='Cn MaxLow')
        # #         plt.plot(alpha,cnSlope_poly *(alpha-a0cn_poly),'--',  label ='Polyfit   '+sSlopes[0])
        # #         plt.plot(alpha,cnSlope_max  *(alpha-a0cn_max),'--',   label ='Max       '+sSlopes[1])
        # #         plt.plot(alpha,cnSlope_optim*(alpha-a0cn_optim),'--', label ='Optim     '+sSlopes[2])
        # #         plt.plot(alpha,cnSlope_FD   *(alpha-a0cn_FD),'--',    label ='FiniteDiff'+sSlopes[3])
        # # #         plt.plot(alpha      , np.pi/180*cnSlope*(alpha-alpha0),label='cn lin')
        # # #         plt.plot(alpha1, np.pi/180*cnSlope*(alpha1-alpha0),'o',label='cn Stall')
        # # #         plt.plot(alpha2, np.pi/180*cnSlope*(alpha2-alpha0),'o',label='cn Stall')
        #         plt.legend()
        #         mng=plt.get_current_fig_manager()
        #         mng.full_screen_toggle()
        #         plt.show()
        #         raise Exception()

        # --- Deciding what we return
        # Critical value of C0n at leading edge separation
        #         cn1   = cn_TSEUpp_lin
        #         cn2   = cn_TSELow_lin
        cn1 = cn_MaxUpp
        cn2 = cn_MaxLow
        # Alpha at f=0.7
        #         alpha1= a_TSEUpp
        #         alpha2= a_TSELow
        alpha1 = a_f07_Upp
        alpha2 = a_f07_Low

        #
        if self._radians:
            alpha0 = np.degrees(alpha0)
            alpha1 = np.degrees(alpha1)
            alpha2 = np.degrees(alpha2)
            cnSlope = cnSlope
        else:
            cnSlope = cnSlope * 180 / np.pi
        # --- Sanity checks performed by OpenFAST
        deltaAlpha = 5
        if alpha0<alpha2:
            logger.debug('[WARN] Polar: alpha0<alpha2, changing alpha2..')
            alpha2 = alpha0 - deltaAlpha
            #raise Exception('alpha0 must be greater than alpha2')

        return (alpha0, alpha1, alpha2, cnSlope, cn1, cn2, cd0, cm0)

    def unsteadyparam(self, alpha_linear_min=-5, alpha_linear_max=5):
        """compute unsteady aero parameters used in AeroDyn input file

        Parameters
        ----------
        alpha_linear_min : float, optional (deg)
            angle of attack where linear portion of lift curve slope begins
        alpha_linear_max : float, optional (deg)
            angle of attack where linear portion of lift curve slope ends

        Returns
        -------
        aerodynParam : tuple of floats
            (control setting, stall angle, alpha for 0 cn, cn slope,
            cn at stall+, cn at stall-, alpha for min CD, min(CD))

        """

        alpha = np.radians(self.alpha)
        cl = self.cl
        cd = self.cd

        alpha_linear_min = np.radians(alpha_linear_min)
        alpha_linear_max = np.radians(alpha_linear_max)

        cn = cl*np.cos(alpha) + cd*np.sin(alpha)

        # find linear region
        idx = np.logical_and(alpha >= alpha_linear_min,
                             alpha <= alpha_linear_max)

        # checks for inppropriate data (like cylinders)
        if len(idx) < 10 or len(np.unique(cl)) < 10:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,0.0

        # linear fit
        p = np.polyfit(alpha[idx], cn[idx], 1)
        m = p[0]
        alpha0 = -p[1]/m

        # find cn at "stall onset" locations, when cn deviates from the linear region
        alphaUpper    = np.radians(np.arange(40.0))
        alphaLower    = np.radians(np.arange(5.0, -40.0, -1))
        cnUpper       = np.interp(alphaUpper, alpha, cn)
        cnLower       = np.interp(alphaLower, alpha, cn)
        cnLinearUpper = m*(alphaUpper - alpha0)
        cnLinearLower = m*(alphaLower - alpha0)
        deviation     = 0.05                  # threshold for cl in detecting stall

        alphaU = np.interp(deviation, cnLinearUpper-cnUpper, alphaUpper)
        alphaL = np.interp(deviation, cnLower-cnLinearLower, alphaLower)

        # compute cn at stall according to linear fit
        cnStallUpper = m*(alphaU-alpha0)
        cnStallLower = m*(alphaL-alpha0)

        # find min cd
        minIdx = np.argmin(cd)

        # return: control setting, stall angle, alpha for 0 cn, cn slope,
        #         cn at stall+, cn at stall-, alpha for min CD, min(CD)
        return (0.0, np.degrees(alphaU), np.degrees(alpha0), m,
                cnStallUpper, cnStallLower, alpha[minIdx], cd[minIdx])

    def plot(self):
        """plot cl/cd/cm polar

        Returns
        -------
        figs : list of figure handles

        """
        import matplotlib.pyplot as plt

        p = self

        figs = []

        # plot cl
        fig = plt.figure()
        figs.append(fig)
        ax = fig.add_subplot(111)
        plt.plot(p.alpha, p.cl, label="Re = " + str(p.Re / 1e6) + " million")
        ax.set_xlabel("angle of attack (deg)")
        ax.set_ylabel("lift coefficient")
        ax.legend(loc="best")

        # plot cd
        fig = plt.figure()
        figs.append(fig)
        ax = fig.add_subplot(111)
        ax.plot(p.alpha, p.cd, label="Re = " + str(p.Re / 1e6) + " million")
        ax.set_xlabel("angle of attack (deg)")
        ax.set_ylabel("drag coefficient")
        ax.legend(loc="best")

        # plot cm
        fig = plt.figure()
        figs.append(fig)
        ax = fig.add_subplot(111)
        ax.plot(p.alpha, p.cm, label="Re = " + str(p.Re / 1e6) + " million")
        ax.set_xlabel("angle of attack (deg)")
        ax.set_ylabel("moment coefficient")
        ax.legend(loc="best")

        return figs

    def alpha0(self, window=None):
        """ Finds alpha0, angle of zero lift """
        if window is None:
            if self._radians:
                window = [np.radians(-30), np.radians(30)]
            else:
                window = [-30, 30]
        window = _alpha_window_in_bounds(self.alpha, window)
        # print(window)
        # print(self.alpha)
        # print(self._radians)
        # print(self.cl)
        # print(window)

        return _find_alpha0(self.alpha, self.cl, window)

    def linear_region(self, delta_alpha0=4, method_linear_fit="max"):
        cl_slope, alpha0 = self.cl_linear_slope()
        alpha_linear_region = np.asarray(_find_TSE_region(self.alpha, self.cl, cl_slope, alpha0, deviation=0.05))
        cl_linear_region = (alpha_linear_region - alpha0) * cl_slope

        return alpha_linear_region, cl_linear_region, cl_slope, alpha0

    def cl_max(self, window=None):
        """ Finds cl_max , returns (Cl_max,alpha_max) """
        if window is None:
            if self._radians:
                window = [np.radians(-40), np.radians(40)]
            else:
                window = [-40, 40]

        # Constant case or only one value
        if np.all(self.cl == self.cl[0]) or len(self.cl) == 1:
            return self.cl, self.alpha

        # Ensuring window is within our alpha values
        window = _alpha_window_in_bounds(self.alpha, window)

        # Finding max within window
        iwindow = np.where((self.alpha >= window[0]) & (self.alpha <= window[1]))
        alpha = self.alpha[iwindow]
        cl = self.cl[iwindow]
        i_max = np.argmax(cl)
        if i_max == len(iwindow):
            raise Exception(
                "Max cl is at the window boundary ([{};{}]), increase window (TODO automatically)".format(
                    window[0], window[1]
                )
            )
            pass
        cl_max = cl[i_max]
        alpha_cl_max = alpha[i_max]
        #         alpha_zc,i_zc = _zero_crossings(x=alpha,y=cl,direction='up')
        #         if len(alpha_zc)>1:
        #             raise Exception('Cannot find alpha0, {} zero crossings of Cl in the range of alpha values: [{} {}] '.format(len(alpha_zc),window[0],window[1]))
        #         elif len(alpha_zc)==0:
        #             raise Exception('Cannot find alpha0, no zero crossing of Cl in the range of alpha values: [{} {}] '.format(window[0],window[1]))
        #
        #         alpha0=alpha_zc[0]
        return cl_max, alpha_cl_max


    def cl_linear_slope(self, window=None, method="optim", radians=False):
        """Slope of the linear region and angle of attack at zero lift.

        Units are those of alpha, or radians if radians=True.
        """
        return cl_linear_slope(self.alpha, self.cl, window=window, method=method, inputInRadians=self._radians, radians=radians)

    def cl_fully_separated(self, method='max'):
        alpha0 = self.alpha0()
        cla,_, = self.cl_linear_slope(method=method)
        if cla == 0:
            cl_fs = self.cl  # when fs ==1
            fs = self.cl * 0
        else:
            cl_ratio = self.cl / (cla * (self.alpha - alpha0))
            cl_ratio[np.where(cl_ratio < 0)] = 0
            if self._fs_lock:
                fs = self.fs
            else:
                fs = (2 * np.sqrt(cl_ratio) - 1) ** 2
                fs[np.where(fs < 1e-15)] = 0
            # Initialize to linear region (in fact only at singularity, where fs=1)
            cl_fs = self.cl / 2.0  # when fs ==1
            # Region where fs<1, merge
            I = np.where(fs < 1)
            cl_fs[I] = (self.cl[I] - cla * (self.alpha[I] - alpha0) * fs[I]) / (1.0 - fs[I])
            # Outside region, use steady data
            iHig = np.ma.argmin(np.ma.MaskedArray(fs, self.alpha < alpha0))
            iLow = np.ma.argmin(np.ma.MaskedArray(fs, self.alpha > alpha0))
            cl_fs[0 : iLow + 1] = self.cl[0 : iLow + 1]
            cl_fs[iHig + 1 : -1] = self.cl[iHig + 1 : -1]

        # Ensuring everything is consistent (but we cant with user provided values..)
        cl_inv = cla * (self.alpha - alpha0)
        if not self._fs_lock:
            fs = (self.cl - cl_fs) / (cl_inv - cl_fs + 1e-10)
            fs[np.where(fs < 1e-15)] = 0
            fs[np.where(fs > 1)] = 1
            # Storing
            self.fs = fs
        self.cl_fs = cl_fs
        if not self._cl_inv_lock:
            self.cl_inv = cl_inv
        return cl_fs, fs

    def dynaStallOye_DiscreteStep(self, alpha_t, tau, fs_prev, dt):
        # compute aerodynamical force from aerodynamic data
        # interpolation from data
        fs = self.fs_interp(alpha_t)
        Clinv = self.cl_inv_interp(alpha_t)
        Clfs = self.cl_fs_interp(alpha_t)
        # dynamic stall model
        fs_dyn = fs + (fs_prev - fs) * np.exp(-dt / tau)
        Cl = fs_dyn * Clinv + (1 - fs_dyn) * Clfs
        return Cl, fs_dyn


def blend(pol1, pol2, weight):
    """Blend this polar with another one with the specified weighting

    Parameters
    ----------
    pol1:  (class Polar or array) first polar
    pol2:  (class Polar or array) second polar
    weight: (float)  blending parameter between 0 (first polar) and 1 (second polar)

    Returns
    -------
    polar : (class Polar or array) a blended Polar
    """
    bReturnObject = False
    if hasattr(pol1, "cl"):
        bReturnObject = True
        alpha1 = pol1.alpha
        M1 = np.zeros((len(alpha1), 4))
        M1[:, 0] = pol1.alpha
        M1[:, 1] = pol1.cl
        M1[:, 2] = pol1.cd
        M1[:, 3] = pol1.cm
    else:
        alpha1 = pol1[:, 0]
        M1 = pol1
    if hasattr(pol2, "cl"):
        bReturnObject = True
        alpha2 = pol2.alpha
        M2 = np.zeros((len(alpha2), 4))
        M2[:, 0] = pol2.alpha
        M2[:, 1] = pol2.cl
        M2[:, 2] = pol2.cd
        M2[:, 3] = pol2.cm
    else:
        alpha2 = pol2[:, 0]
        M2 = pol2
    # Define range of alpha, merged values and truncate if one set beyond the other range
    alpha = np.union1d(alpha1, alpha2)
    min_alpha = max(alpha1.min(), alpha2.min())
    max_alpha = min(alpha1.max(), alpha2.max())
    alpha = alpha[np.logical_and(alpha >= min_alpha, alpha <= max_alpha)]
    # alpha = np.array([a for a in alpha if a >= min_alpha and a <= max_alpha])

    # Creating new output matrix to store polar
    M = np.zeros((len(alpha), M1.shape[1]))
    M[:, 0] = alpha

    # interpolate to new alpha and linearly blend
    for j in np.arange(1, M.shape[1]):
        v1 = np.interp(alpha, alpha1, M1[:, j])
        v2 = np.interp(alpha, alpha2, M2[:, j])
        M[:, j] = (1 - weight) * v1 + weight * v2
    if hasattr(pol1, "Re"):
        Re = pol1.Re + weight * (pol2.Re - pol1.Re)
    else:
        Re = np.nan

    if bReturnObject:
        return type(pol1)(Re=Re, alpha=M[:, 0], cl=M[:, 1], cd=M[:, 2], cm=M[:, 3], radians=getattr(pol1, '_radians', None))
    else:
        return M


def thicknessinterp_from_one_set(thickness, polarList, polarThickness):
    """Returns a set of interpolated polars from one set of polars at known thicknesses and a list of thickness
    The nearest polar is used when the thickness is beyond the range of values of the input polars.
    """
    thickness = np.asarray(thickness)
    polarThickness = np.asarray(polarThickness)
    polarList = np.asarray(polarList)
    tmax_in = np.max(thickness)
    tmax_pol = np.max(polarThickness)
    if (tmax_in > 1.2 and tmax_pol <= 1.2) or (tmax_in <= 1.2 and tmax_pol > 1.2):
        raise Exception(
            "Thicknesses of polars and input thickness need to be both in percent ([0-120]) or in fraction ([0-1.2])"
        )

    # sorting thickness
    Isort = np.argsort(polarThickness)
    polarThickness = polarThickness[Isort]
    polarList = polarList[Isort]

    polars = []
    for it, t in enumerate(thickness):
        ihigh = len(polarThickness) - 1
        for ip, tp in enumerate(polarThickness):
            if tp > t:
                ihigh = ip
                break
        ilow = 0
        for ip, tp in reversed(list(enumerate(polarThickness))):
            if tp < t:
                ilow = ip
                break

        if ihigh == ilow:
            polars.append(polarList[ihigh])
            logger.debug("[WARN] Using nearest polar for section {},   t={} , t_near={}".format(it, t, polarThickness[ihigh]))
        else:
            if (polarThickness[ilow] > t) or (polarThickness[ihigh] < t):
                raise Exception("Implementation Error")
            weight = (t - polarThickness[ilow]) / (polarThickness[ihigh] - polarThickness[ilow])
            # print(polarThickness[ilow],'<',t,'<',polarThickness[ihigh],'Weight',weight)
            pol = blend(polarList[ilow], polarList[ihigh], weight)
            polars.append(pol)
            # import matplotlib.pyplot as plt
            # fig=plt.figure()
            # plt.plot(polarList[ilow][: ,0],polarList[ilow][: ,2],'b',label='thick'+str(polarThickness[ilow]))
            # plt.plot(pol[:,0],pol[:,2],'k--',label='thick'+str(t))
            # plt.plot(polarList[ihigh][:,0],polarList[ihigh][:,2],'r',label='thick'+str(polarThickness[ihigh]))
            # plt.legend()
            # plt.show()
    return polars


def _alpha_window_in_bounds(alpha, window):
    """Ensures that the window of alpha values is within the bounds of alpha
    Example: alpha in [-30,30], window=[-20,20] => window=[-20,20]
    Example: alpha in [-10,10], window=[-20,20] => window=[-10,10]
    Example: alpha in [-30,30], window=[-40,10] => window=[-40,10]
    """
    IBef = np.where(alpha <= window[0])[0]
    if len(IBef) > 0:
        im = IBef[-1]
    else:
        im = 0
    IAft = np.where(alpha >= window[1])[0]
    if len(IAft) > 0:
        ip = IAft[0]
    else:
        ip = len(alpha) - 1
    window = [alpha[im], alpha[ip]]
    return window


def _find_alpha0(alpha, coeff, window, direction='up', value_if_constant = np.nan):
    """Finds the point where coeff(alpha)==0 using interpolation.
    The search is narrowed to a window that can be specified by the user. The default window is yet enough for cases that make physical sense.
    The angle alpha0 is found by looking at a zero up crossing in this window, and interpolation is used to find the exact location.
    """
    # Constant case or only one value
    if np.all(np.abs(coeff - coeff[0]) < 1e-8) or len(coeff) == 1:
        if coeff[0] == 0:
            return 0
        else:
            return value_if_constant
    # Ensuring window is within our alpha values
    window = _alpha_window_in_bounds(alpha, window)

    # Finding zero up-crossing within window
    iwindow = np.where((alpha >= window[0]) & (alpha <= window[1]))
    alpha = alpha[iwindow]
    coeff = coeff[iwindow]
    alpha_zc, i_zc, s_zc = _zero_crossings(x=alpha, y=coeff, direction=direction)

    if type(alpha_zc) == type(np.array([])) and alpha_zc.size == 1:
        alpha0 = np.scalar(alpha_zc[0])

    elif len(alpha_zc) == 1:
        alpha0 = np.scalar(alpha_zc)

    elif len(alpha_zc) > 1:
        logger.debug('WARN: Cannot find alpha0, {} zero crossings of Coeff in the range of alpha values: [{} {}] '.format(len(alpha_zc),window[0],window[1]))
        logger.debug('>>> Using second zero')
        alpha_zc=alpha_zc[1:]
        alpha0 = np.scalar(alpha_zc[0])
        #raise Exception('Cannot find alpha0, {} zero crossings of Coeff in the range of alpha values: [{} {}] '.format(len(alpha_zc),window[0],window[1]))
    elif len(alpha_zc) == 0:
        alpha0 = 0.
        logger.debug('Cannot find alpha0, no zero crossing of Coeff in the range of alpha values: [{} {}] '.format(window[0],window[1]))

    return alpha0


def _find_TSE_region(alpha, coeff, slope, alpha0, deviation):
    """Find the Trailing Edge Separation points, when the coefficient separates from its linear region
    These points are defined as the points where the difference is equal to +/- `deviation`
    Typically deviation is about 0.05 (absolute value)
    The linear region is defined as coeff_lin = slope (alpha-alpha0)

    returns:
       a_TSE: values of alpha at the TSE point (upper and lower)

    """
    # How off are we from the linear region
    DeltaLin = slope * (alpha - alpha0) - coeff

    # Upper and lower regions
    bUpp = alpha >= alpha0
    bLow = alpha <= alpha0

    # Finding the point where the delta is equal to `deviation`
    a_TSEUpp = np.interp(deviation, DeltaLin[bUpp], alpha[bUpp])
    a_TSELow = np.interp(-deviation, DeltaLin[bLow], alpha[bLow])
    return a_TSELow, a_TSEUpp


def _find_max_points(alpha, coeff, alpha0, method="inflections"):
    """Find upper and lower max points in `coeff` vector.
    if `method` is "inflection":
       These point are detected from slope changes of `coeff`, positive of negative inflections
       The upper stall point is the first point after alpha0 with a "hat" inflection
       The lower stall point is the first point below alpha0 with a "v" inflection
    """
    if method == "inflections":
        dC = np.diff(coeff)
        IHatInflections = np.where(np.logical_and.reduce((dC[1:] < 0, dC[0:-1] > 0, alpha[1:-1] > alpha0)))[0]
        IVeeInflections = np.where(np.logical_and.reduce((dC[1:] > 0, dC[0:-1] < 0, alpha[1:-1] < alpha0)))[0]
        if len(IHatInflections) <= 0:
            raise NoStallDetectedException("Not able to detect upper stall point of curve")
        if len(IVeeInflections) <= 0:
            raise NoStallDetectedException("Not able to detect lower stall point of curve")
        a_MaxUpp = alpha[IHatInflections[0] + 1]
        c_MaxUpp = coeff[IHatInflections[0] + 1]
        a_MaxLow = alpha[IVeeInflections[-1] + 1]
        c_MaxLow = coeff[IVeeInflections[-1] + 1]
    elif method == "minmax":
        iMax = np.argmax(coeff)
        iMin = np.argmin(coeff)
        a_MaxUpp = alpha[iMax]
        c_MaxUpp = coeff[iMax]
        a_MaxLow = alpha[iMin]
        c_MaxLow = coeff[iMin]
    else:
        raise NotImplementedError()
    return (a_MaxUpp, c_MaxUpp, a_MaxLow, c_MaxLow)




# --------------------------------------------------------------------------------}
# --- Low-level functions
# --------------------------------------------------------------------------------{
def fn_fullsep(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl):
    """ Function that is zero when f=0 from the Kirchhoff theory """
    cl_linear = cl_lin(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl)
    return cl_linear - 0.25* dclda*(alpha-alpha0)

def cl_lin(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl):
    """ Linear Cl """
    if alpha > alpha_sl_neg and alpha < alpha_sl_pos :
        cl = dclda*(alpha-alpha0)
    else:
        cl=np.interp(alpha, valpha, vCl)
    return cl

def cl_fullsep(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl, alpha_fs_l, alpha_fs_u):
    """ fully separated lift coefficient"""
    cl_linear = cl_lin(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl)
    if alpha > alpha_sl_neg and alpha < alpha_sl_pos :
        cl = cl_linear*0.5
    else:
        fp = f_point(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl, alpha_fs_l, alpha_fs_u)
        cl=(cl_linear- dclda*(alpha-alpha0)*fp)/(1-fp)
    return cl

def f_point(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl, alpha_fs_l, alpha_fs_u):
    """ separation function
    # TODO harmonize with cl_fully_separated maybe?
    """
    if dclda==0:
        return 0
    if alpha < alpha_fs_l or alpha > alpha_fs_u:
        return 0
    else:
        cl_linear = cl_lin(alpha, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, valpha, vCl)
        xx=cl_linear/(dclda*(alpha-alpha0) + np.sign(cl_linear)*1e-15)
        return (2*np.sqrt(xx)-1)**2


def polar_params(alpha, cl, cd, cm):
    """
    - alpha in radians
    """
    #  Treat zero-lift sections separately
    zero_offset=1e-15
    x1 = -7*np.pi/180
    x2 = 7*np.pi/180
    y1 = np.interp(x1, alpha, cl)
    y2 = np.interp(x2, alpha, cl)

    if (y1<zero_offset)and(y2<zero_offset):
       alpha0        = 0.
       Cd0          = np.interp(alpha0, alpha, cd)
       Cm0          = np.interp(alpha0, alpha, cm)
       dclda        = 0.
       alpha_fs_u   = np.pi
       alpha_fs_l   = -np.pi
       alpha_sl_neg = 0.
       alpha_sl_pos = 0.
    else:
        alpha0 = _find_alpha0(alpha, cl, [np.radians(-5), np.radians(20)])

        # Find positive angle of attack stall limit alpha_sl_pos
        alpha_sl_pos=20.*np.pi/180
        move_up=True
        maxclp=0.
        nobs=50
        while move_up :
            dalpha=(alpha_sl_pos-alpha0)/nobs
            y2=np.interp(alpha_sl_pos, alpha, cl)
            dclda=y2/(alpha_sl_pos-alpha0)
            if  dclda>maxclp:
                alpha_maxclp=alpha_sl_pos
                maxclp=dclda
            relerr=0.
            for k in np.arange(nobs):
                x1 = alpha0+(k+1)*dalpha
                y1 = np.interp(x1, alpha, cl)
                y2 = dclda*(x1-alpha0)
                relerr=relerr+(y1-y2)/y2
            relerr=relerr/nobs
            move_up= relerr>1e-2
            if move_up:
                alpha_sl_pos=alpha_sl_pos-dalpha
        alpha_sl_pos=max(alpha_maxclp, alpha_sl_pos)

        # Find negative angle of attack stall limit alpha_sl_neg
        alpha_sl_neg=-20*np.pi/180
        move_down=True
        maxclp=0.
        while move_down:
            dalpha=(alpha0-alpha_sl_neg)/nobs
            y1=np.interp(alpha_sl_neg, alpha, cl)
            dclda=y1/(alpha_sl_neg-alpha0)
            if  dclda>maxclp:
                alpha_maxclp=alpha_sl_neg
                maxclp=dclda
            relerr=0.
            for k in np.arange(nobs):
                x1=alpha_sl_neg+(k+1)*dalpha
                y1 = np.interp(x1, alpha, cl)
                y2=dclda*(x1-alpha0)
                relerr=relerr+(y1-y2)/y2
            relerr=relerr/nobs
            move_down=relerr>1e-2
            if move_down:
                alpha_sl_neg=alpha_sl_neg+dalpha
        alpha_sl_neg=min(alpha_maxclp, alpha_sl_neg)

        # Compute the final alpha and dclda (linear lift coefficient slope) values
        y1=np.interp(alpha_sl_neg, alpha, cl)
        y2=np.interp(alpha_sl_pos, alpha, cl)
        alpha0=(y1*alpha_sl_pos-y2*alpha_sl_neg)/(y1-y2)
        dclda =(y1-y2)/(alpha_sl_neg-alpha_sl_pos)

        # Find Cd0 and Cm0
        Cd0          = np.interp(alpha0, alpha, cd)
        Cm0          = np.interp(alpha0, alpha, cm)
        # Find upper surface fully stalled angle of attack alpha_fs_u (Upper limit of the Kirchhoff flat plate solution)
        y1=-1.
        y2=-1.
        delta = np.pi/180
        x2=alpha_sl_pos + delta
        while  y1*y2>0. and x2+delta<np.pi:
            x1=x2
            x2=x1+np.pi/180
            y1=fn_fullsep(x1, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl)
            y2=fn_fullsep(x2, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl)
        if y1*y2<0:
            alpha_fs_u=(0.-y2)/(y1-y2)*x1+(0.-y1)/(y2-y1)*x2
        else:
            alpha_fs_u=np.pi
        # Find lower surface fully stalled angle of attack alpha_fs_l (lower limit of the Kirchhoff flat plate solution)
        y1=-1.
        y2=-1.
        x2=alpha_sl_neg-delta
        while y1*y2>0. and x2-delta>-np.pi:
            x1=x2
            x2=x1-delta
            y1=fn_fullsep(x1, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl)
            y2=fn_fullsep(x2, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl)
        if y1*y2<0:
            alpha_fs_l=(0.-y2)/(y1-y2)*x1+(0.-y1)/(y2-y1)*x2
        else:
            alpha_fs_l=-np.pi

        # --- Compute values at all angle of attack
        Cl_fully_sep = np.zeros(alpha.shape)
        fs           = np.zeros(alpha.shape)
        Cl_linear    = np.zeros(alpha.shape)
        for i,al in enumerate(alpha):
            Cl_fully_sep[i] = cl_fullsep(al, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl, alpha_fs_l, alpha_fs_u)
            fs          [i] = f_point   (al, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl, alpha_fs_l, alpha_fs_u)
            Cl_linear   [i] = cl_lin    (al, dclda, alpha0, alpha_sl_neg, alpha_sl_pos, alpha, cl)

    p=dict()
    p['alpha0'] = alpha0
    p['Cd0'] = Cd0
    p['Cm0'] = Cm0
    p['dclda'] = dclda
    p['alpha_fs_l'] = alpha_fs_l
    p['alpha_fs_u'] = alpha_fs_u
    p['alpha_sl_neg'] = alpha_sl_neg
    p['alpha_sl_pos'] = alpha_sl_pos

    return p, Cl_linear, Cl_fully_sep, fs



def cl_linear_slope(alpha, cl, window=None, method="max", nInterp=721, inputInRadians=False, radians=False):
    """
    Find slope of linear region
    Outputs: a 2-tuplet of:
       slope (in inverse units of alpha, or in radians-1 if radians=True)
       alpha_0 in the same unit as alpha, or in radians if radians=True


    INPUTS:
      - alpha: angle of attack in radians
      - Cl   : lift coefficient
      - window: [alpha_min, alpha_max]: region when linear slope is sought
      - method: 'max', 'optim', 'leastsquare', 'leastsquare_constraint'

    OUTPUTS:
      - Cl_alpha, alpha0: lift slope (1/rad) and angle of attack (rad) of zero lift
    """
    # --- Return function
    def myret(sl, a0):
        # wrapper function to return degrees or radians # TODO this should be a function of self._radians
        if radians:
            if inputInRadians:
                return sl, a0
            else:
                return np.rad2deg(sl), np.deg2rad(a0) # NOTE: slope needs rad2deg, alpha needs deg2rad
        else:
            return sl, a0

    # finding alpha0 # TODO TODO TODO THIS IS NOT NECESSARY
    if inputInRadians:
        windowAlpha0 = [np.radians(-30), np.radians(30)]
    else:
        windowAlpha0 = [-30, 30]
    windowAlpha0 = _alpha_window_in_bounds(alpha, windowAlpha0)
    alpha0 = _find_alpha0(alpha, cl, windowAlpha0)

    # Constant case or only one value
    if np.all(cl == cl[0]) or len(cl) == 1:
        return myret(0, alpha0)

    if window is None:
        if np.nanmin(cl) > 0 or np.nanmax(cl) < 0:
            window = [alpha[0], alpha[-1]]
        else:
            # define a window around alpha0
            if inputInRadians:
                window = alpha0 + np.radians(np.array([-5, +20]))
            else:
                window = alpha0 +            np.array([-5, +20])

    # Ensuring window is within our alpha values
    window = _alpha_window_in_bounds(alpha, window)

    if method in ["max", "leastsquare"]:
        slope, off = _find_slope(alpha, cl, xi=alpha0, window=window, method=method)

    elif method == "leastsquare_constraint":
        slope, off = _find_slope(alpha, cl, x0=alpha0, window=window, method="leastsquare")

    elif method == "optim":
        # Selecting range of values within window
        idx = np.where((alpha >= window[0]) & (alpha <= window[1]) & ~np.isnan(cl))[0]
        cl, alpha = cl[idx], alpha[idx]
        # Selecting within the min and max of this window to improve accuracy
        imin = np.where(cl == np.min(cl))[0][-1]
        idx = np.arange(imin, np.argmax(cl) + 1)
        window = [alpha[imin], alpha[np.argmax(cl)]]
        cl, alpha = cl[idx], alpha[idx]
        # Performing minimization of slope
        slope, off = _find_slope(alpha, cl, x0=alpha0, window=None, method="optim")

    else:
        raise Exception("Method unknown for lift slope determination: {}".format(method))

    # --- Safety checks
    if len(cl) > 10:
        # Looking at slope around alpha 0 to see if we are too far off
        slope_FD, off_FD = _find_slope(alpha, cl, xi=alpha0, window=window, method="finitediff_1c")
        if slope_FD != 0.:
            if np.abs(slope - slope_FD) / slope_FD * 100 > 50:
                #raise Exception('Warning: More than 20% error between estimated slope ({:.4f}) and the slope around alpha0 ({:.4f}). The window for the slope search ([{} {}]) is likely wrong.'.format(slope,slope_FD,window[0],window[-1]))
                logger.debug('[WARN] More than 20% error between estimated slope ({:.4f}) and the slope around alpha0 ({:.4f}). The window for the slope search ([{} {}]) is likely wrong.'.format(slope,slope_FD,window[0],window[-1]))
    #         print('slope ',slope,' Alpha range: {:.3f} {:.3f} - nLin {}  nMin {}  nMax {}'.format(alpha[iStart],alpha[iEnd],len(alpha[iStart:iEnd+1]),nMin,len(alpha)))
    return myret(slope, off)

# --------------------------------------------------------------------------------}
# --- Generic curve handling functions
# --------------------------------------------------------------------------------{
def _slope_through_zero(x, y):
    """Least squares fit of y = slope x."""
    if np.iscomplexobj(x) or np.iscomplexobj(y):  # lstsq takes complex conjugates, which is wrong for the complex step method
        return np.sum(x * y) / np.sum(x * x)
    return np.linalg.lstsq(x.reshape((-1, 1)), y.reshape((-1, 1)), rcond=None)[0][0][0]


def _find_slope(x, y, xi=None, x0=None, window=None, method="max", opts=None, nInterp=721):
    """Find the slope of a curve at x=xi based on a given method.
    INPUTS:
    x: array of x values
    y: array of y values
    xi: point where the slope is to be computed
    x0: point where y(x0)=0
        if provided the constraint y(x0)=0 is added.
    window:
        If a `window` is provided the search is restrained to this region of x values.
        Typical windows for airfoils are: window=[alpha0,Clmax], or window=[-5,5]+alpha0
        If window is None,  the whole extent is used (window=[min(x),max(x)])

    The methods available are:
        'max'    : returns the maximum slope within the window. Needs `xi`
        'leastsquare': use leastsquare (or polyfit), to fit the curve within the window
        'finitediff_1c': first order centered finite difference. Needs `xi`
        'optim': find the slope by looking at all possible slope values, and try to find an optimal where the length of linear region is maximized.

    returns:
        (a,x0): such that the slope is a(x-x0)
                (x0=-b/a where y=ax+b)
    """
    if window is not None:
        x_=x
        y_=y
        if nInterp is not None:
            x_ = np.linspace(x[0], x[-1], max(nInterp,len(x))) # using 0.5deg resolution at least
            y_ = np.interp(x_, x, y)
        I = np.where(np.logical_and(x_>=window[0],x_<=window[1]))
        x = x_[I]
        y = y_[I]


    if len(y) <= 1:
        raise Exception('Cannot find slope, two points needed ({} after window selection)'.format(len(y)))


    if len(y)<4 and method=='optim':
        method='leastsquare'
        #print('[WARN] Not enought data to find slope with optim method, using leastsquare')


    if method == "max":
        if xi is not None and not np.isnan(xi):
            I = np.nonzero(x - xi)
            yi = np.interp(xi, x, y)
            a = max((y[I] - yi) / (x[I] - xi))
            if a != 0:
                x0 = xi - yi / a
            else:
                x0 = xi
        else:
            a=np.inf
            x0 = xi
            logger.debug("For now xi needs to be set to find a slope with the max method")

    elif method == "finitediff_1c":
        # First order centered finite difference
        if xi is not None and not np.isnan(xi):
            # First point strictly before xi
            im = np.where(x < xi)[0][-1]
            dx = x[im + 1] - x[im - 1]
            if np.abs(dx) > 1e-7:
                a = (y[im + 1] - y[im - 1]) / dx
                if a != 0.:
                    yi = np.interp(xi, x, y)
                    x0 = xi - yi / a
                else:
                    x0 = xi
            else:
                a = np.inf
                x0 = xi
            #print('a',a)
            #print('x0',x0)
            #print('yi',yi)
            dx=(x[im+1]-x[im])
            if np.abs(dx)>1e-7:
                a = ( y[im+1] - y[im] ) / dx
                if a != 0.:
                    yi = np.interp(xi,x,y)
                    x0 = xi - yi/a
                else:
                    x0 = xi
            else:
                a=np.inf
                x0 = xi
            #print('a',a)
            #print('x0',x0)
            #print('yi',yi)
        else:
            a=np.inf
            x0 = xi
            logger.debug("For now xi needs to be set to find a slope with the finite diff method")

    elif method == "leastsquare":
        if x0 is not None:
            a = _slope_through_zero(x - x0, y)
        else:
            p = np.polyfit(x, y, 1)
            a = p[0]
            x0 = -p[1] / a
    elif method == "optim":
        if opts is None:
            nMin = max(3, int(len(x) / 2))
        else:
            nMin = opts["nMin"]

        a, x0, iStart, iEnd = _find_linear_region(x, y, nMin, x0)

    else:
        raise NotImplementedError()
    return a, x0

def _find_linear_region(x, y, nMin, x0=None):
    """Find a linear region by computing all possible slopes for all possible extent.
    The objective function tries to minimize the error with the linear slope
    and maximize the length of the linear region.
    nMin is the mimum number of points to be present in the region
    If x0 is provided, the function a*(x-x0) is fitted

    returns:
        slope :
        offset:
        iStart: index of start of linear region
        iEnd  : index of end of linear region
    """
    if x0 is not None:
        x = x.reshape((-1, 1)) - x0
        y = y.reshape((-1, 1))
    n = len(x) - nMin + 1
    err = np.zeros((n, n)) * np.nan
    slp = np.zeros((n, n)) * np.nan
    off = np.zeros((n, n)) * np.nan
    spn = np.zeros((n, n)) * np.nan
    for iStart in range(n):
        for j in range(iStart, n):
            iEnd = j + nMin
            if x0 is not None:
                sl = _slope_through_zero(x[iStart:iEnd], y[iStart:iEnd])
                slp[iStart, j] = sl
                off[iStart, j] = x0
                y_lin = x[iStart:iEnd] * sl
            else:
                coefs = np.polyfit(x[iStart:iEnd], y[iStart:iEnd], 1)
                slp[iStart, j] = coefs[0]
                off[iStart, j] = -coefs[1] / coefs[0]
                y_lin = x[iStart:iEnd] * coefs[0] + coefs[1]
            err[iStart, j] = np.mean((y[iStart:iEnd] - y_lin) ** 2)
            spn[iStart, j] = iEnd - iStart
    spn = 1 / (spn - nMin + 1)
    err = (err) / (np.nanmax(err))
    obj = np.multiply(spn, err)
    obj = err
    (iStart, j) = np.unravel_index(np.nanargmin(obj), obj.shape)
    iEnd = j + nMin - 1  # note -1 since we return the index here
    return slp[iStart, j], off[iStart, j], iStart, iEnd


def _zero_crossings(y, x=None, direction=None):

    """
    Find zero-crossing points in a discrete vector, using linear interpolation.
    direction: 'up' or 'down', to select only up-crossings or down-crossings
    Returns:
        x values xzc such that y(yzc)==0
        indexes izc, such that the zero is between y[izc] (excluded) and y[izc+1] (included)
    if direction is not provided, also returns:
            sign, equal to 1 for up crossing
    """
    y = np.asarray(y)
    if x is None:
        x = np.arange(len(y))

    deltas = x[1:] - x[0:-1]
    if np.any( deltas == 0.0):
        I=np.where(deltas==0)[0]
        logger.debug("[WARN] Some x values are repeated at index {}. Removing them.".format(I))
        x=np.delete(x,I)
        y=np.delete(x,I)
    if np.any(deltas<0):
        raise Exception("x values need to be in ascending order")

    # Indices before zero-crossing
    iBef = np.where(y[1:] * y[0:-1] < 0.0)[0]

    # Find the zero crossing by linear interpolation
    xzc = x[iBef] - y[iBef] * (x[iBef + 1] - x[iBef]) / (y[iBef + 1] - y[iBef])

    # Selecting points that are exactly 0 and where neighbor change sign
    iZero = np.where(y == 0.0)[0]
    iZero = iZero[np.where((iZero > 0) & (iZero < x.size - 1))]
    iZero = iZero[np.where(y[iZero - 1] * y[iZero + 1] < 0.0)]

    # Concatenate
    xzc = np.concatenate((xzc, x[iZero]))
    iBef = np.concatenate((iBef, iZero))

    # Sort
    iSort = np.argsort(xzc)
    xzc, iBef = xzc[iSort], iBef[iSort]

    # Return up-crossing, down crossing or both
    sign = np.sign(y[iBef + 1] - y[iBef])
    if direction == "up":
        I = np.where(sign == 1)[0]
        return xzc[I], iBef[I], sign[I]
    elif direction == "down":
        I = np.where(sign == -1)[0]
        return xzc[I], iBef[I], sign[I]
    elif direction is not None:
        raise Exception("Direction should be either `up` or `down`")
    return xzc, iBef, sign


def _intersections(x1, y1, x2, y2, plot=False, minDist=1e-6, verbose=False):
    """
    INTERSECTIONS Intersections of curves.
    Computes the (x,y) locations where two curves intersect.  The curves
    can be broken with NaNs or have vertical segments.

    Written by: Sukhbinder, https://github.com/sukhbinder/intersection
    adapted by E.Branlard to allow for minimum distance between points
    License: MIT
    usage:
        x,y=intersection(x1,y1,x2,y2)

     Example:
     a, b = 1, 2
     phi = np.linspace(3, 10, 100)
     x1 = a*phi - b*np.sin(phi)
     y1 = a - b*np.cos(phi)

     x2=phi
     y2=np.sin(phi)+2
     x,y=intersections(x1,y1,x2,y2)

     plt.plot(x1,y1,c='r')
     plt.plot(x2,y2,c='g')
     plt.plot(x,y,'*k')
     plt.show()

    """

    def _rect_inter_inner(x1, x2):
        n1 = x1.shape[0] - 1
        n2 = x2.shape[0] - 1
        X1 = np.c_[x1[:-1], x1[1:]]
        X2 = np.c_[x2[:-1], x2[1:]]
        S1 = np.tile(X1.min(axis=1), (n2, 1)).T
        S2 = np.tile(X2.max(axis=1), (n1, 1))
        S3 = np.tile(X1.max(axis=1), (n2, 1)).T
        S4 = np.tile(X2.min(axis=1), (n1, 1))
        return S1, S2, S3, S4

    def _rectangle_intersection_(x1, y1, x2, y2):
        S1, S2, S3, S4 = _rect_inter_inner(x1, x2)
        S5, S6, S7, S8 = _rect_inter_inner(y1, y2)

        C1 = np.less_equal(S1, S2)
        C2 = np.greater_equal(S3, S4)
        C3 = np.less_equal(S5, S6)
        C4 = np.greater_equal(S7, S8)

        ii, jj = np.nonzero(C1 & C2 & C3 & C4)
        return ii, jj

    ii, jj = _rectangle_intersection_(x1, y1, x2, y2)
    n = len(ii)

    dxy1 = np.diff(np.c_[x1, y1], axis=0)
    dxy2 = np.diff(np.c_[x2, y2], axis=0)

    T = np.zeros((4, n))
    AA = np.zeros((4, 4, n))
    AA[0:2, 2, :] = -1
    AA[2:4, 3, :] = -1
    AA[0::2, 0, :] = dxy1[ii, :].T
    AA[1::2, 1, :] = dxy2[jj, :].T

    BB = np.zeros((4, n))
    BB[0, :] = -x1[ii].ravel()
    BB[1, :] = -x2[jj].ravel()
    BB[2, :] = -y1[ii].ravel()
    BB[3, :] = -y2[jj].ravel()

    for i in range(n):
        try:
            T[:, i] = np.linalg.solve(AA[:, :, i], BB[:, i])
        except:
            T[:, i] = np.NaN

    in_range = (T[0, :] >= 0) & (T[1, :] >= 0) & (T[0, :] <= 1) & (T[1, :] <= 1)

    xy0 = T[2:, in_range]
    xy0 = xy0.T

    x = xy0[:, 0]
    y = xy0[:, 1]

    # --- Remove "duplicates"
    if minDist is not None:
        pointKept=[(x[0],y[0])]
        pointSkipped=[]
        for p in zip(x[1:],y[1:]):
            distances = np.array([np.sqrt((p[0]-pk[0])**2 + (p[1]-pk[1])**2) for pk in pointKept])
            if all(distances>minDist):
                pointKept.append((p[0],p[1]))
            else:
                pointSkipped.append((p[0],p[1]))
        if verbose:
            if len(pointSkipped)>0:
                logger.debug('Polar:Intersection:Point Kept    :', pointKept)
                logger.debug('Polar:Intersection:Point Skipped:', pointSkipped)

        M = np.array(pointKept)
        x = M[:,0]
        y = M[:,1]
    if plot:
        import matplotlib.pyplot as plt
        plt.plot(x1,y1,'.',c='r')
        plt.plot(x2,y2,'',c='g')
        plt.plot(x,y,'*k')

    return x, y


def smooth_heaviside(x, k=1, rng=(-np.inf, np.inf), method="exp"):
    r"""
    Smooth approximation of Heaviside function where the step occurs between rng[0] and rng[1]:
       if rng[0]<rng[1]: then  f(<rng[0])=0, f(>=rng[1])=1
       if rng[0]>rng[1]: then  f(<rng[1])=1, f(>=rng[0])=0
    exp:
       rng=(-inf,inf):  H(x)=[1 + exp(-2kx)            ]^-1
       rng=(-1,1):      H(x)=[1 + exp(4kx/(x^2-1)      ]^-1
       rng=(0,1):       H(x)=[1 + exp(k(2x-1)/(x(x-1)) ]^-1
    INPUTS:
        x  : scalar or vector of real x values \in ]-infty; infty[
        k  : float >=1, the higher k the "steeper" the heaviside function
        rng: tuple of min and max value such that f(<=min)=0  and f(>=max)=1.
             Reversing the range makes the Heaviside function from 1 to 0 instead of 0 to 1
        method: smooth approximation used (e.g. exp or tan)
    NOTE: an epsilon is introduced in the denominator to avoid overflow of the exponentail
    """
    if k < 1:
        raise Exception("k needs to be >=1")
    eps = 1e-2
    mn, mx = rng
    x = np.asarray(x)
    H = np.zeros(x.shape)
    if mn < mx:
        H[x <= mn] = 0
        H[x >= mx] = 1
        b = np.logical_and(x > mn, x < mx)
    else:
        H[x <= mx] = 1
        H[x >= mn] = 0
        b = np.logical_and(x < mn, x > mx)
    x = x[b]
    if method == "exp":
        if np.abs(mn) == np.inf and np.abs(mx) == np.inf:
            # Infinite support
            x[k * x > 100] = 100.0 / k
            x[k * x < -100] = -100.0 / k
            if mn < mx:
                H[b] = 1 / (1 + np.exp(-k * x))
            else:
                H[b] = 1 / (1 + np.exp(k * x))
        elif np.abs(mn) != np.inf and np.abs(mx) != np.inf:
            n = 4.0
            # Compact support
            s = 2.0 / (mx - mn) * (x - (mn + mx) / 2.0)  # transform compact support into ]-1,1[
            x = -n * s / (s ** 2 - 1.0)  # then transform   ]-1,1[  into ]-inf,inf[
            x[k * x > 100] = 100.0 / k
            x[k * x < -100] = -100.0 / k
            H[b] = 1.0 / (1 + np.exp(-k * x))
        else:
            raise NotImplementedError("Heaviside with only one bound infinite")
    else:
        # TODO tan approx
        raise NotImplementedError()
    return H


if __name__ == "__main__":
    pass


# --------------------------------------------------------------------------------
# --- Several Reynolds numbers
# --------------------------------------------------------------------------------
class PolarSet(object):
    """Polars of one airfoil at different Reynolds numbers, sorted by Reynolds number."""

    def __init__(self, polars):
        self.polars = sorted(polars, key=lambda p: p.Re)
        if not self.polars:
            raise ValueError("at least one polar is needed")

    def __len__(self):
        return len(self.polars)

    def __iter__(self):
        return iter(self.polars)

    def __getitem__(self, i):
        return self.polars[i]

    @classmethod
    def from_aerodyn(cls, filename):
        """All tables of an AeroDyn 13 or AeroDyn 15 airfoil file."""
        tables = _aerodyn_tables(_lines(filename))
        if not tables:
            raise ValueError("{} is not an AeroDyn airfoil file".format(filename))
        return cls([Polar(Re=Re, radians=False, **_standard(columns, data)) for Re, columns, data in tables])

    def _each(self, method, *args, **kwargs):
        return type(self)([getattr(p, method)(*args, **kwargs) for p in self.polars])

    def correction3D(self, *args, **kwargs):
        """`Polar.correction3D` for every polar."""
        return self._each("correction3D", *args, **kwargs)

    def extrapolate(self, *args, **kwargs):
        """`Polar.extrapolate` for every polar."""
        return self._each("extrapolate", *args, **kwargs)

    def at(self, Re):
        """Polar at one Reynolds number: linear in between, the nearest one outside the range."""
        all_Re = [p.Re for p in self.polars]
        if len(all_Re) == 1 or Re <= all_Re[0]:
            return copy.deepcopy(self.polars[0])
        if Re >= all_Re[-1]:
            return copy.deepcopy(self.polars[-1])
        i = int(np.searchsorted(all_Re, Re))
        return self.polars[i - 1].blend(self.polars[i], (Re - all_Re[i - 1]) / (all_Re[i] - all_Re[i - 1]))

    def blend(self, other, weight):
        """Blend with another set at every Reynolds number of either one; weight 0 is this set."""
        all_Re = np.union1d([p.Re for p in self.polars], [p.Re for p in other.polars])
        polars = []
        for Re in all_Re:
            p = self.at(Re).blend(other.at(Re), weight)
            p.Re = Re
            polars.append(p)
        return type(self)(polars)

    def common_alpha(self, alpha=None):
        """The same angles of attack for every polar, by default all angles that occur."""
        if alpha is None:
            alpha = np.unique(np.concatenate([p.alpha for p in self.polars]))
        return type(self)([Polar(Re=p.Re, alpha=alpha, cl=p.cl_interp(alpha), cd=p.cd_interp(alpha), cm=p.cm_interp(alpha),
                                 radians=p._radians) for p in self.polars])

    def grid(self):
        """alpha, Re, cl, cd, cm with the coefficients as arrays of shape (alpha, Re)."""
        same = self.common_alpha().polars
        return (same[0].alpha, np.array([p.Re for p in same]), np.column_stack([p.cl for p in same]),
                np.column_stack([p.cd for p in same]), np.column_stack([p.cm for p in same]))

    def write_aerodyn(self, filename):
        """Write an AeroDyn 13 airfoil file."""
        names = ("Control setting", "Stall angle (deg)", "Angle of attack for zero Cn for linear Cn curve (deg)",
                 "Cn slope for zero lift for linear Cn curve (1/rad)",
                 "Cn at stall value for positive angle of attack for linear Cn curve",
                 "Cn at stall value for negative angle of attack for linear Cn curve",
                 "Angle of attack for minimum CD (deg)", "Minimum CD value")
        with open(filename, "w") as f:
            f.write("AeroDyn airfoil file. Compatible with AeroDyn v13.0.\nGenerated by CCBlade\n\n")
            f.write("{:<10d}\t{}\n".format(len(self), "Number of airfoil tables in this file"))
            for p in self.common_alpha()._each("to_degrees"):
                f.write("{:<10g}\t{}\n".format(p.Re / 1e6, "Reynolds number in millions."))
                for value, name in zip(p.unsteadyparam(), names):
                    f.write("{:<10f}\t{}\n".format(value, name))
                for row in zip(p.alpha, p.cl, p.cd, p.cm):
                    f.write("{:<10f}\t{:<10f}\t{:<10f}\t{:<10f}\n".format(*row))
                f.write("EOT\n")

    def plot(self):
        """Figures of cl, cd and cm over the angle of attack."""
        import matplotlib.pyplot as plt

        figures = []
        for name in ("cl", "cd", "cm"):
            fig, ax = plt.subplots()
            for p in self.polars:
                ax.plot(p.alpha, getattr(p, name), label="Re = {:g} million".format(p.Re / 1e6))
            ax.set_xlabel("angle of attack ({})".format("rad" if self.polars[0]._radians else "deg"))
            ax.set_ylabel(name)
            ax.legend()
            figures.append(fig)
        return figures


# --------------------------------------------------------------------------------
# --- Files
# --------------------------------------------------------------------------------
_COLUMNS = {"alpha": "alpha", "aoa": "alpha", "cl": "cl", "cd": "cd", "cm": "cm", "fs": "fs", "fst": "fs", "clfs": "cl_fs",
            "clinv": "cl_inv", "cllin": "cl_inv", "clpot": "cl_inv"}


def _lines(filename):
    with open(filename) as f:
        return [line.strip() for line in f]


def _floats(line):
    """Numbers in a line, or None if anything else is in it."""
    try:
        return [float(s) for s in line.replace(",", " ").split()] or None
    except ValueError:
        return None


def _standard(columns, data):
    """Columns by their standard names; columns with other names are left out."""
    out = {}
    for name, values in zip(columns, np.atleast_2d(data).T):
        key = name.strip().lower().split("(")[0].split("[")[0].strip().replace("_", "")
        if key in _COLUMNS:
            out.setdefault(_COLUMNS[key], values)
        else:
            logger.debug("Polar file: column {} is not used".format(name))
    if "alpha" not in out:
        raise ValueError("no angle of attack among the columns {}".format(list(columns)))
    return out


def _aerodyn_tables(lines):
    """[(Re, column names, data)] of AeroDyn 13 and 15 files; empty for other files."""
    words = [line.split() for line in lines]
    tables = []
    if any(len(w) > 1 and w[1].lower() == "numalf" for w in words):  # AeroDyn 15
        Re = np.nan
        for i, w in enumerate(words):
            if len(w) > 1 and not w[0].startswith("!") and w[1].lower() == "re":
                Re = float(w[0]) * 1e6
            if len(w) > 1 and w[1].lower() == "numalf":
                rows = [_floats(s) for s in lines[i + 1:] if s and not s.startswith("!")][:int(w[0])]
                if len(rows) < int(w[0]) or any(r is None for r in rows):
                    raise ValueError("incomplete AeroDyn table")
                data = np.array(rows)
                names = ["alpha", "cl", "cd", "cm"] + ["other"] * data.shape[1]
                tables.append((Re, names[:data.shape[1]], data))
    elif any("EOT" in w for w in words):  # AeroDyn 13
        at = 4
        for _ in range(int(words[3][0])):
            Re = float(words[at][0]) * 1e6
            at += 9
            end = next(i for i in range(at, len(words)) if "EOT" in words[i])
            tables.append((Re, ["alpha", "cl", "cd", "cm"], np.array([[float(s) for s in w[:4]] for w in words[at:end]])))
            at = end + 1
    return tables


def read_polar(filename):
    """Read a polar file.

    The format is found from the content:

    - AeroDyn 13 and 15 airfoil files (the first table; `PolarSet.from_aerodyn` reads all),
    - CCBlade.jl files: a title, Re, Mach, then alpha, cl, cd,
    - columns separated by blanks or commas, with or without a line of column names.
      Without names the order is alpha, cl, cd, cm.  Lines starting with #, ! or % are comments.

    Returns
    -------
    data : dict
        Re, Mach (nan if the file does not have them), alpha as it is in the file, cl, cd, and, if
        present, cm, fs, cl_fs and cl_inv.
    """
    lines = _lines(filename)
    out = {"Re": np.nan, "Mach": np.nan}
    tables = _aerodyn_tables(lines)
    if tables:
        out["Re"] = tables[0][0]
        out.update(_standard(*tables[0][1:]))
        return out

    head = [_floats(s) for s in lines[:4]]
    if len(head) == 4 and head[0] is None and all(h and len(h) == 1 for h in head[1:3]) and head[3] and len(head[3]) > 2:
        data = np.array([_floats(s)[:3] for s in lines[3:] if s])
        out.update(Re=head[1][0], Mach=head[2][0], **_standard(["alpha", "cl", "cd"], data))
        return out

    names, rows = None, []
    for line in lines:
        numbers = _floats(line) if line else None
        if numbers:
            rows.append(numbers)
        elif line and not rows:
            text = line.lstrip("#!% ")
            names = [s for s in (text.split(",") if "," in text else text.split())]
        elif line and line[0] not in "#!%":
            raise ValueError("{}: cannot read the line {!r}".format(filename, line))
    if not rows or len(set(map(len, rows))) != 1:
        raise ValueError("{} is not a polar file in a known format".format(filename))
    data = np.array(rows)
    if names is None or len(names) != data.shape[1]:
        names = ["alpha", "cl", "cd", "cm"][:data.shape[1]]
    elif "alpha" not in [_COLUMNS.get(s.strip().lower().split("(")[0].split("[")[0].strip()) for s in names]:
        names = ["alpha", "cl", "cd", "cm"][:data.shape[1]]
    out.update(_standard(names, data))
    return out


def write_ccblade_jl(filename, polar, Mach=0.0, info="CCBlade airfoil", radians=True):
    """Write one polar in the format of CCBlade.jl."""
    alpha = polar.alpha if polar._radians == radians else (np.radians if radians else np.degrees)(polar.alpha)
    with open(filename, "w") as f:
        f.write("{}\n{!r}\n{!r}\n".format(info, float(0.0 if polar.Re is None or np.isnan(polar.Re) else polar.Re), float(Mach)))
        for row in zip(alpha, polar.cl, polar.cd):
            f.write("\t".join(repr(float(v)) for v in row) + "\n")


# --------------------------------------------------------------------------------
# --- Extrapolation of CCBlade.jl
# --------------------------------------------------------------------------------
def viterna(alpha, cl, cd, chord_75, nalpha=50, cdmin=1e-4):
    """Extrapolate cl and cd to -180..180 deg with Viterna's method as in CCBlade.jl.

    Unlike `Polar.extrapolate` it starts from the points of highest and lowest lift instead of the ends of the data.

    Parameters
    ----------
    alpha : array_like (rad)
    cl, cd : array_like
    chord_75 : float
        chord over tip radius at 75% of the tip radius, for the largest drag coefficient
    nalpha : int
        number of points on each side
    cdmin : float
        lower limit for the drag coefficient

    Returns
    -------
    alpha (rad), cl, cd : ndarray
    """
    alpha, cl, cd = (np.asarray(x, dtype=float) for x in (alpha, cl, cd))
    cdmax = max(np.max(cd), 1.11 + 0.018 / chord_75)
    top = int(np.argmax(cl))
    if top == 0:
        raise ValueError("lift must rise over the angle of attack")
    low = int(np.argmin(cl[:top]))

    def side(a, i, end):
        """Curves through point i for the angles a up to end = pi or -pi; mirrored, with less lift, beyond 90 deg."""
        a0, sa, ca = alpha[i], np.sin(alpha[i]), np.cos(alpha[i])
        A = (cl[i] - cdmax * sa * ca) * sa / ca**2
        B = (cd[i] - cdmax * sa**2) / ca
        mirror = np.where(np.abs(a) >= np.pi / 2, -1.0, 1.0)
        s = np.where(a == end, 1.0, np.sin(a))
        lift = cdmax / 2 * np.sin(2 * a) + mirror * A * np.cos(a)**2 / s
        lift = np.where(mirror < 0, 0.7 * lift, lift)
        near = np.abs(a - end) <= a0 * np.sign(end)  # straight line to zero lift at 180 deg
        lift[near] = (a[near] - end) / a0 * cl[i] * 0.7
        lift[a == end] = 0.0
        return lift, cdmax * np.sin(a)**2 + mirror * B * np.cos(a)

    high = np.linspace(alpha[-1], np.pi, nalpha + 1)[1:]
    below = np.linspace(-np.pi, alpha[0], nalpha + 1)[:-1]
    clp, cdp = side(high, top, np.pi)
    cln, cdn = side(below, low, -np.pi)
    return (np.concatenate((below, alpha, high)), np.concatenate((cln, cl, clp)),
            np.maximum(np.concatenate((cdn, cd, cdp)), cdmin))


# --------------------------------------------------------------------------------
# --- OpenFAST and XFOIL
# --------------------------------------------------------------------------------
def unsteady_coefficients(alpha, cl, cd, cm):
    """Unsteady airfoil coefficients of AeroDyn 15 from static curves over alpha (deg).

    Returns a dictionary with the names of the AeroDyn 15 airfoil file.  `Polar.unsteadyParams`
    finds the same main values by a different method.
    """
    unsteady = {}

    alpha_rad = np.deg2rad(alpha)
    cn = cl * np.cos(alpha_rad) + cd * np.sin(alpha_rad)

    # alpha0, Cd0, Cm0
    aoa_l = [-30.0]
    aoa_h = [30.0]
    idx_low = np.argmin(np.abs(alpha - aoa_l))
    idx_high = np.argmin(np.abs(alpha - aoa_h))

    if max(np.abs(np.gradient(cl))) > 0.0:
        unsteady["alpha0"] = np.interp(0.0, cl[idx_low:idx_high], alpha[idx_low:idx_high])
        unsteady["Cd0"] = np.interp(0.0, cl[idx_low:idx_high], cd[idx_low:idx_high])
        unsteady["Cm0"] = np.interp(0.0, cl[idx_low:idx_high], cm[idx_low:idx_high])
    else:
        unsteady["alpha0"] = 0.0
        unsteady["Cd0"] = cd[np.argmin(np.abs(alpha - 0.0))]
        unsteady["Cm0"] = 0.0

    unsteady["eta_e"] = 1
    unsteady["T_f0"] = "Default"
    unsteady["T_V0"] = "Default"
    unsteady["T_p"] = "Default"
    unsteady["T_VL"] = "Default"
    unsteady["b1"] = "Default"
    unsteady["b2"] = "Default"
    unsteady["b5"] = "Default"
    unsteady["A1"] = "Default"
    unsteady["A2"] = "Default"
    unsteady["A5"] = "Default"
    unsteady["S1"] = 0
    unsteady["S2"] = 0
    unsteady["S3"] = 0
    unsteady["S4"] = 0

    def find_breakpoint(x, y, idx_low, idx_high, multi=1.0):
        lin_fit = np.interp(x[idx_low:idx_high], [x[idx_low], x[idx_high]], [y[idx_low], y[idx_high]])
        idx_break = 0
        lin_diff = 0
        for i, (fit, yi) in enumerate(zip(lin_fit, y[idx_low:idx_high])):
            if multi == 0:
                diff_i = np.abs(yi - fit)
            else:
                diff_i = multi * (yi - fit)
            if diff_i > lin_diff:
                lin_diff = diff_i
                idx_break = i
        idx_break += idx_low
        return idx_break

    # Cn1
    idx_alpha0 = np.argmin(np.abs(alpha - unsteady["alpha0"]))

    if max(np.abs(np.gradient(cm))) > 1.0e-10:
        aoa_h = alpha[idx_alpha0] + 35.0
        idx_high = np.argmin(np.abs(alpha - aoa_h))

        cm_temp = cm[idx_low:idx_high]
        idx_cm_min = [
            i
            for i, local_min in enumerate(
                np.r_[True, cm_temp[1:] < cm_temp[:-1]] & np.r_[cm_temp[:-1] < cm_temp[1:], True]
            )
            if local_min
        ] + idx_low
        idx_high = idx_cm_min[-1]

        idx_Cn1 = find_breakpoint(alpha, cm, idx_alpha0, idx_high)
        unsteady["Cn1"] = cn[idx_Cn1]
    else:
        idx_Cn1 = np.argmin(np.abs(alpha - 0.0))
        unsteady["Cn1"] = 0.0

    # Cn2
    if max(np.abs(np.gradient(cm))) > 1.0e-10:
        aoa_l = np.mean([alpha[idx_alpha0], alpha[idx_Cn1]]) - 30.0
        idx_low = np.argmin(np.abs(alpha - aoa_l))

        cm_temp = cm[idx_low:idx_high]
        idx_cm_min = [
            i
            for i, local_min in enumerate(
                np.r_[True, cm_temp[1:] < cm_temp[:-1]] & np.r_[cm_temp[:-1] < cm_temp[1:], True]
            )
            if local_min
        ] + idx_low
        idx_high = idx_cm_min[-1]

        idx_Cn2 = find_breakpoint(alpha, cm, idx_low, idx_alpha0, multi=0.0)
        unsteady["Cn2"] = cn[idx_Cn2]
    else:
        idx_Cn2 = np.argmin(np.abs(alpha - 0.0))
        unsteady["Cn2"] = 0.0

    # C_nalpha
    if max(np.abs(np.gradient(cm))) > 1.0e-10:
        if idx_alpha0 < idx_Cn1:
            unsteady["C_nalpha"] = max(np.gradient(cn[idx_alpha0:idx_Cn1], alpha_rad[idx_alpha0:idx_Cn1]))
        else:
            unsteady['C_nalpha'] = np.gradient(cn, alpha_rad)[idx_alpha0]

    else:
        unsteady["C_nalpha"] = 0.0

    # alpha1, alpha2
    # finding the break point in drag as a proxy for Trailing Edge separation, f=0.7
    # 3d stall corrections cause erroneous f calculations
    if max(np.abs(np.gradient(cm))) > 1.0e-10:
        aoa_l = [0.0]
        idx_low = np.argmin(np.abs(alpha - aoa_l))
        idx_alpha1 = find_breakpoint(alpha, cd, idx_low, idx_Cn1, multi=-1.0)
        unsteady["alpha1"] = alpha[idx_alpha1]
    else:
        idx_alpha1 = np.argmin(np.abs(alpha - 0.0))
        unsteady["alpha1"] = 0.0
    unsteady["alpha2"] = -1.0 * unsteady["alpha1"]

    unsteady["St_sh"] = "Default"
    unsteady["k0"] = 0
    unsteady["k1"] = 0
    unsteady["k2"] = 0
    unsteady["k3"] = 0
    unsteady["k1_hat"] = 0
    unsteady["x_cp_bar"] = "Default"
    unsteady["UACutout"] = "Default"
    unsteady["filtCutOff"] = "Default"

    unsteady["Alpha"] = alpha
    unsteady["Cl"] = cl
    unsteady["Cd"] = cd
    unsteady["Cm"] = cm
    return unsteady


def xfoil_flap(x, y, xfoil_path, delta_flap=12.0, xc_hinge=0.8, yt_hinge=0.5, num_nodes=250, name="airfoil"):
    """Coordinates of an airfoil with a deflected flap, made by XFOIL.

    Parameters
    ----------
    x, y : array_like
        airfoil coordinates in XFOIL order
    xfoil_path : str
        XFOIL program
    delta_flap : float (deg)
        flap deflection, positive down
    xc_hinge, yt_hinge : float
        hinge position as fractions of chord and of local thickness
    num_nodes : int
        number of points of the new airfoil

    Returns
    -------
    x, y : ndarray
    """
    script = "\n".join([
        "PLOP", "G", "", "LOAD", "in.dat", name, "GDES", "FLAP", str(xc_hinge), "999", str(yt_hinge), str(delta_flap),
        "NAME", "{}_{}".format(name, delta_flap), "EXEC", "", "PPAR", "N", str(int(num_nodes)), "T", "0.5", "", "",
        "PSAV", "out.dat", "", "QUIT", ""])
    with tempfile.TemporaryDirectory() as folder:
        np.savetxt(os.path.join(folder, "in.dat"), np.column_stack((x, y)), fmt="%f")
        subprocess.run([os.path.abspath(xfoil_path) if os.path.exists(xfoil_path) else xfoil_path], input=script, text=True,
                       cwd=folder, stdout=subprocess.DEVNULL, check=False)
        result = os.path.join(folder, "out.dat")
        if not os.path.exists(result):
            raise RuntimeError("XFOIL did not write the airfoil with the flap")
        new = np.loadtxt(result)
    return new[:, 0], new[:, 1]
