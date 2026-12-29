"""Airfoil and rotor classes with the interface of CCBlade 1, as used by WISDEM, WEIS and ROSCO.

The analysis is done by CCBlade 2, see `Airfoil` and `Rotor` in airfoil.py and rotor.py, which have more options.  All
real numbers may be complex, with tiny imaginary parts, to get derivatives with the complex step method.
"""

import multiprocessing as mp
import os

import numpy as np

from wisdem.ccblade.airfoil import Airfoil, _array
from wisdem.ccblade.Polar import unsteady_coefficients
from wisdem.ccblade.rotor import Rotor


class CCAirfoil(object):
    """Lift, drag and moment coefficients as smooth functions of the angle of attack and the Reynolds number."""

    def __init__(self, alpha, Re, cl, cd, cm=[], x=[], y=[], AFName="DEFAULTAF", fit="smooth"):
        """Setup CCAirfoil from raw airfoil data on a grid.

        Parameters
        ----------
        alpha : array_like (deg)
            angles of attack where airfoil data are defined
            (should be defined from -180 to +180 degrees)
        Re : array_like
            Reynolds numbers where airfoil data are defined
            (can be empty or of length one if not Reynolds number dependent)
        cl : array_like
            lift coefficient 2-D array with shape (alpha.size, Re.size)
            cl[i, j] is the lift coefficient at alpha[i] and Re[j]
        cd : array_like
            drag coefficient 2-D array with shape (alpha.size, Re.size)
            cd[i, j] is the drag coefficient at alpha[i] and Re[j]
        cm : array_like
            moment coefficient, same as cl
        x, y, AFName : array_like, array_like, str
            coordinates and name, only used by af_flap_coords
        fit : str
            "smooth" is a spline with a small amount of smoothing, "local" goes through all points and has derivatives
            with respect to the tables; see `Airfoil`
        """
        alpha = np.real(np.ravel(alpha))
        if len(alpha) < 2:
            raise ValueError(f"Need at least 2 angles of attack, but found {alpha}")
        Re = np.real(np.ravel(Re))
        self.alpha = np.deg2rad(alpha)
        self.x = x
        self.y = y
        self.AFName = AFName
        self.one_Re = len(Re) < 2
        # Files without a moment column are read as nan
        self.use_cm = len(cm) > 0 and not np.all(np.isnan(_array(cm)))
        shape = (len(alpha), 1 if self.one_Re else len(Re))
        table = lambda c: np.asarray(c).reshape(len(alpha), -1)[:, : shape[1]]
        self.airfoil = Airfoil(
            alpha, table(cl), table(cd), table(cm) if self.use_cm else None, Re=None if self.one_Re else Re, fit=fit
        )

    def max_eff(self, Re):
        """Largest cl / cd between -20 and 40 deg, and its angle of attack (rad), cl and cd.  Cylinders are at 0 deg."""
        return self.airfoil.max_efficiency(np.real(Re))

    def awayfromstall(self, Re, margin):
        """cl / cd, angle of attack (rad), cl and cd at a margin (deg) from maximum lift.  Cylinders are at 0 deg."""
        return self.airfoil.away_from_stall(margin, np.real(Re))

    def evaluate(self, alpha, Re, return_cm=False):
        """Get lift/drag coefficient at the specified angle of attack and Reynolds number.

        Parameters
        ----------
        alpha : float (rad)
            angle of attack
        Re : float
            Reynolds number

        Returns
        -------
        cl, cd : float
            lift and drag coefficient, and the moment coefficient with return_cm
        """
        out = self.airfoil.evaluate(alpha, Re)
        out = [c.item() if np.size(c) == 1 else c for c in out]
        return tuple(out) if self.use_cm and return_cm else tuple(out[:2])

    def derivatives(self, alpha, Re):
        """Derivatives of cl and cd with respect to the angle of attack (rad) and the Reynolds number."""
        _, d = self.airfoil.evaluate(alpha, Re, derivatives=True)
        return d[0, 0], d[0, 1], d[1, 0], d[1, 1]

    def eval_unsteady(self, alpha, cl, cd, cm):
        """Unsteady coefficients from polars for the AeroDyn module of OpenFAST, stored in self.unsteady."""
        self.unsteady = unsteady_coefficients(*(np.real(x) for x in (alpha, cl, cd, cm)))

    def af_flap_coords(
        self, xfoil_path, delta_flap=12.0, xc_hinge=0.8, yt_hinge=0.5, numNodes=250, multi_run=False, MPI_run=False
    ):
        # This function is used to create and run xfoil to get airfoil coordinates for a given flap deflection
        # Set Needed parameter values
        AFName = self.AFName
        df = str(delta_flap)  # Flap deflection angle in deg
        numNodes = str(numNodes)  # number of panels to use (will be number of points in profile)
        dist_param = "0.5"  # TE/LE panel density ratio
        # Set filenames
        if multi_run or MPI_run:
            pid = mp.current_process().pid
            # Temporary file name for coordinates...will be deleted at the end
            CoordsFlnmAF = "profilecoords_p{}.dat".format(pid)
            saveFlnmAF = "{}_{}_Airfoil_p{}.txt".format(AFName, df, pid)
            saveFlnmPolar = "Polar_p{}.txt".format(pid)
            xfoilFlnm = "xfoil_input_p{}.txt".format(pid)
            NUL_fname = "NUL_{}".format(pid)
        else:
            CoordsFlnmAF = "profilecoords.dat"  # Temporary file name for coordinates...will be deleted at the end
            saveFlnmPolar = "Polar.txt"
            saveFlnmAF = "{}_{}_Airfoil.txt".format(AFName, df)
            xfoilFlnm = "xfoil_input.txt"  # Xfoil run script that will be deleted after it is no longer needed
            NUL_fname = "NUL"

        # Cleaning up old files to prevent replacement issues
        if os.path.exists(saveFlnmAF):
            os.remove(saveFlnmAF)
        if os.path.exists(CoordsFlnmAF):
            os.remove(CoordsFlnmAF)
        if os.path.exists(xfoilFlnm):
            os.remove(xfoilFlnm)
        if os.path.exists(NUL_fname):
            os.remove(NUL_fname)

        # Saving origional profile data temporatily to a txt file so xfoil can load it in
        dat = np.array([self.x, self.y])
        np.savetxt(CoordsFlnmAF, dat.T, fmt=["%f", "%f"])

        # %% Writes the Xfoil run script to read in coordinates, create flap, re-pannel, and save coordinates to a .txt file
        # Create the airfoil with flap
        fid = open(xfoilFlnm, "w")
        fid.write("PLOP \n G \n\n")  # turn off graphics
        fid.write("LOAD \n")
        fid.write(CoordsFlnmAF + "\n")  # name of file where coordinates are stored
        fid.write(AFName + "\n")  # name given to airfoil geometry (internal to xfoil)
        fid.write("GDES \n")  # enter geometric change options
        fid.write("FLAP \n")  # add in flap
        fid.write(str(xc_hinge) + "\n")  # specify x/c location of flap hinge
        fid.write("999\n")  # to specify y/t instead of actual distance
        fid.write(str(yt_hinge) + "\n")  # specify y/t value for flap hinge point
        fid.write(df + "\n")  # set flap deflection in deg
        fid.write("NAME \n")
        fid.write(AFName + "_" + df + "\n")  # name new airfoil
        fid.write("EXEC \n \n")  # move airfoil from buffer into current airfoil

        # Re-panel with specified number of panes and LE/TE panel density ratio (to possibly smooth out points)
        fid.write("PPAR\n")
        fid.write("N \n")
        fid.write(numNodes + "\n")
        fid.write("T \n")
        fid.write(dist_param + "\n")
        fid.write("\n\n")

        # Save airfoil coordinates with designation flap deflection
        fid.write("PSAV \n")
        fid.write(saveFlnmAF + " \n \n")  # the extra \n may not be needed

        # Quit xfoil and close xfoil script file
        fid.write("QUIT \n")
        fid.close()

        # Run the XFoil calling command
        os.system(xfoil_path + " < " + xfoilFlnm + " > " + NUL_fname)  # <<< runs XFoil !

        # Load in saved airfoil coordinates (with flap) from xfoil and save to instance variables
        flap_coords = np.loadtxt(saveFlnmAF)
        self.af_flap_xcoords = flap_coords[:, 0]
        self.af_flap_ycoords = flap_coords[:, 1]
        self.ctrl = delta_flap  # bem: the way that this function is called in rotor_geometry_yaml, this instance is not going to be used when calculating polars

        # Delete uneeded txt files script file
        if os.path.exists(CoordsFlnmAF):
            os.remove(CoordsFlnmAF)
        if os.path.exists(xfoilFlnm):
            os.remove(xfoilFlnm)
        if os.path.exists(saveFlnmAF):
            os.remove(saveFlnmAF)
        if os.path.exists(NUL_fname):
            os.remove(NUL_fname)


# names of the inputs of CCBlade 1 and 2
_SCALARS = {
    "precone": "precone",
    "tilt": "tilt",
    "hubHt": "hub_height",
    "Rhub": "Rhub",
    "Rtip": "Rtip",
    "precurveTip": "precurve_tip",
    "presweepTip": "presweep_tip",
    "yaw": "yaw",
    "shear": "shear",
}
_VECTORS = ("r", "chord", "theta", "precurve", "presweep")
_CASES = {"Uinf": "U", "Omega": "Omega", "pitch": "pitch"}


def _of_rotor(name, scale=1.0):
    """Attribute of CCBlade that is one of its Rotor, for tools that change the operation between evaluations."""

    def get(self):
        value = getattr(self.rotor, name)
        return value if scale == 1.0 else value * scale

    def put(self, value):
        setattr(self.rotor, name, value if scale == 1.0 else value / scale)

    return property(get, put)


class CCBlade(object):
    # Angles are in rad here and in degrees in the constructor, as in CCBlade 1
    precone, tilt, yaw = (_of_rotor(k, np.pi / 180) for k in ("precone", "tilt", "yaw"))
    shearExp, hubHt, nSector = _of_rotor("shear"), _of_rotor("hub_height"), _of_rotor("n_sector")
    B, rho, mu, Rhub, Rtip = (_of_rotor(k) for k in ("B", "rho", "mu", "Rhub", "Rtip"))
    precurve, precurveTip = _of_rotor("precurve"), _of_rotor("precurve_tip")
    presweep, presweepTip = _of_rotor("presweep"), _of_rotor("presweep_tip")

    def __init__(
        self,
        r,
        chord,
        theta,
        af,
        Rhub,
        Rtip,
        B=3,
        rho=1.225,
        mu=1.81206e-5,
        precone=0.0,
        tilt=0.0,
        yaw=0.0,
        shearExp=0.2,
        hubHt=80.0,
        nSector=8,
        precurve=None,
        precurveTip=0.0,
        presweep=None,
        presweepTip=0.0,
        tiploss=True,
        hubloss=True,
        wakerotation=True,
        usecd=True,
        iterRe=1,
        derivatives=False,
    ):
        """Constructor for aerodynamic rotor analysis

        Parameters
        ----------
        r : array_like (m)
            locations defining the blade along z-axis of :ref:`blade coordinate system <azimuth_blade_coord>`
            (values should be increasing).
        chord : array_like (m)
            corresponding chord length at each section
        theta : array_like (deg)
            corresponding :ref:`twist angle <blade_airfoil_coord>` at each section---
            positive twist decreases angle of attack.
        Rhub : float (m)
            location of hub
        Rtip : float (m)
            distance between rotor center and blade tip along z axis of blade root c.s.
        B : int, optional
            number of blades
        rho : float, optional (kg/m^3)
            freestream fluid density
        mu : float, optional (kg/m/s)
            dynamic viscosity of fluid
        precone : float, optional (deg)
            :ref:`hub precone angle <azimuth_blade_coord>`
        tilt : float, optional (deg)
            nacelle :ref:`tilt angle <yaw_hub_coord>`
        yaw : float, optional (deg)
            nacelle :ref:`yaw angle<wind_yaw_coord>`
        shearExp : float, optional
            shear exponent for a power-law wind profile across hub
        hubHt : float, optional
            hub height used for power-law wind profile.
            U = Uref*(z/hubHt)**shearExp
        nSector : int, optional
            number of azimuthal sectors to descretize aerodynamic calculation.  automatically set to
            ``1`` if tilt, yaw, and shearExp are all 0.0.  Otherwise set to a minimum of 4.
        precurve : array_like, optional (m)
            location of blade pitch axis in x-direction of :ref:`blade coordinate system <azimuth_blade_coord>`
        precurveTip : float, optional (m)
            location of blade pitch axis in x-direction at the tip (analogous to Rtip)
        presweep : array_like, optional (m)
            location of blade pitch axis in y-direction of :ref:`blade coordinate system <azimuth_blade_coord>`
        presweepTip : float, optional (m)
            location of blade pitch axis in y-direction at the tip (analogous to Rtip)
        tiploss : boolean, optional
            if True, include Prandtl tip loss model
        hubloss : boolean, optional
            if True, include Prandtl hub loss model
        wakerotation : boolean, optional
            if True, include effect of wake rotation (i.e., tangential induction factor is nonzero)
        usecd : boolean, optional
            If True, use drag coefficient in computing induction factors
            (always used in evaluating distributed loads from the induction factors).
            Note that the default implementation may fail at certain points if drag is not included
            (see Section 4.2 in :cite:`Ning2013A-simple-soluti`).  This can be worked around, but has
            not been implemented.
        iterRe : int, optional
            The number of iterations to use to converge Reynolds number.  Generally iterRe=1 is sufficient,
            but for high accuracy in Reynolds number effects, iterRe=2 iterations can be used.  More than that
            should not be necessary.  Gradients have only been implemented for the case iterRe=1.
        derivatives : boolean, optional
            if True, derivatives along with function values will be returned for the various methods
        """
        n = len(r)
        # check if no precurve / presweep
        if precurve is None:
            precurve, precurveTip = np.zeros(n), 0.0
        if presweep is None:
            presweep, presweepTip = np.zeros(n), 0.0
        self.derivatives = derivatives
        self.rotor = Rotor(
            r,
            chord,
            theta,
            [a.airfoil for a in af],
            Rhub,
            Rtip,
            B,
            precurve=precurve,
            precurve_tip=precurveTip,
            presweep=presweep,
            presweep_tip=presweepTip,
            precone=precone,
            tilt=tilt,
            yaw=yaw,
            hub_height=hubHt,
            shear=shearExp,
            n_sector=nSector,
            rho=rho,
            mu=mu,
            tip_loss=tiploss,
            hub_loss=hubloss,
            swirl=wakerotation,
            drag=usecd,
            re_iterations=iterRe,
        )
        self.af = af
        # rotor radius is defined as Rtip * cos(cone). This definition is the
        # most common across commercial aeroelastic solvers. Rtip = D_hub/2 + (blade length along z)
        self.rotorR = self.rotor.R

    @property
    def r(self):
        """Positions of the sections, moved away from the ends of the blade."""
        return self.rotor._positions()[0]

    @property
    def chord(self):
        return self.rotor.chord

    @property
    def theta(self):
        """Twist (rad)"""
        return self.rotor.theta * (np.pi / 180)

    @theta.setter
    def theta(self, value):
        self.rotor.theta = np.array(value) * (180 / np.pi)

    def distributedAeroLoads(self, Uinf, Omega, pitch, azimuth):
        """Compute distributed aerodynamic loads along blade.

        Parameters
        ----------
        Uinf : float or array_like (m/s)
            hub height wind speed (float).  If desired, an array can be input which specifies
            the velocity at each radial location along the blade (useful for analyzing loads
            behind tower shadow for example).  In either case shear corrections will be applied.
        Omega : float (RPM)
            rotor rotation speed
        pitch : float (deg)
            blade pitch in same direction as :ref:`twist <blade_airfoil_coord>`
            (positive decreases angle of attack)
        azimuth : float (deg)
            the :ref:`azimuth angle <hub_azimuth_coord>` where aerodynamic loads should be computed at

        Returns
        -------
        loads : dict
            Dictionary of distributed aerodynamic loads (and other useful quantities). Keys include:

            - 'Np' : force per unit length normal to the section on downwind side (N/m)
            - 'Tp' : force per unit length tangential to the section in the direction of rotation (N/m)
            - 'a' : axial induction factor
            - 'ap' : tangential induction factor
            - 'alpha' : airfoil angle of attack (degrees)
            - 'Cl' : lift coefficient
            - 'Cd' : drag coefficient
            - 'Cn' : normal force coefficient
            - 'Ct' : tangential force coefficient
            - 'W' : airfoil relative velocity (m/s)
            - 'Re' : chord Reynolds number

        derivs : dict
            Dictionary of derivatives of distributed aerodynamic loads with respect to inputs. Keys include:

            - dNp : dictionary containing arrays (present if ``self.derivatives = True``)
                derivatives of normal loads.  Each item in the dictionary a 2D Jacobian.
                The array sizes and keys are (where n = number of stations along blade):
                n x n (diagonal): 'dr', 'dchord', 'dtheta', 'dpresweep'
                n x n (tridiagonal): 'dprecurve'
                n x 1: 'dRhub', 'dRtip', 'dprecone', 'dtilt', 'dhubHt', 'dyaw', 'dshear', 'dazimuth', 'dUinf', 'dOmega', 'dpitch'
                for example dNp_dr = dNp['dr']  (where dNp_dr is an n x n array)
                and dNp_dr[i, j] = dNp_i / dr_j
            - dTp : dictionary (present if ``self.derivatives = True``)
                derivatives of tangential loads.  Same keys as dNp.
        """

        one = lambda x: np.asarray(x).ravel()[0]
        U = np.reshape(Uinf, (1, -1)) if np.size(Uinf) > 1 else one(Uinf)
        res = self.rotor.loads(U, one(Omega), one(pitch), one(azimuth), derivatives=self.derivatives)
        get = lambda x: x[0] if np.size(Uinf) > 1 else x
        names = dict(Np="Np", Tp="Tp", a="a", ap="ap", alpha="alpha", Cl="cl", Cd="cd", Cn="cn", Ct="ct", W="W", Re="Re")
        loads = {k: get(res[v]) for k, v in names.items()}
        derivs = {}
        if self.derivatives:
            for k in ("Np", "Tp"):
                derivs["d" + k] = d = {"d" + x: get(res.d[k, x]) for x in _VECTORS}
                for old, new in {**_SCALARS, **_CASES, "azimuth": "azimuth"}.items():
                    d["d" + old] = get(res.d[k, new]).reshape(len(loads["Np"]), -1)
        return loads, derivs

    def evaluate(self, Uinf, Omega, pitch, coefficients=False):
        """Run the aerodynamic analysis at the specified conditions.

        Parameters
        ----------
        Uinf : array_like (m/s)
            hub height wind speed
        Omega : array_like (RPM)
            rotor rotation speed
        pitch : array_like (deg)
            blade pitch setting
        coefficients : bool, optional
            if True, results are returned in nondimensional form

        Returns
        -------
        outputs : dict
            Dictionary of integrated rotor quantities with the following keys:

            - 'P' (W) or 'CP' : Rotor power or coefficient of
            - 'T' (N) or 'CT' : Rotor thrust or coefficient of
            - 'Y' (N) or 'CY' : Rotor side force or coefficient of
            - 'Z' (N) or 'CZ' : Rotor vertical force or coefficient of
            - 'Q' (N*m) or 'CQ' : Rotor torque or coefficient of
            - 'Mb' (N*m) or 'CMb' : Blade root flap moment or coefficient of
            - 'My' (N*m) or 'CMy' : Rotor y-axis moment or coefficient of
            - 'Mz' (N*m) or 'CMz' : Rotor z-axis moment or coefficient of
        derivs: dict
            Dictionary of partial derivatives of rotor quantities with the following keys:

            - dP or dCP : dictionary of arrays (present only if derivatives==True)
                derivatives of power or power coefficient.  Each item in dictionary is a Jacobian.
                The array sizes and keys are below
                npts is the number of conditions (len(Uinf)),
                n = number of stations along blade (len(r))
                npts x 1: 'dprecone', 'dtilt', 'dhubHt', 'dRhub', 'dRtip', 'dprecurveTip', 'dpresweepTip', 'dyaw', 'dshear'
                npts x npts: 'dUinf', 'dOmega', 'dpitch'
                npts x n: 'dr', 'dchord', 'dtheta', 'dprecurve', 'dpresweep'
                for example dP_dr = dP['dr']  (where dP_dr is an npts x n array)
                and dP_dr[i, j] = dP_i / dr_j
            - dT or dCT : dictionary of arrays (present only if derivatives==True)
                derivative of thrust or thrust coefficient.  Same format as dP and dCP
            - dY or dCY : dictionary of arrays (present only if derivatives==True)
                derivative of side force or coefficient.  Same format as dP and dCP
            - dZ or dCZ : dictionary of arrays (present only if derivatives==True)
                derivative of vert force or coefficient.  Same format as dP and dCP
            - dQ or dCQ : dictionary of arrays (present only if derivatives==True)
                derivative of torque or torque coefficient.  Same format as dP and dCP
            - dMy or dCMy : dictionary of arrays (present only if derivatives==True)
                derivative of y-axis moment or coefficient.  Same format as dP and dCP
            - dMz or dCMz : dictionary of arrays (present only if derivatives==True)
                derivative of z-axis moment or coefficient.  Same format as dP and dCP
            - dMb or dCMb : dictionary of arrays (present only if derivatives==True)
                derivative of blade root flap moment or coefficient.  Same format as dP and dCP

        Notes
        -----
        CP = P / (q * Uinf * A)
        CT = T / (q * A)
        CY = Y / (q * A)
        CZ = Z / (q * A)
        CQ = Q / (q * A * R)
        CMy = My / (q * A * R)
        CMz = Mz / (q * A * R)
        CMb = Mb / (q * A * R)
        The rotor radius R, may not actually be Rtip if precone is nonzero
        ``R = Rtip*cos(precone)``
        """

        U, Omega, pitch = np.broadcast_arrays(*(np.ravel(x) for x in (Uinf, Omega, pitch)))
        res = self.rotor.evaluate(U, Omega, pitch, coefficients="turbine" if coefficients else False,
                                  derivatives=self.derivatives)
        names = ["P", "T", "Y", "Z", "Q", "My", "Mz", "Mb"]
        names += ["C" + k for k in names] if coefficients else []
        outputs = {k: res[k] for k in names}
        # velocity at the sections for the last case and the last position of the blade
        outputs["W"] = self.rotor.loads(U[-1], Omega[-1], pitch[-1], self.rotor.sectors()[-1]).W
        derivs = {}
        if self.derivatives:
            for k in names:
                derivs["d" + k] = d = {"d" + x: res.d[k, x] for x in _VECTORS}
                for old, new in _SCALARS.items():
                    d["d" + old] = res.d[k, new].reshape(-1, 1)
                for old, new in _CASES.items():
                    d["d" + old] = np.diag(res.d[k, new])
        return outputs, derivs
