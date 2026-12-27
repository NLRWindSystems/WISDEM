import math

import wisdem.commonse.cnumpy as np
import openmdao.api as om

from wisdem.commonse.akima import Akima
from wisdem.commonse.csystem import DirectionVector
from wisdem.commonse.utilities import cosd, sind, interp_weights  # , linspace_with_deriv, interp_with_deriv, hstack, vstack
from wisdem.commonse.environment import LogWind, PowerWind, LinearWaves
from wisdem.commonse.component import ExplicitComponent

# -----------------
#  Helper Functions
# -----------------
# "Experiments on the Flow Past a Circular Cylinder at Very High Reynolds Numbers", Roshko
Re_pt = [
    0.00001,
    0.0001,
    0.0010,
    0.0100,
    0.0200,
    0.1220,
    0.2000,
    0.3000,
    0.4000,
    0.5000,
    1.0000,
    1.5000,
    2.0000,
    2.5000,
    3.0000,
    3.5000,
    4.0000,
    5.0000,
    10.0000,
]
cd_pt = [
    4.0000,
    2.0000,
    1.1100,
    1.1100,
    1.2000,
    1.2000,
    1.1700,
    0.9000,
    0.5400,
    0.3100,
    0.3800,
    0.4600,
    0.5300,
    0.5700,
    0.6100,
    0.6400,
    0.6700,
    0.7000,
    0.7000,
]
# For rectangular
# This assumes that the CD only depends on the aspect ratio
# No consideration on the KC number and Reynolds (assuming it's not sensitive to Re bc of sharp corners)
AR_pt = [
    0.5,
    1,
    2.0
]

cd_AR_pt = [
    1.4,
    2.0,
    2.2
]

# Added mass of rectangles, which only depends on the aspect ratio (depth along the flow / width across it)
# Reference: Brennen, An Internet Book on Fluid Dynamics
AR_ca_pt = [0, 0.025, 0.111, 0.298, 0.676, 1.478, 3.555, 9.007, 40.03]
ca_AR_pt = [1.0, 1.05, 1.16, 1.29, 1.42, 1.65, 2.0, 2.5, 3.5]

drag_spline = Akima(np.log10(Re_pt), cd_pt, delta_x=0.0)  # exact akima because control points do not change
drag_AR_spline = Akima(AR_pt, cd_AR_pt, delta_x=0.0)  # exact akima because control points do not change
ca_AR_spline = Akima(AR_ca_pt, ca_AR_pt, delta_x=0.0)  # exact akima because control points do not change


def cylinderDrag(Re):
    """Drag coefficient for a smooth circular cylinder.

    Parameters
    ----------
    Re : array_like
        Reynolds number

    Returns
    -------
    cd : array_like
        drag coefficient (normalized by cylinder diameter)

    """

    ReN = Re / 1.0e6

    cd = np.zeros_like(Re)
    dcd_dRe = np.zeros_like(Re)
    idx = ReN > 0
    cd[idx], dcd_dRe[idx], _, _ = drag_spline.interp(np.log10(ReN[idx]))
    dcd_dRe[idx] /= Re[idx] * math.log(10)  # chain rule

    return cd, dcd_dRe

def rectangular_cylinderDrag(AR):
    """Drag coefficient for a rectangular cylinder.

    Parameters
    ----------
    AR : array_like
        Aspect ratio

    Returns
    -------
    cd : array_like
        drag coefficient (normalized by frontal project area)

    """

    cd = np.zeros_like(AR)
    dcd_dAR = np.zeros_like(AR)
    idx = AR > 0
    cd[idx], dcd_dAR[idx], _, _ = drag_AR_spline.interp(AR[idx])

    return cd, dcd_dAR


def rectangular_Ca(AR):
    """Added mass coefficient for a rectangular cylinder.

    Parameters
    ----------
    AR : array_like
        Aspect ratio (depth along the flow / width across it)

    Returns
    -------
    ca : array_like
        Added mass relative to that of a circle with the width as its diameter
    dca_dAR : array_like
        Derivative with respect to the aspect ratio

    """

    ca = np.zeros_like(AR)
    dca_dAR = np.zeros_like(AR)
    idx = AR > 0
    ca[idx], dca_dAR[idx], _, _ = ca_AR_spline.interp(AR[idx])

    return ca, dca_dAR


def _drag_partials(U, d, rho, mu, q, dq_dU, dq_drho, cd_usr):
    """Drag per length q * cd * d of a circular cylinder ("force") and its derivatives, for the dynamic pressure q."""
    if np.any(cd_usr < 0.0):
        Re = rho * U * d / mu
        cd, slope = cylinderDrag(Re)
        dcd_usr = 0.0
    else:
        Re, cd, slope, dcd_usr = np.zeros(len(d)), cd_usr, 0.0, 1.0
    return {
        "force": q * cd * d,
        "U": dq_dU * cd * d + q * d * slope * rho * d / mu,
        "d": q * cd + q * slope * Re,
        "rho": dq_drho * cd * d + q * d * slope * U * d / mu,
        "mu": -q * d * slope * Re / mu,
        "cd_usr": q * d * dcd_usr,
    }


def _direction_partials(partials, load, angle, beta, F, dF):
    """Store the partials of the components Px and Py of the force F at the angle beta."""
    for of, factor, dfactor in (("Px", cosd(beta), -sind(beta)), ("Py", sind(beta), cosd(beta))):
        partials[load + of, angle] = np.radians(dfactor) * F
        for name, v in dF.items():
            partials[load + of, name] = factor * v


def _rectangle_drag(AR, cd_usr):
    """Drag coefficient of a rectangle and its derivatives with respect to the aspect ratio and the input of the user."""
    if np.any(cd_usr < 0.0):
        return *rectangular_cylinderDrag(AR), 0.0
    return cd_usr, 0.0, 1.0


def _circle_cm(ca_usr):
    """Inertia coefficient of Morison's equation, 1 + the added mass coefficient, and its derivative."""
    if np.any(ca_usr < 0.0):
        return 2.0, 0.0
    return 1.0 + ca_usr, 1.0


def _rectangle_inertia(depth, width, ca_usr):
    """Area of the displaced water and the added mass of a rectangle, and its derivatives with respect to the inputs."""
    if np.any(ca_usr < 0.0):
        ca, dca = rectangular_Ca(depth / width)
        circle = 0.25 * np.pi * width
        return (depth + circle * ca) * width, width + circle * dca, depth + 2.0 * circle * ca - 0.25 * np.pi * depth * dca, 0.0
    return (1.0 + ca_usr) * depth * width, (1.0 + ca_usr) * width, (1.0 + ca_usr) * depth, depth * width


# -----------------
#  Components
# -----------------


class AeroHydroLoads(ExplicitComponent):
    """
    Compute summed forces due to wind and wave loads.

    Parameters
    ----------
    windLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    windLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    windLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    windLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    windLoads_z : numpy array[nPoints], [m]
        corresponding heights
    windLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.
    waveLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    waveLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    waveLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    waveLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    waveLoads_z : numpy array[nPoints], [m]
        corresponding heights
    waveLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.
    z : numpy array[nPoints], [m]
        locations along cylinder
    yaw : float, [deg]
        yaw angle

    Returns
    -------
    Px : numpy array[nPoints], [N/m]
        force per unit length in x-direction
    Py : numpy array[nPoints], [N/m]
        force per unit length in y-direction
    Pz : numpy array[nPoints], [N/m]
        force per unit length in z-direction
    qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure

    """

    def initialize(self):
        self.options.declare("nPoints")

    def setup(self):
        nPoints = self.options["nPoints"]

        self.add_input("windLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_input("windLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_input("windLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_input("windLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_input("windLoads_z", np.zeros(nPoints), units="m")
        self.add_input("windLoads_beta", 0.0, units="deg")
        self.add_input("waveLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_input("waveLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_input("waveLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_input("waveLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_input("waveLoads_z", np.zeros(nPoints), units="m")
        self.add_input("waveLoads_beta", 0.0, units="deg")
        self.add_input("z", np.zeros(nPoints), units="m")
        self.add_input("yaw", 0.0, units="deg")

        self.add_output("Px", np.zeros(nPoints), units="N/m")
        self.add_output("Py", np.zeros(nPoints), units="N/m")
        self.add_output("Pz", np.zeros(nPoints), units="N/m")
        self.add_output("qdyn", np.zeros(nPoints), units="N/m**2")

    def compute(self, inputs, outputs):
        z = inputs["z"]
        windLoads = (
            DirectionVector(inputs["windLoads_Px"], inputs["windLoads_Py"], inputs["windLoads_Pz"])
            .inertialToWind(inputs["windLoads_beta"])
            .windToYaw(inputs["yaw"])
        )
        waveLoads = (
            DirectionVector(inputs["waveLoads_Px"], inputs["waveLoads_Py"], inputs["waveLoads_Pz"])
            .inertialToWind(inputs["waveLoads_beta"])
            .windToYaw(inputs["yaw"])
        )

        Px = np.interp(z, inputs["windLoads_z"], windLoads.x) + np.interp(z, inputs["waveLoads_z"], waveLoads.x)
        Py = np.interp(z, inputs["windLoads_z"], windLoads.y) + np.interp(z, inputs["waveLoads_z"], waveLoads.y)
        Pz = np.interp(z, inputs["windLoads_z"], windLoads.z) + np.interp(z, inputs["waveLoads_z"], waveLoads.z)
        qdyn = np.interp(z, inputs["windLoads_z"], inputs["windLoads_qdyn"]) + np.interp(
            z, inputs["waveLoads_z"], inputs["waveLoads_qdyn"]
        )

        # The following are redundant, at one point we will consolidate them to something that works for both cylinder (not using vartrees) and jacket (still using vartrees)
        outputs["Px"] = Px
        outputs["Py"] = Py
        outputs["Pz"] = Pz
        outputs["qdyn"] = qdyn

    def setup_partials(self):
        nodes = np.arange(self.options["nPoints"])
        self.declare_partials("*", "z", rows=nodes, cols=nodes)
        self.declare_partials(["Px", "Py"], "yaw")
        for load in ("windLoads_", "waveLoads_"):
            self.declare_partials(["Px", "Py"], [load + "Px", load + "Py", load + "beta"])
            self.declare_partials("Pz", load + "Pz")
            self.declare_partials("qdyn", load + "qdyn")
            self.declare_partials("*", load + "z")

    def compute_partials(self, inputs, partials):
        dyaw = {"Px": 0.0, "Py": 0.0}
        dz = {"Px": 0.0, "Py": 0.0, "Pz": 0.0, "qdyn": 0.0}
        for load in ("windLoads_", "waveLoads_"):
            W, D = interp_weights(inputs["z"], inputs[load + "z"])
            angle = np.radians(inputs[load + "beta"][0] + inputs["yaw"][0])
            c, s = np.cos(angle), np.sin(angle)
            x, y = inputs[load + "Px"], inputs[load + "Py"]
            local = {"Px": x * c + y * s, "Py": y * c - x * s, "Pz": inputs[load + "Pz"], "qdyn": inputs[load + "qdyn"]}

            partials["Px", load + "Px"] = partials["Py", load + "Py"] = c * W
            partials["Px", load + "Py"], partials["Py", load + "Px"] = s * W, -s * W
            partials["Pz", load + "Pz"] = partials["qdyn", load + "qdyn"] = W
            for of, dlocal in (("Px", local["Py"]), ("Py", -local["Px"])):
                partials[of, load + "beta"] = dbeta = np.radians(W @ dlocal)
                dyaw[of] = dyaw[of] + dbeta
            for of, v in local.items():
                slope = D @ v
                partials[of, load + "z"] = -slope[:, np.newaxis] * W
                dz[of] = dz[of] + slope
        for of, v in dyaw.items():
            partials[of, "yaw"] = v
        for of, v in dz.items():
            partials[of, "z"] = v


# -----------------


class CylinderWindDrag(ExplicitComponent):
    """
    Compute drag forces on a cylindrical cylinder due to wind.

    Parameters
    ----------
    U : numpy array[nPoints], [m/s]
        magnitude of wind speed
    z : numpy array[nPoints], [m]
        heights where wind speed was computed
    d : numpy array[nPoints], [m]
        corresponding diameter of cylinder section
    beta_wind : float, [deg]
        corresponding wind angles relative to inertial coordinate system
    rho_air : float, [kg/m**3]
        air density
    mu_air : float, [kg/(m*]
        dynamic viscosity of air
    cd_usr : float
        User input drag coefficient to override Reynolds number based one

    Returns
    -------
    windLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    windLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    windLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    windLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    windLoads_z : numpy array[nPoints], [m]
        corresponding heights
    windLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.

    """

    def initialize(self):
        self.options.declare("nPoints")

    def setup(self):
        nPoints = self.options["nPoints"]

        # variables
        self.add_input("U", np.zeros(nPoints), units="m/s")
        self.add_input("z", np.zeros(nPoints), units="m")
        self.add_input("d", np.zeros(nPoints), units="m")
        self.add_input("beta_wind", 0.0, units="deg")
        self.add_input("rho_air", 0.0, units="kg/m**3")
        self.add_input("mu_air", 0.0, units="kg/(m*s)")
        self.add_input("cd_usr", -1.0*np.ones(nPoints))
        # self.add_input("ca_usr", -1.0)

        self.add_output("windLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_output("windLoads_z", np.zeros(nPoints), units="m")
        self.add_output("windLoads_beta", 0.0, units="deg")



    def compute(self, inputs, outputs):
        rho = inputs["rho_air"]
        U = inputs["U"]
        d = inputs["d"]
        mu = inputs["mu_air"]
        beta = inputs["beta_wind"]

        # dynamic pressure
        q = 0.5 * rho * U**2

        # Reynolds number and drag
        if np.any(inputs["cd_usr"] < 0.0):
            Re = rho * U * d / mu
            cd, dcd_dRe = cylinderDrag(Re)
        else:
            cd = inputs["cd_usr"]
            Re = 1.0
            dcd_dRe = 0.0
        Fp = q * cd * d

        # components of distributed loads
        Px = Fp * cosd(beta)
        Py = Fp * sind(beta)
        Pz = 0 * Fp

        # pack data
        outputs["windLoads_Px"] = Px
        outputs["windLoads_Py"] = Py
        outputs["windLoads_Pz"] = Pz
        outputs["windLoads_qdyn"] = q
        outputs["windLoads_z"] = inputs["z"]
        outputs["windLoads_beta"] = beta

    def setup_partials(self):
        nodes = np.arange(self.options["nPoints"])
        identity = dict(rows=nodes, cols=nodes)
        self.declare_partials(["windLoads_Px", "windLoads_Py"], ["U", "d", "cd_usr"], **identity)
        self.declare_partials(["windLoads_Px", "windLoads_Py"], ["rho_air", "mu_air", "beta_wind"])
        self.declare_partials("windLoads_qdyn", "U", **identity)
        self.declare_partials("windLoads_qdyn", "rho_air")
        self.declare_partials("windLoads_z", "z", val=1.0, **identity)
        self.declare_partials("windLoads_beta", "beta_wind", val=1.0)

    def compute_partials(self, inputs, partials):
        rho, mu, beta = (inputs[k][0] for k in ("rho_air", "mu_air", "beta_wind"))
        U, d = inputs["U"], inputs["d"]
        q = 0.5 * rho * U**2
        partials["windLoads_qdyn", "U"] = rho * U
        partials["windLoads_qdyn", "rho_air"] = 0.5 * U**2

        dF = _drag_partials(U, d, rho, mu, q, rho * U, 0.5 * U**2, inputs["cd_usr"])
        F = dF.pop("force")
        dF = {"U": dF["U"], "d": dF["d"], "cd_usr": dF["cd_usr"], "rho_air": dF["rho"], "mu_air": dF["mu"]}
        _direction_partials(partials, "windLoads_", "beta_wind", beta, F, dF)


class RectangularCylinderWindDrag(ExplicitComponent):
    """
    Compute drag forces on a rectangular cylinder due to wind.

    Parameters
    ----------
    U : numpy array[nPoints], [m/s]
        magnitude of wind speed
    z : numpy array[nPoints], [m]
        heights where wind speed was computed
    a : numpy array[nPoints], [m]
        corresponding side length a of rectangular cylinder section
    b : numpy array[nPoints], [m]
        corresponding side length b of rectangular cylinder section
    beta_wind : float, [deg]
        corresponding wind angles relative to inertial coordinate system
    rho_air : float, [kg/m**3]
        air density
    mu_air : float, [kg/(m*]
        dynamic viscosity of air
    cd_usr : float
        User input drag coefficient to override Reynolds number based one

    Returns
    -------
    windLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    windLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    windLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    windLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    windLoads_z : numpy array[nPoints], [m]
        corresponding heights
    windLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.

    """

    def initialize(self):
        self.options.declare("nPoints")

    def setup(self):
        nPoints = self.options["nPoints"]

        # variables
        self.add_input("U", np.zeros(nPoints), units="m/s")
        self.add_input("z", np.zeros(nPoints), units="m")
        self.add_input("a", np.zeros(nPoints), units="m")
        self.add_input("b", np.zeros(nPoints), units="m")
        self.add_input("beta_wind", 0.0, units="deg")
        self.add_input("rho_air", 0.0, units="kg/m**3")
        self.add_input("mu_air", 0.0, units="kg/(m*s)")
        self.add_input("cd_usr", -1.0*np.ones(nPoints))
        self.add_input("cdy_usr", -1.0*np.ones(nPoints))

        self.add_output("windLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_output("windLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_output("windLoads_z", np.zeros(nPoints), units="m")
        self.add_output("windLoads_beta", 0.0, units="deg")



    def compute(self, inputs, outputs):
        rho = inputs["rho_air"]
        U = inputs["U"]
        a = inputs["a"]
        b = inputs["b"]
        beta = inputs["beta_wind"]

        # dynamic pressure
        q = 0.5 * rho * U**2
        # TODO: This is wrong for now. The force can be simply decomposed to two direction. The cd depends on beta
        qx = q* (cosd(beta)**2)
        qy = q* (sind(beta)**2)


        # Aspect ratio and drag
        if np.any(inputs["cd_usr"] < 0.0):
            ARx = b/a
            cdx, dcdx_dARx = rectangular_cylinderDrag(ARx)
        else:
            cdx = inputs["cd_usr"]
            ARx = 1.0
            dcdx_dARx = 0.0

        if np.any(inputs["cdy_usr"] < 0.0):
            ARy = a/b
            cdy, dcdy_dARy = rectangular_cylinderDrag(ARy)
        else:
            cdy = inputs["cdy_usr"]
            ARy = 1.0
            dcdy_dARy = 0.0

        # components of distributed loads
        Px = qx * cdx * b
        Py = qy * cdy * a
        Pz = 0 * q

        # pack data
        outputs["windLoads_Px"] = Px
        outputs["windLoads_Py"] = Py
        outputs["windLoads_Pz"] = Pz
        outputs["windLoads_qdyn"] = q
        outputs["windLoads_z"] = inputs["z"]
        outputs["windLoads_beta"] = beta

    def setup_partials(self):
        nodes = np.arange(self.options["nPoints"])
        identity = dict(rows=nodes, cols=nodes)
        self.declare_partials("windLoads_Px", ["U", "a", "b", "cd_usr"], **identity)
        self.declare_partials("windLoads_Py", ["U", "a", "b", "cdy_usr"], **identity)
        self.declare_partials(["windLoads_Px", "windLoads_Py"], ["rho_air", "beta_wind"])
        self.declare_partials("windLoads_qdyn", "U", **identity)
        self.declare_partials("windLoads_qdyn", "rho_air")
        self.declare_partials("windLoads_z", "z", val=1.0, **identity)
        self.declare_partials("windLoads_beta", "beta_wind", val=1.0)

    def compute_partials(self, inputs, partials):
        rho, beta = inputs["rho_air"][0], inputs["beta_wind"][0]
        U, a, b = inputs["U"], inputs["a"], inputs["b"]
        c, s = cosd(beta), sind(beta)
        q, dq_dU, dq_drho = 0.5 * rho * U**2, rho * U, 0.5 * U**2
        partials["windLoads_qdyn", "U"] = dq_dU
        partials["windLoads_qdyn", "rho_air"] = dq_drho

        # Both components are pressure * drag coefficient(depth / width) * width
        for of, usr, width, depth, factor, dfactor in (
            ("windLoads_Px", "cd_usr", "b", "a", c**2, -2.0 * c * s),
            ("windLoads_Py", "cdy_usr", "a", "b", s**2, 2.0 * c * s),
        ):
            cd, dcd, dcd_usr = _rectangle_drag(inputs[width] / inputs[depth], inputs[usr])
            w, h = inputs[width], inputs[depth]
            partials[of, "U"] = factor * dq_dU * cd * w
            partials[of, "rho_air"] = factor * dq_drho * cd * w
            partials[of, "beta_wind"] = np.radians(dfactor) * q * cd * w
            partials[of, width] = factor * q * (cd + dcd * w / h)
            partials[of, depth] = -factor * q * dcd * (w / h) ** 2
            partials[of, usr] = factor * q * w * dcd_usr

# -----------------


class CylinderWaveDrag(ExplicitComponent):
    """
    Compute drag forces on a cylindrical cylinder due to waves.

    Parameters
    ----------
    U : numpy array[nPoints], [m/s]
        magnitude of wave speed
    A : numpy array[nPoints], [m/s**2]
        magnitude of wave acceleration
    p : numpy array[nPoints], [N/m**2]
        pressure oscillation
    z : numpy array[nPoints], [m]
        heights where wave speed was computed
    d : numpy array[nPoints], [m]
        corresponding diameter of cylinder section
    beta_wave : float, [deg]
        corresponding wave angles relative to inertial coordinate system
    rho_water : float, [kg/m**3]
        water density
    mu_water : float, [kg/(m*]
        dynamic viscosity of water
    ca_usr : numpy array[nPoints]
        User input added mass coefficient.  The inertia force uses 1 + ca_usr.  The default with negative values is 1
    cd_usr : float
        User input drag coefficient to override Reynolds number based one

    Returns
    -------
    waveLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    waveLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    waveLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    waveLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    waveLoads_pt : numpy array[nPoints], [N/m**2]
        total (static+dynamic) pressure
    waveLoads_z : numpy array[nPoints], [m]
        corresponding heights
    waveLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.

    """

    def initialize(self):
        self.options.declare("nPoints")

    def setup(self):
        nPoints = self.options["nPoints"]

        # variables
        self.add_input("U", np.zeros(nPoints), units="m/s")
        self.add_input("A", np.zeros(nPoints), units="m/s**2")
        self.add_input("p", np.zeros(nPoints), units="N/m**2")
        self.add_input("z", np.zeros(nPoints), units="m")
        self.add_input("d", np.zeros(nPoints), units="m")
        self.add_input("beta_wave", 0.0, units="deg")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("mu_water", 0.0, units="kg/(m*s)")
        self.add_input("ca_usr", -1.0*np.ones(nPoints))
        self.add_input("cd_usr", -1.0*np.ones(nPoints))

        self.add_output("waveLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_output("waveLoads_pt", np.zeros(nPoints), units="N/m**2")
        self.add_output("waveLoads_z", np.zeros(nPoints), units="m")
        self.add_output("waveLoads_beta", 0.0, units="deg")




    def compute(self, inputs, outputs):
        # wlevel = inputs['wlevel']
        # if wlevel > 0.0: wlevel *= -1.0

        rho = inputs["rho_water"]
        U = inputs["U"]
        # U0 = inputs['U0']
        d = inputs["d"]
        # zrel= inputs['z']-wlevel
        mu = inputs["mu_water"]
        beta = inputs["beta_wave"]
        # beta0 = inputs['beta0']

        # dynamic pressure
        q = 0.5 * rho * U * np.abs(U)
        # q0= 0.5*rho*U0**2

        # Reynolds number and drag
        if np.any(inputs["cd_usr"] < 0.0):
            Re = rho * U * d / mu
            cd, dcd_dRe = cylinderDrag(Re)
        else:
            cd = inputs["cd_usr"] * np.ones_like(d)
            Re = 1.0
            dcd_dRe = 0.0

        # inertial and drag forces
        cm, _ = _circle_cm(inputs["ca_usr"])
        Fi = rho * cm * math.pi / 4.0 * d**2 * inputs["A"]  # Morrison's equation
        Fd = q * cd * d
        Fp = Fi + Fd

        # components of distributed loads
        Px = Fp * cosd(beta)
        Py = Fp * sind(beta)
        Pz = 0.0 * Fp

        # FORCES [N/m] AT z=0 m
        # idx0 = np.abs(zrel).argmin()  # closest index to z=0, used to find d at z=0
        # d0 = d[idx0]  # initialize
        # cd0 = cd[idx0]  # initialize
        # if (zrel[idx0]<0.) and (idx0< (zrel.size-1)):       # point below water
        #    d0 = np.mean(d[idx0:idx0+2])
        #    cd0 = np.mean(cd[idx0:idx0+2])
        # elif (zrel[idx0]>0.) and (idx0>0):     # point above water
        #    d0 = np.mean(d[idx0-1:idx0+1])
        #    cd0 = np.mean(cd[idx0-1:idx0+1])
        # Fi0 = rho*inputs['cm']*math.pi/4.0*d0**2*inputs['A0']  # Morrison's equation
        # Fd0 = q0*cd0*d0
        # Fp0 = Fi0 + Fd0

        # Px0 = Fp0*cosd(beta0)
        # Py0 = Fp0*sind(beta0)
        # Pz0 = 0.*Fp0

        # Store qties at z=0 MSL
        # outputs['waveLoads_Px0'] = Px0
        # outputs['waveLoads_Py0'] = Py0
        # outputs['waveLoads_Pz0'] = Pz0
        # outputs['waveLoads_qdyn0'] = q0
        # outputs['waveLoads_beta0'] = beta0

        # pack data
        outputs["waveLoads_Px"] = Px
        outputs["waveLoads_Py"] = Py
        outputs["waveLoads_Pz"] = Pz
        outputs["waveLoads_qdyn"] = q
        outputs["waveLoads_pt"] = q + inputs["p"]
        outputs["waveLoads_z"] = inputs["z"]
        outputs["waveLoads_beta"] = beta

    def setup_partials(self):
        nodes = np.arange(self.options["nPoints"])
        identity = dict(rows=nodes, cols=nodes)
        self.declare_partials(["waveLoads_Px", "waveLoads_Py"], ["U", "A", "d", "ca_usr", "cd_usr"], **identity)
        self.declare_partials(["waveLoads_Px", "waveLoads_Py"], ["rho_water", "mu_water", "beta_wave"])
        self.declare_partials(["waveLoads_qdyn", "waveLoads_pt"], "U", **identity)
        self.declare_partials(["waveLoads_qdyn", "waveLoads_pt"], "rho_water")
        self.declare_partials("waveLoads_pt", "p", val=1.0, **identity)
        self.declare_partials("waveLoads_z", "z", val=1.0, **identity)
        self.declare_partials("waveLoads_beta", "beta_wave", val=1.0)

    def compute_partials(self, inputs, partials):
        rho, mu, beta = (inputs[k][0] for k in ("rho_water", "mu_water", "beta_wave"))
        U, A, d = inputs["U"], inputs["A"], inputs["d"]
        q, dq_dU, dq_drho = 0.5 * rho * U * np.abs(U), rho * np.abs(U), 0.5 * U * np.abs(U)
        for of in ("waveLoads_qdyn", "waveLoads_pt"):
            partials[of, "U"] = dq_dU
            partials[of, "rho_water"] = dq_drho

        drag = _drag_partials(U, d, rho, mu, q, dq_dU, dq_drho, inputs["cd_usr"])
        cm, dcm = _circle_cm(inputs["ca_usr"])
        area = np.pi / 4.0 * d**2
        dF = {
            "U": drag["U"],
            "A": rho * cm * area,
            "d": drag["d"] + 2.0 * rho * cm * area / d * A,
            "ca_usr": rho * dcm * area * A,
            "cd_usr": drag["cd_usr"],
            "rho_water": drag["rho"] + cm * area * A,
            "mu_water": drag["mu"],
        }
        _direction_partials(partials, "waveLoads_", "beta_wave", beta, drag["force"] + rho * cm * area * A, dF)


class RectangularCylinderWaveDrag(ExplicitComponent):
    """
    Compute drag forces on a rectangular cylinder due to waves.

    Parameters
    ----------
    U : numpy array[nPoints], [m/s]
        magnitude of wave speed
    A : numpy array[nPoints], [m/s**2]
        magnitude of wave acceleration
    p : numpy array[nPoints], [N/m**2]
        pressure oscillation
    z : numpy array[nPoints], [m]
        heights where wave speed was computed
    a : numpy array[nPoints], [m]
        corresponding side length a of rectangular cylinder section
    b : numpy array[nPoints], [m]
        corresponding side length b of rectangular cylinder section
    beta_wave : float, [deg]
        corresponding wave angles relative to inertial coordinate system
    rho_water : float, [kg/m**3]
        water density
    mu_water : float, [kg/(m*]
        dynamic viscosity of water
    ca_usr, cay_usr : numpy array[nPoints]
        User input added mass coefficients along x and y, relative to the mass of the displaced water.  The inertia forces
        use 1 + ca_usr and 1 + cay_usr.  With negative values the added mass depends on the aspect ratio
    cd_usr : float
        User input drag coefficient to override Reynolds number based one

    Returns
    -------
    waveLoads_Px : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in x-direction
    waveLoads_Py : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in y-direction
    waveLoads_Pz : numpy array[nPoints], [N/m]
        distributed loads, force per unit length in z-direction
    waveLoads_qdyn : numpy array[nPoints], [N/m**2]
        dynamic pressure
    waveLoads_pt : numpy array[nPoints], [N/m**2]
        total (static+dynamic) pressure
    waveLoads_z : numpy array[nPoints], [m]
        corresponding heights
    waveLoads_beta : float, [deg]
        wind/wave angle relative to inertia c.s.

    """

    def initialize(self):
        self.options.declare("nPoints")

    def setup(self):
        nPoints = self.options["nPoints"]

        # variables
        self.add_input("U", np.zeros(nPoints), units="m/s")
        self.add_input("A", np.zeros(nPoints), units="m/s**2")
        self.add_input("p", np.zeros(nPoints), units="N/m**2")
        self.add_input("z", np.zeros(nPoints), units="m")
        self.add_input("a", np.zeros(nPoints), units="m")
        self.add_input("b", np.zeros(nPoints), units="m")
        self.add_input("beta_wave", 0.0, units="deg")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("mu_water", 0.0, units="kg/(m*s)")
        self.add_input("ca_usr", -1.0*np.ones(nPoints))
        self.add_input("cay_usr", -1.0*np.ones(nPoints))
        self.add_input("cd_usr", -1.0*np.ones(nPoints))
        self.add_input("cdy_usr", -1.0*np.ones(nPoints))

        self.add_output("waveLoads_Px", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_Py", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_Pz", np.zeros(nPoints), units="N/m")
        self.add_output("waveLoads_qdyn", np.zeros(nPoints), units="N/m**2")
        self.add_output("waveLoads_pt", np.zeros(nPoints), units="N/m**2")
        self.add_output("waveLoads_z", np.zeros(nPoints), units="m")
        self.add_output("waveLoads_beta", 0.0, units="deg")




    def compute(self, inputs, outputs):
        # wlevel = inputs['wlevel']
        # if wlevel > 0.0: wlevel *= -1.0

        rho = inputs["rho_water"]
        U = inputs["U"]
        # U0 = inputs['U0']
        a = inputs["a"]
        b = inputs["b"]
        # zrel= inputs['z']-wlevel
        mu = inputs["mu_water"]
        beta = inputs["beta_wave"]
        # beta0 = inputs['beta0']

        # dynamic pressure
        q = 0.5 * rho * U * np.abs(U)
        qx = q * cosd(beta) * np.abs(cosd(beta))
        qy = q * sind(beta) * np.abs(sind(beta))
        # q0= 0.5*rho*U0**2

        # Aspect ratio and drag
        if np.any(inputs["cd_usr"] < 0.0):
            ARx = b/a
            cdx, dcdx_dARx = rectangular_cylinderDrag(ARx)
        else:
            cdx = inputs["cd_usr"]

        if np.any(inputs["cdy_usr"] < 0.0):
            ARy = a/b
            cdy, dcdy_dARy = rectangular_cylinderDrag(ARy)
        else:
            cdy = inputs["cdy_usr"]


        # inertial forces with Morison's equation
        Fix = rho * _rectangle_inertia(a, b, inputs["ca_usr"])[0] * inputs["A"] * cosd(beta)
        Fiy = rho * _rectangle_inertia(b, a, inputs["cay_usr"])[0] * inputs["A"] * sind(beta)

        # components of distributed loads
        Px = qx * cdx * b + Fix
        Py = qy * cdy * a + Fiy
        Pz = 0.0 * q

        # pack data
        outputs["waveLoads_Px"] = Px
        outputs["waveLoads_Py"] = Py
        outputs["waveLoads_Pz"] = Pz
        outputs["waveLoads_qdyn"] = q
        outputs["waveLoads_pt"] = q + inputs["p"]
        outputs["waveLoads_z"] = inputs["z"]
        outputs["waveLoads_beta"] = beta

    def setup_partials(self):
        nodes = np.arange(self.options["nPoints"])
        identity = dict(rows=nodes, cols=nodes)
        self.declare_partials("waveLoads_Px", ["U", "A", "a", "b", "ca_usr", "cd_usr"], **identity)
        self.declare_partials("waveLoads_Py", ["U", "A", "a", "b", "cay_usr", "cdy_usr"], **identity)
        self.declare_partials(["waveLoads_Px", "waveLoads_Py"], ["rho_water", "beta_wave"])
        self.declare_partials(["waveLoads_qdyn", "waveLoads_pt"], "U", **identity)
        self.declare_partials(["waveLoads_qdyn", "waveLoads_pt"], "rho_water")
        self.declare_partials("waveLoads_pt", "p", val=1.0, **identity)
        self.declare_partials("waveLoads_z", "z", val=1.0, **identity)
        self.declare_partials("waveLoads_beta", "beta_wave", val=1.0)

    def compute_partials(self, inputs, partials):
        rho, beta = inputs["rho_water"][0], inputs["beta_wave"][0]
        U, A, a, b = (inputs[k] for k in ("U", "A", "a", "b"))
        c, s = cosd(beta), sind(beta)
        q, dq_dU, dq_drho = 0.5 * rho * U * np.abs(U), rho * np.abs(U), 0.5 * U * np.abs(U)
        for of in ("waveLoads_qdyn", "waveLoads_pt"):
            partials[of, "U"] = dq_dU
            partials[of, "rho_water"] = dq_drho

        # Both components are pressure * drag coefficient(width / depth) * width, and inertia
        for of, cd_usr, ca_usr, width, depth, factor, dfactor in (
            ("waveLoads_Px", "cd_usr", "ca_usr", "b", "a", c, -s),
            ("waveLoads_Py", "cdy_usr", "cay_usr", "a", "b", s, c),
        ):
            w, h = inputs[width], inputs[depth]
            cd, dcd, dcd_usr = _rectangle_drag(w / h, inputs[cd_usr])
            m, dm_dh, dm_dw, dm_dca = _rectangle_inertia(h, w, inputs[ca_usr])
            square = factor * np.abs(factor)
            partials[of, "U"] = square * dq_dU * cd * w
            partials[of, "A"] = factor * rho * m
            partials[of, width] = square * q * (cd + dcd * w / h) + factor * rho * dm_dw * A
            partials[of, depth] = -square * q * dcd * (w / h) ** 2 + factor * rho * dm_dh * A
            partials[of, "rho_water"] = square * dq_drho * cd * w + factor * m * A
            partials[of, "beta_wave"] = np.radians(dfactor) * (2.0 * np.abs(factor) * q * cd * w + rho * m * A)
            partials[of, cd_usr] = square * q * w * dcd_usr
            partials[of, ca_usr] = factor * rho * dm_dca * A

# ___________________________________________#


class CylinderEnvironment(om.Group):
    def initialize(self):
        self.options.declare("wind", default="power")
        self.options.declare("nPoints")
        self.options.declare("water_flag", default=True)
        self.options.declare("member_shape", default="circular")

    def setup(self):
        nPoints = self.options["nPoints"]
        wind = self.options["wind"]
        water_flag = self.options["water_flag"]
        member_shape = self.options["member_shape"]

        self.set_input_defaults("z0", 0.0)
        self.set_input_defaults("cd_usr", -1.0*np.ones(nPoints))
        self.set_input_defaults("yaw", 0.0, units="deg")

        self.set_input_defaults("beta_wind", 0.0, units="deg")
        self.set_input_defaults("rho_air", 1.225, units="kg/m**3")
        self.set_input_defaults("mu_air", 1.81206e-5, units="kg/m/s")
        self.set_input_defaults("shearExp", 0.2)

        if water_flag:
            self.set_input_defaults("beta_wave", 0.0, units="deg")
            self.set_input_defaults("rho_water", 1025.0, units="kg/m**3")
            self.set_input_defaults("mu_water", 1.08e-3, units="kg/m/s")

        # Wind profile and loads
        promwind = ["Uref", "zref", "z", "z0"]
        if wind is None or wind.lower() in ["power", "powerwind", ""]:
            self.add_subsystem("wind", PowerWind(nPoints=nPoints), promotes=promwind + ["shearExp"])

        elif wind.lower() == "logwind":
            self.add_subsystem("wind", LogWind(nPoints=nPoints), promotes=promwind)

        else:
            raise ValueError("Unknown wind type, " + wind)
        
        if member_shape == "circular":
            self.add_subsystem(
                "windLoads",
                CylinderWindDrag(nPoints=nPoints),
                promotes=["cd_usr", "beta_wind", "rho_air", "mu_air", "z", "d"],
            )
        elif member_shape == "rectangular":
            self.add_subsystem(
                "windLoads",
                RectangularCylinderWindDrag(nPoints=nPoints),
                promotes=["cd_usr", "cdy_usr", "beta_wind", "rho_air", "mu_air", "z", "a", "b"],
            )

        # Wave profile and loads
        if water_flag:
            self.add_subsystem(
                "wave",
                LinearWaves(nPoints=nPoints),
                promotes=[
                    "z",
                    "Uc",
                    "Hsig_wave",
                    "Tsig_wave",
                    "rho_water",
                    ("z_floor", "water_depth"),
                    ("z_surface", "z0"),
                ],
            )

            if member_shape == "circular":
                self.add_subsystem(
                    "waveLoads",
                    CylinderWaveDrag(nPoints=nPoints),
                    promotes=["ca_usr", "cd_usr", "beta_wave", "rho_water", "mu_water", "z", "d"],
                )
            elif member_shape == "rectangular":
                self.add_subsystem(
                    "waveLoads",
                    RectangularCylinderWaveDrag(nPoints=nPoints),
                    promotes=["ca_usr", "cay_usr", "cd_usr", "cdy_usr", "beta_wave", "rho_water", "mu_water", "z", "a", "b"],
                ) 

        # Combine all loads
        self.add_subsystem(
            "distLoads", AeroHydroLoads(nPoints=nPoints), promotes=["Px", "Py", "Pz", "qdyn", "yaw", "z"]
        )

        # Connections
        self.connect("wind.U", "windLoads.U")
        if water_flag:
            self.connect("wave.U", "waveLoads.U")
            self.connect("wave.A", "waveLoads.A")
            self.connect("wave.p", "waveLoads.p")

        self.connect("windLoads.windLoads_Px", "distLoads.windLoads_Px")
        self.connect("windLoads.windLoads_Py", "distLoads.windLoads_Py")
        self.connect("windLoads.windLoads_Pz", "distLoads.windLoads_Pz")
        self.connect("windLoads.windLoads_qdyn", "distLoads.windLoads_qdyn")
        self.connect("windLoads.windLoads_beta", "distLoads.windLoads_beta")
        self.connect("windLoads.windLoads_z", "distLoads.windLoads_z")

        if water_flag:
            self.connect("waveLoads.waveLoads_Px", "distLoads.waveLoads_Px")
            self.connect("waveLoads.waveLoads_Py", "distLoads.waveLoads_Py")
            self.connect("waveLoads.waveLoads_Pz", "distLoads.waveLoads_Pz")
            self.connect("waveLoads.waveLoads_pt", "distLoads.waveLoads_qdyn")
            self.connect("waveLoads.waveLoads_beta", "distLoads.waveLoads_beta")
            self.connect("waveLoads.waveLoads_z", "distLoads.waveLoads_z")


def main():
    # initialize problem
    U = np.array([20.0, 25.0, 30.0])
    z = np.array([10.0, 30.0, 80.0])
    d = np.array([5.5, 4.0, 3.0])

    beta = np.array([45.0, 45.0, 45.0])
    rho = 1.225
    mu = 1.7934e-5
    # cd_usr = 0.7

    nPoints = len(z)

    prob = om.Problem(reports=False)

    root = prob.model = om.Group()

    root.add("p1", CylinderWindDrag(nPoints))

    prob.setup()

    prob["p1.U"] = U
    prob["p1.z"] = z
    prob["p1.d"] = d
    prob["p1.beta"] = beta
    prob["p1.rho"] = rho
    prob["p1.mu"] = mu
    # prob['p1.cd_usr'] = cd_usr

    # run
    prob.run_once()

    # out
    Re = prob["p1.rho"] * prob["p1.U"] * prob["p1.d"] / prob["p1.mu"]
    cd, dcd_dRe = cylinderDrag(Re)
    print(cd)
    import matplotlib.pyplot as plt

    plt.plot(prob["p1.windLoads_Px"], prob["p1.windLoads_z"])
    plt.plot(prob["p1.windLoads_Py"], prob["p1.windLoads_z"])
    plt.plot(prob["p1.windLoads_qdyn"], prob["p1.windLoads_z"])
    plt.show()


if __name__ == "__main__":
    main()
