import copy

import wisdem.commonse.cnumpy as np
import pandas as pd
import openmdao.api as om

import wisdem.commonse.utilities as util
from wisdem.commonse import gravity
from wisdem.commonse.component import ExplicitComponent

DEG = np.pi / 180.0


def point_inertia(r):
    """Inertia [xx yy zz xy xz yz] about the origin of a unit mass at r, and its derivatives to r."""
    x, y, z = r
    J = np.array([y**2 + z**2, x**2 + z**2, x**2 + y**2, -x * y, -x * z, -y * z])
    dJ = np.array([[0, 2 * y, 2 * z], [2 * x, 0, 2 * z], [2 * x, 2 * y, 0], [-y, -x, 0], [-z, 0, -x], [0, -z, -y]])
    return J, dJ


def rotation_y(angle):
    """Matrix that does the same to [xx yy zz xy xz yz] as utilities.rotateI about the y-axis, and its derivative to the angle."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    dR = np.array([[-s, 0, c], [0, 0, 0], [-c, 0, -s]])
    unit = np.array([util.assembleI(e) for e in np.eye(6)])
    half = dR @ unit @ R.T
    T, dT = R @ unit @ R.T, half + half.transpose(0, 2, 1)
    rows, cols = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    return T[:, rows, cols].T, dT[:, rows, cols].T


def box_inertia(L, W, H):
    """Inertia [xx yy zz] for unit mass of a closed box of thin walls, and its derivatives to L, W and H (along x, y and z)."""

    def about(a, b, c):  # around the direction of a, multiplied by the area of the walls
        N = b * c * (b**2 + c**2) / 6.0 + a * c * (c**2 / 6.0 + b**2 / 2.0) + a * b * (b**2 / 6.0 + c**2 / 2.0)
        d = [
            c * (c**2 / 6.0 + b**2 / 2.0) + b * (b**2 / 6.0 + c**2 / 2.0),
            c * (3.0 * b**2 + c**2) / 6.0 + a * b * c + a * (b**2 + c**2) / 2.0,
            b * (b**2 + 3.0 * c**2) / 6.0 + a * b * c + a * (b**2 + c**2) / 2.0,
        ]
        return N, d

    area = 2.0 * (L * W + L * H + W * H)
    darea = 2.0 * np.array([W + H, L + H, L + W])
    x, dx = about(L, W, H)
    y, dy = about(W, L, H)
    z, dz = about(H, L, W)
    I = np.array([x, y, z]) / area
    d = np.array([dx, [dy[1], dy[0], dy[2]], [dz[1], dz[2], dz[0]]])
    return I, (d - np.outer(I, darea)) / area


# -------------------------------------------------------------------------


class MainBearing(ExplicitComponent):
    """
    MainBearings class is used to represent the main bearing components of a wind turbine drivetrain.
    This is a simple, regression-based sizing tool for the main bearings.  The same function is called once
    for configurations with one main bearing or twice for configurations with two.  It handles Compact Aligning
    Roller Bearings (CARB), Cylindrical Roller Bearings (CRB), Spherical Roller Bearings (SRB), and
    Tapered Roller Bearings (TRB).

    Parameters
    ----------
    bearing_type : string
        bearing mass type
    D_bearing : float, [m]
        bearing diameter/facewidth
    D_shaft : float, [m]
        Diameter of LSS shaft at bearing location
    mb_mass_user : float, [kg]
        user override of component mass

    Returns
    -------
    mb_max_defl_ang : float, [rad]
        Maximum allowable deflection angle
    mb_mass : float, [kg]
        overall component mass
    mb_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass

    """

    # Face width (slope and offset) and mass (factor and exponent) by shaft diameter, and maximum deflection angle [rad]
    TYPES = {
        "CARB": (0.2663, 0.0435, 1561.4, 2.6007, np.deg2rad(0.5)),  # p = Fr, so X=1, Y=0
        "CRB": (0.1136, 0.0, 304.19, 1.8885, np.deg2rad(4.0 / 60.0)),
        "SRB": (0.2762, 0.0, 876.7, 1.7195, 0.078),
        "TRB": (0.1499, 0.0, 543.01, 1.9043, np.deg2rad(3.0 / 60.0)),
        # RB: factors depend on ratio Fa/C0, C0 depends on bearing... TODO: add this functionality
    }
    # add housing weight, but pg 23 of report says factor is 2.92 whereas this is 2.963
    HOUSING = 1 + 80.0 / 27.0

    def setup(self):
        self.add_discrete_input("bearing_type", "CARB")
        self.add_input("D_bearing", 0.0, units="m")
        self.add_input("D_shaft", 0.0, units="m")
        self.add_input("mb_mass_user", 0.0, units="kg")

        self.add_output("mb_max_defl_ang", 0.0, units="rad")
        self.add_output("mb_mass", 0.0, units="kg")
        self.add_output("mb_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        if type(discrete_inputs["bearing_type"]) != type(""):
            raise ValueError("Bearing type input must be a string")
        btype = discrete_inputs["bearing_type"].upper()
        D_shaft = inputs["D_shaft"]
        mass_user = np.scalar(inputs["mb_mass_user"][0])

        # assume low load rating for bearing
        if btype not in self.TYPES:
            raise ValueError("Bearing type must be CARB / CRB / SRB / TRB")
        slope, offset, factor, exponent, max_ang = self.TYPES[btype]
        face_width = slope * D_shaft + offset
        mass = factor * D_shaft**exponent
        mass *= self.HOUSING

        if np.real(mass_user) > 0.0:
            mass = mass_user

        # Consider the bearings a torus for MoI (https://en.wikipedia.org/wiki/List_of_moments_of_inertia)
        D_bearing = inputs["D_bearing"] if np.real(inputs["D_bearing"][0]) > 0.0 else face_width
        I0 = 0.25 * mass * (4 * (0.5 * D_shaft) ** 2 + 3 * (0.5 * D_bearing) ** 2)
        I1 = 0.125 * mass * (4 * (0.5 * D_shaft) ** 2 + 5 * (0.5 * D_bearing) ** 2)
        I = np.r_[I0, I1, I1]
        outputs["mb_mass"] = mass
        outputs["mb_I"] = I
        outputs["mb_max_defl_ang"] = max_ang

    def setup_partials(self):
        self.declare_partials("mb_mass", ["D_shaft", "mb_mass_user"])
        self.declare_partials("mb_I", ["D_bearing", "D_shaft", "mb_mass_user"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        slope, offset, factor, exponent, _ = self.TYPES[discrete_inputs["bearing_type"].upper()]
        D_shaft, D_bearing, mass = inputs["D_shaft"][0], inputs["D_bearing"][0], inputs["mb_mass_user"][0]

        user_mass, user_D = mass > 0.0, D_bearing > 0.0
        dmass = 0.0
        if not user_mass:
            mass = self.HOUSING * factor * D_shaft**exponent
            dmass = self.HOUSING * factor * exponent * D_shaft ** (exponent - 1.0)
        if not user_D:
            D_bearing = slope * D_shaft + offset

        per_mass = np.array([D_shaft**2 / 4 + 3 * D_bearing**2 / 16] + 2 * [D_shaft**2 / 8 + 5 * D_bearing**2 / 32])
        dI_shaft = mass * D_shaft * np.array([0.5, 0.25, 0.25])
        dI_bearing = mass * D_bearing * np.array([0.375, 0.3125, 0.3125])

        partials["mb_mass", "D_shaft"] = dmass
        partials["mb_mass", "mb_mass_user"] = float(user_mass)
        partials["mb_I", "mb_mass_user"] = user_mass * per_mass
        partials["mb_I", "D_bearing"] = user_D * dI_bearing
        partials["mb_I", "D_shaft"] = dmass * per_mass + dI_shaft + (not user_D) * slope * dI_bearing


# -------------------------------------------------------------------


class Brake(ExplicitComponent):
    """
    The brake attaches to the high speed shaft for geared configurations or directly on the
    low speed shaft for direct drive configurations.  It is regression based, but also allows
    for a user override of the total mass value.

    Compute brake mass in the form of :math:`mass = k*torque`.
    Value of :math:`k` was updated in 2020 to be 0.00122.

    Parameters
    ----------
    rotor_diameter : float, [m]
        rotor diameter
    rated_torque : float, [N*m]
        rotor torque at rated power
    brake_mass_user : float, [kg]
        User override of brake mass
    D_shaft_end : float, [m]
        low speed shaft outer diameter
    s_rotor : float, [m]
        Generator rotor attachment to shaft s-coordinate
    s_gearbox : float, [m]
        Gearbox s-coordinate measured from bedplate
    rho : float, [kg/m**3]
        material density

    Returns
    -------
    brake_mass : float, [kg]
        overall component mass
    brake_cm : float, [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    brake_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    """

    COEFF = 0.00122  # mass by torque

    def initialize(self):
        self.options.declare("direct_drive", default=True)

    def setup(self):
        self.add_input("rotor_diameter", 0.0, units="m")
        self.add_input("rated_torque", 0.0, units="N*m")
        self.add_input("brake_mass_user", 0.0, units="kg")
        self.add_input("s_rotor", 0.0, units="m")
        self.add_input("s_gearbox", 0.0, units="m")

        self.add_output("brake_mass", 0.0, units="kg")
        self.add_output("brake_cm", 0.0, units="m")
        self.add_output("brake_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs):
        # Unpack inputs
        D_rotor = np.scalar(inputs["rotor_diameter"][0])
        Q_rotor = np.scalar(inputs["rated_torque"][0])
        m_brake = np.scalar(inputs["brake_mass_user"][0])
        s_rotor = np.scalar(inputs["s_rotor"][0])
        s_gearbox = np.scalar(inputs["s_gearbox"][0])

        # Regression based sizing derived by J.Keller under FOA 1981 support project
        if np.real(m_brake) == 0.0:
            m_brake = self.COEFF * Q_rotor

        # Assume brake disc diameter and simple MoI
        D_disc = 0.01 * D_rotor
        Ib = np.zeros(3)
        Ib[0] = 0.5 * m_brake * (0.5 * D_disc) ** 2
        Ib[1:] = 0.5 * Ib[0]

        cm = s_rotor if self.options["direct_drive"] else 0.5 * (s_rotor + s_gearbox)

        outputs["brake_mass"] = m_brake
        outputs["brake_I"] = Ib
        outputs["brake_cm"] = cm

    def setup_partials(self):
        self.declare_partials("brake_mass", ["rated_torque", "brake_mass_user"])
        self.declare_partials("brake_I", ["rotor_diameter", "rated_torque", "brake_mass_user"])
        if self.options["direct_drive"]:
            self.declare_partials("brake_cm", "s_rotor", val=1.0)
        else:
            self.declare_partials("brake_cm", ["s_rotor", "s_gearbox"], val=0.5)

    def compute_partials(self, inputs, partials):
        D_rotor, m_brake = inputs["rotor_diameter"][0], inputs["brake_mass_user"][0]
        user = m_brake != 0.0
        if not user:
            m_brake = self.COEFF * inputs["rated_torque"][0]
        per_mass = 0.5 * (0.005 * D_rotor) ** 2 * np.array([1.0, 0.5, 0.5])

        partials["brake_mass", "brake_mass_user"] = float(user)
        partials["brake_mass", "rated_torque"] = 0.0 if user else self.COEFF
        partials["brake_I", "brake_mass_user"] = user * per_mass
        partials["brake_I", "rated_torque"] = (not user) * self.COEFF * per_mass
        partials["brake_I", "rotor_diameter"] = m_brake * 0.005**2 * D_rotor * np.array([1.0, 0.5, 0.5])


# ----------------------------------------------------------------------------------------------


class RPM_Input(ExplicitComponent):
    """
    Generates vector of possible rpm values from min to max.
    The max value is assumed to be the rated rpm value.

    Parameters
    ----------
    minimum_rpm : float, [rpm]
        Minimum shaft rotations-per-minute (rpm), usually set by controller
    rated_rpm : float, [rpm]
        Rated shaft rotations-per-minute (rpm)
    gear_ratio : float
        overall gearbox ratio

    Returns
    -------
    shaft_rpm : float, [rpm]
        Vector of possible rpm values
    """

    def initialize(self):
        self.options.declare("n_pc", default=20)

    def setup(self):
        n_pc = self.options["n_pc"]
        self.add_input("minimum_rpm", val=1.0, units="rpm")
        self.add_input("rated_rpm", val=0.0, units="rpm")
        self.add_input("gear_ratio", val=1.0)

        self.add_output("lss_rpm", val=np.zeros(n_pc), units="rpm")
        self.add_output("hss_rpm", val=np.zeros(n_pc), units="rpm")

    def compute(self, inputs, outputs):
        min_rpm = np.maximum(0.1, np.scalar(inputs["minimum_rpm"][0]))
        max_rpm = np.scalar(inputs["rated_rpm"][0])
        ratio = np.scalar(inputs["gear_ratio"][0])
        rpm_full = np.linspace(min_rpm, max_rpm, self.options["n_pc"])
        outputs["lss_rpm"] = rpm_full
        outputs["hss_rpm"] = ratio * rpm_full

    def setup_partials(self):
        self.declare_partials("lss_rpm", "minimum_rpm")
        self.declare_partials("lss_rpm", "rated_rpm", val=np.linspace(0.0, 1.0, self.options["n_pc"]))
        self.declare_partials("hss_rpm", ["minimum_rpm", "rated_rpm", "gear_ratio"])

    def compute_partials(self, inputs, partials):
        min_rpm, ratio = inputs["minimum_rpm"][0], inputs["gear_ratio"][0]
        x = np.linspace(0.0, 1.0, self.options["n_pc"])
        dmin = 0.5 * (1.0 + np.sign(min_rpm - 0.1)) * (1.0 - x)
        partials["lss_rpm", "minimum_rpm"] = dmin
        partials["hss_rpm", "minimum_rpm"] = ratio * dmin
        partials["hss_rpm", "rated_rpm"] = ratio * x
        partials["hss_rpm", "gear_ratio"] = np.linspace(np.maximum(0.1, min_rpm), inputs["rated_rpm"][0], len(x))


# ----------------------------------------------------------------------------------------------


class GeneratorSimple(ExplicitComponent):
    """
    The Generator class is used to represent the generator of a wind turbine drivetrain
    using simple scaling laws.  For a more detailed electromagnetic and structural design,
    please see the other generator components.

    Parameters
    ----------
    rotor_diameter : float, [m]
        rotor diameter
    machine_rating : float, [kW]
        machine rating of generator
    L_generator : float, [m]
        Generator stack width
    rated_torque : float, [N*m]
        rotor torque at rated power
    shaft_rpm : numpy array[n_pc], [rpm]
        Input shaft rotations-per-minute (rpm)
    generator_mass_user : float, [kg]
        User input override of generator mass
    generator_radius_user : float, [m]
        User input override of generator radius

    Returns
    -------
    R_generator : float, [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    generator_mass : float, [kg]
        overall component mass
    generator_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    generator_efficiency : numpy array[n_pc]
        Generator efficiency at various rpm values
    lss_rpm : numpy array[n_pc], [rpm]
        Low speed shaft rpm values at which the generator efficiency is given
    """

    # By direct_drive: factor and exponent of the mass, by torque [N*m] for direct drive and by rating [kW] for geared
    MASS = {True: (1e-3 * 37.68, 1.0), False: (np.mean([6.4737, 10.51, 5.34]), 0.9223)}
    # Constant, linear and quadratic losses
    LOSSES = {True: (0.01007, 0.02000, 0.06899), False: (0.01289, 0.08510, 0.0)}

    def initialize(self):
        self.options.declare("direct_drive", default=True)
        self.options.declare("n_pc", default=20)

    def setup(self):
        n_pc = self.options["n_pc"]

        # variables
        self.add_input("rotor_diameter", val=0.0, units="m")
        self.add_input("machine_rating", val=0.0, units="kW")
        self.add_input("rated_torque", 0.0, units="N*m")
        self.add_input("lss_rpm", np.zeros(n_pc), units="rpm")
        self.add_input("L_generator", 0.0, units="m")
        self.add_input("generator_mass_user", 0.0, units="kg")
        self.add_input("generator_radius_user", 0.0, units="m")
        self.add_input("generator_efficiency_user", val=np.zeros((n_pc, 2)))

        self.add_output("R_generator", val=0.0, units="m")
        self.add_output("generator_mass", val=0.0, units="kg")
        self.add_output("generator_rotor_mass", val=0.0, units="kg")
        self.add_output("generator_stator_mass", val=0.0, units="kg")
        self.add_output("generator_rotor_I", val=np.zeros(3), units="kg*m**2")
        self.add_output("generator_stator_I", val=np.zeros(3), units="kg*m**2")
        self.add_output("generator_I", val=np.zeros(3), units="kg*m**2")
        self.add_output("generator_efficiency", val=np.zeros(n_pc))

    def compute(self, inputs, outputs):
        # Unpack inputs
        rating = np.scalar(inputs["machine_rating"][0])
        D_rotor = np.scalar(inputs["rotor_diameter"][0])
        Q_rotor = np.scalar(inputs["rated_torque"][0])
        R_generator = np.scalar(inputs["generator_radius_user"][0])
        mass = np.scalar(inputs["generator_mass_user"][0])
        eff_user = inputs["generator_efficiency_user"]
        length = np.scalar(inputs["L_generator"][0])

        direct = self.options["direct_drive"]
        if np.real(mass) == 0.0:
            massCoeff, massExp = self.MASS[direct]
            mass = massCoeff * Q_rotor if direct else massCoeff * rating**massExp
        outputs["generator_mass"] = mass
        outputs["generator_rotor_mass"] = outputs["generator_stator_mass"] = 0.5 * mass

        # calculate mass properties
        if np.real(R_generator) == 0.0:
            R_generator = 0.5 * 0.015 * D_rotor
        outputs["R_generator"] = R_generator

        I = np.zeros(3)
        I[0] = 0.5 * R_generator**2
        I[1:] = (1.0 / 12.0) * (3 * R_generator**2 + length**2)
        outputs["generator_I"] = mass * I
        outputs["generator_rotor_I"] = outputs["generator_stator_I"] = 0.5 * mass * I

        # Efficiency performance- borrowed and adapted from servose
        # Note: Have to use lss_rpm no matter what here because servose interpolation based on lss shaft rpm
        rpm_full = inputs["lss_rpm"]
        if np.any(np.real(eff_user)):
            eff = np.interp(rpm_full, eff_user[:, 0], eff_user[:, 1])

        else:
            constant, linear, quadratic = self.LOSSES[direct]

            # Normalize by rated
            ratio = rpm_full / rpm_full[-1]
            eff = 1.0 - (constant / ratio + linear + quadratic * ratio)

        eff = np.maximum(1e-3, eff)
        outputs["generator_efficiency"] = eff

    def setup_partials(self):
        mass_inputs = ["rated_torque" if self.options["direct_drive"] else "machine_rating", "generator_mass_user"]
        size_inputs = ["rotor_diameter", "generator_radius_user"]
        self.declare_partials("R_generator", size_inputs)
        self.declare_partials(["generator_mass", "generator_rotor_mass", "generator_stator_mass"], mass_inputs)
        self.declare_partials(
            ["generator_I", "generator_rotor_I", "generator_stator_I"], mass_inputs + size_inputs + ["L_generator"]
        )
        self.declare_partials("generator_efficiency", ["lss_rpm", "generator_efficiency_user"])

    def compute_partials(self, inputs, partials):
        direct = self.options["direct_drive"]
        mass, R, length = (inputs[k][0] for k in ("generator_mass_user", "generator_radius_user", "L_generator"))

        # Derivatives of the mass and the radius to the inputs that they come from
        source = "rated_torque" if direct else "machine_rating"
        dmass = {"generator_mass_user": 1.0, source: 0.0}
        if mass == 0.0:
            coeff, exponent = self.MASS[direct]
            x = inputs[source][0]
            mass = coeff * x**exponent
            dmass = {"generator_mass_user": 0.0, source: coeff * exponent * x ** (exponent - 1.0)}
        dR = {"generator_radius_user": 1.0, "rotor_diameter": 0.0}
        if R == 0.0:
            R = 0.5 * 0.015 * inputs["rotor_diameter"][0]
            dR = {"generator_radius_user": 0.0, "rotor_diameter": 0.5 * 0.015}

        per_mass = np.array([0.5 * R**2] + 2 * [(3 * R**2 + length**2) / 12.0])
        for part, share in (("generator_", 1.0), ("generator_rotor_", 0.5), ("generator_stator_", 0.5)):
            for wrt, d in dmass.items():
                partials[part + "mass", wrt] = share * d
                partials[part + "I", wrt] = share * d * per_mass
            for wrt, d in dR.items():
                partials[part + "I", wrt] = share * d * mass * R * np.array([1.0, 0.5, 0.5])
            partials[part + "I", "L_generator"] = share * mass * length / 6.0 * np.array([0.0, 1.0, 1.0])
        for wrt, d in dR.items():
            partials["R_generator", wrt] = d

        rpm, table = inputs["lss_rpm"], inputs["generator_efficiency_user"]
        n = len(rpm)
        rows = np.arange(n)
        d_rpm, d_table = np.zeros((n, n)), np.zeros((n, n, 2))
        if np.any(table):
            x, y = table.T
            eff = np.interp(rpm, x, y)
            k = np.clip(np.searchsorted(x, rpm, side="right") - 1, 0, n - 2)
            dx = np.where(x[k + 1] == x[k], 1.0, x[k + 1] - x[k])
            inside = (rpm >= x[0]) & (rpm <= x[-1])
            t = np.where(inside, (rpm - x[k]) / dx, rpm > x[-1])  # the ends of the table are held outside of it
            slope = np.where(inside, (y[k + 1] - y[k]) / dx, 0.0)
            d_rpm[rows, rows] = slope
            d_table[rows, k, 0], d_table[rows, k + 1, 0] = -slope * (1.0 - t), -slope * t
            d_table[rows, k, 1], d_table[rows, k + 1, 1] = 1.0 - t, t
        else:
            constant, linear, quadratic = self.LOSSES[direct]
            ratio = rpm / rpm[-1]
            eff = 1.0 - (constant / ratio + linear + quadratic * ratio)
            slope = (constant / ratio**2 - quadratic) / rpm[-1]
            d_rpm[rows, rows] = slope
            d_rpm[:, -1] -= slope * ratio
        above = (eff > 1e-3)[:, np.newaxis]
        partials["generator_efficiency", "lss_rpm"] = above * d_rpm
        partials["generator_efficiency", "generator_efficiency_user"] = above * d_table.reshape(n, -1)


# -------------------------------------------------------------------------------


class Electronics(ExplicitComponent):
    """
    Estimate mass of electronics based on rating, rotor diameter, and tower top diameter.
    Empirical only, no load analysis.

    Parameters
    ----------
    machine_rating : float, [kW]
        machine rating of the turbine
    rotor_diameter : float, [m]
        rotor diameter of turbine
    D_top : float, [m]
        Tower top outer diameter
    converter_mass_user : float, [kg]
        Override regular regression-based calculation of converter mass with this value
    transformer_mass_user : float, [kg]
        Override regular regression-based calculation of transformer mass with this value

    Returns
    -------
    converter_mass : float, [kg]
        overall component mass
    converter_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    converter_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    transformer_mass : float, [kg]
        overall component mass
    transformer_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    transformer_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass

    """

    def setup(self):
        self.add_input("machine_rating", 0.0, units="kW")
        self.add_input("rotor_diameter", 0.0, units="m")
        self.add_input("D_top", 0.0, units="m")
        self.add_input("converter_mass_user", 0.0, units="kg")
        self.add_input("transformer_mass_user", 0.0, units="kg")

        self.add_output("converter_mass", 0.0, units="kg")
        self.add_output("converter_cm", np.zeros(3), units="m")
        self.add_output("converter_I", np.zeros(3), units="kg*m**2")
        self.add_output("transformer_mass", 0.0, units="kg")
        self.add_output("transformer_cm", np.zeros(3), units="m")
        self.add_output("transformer_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs):
        # Unpack inputs
        rating = np.scalar(inputs["machine_rating"][0])
        D_rotor = np.scalar(inputs["rotor_diameter"][0])
        D_top = np.scalar(inputs["D_top"][0])
        m_conv_usr = np.scalar(inputs["converter_mass_user"][0])
        m_trans_usr = np.scalar(inputs["transformer_mass_user"][0])

        # Correlation based trends, assume box
        m_converter = (
            m_conv_usr if np.real(m_conv_usr) > 0.0 else 0.77875 * rating + 302.6
        )  # coeffs=1e-3*np.mean([740., 817.5]), np.mean([101.37, 503.83])
        m_transformer = m_trans_usr if np.real(m_trans_usr) > 0.0 else 1.915 * rating + 1910.0

        # CM location, just assume off to the side of the bedplate
        cm = np.zeros(3)
        sides = 0.015 * D_rotor
        cm[1] = 0.5 * D_top + 0.5 * sides
        cm[2] = 0.5 * sides

        # Outputs
        outputs["converter_mass"] = m_converter
        outputs["converter_cm"] = cm
        outputs["converter_I"] = (1.0 / 6.0) * m_converter * sides**2 * np.ones(3)

        outputs["transformer_mass"] = m_transformer
        outputs["transformer_cm"] = cm
        outputs["transformer_cm"][1] *= -1.0
        outputs["transformer_I"] = (1.0 / 6.0) * m_transformer * sides**2 * np.ones(3)

    def setup_partials(self):
        for k, side in (("converter", 1.0), ("transformer", -1.0)):
            self.declare_partials(k + "_mass", ["machine_rating", k + "_mass_user"])
            self.declare_partials(k + "_I", ["machine_rating", k + "_mass_user", "rotor_diameter"])
            self.declare_partials(k + "_cm", "D_top", rows=[1], cols=[0], val=0.5 * side)
            self.declare_partials(k + "_cm", "rotor_diameter", rows=[1, 2], cols=[0, 0], val=[0.0075 * side, 0.0075])

    def compute_partials(self, inputs, partials):
        rating, D_rotor = inputs["machine_rating"][0], inputs["rotor_diameter"][0]
        per_mass = (0.015 * D_rotor) ** 2 / 6.0
        for k, slope, offset in (("converter", 0.77875, 302.6), ("transformer", 1.915, 1910.0)):
            mass = inputs[k + "_mass_user"][0]
            user = mass > 0.0
            if not user:
                mass = slope * rating + offset
            for wrt, d in ((k + "_mass_user", float(user)), ("machine_rating", 0.0 if user else slope)):
                partials[k + "_mass", wrt] = d
                partials[k + "_I", wrt] = d * per_mass
            partials[k + "_I", "rotor_diameter"] = mass * 0.015**2 * D_rotor / 3.0


# ---------------------------------------------------------------------------------------------------------------


class YawSystem(ExplicitComponent):
    """
    Estimate mass of yaw system based on rotor diameter and tower top diameter.
    Empirical only, no load analysis.

    Parameters
    ----------
    rotor_diameter : float, [m]
        rotor diameter
    D_top : float, [m]
        Tower top outer diameter
    rho : float, [kg/m**3]
        material density
    yaw_mass_user : float, [kg]
        user override mass value

    Returns
    -------
    yaw_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    yaw_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass

    """

    def setup(self):
        # variables
        self.add_input("rotor_diameter", 0.0, units="m")
        self.add_input("D_top", 0.0, units="m")
        self.add_input("rho", 0.0, units="kg/m**3")
        self.add_input("yaw_system_mass_user", 0.0, units="kg")

        self.add_output("yaw_mass", 0.0, units="kg")
        self.add_output("yaw_cm", np.zeros(3), units="m")
        self.add_output("yaw_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs):
        # Unpack inputs
        D_rotor = np.scalar(inputs["rotor_diameter"][0])
        D_top = np.scalar(inputs["D_top"][0])
        rho = np.scalar(inputs["rho"][0])
        m_yaw_usr = np.scalar(inputs["yaw_system_mass_user"][0])

        # Estimate the number of yaw motors (borrowed from old DriveSE utilities)
        n_motors = 2 * np.ceil(D_rotor / 30.0) - 2

        # Assume same yaw motors as Vestas V80 for now: Bonfiglioli 709T2M
        m_motor = 190.0

        # Assume friction plate surface width is 1/10 the diameter and thickness scales with rotor diameter
        m_frictionPlate = rho * np.pi * D_top * (0.1 * D_top) * (1e-3 * D_rotor)

        # Total mass estimate
        outputs["yaw_mass"] = m_yaw_usr if np.real(m_yaw_usr) > 0.0 else m_frictionPlate + n_motors * m_motor

        # Assume cm is at tower top (cm=0,0,0) and mass is non-rotating (I=0,..), so leave at default value of 0s
        outputs["yaw_cm"] = np.zeros(3)
        outputs["yaw_I"] = np.zeros(3)

    def setup_partials(self):
        self.declare_partials("yaw_mass", "*")

    def compute_partials(self, inputs, partials):
        D_rotor, D_top, rho = (inputs[k][0] for k in ("rotor_diameter", "D_top", "rho"))
        user = inputs["yaw_system_mass_user"][0] > 0.0
        c = 0.0 if user else 1e-4 * np.pi  # the number of motors is a step function
        partials["yaw_mass", "yaw_system_mass_user"] = float(user)
        partials["yaw_mass", "rotor_diameter"] = c * rho * D_top**2
        partials["yaw_mass", "D_top"] = 2.0 * c * rho * D_top * D_rotor
        partials["yaw_mass", "rho"] = c * D_top**2 * D_rotor


# ---------------------------------------------------------------------------------------------------------------


class MiscNacelleComponents(ExplicitComponent):
    """
    Estimate mass properties of miscellaneous other ancillary components in the nacelle.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    machine_rating : float, [kW]
        machine rating of the turbine
    hvac_mass_coeff : float, [kg/kW]
        Regression-based scaling coefficient on machine rating to get HVAC system mass
    H_bedplate : float, [m]
        height of bedplate
    D_top : float, [m]
        Tower top outer diameter
    bedplate_mass : float, [kg]
        Bedplate mass
    bedplate_I : numpy array[6], [kg*m**2]
        Bedplate mass moment of inertia about base
    R_generator : float, [m]
        Generatour outer diameter
    overhang : float, [m]
        Overhang of rotor from tower along x-axis in yaw-aligned c.s.
    cm_generator : float, [m]
        Generator center of mass s-coordinate
    rho_fiberglass : float, [kg/m**3]
        material density of fiberglass
    platform_mass_user : float, [kg]
        user override mass value for platform
    cover_mass_user : float, [kg]
        user override mass value for cover

    Returns
    -------
    hvac_mass : float, [kg]
        component mass
    hvac_cm : float, [m]
        component center of mass
    hvac_I : numpy array[3], [kg*m**2]
        component mass moments of inertia
    platform_mass : float, [kg]
        component mass
    platform_cm : numpy array[3], [m]
        component center of mass
    platform_I : numpy array[3], [kg*m**2]
        component mass moments of inertia
    cover_length : float, [m]
        length of cover and outer nacelle
    cover_height : float, [m]
        height of cover and outer nacelle
    cover_width : float, [m]
        width of cover and outer nacelle
    cover_mass : float, [kg]
        component mass
    cover_cm : numpy array[3], [m]
        component center of mass
    cover_I : numpy array[3], [kg*m**2]
        component mass moments of inertia

    """

    def initialize(self):
        self.options.declare("direct_drive", default=True)

    def setup(self):
        self.add_discrete_input("upwind", True)
        self.add_input("machine_rating", 0.0, units="kW")
        self.add_input("hvac_mass_coeff", 0.025, units="kg/kW/m")
        self.add_input("H_bedplate", 0.0, units="m")
        self.add_input("D_top", 0.0, units="m")
        self.add_input("L_bedplate", 0.0, units="m")
        self.add_input("R_generator", 0.0, units="m")
        self.add_input("overhang", 0.0, units="m")
        self.add_input("bedplate_cm", np.zeros(3), units="m")
        self.add_input("hub_diameter", 0.0, units="m")
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("generator_cm", 0.0, units="m")
        self.add_input("rho_fiberglass", 0.0, units="kg/m**3")
        self.add_input("rho_castiron", 0.0, units="kg/m**3")
        self.add_input("platform_mass_user", 0.0, units="kg")
        self.add_input("cover_mass_user", 0.0, units="kg")

        self.add_output("hvac_mass", 0.0, units="kg")
        self.add_output("hvac_cm", 0.0, units="m")
        self.add_output("hvac_I", np.zeros(3), units="kg*m**2")
        self.add_output("platform_mass", 0.0, units="kg")
        self.add_output("platform_cm", np.zeros(3), units="m")
        self.add_output("platform_I", np.zeros(3), units="kg*m**2")
        self.add_output("cover_length", 0.0, units="m")
        self.add_output("cover_height", 0.0, units="m")
        self.add_output("cover_width", 0.0, units="m")
        self.add_output("cover_mass", 0.0, units="kg")
        self.add_output("cover_cm", np.zeros(3), units="m")
        self.add_output("cover_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Unpack inputs
        direct = self.options["direct_drive"]
        upwind = discrete_inputs["upwind"]
        rating = np.scalar(inputs["machine_rating"][0])
        coeff = np.scalar(inputs["hvac_mass_coeff"][0])
        H_bedplate = np.scalar(inputs["H_bedplate"][0])
        D_top = np.scalar(inputs["D_top"][0])
        L_bedplate = np.scalar(inputs["L_bedplate"][0])
        R_generator = np.scalar(inputs["R_generator"][0])
        overhang = np.scalar(inputs["overhang"][0])
        s_generator = np.scalar(inputs["generator_cm"][0])
        rho_fiberglass = np.scalar(inputs["rho_fiberglass"][0])
        rho_castiron = np.scalar(inputs["rho_castiron"][0])
        platform_mass_user = np.scalar(inputs["platform_mass_user"][0])
        cover_mass_user = np.scalar(inputs["cover_mass_user"][0])

        # For the nacelle cover, imagine a box from the bedplate to the hub in length and around the generator in width, height, with 10% margin in each dim
        # With direct drive it starts at the back of the tower top
        flange = overhang - 0.5 * inputs["hub_diameter"][0] * np.cos(np.deg2rad(inputs["tilt"][0]))
        L_cover = 1.1 * (flange + 0.5 * D_top) if direct else 1.1 * (overhang + D_top)
        W_cover = 1.1 * 2 * R_generator
        # A geared generator is above the bedplate
        H_cover = 1.1 * (R_generator + np.maximum(R_generator, H_bedplate) if direct else 2 * R_generator + H_bedplate)
        A_cover = 2 * (L_cover * W_cover + L_cover * H_cover + H_cover * W_cover)
        t_cover = 0.02
        m_cover = cover_mass_user if np.real(cover_mass_user) > 0.0 else A_cover * t_cover * rho_fiberglass
        # The bedplate of a geared machine ends behind the tower, at the generator, and so does the cover
        x_cover = 0.5 * (flange - 0.5 * D_top) if direct else 0.5 * (L_cover - L_bedplate)
        cm_cover = np.array([x_cover, 0.0, 0.5 * H_cover])
        I_cover = m_cover * box_inertia(L_cover, W_cover, H_cover)[0]
        if upwind:
            cm_cover[0] *= -1.0
        if not direct:
            cm_cover[0] += inputs["bedplate_cm"][0]
        outputs["cover_length"] = L_cover
        outputs["cover_height"] = H_cover
        outputs["cover_width"] = W_cover
        outputs["cover_mass"] = m_cover
        outputs["cover_cm"] = cm_cover
        outputs["cover_I"] = I_cover

        # Regression based estimate on HVAC mass
        m_hvac = coeff * rating * 2 * np.pi * (0.75 * R_generator)
        cm_hvac = s_generator
        I_hvac = m_hvac * (0.75 * R_generator) ** 2
        outputs["hvac_mass"] = m_hvac
        outputs["hvac_cm"] = cm_hvac
        outputs["hvac_I"] = I_hvac * np.array([1.0, 0.5, 0.5])

        # Platforms as a fraction of bedplate mass and bundling it to call it 'platforms'
        L_platform = 2 * D_top if direct else L_cover
        W_platform = 2 * D_top if direct else W_cover
        t_platform = 0.04
        m_platform = platform_mass_user if np.real(platform_mass_user) > 0.0 else L_platform * W_platform * t_platform * rho_castiron
        I_platform = (
            m_platform
            * np.array(
                [
                    t_platform**2 + W_platform**2,
                    t_platform**2 + L_platform**2,
                    W_platform**2 + L_platform**2,
                ]
            )
            / 12.0
        )
        outputs["platform_mass"] = m_platform
        # The platform of a geared machine is on top of the I-beams, inside of the cover
        outputs["platform_cm"] = np.zeros(3) if direct else np.array([cm_cover[0], 0.0, H_bedplate])
        outputs["platform_I"] = I_platform

    def setup_partials(self):
        direct = self.options["direct_drive"]
        length = ["overhang", "D_top"] + (["hub_diameter", "tilt"] if direct else [])
        size = length + ["R_generator", "H_bedplate"]
        self.declare_partials("cover_length", length)
        self.declare_partials("cover_width", "R_generator", val=2.2)
        self.declare_partials("cover_height", ["R_generator", "H_bedplate"])
        self.declare_partials(["cover_mass", "cover_I"], size + ["rho_fiberglass", "cover_mass_user"])
        self.declare_partials(["cover_cm"] if direct else ["cover_cm", "platform_cm"], size + ([] if direct else ["L_bedplate"]))

        if not direct:
            self.declare_partials(["cover_cm", "platform_cm"], "bedplate_cm", rows=[0], cols=[0], val=1.0)

        self.declare_partials("hvac_cm", "generator_cm", val=1.0)
        self.declare_partials(["hvac_mass", "hvac_I"], ["machine_rating", "hvac_mass_coeff", "R_generator"])

        size = ["D_top"] if direct else ["overhang", "D_top", "R_generator"]
        self.declare_partials(["platform_mass", "platform_I"], size + ["rho_castiron", "platform_mass_user"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        direct = self.options["direct_drive"]
        R, H_bedplate, D_top, overhang = (inputs[k][0] for k in ("R_generator", "H_bedplate", "D_top", "overhang"))
        rho_cover, rho_platform = inputs["rho_fiberglass"][0], inputs["rho_castiron"][0]

        # Length, width and height of the cover and their derivatives
        if direct:
            D_hub, tilt = inputs["hub_diameter"][0], np.deg2rad(inputs["tilt"][0])
            dflange = {"overhang": 1.0, "hub_diameter": -0.5 * np.cos(tilt), "tilt": 0.5 * D_hub * np.deg2rad(np.sin(tilt))}
            L = 1.1 * (overhang - 0.5 * D_hub * np.cos(tilt) + 0.5 * D_top)
            dlength = {**dflange, "D_top": 0.5}
        else:
            L = 1.1 * (overhang + D_top)
            dlength = {"overhang": 1.0, "D_top": 1.0}
        W, H = 2.2 * R, 1.1 * (R + np.maximum(R, H_bedplate))
        if not direct:
            H = 1.1 * (2.0 * R + H_bedplate)
        wide = 0.5 * (1.0 + np.sign(R - H_bedplate))  # 1 where the generator is higher than the bedplate
        size = {k: np.array([1.1 * d, 0.0, 0.0]) for k, d in dlength.items()}
        for wrt, d in dlength.items():
            partials["cover_length", wrt] = 1.1 * d
        size["R_generator"] = np.array([0.0, 2.2, 1.1 * (1.0 + wide)])
        size["H_bedplate"] = np.array([0.0, 0.0, 1.1 * (1.0 - wide)])
        if not direct:
            size["R_generator"][2], size["H_bedplate"][2] = 2.2, 1.1
        for wrt in ("R_generator", "H_bedplate"):
            partials["cover_height", wrt] = size[wrt][2]

        # Cover
        t = 0.02
        mass = inputs["cover_mass_user"][0]
        user = mass > 0.0
        area = 2.0 * (L * W + L * H + H * W)
        dmass = np.zeros(3) if user else 2.0 * t * rho_cover * np.array([W + H, L + H, L + W])
        if not user:
            mass = area * t * rho_cover
        per_mass, dper_mass = box_inertia(L, W, H)
        for wrt, d in size.items():
            partials["cover_mass", wrt] = dmass @ d
            partials["cover_I", wrt] = (dmass @ d) * per_mass + mass * dper_mass @ d
        for wrt, d in (("cover_mass_user", float(user)), ("rho_fiberglass", 0.0 if user else area * t)):
            partials["cover_mass", wrt] = d
            partials["cover_I", wrt] = d * per_mass
        ahead = -0.5 if discrete_inputs["upwind"] else 0.5
        cm = {k: np.array([ahead * d[0], 0.0, 0.5 * d[2]]) for k, d in size.items()}
        if direct:
            for wrt, d in {**dflange, "D_top": -0.5}.items():
                cm[wrt] = np.array([ahead * d, 0.0, 0.0])
        else:
            cm["L_bedplate"] = np.array([-ahead, 0.0, 0.0])
        for wrt, d in cm.items():
            partials["cover_cm", wrt] = d
            if not direct:
                partials["platform_cm", wrt] = np.array([d[0], 0.0, float(wrt == "H_bedplate")])

        # HVAC
        rating, coeff = inputs["machine_rating"][0], inputs["hvac_mass_coeff"][0]
        c = 2.0 * np.pi * 0.75
        per_mass = (0.75 * R) ** 2 * np.array([1.0, 0.5, 0.5])
        for wrt, d in (("machine_rating", c * coeff * R), ("hvac_mass_coeff", c * rating * R), ("R_generator", c * coeff * rating)):
            partials["hvac_mass", wrt] = d
            partials["hvac_I", wrt] = d * per_mass * (3.0 if wrt == "R_generator" else 1.0)  # mass and square of the radius

        # Platforms
        t = 0.04
        if direct:
            L = W = 2.0 * D_top
            size = {"D_top": np.array([2.0, 2.0])}
        else:
            size = {k: size[k][:2] for k in ("overhang", "D_top", "R_generator")}
        mass = inputs["platform_mass_user"][0]
        user = mass > 0.0
        dmass = np.zeros(2) if user else t * rho_platform * np.array([W, L])
        if not user:
            mass = L * W * t * rho_platform
        per_mass = np.array([t**2 + W**2, t**2 + L**2, W**2 + L**2]) / 12.0
        dper_mass = np.array([[0.0, W], [L, 0.0], [L, W]]) / 6.0
        for wrt, d in size.items():
            partials["platform_mass", wrt] = dmass @ d
            partials["platform_I", wrt] = (dmass @ d) * per_mass + mass * dper_mass @ d
        for wrt, d in (("platform_mass_user", float(user)), ("rho_castiron", 0.0 if user else L * W * t)):
            partials["platform_mass", wrt] = d
            partials["platform_I", wrt] = d * per_mass


# --------------------------------------------
class NacelleSystemAdder(ExplicitComponent):  # added to drive to include electronics
    """
    The Nacelle class is used to represent the overall nacelle of a wind turbine.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    uptower : boolean
        Power electronics are placed in the nacelle at the tower top
    tilt : float, [deg]
        Shaft tilt
    mb1_mass : float, [kg]
        component mass
    mb1_cm : float, [m]
        component CM
    mb1_I : numpy array[3], [kg*m**2]
        component I
    mb2_mass : float, [kg]
        component mass
    mb2_cm : float, [m]
        component CM
    mb2_I : numpy array[3], [kg*m**2]
        component I
    gearbox_mass : float, [kg]
        component mass
    gearbox_cm : numpy array[3], [m]
        component CM
    gearbox_I : numpy array[3], [kg*m**2]
        component I
    hss_mass : float, [kg]
        component mass
    hss_cm : float, [m]
        component CM
    hss_I : numpy array[3], [kg*m**2]
        component I
    brake_mass : float, [kg]
        component mass
    brake_cm : float, [m]
        component CM
    brake_I : numpy array[3], [kg*m**2]
        component I
    generator_mass : float, [kg]
        component mass
    generator_cm : float, [m]
        component CM
    generator_I : numpy array[3], [kg*m**2]
        component I
    nose_mass : float, [kg]
        Nose mass
    nose_cm : float, [m]
        Nose center of mass along nose axis from bedplate
    nose_I : numpy array[3], [kg*m**2]
        Nose moment of inertia around cm in axial (hub-aligned) c.s.
    lss_mass : float, [kg]
        LSS mass
    lss_cm : float, [m]
        LSS center of mass along shaft axis from bedplate
    lss_I : numpy array[3], [kg*m**2]
        LSS moment of inertia around cm in axial (hub-aligned) c.s.
    converter_mass : float, [kg]
        overall component mass
    converter_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    converter_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    transformer_mass : float, [kg]
        overall component mass
    transformer_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    transformer_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    yaw_mass : float, [kg]
        overall component mass
    yaw_cm : numpy array[3], [m]
        center of mass of the component in [x,y,z] for an arbitrary coordinate system
    yaw_I : numpy array[3], [kg*m**2]
        moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    bedplate_mass : float, [kg]
        component mass
    bedplate_cm : numpy array[3], [m]
        component CM
    bedplate_I : numpy array[6], [kg*m**2]
        component I
    hvac_mass : float, [kg]
        component mass
    hvac_cm : float, [m]
        component center of mass
    hvac_I : numpy array[3], [kg*m**2]
        component mass moments of inertia
    platform_mass : float, [kg]
        component mass
    platform_cm : numpy array[3], [m]
        component center of mass
    platform_I : numpy array[3], [kg*m**2]
        component mass moments of inertia
    cover_mass : float, [kg]
        component mass
    cover_cm : numpy array[3], [m]
        component center of mass
    cover_I : numpy array[3], [kg*m**2]
        component mass moments of inertia

    Returns
    -------
    shaft_start : numpy array[3], [m]
        coordinate of start of shaft relative to tower top
    other_mass : float, [kg]
        mass of high speed shaft, hvac, main frame, yaw, cover, and electronics
    mean_bearing_mass : float, [kg]
        average mass of all bearings (currently 2) for summary mass and cost calculations
    total_bedplate_mass : float, [kg]
        bedplate and nose mass for summary mass and cost calculations
    above_yaw_mass : float, [kg]
       overall nacelle mass excluding yaw
    nacelle_mass : float, [kg]
        overall nacelle mass including yaw
    nacelle_cm : numpy array[3], [m]
        coordinates of the center of mass of the nacelle (including yaw) in tower top coordinate system [x,y,z]
    above_yaw_cm : numpy array[3], [m]
        coordinates of the center of mass of the nacelle (excluding yaw) in tower top coordinate system [x,y,z]
    nacelle_I : numpy array[6], [kg*m**2]
        moments of inertia for the nacelle (including yaw) [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] around its center of mass
    nacelle_I_TT : numpy array[6], [kg*m**2]
        moments of inertia for the nacelle (including yaw) [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] around the tower top
    above_yaw_I : numpy array[6], [kg*m**2]
        moments of inertia for the nacelle (excluding yaw) [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] around its center of mass
    above_yaw_I_TT : numpy array[6], [kg*m**2]
        moments of inertia for the nacelle (excluding yaw) [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] around the tower top
    """

    # Parts above the yaw system, the last two only if they are uptower
    PARTS = ["mb1", "mb2", "lss", "hss", "brake", "gearbox", "generator", "hvac", "nose", "bedplate", "platform", "cover"]
    PARTS += ["transformer", "converter"]

    def initialize(self):
        self.options.declare("direct_drive", default=True)

    def setup(self):
        self.add_discrete_input("upwind", True)
        self.add_discrete_input("uptower", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("mb1_mass", 0.0, units="kg")
        self.add_input("mb1_cm", 0.0, units="m")
        self.add_input("mb1_I", np.zeros(3), units="kg*m**2")
        self.add_input("mb2_mass", 0.0, units="kg")
        self.add_input("mb2_cm", 0.0, units="m")
        self.add_input("mb2_I", np.zeros(3), units="kg*m**2")
        self.add_input("gearbox_mass", 0.0, units="kg")
        self.add_input("gearbox_cm", 0.0, units="m")
        self.add_input("gearbox_I", np.zeros(3), units="kg*m**2")
        self.add_input("hss_mass", 0.0, units="kg")
        self.add_input("hss_cm", 0.0, units="m")
        self.add_input("hss_I", np.zeros(3), units="kg*m**2")
        self.add_input("brake_mass", 0.0, units="kg")
        self.add_input("brake_cm", 0.0, units="m")
        self.add_input("brake_I", np.zeros(3), units="kg*m**2")
        self.add_input("generator_mass", 0.0, units="kg")
        self.add_input("generator_rotor_mass", val=0.0, units="kg")
        self.add_input("generator_stator_mass", val=0.0, units="kg")
        self.add_input("generator_cm", 0.0, units="m")
        self.add_input("generator_I", np.zeros(3), units="kg*m**2")
        self.add_input("generator_rotor_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("generator_stator_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("nose_mass", val=0.0, units="kg")
        self.add_input("nose_cm", val=0.0, units="m")
        self.add_input("nose_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("lss_mass", val=0.0, units="kg")
        self.add_input("lss_cm", val=0.0, units="m")
        self.add_input("lss_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("converter_mass", 0.0, units="kg")
        self.add_input("converter_cm", np.zeros(3), units="m")
        self.add_input("converter_I", np.zeros(3), units="kg*m**2")
        self.add_input("transformer_mass", 0.0, units="kg")
        self.add_input("transformer_cm", np.zeros(3), units="m")
        self.add_input("transformer_I", np.zeros(3), units="kg*m**2")
        self.add_input("yaw_mass", 0.0, units="kg")
        self.add_input("yaw_cm", np.zeros(3), units="m")
        self.add_input("yaw_I", np.zeros(3), units="kg*m**2")
        self.add_input("bedplate_mass", 0.0, units="kg")
        self.add_input("bedplate_cm", np.zeros(3), units="m")
        self.add_input("bedplate_I", np.zeros(6), units="kg*m**2")
        self.add_input("hvac_mass", 0.0, units="kg")
        self.add_input("hvac_cm", 0.0, units="m")
        self.add_input("hvac_I", np.zeros(3), units="kg*m**2")
        self.add_input("platform_mass", 0.0, units="kg")
        self.add_input("platform_cm", np.zeros(3), units="m")
        self.add_input("platform_I", np.zeros(3), units="kg*m**2")
        self.add_input("cover_mass", 0.0, units="kg")
        self.add_input("cover_cm", np.zeros(3), units="m")
        self.add_input("cover_I", np.zeros(3), units="kg*m**2")
        self.add_input("x_bedplate", val=np.zeros(12), units="m")
        self.add_input("above_yaw_mass_user", 0.0, units="kg")
        self.add_input("above_yaw_cm_user", np.zeros(3), units="m")
        self.add_input("above_yaw_I_user", np.zeros(6), units="kg*m**2")
        self.add_input("shaft_height", 0.0, units="m")


        self.add_output("shaft_start", np.zeros(3), units="m")
        self.add_output("other_mass", 0.0, units="kg")
        self.add_output("mean_bearing_mass", 0.0, units="kg")
        self.add_output("total_bedplate_mass", 0.0, units="kg")
        self.add_output("nacelle_mass", 0.0, units="kg")
        self.add_output("above_yaw_mass", 0.0, units="kg")
        self.add_output("nacelle_cm", np.zeros(3), units="m")
        self.add_output("above_yaw_cm", np.zeros(3), units="m")
        self.add_output("nacelle_I", np.zeros(6), units="kg*m**2")
        self.add_output("nacelle_I_TT", np.zeros(6), units="kg*m**2")
        self.add_output("above_yaw_I", np.zeros(6), units="kg*m**2")
        self.add_output("above_yaw_I_TT", np.zeros(6), units="kg*m**2")

        self._mass_table = None

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = np.scalar(np.deg2rad(inputs["tilt"][0]))

        components = [
            "mb1",
            "mb2",
            "lss",
            "hss",
            "brake",
            "gearbox",
            "generator_rotor",
            "generator_stator",
            "generator",
            "hvac",
            "nose",
            "bedplate",
            "platform",
            "cover",
        ]
        if discrete_inputs["uptower"]:
            components.extend(["transformer", "converter"])

        # Mass and CofM summaries first because will need them for I later
        m_nac = 0.0
        cm_nac = np.zeros(3)
        shaft0 = np.zeros(3)
        shaft0[-1] += inputs["shaft_height"][0]
        if self.options["direct_drive"]:
            shaft0[0] += inputs["x_bedplate"][-1]
        outputs["shaft_start"] = shaft0

        for k in components:
            if k in ["generator_rotor", "generator_stator"]:
                continue
            m_i = inputs[k + "_mass"]
            cm_i = inputs[k + "_cm"]

            # If cm is (x,y,z) then it is already in tower-top c.s.  If it is a scalar, it is in distance from tower and we have to convert
            if len(cm_i) == 1:
                cm_i = shaft0 + cm_i * np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])

            m_nac += m_i
            cm_nac += m_i * cm_i

        # Complete CofM calculation
        cm_nac /= m_nac

        # Now find total I about nacelle CofM
        I_nac = np.zeros(6)
        m_list = np.zeros((len(components) + 3,))
        cm_list = np.zeros((len(components) + 3, 3))
        I_cm_list = np.zeros((len(components) + 3, 6))
        I_TT_list = np.zeros((len(components) + 3, 6))
        for ic, c in enumerate(components):
            m_i = np.scalar(inputs[c + "_mass"][0])
            cm_i = inputs["generator_cm"] if c.find("generator") >= 0 else inputs[c + "_cm"]
            I_i = inputs[c + "_I"]

            # Rotate MofI if in hub c.s.
            if len(cm_i) == 1:
                cm_i = shaft0 + cm_i * np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])
                I_i = util.rotateI(I_i, -Cup * tilt, axis="y")
            else:
                I_i = np.r_[I_i, np.zeros(3)]

            r = cm_i - cm_nac
            if not c in ["generator_rotor", "generator_stator"]:
                I_add = util.assembleI(I_i) + m_i * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
                I_add = util.unassembleI(I_add)
                I_nac += I_add

            # Record mass, cm, and I for output table
            m_list[ic] = m_i
            cm_list[ic, :] = cm_i
            I_TT_list[ic, :] = util.unassembleI(
                util.assembleI(I_i) + m_i * (np.dot(cm_i, cm_i) * np.eye(3) - np.outer(cm_i, cm_i))
            )
            I_i = inputs[c + "_I"]
            I_cm_list[ic, :] = I_i if I_i.size == 6 else np.r_[I_i, np.zeros(3)]

        m_nac_usr = np.scalar(inputs["above_yaw_mass_user"][0])
        coeff = 1.0 if np.real(m_nac_usr) == 0.0 else m_nac_usr / m_nac
        m_nac *= coeff
        I_nac *= coeff
        if np.any(np.real(inputs["above_yaw_I_user"])):
            I_nac = inputs["above_yaw_I_user"].copy()
        outputs["above_yaw_mass"] = copy.copy(m_nac)
        R = cm_nac.copy()
        outputs["above_yaw_cm"] = inputs["above_yaw_cm_user"] if np.any(np.real(inputs["above_yaw_cm_user"])) else R
        outputs["above_yaw_I"] = I_nac.copy()
        R = outputs["above_yaw_cm"]
        parallel_axis = m_nac * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        outputs["above_yaw_I_TT"] = util.unassembleI(util.assembleI(I_nac) + parallel_axis)

        m_nac += inputs["yaw_mass"]
        cm_nac = (outputs["above_yaw_mass"] * outputs["above_yaw_cm"] + inputs["yaw_cm"] * inputs["yaw_mass"]) / m_nac
        r = inputs["yaw_cm"] - cm_nac
        I_add = util.assembleI(np.r_[inputs["yaw_I"], np.zeros(3)]) + inputs["yaw_mass"] * (
            np.dot(r, r) * np.eye(3) - np.outer(r, r)
        )
        # The inertia above the yaw system is about its own center of mass and has to be moved to that of the nacelle
        r = outputs["above_yaw_cm"] - cm_nac
        I_add = I_add + outputs["above_yaw_mass"] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        I_add = util.unassembleI(I_add)
        I_nac += I_add

        outputs["nacelle_mass"] = m_nac
        outputs["nacelle_cm"] = cm_nac
        outputs["nacelle_I"] = I_nac

        # Find nacelle MoI about tower top
        R = cm_nac
        parallel_axis = m_nac * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        outputs["nacelle_I_TT"] = util.unassembleI(util.assembleI(I_nac) + parallel_axis)

        # Store other misc outputs
        outputs["other_mass"] = inputs["hvac_mass"] + inputs["platform_mass"] + inputs["cover_mass"] + inputs["yaw_mass"]
        if discrete_inputs["uptower"]:
            outputs["other_mass"] += inputs["converter_mass"] + inputs["transformer_mass"]
        outputs["mean_bearing_mass"] = 0.5 * (inputs["mb1_mass"] + inputs["mb2_mass"])
        outputs["total_bedplate_mass"] = inputs["nose_mass"] + inputs["bedplate_mass"]

        # Wrap up nacelle mass table
        components.append("Above_yaw")
        m_list[-3] = outputs["above_yaw_mass"][0]
        cm_list[-3, :] = outputs["above_yaw_cm"]
        I_cm_list[-3, :] = outputs["above_yaw_I"]
        I_TT_list[-3, :] = outputs["above_yaw_I_TT"]
        components.append("yaw")
        m_list[-2] = inputs["yaw_mass"][0]
        cm_list[-2, :] = inputs["yaw_cm"]
        I_cm_list[-2, :] = I_TT_list[-2, :] = np.r_[inputs["yaw_I"], np.zeros(3)]
        components.append("nacelle")
        m_list[-1] = m_nac[0]
        cm_list[-1, :] = cm_nac
        I_cm_list[-1, :] = I_nac
        I_TT_list[-1, :] = outputs["nacelle_I_TT"]
        self._mass_table = pd.DataFrame()
        self._mass_table["Component"] = components
        self._mass_table["Mass"] = m_list
        self._mass_table["CoM_TT_x"] = cm_list[:, 0]
        self._mass_table["CoM_TT_y"] = cm_list[:, 1]
        self._mass_table["CoM_TT_z"] = cm_list[:, 2]
        self._mass_table["MoI_CoM_xx"] = I_cm_list[:, 0]
        self._mass_table["MoI_CoM_yy"] = I_cm_list[:, 1]
        self._mass_table["MoI_CoM_zz"] = I_cm_list[:, 2]
        self._mass_table["MoI_CoM_xy"] = I_cm_list[:, 3]
        self._mass_table["MoI_CoM_xz"] = I_cm_list[:, 4]
        self._mass_table["MoI_CoM_yz"] = I_cm_list[:, 5]
        self._mass_table["MoI_TT_xx"] = I_TT_list[:, 0]
        self._mass_table["MoI_TT_yy"] = I_TT_list[:, 1]
        self._mass_table["MoI_TT_zz"] = I_TT_list[:, 2]
        self._mass_table["MoI_TT_xy"] = I_TT_list[:, 3]
        self._mass_table["MoI_TT_xz"] = I_TT_list[:, 4]
        self._mass_table["MoI_TT_yz"] = I_TT_list[:, 5]
        self._mass_table.set_index("Component", inplace=True)
        #print(self._mass_table[["Mass","CoM_TT_x"]])

    def setup_partials(self):
        self.declare_partials("shaft_start", "shaft_height", rows=[2], cols=[0], val=1.0)
        if self.options["direct_drive"]:
            self.declare_partials("shaft_start", "x_bedplate", rows=[0], cols=[11], val=1.0)
        for k in ("hvac", "platform", "cover", "yaw"):
            self.declare_partials("other_mass", k + "_mass", val=1.0)
        self.declare_partials("other_mass", ["converter_mass", "transformer_mass"])
        self.declare_partials("mean_bearing_mass", ["mb1_mass", "mb2_mass"], val=0.5)
        self.declare_partials("total_bedplate_mass", ["nose_mass", "bedplate_mass"], val=1.0)

        # The masses of the generator rotor and stator are only for the table
        masses = [k + "_mass" for k in self.PARTS]
        places = [k + "_cm" for k in self.PARTS] + ["tilt", "shaft_height"]
        if self.options["direct_drive"]:
            places.append("x_bedplate")
        inertias = [k + "_I" for k in self.PARTS]
        user = ["above_yaw_mass_user", "above_yaw_cm_user", "above_yaw_I_user"]
        self._wrt = {
            "above_yaw_mass": masses + user[:1],
            "above_yaw_cm": masses + places + user[1:2],
            "above_yaw_I": masses + places + inertias + user[::2],
            "above_yaw_I_TT": masses + places + inertias + user,
            "nacelle_mass": masses + user[:1] + ["yaw_mass"],
            "nacelle_cm": masses + places + user[:2] + ["yaw_mass", "yaw_cm"],
            "nacelle_I": masses + places + inertias + user + ["yaw_mass", "yaw_cm", "yaw_I"],
            "nacelle_I_TT": masses + places + inertias + user + ["yaw_mass", "yaw_cm", "yaw_I"],
        }
        for of, wrt in self._wrt.items():
            self.declare_partials(of, wrt)

    def compute_partials(self, inputs, partials, discrete_inputs):
        # All derivatives are kept as matrices with a column for each number in the inputs
        cols, n = {}, 0
        for k in self._wrt["nacelle_I"]:
            cols[k] = slice(n, n + inputs[k].size)
            n += inputs[k].size

        def unit(name):
            d = np.zeros((inputs[name].size, n))
            d[:, cols[name]] = np.eye(inputs[name].size)
            return d

        for k in ("converter_mass", "transformer_mass"):
            partials["other_mass", k] = float(discrete_inputs["uptower"])

        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = inputs["tilt"][0] * DEG
        axis = np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])
        daxis = DEG * np.array([-Cup * np.sin(tilt), 0.0, np.cos(tilt)])
        turn, dturn = rotation_y(-Cup * tilt)
        turn, dturn = turn[:, :3], -Cup * DEG * dturn[:, :3]

        shaft0, dshaft0 = np.zeros(3), np.zeros((3, n))
        shaft0[2] = inputs["shaft_height"][0]
        dshaft0[2] = unit("shaft_height")
        if self.options["direct_drive"]:
            shaft0[0] = inputs["x_bedplate"][-1]
            dshaft0[0] = unit("x_bedplate")[-1]

        # Center of mass of all parts
        parts = []
        m, dm = 0.0, np.zeros(n)
        cm, dcm = np.zeros(3), np.zeros((3, n))
        for k in self.PARTS if discrete_inputs["uptower"] else self.PARTS[:-2]:
            m_i, dm_i = inputs[k + "_mass"][0], unit(k + "_mass")[0]
            r, dr = inputs[k + "_cm"], unit(k + "_cm")
            I = inputs[k + "_I"]
            dI = np.zeros((6, n))
            if len(r) == 1:  # on the shaft
                dr = dshaft0 + np.outer(axis, dr)
                dr[:, cols["tilt"]] += r * daxis[:, np.newaxis]
                r = shaft0 + r * axis
                dI[:, cols[k + "_I"]] = turn
                dI[:, cols["tilt"]] = (dturn @ I)[:, np.newaxis]
                I = turn @ I
            else:
                dI[: len(I)] = unit(k + "_I")
                I = np.r_[I, np.zeros(6 - len(I))]
            m, dm = m + m_i, dm + dm_i
            cm, dcm = cm + m_i * r, dcm + m_i * dr + np.outer(r, dm_i)
            parts.append((m_i, dm_i, r, dr, I, dI))
        cm = cm / m
        dcm = (dcm - np.outer(cm, dm)) / m

        # Inertia about it, which is stationary for changes of the center itself
        I, dI = np.zeros(6), np.zeros((6, n))
        for m_i, dm_i, r, dr, I_i, dI_i in parts:
            J, dJ = point_inertia(r - cm)
            I += I_i + m_i * J
            dI += dI_i + np.outer(J, dm_i) + m_i * dJ @ dr

        m_user = inputs["above_yaw_mass_user"][0]
        if m_user != 0.0:
            dscale = (unit("above_yaw_mass_user")[0] - m_user / m * dm) / m
            I, dI = m_user / m * I, m_user / m * dI + np.outer(I, dscale)
            m, dm = m_user, unit("above_yaw_mass_user")[0]
        if np.any(inputs["above_yaw_I_user"]):
            I, dI = inputs["above_yaw_I_user"], unit("above_yaw_I_user")

        def about_tower_top(m, dm, r, dr, dI):
            J, dJ = point_inertia(r)
            return dI + np.outer(J, dm) + m * dJ @ dr

        if np.any(inputs["above_yaw_cm_user"]):
            cm, dcm = inputs["above_yaw_cm_user"], unit("above_yaw_cm_user")
        out = {"above_yaw_mass": dm[np.newaxis], "above_yaw_cm": dcm, "above_yaw_I": dI}
        out["above_yaw_I_TT"] = about_tower_top(m, dm, cm, dcm, dI)

        # Add the yaw system
        m_yaw, dm_yaw = inputs["yaw_mass"][0], unit("yaw_mass")[0]
        r, dr = inputs["yaw_cm"], unit("yaw_cm")
        m_nac, dm_nac = m + m_yaw, dm + dm_yaw
        cm_nac = (m * cm + m_yaw * r) / m_nac
        dcm_nac = (m * dcm + np.outer(cm, dm) + m_yaw * dr + np.outer(r, dm_yaw) - np.outer(cm_nac, dm_nac)) / m_nac
        for m_i, dm_i, r_i, dr_i in ((m, dm, cm, dcm), (m_yaw, dm_yaw, r, dr)):
            J, dJ = point_inertia(r_i - cm_nac)
            dI = dI + np.outer(J, dm_i) + m_i * dJ @ (dr_i - dcm_nac)
        dI[:3] += unit("yaw_I")
        out["nacelle_mass"], out["nacelle_cm"], out["nacelle_I"] = dm_nac[np.newaxis], dcm_nac, dI
        out["nacelle_I_TT"] = about_tower_top(m_nac, dm_nac, cm_nac, dcm_nac, dI)

        for of, wrt in self._wrt.items():
            for k in wrt:
                partials[of, k] = out[of][:, cols[k]]


# --------------------------------------------


class RNA_Adder(ExplicitComponent):
    """
    Compute mass and moments of inertia for RNA system.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    tilt : float, [deg]
        Shaft tilt
    s_hub : float, [m]
        Position of the hub flange along the shaft, from the start of the shaft
    hub_diameter : float, [m]
        Hub diameter; the axes of the blades meet in the center of the hub
    shaft_start : numpy array[3], [m]
        coordinate of start of shaft relative to tower top
    blades_mass : float, [kg]
        Mass of all blades
    hub_system_mass : float, [kg]
        Mass of hub system (hub + spinner + pitch)
    nacelle_mass : float, [kg]
        Mass of nacelle system
    blades_cm : float, [m]
        Center of mass for all blades from blade attachment centerpoint in hub c.s.
    hub_system_cm : float, [m]
        Hub center of mass from hub flange in hub c.s.
    nacelle_cm : numpy array[3], [m]
        Nacelle center of mass relative to tower top in yaw-aligned c.s.
    blades_I : numpy array[6], [kg*m**2]
        Mass moments of inertia of all blades about their center of mass, in hub c.s.
    hub_system_I : numpy array[6], [kg*m**2]
        Mass moments of inertia of hub system about its CofM
    nacelle_I_TT : numpy array[6], [kg*m**2]
        Mass moments of inertia of nacelle about the tower top

    Returns
    -------
    rotor_mass : float, [kg]
        Mass of blades and hub system
    rna_mass : float, [kg]
        Total RNA mass
    rna_cm : numpy array[3], [m]
        RNA center of mass relative to tower top in yaw-aligned c.s.
    rna_I_TT : numpy array[6], [kg*m**2]
        Mass moments of inertia of RNA about tower top in yaw-aligned coordinate system
    """

    def setup(self):
        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("s_hub", 0.0, units="m")
        self.add_input("hub_diameter", 0.0, units="m")
        self.add_input("shaft_start", np.zeros(3), units="m")
        self.add_input("blades_mass", 0.0, units="kg")
        self.add_input("hub_system_mass", 0.0, units="kg")
        self.add_input("nacelle_mass", 0.0, units="kg")
        self.add_input("blades_cm", 0.0, units="m")
        self.add_input("hub_system_cm", 0.0, units="m")
        self.add_input("nacelle_cm", np.zeros(3), units="m")
        self.add_input("blades_I", np.zeros(6), units="kg*m**2")
        self.add_input("hub_system_I", np.zeros(6), units="kg*m**2")
        self.add_input("nacelle_I_TT", np.zeros(6), units="kg*m**2")

        self.add_output("rotor_mass", 0.0, units="kg")
        self.add_output("rna_mass", 0.0, units="kg")
        self.add_output("rna_cm", np.zeros(3), units="m")
        self.add_output("rna_I_TT", np.zeros(6), units="kg*m**2")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = np.scalar(np.deg2rad(inputs["tilt"][0]))

        hub_mass = inputs["hub_system_mass"]
        blades_mass = inputs["blades_mass"]
        nac_mass = inputs["nacelle_mass"]

        # rna mass
        outputs["rotor_mass"] = rotor_mass = hub_mass + blades_mass
        outputs["rna_mass"] = rotor_mass + nac_mass

        # rna cm
        shaft0 = inputs["shaft_start"]
        hub_cm_in = inputs["hub_system_cm"]
        blades_cm_in = inputs["blades_cm"]
        s_hub = inputs["s_hub"]
        cm_array = np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])
        hub_cm = shaft0 + (s_hub + hub_cm_in) * cm_array
        blades_cm = shaft0 + (s_hub + 0.5 * inputs["hub_diameter"] + blades_cm_in) * cm_array
        outputs["rna_cm"] = (hub_mass * hub_cm +
                             blades_mass * blades_cm +
                             nac_mass * inputs["nacelle_cm"]) / outputs["rna_mass"]

        # rna I
        hub_I = util.assembleI(util.rotateI(inputs["hub_system_I"], -Cup * tilt, axis="y"))
        blades_I = util.assembleI(util.rotateI(inputs["blades_I"], -Cup * tilt, axis="y"))
        nac_I_TT = util.assembleI(inputs["nacelle_I_TT"])

        R = hub_cm
        hub_I_TT = hub_I + hub_mass * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        R = blades_cm
        blades_I_TT = blades_I + blades_mass * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        outputs["rna_I_TT"] = util.unassembleI(hub_I_TT + blades_I_TT + nac_I_TT)

    def setup_partials(self):
        masses = ["blades_mass", "hub_system_mass", "nacelle_mass"]
        places = ["tilt", "s_hub", "hub_system_cm", "hub_diameter", "blades_cm", "shaft_start"]
        self.declare_partials("rotor_mass", masses[:2], val=1.0)
        self.declare_partials("rna_mass", masses, val=1.0)
        self.declare_partials("rna_cm", masses + places)
        self.declare_partials("rna_cm", "nacelle_cm", rows=np.arange(3), cols=np.arange(3))
        self.declare_partials("rna_I_TT", masses[:2] + places + ["blades_I", "hub_system_I"])
        self.declare_partials("rna_I_TT", "nacelle_I_TT", rows=np.arange(6), cols=np.arange(6), val=1.0)

    def compute_partials(self, inputs, partials, discrete_inputs):
        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = inputs["tilt"][0] * DEG
        axis = np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])
        daxis = DEG * np.array([-Cup * np.sin(tilt), 0.0, np.cos(tilt)])
        m_hub, m_blades, m_nac = (inputs[k][0] for k in ("hub_system_mass", "blades_mass", "nacelle_mass"))
        m = m_hub + m_blades + m_nac

        s_hub = inputs["s_hub"][0] + inputs["hub_system_cm"][0]
        s_blades = inputs["s_hub"][0] + 0.5 * inputs["hub_diameter"][0] + inputs["blades_cm"][0]
        hub_cm, blades_cm = inputs["shaft_start"] + s_hub * axis, inputs["shaft_start"] + s_blades * axis
        cm = (m_hub * hub_cm + m_blades * blades_cm + m_nac * inputs["nacelle_cm"]) / m
        partials["rna_cm", "hub_system_mass"] = (hub_cm - cm) / m
        partials["rna_cm", "blades_mass"] = (blades_cm - cm) / m
        partials["rna_cm", "nacelle_mass"] = (inputs["nacelle_cm"] - cm) / m
        partials["rna_cm", "nacelle_cm"] = m_nac / m

        J_hub, dJ_hub = point_inertia(hub_cm)
        J_blades, dJ_blades = point_inertia(blades_cm)
        partials["rna_I_TT", "hub_system_mass"] = J_hub
        partials["rna_I_TT", "blades_mass"] = J_blades

        # Changes of the positions of the hub and the blades
        none = np.zeros(3)
        for wrt, d_hub, d_blades in (
            ("tilt", s_hub * daxis, s_blades * daxis),
            ("s_hub", axis, axis),
            ("hub_system_cm", axis, none),
            ("hub_diameter", none, 0.5 * axis),
            ("blades_cm", none, axis),
            ("shaft_start", np.eye(3), np.eye(3)),
        ):
            partials["rna_cm", wrt] = (m_hub * d_hub + m_blades * d_blades) / m
            partials["rna_I_TT", wrt] = m_hub * dJ_hub @ d_hub + m_blades * dJ_blades @ d_blades

        turn, dturn = rotation_y(-Cup * tilt)
        partials["rna_I_TT", "hub_system_I"] = partials["rna_I_TT", "blades_I"] = turn
        partials["rna_I_TT", "tilt"][:, 0] += -Cup * DEG * dturn @ (inputs["hub_system_I"] + inputs["blades_I"])


class TowerTopLoads(ExplicitComponent):
    """
    Loads of the rotor-nacelle assembly on the tower top, in the yaw-aligned coordinate system.

    These are the loads on the hub and the weight of the RNA at its center of mass.  The bedplate frames give the same loads,
    but do not know the user inputs for the mass properties of the whole nacelle, and simplify the places of some parts.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    tilt : float, [deg]
        Shaft tilt
    s_hub : float, [m]
        Position of the hub flange along the shaft, from the start of the shaft
    hub_diameter : float, [m]
        Hub diameter
    shaft_start : numpy array[3], [m]
        coordinate of start of shaft relative to tower top
    rna_mass : float, [kg]
        Total RNA mass
    rna_cm : numpy array[3], [m]
        RNA center of mass relative to tower top
    F_aero_hub : numpy array[3, n_dlcs], [N]
        Aerodynamic forces at the center of the hub, in the hub-aligned coordinate system
    M_aero_hub : numpy array[3, n_dlcs], [N*m]
        Aerodynamic moments at the center of the hub, in the hub-aligned coordinate system

    Returns
    -------
    base_F : numpy array[3, n_dlcs], [N]
        Total force on the tower top
    base_M : numpy array[3, n_dlcs], [N*m]
        Total moment about the tower top
    """

    def initialize(self):
        self.options.declare("n_dlcs")

    def setup(self):
        n = self.options["n_dlcs"]
        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("s_hub", 0.0, units="m")
        self.add_input("hub_diameter", 0.0, units="m")
        self.add_input("shaft_start", np.zeros(3), units="m")
        self.add_input("rna_mass", 0.0, units="kg")
        self.add_input("rna_cm", np.zeros(3), units="m")
        self.add_input("F_aero_hub", np.zeros((3, n)), units="N")
        self.add_input("M_aero_hub", np.zeros((3, n)), units="N*m")
        self.add_output("base_F", np.zeros((3, n)), units="N")
        self.add_output("base_M", np.zeros((3, n)), units="N*m")

    def setup_partials(self):
        self.declare_partials("base_F", ["tilt", "rna_mass", "F_aero_hub"], method="cs")
        self.declare_partials("base_M", "*", method="cs")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = np.deg2rad(inputs["tilt"][0])
        c, s = np.cos(tilt), np.sin(tilt)
        # The x-axis of the hub points downwind, which is down for an upwind rotor with tilt
        R = np.array([[c, 0.0, -Cup * s], [0.0, 1.0, 0.0], [Cup * s, 0.0, c]])
        hub = inputs["shaft_start"] + (inputs["s_hub"] + 0.5 * inputs["hub_diameter"]) * np.array([Cup * c, 0.0, s])
        F, M = R @ inputs["F_aero_hub"], R @ inputs["M_aero_hub"]
        weight = inputs["rna_mass"][0] * gravity
        x, y, z = hub
        x_cm, y_cm, _ = inputs["rna_cm"]
        outputs["base_F"] = np.array([F[0], F[1], F[2] - weight])
        outputs["base_M"] = np.array(
            [M[0] + y * F[2] - z * F[1] - y_cm * weight, M[1] + z * F[0] - x * F[2] + x_cm * weight, M[2] + x * F[1] - y * F[0]]
        )


class ElasticNacelle(ExplicitComponent):
    """
    Bring the mass properties that a user gives for the hub and the drivetrain into the form of DrivetrainSE.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    tilt : float, [deg]
        Shaft tilt
    overhang : float, [m]
        Horizontal distance between the tower axis and the center of the hub
    drive_height : float, [m]
        Height of the center of the hub above the tower top
    hub_diameter : float, [m]
        Hub diameter
    hub_system_cm : float, [m]
        Center of mass of the hub system from the center of the hub, along the shaft in downwind direction
    above_yaw_mass : float, [kg]
        Mass of the nacelle without the yaw system
    above_yaw_cm : numpy array[3], [m]
        Center of mass of it relative to the tower top
    above_yaw_I : numpy array[6], [kg*m**2]
        Mass moments of inertia of it about its center of mass
    yaw_mass : float, [kg]
        Mass of the yaw system, which is at the tower top

    Returns
    -------
    shaft_start : numpy array[3], [m]
        Point of the shaft axis above the tower top
    s_hub : float, [m]
        Position of the hub flange along the shaft
    hub_flange_cm : float, [m]
        Center of mass of the hub system from the hub flange, away from the nacelle
    nacelle_mass : float, [kg]
        Mass of nacelle system
    nacelle_cm : numpy array[3], [m]
        Center of mass of it relative to the tower top
    nacelle_I_TT : numpy array[6], [kg*m**2]
        Mass moments of inertia of it about the tower top
    """

    def setup(self):
        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("overhang", 0.0, units="m")
        self.add_input("drive_height", 0.0, units="m")
        self.add_input("hub_diameter", 0.0, units="m")
        self.add_input("hub_system_cm", 0.0, units="m")
        self.add_input("above_yaw_mass", 0.0, units="kg")
        self.add_input("above_yaw_cm", np.zeros(3), units="m")
        self.add_input("above_yaw_I", np.zeros(6), units="kg*m**2")
        self.add_input("yaw_mass", 0.0, units="kg")
        self.add_output("shaft_start", np.zeros(3), units="m")
        self.add_output("s_hub", 0.0, units="m")
        self.add_output("hub_flange_cm", 0.0, units="m")
        self.add_output("nacelle_mass", 0.0, units="kg")
        self.add_output("nacelle_cm", np.zeros(3), units="m")
        self.add_output("nacelle_I_TT", np.zeros(6), units="kg*m**2")

    def setup_partials(self):
        self.declare_partials("shaft_start", ["tilt", "overhang", "drive_height"], method="cs")
        self.declare_partials("s_hub", ["tilt", "overhang", "hub_diameter"], method="cs")
        self.declare_partials("hub_flange_cm", ["hub_diameter", "hub_system_cm"], method="cs")
        self.declare_partials("nacelle_mass", ["above_yaw_mass", "yaw_mass"], val=1.0)
        self.declare_partials("nacelle_cm", ["above_yaw_mass", "above_yaw_cm", "yaw_mass"], method="cs")
        self.declare_partials("nacelle_I_TT", ["above_yaw_mass", "above_yaw_cm", "above_yaw_I"], method="cs")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        Cup = -1.0 if discrete_inputs["upwind"] else 1.0
        tilt = np.deg2rad(inputs["tilt"][0])
        overhang, D_hub = inputs["overhang"][0], inputs["hub_diameter"][0]
        mass, cm = inputs["above_yaw_mass"][0], inputs["above_yaw_cm"]
        outputs["shaft_start"] = np.array([0.0, 0.0, inputs["drive_height"][0] - overhang * np.tan(tilt)])
        outputs["s_hub"] = overhang / np.cos(tilt) - 0.5 * D_hub
        outputs["hub_flange_cm"] = 0.5 * D_hub + Cup * inputs["hub_system_cm"][0]
        outputs["nacelle_mass"] = total = mass + inputs["yaw_mass"][0]
        outputs["nacelle_cm"] = mass * cm / total if np.real(total) > 0.0 else 0.0 * cm
        outputs["nacelle_I_TT"] = inputs["above_yaw_I"] + mass * point_inertia(cm)[0]


class ElasticRNA(om.Group):
    """Mass properties and tower top loads of the RNA if the user gives the mass properties of the hub and the drivetrain."""

    def initialize(self):
        self.options.declare("n_dlcs")

    def setup(self):
        self.add_subsystem("nacelle", ElasticNacelle(), promotes=["*"])
        self.add_subsystem("rna", RNA_Adder(), promotes=["*", ("hub_system_cm", "hub_flange_cm")])
        self.add_subsystem("loads", TowerTopLoads(n_dlcs=self.options["n_dlcs"]), promotes=["*"])


# --------------------------------------------


class DriveDynamics(ExplicitComponent):
    """
    Compute equivalent spring constant and damping for the drivetrain system

    Parameters
    ----------
    lss_spring_constant : float, [N*m/rad]
        Equivalent spring constant for the low speed shaft froom T=(G*J/L)*theta
    hss_spring_constant : float, [N*m/rad]
        Equivalent spring constant for the high speed shaft froom T=(G*J/L)*theta
    gear_ratio : float
        overall gearbox ratio
    damping_ratio : float
        Fraction of critical damping value for drivetrain system
    blades_I : numpy array[6], [kg*m**2]
        Mass moments of inertia of all blades about hub center
    hub_system_I : numpy array[6], [kg*m**2]
        Mass moments of inertia of hub system about its CofM


    Returns
    -------
    drivetrain_spring_constant : float, [N*m/rad]
        Equivalent spring constant for the drivetrain system
    drivetrain_damping_coefficient : float, [N*m/rad]
        Equivalent damping coefficient for the drivetrain system
    """

    def setup(self):
        self.add_input("lss_spring_constant", 0.0, units="N*m/rad")
        self.add_input("hss_spring_constant", 0.0, units="N*m/rad")
        self.add_input("gear_ratio", val=1.0)
        self.add_input("damping_ratio", val=0.0)
        self.add_input("blades_I", np.zeros(6), units="kg*m**2")
        self.add_input("hub_system_I", np.zeros(6), units="kg*m**2")
        self.add_input("drivetrain_spring_constant_user", 0.0, units="N*m/rad")
        self.add_input("drivetrain_damping_coefficient_user", 0.0, units="N*m*s/rad")

        self.add_output("drivetrain_spring_constant", 0.0, units="N*m/rad")
        self.add_output("drivetrain_damping_coefficient", 0.0, units="N*m*s/rad")

    def compute(self, inputs, outputs):
        # Unpack inputs
        k_lss = inputs["lss_spring_constant"]
        k_hss = inputs["hss_spring_constant"]
        gbr = inputs["gear_ratio"]
        zeta = inputs["damping_ratio"]
        rotor_I = inputs["blades_I"] + inputs["hub_system_I"]
        k_user = inputs["drivetrain_spring_constant_user"]
        c_user = inputs["drivetrain_damping_coefficient_user"]

        # springs in series, should be n^2*k1*k2/(k1+n^2*k2)
        # https://www.nrel.gov/docs/fy09osti/41160.pdf
        k_drive = k_lss if np.real(gbr) == 1.0 else 1.0 / (1 / k_lss + 1 / k_hss / gbr / gbr)
        outputs["drivetrain_spring_constant"] = k_user if np.real(k_user) != 0.0 else k_drive

        # Critical damping value
        c_crit = 2.0 * np.sqrt(k_drive * rotor_I[0])
        outputs["drivetrain_damping_coefficient"] = c_user if np.real(c_user) != 0.0 else zeta * c_crit

    def setup_partials(self):
        springs = ["lss_spring_constant", "hss_spring_constant", "gear_ratio"]
        self.declare_partials("drivetrain_spring_constant", springs + ["drivetrain_spring_constant_user"])
        self.declare_partials(
            "drivetrain_damping_coefficient", springs + ["damping_ratio", "drivetrain_damping_coefficient_user"]
        )
        self.declare_partials("drivetrain_damping_coefficient", ["blades_I", "hub_system_I"], rows=[0], cols=[0])

    def compute_partials(self, inputs, partials):
        k_lss, k_hss, gbr, zeta = (
            inputs[k][0] for k in ("lss_spring_constant", "hss_spring_constant", "gear_ratio", "damping_ratio")
        )
        rotor_I = inputs["blades_I"][0] + inputs["hub_system_I"][0]
        user_k = inputs["drivetrain_spring_constant_user"][0] != 0.0
        user_c = inputs["drivetrain_damping_coefficient_user"][0] != 0.0

        if gbr == 1.0:
            k, dk = k_lss, (1.0, 0.0, 0.0)
        else:
            k = 1.0 / (1.0 / k_lss + 1.0 / (k_hss * gbr**2))
            dk = (k / k_lss) ** 2, (k / (k_hss * gbr)) ** 2, 2.0 * k**2 / (k_hss * gbr**3)
        c_crit = 2.0 * np.sqrt(k * rotor_I)
        c = 0.0 if user_c else zeta * c_crit

        for wrt, d in zip(("lss_spring_constant", "hss_spring_constant", "gear_ratio"), dk):
            partials["drivetrain_spring_constant", wrt] = 0.0 if user_k else d
            partials["drivetrain_damping_coefficient", wrt] = 0.5 * c / k * d
        partials["drivetrain_spring_constant", "drivetrain_spring_constant_user"] = float(user_k)
        partials["drivetrain_damping_coefficient", "drivetrain_damping_coefficient_user"] = float(user_c)
        partials["drivetrain_damping_coefficient", "damping_ratio"] = 0.0 if user_c else c_crit
        partials["drivetrain_damping_coefficient", "blades_I"] = 0.5 * c / rotor_I
        partials["drivetrain_damping_coefficient", "hub_system_I"] = 0.5 * c / rotor_I

# --------------------------------------------
