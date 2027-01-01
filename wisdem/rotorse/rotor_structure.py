import logging

import wisdem.commonse.cnumpy as np
from openmdao.api import Group
from scipy.interpolate import interp1d

import wisdem.commonse.utilities as util
from wisdem.rotorse import RPM2RS, RS2RPM
from wisdem.commonse import gravity
from wisdem.commonse.csystem import DirectionVector
from wisdem.ccblade.ccblade_component import CCBladeLoads, CCBladeEvaluate
from wisdem.rotorse.geometry_tools.geometry import remap2grid
from wisdem.commonse.component import ExplicitComponent
from wisdem.rotorse.deflected_blade import DeflectedBladeLoads
from wisdem.rotorse.deflected_rotor import BEAM_INPUTS, DeflectedHubLoads
from wisdem.commonse.frame import SECTION, Links, ModeShapes, frame_model

logger = logging.getLogger("wisdem/weis")

# Columns of the forces at the ends of the elements in gradframe for the outputs of RunFrame3DD, which are the two components
# along y and z of a vector.  F1 is not an output
FORCES = {("F1", "F2"): (1, 2), ("M1", "M2"): (4, 5)}


def _turn(y, z, angle):
    """Components of a vector in axes that are turned by angle (rad)"""
    c, s = np.cos(angle), np.sin(angle)
    return y * c + z * s, z * c - y * s


def _vector_partials(vector, angles):
    """Derivatives of the components x, y and z of a rotated DirectionVector.

    Returns a list for x, y and z of {input: derivative}, for the components dx, dy, dz before the rotations and the angles
    by the names that DirectionVector gives them.
    """
    return [{k: d["d" + k] for k in ("x", "y", "z") + angles} for d in (vector.dx, vector.dy, vector.dz)]


class BladeCurvature(ExplicitComponent):
    # OpenMDAO component that computes the 3D curvature of the blade
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        n_span = self.options["modeling_options"]["WISDEM"]["RotorSE"]["n_span"]

        # Inputs
        self.add_input("r", val=np.zeros(n_span), units="m", desc="location in blade z-coordinate")
        self.add_input("precurve", val=np.zeros(n_span), units="m", desc="location in blade x-coordinate")
        self.add_input("presweep", val=np.zeros(n_span), units="m", desc="location in blade y-coordinate")
        self.add_discrete_input("upwind", val=True, desc="Flag whether the design is upwind or downwind")
        self.add_input("precone", val=0.0, units="deg", desc="precone angle, positive in upwind direction")
        self.add_input("blade_cg_hubcs", val=0.0, units="m", desc="Position of the blade center of gravity in the hub coordinate system.")

        # Outputs
        self.add_output(
            "3d_curv", val=np.zeros(n_span), units="deg", desc="total cone angle from precone and curvature"
        )
        self.add_output(
            "x_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth x-coordinate system"
        )
        self.add_output(
            "y_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth y-coordinate system"
        )
        self.add_output(
            "z_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth z-coordinate system"
        )
        self.add_output("s", val=np.zeros(n_span), units="m", desc="cumulative path length along blade")
        self.add_output("blades_cg_hubcc", val=0.0, units="m", desc="cg of all blades relative to the center of the hub along the shaft axis, positive away from the nacelle for upwind and downwind turbines")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Note that r[0]=Rhub here
        r = inputs["r"]
        precurve = inputs["precurve"]
        presweep = inputs["presweep"]
        precone = inputs["precone"]
        r_cg = inputs["blade_cg_hubcs"]
        
        # coordinates in the azimuth c.s. without precone
        x_az, y_az, z_az = precurve, presweep, r

        # cone angle from the slopes of the segments on both sides
        slope = np.arctan2(-np.diff(x_az), np.diff(z_az))
        cone = np.r_[slope[0], 0.5 * (slope[:-1] + slope[1:]), slope[-1]]

        # path length
        s = np.r_[0.0, np.cumsum(np.sqrt(np.diff(precurve) ** 2 + np.diff(presweep) ** 2 + np.diff(r) ** 2))]

        totalCone = precone + np.degrees(cone)
        s = r[0] + s

        outputs["3d_curv"] = totalCone
        outputs["x_az"] = x_az
        outputs["y_az"] = y_az
        outputs["z_az"] = z_az
        outputs["s"] = s

        # Compute cg location of all blades in hub coordinates
        cone_cg = np.interp(r_cg, r, totalCone)
        cg = r_cg * np.sin(np.deg2rad(cone_cg))
        outputs["blades_cg_hubcc"] = cg if discrete_inputs["upwind"] else -cg

    def setup_partials(self):
        n = self.options["modeling_options"]["WISDEM"]["RotorSE"]["n_span"]
        diagonal = np.arange(n)
        for of, wrt in (("x_az", "precurve"), ("y_az", "presweep"), ("z_az", "r")):
            self.declare_partials(of, wrt, rows=diagonal, cols=diagonal, val=1.0)
        self.declare_partials("3d_curv", ["r", "precurve"])
        self.declare_partials("3d_curv", "precone", val=1.0)
        self.declare_partials("s", ["r", "precurve", "presweep"])
        self.declare_partials("blades_cg_hubcc", ["r", "precurve", "precone", "blade_cg_hubcs"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        r = inputs["r"]
        n = len(r)
        diff = np.eye(n)[1:] - np.eye(n)[:-1]  # differences between consecutive stations
        dx, dy, dz = (np.diff(inputs[k]) for k in ("precurve", "presweep", "r"))

        L = np.sqrt(dx**2 + dy**2 + dz**2)
        for wrt, d in (("precurve", dx), ("presweep", dy), ("r", dz)):
            partials["s", wrt] = np.r_[np.zeros((1, n)), np.cumsum((d / L)[:, np.newaxis] * diff, axis=0)]
        partials["s", "r"][:, 0] += 1.0

        mean = np.zeros((n, n - 1))  # from the segments to the stations
        mean[np.arange(1, n), np.arange(n - 1)] = mean[np.arange(n - 1), np.arange(n - 1)] = 0.5
        mean[0, 0] = mean[-1, -1] = 1.0
        h2 = dx**2 + dz**2
        slope = np.arctan2(-dx, dz)
        cone = inputs["precone"] + np.degrees(mean @ slope)
        dcone = {
            "precurve": np.degrees(mean @ ((-dz / h2)[:, np.newaxis] * diff)),
            "r": np.degrees(mean @ ((dx / h2)[:, np.newaxis] * diff)),
        }
        for wrt, J in dcone.items():
            partials["3d_curv", wrt] = J

        r_cg = inputs["blade_cg_hubcs"]
        W, D = util.interp_weights(r_cg, r)
        angle, slope = np.deg2rad(W @ cone), np.deg2rad(D @ cone)
        side = 1.0 if discrete_inputs["upwind"] else -1.0
        c = side * r_cg * np.cos(angle)
        partials["blades_cg_hubcc", "blade_cg_hubcs"] = side * np.sin(angle) + c * slope
        partials["blades_cg_hubcc", "precone"] = np.deg2rad(c)
        partials["blades_cg_hubcc", "precurve"] = c * np.deg2rad(W @ dcone["precurve"])
        partials["blades_cg_hubcc", "r"] = c * (np.deg2rad(W @ dcone["r"]) - slope * W)


class TotalBladeLoads(ExplicitComponent):
    # OpenMDAO component that takes as input the rotor configuration (tilt, cone), the blade twist and mass distributions, 
    # and the blade aerodynamic loading, and computes the blade loading including gravity and centrifugal forces
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        n_span = self.options["modeling_options"]["WISDEM"]["RotorSE"]["n_span"]

        # Inputs
        self.add_input("r", val=np.zeros(n_span), units="m", desc="radial positions along blade going toward tip")
        self.add_input(
            "aeroloads_Px", val=np.zeros(n_span), units="N/m", desc="distributed loads in blade-aligned x-direction"
        )
        self.add_input(
            "aeroloads_Py", val=np.zeros(n_span), units="N/m", desc="distributed loads in blade-aligned y-direction"
        )
        self.add_input(
            "aeroloads_Pz", val=np.zeros(n_span), units="N/m", desc="distributed loads in blade-aligned z-direction"
        )
        self.add_input("aeroloads_Omega", val=0.0, units="rpm", desc="rotor rotation speed")
        self.add_input("aeroloads_pitch", val=0.0, units="deg", desc="pitch angle")
        self.add_input("aeroloads_azimuth", val=0.0, units="deg", desc="azimuthal angle")
        self.add_input("theta", val=np.zeros(n_span), units="deg", desc="structural twist")
        self.add_input("tilt", val=0.0, units="deg", desc="tilt angle")
        self.add_input("3d_curv", val=np.zeros(n_span), units="deg", desc="total cone angle from precone and curvature")
        self.add_input("z_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth z-coordinate system")
        self.add_input("rhoA", val=np.zeros(n_span), units="kg/m", desc="mass per unit length")
        self.add_input(
            "dynamicFactor", val=1.0, desc="a dynamic amplification factor to adjust the static deflection calculation"
        )

        # Outputs
        self.add_output(
            "Px_af", val=np.zeros(n_span), units="N/m", desc="total distributed loads in airfoil x-direction"
        )
        self.add_output(
            "Py_af", val=np.zeros(n_span), units="N/m", desc="total distributed loads in airfoil y-direction"
        )
        self.add_output(
            "Pz_af", val=np.zeros(n_span), units="N/m", desc="total distributed loads in airfoil z-direction"
        )

    def compute(self, inputs, outputs):
        dynamicFactor = inputs["dynamicFactor"]
        P, _, _ = self.loads(inputs)
        outputs["Px_af"] = dynamicFactor * P.x
        outputs["Py_af"] = dynamicFactor * P.y
        outputs["Pz_af"] = dynamicFactor * P.z

    def loads(self, inputs):
        """Loads in the airfoil c.s., and the weight and centrifugal loads in the blade c.s., with their derivatives"""
        totalCone = inputs["3d_curv"]
        rhoA = inputs["rhoA"]

        # keep all in blade c.s. then rotate all at end

        # --- aero loads ---
        P_a = DirectionVector(0, 0, 0)
        P_a.x, P_a.y, P_a.z = inputs["aeroloads_Px"], inputs["aeroloads_Py"], inputs["aeroloads_Pz"]

        # --- weight loads ---
        # yaw c.s.
        weight = DirectionVector(0.0, 0.0, -rhoA * gravity)
        P_w = weight.yawToHub(inputs["tilt"]).hubToAzimuth(inputs["aeroloads_azimuth"]).azimuthToBlade(totalCone)

        # --- centrifugal loads ---
        # azimuthal c.s.
        Omega = inputs["aeroloads_Omega"] * RPM2RS
        load = DirectionVector(0.0, 0.0, rhoA * Omega**2 * inputs["z_az"])
        P_c = load.azimuthToBlade(totalCone)

        # --- total loads ---
        P = P_a + P_w + P_c

        # rotate to airfoil c.s.
        P = DirectionVector(P.x, P.y, P.z).bladeToAirfoil(inputs["theta"] + inputs["aeroloads_pitch"])
        return P, P_w, P_c

    def setup_partials(self):
        n = self.options["modeling_options"]["WISDEM"]["RotorSE"]["n_span"]
        diagonal = np.arange(n)
        axial = ["Pz_af"]
        loads = ["Px_af", "Py_af"]
        self.declare_partials(loads, ["aeroloads_Px", "aeroloads_Py", "theta"], rows=diagonal, cols=diagonal)
        self.declare_partials(axial, "aeroloads_Pz", rows=diagonal, cols=diagonal)
        self.declare_partials(loads + axial, ["3d_curv", "z_az", "rhoA"], rows=diagonal, cols=diagonal)
        self.declare_partials(loads, "aeroloads_pitch", rows=diagonal, cols=0 * diagonal)
        scalars = ["aeroloads_Omega", "aeroloads_azimuth", "tilt", "dynamicFactor"]
        self.declare_partials(loads + axial, scalars, rows=diagonal, cols=0 * diagonal)

    def compute_partials(self, inputs, partials):
        factor = inputs["dynamicFactor"]
        rhoA, z_az = inputs["rhoA"], inputs["z_az"]
        Omega = inputs["aeroloads_Omega"] * RPM2RS
        P, P_w, P_c = self.loads(inputs)
        dw, dc = _vector_partials(P_w, ("tilt", "azimuth", "precone")), _vector_partials(P_c, ("precone",))
        dP = _vector_partials(P, ("theta",))

        # Loads in the blade c.s. before the last rotation
        blade = {
            "3d_curv": [w["precone"] + c["precone"] for w, c in zip(dw, dc)],
            "rhoA": [-gravity * w["z"] + Omega**2 * z_az * c["z"] for w, c in zip(dw, dc)],
            "z_az": [rhoA * Omega**2 * c["z"] for c in dc],
            "aeroloads_Omega": [2.0 * rhoA * Omega * RPM2RS * z_az * c["z"] for c in dc],
            "aeroloads_azimuth": [w["azimuth"] for w in dw],
            "tilt": [w["tilt"] for w in dw],
        }
        for of, value, d in zip(("Px_af", "Py_af", "Pz_af"), (P.x, P.y, P.z), dP):
            for wrt, (x, y, z) in blade.items():
                partials[of, wrt] = factor * (d["x"] * x + d["y"] * y + d["z"] * z)
            partials[of, "dynamicFactor"] = value
            if of == "Pz_af":
                partials[of, "aeroloads_Pz"] = factor * d["z"]
            else:
                partials[of, "aeroloads_Px"], partials[of, "aeroloads_Py"] = factor * d["x"], factor * d["y"]
                partials[of, "theta"] = partials[of, "aeroloads_pitch"] = factor * d["theta"]


class RunFrame3DD(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("pbeam", default=False)  # Recover old pbeam c.s. and accuracy

    def setup(self):
        rotorse_options = self.options["modeling_options"]["WISDEM"]["RotorSE"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_freq = n_freq = rotorse_options["n_freq"]

        # Locations of airfoils in global c.s.
        self.add_input(
            "x_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth x-coordinate system (prebend)"
        )
        self.add_input(
            "y_az", val=np.zeros(n_span), units="m", desc="location of blade in azimuth y-coordinate system (sweep)"
        )
        self.add_input(
            "z_az",
            val=np.zeros(n_span),
            units="m",
            desc="location of blade in azimuth z-coordinate system (from root to tip)",
        )
        self.add_input("theta", val=np.zeros(n_span), units="deg", desc="structural twist")

        # all inputs/outputs in airfoil coordinate system
        self.add_input(
            "Px_af",
            val=np.zeros(n_span),
            units="N/m",
            desc="distributed load (force per unit length) in airfoil x-direction",
        )
        self.add_input(
            "Py_af",
            val=np.zeros(n_span),
            units="N/m",
            desc="distributed load (force per unit length) in airfoil y-direction",
        )
        self.add_input(
            "Pz_af",
            val=np.zeros(n_span),
            units="N/m",
            desc="distributed load (force per unit length) in airfoil z-direction",
        )

        self.add_input("r", val=np.zeros(n_span), units="m", desc="locations of properties along beam")
        self.add_input("A", val=np.zeros(n_span), units="m**2", desc="airfoil cross section material area")
        self.add_input("EA", val=np.zeros(n_span), units="N", desc="axial stiffness")
        self.add_input(
            "EIxx",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section lag (edgewise) bending stiffness about the XE axis",
        )
        self.add_input(
            "EIyy",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section flap bending stiffness about the YE axis",
        )
        self.add_input("EIxy", val=np.zeros(n_span), units="N*m**2", desc="Coupled flap-lag stiffness with respect to the XE-YE frame")
        self.add_input(
            "GJ",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section torsional stiffness with respect to the XE-YE frame",
        )
        self.add_input("rhoA", val=np.zeros(n_span), units="kg/m", desc="mass per unit length")
        self.add_input("rhoJ", val=np.zeros(n_span), units="kg*m", desc="polar mass moment of inertia per unit length")

        # outputs
        n_freq2 = int(n_freq / 2)
        self.add_output("root_F", np.zeros(3), units="N", desc="Blade root forces in blade c.s.")
        self.add_output("root_M", np.zeros(3), units="N*m", desc="Blade root moment in blade c.s.")
        self.add_output(
            "flap_mode_shapes",
            np.zeros((n_freq2, 5)),
            desc="6-degree polynomial coefficients of mode shapes in the flap direction (x^2..x^6, no linear or constant term)",
        )
        self.add_output(
            "edge_mode_shapes",
            np.zeros((n_freq2, 5)),
            desc="6-degree polynomial coefficients of mode shapes in the edge direction (x^2..x^6, no linear or constant term)",
        )
        self.add_output(
            "tors_mode_shapes",
            np.zeros((n_freq2, 5)),
            desc="6-degree polynomial coefficients of mode shapes in the torsional direction (x^2..x^6, no linear or constant term)",
        )
        self.add_output(
            "all_mode_shapes",
            np.zeros((n_freq, 5)),
            desc="6-degree polynomial coefficients of mode shapes in the edge direction (x^2..x^6, no linear or constant term)",
        )
        self.add_output(
            "flap_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the flap direction",
        )
        self.add_output(
            "edge_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the edge direction",
        )
        self.add_output(
            "tors_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the torsional direction",
        )
        self.add_output(
            "freqs",
            val=np.zeros(n_freq),
            units="Hz",
            desc="ration of 2nd and 1st natural frequencies, should be ratio of edgewise to flapwise",
        )
        self.add_output(
            "freq_distance",
            val=0.0,
            desc="ration of 2nd and 1st natural frequencies, should be ratio of edgewise to flapwise",
        )
        self.add_output(
            "dx", val=np.zeros(n_span), units="m", desc="deflection of blade section in airfoil x-direction"
        )
        self.add_output(
            "dy", val=np.zeros(n_span), units="m", desc="deflection of blade section in airfoil y-direction"
        )
        self.add_output(
            "dz", val=np.zeros(n_span), units="m", desc="deflection of blade section in airfoil z-direction"
        )
        self.add_output(
            "EI11",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="stiffness w.r.t principal axis 1",
        )
        self.add_output(
            "EI22",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="stiffness w.r.t principal axis 2",
        )
        self.add_output(
            "alpha",
            val=np.zeros(n_span),
            units="deg",
            desc="Angle between blade c.s. and principal axes",
        )
        self.add_output(
            "M1",
            val=np.zeros(n_span),
            units="N*m",
            desc="distribution along blade span of bending moment w.r.t principal axis 1",
        )
        self.add_output(
            "M2",
            val=np.zeros(n_span),
            units="N*m",
            desc="distribution along blade span of bending moment w.r.t principal axis 2",
        )
        self.add_output(
            "F2",
            val=np.zeros(n_span),
            units="N",
            desc="distribution along blade span of force w.r.t principal axis 2",
        )
        self.add_output(
            "F3",
            val=np.zeros(n_span),
            units="N",
            desc="axial resultant along blade span",
        )

    def setup_partials(self):
        n = self.n_span
        self.declare_partials("*", "*")
        self.declare_partials("*", ["x_az", "y_az", "z_az"], dependent=False)
        properties = ["EI11", "EI22", "alpha"]
        self.declare_partials(properties, "*", dependent=False)
        self.declare_partials(properties, ["EIxx", "EIyy", "EIxy"], rows=np.arange(n), cols=np.arange(n))

    def principal(self, inputs):
        """Bending stiffness about the principal axes, and their angle in the profile c.s. (rad)"""
        # Can get to Hansen's c.s. from Precomp's c.s. by rotating around z -90 deg, then y by 180 (swap x-y)
        EIxx, EIyy, EIxy = inputs["EIyy"], inputs["EIxx"], inputs["EIxy"]
        alpha = 0.5 * np.arctan2(2 * EIxy, EIyy - EIxx)
        return EIxx - EIxy * np.tan(alpha), EIyy + EIxy * np.tan(alpha), alpha

    def principal_partials(self, inputs):
        """Derivatives of the results of principal with respect to EIxx, EIyy and EIxy"""
        half = 0.5 * (inputs["EIxx"] - inputs["EIyy"])
        EIxy = inputs["EIxy"]
        size = np.sqrt(half**2 + EIxy**2)
        # The angle of equal stiffness in all directions is arbitrary
        round_ = size == 0.0
        size = np.where(round_, 1.0, size)
        c, s = np.where(round_, 0.0, 0.5 * half / size), np.where(round_, 0.0, 0.5 * EIxy / size)
        # EI11 and EI22 are the mean stiffness minus and plus size
        dEI11 = {"EIxx": 0.5 - c, "EIyy": 0.5 + c, "EIxy": -2.0 * s}
        dEI22 = {"EIxx": 0.5 + c, "EIyy": 0.5 - c, "EIxy": 2.0 * s}
        dalpha = {"EIxx": -0.5 * s / size, "EIyy": 0.5 * s / size, "EIxy": c / size}
        return dEI11, dEI22, dalpha

    def element_axes(self, inputs):
        """Bending stiffness of the elements about their local axes y and z, the angle of these axes to those of the airfoil, and
        the angle of the local axes in the blade c.s. (rad)

        The elements have the mean stiffness of their nodes.  The principal axes follow from this mean.  The mean of the principal
        axes of both nodes is not the same: these turn by 90 degrees where the flapwise and the edgewise stiffness are equal.
        """
        mean = {k: util.nodal2sectional(inputs[k])[0] for k in ("EIxx", "EIyy", "EIxy")}
        if self.options["pbeam"]:
            # Work in airfoil c.s. for both global and local c.s.
            return mean, mean["EIyy"], mean["EIxx"], 0.0 * mean["EIxx"], 0.0 * mean["EIxx"]
        # Global c.s. is blade, local element c.s. is airfoil (twist + principle rotation)
        EI11, EI22, alpha = self.principal(mean)
        return mean, EI11, EI22, alpha, util.nodal2sectional(np.deg2rad(inputs["theta"]))[0] + alpha

    def section(self, inputs):
        """Section properties of gradframe for the nodes except for Iy and Iz, and their derivatives as {(property, input): values}"""
        A, EA, GJ, rhoA, rhoJ = (inputs[k] for k in ("A", "EA", "GJ", "rhoA", "rhoJ"))
        rho = rhoA / A
        J = rhoJ / rho
        # Shear stiffness is not used
        values = dict(A=A, Asy=np.full(len(A), 1e-6), Asz=np.full(len(A), 1e-6), J=J, E=EA / A, G=GJ / J, rho=rho)
        d = {
            ("A", "A"): np.ones(len(A)),
            ("E", "EA"): 1.0 / A, ("E", "A"): -EA / A**2,
            ("rho", "rhoA"): 1.0 / A, ("rho", "A"): -rho / A,
            ("J", "rhoJ"): 1.0 / rho, ("J", "A"): J / A, ("J", "rhoA"): -J / rhoA,
            ("G", "GJ"): 1.0 / J, ("G", "rhoJ"): -GJ / J / rhoJ, ("G", "A"): -GJ / J / A, ("G", "rhoA"): GJ / J / rhoA,
        }  # fmt: skip
        return values, d

    def model(self, inputs):
        """The model of gradframe: a cantilever along the reference axis.

        Prebend and sweep are left out, because they would turn the local axes of the elements relative to the airfoils.
        Local x runs along the blade, y is the y-axis and z the x-axis of the airfoil or, without pbeam, the principal axes.
        """
        n = self.n_span
        pbeam = self.options["pbeam"]
        _, EI11, EI22, _, roll = self.element_axes(inputs)
        section = {k: util.nodal2sectional(v)[0] for k, v in self.section(inputs)[0].items()}
        section["Iy"], section["Iz"] = EI11 / section["E"], EI22 / section["E"]
        section = np.stack([section[k] for k in SECTION], axis=1)

        xyz = np.stack([np.zeros(n), np.zeros(n), inputs["r"]], axis=1)
        elem = np.arange(n - 1)
        # The loads at both ends of an element, from the c.s. of the airfoil there to that of the element
        loads = []
        for node in (elem, elem + 1):
            y, z = _turn(inputs["Py_af"][node], inputs["Px_af"][node], self.load_angle(inputs, roll, node))
            loads += [inputs["Pz_af"][node], y, z]
        dist_load = np.stack([np.zeros(n - 1), np.ones(n - 1)] + loads, axis=1)
        # The loads already have gravity and centrifugal forces.  Without pbeam the deflected structure is in equilibrium, which
        # includes the stiffening by rotation.
        return frame_model(
            xyz, np.c_[elem, elem + 1], section, {0: "all"}, roll=roll, cases=[dict(dist_load=(elem, dist_load))],
            shear=False, geometric=not pbeam,
        )  # fmt: skip

    def load_angle(self, inputs, roll, node):
        """Angle from the axes of the airfoil at the nodes to those of the elements next to them (rad)"""
        return 0.0 * roll if self.options["pbeam"] else roll - np.deg2rad(inputs["theta"][node])

    def force_angle(self, inputs, alpha):
        """Angle from the axes of the element at each node to the principal axes of the node (rad).  The first element gives the
        forces of the first node, and the others have those of the end of the element before."""
        roll = self.element_axes(inputs)[4]
        return 0.0 * alpha if self.options["pbeam"] else np.deg2rad(inputs["theta"]) + alpha - np.r_[roll[:1], roll]

    def modes(self, model):
        """Modes about the loaded state, with enough of them to find those of all directions"""
        modes = model.modes(2 * self.n_freq, case=0)
        return modes, {name: ModeShapes(modes, i, self.n_freq // 2) for i, name in enumerate(("flap", "edge", "tors"))}

    def compute(self, inputs, outputs):
        outputs["EI11"], outputs["EI22"], alpha = self.principal(inputs)
        outputs["alpha"] = np.rad2deg(alpha)

        model = self.model(inputs)
        static = model.static(0)
        modes, shapes = self.modes(model)

        outputs["root_F"] = -static.reactions[0, :3]
        outputs["root_M"] = -static.reactions[0, 3:]
        # shear and bending w.r.t. principal axes
        ends = np.concatenate((-static.end_forces[:1, :6], static.end_forces[:, 6:]))
        outputs["F3"] = ends[:, 0]
        angle = self.force_angle(inputs, alpha)
        for names, (i, k) in FORCES.items():
            for name, v in zip(names, _turn(ends[:, i], ends[:, k], angle)):
                if name != "F1":
                    outputs[name] = v
        # Displacements in global (blade) c.s.
        outputs["dx"] = -static.disp[:, 0]
        outputs["dy"] = static.disp[:, 1]
        outputs["dz"] = -static.disp[:, 2]

        freq = np.zeros(self.n_freq)
        freq[: len(modes.freq)] = modes.freq[: self.n_freq]
        outputs["freqs"] = freq
        for name, v in shapes.items():
            outputs[name + "_mode_freqs"], outputs[name + "_mode_shapes"] = v.freq, v.coeffs
        flap, edge = shapes["flap"], shapes["edge"]
        # Dense numpy command that interleaves and alternates flap and edge modes
        outputs["all_mode_shapes"] = np.c_[flap.coeffs, edge.coeffs].flatten().reshape((self.n_freq, 5))
        outputs["freq_distance"] = edge.freq[0] / flap.freq[0]

    def links(self, model, inputs):
        """How the arrays of the model depend on the inputs"""
        pbeam = self.options["pbeam"]
        elem = np.arange(self.n_span - 1)
        links = Links(model)
        links.add("xyz", (np.arange(self.n_span), 2), "r", np.arange(self.n_span))

        mean, EI11, EI22, _, roll = self.element_axes(inputs)
        if pbeam:
            one = np.ones(len(elem))
            dEI11, dEI22, dalpha = {"EIyy": one}, {"EIxx": one}, {}
        else:
            dEI11, dEI22, dalpha = self.principal_partials(mean)
        nodal, dnodal = self.section(inputs)
        E = util.nodal2sectional(nodal["E"])[0]
        angles = self.angle_partials(dalpha)
        load = "case0.dist_load"
        y, z = 1, 2  # local directions of the loads
        for node in (elem, elem + 1):  # elements have the average of their nodes
            for (name, wrt), v in dnodal.items():
                links.add("section", (elem, SECTION[name]), wrt, node, 0.5 * v[node])
            for name, EI, dEI in (("Iy", EI11, dEI11), ("Iz", EI22, dEI22)):
                for wrt, v in dEI.items():
                    links.add("section", (elem, SECTION[name]), wrt, node, 0.5 * v / E)
                for wrt in ("EA", "A"):
                    links.add("section", (elem, SECTION[name]), wrt, node, -0.5 * EI / E**2 * dnodal["E", wrt][node])
            for wrt, v in angles.items():
                links.add("roll", elem, wrt, node, v)

        for at, node in ((2, elem), (5, elem + 1)):
            angle = self.load_angle(inputs, roll, node)
            Py, Pz = _turn(inputs["Py_af"][node], inputs["Px_af"][node], angle)
            c, s = np.cos(angle), np.sin(angle)
            links.add(load, (elem, at), "Pz_af", node)
            for wrt, i, v in (("Py_af", y, c), ("Px_af", y, s), ("Py_af", z, -s), ("Px_af", z, c)):
                links.add(load, (elem, at + i), wrt, node, v)
            for i, v in ((y, Pz), (z, -Py)):  # by angle
                for wrt, d in angles.items():
                    for other in (elem, elem + 1):
                        links.add(load, (elem, at + i), wrt, other, v * d)
                if not pbeam:
                    links.add(load, (elem, at + i), "theta", node, -np.deg2rad(v))
        return links

    def angle_partials(self, dalpha):
        """Derivatives of the angle of the elements with respect to the inputs at each of their nodes"""
        if self.options["pbeam"]:
            return {}
        return {"theta": np.full(self.n_span - 1, np.deg2rad(0.5)), **{k: 0.5 * v for k, v in dalpha.items()}}

    def force_angle_partials(self, inputs, dalpha):
        """Derivatives of force_angle as matrices, from those of alpha at the nodes"""
        if self.options["pbeam"]:
            return {}
        n = self.n_span
        before = np.r_[0, np.arange(n - 1)]  # the element of each node
        d = {k: np.diag(v) for k, v in {"theta": np.full(n, np.deg2rad(1.0)), **dalpha}.items()}
        for k, v in self.angle_partials(self.principal_partials(self.element_axes(inputs)[0])[2]).items():
            for node in (before, before + 1):
                d[k][np.arange(n), node] -= v[before]
        return d

    def compute_partials(self, inputs, partials):
        dEI11, dEI22, dalpha = self.principal_partials(inputs)
        for wrt in dalpha:
            partials["EI11", wrt], partials["EI22", wrt], partials["alpha", wrt] = dEI11[wrt], dEI22[wrt], np.rad2deg(dalpha[wrt])

        n_freq = self.n_freq
        model = self.model(inputs)
        static = model.static(0)
        modes, shapes = self.modes(model)
        angle = self.force_angle(inputs, self.principal(inputs)[2])
        dangle = self.force_angle_partials(inputs, dalpha)
        c, s = np.cos(angle)[:, np.newaxis], np.sin(angle)[:, np.newaxis]
        forces = np.concatenate((-static.end_forces[:1, :6], static.end_forces[:, 6:]))
        links = self.links(model, inputs)
        J = links.jacobian(["case0.disp", "case0.reactions", "case0.end_forces", "freq", "shapes"], {k: inputs[k].size for k in inputs})
        for wrt in {k for _, k in J}:
            disp, reactions, ends = (J["case0." + k, wrt] for k in ("disp", "reactions", "end_forces"))
            partials["root_F", wrt], partials["root_M", wrt] = -reactions[:3], -reactions[3:6]
            at_nodes = lambda i: np.r_[-ends[i : i + 1], ends[6 + i :: 12]]
            partials["F3", wrt] = at_nodes(0)
            for (first, second), (i, k) in FORCES.items():
                dy, dz = at_nodes(i), at_nodes(k)
                by_angle = dangle.get(wrt, 0.0)
                y, z = (v[:, np.newaxis] for v in _turn(forces[:, i], forces[:, k], angle))
                if first != "F1":
                    partials[first, wrt] = dy * c + dz * s + z * by_angle
                partials[second, wrt] = dz * c - dy * s - y * by_angle
            partials["dx", wrt], partials["dy", wrt], partials["dz", wrt] = -disp[0::6], disp[1::6], -disp[2::6]

            freq = np.zeros((n_freq, inputs[wrt].size))
            freq[: len(modes.freq)] = J["freq", wrt][:n_freq]
            partials["freqs", wrt] = freq
            d = {name: v.jacobian(links, J["freq", wrt], wrt) for name, v in shapes.items()}
            for name, (dfreq, dcoeffs) in d.items():
                partials[name + "_mode_freqs", wrt], partials[name + "_mode_shapes", wrt] = dfreq, dcoeffs
            both = np.stack([d[k][1].reshape(-1, 5, inputs[wrt].size) for k in ("flap", "edge")], axis=1)
            partials["all_mode_shapes", wrt] = both.reshape(-1, inputs[wrt].size)
            flap, edge = shapes["flap"].freq[0], shapes["edge"].freq[0]
            partials["freq_distance", wrt] = (d["edge"][0][0] - edge / flap * d["flap"][0][0]) / flap


class ComputeStrains(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("pbeam", default=False)  # Recover old pbeam c.s. and accuracy

    def setup(self):
        rotorse_options = self.options["modeling_options"]["WISDEM"]["RotorSE"]
        self.n_span = n_span = rotorse_options["n_span"]

        self.add_input("chord", val=np.zeros(n_span), units="m", desc="chord length at each section")
        self.add_input("EA", val=np.zeros(n_span), units="N", desc="axial stiffness")
        self.add_input("A", val=np.zeros(n_span), units="m**2", desc="airfoil cross section material area")

        self.add_input(
            "EI11",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="stiffness w.r.t principal axis 1",
        )
        self.add_input(
            "EI22",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="stiffness w.r.t principal axis 2",
        )
        self.add_input(
            "alpha",
            val=np.zeros(n_span),
            units="deg",
            desc="Angle between blade c.s. and principal axes",
        )
        self.add_input(
            "M1",
            val=np.zeros(n_span),
            units="N*m",
            desc="distribution along blade span of bending moment w.r.t principal axis 1",
        )
        self.add_input(
            "M2",
            val=np.zeros(n_span),
            units="N*m",
            desc="distribution along blade span of bending moment w.r.t principal axis 2",
        )
        self.add_input(
            "F3",
            val=np.zeros(n_span),
            units="N",
            desc="axial resultant along blade span",
        )
        self.add_input(
            "xu_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_input(
            "xl_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_input(
            "yu_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_input(
            "yl_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_input(
            "xu_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_input(
            "xl_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )
        self.add_input(
            "yu_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_input(
            "yl_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )

        # outputs
        self.add_output(
            "strainU_spar",
            val=np.zeros(n_span),
            desc="strain in spar cap on upper surface at location xu,yu_strain with loads P_strain",
        )
        self.add_output(
            "strainL_spar",
            val=np.zeros(n_span),
            desc="strain in spar cap on lower surface at location xl,yl_strain with loads P_strain",
        )
        self.add_output(
            "strainU_te",
            val=np.zeros(n_span),
            desc="strain in trailing-edge panels on upper surface at location xu,yu_te with loads P_te",
        )
        self.add_output(
            "strainL_te",
            val=np.zeros(n_span),
            desc="strain in trailing-edge panels on lower surface at location xl,yl_te with loads P_te",
        )
        self.add_output(
            "axial_root_sparU_load2stress",
            val=np.zeros(6),
            units="m**2",
            desc="Linear conversion factors between loads [Fx-z; Mx-z] and axial stress in the upper spar cap at blade root",
        )
        self.add_output(
            "axial_root_sparL_load2stress",
            val=np.zeros(6),
            units="m**2",
            desc="Linear conversion factors between loads [Fx-z; Mx-z] and axial stress in the lower spar cap at blade root",
        )
        self.add_output(
            "axial_maxc_teU_load2stress",
            val=np.zeros(6),
            units="m**2",
            desc="Linear conversion factors between loads [Fx-z; Mx-z] and axial stress in the upper trailing edge at blade max chord",
        )
        self.add_output(
            "axial_maxc_teL_load2stress",
            val=np.zeros(6),
            units="m**2",
            desc="Linear conversion factors between loads [Fx-z; Mx-z] and axial stress in the lower trailing edge at blade max chord",
        )

    def compute(self, inputs, outputs):
        EA = inputs["EA"]
        A = inputs["A"]
        E = EA / A
        EI11 = inputs["EI11"]
        EI22 = inputs["EI22"]
        xu_spar = inputs["xu_spar"]
        xl_spar = inputs["xl_spar"]
        yu_spar = inputs["yu_spar"]
        yl_spar = inputs["yl_spar"]
        xu_te = inputs["xu_te"]
        xl_te = inputs["xl_te"]
        yu_te = inputs["yu_te"]
        yl_te = inputs["yl_te"]
        F3_principle = inputs["F3"]
        M1_principle = inputs["M1"]
        M2_principle = inputs["M2"]
        alpha = inputs["alpha"]
        n_sec = EA.size

        ca = np.cos(np.deg2rad(alpha))
        sa = np.sin(np.deg2rad(alpha))

        def rotate(x, y):
            x2 = x * ca + y * sa
            y2 = -x * sa + y * ca
            return x2, y2

        def strain(xu, yu, xl, yl, M1in=M1_principle, M2in=M2_principle, F3in=F3_principle):
            # use profile c.s. to use Hansen's notation
            xuu, yuu = yu, xu
            xll, yll = yl, xl

            # convert to principal axes, unless already there
            if self.options["pbeam"]:
                M1, M2 = rotate(M2in, M1in)
            else:
                M1, M2 = M1in, M2in

            # compute strain
            x, y = rotate(xuu, yuu)
            strainU = M1 / EI11 * y - M2 / EI22 * x - F3in / EA

            x, y = rotate(xll, yll)
            strainL = M1 / EI11 * y - M2 / EI22 * x - F3in / EA

            return strainU, strainL

        # ----- strains along the mid-line of the spar caps and at the center of the two trailing edge reinforcement thickness (not the trailing edge) -----
        strainU_spar, strainL_spar = strain(xu_spar, yu_spar, xl_spar, yl_spar)
        strainU_te, strainL_te = strain(xu_te, yu_te, xl_te, yl_te)

        outputs["strainU_spar"] = strainU_spar
        outputs["strainL_spar"] = strainL_spar
        outputs["strainU_te"] = strainU_te
        outputs["strainL_te"] = strainL_te

        # Sensitivities for fatigue calculation
        Espar = E  # Can update with rotor_elasticity later TODO
        Ete = E  # Can update with rotor_elasticity later TODO
        ax_sparU_load2stress = np.zeros((n_sec, 6))
        ax_sparL_load2stress = np.zeros((n_sec, 6))
        ax_teU_load2stress = np.zeros((n_sec, 6))
        ax_teL_load2stress = np.zeros((n_sec, 6))

        # Unit load response for Mxx
        Fz = np.zeros(M1_principle.shape)  # axial
        Mxx = np.ones(M1_principle.shape)  # edgewise
        Myy = np.zeros(M1_principle.shape)  # flapwise
        M1p, M2p = rotate(Myy, Mxx)
        strainU_spar_p, strainL_spar_p = strain(xu_spar, yu_spar, xl_spar, yl_spar, M1in=M1p, M2in=M2p, F3in=Fz)
        strainU_te_p, strainL_te_p = strain(xu_te, yu_te, xl_te, yl_te, M1in=M1p, M2in=M2p, F3in=Fz)
        ax_sparU_load2stress[:, 3] = Espar * strainU_spar_p
        ax_sparL_load2stress[:, 3] = Espar * strainL_spar_p
        ax_teU_load2stress[:, 3] = Ete * strainU_te_p
        ax_teL_load2stress[:, 3] = Ete * strainL_te_p

        # Unit load response for Myy
        Mxx = np.zeros(M1_principle.shape)  # edgewise
        Myy = np.ones(M1_principle.shape)  # flapwise
        M1p, M2p = rotate(Myy, Mxx)
        strainU_spar_p, strainL_spar_p = strain(xu_spar, yu_spar, xl_spar, yl_spar, M1in=M1p, M2in=M2p, F3in=Fz)
        strainU_te_p, strainL_te_p = strain(xu_te, yu_te, xl_te, yl_te, M1in=M1p, M2in=M2p, F3in=Fz)
        ax_sparU_load2stress[:, 4] = Espar * strainU_spar_p
        ax_sparL_load2stress[:, 4] = Espar * strainL_spar_p
        ax_teU_load2stress[:, 4] = Ete * strainU_te_p
        ax_teL_load2stress[:, 4] = Ete * strainL_te_p

        # Unit load response for Fzz
        Fz = np.ones(M1_principle.shape)  # axial
        Mxx = np.zeros(M1_principle.shape)  # edgewise
        Myy = np.zeros(M1_principle.shape)  # flapwise
        M1p, M2p = rotate(Myy, Mxx)
        strainU_spar_p, strainL_spar_p = strain(xu_spar, yu_spar, xl_spar, yl_spar, M1in=M1p, M2in=M2p, F3in=Fz)
        strainU_te_p, strainL_te_p = strain(xu_te, yu_te, xl_te, yl_te, M1in=M1p, M2in=M2p, F3in=Fz)
        ax_sparU_load2stress[:, 2] = Espar * strainU_spar_p
        ax_sparL_load2stress[:, 2] = Espar * strainL_spar_p
        ax_teU_load2stress[:, 2] = Ete * strainU_te_p
        ax_teL_load2stress[:, 2] = Ete * strainL_te_p

        imaxc = np.argmax(inputs["chord"])
        outputs["axial_root_sparU_load2stress"] = ax_sparU_load2stress[0, :]
        outputs["axial_root_sparL_load2stress"] = ax_sparL_load2stress[0, :]
        outputs["axial_maxc_teU_load2stress"] = ax_teU_load2stress[imaxc, :]
        outputs["axial_maxc_teL_load2stress"] = ax_teL_load2stress[imaxc, :]

    def setup_partials(self):
        n = self.n_span
        diagonal = np.arange(n)
        section = ["EA", "EI11", "EI22", "alpha"]
        for side in ("U", "L"):
            for part, stress in (("spar", "axial_root_spar"), ("te", "axial_maxc_te")):
                position = ["x{}_{}".format(side.lower(), part), "y{}_{}".format(side.lower(), part)]
                self.declare_partials("strain{}_{}".format(side, part), section + ["M1", "M2", "F3"] + position, rows=diagonal, cols=diagonal)
                self.declare_partials("{}{}_load2stress".format(stress, side), section + ["A"] + position)

    def compute_partials(self, inputs, partials):
        EA, A, EI11, EI22, M1, M2, F3 = (inputs[k] for k in ("EA", "A", "EI11", "EI22", "M1", "M2", "F3"))
        E = EA / A
        ca, sa = np.cos(np.deg2rad(inputs["alpha"])), np.sin(np.deg2rad(inputs["alpha"]))
        pbeam = self.options["pbeam"]
        imaxc = np.argmax(inputs["chord"])

        def strain(x, y, m1, m2, f):
            """Strain at x, y in the airfoil c.s. from moments and force, and its derivatives.  The moments are in the airfoil
            c.s. (m1 edgewise, m2 flapwise) with rotated, and otherwise about the principal axes."""
            a, b = y * ca + x * sa, -y * sa + x * ca  # distances along the principal axes
            value = m1 / EI11 * b - m2 / EI22 * a - f / EA
            d = {
                "EI11": -m1 / EI11**2 * b,
                "EI22": m2 / EI22**2 * a,
                "EA": f / EA**2,
                "x": m1 / EI11 * ca - m2 / EI22 * sa,
                "y": -m1 / EI11 * sa - m2 / EI22 * ca,
                "alpha": np.deg2rad(-m1 / EI11 * a - m2 / EI22 * b),
                "m1": b / EI11,
                "m2": -a / EI22,
                "F3": -1.0 / EA,
            }
            return value, d

        def turned(x, y, m1, m2, f):
            """Same for moments that are turned by alpha first"""
            value, d = strain(x, y, m1 * ca + m2 * sa, -m1 * sa + m2 * ca, f)
            p, q = d["m1"], d["m2"]
            d["alpha"] = d["alpha"] + np.deg2rad(p * (-m1 * sa + m2 * ca) - q * (m1 * ca + m2 * sa))
            d["m1"], d["m2"] = p * ca - q * sa, p * sa + q * ca
            return value, d

        # Moments about x and y and axial force of one, in the order of the columns of the conversion factors
        units = {2: (0.0, 0.0, 1.0), 3: (0.0, 1.0, 0.0), 4: (1.0, 0.0, 0.0)}
        for side in ("U", "L"):
            for part, stress, i in (("spar", "axial_root_spar", 0), ("te", "axial_maxc_te", imaxc)):
                names = {"x": "x{}_{}".format(side.lower(), part), "y": "y{}_{}".format(side.lower(), part)}
                x, y = inputs[names["x"]], inputs[names["y"]]
                of = "strain{}_{}".format(side, part)
                if pbeam:
                    _, d = turned(x, y, M2, M1, F3)
                    d["M1"], d["M2"] = d.pop("m2"), d.pop("m1")
                else:
                    _, d = strain(x, y, M1, M2, F3)
                    d["M1"], d["M2"] = d.pop("m1"), d.pop("m2")
                for k, v in d.items():
                    partials[of, names.get(k, k)] = v

                of = "{}{}_load2stress".format(stress, side)
                for column, (m1, m2, f) in units.items():
                    # With pbeam compute turns the moments twice, which leaves them as they are in the other order
                    value, d = strain(x, y, m2, m1, f) if pbeam else turned(x, y, m1, m2, f)
                    for k in ("EI11", "EI22", "EA", "x", "y", "alpha"):
                        partials[of, names.get(k, k)][column, i] = (E * d[k])[i]
                    partials[of, "EA"][column, i] += (value / A)[i]
                    partials[of, "A"][column, i] = -(E * value / A)[i]


class TipDeflection(ExplicitComponent):
    # OpenMDAO component that computes the blade deflection at tip in yaw x-direction
    def setup(self):
        # Inputs
        self.add_input("dx_tip", val=0.0, units="m", desc="deflection at tip in blade x-direction")
        self.add_input("dy_tip", val=0.0, units="m", desc="deflection at tip in blade y-direction")
        self.add_input("dz_tip", val=0.0, units="m", desc="deflection at tip in blade z-direction")
        # self.add_input('theta_tip',     val=0.0,    units='deg',    desc='twist at tip section')
        self.add_input("pitch_load", val=0.0, units="deg", desc="blade pitch angle")
        self.add_input("tilt", val=0.0, units="deg", desc="tilt angle")
        self.add_input("3d_curv_tip", val=0.0, units="deg", desc="total coning angle including precone and curvature")
        self.add_input(
            "dynamicFactor", val=1.0, desc="a dynamic amplification factor to adjust the static deflection calculation"
        )  # )
        # Outputs
        self.add_output("tip_deflection", val=0.0, units="m", desc="deflection at tip in yaw x-direction")

    def compute(self, inputs, outputs):
        outputs["tip_deflection"] = inputs["dynamicFactor"] * self.deflection(inputs).x

    def deflection(self, inputs):
        """Deflection of the tip in the yaw c.s."""
        dx = inputs["dx_tip"]
        dy = inputs["dy_tip"]
        dz = inputs["dz_tip"]
        pitch = inputs["pitch_load"]  # + inputs['theta_tip']
        azimuth = 180.0  # The blade is assumed in front of the tower, although the loading may correspond to another azimuthal position
        tilt = inputs["tilt"]
        totalConeTip = inputs["3d_curv_tip"]

        dr = DirectionVector(dx, dy, dz)

        return dr.airfoilToBlade(pitch).bladeToAzimuth(totalConeTip).azimuthToHub(azimuth).hubToYaw(tilt)

    def setup_partials(self):
        self.declare_partials("*", "*")

    def compute_partials(self, inputs, partials):
        delta = self.deflection(inputs)
        d = _vector_partials(delta, ("theta", "precone", "tilt"))[0]
        names = {"dx_tip": "x", "dy_tip": "y", "dz_tip": "z", "pitch_load": "theta", "3d_curv_tip": "precone", "tilt": "tilt"}
        for wrt, k in names.items():
            partials["tip_deflection", wrt] = inputs["dynamicFactor"] * d[k]
        partials["tip_deflection", "dynamicFactor"] = delta.x


class DesignConstraints(ExplicitComponent):
    # OpenMDAO component that formulates constraints on user-defined maximum strains, frequencies
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        rotorse_options = self.options["modeling_options"]["WISDEM"]["RotorSE"]
        n_span = rotorse_options["n_span"]
        n_freq = rotorse_options["n_freq"]
        n_freq2 = int(n_freq / 2)
        opt_options = self.options["opt_options"]
        spars_tereinf = rotorse_options["spars_tereinf"]
        n_opt_spar_cap_ss = opt_options["design_variables"]["blade"]["n_opt_struct"][spars_tereinf[0]]
        n_opt_spar_cap_ps = opt_options["design_variables"]["blade"]["n_opt_struct"][spars_tereinf[1]]
        n_opt_te_ss = opt_options["design_variables"]["blade"]["n_opt_struct"][spars_tereinf[2]]
        n_opt_te_ps = opt_options["design_variables"]["blade"]["n_opt_struct"][spars_tereinf[3]]

        # Inputs strains
        self.add_input(
            "strainU_spar",
            val=np.zeros(n_span),
            desc="strain in spar cap on upper surface at location xu,yu_strain with loads P_strain",
        )
        self.add_input(
            "strainL_spar",
            val=np.zeros(n_span),
            desc="strain in spar cap on lower surface at location xl,yl_strain with loads P_strain",
        )
        self.add_input(
            "strainU_te",
            val=np.zeros(n_span),
            desc="strain in trailing edge on upper surface at location xu,yu_strain with loads P_strain",
        )
        self.add_input(
            "strainL_te",
            val=np.zeros(n_span),
            desc="strain in trailing edge on lower surface at location xl,yl_strain with loads P_strain",
        )

        # self.add_input("min_strainU_spar", val=0.0, desc="minimum strain in spar cap suction side")
        # self.add_input("min_strainL_spar", val=0.0, desc="minimum strain in spar cap pressure side")
        self.add_input("max_strainU_spar", val=1.0, desc="maximum strain in spar cap suction side")
        self.add_input("max_strainL_spar", val=1.0, desc="maximum strain in spar cap pressure side")
        self.add_input("max_strainU_te", val=1.0, desc="maximum strain in spar cap suction side")
        self.add_input("max_strainL_te", val=1.0, desc="maximum strain in spar cap pressure side")

        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        self.add_input(
            "s_opt_spar_cap_ss",
            val=np.zeros(n_opt_spar_cap_ss),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade spar cap suction side",
        )
        self.add_input(
            "s_opt_spar_cap_ps",
            val=np.zeros(n_opt_spar_cap_ps),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade spar cap pressure side",
        )
        self.add_input(
            "s_opt_te_ss",
            val=np.zeros(n_opt_te_ss),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade trailing edge suction side",
        )
        self.add_input(
            "s_opt_te_ps",
            val=np.zeros(n_opt_te_ps),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade trailing edge pressure side",
        )

        # Input frequencies
        self.add_input("rated_Omega", val=0.0, units="rpm", desc="rotor rotation speed at rated")
        self.add_input(
            "flap_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the flap direction",
        )
        self.add_input(
            "edge_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the edge direction",
        )
        self.add_input(
            "tors_mode_freqs",
            np.zeros(n_freq2),
            units="Hz",
            desc="Frequencies associated with mode shapes in the torsional direction",
        )

        self.add_discrete_input("blade_number", 3)

        # Outputs
        # self.add_output('constr_min_strainU_spar',     val=np.zeros(n_opt_spar_cap_ss), desc='constraint for minimum strain in spar cap suction side')
        # self.add_output('constr_min_strainL_spar',     val=np.zeros(n_opt_spar_cap_ps), desc='constraint for minimum strain in spar cap pressure side')
        self.add_output(
            "constr_max_strainU_spar",
            val=np.zeros(n_opt_spar_cap_ss),
            desc="constraint for maximum strain in spar cap suction side",
        )
        self.add_output(
            "constr_max_strainL_spar",
            val=np.zeros(n_opt_spar_cap_ps),
            desc="constraint for maximum strain in spar cap pressure side",
        )
        self.add_output(
            "constr_max_strainU_te",
            val=np.zeros(n_opt_te_ss),
            desc="constraint for maximum strain in trailing edge suction side",
        )
        self.add_output(
            "constr_max_strainL_te",
            val=np.zeros(n_opt_te_ps),
            desc="constraint for maximum strain in trailing edge pressure side",
        )
        self.add_output(
            "constr_flap_f_margin",
            val=np.zeros(n_freq2),
            desc="constraint on flap blade frequency such that ratio of 3P/f is above or below gamma with constraint <= 0",
        )
        self.add_output(
            "constr_edge_f_margin",
            val=np.zeros(n_freq2),
            desc="constraint on edge blade frequency such that ratio of 3P/f is above or below gamma with constraint <= 0",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Constraints on blade strains
        s = inputs["s"]
        s_opt_spar_cap_ss = inputs["s_opt_spar_cap_ss"]
        s_opt_spar_cap_ps = inputs["s_opt_spar_cap_ps"]
        s_opt_te_ss = inputs["s_opt_te_ss"]
        s_opt_te_ps = inputs["s_opt_te_ps"]

        strainU_spar = inputs["strainU_spar"]
        strainL_spar = inputs["strainL_spar"]
        strainU_te = inputs["strainU_te"]
        strainL_te = inputs["strainL_te"]

        max_strainU_spar = inputs["max_strainU_spar"]
        max_strainL_spar = inputs["max_strainL_spar"]
        max_strainU_te = inputs["max_strainU_te"]
        max_strainL_te = inputs["max_strainL_te"]

        # outputs['constr_min_strainU_spar'] = np.abs(np.interp(s_opt_spar_cap_ss, s, strainU_spar)) / np.abs(min_strainU_spar)
        # outputs['constr_min_strainL_spar'] = np.abs(np.interp(s_opt_spar_cap_ps, s, strainL_spar)) / np.abs(min_strainL_spar)
        outputs["constr_max_strainU_spar"] = np.abs(np.interp(s_opt_spar_cap_ss, s, strainU_spar)) / max_strainU_spar
        outputs["constr_max_strainL_spar"] = np.abs(np.interp(s_opt_spar_cap_ps, s, strainL_spar)) / max_strainL_spar
        outputs["constr_max_strainU_te"] = np.abs(np.interp(s_opt_te_ss, s, strainU_te)) / max_strainU_te
        outputs["constr_max_strainL_te"] = np.abs(np.interp(s_opt_te_ps, s, strainL_te)) / max_strainL_te

        # Constraints on blade frequencies
        threeP = discrete_inputs["blade_number"] * inputs["rated_Omega"] / 60.0
        flap_f = inputs["flap_mode_freqs"]
        edge_f = inputs["edge_mode_freqs"]
        tors_f = inputs["tors_mode_freqs"]
        gamma = self.options["modeling_options"]["WISDEM"]["RotorSE"]["gamma_freq"]
        outputs["constr_flap_f_margin"] = np.array(
            [min([threeP - (2 - gamma) * f, gamma * f - threeP]) for f in flap_f]
        ).flatten()
        outputs["constr_edge_f_margin"] = np.array(
            [min([threeP - (2 - gamma) * f, gamma * f - threeP]) for f in edge_f]
        ).flatten()

    # constraint, strain, and grid of each strain constraint
    STRAINS = (
        ("constr_max_strainU_spar", "strainU_spar", "s_opt_spar_cap_ss"),
        ("constr_max_strainL_spar", "strainL_spar", "s_opt_spar_cap_ps"),
        ("constr_max_strainU_te", "strainU_te", "s_opt_te_ss"),
        ("constr_max_strainL_te", "strainL_te", "s_opt_te_ps"),
    )

    def setup_partials(self):
        for of, strain, grid in self.STRAINS:
            n = self._var_rel2meta[grid]["size"]
            self.declare_partials(of, [strain, "s", "max_" + strain])
            self.declare_partials(of, grid, rows=np.arange(n), cols=np.arange(n))
        n = self._var_rel2meta["flap_mode_freqs"]["size"]
        for name in ("flap", "edge"):
            self.declare_partials("constr_{}_f_margin".format(name), name + "_mode_freqs", rows=np.arange(n), cols=np.arange(n))
            self.declare_partials("constr_{}_f_margin".format(name), "rated_Omega")

    def compute_partials(self, inputs, partials, discrete_inputs):
        for of, strain, grid in self.STRAINS:
            W, D = util.interp_weights(inputs[grid], inputs["s"])
            value, slope = W @ inputs[strain], D @ inputs[strain]
            scale = np.sign(value) / inputs["max_" + strain]
            partials[of, strain] = scale[:, np.newaxis] * W
            partials[of, grid] = scale * slope
            partials[of, "s"] = -(scale * slope)[:, np.newaxis] * W
            partials[of, "max_" + strain] = -np.abs(value) / inputs["max_" + strain] ** 2

        per_rpm = discrete_inputs["blade_number"] / 60.0
        threeP = per_rpm * inputs["rated_Omega"]
        gamma = self.options["modeling_options"]["WISDEM"]["RotorSE"]["gamma_freq"]
        for name in ("flap", "edge"):
            f = inputs[name + "_mode_freqs"]
            below = threeP - (2 - gamma) * f <= gamma * f - threeP
            of = "constr_{}_f_margin".format(name)
            partials[of, name + "_mode_freqs"] = np.where(below, gamma - 2, gamma)
            partials[of, "rated_Omega"] = np.where(below, per_rpm, -per_rpm)


class BladeRootSizing(ExplicitComponent):
    """
    Compute the minimum blade root fastener circle diameter given the blade root moment

    Parameters
    ----------
    rootD : float, [m]
        Blade root outer diameter / Chord at blade span station 0
    layer_thickness : numpy array[n_layers, n_span], [m]
        Thickness of the blade structural layers along blade span
    layer_start_nd : numpy array[n_layers, n_span]
        Non-dimensional start point defined along the outer profile of a layer along blade span
    layer_end_nd : numpy array[n_layers, n_span]
        Non-dimensional end point defined along the outer profile of a layer along blade span
    root_M : numpy array[3], [N*m]
        Blade root moment in blade coordinate system
    s_f : float
        Safety factor on maximum stress per fastener
    d_f : float, [m]
        Diameter of the fastener
    sigma_max : float , [Pa]
        Maxmim stress per fastener

    Returns
    -------
    d_r : float , [m]
        Recommended diameter of the blade root fastener circle
    ratio : float
        Ratio of recommended diameter over actual diameter. It can be constrained to be smaller than 1

    """

    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_layers = n_layers = rotorse_options["n_layers"]

        self.add_input("rootD", val=0.0, units="m", desc="Blade root outer diameter / Chord at blade span station 0")
        self.add_input(
            "layer_thickness",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the thickness of the layers of the blade structure. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "layer_start_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the non-dimensional start point defined along the outer profile of a layer. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "layer_end_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the non-dimensional end point defined along the outer profile of a layer. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_input("root_M", val=np.zeros(3), units="N*m", desc="Blade root moment in blade c.s.")
        self.add_input("s_f", val=rotorse_options["root_fastener_s_f"], desc="Safety factor")
        self.add_input("d_f", val=0.0, units="m", desc="Diameter of the fastener")
        self.add_input("sigma_max", val=0.0, units="Pa", desc="Max stress on bolt")

        self.add_output("d_r", val=0.0, units="m", desc="Root fastener circle diameter")
        self.add_output(
            "ratio",
            val=0.0,
            desc="Ratio of recommended diameter over actual diameter. It can be constrained to be smaller than 1",
        )

    def compute(self, inputs, outputs):
        Mxy = np.sqrt(inputs["root_M"][0] ** 2.0 + inputs["root_M"][1] ** 2.0)

        d_r = np.sqrt((48.0 * Mxy * inputs["s_f"]) / (np.pi**2.0 * inputs["sigma_max"] * inputs["d_f"]))

        d_r_actual = inputs["rootD"] - 0.5 * np.sum(inputs["layer_thickness"][self.first_sector(inputs), 0])

        ratio = d_r / d_r_actual

        outputs["d_r"] = d_r
        outputs["ratio"] = ratio

    def first_sector(self, inputs):
        """Layers at the first of the start and end points around the root section"""
        start, end = np.real(inputs["layer_start_nd"][:, 0]), np.real(inputs["layer_end_nd"][:, 0])
        first = min(start.min(), end.min())
        return (start <= first) & (end >= first)

    def setup_partials(self):
        self.declare_partials("*", ["s_f", "d_f", "sigma_max"])
        self.declare_partials("*", "root_M", rows=[0, 0], cols=[0, 1])
        self.declare_partials("ratio", "rootD")
        self.declare_partials("ratio", "layer_thickness", rows=np.zeros(self.n_layers, dtype=int), cols=np.arange(self.n_layers) * self.n_span)

    def compute_partials(self, inputs, partials):
        Mx, My, _ = inputs["root_M"]
        s_f, d_f, sigma_max = (inputs[k][0] for k in ("s_f", "d_f", "sigma_max"))
        M2 = Mx**2 + My**2
        d_r = np.sqrt(48.0 * np.sqrt(M2) * s_f / (np.pi**2.0 * sigma_max * d_f))
        first = self.first_sector(inputs)
        actual = inputs["rootD"][0] - 0.5 * np.sum(inputs["layer_thickness"][first, 0])
        for of, scale in (("d_r", 1.0), ("ratio", 1.0 / actual)):
            partials[of, "root_M"] = 0.5 * scale * d_r * np.array([Mx, My]) / (M2 if M2 > 0.0 else 1.0)
            partials[of, "s_f"] = 0.5 * scale * d_r / s_f
            partials[of, "d_f"] = -0.5 * scale * d_r / d_f
            partials[of, "sigma_max"] = -0.5 * scale * d_r / sigma_max
        partials["ratio", "rootD"] = -d_r / actual**2
        partials["ratio", "layer_thickness"] = 0.5 * d_r / actual**2 * first


class RotorStructure(Group):
    # OpenMDAO group to compute the blade elastic properties, deflections, and loading
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")
        self.options.declare("freq_run")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]
        freq_run = self.options["freq_run"]

        # Load blade with rated conditions and compute aerodynamic forces
        promoteListAeroLoads = [
            "r",
            "theta",
            "chord",
            "Rtip",
            "Rhub",
            "hub_height",
            "precone",
            "precurve",
            "precurveTip",
            "tilt",
            "airfoils_aoa",
            "airfoils_Re",
            "airfoils_cl",
            "airfoils_cd",
            "airfoils_cm",
            "nBlades",
            "rho",
            "mu",
            "Omega_load",
            "pitch_load",
            "shearExp",
            "hubloss",
            "tiploss",
            "wakerotation",
            "usecd",
            "yaw",
        ]
        # self.add_subsystem('aero_rated',        CCBladeLoads(modeling_options = modeling_options), promotes=promoteListAeroLoads)

        aeroelastic = modeling_options["WISDEM"]["RotorSE"].get("aeroelastic_deflection", False)
        if aeroelastic:  # loads on the bent and twisted blade, in balance with its shape
            self.add_subsystem(
                "aero_gust",
                DeflectedBladeLoads(modeling_options=modeling_options),
                promotes=promoteListAeroLoads + ["nSector", "presweep", "presweepTip", "section_offset_y", "K", "I"],
            )
        else:
            self.add_subsystem(
                "aero_gust", CCBladeLoads(modeling_options=modeling_options), promotes=promoteListAeroLoads + ["nSector"]
            )
        # self.add_subsystem('aero_storm_1yr',    CCBladeLoads(modeling_options = modeling_options), promotes=promoteListAeroLoads)
        # self.add_subsystem('aero_storm_50yr',   CCBladeLoads(modeling_options = modeling_options), promotes=promoteListAeroLoads)
        # Add centrifugal and gravity loading to aero loading
        #promotes = ["tilt", "theta", "rhoA", "z", "totalCone", "z_az"]
        self.add_subsystem(
            "curvature",
            BladeCurvature(modeling_options=modeling_options),
            promotes=["r", "precone", "precurve", "presweep", "blade_cg_hubcs", "3d_curv", "x_az", "y_az", "z_az"],
        )
        promoteListTotalBladeLoads = ["r", "theta", "tilt", "rhoA", "3d_curv", "z_az"]
        self.add_subsystem(
            "tot_loads_gust", TotalBladeLoads(modeling_options=modeling_options), promotes=promoteListTotalBladeLoads
        )
        # self.add_subsystem('tot_loads_rated',       TotalBladeLoads(modeling_options = modeling_options),      promotes=promoteListTotalBladeLoads)
        # self.add_subsystem('tot_loads_storm_1yr',   TotalBladeLoads(modeling_options = modeling_options),      promotes=promoteListTotalBladeLoads)
        # self.add_subsystem('tot_loads_storm_50yr',  TotalBladeLoads(modeling_options = modeling_options),      promotes=promoteListTotalBladeLoads)
        promoteListFrame3DD = [
            "x_az",
            "y_az",
            "z_az",
            "theta",
            "r",
            "A",
            "EA",
            "EIxx",
            "EIyy",
            "EIxy",
            "GJ",
            "rhoA",
            "rhoJ",
        ]
        self.add_subsystem("frame", RunFrame3DD(modeling_options=modeling_options), promotes=promoteListFrame3DD)
        promoteListStrains = [
            "chord",
            "EA",
            "A",
            "xu_spar",
            "xl_spar",
            "yu_spar",
            "yl_spar",
            "xu_te",
            "xl_te",
            "yu_te",
            "yl_te",
        ]

        self.add_subsystem("strains", ComputeStrains(modeling_options=modeling_options), promotes=promoteListStrains)
        self.add_subsystem("tip_pos", TipDeflection(), promotes=["tilt"] if aeroelastic else ["tilt", "pitch_load"])
        performance = modeling_options["WISDEM"]["RotorSE"].get("aeroelastic_performance", False)
        self.add_subsystem(
            "aero_hub_loads",
            (DeflectedHubLoads if performance else CCBladeEvaluate)(modeling_options=modeling_options),
            promotes=promoteListAeroLoads + ["presweep", "presweepTip"] + (BEAM_INPUTS if performance else []),
        )
        if not modeling_options["user_elastic"]["blade"]:

            self.add_subsystem(
                "constr", DesignConstraints(modeling_options=modeling_options, opt_options=opt_options), promotes=["s"]
            )

            # Can't do sizing with user defined blade elastic properties
            self.add_subsystem("brs", BladeRootSizing(rotorse_options=modeling_options["WISDEM"]["RotorSE"]))


        # if modeling_options['rotorse']['FatigueMode'] > 0:
        #     promoteListFatigue = ['r', 'gamma_f', 'gamma_m', 'E', 'Xt', 'Xc', 'x_tc', 'y_tc', 'EIxx', 'EIyy', 'pitch_axis', 'chord', 'layer_name', 'layer_mat', 'definition_layer', 'sc_ss_mats','sc_ps_mats','te_ss_mats','te_ps_mats','rthick']
        #     self.add_subsystem('fatigue', BladeFatigue(modeling_options = modeling_options, opt_options = opt_options), promotes=promoteListFatigue)

        # Aero loads to total loads
        self.connect("aero_gust.loads_Px", "tot_loads_gust.aeroloads_Px")
        self.connect("aero_gust.loads_Py", "tot_loads_gust.aeroloads_Py")
        self.connect("aero_gust.loads_Pz", "tot_loads_gust.aeroloads_Pz")
        # self.connect('aero_rated.loads_Px',     'tot_loads_rated.aeroloads_Px')
        # self.connect('aero_rated.loads_Py',     'tot_loads_rated.aeroloads_Py')
        # self.connect('aero_rated.loads_Pz',     'tot_loads_rated.aeroloads_Pz')
        # self.connect('aero_storm_1yr.loads_Px', 'tot_loads_storm_1yr.aeroloads_Px')
        # self.connect('aero_storm_1yr.loads_Py', 'tot_loads_storm_1yr.aeroloads_Py')
        # self.connect('aero_storm_1yr.loads_Pz', 'tot_loads_storm_1yr.aeroloads_Pz')
        # self.connect('aero_storm_50yr.loads_Px', 'tot_loads_storm_50yr.aeroloads_Px')
        # self.connect('aero_storm_50yr.loads_Py', 'tot_loads_storm_50yr.aeroloads_Py')
        # self.connect('aero_storm_50yr.loads_Pz', 'tot_loads_storm_50yr.aeroloads_Pz')

        # Total loads to bending moments
        self.connect("tot_loads_gust.Px_af", "frame.Px_af")
        self.connect("tot_loads_gust.Py_af", "frame.Py_af")
        self.connect("tot_loads_gust.Pz_af", "frame.Pz_af")

        # Moments to strains
        self.connect("frame.alpha", "strains.alpha")
        self.connect("frame.M1", "strains.M1")
        self.connect("frame.M2", "strains.M2")
        self.connect("frame.F3", "strains.F3")
        self.connect("frame.EI11", "strains.EI11")
        self.connect("frame.EI22", "strains.EI22")

        # Blade distributed deflections to tip deflection
        for k in ("dx", "dy", "dz"):
            self.connect(("aero_gust." if aeroelastic else "frame.") + k, "tip_pos.{}_tip".format(k), src_indices=[-1])
        if not aeroelastic:  # the other deflections are already in the azimuthal c.s., without pitch and cone
            self.connect("3d_curv", "tip_pos.3d_curv_tip", src_indices=[-1])

        # Strains from frame3dd to constraint
        if not modeling_options["user_elastic"]["blade"]:
            # TODO YL: no constr component, remove the above conditional when the constr component is enabled for user defined blade
            self.connect("strains.strainU_spar", "constr.strainU_spar")
            self.connect("strains.strainL_spar", "constr.strainL_spar")
            self.connect("strains.strainU_te", "constr.strainU_te")
            self.connect("strains.strainL_te", "constr.strainL_te")

            self.connect("frame.flap_mode_freqs", "constr.flap_mode_freqs")
            self.connect("frame.edge_mode_freqs", "constr.edge_mode_freqs")
            self.connect("frame.tors_mode_freqs", "constr.tors_mode_freqs")

            # Blade root moment to blade root sizing
            self.connect("frame.root_M", "brs.root_M")


def calc_axis_intersection(xy_coord, rotation, offset, p_le_d, side, thk=0.0):
    # dimentional analysis that takes a rotation and offset from the pitch axis and calculates the airfoil intersection
    # rotation
    offset_x = offset * np.cos(rotation) + p_le_d[0]
    offset_y = offset * np.sin(rotation) + p_le_d[1]

    m_rot = np.sin(rotation) / np.cos(rotation)  # slope of rotated axis
    plane_rot = [m_rot, -1 * m_rot * p_le_d[0] + p_le_d[1]]  # coefficients for rotated axis line: a1*x + a0

    m_intersection = np.sin(rotation + np.pi / 2.0) / np.cos(
        rotation + np.pi / 2.0
    )  # slope perpendicular to rotated axis
    plane_intersection = [
        m_intersection,
        -1 * m_intersection * offset_x + offset_y,
    ]  # coefficients for line perpendicular to rotated axis line at the offset: a1*x + a0

    # intersection between airfoil surface and the line perpendicular to the rotated/offset axis
    y_intersection = np.polyval(plane_intersection, xy_coord[:, 0])

    idx_le = np.argmin(xy_coord[:, 0])
    xy_coord_arc = util.arc_length(xy_coord)
    arc_L = xy_coord_arc[-1]
    xy_coord_arc /= arc_L

    idx_inter = np.argwhere(
        np.diff(np.sign(xy_coord[:, 1] - y_intersection))
    ).flatten()  # find closest airfoil surface points to intersection

    midpoint_arc = []
    for sidei in side:
        if sidei.lower() == "suction":
            tangent_line = np.polyfit(
                xy_coord[idx_inter[0] : idx_inter[0] + 2, 0], xy_coord[idx_inter[0] : idx_inter[0] + 2, 1], 1
            )
        elif sidei.lower() == "pressure":
            tangent_line = np.polyfit(
                xy_coord[idx_inter[1] : idx_inter[1] + 2, 0], xy_coord[idx_inter[1] : idx_inter[1] + 2, 1], 1
            )

        midpoint_x = (tangent_line[1] - plane_intersection[1]) / (plane_intersection[0] - tangent_line[0])
        midpoint_y = (
            plane_intersection[0]
            * (tangent_line[1] - plane_intersection[1])
            / (plane_intersection[0] - tangent_line[0])
            + plane_intersection[1]
        )

        # convert to arc position
        if sidei.lower() == "suction":
            x_half = xy_coord[: idx_le + 1, 0]
            arc_half = xy_coord_arc[: idx_le + 1]

        elif sidei.lower() == "pressure":
            x_half = xy_coord[idx_le:, 0]
            arc_half = xy_coord_arc[idx_le:]

        midpoint_arc.append(remap2grid(x_half, arc_half, midpoint_x, spline=interp1d))

    return midpoint_arc
