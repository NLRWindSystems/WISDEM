"""Response of the whole turbine to turbulent wind and waves in WISDEM, with RAWT.

The other files of this folder are a copy of https://github.com/gbarter/RAWT, which stays the source of the method: change them there.
This file and platform_inputs.py belong to WISDEM.  It makes the turbine for RAWT from the variables of WISDEM, and compares its results with limits.
"""

import numpy as np
import openmdao.api as om
from scipy.special import gamma as gamma_function

from wisdem.commonse import gravity
from wisdem.commonse.component import STEP, ExplicitComponent, MatrixFreeComponent
from wisdem.commonse.cylinder_member import CylinderPostFrame, get_nfull
from wisdem.commonse.turbine_constraints import TipDeflectionConstraint
from wisdem.drivetrainse.load_factors import PLACES

from .fixed import Fixed
from .aero import RotorModel, rotor_inputs
from .floating import Floating
from .inputs.windio import _control
from . import welds
from .fatigue import Detail, RotorFatigue
from .platform_inputs import PlatformInputs, PlatformLimits
from .turbine import Blade, BladeStructure, Case, Member, NacelleAssembly, Rotor, Site, Turbine, Waves
from .wisdem import strain_factors

RPM = np.pi / 30
HIGH_PASS = 0.01042  # rad/s, corner of the filter of ROSCO for the slow motion of the nacelle
LAMINATES = 4  # spar caps on the suction and pressure side, and the reinforcements of the trailing edge there

# Sea states for a wind speed (m/s) if the options have none: significant height (m) and peak period (s), like those at a site in the North Sea
SEA = np.array([[4.0, 1.1, 8.0], [8.0, 1.3, 7.5], [14.0, 2.3, 8.1], [20.0, 3.6, 9.3], [25.0, 4.9, 10.5]])


def load_cases(options, turbulence_class, offshore):
    """Load cases of RAWT from the options, first those for fatigue, and the number of these."""
    speeds = [float(x) for x in options["wind_speeds"]]
    if not speeds or np.any(np.diff(speeds) <= 0):
        raise ValueError("RAWT: wind_speeds must be a list of increasing numbers")
    sea = []
    for k, name in ((1, "wave_heights"), (2, "wave_periods")):
        x = options[name]
        if len(x) not in (0, len(speeds)):
            raise ValueError("RAWT: {} needs a value for each of the wind_speeds".format(name))
        sea.append(list(x) if len(x) else np.interp(speeds, SEA[:, 0], SEA[:, k]))
    turbulence = options["turbulence"] or turbulence_class
    peak = options["wave_peak_factor"] or None
    waves = lambda height, period: [Waves(float(height), float(period), gamma=peak)] if offshore and height > 0 else []
    cases = [Case(U, turbulence=turbulence, waves=waves(h, t)) for U, h, t in zip(speeds, *sea)]
    for x in options["extreme_cases"]:
        cases.append(Case(float(x["wind_speed"]), turbulence=float(x["turbulence"]), status=x["status"], waves=waves(x["wave_height"], x["wave_period"])))
    return cases, len(speeds)


def bin_probabilities(speeds, low, high, mean, shape):
    """Fraction of the time around each wind speed, from the Weibull distribution.  The bins meet halfway and end at cut-in and cut-out."""
    edges = np.concatenate(([low], 0.5 * (np.asarray(speeds)[1:] + np.asarray(speeds)[:-1]), [high]))
    scale = mean / gamma_function(1 + 1 / shape)
    return np.diff(-np.exp(-((edges / scale) ** shape)))


class Layout:
    """Places of sections along the pile and the tower, which follow from the modeling options.

    n_full, n_pile : int
        nodes of the refined grid of both, and sections of it that belong to the pile
    nodes : array
        nodes between which the wall is constant, and the diameter linear
    """

    def __init__(self, modeling_options):
        opt = modeling_options["WISDEM"]
        t = opt["TowerSE"]
        self.monopile, self.floating = (bool(modeling_options["flags"][k]) for k in ("monopile", "floating"))
        self.offshore = self.monopile or self.floating
        n_tower = get_nfull(t["n_height"], nref=t["n_refine"])
        nodes = np.arange(t["n_height"]) * t["n_refine"]
        self.n_pile = 0
        if self.monopile:
            p = opt["FixedBottomSE"]
            self.n_pile = get_nfull(p["n_height"], nref=p["n_refine"]) - 1
            nodes = np.concatenate((np.arange(p["n_height"] - 1) * p["n_refine"], self.n_pile + nodes))
        self.n_full = self.n_pile + n_tower
        self.nodes = nodes
        self.foot = int(np.flatnonzero(nodes == self.n_pile)[0])  # of the tower, in nodes
        self.n_tower = t["n_height"]


class TurbineLoads(MatrixFreeComponent):
    """Loads and motions of a turbine on land, on a monopile or on a floating platform in turbulent wind and waves, from RAWT.

    The derivatives with respect to diameters, walls, and the mass of the rotor and nacelle are exact.  For all other inputs they are finite differences along
    the direction of the design variable, with one more analysis for each design variable.  This needs the forward mode of OpenMDAO.  For a floating turbine this holds
    for all inputs, since exact derivatives take longer than that.

    With the options blade_fatigue and drivetrain_fatigue there are also loads of blades and drivetrain.  Their changes with the tower, the pile, and the mass
    of the rotor and nacelle are small and left out.

    Inputs
    ------
    z, outer_diameter : numpy array[n_full], [m]
        nodes of pile and tower from bottom to top, with z = 0 at the ground or the water
    thickness, E, G, rho : numpy array[n_full-1]
        of the sections.  The density includes the outfitting
    lumped_mass : numpy array[n_tower], [kg]
        masses at the nodes of the tower
    rna_mass, rna_cm, rna_I : [kg], [m], [kg*m**2]
        rotor and nacelle, with the center of mass from the top of the tower, and the inertia about the top of the tower
    V, Omega, pitch : numpy array[n_pc], [m/s], [rpm], [deg]
        steady operation of the rotor

    Returns
    -------
    moment_spectral : numpy array[n_full-1, n_case, 2, 4], [(N*m)**2 * Hz**n]
        moments of the orders n = 0, 1, 2 and 4 of the spectrum of the bending moment fore-aft and side-side at the lower end of each section
    cylinder_Fz, cylinder_Vx, cylinder_Vy, cylinder_Mxx, cylinder_Myy, cylinder_Mzz : numpy array[n_full-1, n_case]
        largest loads in 10 minutes at the lower end of each section.  The shear force is the slope of the bending moment, and torsion is left out
    acceleration : numpy array[n_case, 2], [m/s**2]
        largest acceleration of the top of the tower fore-aft and side-side
    overspeed : numpy array[n_case]
        largest speed of the rotor relative to rated speed
    frequencies : numpy array[4], or [8] for a floating turbine, [Hz]
        of the tower with its support and the rotor, in the first load case
    blade_del, blade_mean : numpy array[n_case, 4, n_place]
        strain of both spar caps and both reinforcements of the trailing edge at the places along the blade: range that has the damage of all cycles if it comes once
        per second, and mean
    shaft_del, bedplate_del : numpy array[n_case, 2, n_place], [Pa]
        the same for stress, with both slopes of the S-N curve
    platform_max : numpy array[n_case, 6]
        largest surge, sway, heave (m), roll, pitch and yaw (rad) of a floating platform in 10 minutes, with the mean, at the still water line
    tension_mean, tension_max : numpy array[n_case, n_lines], [N]
        mean and largest tension of the mooring lines at the platform
    fill : float
        filled fraction of the spaces for variable ballast, or 0 if there are none
    tip_deflection : float, [m]
        largest one towards the tower in 10 minutes, in all load cases
    """

    derivative_method = "fd"
    fd_step = 1e-6  # small, because loads of stalled sections can jump by a little
    fd_step_floating = 1e-4  # for the inputs in `smooth`, which do not change the loads of the rotor: slow motions have rounding errors of 1e-8
    few = 0  # a step along the whole direction, not for each input
    EXACT = ("outer_diameter", "thickness", "rna_mass", "rna_cm", "rna_I")
    RESULTS = ("moment_spectral", "moment_max", "axial_mean", "acceleration_max", "speed_max", "frequency")

    POINTS = tuple(k + side + part for part in ("_spar", "_te") for side in "ul" for k in "xy")
    LOCAL = ("EA", "EI11", "EI22", "alpha", "shaft_load2stress", "bedplate_load2stress") + POINTS  # from loads to stresses: the loads stay

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("n_shaft", default=0, desc="places in the shaft")
        self.options.declare("n_bedplate", default=0)

    def setup(self):
        opt = self.options["modeling_options"]
        self.layout, self.given = Layout(opt), opt["rawt"]
        self.opt = own = opt["WISDEM"]["RAWT"]
        rotor = opt["WISDEM"]["RotorSE"]
        n, n_span, n_aoa, n_Re = self.layout.n_full, rotor["n_span"], rotor["n_aoa"], rotor["n_Re"]
        self.cases, self.n_fatigue = load_cases(own, self.given["turbulence_class"], self.layout.offshore)
        n_case = len(self.cases)

        add = self.add_input
        add("z", np.zeros(n), units="m")
        add("outer_diameter", np.zeros(n), units="m")
        add("thickness", np.zeros(n - 1), units="m")
        add("E", np.zeros(n - 1), units="Pa")
        add("G", np.zeros(n - 1), units="Pa")
        add("rho", np.zeros(n - 1), units="kg/m**3")
        add("lumped_mass", np.zeros(self.layout.n_tower), units="kg")
        add("tower_cd", -np.ones(self.layout.n_tower))
        add("rna_mass", 0.0, units="kg")
        add("rna_cm", np.zeros(3), units="m")
        add("rna_I", np.zeros(6), units="kg*m**2")

        add("r", np.zeros(n_span), units="m")
        add("chord", np.zeros(n_span), units="m")
        add("theta", np.zeros(n_span), units="deg")
        add("precurve", np.zeros(n_span), units="m")
        add("presweep", np.zeros(n_span), units="m")
        add("precurve_tip", 0.0, units="m")
        add("presweep_tip", 0.0, units="m")
        add("airfoils_aoa", np.zeros(n_aoa), units="deg")
        add("airfoils_Re", np.zeros(n_Re))
        for k in ("cl", "cd", "cm"):
            add("airfoils_" + k, np.zeros((n_span, n_aoa, n_Re)))
        add("precone", 0.0, units="deg")
        add("tilt", 0.0, units="deg")
        add("hub_height", 0.0, units="m")
        add("overhang", 0.0, units="m")
        for k, unit in (("V", "m/s"), ("Omega", "rpm"), ("pitch", "deg")):
            add(k, np.zeros(rotor["n_pc"]), units=unit)
        add("rated_Omega", 1.0, units="rpm")
        add("fine_pitch", 0.0, units="deg")
        add("blades_I", np.zeros(6), units="kg*m**2")
        add("hub_I", np.zeros(6), units="kg*m**2")
        add("generator_rotor_I", np.zeros(3), units="kg*m**2")
        add("gear_ratio", 1.0)
        self.structure = own["blade_shapes"] > 0 or own["drivetrain_fatigue"]  # of the blades is needed
        if self.structure:
            add("rhoA", np.zeros(n_span), units="kg/m")
            for k in ("EIxx", "EIyy", "EIxy"):
                add(k, np.zeros(n_span), units="N*m**2")

        add("rho_air", 1.225, units="kg/m**3")
        add("mu_air", 1.81e-5, units="kg/(m*s)")
        add("shear_exp", 0.2)
        if self.layout.offshore:
            add("rho_water", 1025.0, units="kg/m**3")
            add("water_depth", 0.0, units="m")
            add("transition_piece_mass", 0.0, units="kg")
        self.platform, self.exact, self.smooth = None, self.EXACT, ()
        if self.layout.floating:
            self.platform, self.exact = PlatformInputs(opt), ()
            self.smooth = {*self.platform.add_inputs(self), *self.EXACT, "platform_pitch_period"}
            add("platform_pitch_period", 30.0, units="s")
        if self.layout.monopile:
            add("gravity_foundation_mass", 0.0, units="kg")
            self.soil = opt["WISDEM"]["FixedBottomSE"]["soil_springs"]
            if self.soil:
                add("G_soil", 0.0, units="N/m**2")
                add("nu_soil", 0.0)
        self.add_discrete_input("n_blades", 3)
        self.add_discrete_input("upwind", True)

        out = self.add_output
        out("moment_spectral", np.zeros((n - 1, n_case, 2, 4)))
        out("cylinder_Fz", np.zeros((n - 1, n_case)), units="N")
        out("cylinder_Vx", np.zeros((n - 1, n_case)), units="N")
        out("cylinder_Vy", np.zeros((n - 1, n_case)), units="N")
        out("cylinder_Mxx", np.zeros((n - 1, n_case)), units="N*m")
        out("cylinder_Myy", np.zeros((n - 1, n_case)), units="N*m")
        out("cylinder_Mzz", np.zeros((n - 1, n_case)), units="N*m")
        out("acceleration", np.zeros((n_case, 2)), units="m/s**2")
        out("overspeed", np.zeros(n_case))
        out("frequencies", np.zeros(8 if self.layout.floating else 4), units="Hz")
        if self.platform:
            n_lines = len(self.platform.mooring["line_ends"])
            out("platform_max", np.zeros((n_case, 6)))
            out("tension_mean", np.zeros((n_case, n_lines)), units="N")
            out("tension_max", np.zeros((n_case, n_lines)), units="N")
            out("fill", 0.0)
        if own["blade_fatigue"]:
            if not own["blade_shapes"]:
                raise ValueError("RAWT: blade_fatigue needs blade_shapes of 1 or more")
            add("EA", np.ones(n_span), units="N")
            for k in ("EI11", "EI22"):
                add(k, np.ones(n_span), units="N*m**2")
            add("alpha", np.zeros(n_span), units="deg")
            for k in self.POINTS:
                add(k, np.zeros(n_span))  # m
            shape = n_case, LAMINATES, len(own["blade_sections"])
            out("blade_del", np.zeros(shape))
            out("blade_mean", np.zeros(shape))
            out("tip_deflection", 0.0, units="m")
        if own["drivetrain_fatigue"]:
            for k, curve in zip(("shaft", "bedplate"), (own["shaft_class"], own["bedplate_class"])):
                n_place = self.options["n_" + k]
                add(k + "_load2stress", np.zeros((n_place, 3, 6) if k == "shaft" else (n_place, 6)), units="1/m**2")
                out(k + "_del", np.zeros((n_case, 2, n_place)), units="Pa")
        self.elements = own["n_elements"]  # the layout of the first model, after it
        self._state = self._exact = None
        self._gain = None, 0.0  # for the feedback of the nacelle, with the inputs that it depends on

    def setup_partials(self):
        self.declare_partials("*", "*")

    # ---- the turbine ----
    @staticmethod
    def _walls(z, D, *sections):
        """Properties at both ends of each section, so that walls and materials have steps between the sections."""
        twice = lambda x: np.repeat(x, 2)
        return (twice(z)[1:-1], twice(D)[1:-1]) + tuple(twice(x) for x in sections)

    def _tube(self, inputs, name, nodes, drag, mass):
        """Tower or monopile between some of the nodes."""
        z, D, t, E, G, rho = self._walls(
            inputs["z"][nodes], inputs["outer_diameter"][nodes], *(inputs[k][nodes[:-1]] for k in ("thickness", "E", "G", "rho")))  # fmt: skip
        n, ends = len(z), np.array([[0.0, 0.0, z[0]], [0.0, 0.0, z[-1]]])
        pile = name == "monopile"
        return Member(name, name, ends, (z - z[0]) / (z[-1] - z[0]), D, t, E, G, rho, np.stack((drag, drag), 1), np.full((n, 2), mass), diffraction=pile, flooded=pile)

    @staticmethod
    def nacelle(mass, cm, inertia):
        """The ten values of RAWT for the rotor and nacelle: mass, center, and the inertia about this center.  Also for complex numbers."""
        x, y, z = cm
        shift = np.array([y * y + z * z, x * x + z * z, x * x + y * y, -x * y, -x * z, -y * z])
        return np.concatenate((np.reshape(mass, 1), cm, inertia - mass * shift))

    def turbine(self, inputs, discrete_inputs):
        """The `rawt.Turbine` for the inputs."""
        if not discrete_inputs["upwind"]:
            raise NotImplementedError("RAWT: turbines with a downwind rotor are not connected yet")
        x, L = {k: inputs[k] for k in inputs}, self.layout
        # the middle of equal parts of the blade
        r, n = x["r"], self.opt["n_sections"]
        at = r[0] + (np.arange(n) + 0.5) / n * (r[-1] - r[0])
        i = np.clip(np.searchsorted(r, at) - 1, 0, len(r) - 2)
        a = (at - r[i]) / (r[i + 1] - r[i])
        along = lambda v: v[i] * (1 - a).reshape((-1,) + (1,) * (v.ndim - 1)) + v[i + 1] * a.reshape((-1,) + (1,) * (v.ndim - 1))
        structure = None
        if self.structure:
            structure = BladeStructure((r - r[0]) / (r[-1] - r[0]), x["rhoA"], x["EIyy"], x["EIxx"], x["theta"], x["EIxy"], self.opt["blade_damping"])
        blade = Blade(
            at, along(x["chord"]), along(x["theta"]), along(x["precurve"]), along(x["presweep"]), r[0], r[-1], x["precurve_tip"][0], x["presweep_tip"][0],
            x["airfoils_aoa"], x["airfoils_Re"], *(along(x["airfoils_" + k]) for k in ("cl", "cd", "cm")), structure)  # fmt: skip
        gear = x["gear_ratio"][0]
        generator = self.opt["generator_inertia"] if self.opt["generator_inertia"] >= 0 else x["generator_rotor_I"][0]
        rotor = Rotor(
            blade, int(discrete_inputs["n_blades"]), x["precone"][0], x["tilt"][0], x["hub_height"][0], x["overhang"][0], True, gear,
            rated_speed=x["rated_Omega"][0], inertia=x["blades_I"][0] + x["hub_I"][0], generator_inertia=generator * gear**2,
            U=x["V"], Omega=x["Omega"], pitch=x["pitch"])  # fmt: skip
        control = _control(self.given["control"])
        if control is not None:
            control.fine_pitch = x["fine_pitch"][0]

        if L.floating and control is not None and self.opt["nacelle_feedback"]:
            control.float_kp = self.opt["nacelle_feedback_gain"]  # 0: see below
            control.float_filter, control.float_damping, control.float_high_pass = 2 * np.pi / x["platform_pitch_period"][0], 1.0, HIGH_PASS
        nodes, foot, z = L.nodes, L.foot, x["z"]
        cd = np.where(x["tower_cd"] >= 0, x["tower_cd"], self.opt["tower_cd"])
        members = [self._tube(x, "tower", nodes[foot:], np.repeat(cd, 2)[1:-1], 1.0)]
        masses = [(m, np.array([0.0, 0.0, z[k]])) for m, k in zip(x["lumped_mass"], nodes[foot:]) if m != 0]
        site = Site(rho_air=x["rho_air"][0], mu_air=x["mu_air"][0], shear=x["shear_exp"][0], gravity=gravity)
        transition, moorings = 0.0, None
        if L.offshore:
            site.depth, site.rho_water, transition = x["water_depth"][0], x["rho_water"][0], x["transition_piece_mass"][0]
        if L.floating:
            members += [self.platform.member(k, x) for k in range(len(self.platform.names))]
            moorings = self.platform.moorings(x)
            masses += self.platform.masses(x)
        if L.monopile:
            pile = nodes[: foot + 1]
            o = self.opt
            members.insert(0, self._tube(x, "monopile", pile, np.full(2 * foot, o["monopile_cd"]), o["monopile_ca"]))
            if self.soil:
                fixed = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
                site.soil_shear_modulus, site.soil_poisson, site.soil_damping = x["G_soil"][0], x["nu_soil"][0], o["soil_damping"]
                site.soil_profile, site.soil_factor = fixed["soil_profile"], fixed["soil_reaction_factor"]
            if x["gravity_foundation_mass"][0] > 0:
                masses.append((x["gravity_foundation_mass"][0], np.array([0.0, 0.0, z[0]])))
        nacelle = self.nacelle(x["rna_mass"], x["rna_cm"], x["rna_I"])
        out = Turbine(
            "WISDEM", "floating" if L.floating else "monopile" if L.monopile else "onshore", members, site, self.cases, rotor=rotor, control=control,
            nacelle=NacelleAssembly(nacelle[0], nacelle[1:4], nacelle[4:]), transition_mass=transition, point_masses=masses, mooring=moorings, source="WISDEM")  # fmt: skip
        if L.floating and self.opt["platform_yaw_stiffness"]:
            out.platform_stiffness = np.diag([0.0, 0.0, 0.0, 0.0, 0.0, self.opt["platform_yaw_stiffness"]])
        if L.floating and control is not None and self.opt["nacelle_feedback"] and control.float_kp == 0:
            key = rotor_inputs(out)
            if self._gain[0] != key:
                self._gain = key, RotorModel(out, n_azimuth=12, tower_shadow=False).floating_gain(x["hub_height"][0])
            control.float_kp = self._gain[1]
        return out

    def analysis(self, inputs, discrete_inputs, like=None):
        """The analysis for the inputs, which uses what is the same in another one, `like`."""
        o = self.opt
        damping = o["damping"]
        damping = [tuple(x) for x in damping] if np.ndim(damping) == 2 else float(np.ravel(damping)[0])
        more = dict(panels=o["panel_method"], spacing=o["strip_length"]) if self.layout.floating else {}
        return (Floating if self.layout.floating else Fixed)(
            self.turbine(inputs, discrete_inputs), damping=damping, n_elements=self.elements,
            blade_shapes=o["blade_shapes"], multiples=o["multiples"], workers=o["parallel_cases"], like=like, **more)  # fmt: skip

    # ---- results ----
    def _maps(self, z, heights):
        """Matrices from values at the heights of RAWT to the lower end of each section, and to the slope of them over the section.  Nothing acts in the
        part of a pile below the sea floor if it is clamped there."""
        n, m = len(z), len(heights)
        x = np.zeros((n, m))
        for k, y in enumerate(z):
            if y < heights[0] - 1e-6:
                continue
            i = int(np.clip(np.searchsorted(heights, y + 1e-6) - 1, 0, m - 2))
            a = (y - heights[i]) / (heights[i + 1] - heights[i])  # above the last height: the line goes on
            x[k, i], x[k, i + 1] = 1 - a, a
        slope = (x[1:] - x[:-1]) / np.diff(z)[:, None]
        slope[z[:-1] < heights[0] - 1e-6] = 0.0
        return x[:-1], slope

    def _results(self, a, z, rated, res):
        """Outputs from results of RAWT, which may also be changes of them, with signs from the analysis itself."""
        now = a.run(keep=False)
        at, slope = self._maps(z, a.heights)
        M = np.moveaxis(res["moment_max"], 0, 1)  # (height, case, direction)
        sign = np.sign(np.einsum("sh,hcd->scd", slope, np.moveaxis(now["moment_max"], 0, 1)))
        V = sign * np.einsum("sh,hcd->scd", slope, M)
        M = np.einsum("sh,hcd->scd", at, M)
        more = {}
        if self.platform:
            more = {k: res[k] for k in ("platform_max", "tension_mean", "tension_max")} | {"fill": res["fill"][:1] if "fill" in res else np.zeros(1)}
        return more | {
            "moment_spectral": np.einsum("sh,chdn->scdn", at, res["moment_spectral"]),
            "cylinder_Fz": at @ res["axial_mean"].T,
            "cylinder_Vx": V[:, :, 0],
            "cylinder_Vy": V[:, :, 1],
            "cylinder_Myy": M[:, :, 0],
            "cylinder_Mxx": M[:, :, 1],
            "cylinder_Mzz": np.zeros(M.shape[:2]),
            "acceleration": res["acceleration_max"],
            "overspeed": res["speed_max"] / (rated * RPM),
            "frequencies": res["frequency"][0],
        }

    def _rotor(self, a, x):
        """Outputs for blades and drivetrain from an analysis."""
        own, s, at, details = self.opt, [0.0], [0], []
        if not (own["blade_fatigue"] or own["drivetrain_fatigue"]):
            return {}
        if own["blade_fatigue"]:
            s = (x["r"] - x["r"][0]) / (x["r"][-1] - x["r"][0])
            at = [int(np.argmin(np.abs(s - y))) for y in own["blade_sections"]]
            details.append(Detail("tip", "tip", np.array([[1.0, 0.0]])))
            for i, (_, _, slope) in enumerate(self.given["laminates"]):
                px, py = (x[k] for k in self.POINTS[2 * i : 2 * i + 2])
                factors = np.zeros((len(at), len(at), 3))
                factors[range(len(at)), range(len(at))] = strain_factors(px, py, x["EA"], x["EI11"], x["EI22"], x["alpha"])[at]
                details.append(Detail("blade{}".format(i), "blade", factors, slope))
        if own["drivetrain_fatigue"]:
            for part, kind in (("shaft", "shaft"), ("bedplate", "hub")):
                factors, curve = x[part + "_load2stress"], welds.Curve.dnv(own[part + "_class"], "air")
                factors = np.moveaxis(factors, 1, 0) if kind == "shaft" else factors
                details += [Detail(part + str(i), kind, factors, slope) for i, slope in enumerate((curve.m1, curve.m2))]
        f = RotorFatigue(a, details, sections=np.take(s, at), axes="section", n_shapes=own["blade_shapes"])
        res, out = f.run(), {}

        def fill(name, result):
            """Zero for load cases with a parked rotor."""
            out[name] = np.zeros((len(self.cases),) + result.shape[1:])
            out[name][f.cases] = result

        if own["blade_fatigue"]:
            for k in ("del", "mean"):
                fill("blade_" + k, np.stack([res["blade{}".format(i), k] for i in range(LAMINATES)], 1))
            out["tip_deflection"] = np.max(res["tip", "max"], keepdims=True).ravel()
        if own["drivetrain_fatigue"]:
            for part in ("shaft", "bedplate"):
                fill(part + "_del", np.stack([res[part + str(i), "del"] for i in range(2)], 1))
        return out

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        point = self._point(inputs)
        if self._state is None or self._state[0] != point:
            before = self._state[1] if self._state else None
            self._state = self._exact = None  # before the next one needs memory
            a = self.analysis(inputs, discrete_inputs, before)
            del before
            if not isinstance(self.elements, list):
                self.elements = a.tower.layout
            self._state = point, a, self._results(a, inputs["z"], inputs["rated_Omega"][0], a.run(keep=False)) | self._rotor(a, inputs)
        for k, v in self._state[2].items():
            outputs[k] = v

    # ---- derivatives ----
    def _rawt_jacobian(self):
        if self._exact is None:
            a = self._state[1]
            at = self._maps(self._inputs["z"], a.heights)[0][np.minimum(self.layout.nodes, self.layout.n_full - 2)]
            J = a.derivatives(self.RESULTS, places=np.flatnonzero(np.any(np.abs(at) > 1e-9, axis=0)))  # of the welds
            design = [k for k in a.design]
            self._exact = design, {o: np.concatenate([J[o, k] for k in design], axis=-1) for o in self.RESULTS}
        return self._exact

    def _design(self, inputs, direction):
        """Change of the design of RAWT for a change of the exact inputs."""
        L, zero = self.layout, {k: np.zeros_like(inputs[k]) for k in self.EXACT}
        d = {k: np.asarray(direction.get(k, zero[k])) for k in self.EXACT}
        D, t = d["outer_diameter"][L.nodes], d["thickness"][L.nodes[:-1]]
        foot = L.foot
        out = {"diameter": np.repeat(D[foot:], 2)[1:-1], "thickness": np.repeat(t[foot:], 2)}
        if L.monopile:
            out |= {"pile_diameter": np.repeat(D[: foot + 1], 2)[1:-1], "pile_thickness": np.repeat(t[:foot], 2)}
        moved = (inputs[k] + 1j * STEP * d[k] for k in ("rna_mass", "rna_cm", "rna_I"))
        out["nacelle"] = np.imag(self.nacelle(*moved)) / STEP
        return out

    def _at(self, a, x, changed):
        """Results for other inputs x, of which those in `changed` differ from the ones of the analysis a."""
        if all(k in self.LOCAL for k in changed):
            return self._rotor(a, x)
        b = self.analysis(x, self._discrete_inputs, a)
        return self._results(b, x["z"], x["rated_Omega"][0], b.run(keep=False)) | self._rotor(b, x)

    def directional_derivative(self, inputs, direction):
        if self._state is None or self._state[0] != self._point(inputs):
            raise RuntimeError("{}: run the model before its derivatives".format(self.msginfo))
        a, now = self._state[1:]
        exact = {k: v for k, v in direction.items() if k in self.exact}
        # without rounding errors of other components, such as in the average stiffness of a wall, since each step takes a whole analysis
        size = {k: np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items()}
        other = {k: v for k, v in direction.items() if k not in self.exact and size[k] > 1e-12 * max(size.values())}
        dy = {k: np.zeros_like(v) for k, v in now.items()}
        if exact:
            names, J = self._rawt_jacobian()
            d = self._design(inputs, exact)
            d = np.concatenate([d[k] for k in names])
            # a change of the design moves no heights
            dy |= self._results(a, inputs["z"], inputs["rated_Omega"][0], {k: v @ d for k, v in J.items()})
        if other:
            h = (self.fd_step_floating if all(k in self.smooth for k in other) else self.fd_step) / max(size[k] for k in other)
            both_sides = self.platform is not None and any(k in other for k in ("mooring_nodes", *(name for name, _ in PlatformInputs.LINES)))  # taut lines are far from linear
            y = [self._at(a, {k: inputs[k] + step * other[k] if k in other else inputs[k] for k in inputs}, other) for step in ((h, -h) if both_sides else (h,))]
            base, width = (y[1], 2 * h) if both_sides else (now, h)
            dy |= {k: dy[k] + (y[0][k] - base[k]) / width for k in y[0]}
        return dy

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode, discrete_inputs=None):
        if mode != "fwd":
            raise NotImplementedError("{}: the derivatives of RAWT in WISDEM need the forward mode of OpenMDAO".format(self.msginfo))
        super().compute_jacvec_product(inputs, d_inputs, d_outputs, mode, discrete_inputs)


class TubeFatigue(ExplicitComponent):
    """Fatigue of the circumferential welds of pile and tower with DNVGL-RP-C203, see `welds`.

    The welds are where the wall changes.  Both sides of a weld are checked, each with its own wall.  The stress is larger by steps of the wall and by kinks of the
    surface, but not at the joint of pile and tower, which is a flange.

    Inputs
    ------
    z, outer_diameter : numpy array[n_full], [m]
    thickness : numpy array[n_full-1], [m]
    moment_spectral : numpy array[n_full-1, n_case, 2, 4], [(N*m)**2 * Hz**n]
        moments of the spectrum of the bending moments
    V_mean, weibull_k, V_in, V_out
        distribution of the wind speed at hub height, and the range of operation
    lifetime : float, [yr]

    Returns
    -------
    probability : numpy array[n_fatigue]
        fraction of the time in each load case for fatigue
    stress_factor : numpy array[2*n_sec], [1/m**3]
        stress in the S-N curve for the moment 1: first at the lower end of each section, and then at its upper end.  The value at the top of the tower is that at
        the lower end of the last section
    constr_fatigue : numpy array[2*n_sec, 2]
        stress over the one that causes failure at the end of the lifetime, fore-aft and side-side: must be below 1
    damage : numpy array[2*n_sec, 2]
        in the lifetime, after Miner: 1 if constr_fatigue is 1
    """

    def initialize(self):
        self.options.declare("layout")
        self.options.declare("speeds")
        self.options.declare("n_case")
        self.options.declare("weld_class", default="D")
        self.options.declare("water", default="seawater", desc="environment below the surface of the water, or none for a turbine on land")
        self.options.declare("misalignment", default=welds.INHERENT)
        self.options.declare("gamma", default=1.265)

    def setup(self):
        L = self.options["layout"]
        n, q = L.n_full, len(self.options["speeds"])
        nodes = L.nodes
        self.n_sec = m = len(nodes) - 1
        self.wall = np.concatenate((nodes[:-1], nodes[:-1]))  # section, with the same wall in all of its parts
        self.node = np.concatenate((nodes[:-1], nodes[1:]))
        self.node[-1] = nodes[-2]
        self.joint = ~np.isin(self.node, [0, n - 1, nodes[L.foot]])  # a weld with the same kind of tube on both sides
        self.add_input("z", np.linspace(0.0, 100.0, n), units="m")
        self.add_input("outer_diameter", np.ones(n), units="m")
        self.add_input("thickness", 0.01 * np.ones(n - 1), units="m")
        self.add_input("moment_spectral", np.ones((n - 1, self.options["n_case"], 2, 4)))
        self.add_input("V_mean", 10.0, units="m/s")
        self.add_input("weibull_k", 2.0)
        self.add_input("V_in", 3.0, units="m/s")
        self.add_input("V_out", 25.0, units="m/s")
        self.add_input("lifetime", 25.0, units="yr")
        self.add_output("probability", np.zeros(q))
        self.add_output("stress_factor", np.zeros(2 * m), units="1/m**3")
        self.add_output("constr_fatigue", np.zeros((2 * m, 2)))
        self.add_output("damage", np.zeros((2 * m, 2)))

    TIME = ("V_mean", "weibull_k", "V_in", "V_out", "lifetime")
    SHAPE = ("z", "outer_diameter", "thickness")

    def setup_partials(self):
        self.declare_partials("probability", self.TIME[:4])
        self.declare_partials("stress_factor", self.SHAPE)
        self.declare_partials(["constr_fatigue", "damage"], self.TIME + self.SHAPE)
        n_case, q = self.options["n_case"], len(self.options["speeds"])
        i, c, k, o = (x.ravel() for x in np.mgrid[: 2 * self.n_sec, :q, :2, :4])
        self.declare_partials(["constr_fatigue", "damage"], "moment_spectral", rows=2 * i + k, cols=4 * (2 * (self.node[i] * n_case + c) + k) + o)

    def _curves(self, z):
        """The S-N curves, and the places for each of them."""
        o = self.options
        wet = np.real(z[self.node]) < 0.0 if o["water"] else np.zeros(len(self.node), bool)
        return [(welds.Curve.dnv(o["weld_class"], e), np.flatnonzero(at)) for e, at in (("air", ~wet), (o["water"], wet)) if np.any(at)]

    def _factor(self, z, D, t):
        """Stress for the moment 1, with the safety factor, the size effect and the stress concentration."""
        slope = 0.5 * np.diff(D) / np.diff(z)
        before, after = np.maximum(self.node - 1, 0), np.minimum(self.node, len(t) - 1)
        wall, d = t[self.wall], D[self.node]
        other = np.where(self.wall == self.node, t[before], t[after])
        other = np.where(self.joint, other, wall)
        kink = np.where(self.joint, slope[after] - slope[before], 0.0)
        peak = welds.wall_factor(d, wall, other, self.options["misalignment"]) + welds.cone_factor(d, wall, other, kink) - 1.0
        size = np.ones_like(wall)
        for curve, at in self._curves(z):
            size[at] = curve.size_factor(wall[at])
        return self.options["gamma"] * size * peak * d / 2 / (np.pi / 64 * (d**4 - (d - 2 * wall) ** 4))

    def _seconds(self, V_mean, weibull_k, V_in, V_out, lifetime):
        p = bin_probabilities(self.options["speeds"], V_in, V_out, V_mean, weibull_k)
        return p, p * lifetime * 365.25 * 86400

    def _moments(self, inputs, factor):
        M = inputs["moment_spectral"][self.node][:, : len(self.options["speeds"])]
        return np.moveaxis(M, (3, 1), (0, 1)) * factor[:, None] ** 2  # (order, case, place, direction)

    def compute(self, inputs, outputs):
        outputs["probability"], seconds = self._seconds(*(inputs[k][0] for k in self.TIME))
        outputs["stress_factor"] = factor = self._factor(*(inputs[k] for k in self.SHAPE))
        m = self._moments(inputs, factor)
        for curve, at in self._curves(inputs["z"]):
            outputs["constr_fatigue"][at] = curve.utilization(m[:, :, at], seconds)
            outputs["damage"][at] = np.tensordot(seconds, curve.damage(m[:, :, at]), 1)

    def compute_partials(self, inputs, partials):
        time, shape = [inputs[k][0] for k in self.TIME], [inputs[k] for k in self.SHAPE]
        factor, (_, seconds) = self._factor(*shape), self._seconds(*time)
        m = self._moments(inputs, factor)
        by_m = {k: np.zeros(m.shape) for k in ("constr_fatigue", "damage")}
        by_s = {k: np.zeros(m.shape[1:]) for k in by_m}
        for curve, at in self._curves(inputs["z"]):
            _, by_m["constr_fatigue"][:, :, at], by_s["constr_fatigue"][:, at] = curve.utilization(m[:, :, at], seconds, derivatives=True)
            by_s["damage"][:, at], J = curve.damage_derivatives(m[:, :, at])
            by_m["damage"][:, :, at] = seconds[:, None, None] * J
        for of in by_m:
            by_factor = 2 * np.sum(by_m[of] * m, axis=(0, 1)) / factor[:, None]
            partials[of, "moment_spectral"] = np.moveaxis(by_m[of] * factor[:, None] ** 2, (0, 1), (3, 1)).ravel()
            for k, name in enumerate(self.SHAPE):
                d = np.empty((len(factor), len(shape[k])))
                for j in range(d.shape[1]):
                    x = [v.astype(complex) for v in shape]
                    x[k][j] += 1j * STEP
                    d[:, j] = np.imag(self._factor(*x)) / STEP
                partials["stress_factor", name] = d
                partials[of, name] = (by_factor[:, :, None] * d[:, None, :]).reshape(-1, d.shape[1])
            for k, name in enumerate(self.TIME):
                x = [v + 1j * STEP * (i == k) for i, v in enumerate(time)]
                dp, ds = (np.imag(v) / STEP for v in self._seconds(*x))
                if name != "lifetime":
                    partials["probability", name] = dp
                partials[of, name] = np.tensordot(ds, by_s[of], 1).ravel()


class RotorPartFatigue(ExplicitComponent):
    """Fatigue of spar caps, trailing edge, main shaft and bedplate.

    All results are the range of stress or strain over the one that causes failure at the end of the lifetime, with the same damage of all load cases together.

    The laminates have the linear Goodman relation of the guideline of Germanischer Lloyd: the cycles to failure are ((T + C - |2 a M - T + C|) / (b R))^m, with the
    strains T and C at failure, the mean M, the range R, and the safety factors a and b.

    Steel has the S-N curve of its class in DNVGL-RP-C203, with two slopes.  Each of them alone gives more damage than both, because the other slope has less
    for the ranges on its side.  The smaller one of both results is used, which is a little on the safe side.

    Inputs
    ------
    blade_del, blade_mean, shaft_del, bedplate_del
        from `TurbineLoads`
    V_mean, weibull_k, V_in, V_out, lifetime
        as for `TubeFatigue`

    Returns
    -------
    constr_blade_fatigue : numpy array[4, n_place]
    constr_shaft_fatigue, constr_bedplate_fatigue : numpy array[n_place]
    damage_blade, damage_shaft, damage_bedplate
        the same as damage in the lifetime: 1 at failure
    """

    TIME = ("V_mean", "weibull_k", "V_in", "V_out", "lifetime")

    def initialize(self):
        self.options.declare("speeds")
        self.options.declare("n_case")
        self.options.declare("laminates", default=None, desc="strains at failure in tension and compression, and slope, for each")
        self.options.declare("n_section", default=0)
        self.options.declare("gamma_mean", default=1.0)
        self.options.declare("gamma_range", default=1.0)
        self.options.declare("classes", default={}, desc="for shaft and bedplate")
        self.options.declare("n_place", default={}, desc="for shaft and bedplate")
        self.options.declare("gamma", default=1.0, desc="of steel, on the stress")

    def setup(self):
        o = self.options
        n_case = o["n_case"]
        for k, v, unit in zip(self.TIME, (10.0, 2.0, 3.0, 25.0, 25.0), ("m/s", None, "m/s", "m/s", "yr")):
            self.add_input(k, v, units=unit)
        if o["laminates"]:
            n = len(o["laminates"]), o["n_section"]
            self.add_input("blade_del", np.zeros((n_case,) + n))
            self.add_input("blade_mean", np.zeros((n_case,) + n))
            self.add_output("constr_blade_fatigue", np.zeros(n))
            self.add_output("damage_blade", np.zeros(n))
        for part, n in o["n_place"].items():
            self.add_input(part + "_del", np.zeros((n_case, 2, n)), units="Pa")
            self.add_output("constr_{}_fatigue".format(part), np.zeros(n))
            self.add_output("damage_" + part, np.zeros(n))

    def setup_partials(self):
        o, q = self.options, len(self.options["speeds"])
        self.declare_partials("*", self.TIME)
        if o["laminates"]:
            n = len(o["laminates"]) * o["n_section"]
            i, c = np.mgrid[:n, :q].reshape(2, -1)
            self.declare_partials(["constr_blade_fatigue", "damage_blade"], ["blade_del", "blade_mean"], rows=i, cols=c * n + i)
        for part, n in o["n_place"].items():
            of = "constr_{}_fatigue".format(part)
            i, c, k = np.mgrid[:n, :q, :2].reshape(3, -1)
            self.declare_partials([of, "damage_" + part], part + "_del", rows=i, cols=(2 * c + k) * n + i)

    def _seconds(self, V_mean, weibull_k, V_in, V_out, lifetime):
        return bin_probabilities(self.options["speeds"], V_in, V_out, V_mean, weibull_k) * lifetime * 365.25 * 86400

    @staticmethod
    def _sum(seconds, ratio, m):
        """Ratio (case, ...) of the range to the one of a single cycle to failure, for all load cases together: value, and derivatives for the ratio and the seconds."""
        seconds, m = seconds.reshape((-1,) + (1,) * (ratio.ndim - 1)), np.asarray(m)
        size = np.maximum(ratio.max(axis=0), 1e-300)
        x = ratio / size
        D = np.sum(seconds * x**m, axis=0)
        u = size * D ** (1 / m)
        with np.errstate(divide="ignore", invalid="ignore"):
            by_ratio = np.where(D > 0, seconds * x ** (m - 1) * D ** (1 / m - 1), 0.0)
            by_time = np.where(D > 0, size * x**m * D ** (1 / m - 1) / m, 0.0)
        return u, by_ratio, by_time

    def _laminate(self, inputs):
        """Ratio of ranges to those of a single cycle, and its derivatives for range and mean."""
        o, q = self.options, len(self.options["speeds"])
        T, C = (np.array([x[i] for x in o["laminates"]])[None, :, None] for i in (0, 1))
        R, M = inputs["blade_del"][:q] * o["gamma_range"], 2 * o["gamma_mean"] * inputs["blade_mean"][:q] - T + C
        room = T + C - np.abs(M)
        least = 1e-3 * (T + C)  # with a mean at the limit the strain range is far too large in any case
        enough = room > least
        room = np.maximum(room, least)
        return R / room, o["gamma_range"] / room, np.where(enough, R / room**2 * np.sign(M) * 2 * o["gamma_mean"], 0.0)

    def compute(self, inputs, outputs):
        o, q = self.options, len(self.options["speeds"])
        seconds = self._seconds(*(inputs[k][0] for k in self.TIME))
        if o["laminates"]:
            m = np.array([x[2] for x in o["laminates"]])[:, None]
            outputs["constr_blade_fatigue"] = u = self._sum(seconds, self._laminate(inputs)[0], m)[0]
            outputs["damage_blade"] = u**m
        for part in o["n_place"]:
            for of, damage in (("constr_{}_fatigue".format(part), False), ("damage_" + part, True)):
                outputs[of] = self._steel(part, seconds, inputs[part + "_del"][:q], damage)[0]

    def _steel(self, part, seconds, x, damage=False):
        """The smaller result of both slopes, ratio of the stress or damage, and its derivatives."""
        curve = welds.Curve.dnv(self.options["classes"][part], "air")
        parts = []
        for k, (a, m) in enumerate(((curve.a1, curve.m1), (curve.a2, curve.m2))):
            factor = self.options["gamma"] / a ** (1 / m)
            u, by_x, by_time = self._sum(seconds, factor * x[:, k], m)
            slope = m * u ** (m - 1) if damage else np.ones_like(u)
            parts.append((u**m if damage else u, factor * by_x * slope, by_time * slope))
        (u, x0, t0), (v, x1, t1) = parts
        first = u <= v
        return np.where(first, u, v), np.stack((x0 * first, x1 * ~first), 1), np.where(first, t0, t1)

    def compute_partials(self, inputs, partials):
        o, q = self.options, len(self.options["speeds"])
        time = [inputs[k][0] for k in self.TIME]
        seconds = self._seconds(*time)
        results = {}
        if o["laminates"]:
            m = np.array([x[2] for x in o["laminates"]])[:, None]
            ratio, by_range, by_mean = self._laminate(inputs)
            u, by_ratio, by_time = self._sum(seconds, ratio, m)
            for of, slope in (("constr_blade_fatigue", 1.0), ("damage_blade", m * u ** (m - 1))):
                results[of] = by_time * slope
                for k, x in (("blade_del", by_range), ("blade_mean", by_mean)):
                    partials[of, k] = (by_ratio * slope * x).reshape(q, -1).T.ravel()
        for part in o["n_place"]:
            for of, damage in (("constr_{}_fatigue".format(part), False), ("damage_" + part, True)):
                _, by_x, results[of] = self._steel(part, seconds, inputs[part + "_del"][:q], damage)
                partials[of, part + "_del"] = np.moveaxis(by_x, 2, 0).ravel()
        for k, name in enumerate(self.TIME):
            ds = np.imag(self._seconds(*(v + 1j * STEP * (i == k) for i, v in enumerate(time)))) / STEP
            for of, by_time in results.items():
                partials[of, name] = np.tensordot(ds, by_time, 1).ravel()


class RAWT(om.Group):
    """Loads of the whole turbine, and the checks of pile and tower with them, and of blades and drivetrain with the options for these.

    `loads` is the analysis, `fatigue` has the damage of the welds, and `post` stresses and buckling for the largest loads, with the methods and safety factors of
    TowerSE, or of FixedBottomSE for a turbine on a monopile.  Pressure of wind and water on the walls is left out.
    """

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("expected", default=False, desc="also the damage without safety factors, `expected` and `expected_parts`, for the probability of failures")

    def setup(self):
        opt = self.options["modeling_options"]
        own, L = opt["WISDEM"]["RAWT"], Layout(opt)
        cases, n_fatigue = load_cases(own, opt["rawt"]["turbulence_class"], L.offshore)
        module = opt["WISDEM"]["FixedBottomSE" if L.monopile else "TowerSE"]
        places = {}
        if own["drivetrain_fatigue"]:
            places = dict(zip(("shaft", "bedplate"), PLACES[bool(opt["WISDEM"]["DriveSE"]["direct"])]))
        self.add_subsystem(
            "loads", TurbineLoads(modeling_options=opt, **{"n_" + k: n for k, n in places.items()}), promotes_inputs=["*"],
            promotes_outputs=["acceleration", "overspeed", "frequencies"] + ["tip_deflection"] * own["blade_fatigue"],
        )  # fmt: skip
        speeds = [c.wind_speed for c in cases[:n_fatigue]]
        tube = lambda gamma: TubeFatigue(
            layout=L, speeds=speeds, n_case=len(cases), weld_class=own["weld_class"], water=own["water_environment"] if L.monopile else None,
            misalignment=own["misalignment"], gamma=gamma)  # fmt: skip
        parts = lambda gamma_mean, gamma_range, gamma: RotorPartFatigue(
            speeds=speeds, n_case=len(cases), laminates=opt["rawt"].get("laminates"), n_section=len(own["blade_sections"]), gamma_mean=gamma_mean,
            gamma_range=gamma_range, gamma=gamma, n_place=places, classes={k: own[k + "_class"] for k in places})  # fmt: skip
        time = ["V_mean", "weibull_k", "V_in", "V_out", "lifetime"]
        shape = ["z", "outer_diameter", "thickness"]
        self.add_subsystem("fatigue", tube(module["gamma_fatigue"]), promotes=time + shape + ["constr_fatigue", "damage"])
        if self.options["expected"]:
            self.add_subsystem("expected", tube(1.0), promotes_inputs=time + shape)
        self.connect("loads.moment_spectral", [k + ".moment_spectral" for k in ["fatigue"] + ["expected"] * self.options["expected"]])
        if places or own["blade_fatigue"]:
            self.add_subsystem("parts", parts(own["gamma_composite_mean"], own["gamma_composite_range"], own["gamma_fatigue"]), promotes=time + ["constr_*"])
            if self.options["expected"]:
                self.add_subsystem("expected_parts", parts(1.0, 1.0, 1.0), promotes_inputs=time)
            for k in ["blade_del", "blade_mean"] * own["blade_fatigue"] + [k + "_del" for k in places]:
                self.connect("loads." + k, [x + "." + k for x in ["parts"] + ["expected_parts"] * self.options["expected"]])
        if L.floating:
            self.add_subsystem(
                "platform",
                PlatformLimits(n_lines=len(opt["mooring"]["line_ends"]), parked=[c.status == "parked" for c in cases], gamma=opt["WISDEM"]["FloatingSE"]["gamma_f"]),
                promotes=["line_breaking_load", "water_depth", "max_surge_fraction", "operational_heel", "survival_heel", "platform_offset", "platform_heel", "constr_*"],
            )  # fmt: skip
            self.connect("loads.platform_max", "platform.platform_max")
            self.connect("loads.tension_max", "platform.tension_max")
        if own["blade_fatigue"]:
            self.add_subsystem("clearance", TipDeflectionConstraint(modeling_options=opt), promotes_inputs=["tip_deflection"], promotes_outputs=["tip_deflection_ratio"])
        self.add_subsystem(
            "post",
            CylinderPostFrame(modeling_options=module, n_dlc=len(cases), n_full=L.n_full),
            promotes_inputs=[("z_full", "z"), ("outer_diameter_full", "outer_diameter"), ("t_full", "thickness"), ("E_full", "E"), ("G_full", "G"), ("rho_full", "rho"),
                             "sigma_y_full", "bending_height"] + ["section_" + k for k in ("A", "Asx", "Asy", "Ixx", "Iyy", "J0")],
            promotes_outputs=["constr_stress", "constr_shell_buckling", "constr_global_buckling"],
        )  # fmt: skip
        for k in ("Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz"):
            self.connect("loads.cylinder_" + k, "post.cylinder_" + k)
