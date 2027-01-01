"""Response of the whole turbine to turbulent wind and waves in WISDEM, with RAWT.

The other files of this folder are a copy of https://github.com/gbarter/RAWT, which stays the source of the method: change them there.
This file belongs to WISDEM.  It makes the turbine for RAWT from the variables of WISDEM, and compares its results with limits.
"""

import warnings

import numpy as np
import openmdao.api as om
from scipy.special import gamma as gamma_function

from wisdem.commonse import gravity
from wisdem.commonse.component import STEP, ExplicitComponent, MatrixFreeComponent
from wisdem.commonse.cylinder_member import CylinderPostFrame, get_nfull

from .fixed import Fixed
from .inputs.windio import _control
from . import welds
from .turbine import Blade, BladeStructure, Case, Member, NacelleAssembly, Rotor, Site, Turbine, Waves

RPM = np.pi / 30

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
        self.monopile = bool(modeling_options["flags"]["monopile"])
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
    """Loads and motions of a turbine on land or on a monopile in turbulent wind and waves, from RAWT.

    The derivatives with respect to diameters, walls, and the mass of the rotor and nacelle are exact.  For all other inputs they are finite differences along
    the direction of the design variable, with one more analysis for each design variable.  This needs the forward mode of OpenMDAO.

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
    frequencies : numpy array[4], [Hz]
        of the tower with its support and the rotor, in the first load case
    """

    derivative_method = "fd"
    fd_step = 1e-6  # small, because loads of stalled sections can jump by a little
    few = 0  # a step along the whole direction, not for each input
    EXACT = ("outer_diameter", "thickness", "rna_mass", "rna_cm", "rna_I")
    RESULTS = ("moment_spectral", "moment_max", "axial_mean", "acceleration_max", "speed_max", "frequency")

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt = self.options["modeling_options"]
        self.layout, self.given = Layout(opt), opt["rawt"]
        self.opt = own = opt["WISDEM"]["RAWT"]
        rotor = opt["WISDEM"]["RotorSE"]
        n, n_span, n_aoa, n_Re = self.layout.n_full, rotor["n_span"], rotor["n_aoa"], rotor["n_Re"]
        self.cases, self.n_fatigue = load_cases(own, self.given["turbulence_class"], self.layout.monopile)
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
        self.flexible = own["blade_shapes"] > 0
        if self.flexible:
            add("rhoA", np.zeros(n_span), units="kg/m")
            for k in ("EIxx", "EIyy", "EIxy"):
                add(k, np.zeros(n_span), units="N*m**2")

        add("rho_air", 1.225, units="kg/m**3")
        add("mu_air", 1.81e-5, units="kg/(m*s)")
        add("shear_exp", 0.2)
        if self.layout.monopile:
            add("rho_water", 1025.0, units="kg/m**3")
            add("water_depth", 0.0, units="m")
            add("transition_piece_mass", 0.0, units="kg")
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
        out("frequencies", np.zeros(4), units="Hz")
        self.elements = own["n_elements"]  # the layout of the first model, after it
        self._state = self._exact = None
        self._warned = False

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
        if self.flexible:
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

        nodes, foot, z = L.nodes, L.foot, x["z"]
        cd = np.where(x["tower_cd"] >= 0, x["tower_cd"], self.opt["tower_cd"])
        members = [self._tube(x, "tower", nodes[foot:], np.repeat(cd, 2)[1:-1], 1.0)]
        masses = [(m, np.array([0.0, 0.0, z[k]])) for m, k in zip(x["lumped_mass"], nodes[foot:]) if m != 0]
        site = Site(rho_air=x["rho_air"][0], mu_air=x["mu_air"][0], shear=x["shear_exp"][0], gravity=gravity)
        transition = 0.0
        if L.monopile:
            pile = nodes[: foot + 1]
            o = self.opt
            members.insert(0, self._tube(x, "monopile", pile, np.full(2 * foot, o["monopile_cd"]), o["monopile_ca"]))
            site.depth, site.rho_water, transition = x["water_depth"][0], x["rho_water"][0], x["transition_piece_mass"][0]
            if self.soil:
                fixed = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
                site.soil_shear_modulus, site.soil_poisson, site.soil_damping = x["G_soil"][0], x["nu_soil"][0], o["soil_damping"]
                site.soil_profile, site.soil_factor = fixed["soil_profile"], fixed["soil_reaction_factor"]
            if x["gravity_foundation_mass"][0] > 0:
                masses.append((x["gravity_foundation_mass"][0], np.array([0.0, 0.0, z[0]])))
        nacelle = self.nacelle(x["rna_mass"], x["rna_cm"], x["rna_I"])
        return Turbine(
            "WISDEM", "monopile" if L.monopile else "onshore", members, site, self.cases, rotor=rotor, control=control,
            nacelle=NacelleAssembly(nacelle[0], nacelle[1:4], nacelle[4:]), transition_mass=transition, point_masses=masses, source="WISDEM")  # fmt: skip

    def analysis(self, inputs, discrete_inputs):
        o = self.opt
        damping = o["damping"]
        damping = [tuple(x) for x in damping] if np.ndim(damping) == 2 else float(np.ravel(damping)[0])
        return Fixed(
            self.turbine(inputs, discrete_inputs), damping=damping, n_elements=self.elements,
            blade_shapes=o["blade_shapes"], multiples=o["multiples"])  # fmt: skip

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
        return {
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

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        point = self._point(inputs)
        if self._state is None or self._state[0] != point:
            self._state = self._exact = None  # before the next one needs memory
            a = self.analysis(inputs, discrete_inputs)
            if not isinstance(self.elements, list):
                self.elements = a.tower.layout
            self._check_pitch(a)
            self._state = point, a, self._results(a, inputs["z"], inputs["rated_Omega"][0], a.run(keep=False))
        for k, v in self._state[2].items():
            outputs[k] = v

    def _check_pitch(self, a):
        """Warn once about wind speeds just above rated.  There the pitch angle of the linear model would go far below its smallest value, and loads are too large."""
        std, control = np.degrees(a.run(keep=False)["motion_std"][:, 5]), a.turbine.control
        if control is None or self._warned:
            return
        bad = [o.U for o, x in zip(a.operations, std) if o.full_load and x > o.pitch - control.fine_pitch]
        if bad:
            self._warned = True
            warnings.warn(
                "RAWT: the wind speeds {} m/s are so close above rated that the pitch angle would often be at its limit.  The linear model overestimates the loads "
                "there, by a factor of 2 or more: choose other wind_speeds".format(", ".join("{:.1f}".format(x) for x in bad)))  # fmt: skip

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

    def directional_derivative(self, inputs, direction):
        if self._state is None or self._state[0] != self._point(inputs):
            raise RuntimeError("{}: run the model before its derivatives".format(self.msginfo))
        a, now = self._state[1:]
        exact = {k: v for k, v in direction.items() if k in self.EXACT}
        # without rounding errors of other components, such as in the average stiffness of a wall, since each step takes a whole analysis
        size = {k: np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items()}
        other = {k: v for k, v in direction.items() if k not in self.EXACT and size[k] > 1e-12 * max(size.values())}
        dy = {k: np.zeros_like(v) for k, v in now.items()}
        if exact:
            names, J = self._rawt_jacobian()
            d = self._design(inputs, exact)
            d = np.concatenate([d[k] for k in names])
            # a change of the design moves no heights
            dy = self._results(a, inputs["z"], inputs["rated_Omega"][0], {k: v @ d for k, v in J.items()})
        if other:
            h = self.fd_step / max(size[k] for k in other)
            x = {k: inputs[k] + h * other[k] if k in other else inputs[k] for k in inputs}
            b = self.analysis(x, self._discrete_inputs)
            y = self._results(b, x["z"], x["rated_Omega"][0], b.run(keep=False))
            dy = {k: dy[k] + (y[k] - now[k]) / h for k in dy}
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


class RAWT(om.Group):
    """Loads of the whole turbine, and the checks of pile and tower with them.

    `loads` is the analysis, `fatigue` has the damage of the welds, and `post` stresses and buckling for the largest loads, with the methods and safety factors of
    TowerSE, or of FixedBottomSE for a turbine on a monopile.  Pressure of wind and water on the walls is left out.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt = self.options["modeling_options"]
        own, L = opt["WISDEM"]["RAWT"], Layout(opt)
        cases, n_fatigue = load_cases(own, opt["rawt"]["turbulence_class"], L.monopile)
        module = opt["WISDEM"]["FixedBottomSE" if L.monopile else "TowerSE"]
        self.add_subsystem("loads", TurbineLoads(modeling_options=opt), promotes_inputs=["*"], promotes_outputs=["acceleration", "overspeed", "frequencies"])
        self.add_subsystem(
            "fatigue",
            TubeFatigue(
                layout=L, speeds=[c.wind_speed for c in cases[:n_fatigue]], n_case=len(cases), weld_class=own["weld_class"],
                water=own["water_environment"] if L.monopile else None, misalignment=own["misalignment"], gamma=module["gamma_fatigue"],
            ),
            promotes=["z", "outer_diameter", "thickness", "V_mean", "weibull_k", "V_in", "V_out", "lifetime", "constr_fatigue", "damage"],
        )  # fmt: skip
        self.connect("loads.moment_spectral", "fatigue.moment_spectral")
        self.add_subsystem(
            "post",
            CylinderPostFrame(modeling_options=module, n_dlc=len(cases), n_full=L.n_full),
            promotes_inputs=[("z_full", "z"), ("outer_diameter_full", "outer_diameter"), ("t_full", "thickness"), ("E_full", "E"), ("G_full", "G"), ("rho_full", "rho"),
                             "sigma_y_full", "bending_height"] + ["section_" + k for k in ("A", "Asx", "Asy", "Ixx", "Iyy", "J0")],
            promotes_outputs=["constr_stress", "constr_shell_buckling", "constr_global_buckling"],
        )  # fmt: skip
        for k in ("Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz"):
            self.connect("loads.cylinder_" + k, "post.cylinder_" + k)
