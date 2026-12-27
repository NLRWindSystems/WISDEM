"""Components of the generator designs.  `wisdem.drivetrainse.generator.Generator` puts them together.

Every design has up to three components of its own:

- electromagnetics: winding, flux densities, voltage and active masses at the rated speed and power
- structure: masses and deflections of what holds the active parts
- performance: currents, losses and efficiency of the finished generator at any speed and power.

The equations never round: numbers of poles, turns and arms are taken as they are, and it is up to the user or the optimizer
to make them whole.  "Radial", "axial" and "tangential" deflections are relative to the axis
of the generator.  `EquationComponent` provides compute and compute_partials from one function with the equations.
"""

import wisdem.commonse.cnumpy as np
import wisdem.drivetrainse.generator_equations as eq
from wisdem.commonse import gravity
from wisdem.commonse.forward import EquationComponent

# Inputs of the designs: key in the generator section of the geometry yaml (None if another part gives it),
# default, units, description
GENERATOR_INPUTS = {
    # Operation
    "machine_rating": (None, 0.0, "W", "Rated electrical power"),
    "rated_torque": (None, 0.0, "N*m", "Torque at the rated speed"),
    # Magnetic and electric properties
    "B_r": ("B_r", 1.2, "T", "Remanent flux density of the magnets"),
    "mu_0": ("mu_0", np.pi * 4e-7, "H/m", "Permeability of free space"),
    "mu_r": ("mu_r", 1.06, None, "Relative permeability of the magnets"),
    "P_Fe0e": ("P_Fe0e", 1.0, "W/kg", "Specific eddy current loss of the iron at 1.5 T and 60 Hz"),
    "P_Fe0h": ("P_Fe0h", 4.0, "W/kg", "Specific hysteresis loss of the iron at 1.5 T and 60 Hz"),
    "resist_Cu": ("resist_Cu", 1.8e-8 * 1.4, "ohm*m", "Resistivity of copper at the operating temperature"),
    "power_factor": ("cofi", 0.85, None, "Power factor"),
    "grid_frequency": ("freq", 60.0, "Hz", "Grid frequency, that of the stator of the DFIG"),
    "saturation_factor": ("k_s", 0.2, None, "Share of the magnetomotive force lost in saturated iron"),
    # Windings and slots
    "n_phases": ("m", 3, "discrete", "Number of phases"),
    "pole_pairs": ("p", 3.0, None, "Number of pole pairs"),
    "slots_per_pole_phase_stator": ("q1", 6, "discrete", "Stator slots per pole and phase"),
    "slots_per_pole_phase_rotor": ("q2", 4, "discrete", "Rotor slots per pole and phase"),
    "slot_pole_numerator": ("b", 2, "discrete", "Slots per pole and phase of a fractional slot winding, numerator"),
    "slot_pole_denominator": ("c", 5, "discrete", "Slots per pole and phase of a fractional slot winding, denominator"),
    "coil_span_stator": ("y_tau_p", 1.0, None, "Coil span of the stator relative to the pole pitch"),
    "coil_span_rotor": ("y_tau_pr", 10.0 / 12.0, None, "Coil span of the rotor relative to the pole pitch"),
    "slot_width_ratio_stator": ("b_s_tau_s", 0.45, None, "Stator slot width relative to the slot pitch"),
    "slot_width_ratio_rotor": ("b_r_tau_r", 0.45, None, "Rotor slot width relative to the slot pitch"),
    "slot_opening_stator": ("b_so", 0.004, "m", "Width of the opening of the stator slots"),
    "slot_opening_rotor": ("b_ro", 0.004, "m", "Width of the opening of the rotor slots"),
    "slot_opening_height": ("h_0", 0.005, "m", "Height of the opening of the stator slots"),
    "slot_height_rotor": ("h_r", 0.0, "m", "Height of the rotor slots"),
    "h_w": ("h_w", 0.005, "m", "Height of the slot wedge"),
    "h_s": ("h_s", 0.0, "m", "Height of the stator slots"),
    "k_fes": ("k_fes", 0.9, None, "Share of iron in the length of the stator laminations"),
    "k_fills": ("k_fills", 0.65, None, "Share of copper in the stator slots"),
    "k_fillr": ("k_fillr", 0.7, None, "Share of copper in the rotor slots"),
    "current_density_design": ("J_s", 6.0, "A/mm**2", "Current density in the stator conductors at rated power, which sets their size"),
    "turns_per_coil": ("N_c", 1.0, None, "Turns of each stator coil"),
    "parallel_paths": ("a", 1, "discrete", "Parallel paths of each stator phase, a divisor of the number of poles"),
    "magnetizing_current": ("I_0", 0.0, "A", "Magnetizing current"),
    "field_current": ("I_f", 0.0, "A", "Excitation current"),
    "field_turns": ("N_f", 0.0, None, "Turns of the field winding per pole"),
    "slip_max": ("S_Nmax", -0.2, None, "Slip at the highest speed, which sets the turns ratio of rotor and stator"),
    "B_tmax": ("B_tmax", 0.0, "T", "Peak flux density in the stator teeth, which sets their width"),
    "B_symax": ("B_symax", 0.0, "T", "Peak flux density in the yokes, which sets their heights"),
    # Dimensions
    "rad_ag": ("rad_ag", 0.0, "m", "Air gap radius"),
    "len_s": ("len_s", 0.0, "m", "Length of the stator core"),
    "len_ag": ("g", 0.0, "m", "Length of the air gap"),
    "h_m": ("h_m", 0.0, "m", "Height of the magnets"),
    "ratio_mw2pp": ("ratio_mw2pp", 0.7, None, "Magnet width relative to the pole pitch"),
    "h_yr": ("h_yr", 0.0, "m", "Height of the rotor yoke"),
    "h_ys": ("h_ys", 0.0, "m", "Height of the stator yoke"),
    "D_shaft": (None, 0.0, "m", "Outer diameter of the shaft"),
    "D_nose": (None, 0.0, "m", "Outer diameter of the nose"),
    "n_arms_rotor": ("n_r", 5.0, None, "Number of rotor arms"),
    "n_arms_stator": ("n_s", 5.0, None, "Number of stator arms in each of the two planes"),
    "arm_width_rotor": ("b_arm", 0.0, "m", "Circumferential width of the rotor arms"),
    "arm_width_stator": ("b_st", 0.0, "m", "Circumferential width of the stator arms"),
    "arm_depth_rotor": ("d_r", 0.0, "m", "Axial depth of the rotor arms"),
    "arm_depth_stator": ("d_s", 0.0, "m", "Axial depth of the stator arms"),
    "arm_thickness_rotor": ("t_wr", 0.0, "m", "Wall thickness of the rotor arms"),
    "arm_thickness_stator": ("t_ws", 0.0, "m", "Wall thickness of the stator arms"),
    "disc_thickness_rotor": ("t_r", 0.0, "m", "Thickness of the rotor disc"),
    "disc_thickness_stator": ("t_s", 0.0, "m", "Thickness of the stator disc"),
    "cylinder_thickness_rotor": ("h_sr", 0.0, "m", "Thickness of the structural cylinder of the rotor"),
    "cylinder_thickness_stator": ("h_ss", 0.0, "m", "Thickness of the structural cylinder of the stator"),
    # Structure
    "E": (None, 0.0, "Pa", "Young's modulus of the structural steel"),
    "G": (None, 0.0, "Pa", "Shear modulus of the structural steel"),
    "poisson_ratio": (None, 0.3, None, "Poisson's ratio of the structural steel"),
    "shear_stress_allow": ("sigma", 40e3, "Pa", "Allowable shear stress in the air gap, from the cooling"),
    "current_density_allow": ("J_allow", 6.0, "A/mm**2", "Allowable current density in the stator conductors, from the cooling"),
    "electrical_loading_allow": ("A_allow", 65e3, "A/m", "Allowable electrical loading of the stator, from the cooling"),
    "tilt_transport": ("phi", np.pi / 2.0, "rad", "Angle of the axis to the horizontal for the deflections by weight"),
    "shaft_deflection": (None, 0.0, "m", "Radial deflection of the shaft at the rotor"),
    "shaft_angle": (None, 0.0, "rad", "Slope of the shaft at the rotor"),
    "bedplate_deflection": (None, 0.0, "m", "Radial deflection of the nose at the stator"),
    "bedplate_angle": (None, 0.0, "rad", "Slope of the nose at the stator"),
    "radial_allow_percent": ("u_allow_pcent", 0.0, None, "Allowable radial deflection in percent of the air gap"),
    "axial_allow_percent": ("y_allow_pcent", 0.0, None, "Allowable axial deflection in percent of the length"),
    "twist_allow": ("z_allow_deg", 0.0, "deg", "Allowable twist of rotor and stator"),
    # Materials
    "rho_Copper": ("rho_Copper", 8900.0, "kg/m**3", "Density of copper"),
    "rho_Fe": ("rho_Fe", 7700.0, "kg/m**3", "Density of the magnetic steel"),
    "rho_Fes": ("rho_Fes", 7850.0, "kg/m**3", "Density of the structural steel"),
    "rho_PM": ("rho_PM", 7450.0, "kg/m**3", "Density of the magnets"),
    "generator_mass_user": (None, 0.0, "kg", "Mass of the generator to use in place of the calculated one, if not zero"),
}

def _by_part(name, units, desc, parts=("rotor", "stator")):
    return {name.format(part): (units, desc.format(part)) for part in parts}


# Results of the components: units, description
GENERATOR_RESULTS = {
    "rated_rpm": ("rpm", "Rated speed of the shaft"),
    # Dimensions and winding
    "tau_p": ("m", "Pole pitch"),
    "tau_s": ("m", "Slot pitch"),
    "len_ag": ("m", "Length of the air gap"),
    "h_t": ("m", "Height of the teeth"),
    "h_yr": ("m", "Height of the rotor yoke"),
    "h_ys": ("m", "Height of the stator yoke"),
    "magnet_width": ("m", "Width of the magnets"),
    "pole_height": ("m", "Height of the poles"),
    "pole_width": ("m", "Width of the poles"),
    "rotor_yoke_radius": ("m", "Mean radius of the rotor yoke"),
    "rotor_radius": ("m", "Radius of the rotor"),
    "R_out": ("m", "Outer radius of the generator"),
    "D_ratio": (None, "Outer diameter of the stator relative to the air gap diameter"),
    "D_ratio_LL": (None, "Usual lower limit of D_ratio"),
    "D_ratio_UL": (None, "Usual upper limit of D_ratio"),
    "K_rad": (None, "Length relative to the air gap diameter"),
    "K_rad_LL": (None, "Usual lower limit of K_rad"),
    "K_rad_UL": (None, "Usual upper limit of K_rad"),
    **_by_part("n_slots_{}", None, "Number of {} slots"),
    **_by_part("slot_width_{}", "m", "Mean width of the {} slots"),
    **_by_part("tooth_width_{}", "m", "Mean width of the {} teeth"),
    **_by_part("slot_aspect_ratio_{}", None, "Height of the {} slots relative to their width"),
    **_by_part("turns_per_phase_{}", None, "Turns in series of a {} phase"),
    **_by_part("conductor_area_{}", "mm**2", "Cross section of the {} conductors"),
    "tooth_width_rotor_min": ("m", "Smallest width of the rotor teeth"),
    "slot_fill_stator": (None, "Share of the slots that the copper takes; not above k_fills"),
    "winding_factor": (None, "Winding factor of the stator for the fundamental"),
    "A_bar": ("m**2", "Cross section of the rotor bars"),
    "bar_current_ratio": (None, "Current of a rotor bar relative to the active stator current"),
    # Flux densities
    "B_g": ("T", "Peak of the fundamental of the flux density in the air gap"),
    "B_g1": ("T", "Fundamental of the flux density in the air gap without the Carter factor"),
    "B_gfm": ("T", "Flux density in the air gap below the poles"),
    "B_pm1": ("T", "Flux density above the magnets"),
    "B_smax": ("T", "Peak flux density in the air gap by the stator currents at rated power"),
    "B_magnet_min": ("T", "Flux density in the magnets at a short circuit; has to stay above the knee of their demagnetization curve"),
    "B_pc": ("T", "Flux density in the cores of the poles"),
    "B_tmax": ("T", "Peak flux density in the stator teeth"),
    "B_tsmax": ("T", "Peak flux density in the stator teeth"),
    "B_trmax": ("T", "Peak flux density in the rotor teeth"),
    "B_symax": ("T", "Peak flux density in the stator yoke"),
    "B_rymax": ("T", "Peak flux density in the rotor yoke"),
    "magnetic_pressure": ("N/m**2", "Radial pressure in the air gap by the field"),
    # Circuit
    "no_load_voltage_rated": ("V", "No-load phase voltage at the rated speed"),
    "stator_resistance": ("ohm", "Resistance of a stator phase"),
    "stator_inductance": ("H", "Inductance of a stator phase; only the leakage for the induction machines"),
    "magnetizing_inductance": ("H", "Inductance of a stator phase by the field in the air gap"),
    "rotor_resistance": ("ohm", "Resistance of a rotor phase as seen from the stator"),
    "rotor_inductance": ("H", "Leakage inductance of a rotor phase as seen from the stator"),
    "field_resistance": ("ohm", "Resistance of the field winding"),
    "field_current_density": ("A/mm**2", "Current density in the field winding"),
    "n_brushes": (None, "Number of brushes for 120 A each, to be rounded up"),
    "Load_mmf_ratio": (None, "Magnetomotive force of the field winding relative to that of the stator at rated power"),
    "Current_ratio": (None, "Magnetizing current relative to the active rotor current at rated power"),
    # Losses at the rated speed
    "excitation_loss": ("W", "Losses of the field winding and its brushes"),
    "Power_ratio": (None, "Losses of the excitation in percent of the rated power"),
    "hysteresis_loss_rated": ("W", "Hysteresis losses in the stator at the rated speed"),
    "eddy_loss_rated": ("W", "Eddy current losses in the stator and in the magnets at the rated speed"),
    "hysteresis_loss_rotor": ("W", "Hysteresis losses in the rotor if its field had the frequency of the stator"),
    "eddy_loss_rotor": ("W", "Eddy current losses in the rotor if its field had the frequency of the stator"),
    # Masses
    "Copper": ("kg", "Mass of the copper"),
    "Iron": ("kg", "Mass of the magnetic steel"),
    "mass_PM": ("kg", "Mass of the magnets"),
    "Structural_mass": ("kg", "Mass of the structural steel"),
    "generator_mass": ("kg", "Total mass"),
    "slot_layer_mass": ("kg", "Mass of the stator teeth and of the copper"),
    **_by_part("{}_mass", "kg", "Mass of the {}"),
    **_by_part("{}_active_mass", "kg", "Mass of magnetic steel, copper and magnets of the {}"),
    **_by_part("{}_active_inertia", "kg*m**2", "Moment of inertia of the active parts of the {} about the axis"),
    **_by_part("{}_structural_mass", "kg", "Mass of the structure of the {}"),
    **_by_part("{}_structural_inertia", "kg*m**2", "Moment of inertia of the structure of the {} about the axis"),
    **_by_part("gyration_{}", "m", "Radius of gyration of the {} about the axis"),
    # Structure
    **{
        name.format(direction, part): ("m", desc.format(direction.capitalize(), part))
        for direction in ("radial", "axial", "tangential")
        for part in ("rotor", "stator")
        for name, desc in (("{}_deflection_{}", "{} deflection of the {}"), ("{}_allow_{}", "{} deflection of the {} that is allowable"))
    },
    **_by_part("twist_{}", "deg", "Twist of the {} between the air gap and the shaft or the nose"),
    **_by_part("arm_width_allow_{}", "m", "Largest width of the {} arms that fits on the shaft"),
    "torque_volume": ("m**3", "Air gap radius squared times length"),
    "torque_volume_required": ("m**3", "torque_volume for the rated torque at the allowable shear stress"),
}

# Curves with one value for each speed and power: units, description
GENERATOR_CURVES = {
    "shaft_rpm": ("rpm", "Speed of the shaft"),
    "load_fraction": (None, "Power relative to the rated power"),
    "electrical_frequency": ("Hz", "Frequency in the stator"),
    "E_p": ("V", "No-load phase voltage"),
    "terminal_voltage": ("V", "Phase voltage under load; above the no-load voltage by the reactance of the stator"),
    "reactance_ratio": (None, "Below 1 if the generator can give the power"),
    "stator_current": ("A", "Stator current"),
    "current_density_stator": ("A/mm**2", "Current density in the stator conductors"),
    "electrical_loading": ("A/m", "Stator current of all conductors per length of the circumference"),
    "rotor_current": ("A", "Current in the rotor conductors: a phase of the DFIG, a bar of the SCIG"),
    "current_density_rotor": ("A/mm**2", "Current density in the rotor conductors"),
    "slip": (None, "Slip, negative above the synchronous speed"),
    "copper_losses": ("W", "Losses by the currents in stator, rotor and field winding"),
    "iron_losses": ("W", "Losses in the magnetic steel and the magnets"),
    "Losses": ("W", "Total losses"),
    "eandm_efficiency": (None, "Efficiency of the generator without converter and transformer"),
}


class GeneratorComponent(EquationComponent):
    """Component with variables from the tables above, which also give its documentation."""

    @classmethod
    def variable(cls, name):
        if name in cls.INPUTS and name in GENERATOR_INPUTS:
            _, value, units, desc = GENERATOR_INPUTS[name]
            return (value, None, desc, "whole") if units == "discrete" else (value, units, desc, "number")
        if name in GENERATOR_CURVES:
            units, desc = GENERATOR_CURVES[name]
            return 1.0 if name == "load_fraction" else 0.0, units, desc, "curve"
        units, desc = GENERATOR_RESULTS[name]
        return 0.0, units, desc, "number"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        kinds = {"number": "float", "whole": "int", "curve": "numpy array[n_pc]"}
        doc = [cls.__doc__ or cls.__name__]
        for title, names in (("Parameters", cls.INPUTS), ("Returns", cls.OUTPUTS)):
            if names:
                doc += ["", "    " + title, "    " + "-" * len(title)]
            for name in names:
                _, units, desc, kind = cls.variable(name)
                doc += ["    {} : {}{}".format(name, kinds[kind], ", [{}]".format(units) if units else ""), "        " + desc]
        cls.__doc__ = "\n".join([doc[0].rstrip()] + doc[1:]) + "\n"


# ---- Parts for all designs -----------------------------------------------------------------------------------------------
ACTIVE_INPUTS = ["machine_rating", "rated_rpm", "rho_Copper", "rho_Fe", "rad_ag", "len_s", "h_s", "h_w", "mu_0", "resist_Cu",
                 "P_Fe0e", "P_Fe0h", "k_fills", "n_phases", "pole_pairs"]  # fmt: skip
ACTIVE_OUTPUTS = [
    "B_g", "B_rymax", "turns_per_phase_stator", "n_slots_stator", "slot_width_stator", "tooth_width_stator",
    "slot_aspect_ratio_stator", "conductor_area_stator", "winding_factor", "no_load_voltage_rated", "stator_resistance",
    "stator_inductance", "hysteresis_loss_rated", "eddy_loss_rated", "Copper", "Iron", "mass_PM", "rotor_active_mass",
    "rotor_active_inertia", "stator_active_mass", "stator_active_inertia",
]  # fmt: skip
STATOR_ARMS = ["n_arms_stator", "arm_width_stator", "arm_depth_stator", "arm_thickness_stator"]
ROTOR_ARMS = ["n_arms_rotor", "arm_width_rotor", "arm_depth_rotor", "arm_thickness_rotor"]
STRUCTURE_OUTPUTS = [part + kind for part in ("rotor", "stator") for kind in ("_structural_mass", "_structural_inertia")]


def deflections(*directions):
    return [d + kind + part for d in directions for part in ("rotor", "stator") for kind in ("_deflection_", "_allow_")]


def speed(rpm):
    """Angular velocity in rad/s."""
    return rpm * np.pi / 30


def iron_losses(x, frequency, parts):
    """Hysteresis and eddy current losses, for a list of masses and their flux densities."""
    mass = sum(M * eq.specific_iron_loss(B) for M, B in parts)
    f = frequency / 60.0
    return x.P_Fe0h * f * mass, x.P_Fe0e * f**2 * mass


class GeneratorTotals(GeneratorComponent):
    """Total masses and radii of gyration, and the size that the torque needs.

    A mass given by the user scales the masses of rotor and stator, and that of the structure.
    """

    INPUTS = ["rad_ag", "len_s", "rated_torque", "shear_stress_allow", "generator_mass_user"] + [
        part + kind for part in ("rotor", "stator") for kind in ("_active_mass", "_active_inertia")
    ] + STRUCTURE_OUTPUTS  # fmt: skip
    OUTPUTS = [
        "K_rad", "torque_volume", "torque_volume_required", "Structural_mass", "rotor_mass", "stator_mass", "generator_mass",
        "gyration_rotor", "gyration_stator",
    ]  # fmt: skip

    def torque(self, x):
        return x.rated_torque

    def evaluate(self, x):
        rotor, stator = x.rotor_active_mass + x.rotor_structural_mass, x.stator_active_mass + x.stator_structural_mass
        total = rotor + stator
        scale = x.generator_mass_user / total if x.generator_mass_user != 0.0 else 1.0
        return {
            "K_rad": x.len_s / (2 * x.rad_ag),
            "torque_volume": x.rad_ag**2 * x.len_s,
            "torque_volume_required": self.torque(x) / (2 * np.pi * x.shear_stress_allow),
            "Structural_mass": (x.rotor_structural_mass + x.stator_structural_mass) * scale,
            "rotor_mass": rotor * scale,
            "stator_mass": stator * scale,
            "generator_mass": total * scale,
            "gyration_rotor": np.sqrt((x.rotor_active_inertia + x.rotor_structural_inertia) / rotor),
            "gyration_stator": np.sqrt((x.stator_active_inertia + x.stator_structural_inertia) / stator),
        }


class GearedTotals(GeneratorTotals):
    """Total masses and radii of gyration, and the size that the torque needs, which follows from rated power and speed."""

    INPUTS = ["machine_rating", "rated_rpm"] + [k for k in GeneratorTotals.INPUTS if k != "rated_torque"]

    def torque(self, x):
        return x.machine_rating / speed(x.rated_rpm)


class Performance(GeneratorComponent):
    """Currents, losses and efficiency of a given generator at any speed and power."""

    INPUTS = [
        "shaft_rpm", "load_fraction", "machine_rating", "rated_rpm", "rad_ag", "n_phases", "pole_pairs", "turns_per_phase_stator",
        "conductor_area_stator", "no_load_voltage_rated", "stator_resistance", "hysteresis_loss_rated", "eddy_loss_rated",
    ]  # fmt: skip
    OUTPUTS = [
        "electrical_frequency", "E_p", "stator_current", "current_density_stator", "electrical_loading", "copper_losses",
        "iron_losses", "Losses", "eandm_efficiency",
    ]  # fmt: skip
    COPPER_FACTOR = 1.2  # more resistance of the stator by the skin effect
    STRAY_LOSS = 0.0  # other losses at rated torque, relative to the rated power

    def currents(self, x):
        """Active and total current of the stator, copper losses outside of the stator, and results of the design."""
        raise NotImplementedError

    def iron(self, x, results):
        """The hysteresis losses grow with the frequency and the eddy current losses with its square."""
        s = x.shaft_rpm / x.rated_rpm
        return x.hysteresis_loss_rated * s + x.eddy_loss_rated * s**2

    def evaluate(self, x):
        s = x.shaft_rpm / x.rated_rpm
        x.speed_ratio, x.power, x.E_p = s, x.machine_rating * x.load_fraction, x.no_load_voltage_rated * s
        x.frequency = x.pole_pairs * x.shaft_rpm / 60.0
        y = {"E_p": x.E_p, "electrical_frequency": x.frequency}
        I_s, copper_rotor, more = self.currents(x)
        y.update(more)
        y["stator_current"] = I_s
        y["current_density_stator"] = I_s / x.conductor_area_stator
        y["electrical_loading"] = x.n_phases * x.turns_per_phase_stator * I_s / (np.pi * x.rad_ag)
        y["copper_losses"] = self.COPPER_FACTOR * x.n_phases * I_s**2 * x.stator_resistance + copper_rotor
        y["iron_losses"] = self.iron(x, y)
        stray = self.STRAY_LOSS * x.machine_rating * (x.load_fraction / s) ** 2
        y["Losses"] = y["copper_losses"] + y["iron_losses"] + stray
        y["eandm_efficiency"] = x.power / (x.power + y["Losses"])
        return y


# ---- Permanent magnets, outer rotor --------------------------------------------------------------------------------------
class PMSG_Outer_Electromagnetics(GeneratorComponent):
    """Winding, magnetic circuit and active parts of a permanent magnet generator with an outer rotor.

    The coils are around single teeth of the inner stator.
    """

    INPUTS = ACTIVE_INPUTS + [
        "B_r", "mu_r", "k_fes", "slot_pole_numerator", "slot_pole_denominator", "slot_opening_height", "turns_per_coil",
        "current_density_design", "B_tmax", "h_m", "ratio_mw2pp", "h_yr", "h_ys", "rho_PM",
    ]  # fmt: skip
    OUTPUTS = ACTIVE_OUTPUTS + [
        "B_pm1", "B_symax", "B_smax", "B_magnet_min", "tau_p", "tau_s", "len_ag", "h_t", "magnet_width", "slot_fill_stator",
        "magnetic_pressure", "slot_layer_mass",
    ]  # fmt: skip

    def evaluate(self, x):
        r, length, m, p = x.rad_ag, x.len_s, x.n_phases, x.pole_pairs
        omega = speed(x.rated_rpm)

        # ---- Dimensions of magnets and slots
        gap = 0.002 * r
        tau_p = np.pi * r / p
        n_slots = 2 * p * m * x.slot_pole_numerator / x.slot_pole_denominator
        b_so = 2 * gap  # slot opening
        b_m = x.ratio_mw2pp * tau_p
        r_s = r - gap  # outer radius of the stator
        tau_s = 2 * np.pi * r_s / n_slots

        # ---- Flux densities
        gap_magnets = gap + x.h_m / x.mu_r
        g_eff = eq.carter_factor(gap_magnets, b_so, tau_s) * gap_magnets
        B_pm1 = x.B_r * x.h_m / x.mu_r / g_eff
        B_g = B_pm1 * 4 / np.pi * np.sin(np.pi / 2 * x.ratio_mw2pp)
        flux = B_pm1 * b_m / 2  # of half a pole, per length
        B_symax = flux / (x.h_ys * x.k_fes)
        b_t = B_pm1 * tau_s / (x.B_tmax * x.k_fes)

        # ---- Stator winding: two layers with one coil around each tooth, all in series.  The converter keeps the current in
        # phase with the no-load voltage, which gives the smallest current.
        k_w = eq.tooth_coil_winding_factor(x.slot_pole_numerator, x.slot_pole_denominator, m)
        turns = x.turns_per_coil * n_slots / m
        E_p = eq.no_load_voltage(turns, length, r_s, k_w, omega, B_g)
        I_s = x.machine_rating / (m * E_p)
        A_Cu = I_s / (x.current_density_design * 1e6)
        b_s_top = 2 * np.pi * (r_s - x.h_w - x.slot_opening_height) / n_slots - b_t
        b_s = b_s_top - np.pi * x.h_s / n_slots  # in the middle, for teeth with parallel sides
        l_Cu = eq.conductor_length(turns, length, np.pi / 4 * (tau_s + b_t))

        # ---- Inductance: field of the coils in the air gap with all harmonics, slots, end windings
        permeance = x.h_s / (3 * b_s) + 2 * x.h_w / (b_s_top + b_so) + x.slot_opening_height / b_so
        L_gap = 2 * np.pi / m * length * r_s / g_eff
        L_slot = n_slots / m * 4 * length * permeance
        L_end = 2 * n_slots / m * tau_s * np.log(np.maximum(1.0, 0.5 * np.pi * tau_s**2 / (x.h_s * b_s)))
        L_s = x.mu_0 * x.turns_per_coil**2 * (L_gap + L_slot + L_end)
        I_short = E_p / (p * omega * L_s)

        # ---- Active masses
        h_t = x.h_s + x.h_w + x.slot_opening_height
        wedge = 0.5 * (b_s - b_so) * (2 * x.slot_opening_height + x.h_w)
        M_copper = m * l_Cu * A_Cu * x.rho_Copper
        M_teeth = length * n_slots * (b_t * h_t + wedge) * x.rho_Fe
        r_yoke = r_s - h_t  # outer radius of the stator yoke
        M_yoke_s = length * np.pi * (r_yoke**2 - (r_yoke - x.h_ys) ** 2) * x.rho_Fe
        R = r + x.h_m  # inner radius of the rotor yoke
        M_yoke_r = length * np.pi * ((R + x.h_yr) ** 2 - R**2) * x.rho_Fe
        M_magnets = 2 * np.pi * (r + 0.5 * x.h_m) * length * x.h_m * x.ratio_mw2pp * x.rho_PM

        # The flux in the rotor turns with it, so that its iron has only stray losses
        P_h, P_e = iron_losses(x, p * omega / (2 * np.pi), [(M_yoke_s, B_symax), (M_teeth, x.B_tmax)])
        return {
            "B_g": B_g,
            "B_pm1": B_pm1,
            "B_symax": B_symax,
            "B_rymax": flux / (x.h_yr * x.k_fes),
            "B_smax": eq.armature_field(x.mu_0, I_s, turns, p, k_w, g_eff),
            "B_magnet_min": B_pm1 - eq.armature_field(x.mu_0, I_short, turns, p, k_w, g_eff),
            "magnetic_pressure": B_g**2 / (2 * x.mu_0),
            "tau_p": tau_p,
            "tau_s": tau_s,
            "len_ag": gap,
            "h_t": h_t,
            "magnet_width": b_m,
            "winding_factor": k_w,
            "turns_per_phase_stator": turns,
            "n_slots_stator": n_slots,
            "slot_width_stator": b_s,
            "tooth_width_stator": b_t,
            "slot_aspect_ratio_stator": x.h_s / b_s,
            "slot_fill_stator": 2 * x.turns_per_coil * A_Cu / (b_s * x.h_s),
            "conductor_area_stator": A_Cu * 1e6,
            "no_load_voltage_rated": E_p,
            "stator_resistance": x.resist_Cu * l_Cu / A_Cu,
            "stator_inductance": L_s,
            "hysteresis_loss_rated": 1.2 * P_h,
            "eddy_loss_rated": 1.2 * P_e + eq.MAGNET_LOSS * 2 * p * b_m * length,
            "Copper": M_copper,
            "Iron": M_teeth + M_yoke_s + M_yoke_r,
            "mass_PM": M_magnets,
            "slot_layer_mass": M_teeth + M_copper,
            "rotor_active_mass": M_yoke_r + M_magnets,
            "rotor_active_inertia": M_yoke_r * eq.ring_gyration(R, R + x.h_yr) + M_magnets * eq.ring_gyration(r, R),
            "stator_active_mass": M_yoke_s + M_teeth + M_copper,
            "stator_active_inertia": M_yoke_s * eq.ring_gyration(r_yoke - x.h_ys, r_yoke)
            + (M_teeth + M_copper) * eq.ring_gyration(r_yoke, r_s),
        }


class PMSG_Outer_Structure(GeneratorComponent):
    """Cylinders of an outer rotor and an inner stator, each on a disc at one end."""

    INPUTS = [
        "rad_ag", "len_s", "h_s", "h_w", "h_m", "h_yr", "h_ys", "slot_opening_height", "D_shaft", "D_nose",
        "disc_thickness_rotor", "disc_thickness_stator", "cylinder_thickness_rotor", "cylinder_thickness_stator", "rated_torque",
        "magnetic_pressure", "mass_PM", "slot_layer_mass", "E", "G", "poisson_ratio", "rho_Fe", "rho_Fes", "tilt_transport",
        "shaft_deflection", "shaft_angle", "bedplate_deflection", "bedplate_angle", "radial_allow_percent", "axial_allow_percent",
    ]  # fmt: skip
    OUTPUTS = STRUCTURE_OUTPUTS + deflections("radial", "axial") + ["twist_rotor", "twist_stator", "R_out"]

    def evaluate(self, x):
        r, length, E, nu, G = x.rad_ag, x.len_s, x.E, x.poisson_ratio, x.G
        gap = 0.002 * r
        weight = gravity * np.sin(x.tilt_transport)

        # ---- Rotor
        R_sh, t_r, h_c = 0.5 * x.D_shaft, x.disc_thickness_rotor, x.cylinder_thickness_rotor
        R = r + x.h_m  # inner radius of the yoke
        h_r = x.h_yr + h_c
        l_r = length + t_r + 0.125
        R_c = R + 0.5 * h_r
        R_o = R + h_r
        stiffness = eq.disc_radial_stiffness(R_c, R_sh, t_r, E, nu)
        radial_r = eq.cylinder_deflection(R_c, h_r, l_r, x.magnetic_pressure * r / R_c, stiffness, E, nu)
        loads = [
            (R + 0.5 * x.h_yr, x.rho_Fe * weight * (l_r - t_r) * x.h_yr),
            (R_o - 0.5 * h_c, x.rho_Fes * weight * (l_r - t_r) * h_c),
            (r + 0.5 * x.h_m, x.mass_PM * weight / (2 * np.pi * (r + 0.5 * x.h_m))),
        ]
        edge = eq.cylinder_edge_stiffness(R_c, h_r, E, nu)
        axial_r = eq.disc_axial_deflection(R_o, R_sh, t_r, loads, x.rho_Fes * weight * t_r, edge, E, nu)
        twist_r = eq.disc_twist(x.rated_torque, R_c, R_sh, t_r, G) + eq.cylinder_twist(x.rated_torque, R_o, R, l_r - t_r, G)
        M_disc_r = x.rho_Fes * np.pi * (R_o**2 - R_sh**2) * t_r
        M_cyl_r = x.rho_Fes * np.pi * (R_o**2 - (R + x.h_yr) ** 2) * length

        # ---- Stator
        R_no, t_s, h_c = 0.5 * x.D_nose, x.disc_thickness_stator, x.cylinder_thickness_stator
        r_s = r - gap
        r_yoke = r_s - x.h_s - x.h_w - x.slot_opening_height  # outer radius of the yoke
        h = x.h_ys + h_c
        l_s = length + t_s + 0.1
        R_i, R_c = r_yoke - h, r_yoke - 0.5 * h
        stiffness = eq.disc_radial_stiffness(R_c, R_no, t_s, E, nu)
        radial_s = eq.cylinder_deflection(R_c, h, l_s, x.magnetic_pressure * r / R_c, stiffness, E, nu)
        # The disc reaches to the air gap; its part outside of the cylinder is a load
        M_rim = x.rho_Fes * np.pi * (r_s**2 - r_yoke**2) * t_s
        M_disc_s = x.rho_Fes * np.pi * (r_yoke**2 - R_no**2) * t_s
        M_cyl_s = x.rho_Fes * np.pi * ((R_i + h_c) ** 2 - R_i**2) * length
        loads = [
            (r_yoke - 0.5 * x.h_ys, x.rho_Fe * weight * (l_s - t_s) * x.h_ys),
            (R_i + 0.5 * h_c, x.rho_Fes * weight * (l_s - t_s) * h_c),
            (r_yoke, (x.slot_layer_mass + M_rim) * weight / (2 * np.pi * r_yoke)),
        ]
        edge = eq.cylinder_edge_stiffness(R_c, h, E, nu)
        axial_s = eq.disc_axial_deflection(r_yoke, R_no, t_s, loads, x.rho_Fes * weight * t_s, edge, E, nu)
        twist_s = eq.disc_twist(x.rated_torque, R_c, R_no, t_s, G)
        twist_s = twist_s + eq.cylinder_twist(x.rated_torque, r_yoke, R_i, l_s - t_s, G)

        return {
            "rotor_structural_mass": M_disc_r + M_cyl_r,
            "rotor_structural_inertia": M_disc_r * eq.ring_gyration(R_sh, R_o) + M_cyl_r * eq.ring_gyration(R + x.h_yr, R_o),
            "stator_structural_mass": M_disc_s + M_rim + M_cyl_s,
            "stator_structural_inertia": (M_disc_s + M_rim) * eq.ring_gyration(R_no, r_s) + M_cyl_s * eq.ring_gyration(R_i, R_i + h_c),
            "radial_deflection_rotor": radial_r + np.abs(x.shaft_deflection),
            "radial_deflection_stator": radial_s + np.abs(x.bedplate_deflection),
            "radial_allow_rotor": gap * x.radial_allow_percent / 100,
            "radial_allow_stator": gap * x.radial_allow_percent / 100,
            "axial_deflection_rotor": axial_r + np.abs(R_o * x.shaft_angle),
            "axial_deflection_stator": axial_s + np.abs(r_s * x.bedplate_angle),
            "axial_allow_rotor": l_r * x.axial_allow_percent / 100,
            "axial_allow_stator": l_s * x.axial_allow_percent / 100,
            "twist_rotor": np.rad2deg(twist_r),
            "twist_stator": np.rad2deg(twist_s),
            "R_out": R_o,
        }


class PMSG_Outer_Performance(Performance):
    """Currents, losses and efficiency of the generator with an outer rotor at any speed and power.

    The converter keeps the current in phase with the no-load voltage, which gives the smallest current.  The terminal voltage
    follows, because the reactance with coils around single teeth is too high for a voltage as at no load.
    """

    INPUTS = Performance.INPUTS + ["stator_inductance"]
    OUTPUTS = Performance.OUTPUTS + ["terminal_voltage"]
    COPPER_FACTOR = 1.0

    def currents(self, x):
        I_s = x.power / (x.n_phases * x.E_p)
        reactance = 2 * np.pi * x.frequency * x.stator_inductance
        return I_s, 0.0, {"terminal_voltage": np.sqrt(x.E_p**2 + (reactance * I_s) ** 2)}


# ---- Direct-drive machines with an inner rotor ---------------------------------------------------------------------------
class InnerRotorElectromagnetics(GeneratorComponent):
    """Stator winding of the direct-drive generators with an inner rotor: two layers of coils, all in series."""

    INPUTS = ACTIVE_INPUTS + [
        "slots_per_pole_phase_stator", "slot_width_ratio_stator", "slot_opening_stator", "coil_span_stator", "turns_per_coil",
        "h_yr", "h_ys",
    ]  # fmt: skip
    OUTPUTS = ACTIVE_OUTPUTS + ["B_tmax", "B_symax", "tau_p", "tau_s", "len_ag", "magnetic_pressure", "rotor_yoke_radius", "R_out"]

    def air_gap(self, x):
        return 0.002 * x.rad_ag

    def stator(self, x):
        """Adds slots and winding to x, and returns the results that follow from them."""
        r, m, q, p = x.rad_ag, x.n_phases, x.slots_per_pole_phase_stator, x.pole_pairs
        x.tau_p = np.pi * r / p
        x.frequency = p * x.rated_rpm / 60.0
        x.n_slots = 2 * p * q * m
        x.turns = 2 * p * q * x.turns_per_coil
        x.tau_s = 2 * np.pi * r / x.n_slots
        x.b_s = x.slot_width_ratio_stator * x.tau_s
        x.b_t = x.tau_s - x.b_s
        x.k_w = eq.zone_factor(q) * eq.pitch_factor(x.coil_span_stator)
        x.overhang = 2 * x.tau_p * x.coil_span_stator
        x.A_Cu = 0.5 * x.b_s * (x.h_s - x.h_w) * x.k_fills / x.turns_per_coil
        l_Cu = eq.conductor_length(x.turns, x.len_s, x.overhang)
        x.M_copper = m * l_Cu * x.A_Cu * x.rho_Copper
        x.M_teeth = x.len_s * x.n_slots * x.b_t * x.h_s * x.rho_Fe
        x.M_yoke = x.len_s * np.pi * ((r + x.h_s + x.h_ys) ** 2 - (r + x.h_s) ** 2) * x.rho_Fe
        R_out = r + x.h_s + x.h_ys
        active = x.M_copper + x.M_teeth + x.M_yoke
        return {
            "tau_p": x.tau_p,
            "tau_s": x.tau_s,
            "winding_factor": x.k_w,
            "turns_per_phase_stator": x.turns,
            "n_slots_stator": x.n_slots,
            "slot_width_stator": x.b_s,
            "tooth_width_stator": x.b_t,
            "slot_aspect_ratio_stator": x.h_s / x.b_s,
            "conductor_area_stator": x.A_Cu * 1e6,
            "stator_resistance": x.resist_Cu * l_Cu / x.A_Cu,
            "stator_active_mass": active,
            "stator_active_inertia": active * eq.ring_gyration(r, R_out),
            "R_out": R_out,
        }

    def leakage(self, x, gap):
        q, width = x.slots_per_pole_phase_stator, x.tau_p * x.coil_span_stator
        return eq.leakage_inductance(
            x.mu_0, x.turns, x.pole_pairs, q, x.len_s, x.h_s, x.h_w, x.b_s, x.slot_opening_stator, gap, x.overhang, width
        )


class PMSG_Inner_Electromagnetics(InnerRotorElectromagnetics):
    """Winding, magnetic circuit and active parts of a direct-drive permanent magnet generator with an inner rotor."""

    INPUTS = InnerRotorElectromagnetics.INPUTS + ["k_fes", "B_r", "mu_r", "h_m", "ratio_mw2pp", "rho_PM"]
    OUTPUTS = InnerRotorElectromagnetics.OUTPUTS + ["B_pm1", "B_smax", "B_magnet_min", "magnet_width"]

    def evaluate(self, x):
        y = self.stator(x)
        r, length, m, p = x.rad_ag, x.len_s, x.n_phases, x.pole_pairs
        omega = speed(x.rated_rpm)

        # ---- Flux densities
        gap = self.air_gap(x)
        gap_magnets = gap + x.h_m / x.mu_r
        k_C = eq.carter_factor(gap_magnets, x.slot_opening_stator, x.tau_s)
        g_eff = k_C * gap_magnets
        b_m = x.ratio_mw2pp * x.tau_p
        B_pm1 = x.B_r * x.h_m / x.mu_r / g_eff
        B_g = B_pm1 * 4 / np.pi * np.sin(np.pi / 2 * x.ratio_mw2pp)
        l_e = length + gap  # with the fringe of the field at the ends
        l_u = x.k_fes * length  # iron in the laminations
        B_symax = B_g * b_m * l_e / (2 * x.h_ys * l_u)
        B_tmax = B_g * x.tau_s / x.b_t * l_e / l_u

        # ---- Voltage and current at rated power
        E_p = eq.no_load_voltage(x.turns, length, r, x.k_w, omega, B_g)
        L_m = eq.main_inductance(x.mu_0, x.turns, p, x.k_w, length, r, g_eff)
        L_s = L_m + self.leakage(x, gap * k_C)
        I_s, _ = eq.stator_current(x.machine_rating, m, E_p, p * omega * L_s)
        I_short = E_p / (p * omega * L_s)

        # ---- Active masses of the rotor
        r_m = r - gap  # outer radius of the magnets
        r_y = r_m - x.h_m  # and of the yoke
        M_magnets = 2 * np.pi * (r_m - 0.5 * x.h_m) * length * x.h_m * x.ratio_mw2pp * x.rho_PM
        M_yoke = length * np.pi * (r_y**2 - (r_y - x.h_yr) ** 2) * x.rho_Fe

        # 20% more losses in the iron by stray fields
        P_h, P_e = iron_losses(x, x.frequency, [(x.M_yoke, B_symax), (x.M_teeth, B_tmax)])
        return {
            **y,
            "B_g": B_g,
            "B_pm1": B_pm1,
            "B_symax": B_symax,
            "B_rymax": B_g * b_m * l_e / (2 * x.h_yr * length),
            "B_tmax": B_tmax,
            "B_smax": eq.armature_field(x.mu_0, I_s, x.turns, p, x.k_w, g_eff),
            "B_magnet_min": B_pm1 - eq.armature_field(x.mu_0, I_short, x.turns, p, x.k_w, g_eff),
            "magnetic_pressure": B_g**2 / (2 * x.mu_0),
            "len_ag": gap,
            "magnet_width": b_m,
            "no_load_voltage_rated": E_p,
            "stator_inductance": L_s,
            "hysteresis_loss_rated": 1.2 * P_h,
            "eddy_loss_rated": 1.2 * P_e + eq.MAGNET_LOSS * 2 * p * b_m * length,
            "Copper": x.M_copper,
            "Iron": x.M_teeth + x.M_yoke + M_yoke,
            "mass_PM": M_magnets,
            "rotor_active_mass": M_magnets + M_yoke,
            "rotor_active_inertia": (M_magnets + M_yoke) * eq.ring_gyration(r_y - x.h_yr, r_m),
            "rotor_yoke_radius": r_y - 0.5 * x.h_yr,
        }


class MS_PMSG_Electromagnetics(PMSG_Inner_Electromagnetics):
    """Winding, magnetic circuit and active parts of a geared, medium-speed permanent magnet generator with an inner rotor.

    The voltage of such a machine only needs a few turns in series, fewer than there are pairs of poles.  The phases have
    parallel paths for this, and the results are for all paths together.
    """

    INPUTS = PMSG_Inner_Electromagnetics.INPUTS + ["len_ag", "parallel_paths"]
    OUTPUTS = [k for k in PMSG_Inner_Electromagnetics.OUTPUTS if k not in ("len_ag", "R_out")]

    def air_gap(self, x):
        return x.len_ag

    def evaluate(self, x):
        # Two paths with half of the current each are the same as one path with half of the turns and all of the current
        x.turns_per_coil = x.turns_per_coil / x.parallel_paths
        y = super().evaluate(x)
        return {name: y[name] for name in self.OUTPUTS}


class EESG_Electromagnetics(InnerRotorElectromagnetics):
    """Windings, magnetic circuit and active parts of a direct-drive generator with salient poles that a field winding excites."""

    INPUTS = InnerRotorElectromagnetics.INPUTS + ["power_factor", "saturation_factor", "k_fillr", "field_current", "field_turns"]
    OUTPUTS = InnerRotorElectromagnetics.OUTPUTS + [
        "B_gfm", "B_pc", "magnetizing_inductance", "field_resistance", "field_current_density", "conductor_area_rotor",
        "pole_height", "pole_width", "n_brushes", "excitation_loss", "Power_ratio", "Load_mmf_ratio",
    ]  # fmt: skip

    def evaluate(self, x):
        y = self.stator(x)
        r, length, m, p, mu_0, I_f, tau_p = x.rad_ag, x.len_s, x.n_phases, x.pole_pairs, x.mu_0, x.field_current, x.tau_p

        # ---- Poles and field winding
        gap = np.maximum(0.002 * r, 0.005)
        r_r = r - gap  # radius of the rotor
        h_ps, h_pc, b_pc = 0.1 * tau_p, 0.6 * tau_p, 0.4 * tau_p  # height of the pole shoes and cores, width of the cores
        b_p = 0.7 * tau_p  # width of the pole shoes
        pitch_core = np.pi * (r_r - h_pc - h_ps) / p  # distance of the poles at the yoke
        l_pole = 0.95 * (length + 0.07)  # iron; the poles are longer than the stator
        l_field = 4 * p * x.field_turns * (l_pole + b_pc + np.pi / 4 * (pitch_core - b_pc))
        A_field = x.k_fillr * h_pc * 0.5 / x.field_turns * (pitch_core - b_pc)
        R_field = x.resist_Cu * l_field / A_field

        # ---- Flux densities
        g_1 = eq.carter_factor_salient(gap, x.b_s, x.tau_s) * gap
        B_gfm = mu_0 * x.field_turns * I_f / (g_1 * (1 + x.saturation_factor))
        B_g = B_gfm * 4 / np.pi * np.sin(np.pi / 2 * b_p / tau_p)
        B_symax = tau_p * B_g / np.pi / x.h_ys
        leakage = 2 * mu_0 * I_f * x.field_turns * (2 * h_ps / (tau_p - b_p) + h_pc / (tau_p - b_pc))
        B_pc = (2 * tau_p / np.pi * B_g + leakage) / b_pc
        B_rymax = 0.5 * b_pc * B_pc / x.h_yr
        B_tmax = 0.5 * (B_gfm + B_g) * x.tau_s / x.b_t

        # ---- Voltage, current and inductance.  The iron adds to the magnetomotive force and so to the air gap.
        E_p = eq.no_load_voltage(x.turns, length, r, x.k_w, speed(x.rated_rpm), B_g)
        I_s = x.machine_rating / (m * E_p * x.power_factor)
        iron = [(x.h_s, B_tmax), (0.5 * tau_p, B_symax), (h_pc + h_ps, B_pc), (0.5 * tau_p, B_rymax)]
        F_iron = sum(l * (400 * B + 7 * B**13) for l, B in iron)  # Polinder and Slootweg, EWEC 2001
        g_eff = g_1 * (1 + F_iron / (g_1 * B_gfm / mu_0))
        L_m = eq.main_inductance(mu_0, x.turns, p, x.k_w, length, r, g_eff)

        # ---- Active masses of the rotor
        r_y = r_r - h_ps - h_pc  # outer radius of the yoke
        M_field = l_field * A_field * x.rho_Copper
        M_poles = l_pole * 2 * p * (h_pc * b_pc + b_p * h_ps) * x.rho_Fe
        M_yoke = l_pole * np.pi * (r_y**2 - (r_y - x.h_yr) ** 2) * x.rho_Fe
        active = M_field + M_poles + M_yoke

        P_excitation = I_f**2 * R_field + 2 * I_f  # 1 V at the brushes on each side
        P_h, P_e = iron_losses(x, x.frequency, [(x.M_yoke, B_symax), (x.M_teeth, B_tmax)])
        return {
            **y,
            "B_g": B_g,
            "B_gfm": B_gfm,
            "B_pc": B_pc,
            "B_symax": B_symax,
            "B_rymax": B_rymax,
            "B_tmax": B_tmax,
            "magnetic_pressure": B_g**2 / (2 * mu_0),
            "len_ag": gap,
            "no_load_voltage_rated": E_p,
            "stator_inductance": (b_p / tau_p + np.sin(np.pi * b_p / tau_p) / np.pi) * L_m + self.leakage(x, gap),
            "magnetizing_inductance": L_m,
            "field_resistance": R_field,
            "field_current_density": I_f / A_field * 1e-6,
            "conductor_area_rotor": A_field * 1e6,
            "pole_height": h_ps + h_pc,
            "pole_width": b_p,
            "n_brushes": np.maximum(1.0, I_f * 2 / 120),
            "excitation_loss": P_excitation,
            "Power_ratio": 100 * P_excitation / x.machine_rating,
            "Load_mmf_ratio": 2 * x.field_turns * I_f / (3 * np.sqrt(2) * x.turns * x.k_w * I_s / (np.pi * p)),
            "hysteresis_loss_rated": P_h,
            "eddy_loss_rated": P_e,
            "Copper": x.M_copper + M_field,
            "Iron": x.M_teeth + x.M_yoke + M_poles + M_yoke,
            "mass_PM": 0.0,
            "rotor_active_mass": active,
            "rotor_active_inertia": active * eq.ring_gyration(r_y - x.h_yr, r_r),
            "rotor_yoke_radius": r_y - 0.5 * x.h_yr,
        }


class ArmsStructure(GeneratorComponent):
    """Inner rotor on one plane of arms, and stator on two planes of arms."""

    INPUTS = [
        "rad_ag", "len_s", "h_s", "h_ys", "h_yr", "D_shaft", "rated_torque", "magnetic_pressure", "rotor_yoke_radius",
        "rotor_active_mass", "stator_active_mass", "E", "rho_Fes", "tilt_transport",
    ] + STATOR_ARMS + ROTOR_ARMS  # fmt: skip
    OUTPUTS = (
        STRUCTURE_OUTPUTS + deflections("radial", "axial", "tangential") + ["arm_width_allow_rotor", "arm_width_allow_stator"]
    )

    def arms(self, x, part, R, height, active, planes):
        """Deflections, mass and moment of inertia of arms that hold a ring with the mean radius R."""
        R_sh = 0.5 * x.D_shaft
        n, width, depth, wall = (getattr(x, k + part) for k in ("n_arms_", "arm_width_", "arm_depth_", "arm_thickness_"))
        radial, axial, tangential, mass = eq.arm_structure(
            R, height, x.len_s, n, width, depth, wall, R_sh, planes, x.magnetic_pressure * x.rad_ag / R,
            active * gravity * np.sin(x.tilt_transport), x.rated_torque, x.tilt_transport, x.rho_Fes, x.E,
        )  # fmt: skip
        return {
            "radial_deflection_" + part: radial,
            "axial_deflection_" + part: axial,
            "tangential_deflection_" + part: tangential,
            "arm_width_allow_" + part: 2 * np.pi * R_sh / n,
            part + "_structural_mass": mass,
            part + "_structural_inertia": mass * (R**2 + R * R_sh + R_sh**2) / 3,
        }

    def rotor(self, x):
        return self.arms(x, "rotor", x.rotor_yoke_radius, x.h_yr, x.rotor_active_mass, 1)

    def evaluate(self, x):
        R = {"rotor": x.rotor_yoke_radius, "stator": x.rad_ag + x.h_s + 0.5 * x.h_ys}
        y = {**self.rotor(x), **self.arms(x, "stator", R["stator"], x.h_ys, x.stator_active_mass, 2)}
        for part in R:
            y["radial_allow_" + part] = R[part] / 10000
            y["axial_allow_" + part] = 0.02 * x.len_s
            y["tangential_allow_" + part] = np.deg2rad(0.05) * R[part]
        return y


class DiscStructure(ArmsStructure):
    """Inner rotor on a disc in the middle, and stator on two planes of arms."""

    INPUTS = [k for k in ArmsStructure.INPUTS if k not in ROTOR_ARMS] + ["disc_thickness_rotor", "poisson_ratio", "G"]
    OUTPUTS = [k for k in ArmsStructure.OUTPUTS if k != "arm_width_allow_rotor"]

    def rotor(self, x):
        R, R_sh, t, E, nu = x.rotor_yoke_radius, 0.5 * x.D_shaft, x.disc_thickness_rotor, x.E, x.poisson_ratio
        weight = gravity * np.sin(x.tilt_transport)
        pressure, stiffness = x.magnetic_pressure * x.rad_ag / R, eq.disc_radial_stiffness(R, R_sh, t, E, nu)
        loads = [(R, x.rotor_active_mass * weight / (2 * np.pi * R))]
        edge = 2 * eq.cylinder_edge_stiffness(R, x.h_yr, E, nu)  # on both sides of the disc
        mass = x.rho_Fes * np.pi * (R**2 - R_sh**2) * t
        return {
            "radial_deflection_rotor": eq.cylinder_deflection(R, x.h_yr, x.len_s, pressure, stiffness, E, nu, central=True),
            "axial_deflection_rotor": eq.disc_axial_deflection(R, R_sh, t, loads, x.rho_Fes * weight * t, edge, E, nu),
            "tangential_deflection_rotor": R * eq.disc_twist(x.rated_torque, R, R_sh, t, x.G),
            "rotor_structural_mass": mass,
            "rotor_structural_inertia": mass * eq.ring_gyration(R_sh, R),
        }


class MS_PMSG_Structure(ArmsStructure):
    """Inner rotor on one plane of arms and stator on two planes of arms, each with a cylinder that stiffens its yoke.

    The torque is that of the shaft of the generator, behind the gearbox.  The cylinder of the stator, its frame, also covers
    the end windings.  The masses do not have the shaft, the bearings and the cooling system.
    """

    INPUTS = [k for k in ArmsStructure.INPUTS if k != "rated_torque"] + [
        "machine_rating", "rated_rpm", "cylinder_thickness_rotor", "cylinder_thickness_stator", "len_ag", "tau_p",
        "radial_allow_percent", "axial_allow_percent",
    ]  # fmt: skip
    OUTPUTS = ArmsStructure.OUTPUTS + ["R_out"]

    def evaluate(self, x):
        x.rated_torque = x.machine_rating / speed(x.rated_rpm)
        # Inner and outer radius of the cylinders, and those of the cylinders with their yokes
        r_yoke = x.rotor_yoke_radius - 0.5 * x.h_yr
        r_frame = x.rad_ag + x.h_s + x.h_ys
        parts = {
            "rotor": (r_yoke - x.cylinder_thickness_rotor, r_yoke, r_yoke - x.cylinder_thickness_rotor, r_yoke + x.h_yr, 1),
            "stator": (r_frame, r_frame + x.cylinder_thickness_stator, r_frame - x.h_ys, r_frame + x.cylinder_thickness_stator, 2),
        }
        y = {"R_out": parts["stator"][1]}
        for part, (r_in, r_out, R_in, R_out, planes) in parts.items():
            length = x.len_s + (2 * x.tau_p if part == "stator" else 0.0)
            mass = x.rho_Fes * np.pi * (r_out**2 - r_in**2) * length
            R = 0.5 * (R_in + R_out)
            y.update(self.arms(x, part, R, R_out - R_in, getattr(x, part + "_active_mass") + mass, planes))
            y[part + "_structural_mass"] = y[part + "_structural_mass"] + mass
            y[part + "_structural_inertia"] = y[part + "_structural_inertia"] + mass * eq.ring_gyration(r_in, r_out)
            y["radial_allow_" + part] = x.len_ag * x.radial_allow_percent / 100
            y["axial_allow_" + part] = x.len_s * x.axial_allow_percent / 100
            y["tangential_allow_" + part] = np.deg2rad(0.05) * R
        return y


class PMSG_Inner_Performance(Performance):
    """Currents, losses and efficiency of the permanent magnet generators with an inner rotor at any speed and power.

    The converter keeps the terminal voltage as high as the no-load voltage.
    """

    INPUTS = Performance.INPUTS + ["stator_inductance"]
    OUTPUTS = Performance.OUTPUTS + ["reactance_ratio"]

    def currents(self, x):
        reactance = 2 * np.pi * x.frequency * x.stator_inductance
        I_s, ratio = eq.stator_current(x.power, x.n_phases, x.E_p, reactance)
        return I_s, 0.0, {"reactance_ratio": ratio}


class MS_PMSG_Performance(PMSG_Inner_Performance):
    """Currents, losses and efficiency of the geared permanent magnet generator at any speed and power.

    The converter keeps the terminal voltage as high as the no-load voltage.  As for the other geared generators, 0.5% of the
    rated power are stray losses.
    """

    STRAY_LOSS = 0.005


class EESG_Performance(Performance):
    """Currents, losses and efficiency of the generator with a field winding at any speed and power.

    The power factor and the excitation stay at their rated values.
    """

    INPUTS = Performance.INPUTS + ["power_factor", "excitation_loss"]

    def currents(self, x):
        return x.power / (x.n_phases * x.E_p * x.power_factor), x.excitation_loss, {}


# ---- Induction machines --------------------------------------------------------------------------------------------------
class InductionElectromagnetics(GeneratorComponent):
    """Stator, magnetic circuit and active parts of the geared induction generators."""

    INPUTS = ACTIVE_INPUTS + [
        "slots_per_pole_phase_stator", "slots_per_pole_phase_rotor", "coil_span_stator", "slot_width_ratio_stator",
        "slot_width_ratio_rotor", "slot_opening_stator", "slot_opening_rotor", "slot_height_rotor", "magnetizing_current",
        "B_symax",
    ]  # fmt: skip
    OUTPUTS = ACTIVE_OUTPUTS + [
        "B_g1", "B_tsmax", "B_trmax", "h_ys", "h_yr", "tau_p", "D_ratio", "slot_width_rotor", "tooth_width_rotor",
        "tooth_width_rotor_min", "slot_aspect_ratio_rotor", "n_slots_rotor", "rotor_resistance", "rotor_inductance",
        "magnetizing_inductance", "hysteresis_loss_rotor", "eddy_loss_rotor", "R_out",
    ]  # fmt: skip
    SATURATION = 0.3  # share of the magnetomotive force that the iron takes

    def geometry(self, x):
        """Adds slots of rotor and stator and the stator winding to x."""
        r, m, p, q1, q2 = x.rad_ag, x.n_phases, x.pole_pairs, x.slots_per_pole_phase_stator, x.slots_per_pole_phase_rotor
        x.gap = (0.1 + 0.012 * x.machine_rating ** (1.0 / 3)) * 0.001
        x.r_r = r - x.gap
        x.tau_p = np.pi * r / p
        x.n_slots, x.n_slots_r = 2 * p * q1 * m, 2 * p * q2 * m
        x.tau_s = x.tau_p / (m * q1)
        x.b_s = x.slot_width_ratio_stator * x.tau_s
        x.b_t = x.tau_s - x.b_s
        x.tau_r = 2 * np.pi * x.r_r / x.n_slots_r
        x.b_r = x.slot_width_ratio_rotor * x.tau_r
        x.b_trmin = 2 * np.pi * (x.r_r - x.slot_height_rotor) / x.n_slots_r * (1 - x.slot_width_ratio_rotor)
        # The equivalent openings are 0.2 of the slot widths, by the relative permeability of 5 of the wedges
        x.k_C = eq.carter_factor_empirical(x.gap, 0.2 * x.b_s, x.tau_s) * eq.carter_factor_empirical(x.gap, 0.2 * x.b_r, x.tau_r)
        x.g_eff = x.k_C * x.gap * (1 + self.SATURATION)

        # Two layers, with two turns in each coil and two parallel paths
        x.turns = 2 * p * q1
        x.k_w = eq.pitch_factor(x.coil_span_stator) * eq.zone_factor(q1)
        x.width = x.coil_span_stator * x.tau_p
        x.overhang = eq.end_connection(x.width, x.h_s)
        x.A_Cu = 0.5 * x.b_s * (x.h_s - x.h_w) * x.k_fills  # of both paths
        x.l_Cu = eq.conductor_length(x.turns, x.len_s, x.overhang)

    def results(self, x, B_g1, copper_rotor, frequency):
        """Flux densities, masses and all results that do not depend on the kind of rotor."""
        r, length, m, p, q1 = x.rad_ag, x.len_s, x.n_phases, x.pole_pairs, x.slots_per_pole_phase_stator
        B_g = B_g1 * x.k_C
        h_y = B_g * x.tau_p / (x.B_symax * np.pi)
        B_ts = B_g * x.tau_s / x.b_t
        B_tr = B_g * x.tau_r / x.b_trmin
        h_r = x.slot_height_rotor
        R_out = r + x.h_s + h_y

        slots_s, slots_r = x.n_slots * x.b_s * x.h_s, x.n_slots_r * x.b_r * h_r
        M_ts = x.rho_Fe * length * (np.pi * ((r + x.h_s) ** 2 - r**2) - slots_s)
        M_ys = x.rho_Fe * length * np.pi * (R_out**2 - (r + x.h_s) ** 2)
        M_tr = x.rho_Fe * length * (np.pi * (x.r_r**2 - (x.r_r - h_r) ** 2) - slots_r)
        M_yr = x.rho_Fe * length * np.pi * ((x.r_r - h_r) ** 2 - (x.r_r - h_r - h_y) ** 2)
        copper_stator = m * x.l_Cu * x.A_Cu * x.rho_Copper
        rotor, stator = copper_rotor + M_tr + M_yr, copper_stator + M_ts + M_ys
        P_h, P_e = iron_losses(x, frequency, [(M_ys, x.B_symax), (M_ts, B_ts)])
        P_h_rotor, P_e_rotor = iron_losses(x, frequency, [(M_yr, x.B_symax), (M_tr, B_tr)])
        return {
            "B_g": B_g,
            "B_g1": B_g1,
            "B_rymax": x.B_symax,
            "B_tsmax": B_ts,
            "B_trmax": B_tr,
            "h_ys": h_y,
            "h_yr": h_y,
            "tau_p": x.tau_p,
            "D_ratio": (R_out + x.h_w) / r,
            "winding_factor": x.k_w,
            "turns_per_phase_stator": x.turns,
            "n_slots_stator": x.n_slots,
            "slot_width_stator": x.b_s,
            "tooth_width_stator": x.b_t,
            "slot_aspect_ratio_stator": x.h_s / x.b_s,
            "n_slots_rotor": x.n_slots_r,
            "slot_width_rotor": x.b_r,
            "tooth_width_rotor": x.tau_r - x.b_r,
            "tooth_width_rotor_min": x.b_trmin,
            "slot_aspect_ratio_rotor": h_r / x.b_r,
            "conductor_area_stator": x.A_Cu * 1e6,
            "stator_resistance": x.l_Cu * x.resist_Cu / x.A_Cu,
            "stator_inductance": eq.leakage_inductance(
                x.mu_0, x.turns, p, q1, length, x.h_s, x.h_w, x.b_s, x.slot_opening_stator, x.gap * x.k_C, x.overhang, x.width
            ),
            "magnetizing_inductance": eq.main_inductance(x.mu_0, x.turns, p, x.k_w, length, r, x.g_eff),
            "hysteresis_loss_rated": P_h,
            "eddy_loss_rated": P_e,
            "hysteresis_loss_rotor": P_h_rotor,
            "eddy_loss_rotor": P_e_rotor,
            "Copper": copper_rotor + copper_stator,
            "Iron": M_ts + M_ys + M_tr + M_yr,
            "mass_PM": 0.0,
            "rotor_active_mass": rotor,
            "rotor_active_inertia": rotor * eq.ring_gyration(0.0, x.r_r),
            "stator_active_mass": stator,
            "stator_active_inertia": stator * eq.ring_gyration(r, R_out),
            "R_out": R_out + x.h_w,
        }


class DFIG_Electromagnetics(InductionElectromagnetics):
    """Windings, magnetic circuit and active parts of a doubly fed induction generator.

    The grid sets the voltage and the frequency of the stator.  The converter of the rotor gives the magnetizing current and
    the power of the slip.
    """

    INPUTS = InductionElectromagnetics.INPUTS + ["grid_frequency", "slip_max", "coil_span_rotor", "k_fillr"]
    OUTPUTS = InductionElectromagnetics.OUTPUTS + ["turns_per_phase_rotor", "conductor_area_rotor", "Current_ratio"]

    def evaluate(self, x):
        self.geometry(x)
        length, m, p, q2, h_r = x.len_s, x.n_phases, x.pole_pairs, x.slots_per_pole_phase_rotor, x.slot_height_rotor

        # ---- Rotor winding, with a voltage as high as that of the stator at the largest slip
        turns_ratio = -1 / x.slip_max
        k_w = eq.pitch_factor(x.coil_span_rotor) * eq.zone_factor(q2)
        turns = x.turns * x.k_w * turns_ratio / k_w
        width = x.coil_span_rotor * x.tau_p
        overhang = eq.end_connection(width, h_r)
        A_Cu = x.k_fillr * p * q2 * x.b_r * (h_r - x.h_w) / turns
        l_Cu = eq.conductor_length(turns, length, overhang)
        L_r = eq.leakage_inductance(
            x.mu_0, turns, p, q2, length, h_r, x.h_w, x.b_r, x.slot_opening_rotor, x.gap * x.k_C, overhang, width
        )

        # ---- The air gap field turns at the synchronous speed.  The stator has the power without that of the slip.
        B_g1 = eq.armature_field(x.mu_0, x.magnetizing_current, turns, p, k_w, x.g_eff)
        omega_grid = 2 * np.pi * x.grid_frequency / p
        E_p = eq.no_load_voltage(x.turns, length, x.rad_ag, x.k_w, omega_grid, B_g1)
        I_s = x.machine_rating * omega_grid / speed(x.rated_rpm) / (m * E_p)
        return {
            **self.results(x, B_g1, m * l_Cu * A_Cu * x.rho_Copper, x.grid_frequency),
            "no_load_voltage_rated": E_p,
            "turns_per_phase_rotor": turns,
            "conductor_area_rotor": A_Cu * 1e6,
            "rotor_resistance": x.resist_Cu * l_Cu / A_Cu / turns_ratio**2,
            "rotor_inductance": L_r / turns_ratio**2,
            "Current_ratio": x.magnetizing_current / (I_s / turns_ratio),
        }


class SCIG_Electromagnetics(InductionElectromagnetics):
    """Winding, cage, magnetic circuit and active parts of a squirrel cage induction generator."""

    INPUTS = InductionElectromagnetics.INPUTS + ["power_factor"]
    OUTPUTS = InductionElectromagnetics.OUTPUTS + [
        "A_bar", "bar_current_ratio", "rotor_radius", "D_ratio_LL", "D_ratio_UL", "K_rad_LL", "K_rad_UL",
    ]  # fmt: skip
    D_RATIO = {1: (1.65, 1.69), 2: (1.46, 1.49), 3: (1.37, 1.4), 4: (1.27, 1.3)}  # by number of pole pairs, else:
    D_RATIO_OTHER = (1.2, 1.24)

    def evaluate(self, x):
        self.geometry(x)
        length, m, p, h_r = x.len_s, x.n_phases, x.pole_pairs, x.slot_height_rotor
        B_g1 = eq.armature_field(x.mu_0, x.magnetizing_current, x.turns, p, x.k_w, x.g_eff)
        E_p = eq.no_load_voltage(x.turns, length, x.rad_ag, x.k_w, speed(x.rated_rpm), B_g1)

        # ---- Cage.  The end rings are sized for the rated current with a current density of 4.8 A/mm^2.
        bars_per_phase = 2 * m * x.turns * x.k_w / x.n_slots_r
        sin = np.sin(np.pi * p / x.n_slots_r)
        A_bar = x.b_r * (h_r - x.h_w)
        I_rated = x.machine_rating / (m * E_p * x.power_factor)
        A_ring = bars_per_phase * I_rated / (2 * sin) / 4.8e6
        D_ring = 2 * x.r_r - 0.003
        l_ring = np.pi * (D_ring - h_r) / x.n_slots_r  # between two bars
        to_stator = 4 * m * (x.k_w * x.turns) ** 2 / x.n_slots_r
        # The frequency of the slip is too low for a skin effect
        R_r = x.resist_Cu * (length / A_bar + l_ring / (2 * A_ring * sin**2)) * to_stator
        copper = x.rho_Copper * (x.n_slots_r * length * A_bar + 2 * np.pi * (D_ring - h_r) * A_ring)

        # Leakage of slots, end rings and tooth tips
        slot = (h_r - x.h_w) / (3 * x.b_r) + x.h_w / x.slot_opening_rotor
        ring = D_ring / (4 * x.n_slots_r * length * sin**2) * np.log(4.7 * 2 * x.rad_ag / (A_ring / h_r + 2 * h_r))
        L_r = x.mu_0 * (length * (slot + 0.081 * x.tau_r / (x.k_C * x.gap)) + 2 * ring * x.tau_r) * to_stator

        limits = self.D_RATIO.get(int(np.round(p)), self.D_RATIO_OTHER)
        return {
            **self.results(x, B_g1, copper, p * x.rated_rpm / 60.0),
            "no_load_voltage_rated": E_p,
            "A_bar": A_bar,
            "bar_current_ratio": bars_per_phase,
            "rotor_radius": x.r_r,
            "rotor_resistance": R_r,
            "rotor_inductance": L_r,
            "D_ratio_LL": limits[0],
            "D_ratio_UL": limits[1],
            "K_rad_LL": 0.5,
            "K_rad_UL": 1.5,
        }


class DFIG_Structure(GeneratorComponent):
    """Masses of the structures of a geared induction generator, a regression of manufacturers' data with the active mass."""

    INPUTS = ["rotor_active_mass", "rotor_active_inertia", "stator_active_mass", "stator_active_inertia"]
    OUTPUTS = STRUCTURE_OUTPUTS
    REGRESSION = 0.0002, 0.6457, 645.24  # factors on the square of the active mass and on the active mass, and a constant

    def evaluate(self, x):
        active = x.rotor_active_mass + x.stator_active_mass
        a, b, c = self.REGRESSION
        share = (a * active**2 + b * active + c) / active  # the same for rotor and stator, and for their inertias
        return {name: share * getattr(x, name.replace("structural", "active")) for name in self.OUTPUTS}


class SCIG_Structure(DFIG_Structure):
    """Masses of the structures of a geared induction generator, a regression of manufacturers' data with the active mass."""

    REGRESSION = 0.0001, 0.8841, -132.5


class DFIG_Performance(Performance):
    """Currents, losses and efficiency of a doubly fed induction generator at any speed and power."""

    INPUTS = Performance.INPUTS + [
        "grid_frequency", "slip_max", "magnetizing_current", "rotor_resistance", "conductor_area_rotor", "hysteresis_loss_rotor",
        "eddy_loss_rotor",
    ]  # fmt: skip
    OUTPUTS = Performance.OUTPUTS + ["slip", "rotor_current", "current_density_rotor"]
    STRAY_LOSS = 0.005

    def currents(self, x):
        synchronous = x.shaft_rpm / (60.0 * x.grid_frequency / x.pole_pairs)  # speed relative to the synchronous one
        E_p = x.no_load_voltage_rated * np.ones(self.options["n_pc"])  # the grid keeps the voltage and the frequency
        I_s = x.power / synchronous / (x.n_phases * E_p)
        I_r = np.sqrt((I_s * x.slip_max) ** 2 + x.magnetizing_current**2)
        copper = x.n_phases * I_r**2 * x.rotor_resistance / x.slip_max**2 + 3 * I_r  # 1 V at the brushes
        return I_s, copper, {
            "E_p": E_p,
            "electrical_frequency": x.grid_frequency * np.ones(self.options["n_pc"]),
            "slip": 1 - synchronous,
            "rotor_current": I_r,
            "current_density_rotor": I_r / x.conductor_area_rotor,
        }

    def iron(self, x, results):
        slip = results["slip"]
        rotor = x.hysteresis_loss_rotor * np.abs(slip) + x.eddy_loss_rotor * slip**2
        return x.hysteresis_loss_rated + x.eddy_loss_rated + rotor


class SCIG_Performance(Performance):
    """Currents, losses and efficiency of a squirrel cage induction generator with a converter for the full power.

    The converter keeps the flux constant, so that the voltage and the frequency of the stator follow the speed.
    """

    INPUTS = Performance.INPUTS + [
        "magnetizing_current", "rotor_resistance", "bar_current_ratio", "A_bar", "hysteresis_loss_rotor", "eddy_loss_rotor",
    ]  # fmt: skip
    OUTPUTS = Performance.OUTPUTS + ["slip", "rotor_current", "current_density_rotor"]
    STRAY_LOSS = 0.005

    def currents(self, x):
        active = x.power / (x.n_phases * x.E_p)
        bar = x.bar_current_ratio * active
        return np.sqrt(active**2 + x.magnetizing_current**2), x.n_phases * active**2 * x.rotor_resistance, {
            "slip": -active * x.rotor_resistance / x.E_p,
            "rotor_current": bar,
            "current_density_rotor": bar / x.A_bar * 1e-6,
        }

    def iron(self, x, results):
        f = np.abs(results["slip"]) * x.speed_ratio
        return super().iron(x, results) + x.hysteresis_loss_rotor * f + x.eddy_loss_rotor * f**2


# ---- Designs -------------------------------------------------------------------------------------------------------------
class GeneratorDesign:
    """Components of a design, and the names of its inputs."""

    def __init__(self, electromagnetics, structure, performance, totals=GeneratorTotals, file_keys={}):
        self.components = {
            "electromagnetics": electromagnetics,
            "structure": structure,
            "totals": totals,
            "performance": performance,
        }
        results = {name for component in self.components.values() for name in component.OUTPUTS}
        names = [name for component in self.components.values() for name in component.INPUTS]
        self.INPUTS = [name for name in dict.fromkeys(names) if name in GENERATOR_INPUTS and name not in results]
        self.file_keys = file_keys  # keys in the geometry yaml that differ from those in GENERATOR_INPUTS


DESIGNS = {
    "scig": GeneratorDesign(SCIG_Electromagnetics, SCIG_Structure, SCIG_Performance, GearedTotals),
    "dfig": GeneratorDesign(DFIG_Electromagnetics, DFIG_Structure, DFIG_Performance, GearedTotals),
    "eesg": GeneratorDesign(EESG_Electromagnetics, ArmsStructure, EESG_Performance),
    "pmsg_arms": GeneratorDesign(PMSG_Inner_Electromagnetics, ArmsStructure, PMSG_Inner_Performance),
    "pmsg_disc": GeneratorDesign(
        PMSG_Inner_Electromagnetics, DiscStructure, PMSG_Inner_Performance, file_keys={"disc_thickness_rotor": "t_d"}
    ),
    "ms_pmsg": GeneratorDesign(MS_PMSG_Electromagnetics, MS_PMSG_Structure, MS_PMSG_Performance, GearedTotals),
    "pmsg_outer": GeneratorDesign(PMSG_Outer_Electromagnetics, PMSG_Outer_Structure, PMSG_Outer_Performance),
}
