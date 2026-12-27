"""generator.py
Created by Latha Sethuraman, Katherine Dykes.
Copyright (c) NREL. All rights reserved.

Electromagnetic design based on conventional magnetic circuit laws
Structural design based on McDonald's thesis """

import warnings

import openmdao.api as om

import wisdem.commonse.cnumpy as np
import wisdem.drivetrainse.generator_models as gm
from wisdem.commonse.component import ExplicitComponent

N_LOAD = 12  # number of powers in the efficiency map

# ----------------------------------------------------------------------------------------------


class LoadFraction(ExplicitComponent):
    """
    Power of the generator at each speed relative to the rated power.

    Below the rated speed the turbine keeps its best tip speed ratio, where the power grows with the cube of the speed.

    Parameters
    ----------
    shaft_rpm : numpy array[n_pc], [rpm]
        Shaft speeds up to the rated speed

    Returns
    -------
    load_fraction : numpy array[n_pc]
        Power relative to the rated power
    rated_rpm : float, [rpm]
        Rated speed, the last one

    """

    def initialize(self):
        self.options.declare("n_pc", default=20)

    def setup(self):
        n_pc = self.options["n_pc"]
        self.add_input("shaft_rpm", val=np.zeros(n_pc), units="rpm")
        self.add_output("load_fraction", val=np.ones(n_pc))
        self.add_output("rated_rpm", val=0.0, units="rpm")

    def compute(self, inputs, outputs):
        outputs["rated_rpm"] = inputs["shaft_rpm"][-1]
        outputs["load_fraction"] = (inputs["shaft_rpm"] / inputs["shaft_rpm"][-1]) ** 3

    def setup_partials(self):
        n = self.options["n_pc"]
        i = np.arange(n - 1)
        # Own speed and rated speed.  The last point is at the rated speed, where the ratio is always 1.
        self.declare_partials("load_fraction", "shaft_rpm", rows=np.r_[i, i], cols=np.r_[i, 0 * i + n - 1])
        self.declare_partials("rated_rpm", "shaft_rpm", rows=[0], cols=[n - 1], val=1.0)

    def compute_partials(self, inputs, partials):
        rpm = inputs["shaft_rpm"]
        x = rpm[:-1] / rpm[-1]
        partials["load_fraction", "shaft_rpm"] = 3 * np.r_[x**2, -(x**3)] / rpm[-1]


# ----------------------------------------------------------------------------------------------
class Constraints(ExplicitComponent):
    """
    Margins to the limits of the design, for constraints in optimizations.

    Each output is the difference of the two inputs that DIFFERENCES lists.  All outputs with names that begin with "con_",
    K_rad_L and D_ratio_L have to be positive, and K_rad_U and D_ratio_U negative.  Which of them have a meaning depends on the
    design of the generator.
    """

    # Outputs and the two inputs of which they are the difference
    DIFFERENCES = {
        **{
            "con_{}_{}".format(direction, part): ("{}_allow_{}".format(direction, part), "{}_deflection_{}".format(direction, part))
            for direction in ("radial", "axial", "tangential")
            for part in ("rotor", "stator")
        },
        "con_twist_rotor": ("twist_allow", "twist_rotor"),
        "con_twist_stator": ("twist_allow", "twist_stator"),
        "con_arm_width_rotor": ("arm_width_allow_rotor", "arm_width_rotor"),
        "con_arm_width_stator": ("arm_width_allow_stator", "arm_width_stator"),
        "con_torque": ("torque_volume", "torque_volume_required"),
        "con_Bsmax": ("B_g", "B_smax"),
        "K_rad_L": ("K_rad", "K_rad_LL"),
        "K_rad_U": ("K_rad", "K_rad_UL"),
        "D_ratio_L": ("D_ratio", "D_ratio_LL"),
        "D_ratio_U": ("D_ratio", "D_ratio_UL"),
        # What the cooling allows, at the rated speed
        "con_current_density": ("current_density_allow", "current_density_stator"),
        "con_electrical_loading": ("electrical_loading_allow", "electrical_loading"),
    }
    LIMITS = ("twist_allow", "current_density_allow", "electrical_loading_allow")  # inputs that no other component has
    CURVES = ("current_density_stator", "electrical_loading")  # with one value for each speed

    def initialize(self):
        self.options.declare("n_pc", default=20)

    @staticmethod
    def units(name):
        if "ratio" in name or "K_rad" in name:
            return None
        if "current_density" in name or "electrical_loading" in name:
            return "A/mm**2" if "density" in name else "A/m"
        return "deg" if "twist" in name else "m**3" if "torque" in name else "T" if "B_" in name or "Bs" in name else "m"

    def setup(self):
        for name in dict.fromkeys(k for pair in self.DIFFERENCES.values() for k in pair):
            value = gm.GENERATOR_INPUTS[name][1] if name in self.LIMITS else 0.0
            self.add_input(name, val=np.full(self.options["n_pc"] if name in self.CURVES else 1, value), units=self.units(name))
        for name in self.DIFFERENCES:
            self.add_output(name, val=0.0, units=self.units(name))

    def compute(self, inputs, outputs):
        for of, (a, b) in self.DIFFERENCES.items():
            outputs[of] = inputs[a] - inputs[b][-1]

    def setup_partials(self):
        for of, (a, b) in self.DIFFERENCES.items():
            self.declare_partials(of, a, val=1.0)
            last = self.options["n_pc"] - 1 if b in self.CURVES else 0
            self.declare_partials(of, b, rows=[0], cols=[last], val=-1.0)


# ----------------------------------------------------------------------------------------------
class MofI(ExplicitComponent):
    """
    Compute moments of inertia.

    Parameters
    ----------
    rotor_mass, stator_mass : float, [kg]
        Masses of rotor and stator
    gyration_rotor, gyration_stator : float, [m]
        Radii of gyration of rotor and stator about the axis
    len_s : float, [m]
        Stator core length

    Returns
    -------
    generator_I : numpy array[3], [kg*m**2]
        Moments of Inertia for the component [Ixx, Iyy, Izz] around its center of mass
    rotor_I : numpy array[3], [kg*m**2]
        Moments of Inertia for the rotor about its center of mass
    stator_I : numpy array[3], [kg*m**2]
        Moments of Inertia for the stator about its center of mass

    """

    def setup(self):
        for part in ("rotor", "stator"):
            self.add_input(part + "_mass", val=0.0, units="kg")
            self.add_input("gyration_" + part, val=0.0, units="m")
            self.add_output(part + "_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("len_s", val=0.0, units="m")
        self.add_output("generator_I", val=np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs):
        I = {}
        for part in ("rotor", "stator"):
            about_axis = np.array([1.0, 0.5, 0.5]) * inputs["gyration_" + part] ** 2
            I[part] = inputs[part + "_mass"] * (about_axis + np.array([0.0, 1.0, 1.0]) * inputs["len_s"] ** 2 / 12.0)
            outputs[part + "_I"] = I[part]
        outputs["generator_I"] = I["rotor"] + I["stator"]

    def setup_partials(self):
        for part in ("rotor", "stator"):
            self.declare_partials([part + "_I", "generator_I"], [part + "_mass", "gyration_" + part])
        self.declare_partials("*", "len_s")

    def compute_partials(self, inputs, partials):
        len_s = inputs["len_s"][0]
        across = np.array([0.0, 1.0, 1.0])
        total = 0.0
        for part in ("rotor", "stator"):
            mass, k = inputs[part + "_mass"][0], inputs["gyration_" + part][0]
            for of in (part + "_I", "generator_I"):
                partials[of, part + "_mass"] = np.array([1.0, 0.5, 0.5]) * k**2 + across * len_s**2 / 12.0
                partials[of, "gyration_" + part] = mass * np.array([2.0, 1.0, 1.0]) * k
            partials[part + "_I", "len_s"] = mass * across * len_s / 6.0
            total += mass
        partials["generator_I", "len_s"] = total * across * len_s / 6.0


# ----------------------------------------------------------------------------------------------


class Cost(ExplicitComponent):
    """
    Provides a material cost estimate for a PMSG _arms generator. Manufacturing costs are excluded.

    Parameters
    ----------
    C_Cu : float, [USD/kg]
        Specific cost of copper
    C_Fe : float, [USD/kg]
        Specific cost of magnetic steel/iron
    C_Fes : float, [USD/kg]
        Specific cost of structural steel
    C_PM : float, [USD/kg]
        Specific cost of Magnet
    Copper : float, [kg]
        Copper mass
    Iron : float, [kg]
        Iron mass
    mass_PM : float, [kg]
        Magnet mass
    Structural_mass : float, [kg]
        Structural mass

    Returns
    -------
    generator_cost : float, [USD]
        Total cost

    """

    def setup(self):
        # Specific cost of material by type
        self.add_input("C_Cu", val=0.0, units="USD/kg")
        self.add_input("C_Fe", val=0.0, units="USD/kg")
        self.add_input("C_Fes", val=0.0, units="USD/kg")
        self.add_input("C_PM", val=0.0, units="USD/kg")

        # Mass of each material type
        self.add_input("Copper", val=0.0, units="kg")
        self.add_input("Iron", val=0.0, units="kg")
        self.add_input("mass_PM", val=0.0, units="kg")
        self.add_input("Structural_mass", val=0.0, units="kg")

        # Outputs
        self.add_output("generator_cost", val=0.0, units="USD")

    # Industrial electricity rate $/kWh https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a
    K_E = 0.064
    # For each mass its unit cost, the factor on it for waste, the electricity usage [kWh/kg], and the share of the cost
    # that is not for capital and labor, from BLS MFP by NAICS
    MATERIALS = {
        "Copper": ("C_Cu", 1.26, 96.2, 0.619),
        "mass_PM": ("C_PM", 1.0, 79.0, 0.619),
        "Iron": ("C_Fe", 1.21, 26.9, 0.684),
        "Structural_mass": ("C_Fes", 1.21, 15.9, 0.684),
    }

    def compute(self, inputs, outputs):
        outputs["generator_cost"] = sum(
            inputs[mass] * (waste * inputs[cost] + energy * self.K_E) / share
            for mass, (cost, waste, energy, share) in self.MATERIALS.items()
        )

    def setup_partials(self):
        self.declare_partials("generator_cost", "*")

    def compute_partials(self, inputs, partials):
        for mass, (cost, waste, energy, share) in self.MATERIALS.items():
            partials["generator_cost", mass] = (waste * inputs[cost] + energy * self.K_E) / share
            partials["generator_cost", cost] = waste * inputs[mass] / share


# ----------------------------------------------------------------------------------------------


class PowerElectronicsEff(ExplicitComponent):
    """
    Compute representative efficiency of power electronics

    Parameters
    ----------
    machine_rating : float, [W]
        Machine rating
    load_fraction : numpy array[n_pc]
        Power relative to the rated power
    eandm_efficiency : numpy array[n_pc]
        Generator electromagnetic efficiency values (<1)

    Returns
    -------
    converter_efficiency : numpy array[n_pc]
        Converter efficiency values (<1)
    transformer_efficiency : numpy array[n_pc]
        Transformer efficiency values (<1)
    generator_efficiency : numpy array[n_pc]
        Full generator and power electronics efficiency values (<1)

    """

    SMALLEST = 1e-3  # efficiency at powers that do not even cover the losses

    def initialize(self):
        self.options.declare("n_pc", default=20)

    def setup(self):
        n_pc = self.options["n_pc"]

        self.add_input("machine_rating", val=0.0, units="W")
        self.add_input("load_fraction", val=np.ones(n_pc))
        self.add_input("eandm_efficiency", val=np.zeros(n_pc))

        self.add_output("converter_efficiency", val=np.zeros(n_pc))
        self.add_output("transformer_efficiency", val=np.zeros(n_pc))
        self.add_output("generator_efficiency", val=np.zeros(n_pc))

    def efficiencies(self, inputs):
        """Efficiencies of converter and transformer, each with its derivatives to the rating and to the load."""
        rating = inputs["machine_rating"]
        x = inputs["load_fraction"]

        # This converter efficiency is from the APEEM Group in 2020
        # See Sreekant Narumanchi, Kevin Bennion, Bidzina Kekelia, Ramchandra Kotecha
        # Converter constants
        v_dc, v_dc0, c0, c1, c2, c3 = 6600, 6200, -2.1e-10, 1.2e-5, 1.46e-3, -2e-4

        # calculated parameters, a and b relative to the rating
        a = 1.0 + c1 * (v_dc - v_dc0)
        b = 1e-3 * (1.0 + c2 * (v_dc - v_dc0))
        c = c0 * (1.0 + c3 * (v_dc - v_dc0))

        # Converter efficiency
        above = (x - b) / x
        slope = 0.99 / (a - b) + c * (x - a) * rating
        conv = above * slope, above * c * (x - a), b / x**2 * slope + above * c * rating

        # Transformer loss model in kW is P_loss = P_0 + a^2 * P_k, with the power a relative to that of the transformer
        p0, pk, rT = 16.0, 111.0, 5.0 / 3.0
        power = 1e-3 * rating * x
        loss = (p0 + (x / rT) ** 2 * pk) / power
        trans = 1.0 - loss, loss / rating, loss / x - 2.0 * x * pk / rT**2 / power
        return self.limit(conv), self.limit(trans)

    def limit(self, result):
        eff, *derivatives = result
        valid = np.real(eff) > self.SMALLEST
        return [np.where(valid, eff, self.SMALLEST)] + [np.where(valid, d, 0.0) for d in derivatives]

    def compute(self, inputs, outputs):
        (conv_eff, *_), (trans_eff, *_) = self.efficiencies(inputs)
        outputs["converter_efficiency"] = conv_eff
        outputs["transformer_efficiency"] = trans_eff
        outputs["generator_efficiency"] = conv_eff * trans_eff * inputs["eandm_efficiency"]

    def setup_partials(self):
        i = np.arange(self.options["n_pc"])
        of = ["converter_efficiency", "transformer_efficiency", "generator_efficiency"]
        self.declare_partials(of, "machine_rating")
        self.declare_partials(of, "load_fraction", rows=i, cols=i)
        self.declare_partials("generator_efficiency", "eandm_efficiency", rows=i, cols=i)

    def compute_partials(self, inputs, partials):
        (conv, *dconv), (trans, *dtrans) = self.efficiencies(inputs)
        dgen = [inputs["eandm_efficiency"] * (dc * trans + conv * dt) for dc, dt in zip(dconv, dtrans)]
        for name, (d_rating, d_load) in (("converter", dconv), ("transformer", dtrans), ("generator", dgen)):
            partials[name + "_efficiency", "machine_rating"] = d_rating
            partials[name + "_efficiency", "load_fraction"] = d_load
        partials["generator_efficiency", "eandm_efficiency"] = conv * trans


# ----------------------------------------------------------------------------------------------
class EfficiencyMap(om.Group):
    """
    Efficiency of the generator with converter and transformer over speed and power, for the turbine away from the best tip
    speed ratio.

    The design of the generator does not change: this evaluates its performance at a grid of points.  All inputs of the
    component for the performance are inputs here.  ``map_load`` is the electrical power.  Relative to rated conditions the
    power of the shaft is nearly the same, so that RotorSE uses that to find the efficiency.

    Parameters
    ----------
    shaft_rpm : numpy array[n_pc], [rpm]
        Speeds of the shaft

    Returns
    -------
    map_load : numpy array[n_load]
        Powers relative to the rated power
    generator_efficiency_map : numpy array[n_pc * n_load]
        Efficiency at each speed, for one power after the other

    """

    def initialize(self):
        self.options.declare("performance", desc="Class of the component for the performance")
        self.options.declare("n_pc", default=20, desc="Number of speeds")
        self.options.declare("n_load", default=N_LOAD, desc="Number of powers")

    def setup(self):
        performance, n_pc, n_load = (self.options[k] for k in ("performance", "n_pc", "n_load"))
        n = n_pc * n_load
        # Closer together at low powers, where the efficiency falls
        ivc = self.add_subsystem("grid", om.IndepVarComp(), promotes=["*"])
        ivc.add_output("map_load", val=(np.arange(1, n_load + 1) / n_load) ** 2)

        inputs = [k for k in performance.INPUTS if k not in ("shaft_rpm", "load_fraction")]
        self.add_subsystem("performance", performance(n_pc=n), promotes_inputs=inputs)
        self.promotes(
            "performance", inputs=["shaft_rpm"], src_indices=np.repeat(np.arange(n_pc), n_load), src_shape=(n_pc,)
        )
        self.add_subsystem(
            "electronics",
            PowerElectronicsEff(n_pc=n),
            promotes_inputs=["machine_rating"],
            promotes_outputs=[("generator_efficiency", "generator_efficiency_map")],
        )
        self.connect("performance.eandm_efficiency", "electronics.eandm_efficiency")
        for name in ("performance", "electronics"):
            self.connect("map_load", name + ".load_fraction", src_indices=np.tile(np.arange(n_load), n_pc))


# ----------------------------------------------------------------------------------------------
class Generator(om.Group):
    """
    Generator with its costs, moments of inertia and the efficiencies including the power electronics.

    The parts that depend on the design are in ``generator_models``: electromagnetics, structure and performance.
    """

    DESIGNS = gm.DESIGNS

    # Specific costs, which the geometry yaml has together with the generator
    COSTS = {
        "C_Cu": (4.786, "Specific cost of copper"),
        "C_Fe": (0.556, "Specific cost of the magnetic steel"),
        "C_Fes": (0.50139, "Specific cost of the structural steel"),
        "C_PM": (50.0, "Specific cost of the magnets"),
    }

    @classmethod
    def find_design(cls, name):
        """Design by its name in upper or lower case."""
        name = name.lower().replace("disk", "disc")
        if name not in cls.DESIGNS:
            raise ValueError("Unknown generator design {}. Choose one of: {}".format(name, ", ".join(cls.DESIGNS)))
        return cls.DESIGNS[name]

    @classmethod
    def file_inputs(cls, design):
        """Inputs of a design that come from the generator section of the geometry yaml.

        They are given as {name: (key in the yaml, default, units, description)}.  Angles are in degrees there, and the
        units are "discrete" for whole numbers.  The schema of the geometry yaml has the same descriptions.
        """
        design = cls.find_design(design)
        result = {}
        for name in design.INPUTS + list(Constraints.LIMITS):
            key, value, units, desc = gm.GENERATOR_INPUTS[name]
            if key is None:
                continue
            if units == "rad":
                value, units = np.rad2deg(value), "deg"
            result[name] = (design.file_keys.get(name, key), value, units, desc)
        result.update({name: (name, value, "USD/kg", desc) for name, (value, desc) in cls.COSTS.items()})
        return result

    @classmethod
    def update_file(cls, values):
        """Bring the generator section of an older geometry yaml up to date, in place, and return the design.

        Some keys are the same quantity with another name or parameter now.
        """
        design = values.get("type", values.get("generator_type", "DFIG")).lower().replace("disk", "disc")
        cls.find_design(design)

        def warn(old, new, value):
            warnings.warn("Generator in the geometry yaml: {} is no longer used, {} = {:g} takes its place".format(old, new, value))

        values.pop("E_p", None)  # follows from the number of turns
        pole_pitch = values.pop("tau_p", 0.0)
        if design in ("pmsg_arms", "pmsg_disc", "eesg") and pole_pitch > 0.0:
            values["p"] = float(np.round(np.pi * values["rad_ag"] / pole_pitch))
            warn("tau_p", "p", values["p"])
        if design in ("dfig", "scig") and "h_r" not in values and "h_0" in values:
            values["h_r"] = values.pop("h_0")
            warn("h_0", "h_r", values["h_r"])
        return design

    def initialize(self):
        self.options.declare("design", desc="One of DESIGNS, in upper or lower case")
        self.options.declare("n_pc", default=20)
        self.options.declare("n_load", default=N_LOAD, desc="Number of powers in the efficiency map")

    def setup(self):
        n_pc = self.options["n_pc"]
        design = self.find_design(self.options["design"])

        self.set_input_defaults("E", val=210e9, units="Pa")
        self.set_input_defaults("G", val=81e9, units="Pa")

        # Easy Poisson ratio assuming isotropic
        self.add_subsystem(
            "poisson",
            om.ExecComp("poisson_ratio = 0.5*E/G - 1.0", E={"units": "Pa"}, G={"units": "Pa"}),
            promotes=["*"],
        )
        self.add_subsystem("load", LoadFraction(n_pc=n_pc), promotes=["*"])
        for name, component in design.components.items():
            self.add_subsystem(name, component(n_pc=n_pc), promotes=["*"])
        self.add_subsystem("mofi", MofI(), promotes=["*"])
        self.add_subsystem("gen_cost", Cost(), promotes=["*"])
        self.add_subsystem("constr", Constraints(n_pc=n_pc), promotes=["*"])
        self.add_subsystem("eff", PowerElectronicsEff(n_pc=n_pc), promotes=["*"])
        performance = design.components["performance"]
        self.add_subsystem(
            "map",
            EfficiencyMap(performance=performance, n_pc=n_pc, n_load=self.options["n_load"]),
            promotes_inputs=[k for k in performance.INPUTS if k != "load_fraction"],
            promotes_outputs=["map_load", "generator_efficiency_map"],
        )
