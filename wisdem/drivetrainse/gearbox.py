import wisdem.commonse.cnumpy as np
from wisdem.commonse.component import ExplicitComponent
import openmdao.api as om
from scipy.optimize import minimize

# Application factor to include ring/housing/carrier weight
Kr = 0.4

# -----------------------------------


def V_planetary(U, B, K):
    sunU = 0.5 * U - 1.0
    V = (
        1.0 / U
        + 1.0 / U / B
        + 1.0 / B / sunU
        + sunU
        + sunU**2
        + K * (U - 1.0) ** 2 / B
        + K * (U - 1.0) ** 2 / B / sunU
    )
    return V


# -----------------------------------


def V_parallel(U):
    V = 1.0 + 1.0 / U + U + U**2
    return V


# -----------------------------------
def volumeEEP(x, n_planets, torque, Kr1=Kr, Kr2=Kr):
    # Safety factor?
    Kgamma = [1.1 if m < 5 else 1.35 for m in n_planets]

    # Individual stage torques
    Q_stage = torque / np.cumprod(x)

    # Volume
    V = (
        Q_stage[0] * Kgamma[0] * V_planetary(x[0], n_planets[0], Kr1)
        + Q_stage[1] * Kgamma[1] * V_planetary(x[1], n_planets[1], Kr2)
        + Q_stage[2] * V_parallel(x[2]) / np.prod(x)
    )
    return 2 * V


# -----------------------------------


def volumeEPP(x, n_planets, torque, Kr1=Kr):
    # Safety factor?
    Kgamma = [1.1 if m < 5 else 1.35 for m in n_planets]

    # Individual stage torques
    Q_stage = torque / np.cumprod(x)

    V = (
        Q_stage[0] * Kgamma[0] * V_planetary(x[0], n_planets[0], Kr1)
        + Q_stage[1] * V_parallel(x[1]) / np.prod(x[:2])
        + Q_stage[2] * V_parallel(x[2]) / np.prod(x)
    )
    return 2 * V


# -----------------------------------


def optimum_slope(volume, x, ratio):
    """Derivative of the first of two stages with the least volume to their total ratio.

    The derivative g of the volume along x (with the second stage ratio / x) is zero at the optimum, so that the slope
    is -(dg/dratio) / (dg/dx).
    """

    def g(x, ratio):
        z = x + 1e-30j
        return np.imag(volume(np.array([z, ratio / z]))) / 1e-30

    h, k = 1e-4 * x, 1e-4 * ratio
    return -(g(x, ratio + k) - g(x, ratio - k)) / (2 * k) / ((g(x + h, ratio) - g(x - h, ratio)) / (2 * h))


# -----------------------------------


class Gearbox(ExplicitComponent):
    """
    The gearbox design follows the general approach of the previous DriveSE implementation, however
    with code improvements, the results will likely be different than prior versions.  The gearbox is
    assumed to have 3 stages, with the user specifying a configuration code of either "EEP" or "EPP",
    with the "E" representing epicyclic (planetary) gear stages and "P" representing parallel gear stages.
    For the epicyclic stages, the user also has to specify the number of planets, so the EEP input would
    require something like [3, 3, 0] and EPP would require [3, 0, 0].  The user also specifies the overall
    target gear ratio, and then DrivetrainSE conducts a mass minimization of the three stage ratios that
    meet the target and minimize the overall mass.

    Parameters
    ----------
    gear_configuration : string
        3-letter string of Es or Ps to denote epicyclic or parallel gear configuration
    n_planets : numpy array[3]
        number of planets in each stage
    gear_ratio : float
        overall gearbox speedup ratio
    D_rotor : float, [m]
        rotor diameter
    Q_rotor : float, [N*m]
        rotor torque at rated power
    s_gearbox : float, [m]
        gearbox position along x-axis

    Returns
    -------
    stage_masses : numpy array[3], [kg]
        individual gearbox stage gearbox_masses
    gearbox_mass : float, [kg]
        overall component mass
    gearbox_cm : numpy array[3], [m]
        Gearbox center of mass [x,y,z] measure along shaft from bedplate
    gearbox_I : numpy array[3], [kg*m**2]
        Gearbox mass moments of inertia [Ixx, Iyy, Izz] around its center of mass
    L_gearbox : float, [m]
        length of gearbox
    H_gearbox : float, [m]
        height of gearbox
    D_gearbox : float, [m]
        diameter of gearbox

    """

    _optimum = None, None  # the last case of the optimizer and its result

    def initialize(self):
        self.options.declare("direct_drive", default=True)
        self.options.declare("gearbox_torque_density", default=0.0)

    def setup(self):
        self.add_discrete_input("gear_configuration", val="eep")
        # self.add_discrete_input('shaft_factor', val='normal')
        self.add_discrete_input("planet_numbers", val=[3, 3, 0])
        self.add_input("gear_ratio", val=1.0)
        self.add_input("rotor_diameter", val=0.0, units="m")
        self.add_input("rated_torque", val=0.0, units="N*m")
        self.add_input("machine_rating", val=0.0, units="kW")
        self.add_input("gearbox_mass_user", val=0.0, units="kg")
        self.add_input("gearbox_radius_user", val=0.0, units="m")
        self.add_input("gearbox_length_user", val=0.0, units="m")

        self.add_output("stage_ratios", val=np.zeros(3))
        self.add_output("gearbox_mass", 0.0, units="kg")
        self.add_output("gearbox_I", np.zeros(3), units="kg*m**2")
        self.add_output("gearbox_torque_density", val=0.0, units="N*m/kg")
        self.add_output("L_gearbox", 0.0, units="m")
        self.add_output("D_gearbox", 0.0, units="m")
        self.add_output("carrier_mass", 0.0, units="kg")
        self.add_output("carrier_I", np.zeros(3), units="kg*m**2")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        if self.options["direct_drive"]:
            outputs["stage_ratios"] = np.zeros(3)
            outputs["gearbox_mass"] = outputs["D_gearbox"] = outputs["L_gearbox"] = np.zeros(1)
            outputs["gearbox_I"] = np.zeros(3)
            return

        # Unpack inputs
        config = discrete_inputs["gear_configuration"].lower()
        # shaft_factor = discrete_inputs['shaft_factor']
        n_planets = np.maximum(1.0, np.array(discrete_inputs["planet_numbers"]))
        gear_ratio = np.scalar(inputs["gear_ratio"][0])
        torque = np.scalar(inputs["rated_torque"][0])
        rating = np.scalar(inputs["machine_rating"][0])
        n_stage = 3
        
        # Other gearbox elements that are just estimates: shrink disc and carrier
        m_shrink_disc = rating / 3.0
        m_carrier = 8e3
        outputs["carrier_mass"] = m_shrink_disc + m_carrier
        
        # calculate mass properties
        D_rotor = np.scalar(inputs["rotor_diameter"][0])
        
        R_gearbox = np.scalar(inputs["gearbox_radius_user"][0])
        if np.real(R_gearbox) == 0.0:
            R_gearbox = 0.006 * D_rotor # assumed to be 0.6% of wind turbine rotor diameter, regression from Jan 30th, 2024
                
        L_gearbox = np.scalar(inputs["gearbox_length_user"][0])
        if np.real(L_gearbox) == 0.0:
            L_gearbox = 0.015 * D_rotor # assumed to be 1.5% of wind turbine rotor diameter, regression from Jan 30th, 2024

        # Moment of inertia (without mass yet)
        I = np.zeros(3)
        I[0] = 0.5 * R_gearbox**2
        I[1:] = (1.0 / 12.0) * (3 * R_gearbox**2 + L_gearbox**2)

        # Store some outputs
        outputs["D_gearbox"] = 2 * R_gearbox
        outputs["L_gearbox"] = L_gearbox
        outputs["carrier_I"] = outputs["carrier_mass"] * I[0] * np.array([1.0, 0.5, 0.5])  # Solid disk

        # Now determine gearbox mass
        m_gearbox = np.scalar(inputs["gearbox_mass_user"][0])
        
        if np.real(m_gearbox) == 0.0 and self.options["gearbox_torque_density"] > 0.:
            # NOTE THIS IS DEFAULT BECAUSE WE TRUST IT MORE AND IT IS MUCH QUICKER
            m_gearbox = torque / self.options["gearbox_torque_density"]

        if np.real(m_gearbox) == 0.0:

            # Known configuration checks
            if config not in ["eep", "eep_2", "eep_3", "epp"]:
                raise ValueError("Invalid value for gearbox_configuration.  Must be one of: eep, eep_2, eep_3, epp")

            # The optimizer works with real numbers, which stay the same while derivatives are computed
            ratio_goal = np.real(gear_ratio)
            key = (config, tuple(n_planets), ratio_goal, np.real(torque))
            if key != self._optimum[0]:
                self._optimum = key, self._optimize_stages(config, n_planets, ratio_goal, np.real(torque))
            ratio_stage = self._optimum[1]

            change = gear_ratio - ratio_goal  # imaginary, or zero
            if change != 0.0 and config in ["eep_2", "eep_3"]:
                last = ratio_stage[2]
                x, y = ratio_stage[:2]
                slope = optimum_slope(lambda s: volumeEEP(np.r_[s, last], n_planets, 1.0), x, ratio_goal / last)
                ratio_stage = np.array([x + slope * change / last, y + (1.0 / last - y * slope / last) / x * change, last])
            elif change != 0.0:
                # COBYLA stays at its start for these, with equal ratios for all stages
                ratio_stage = ratio_stage * (gear_ratio / ratio_goal) ** (1.0 / n_stage)

            # Get final volume
            if config.find("eep") >= 0:
                vol = volumeEEP(ratio_stage, n_planets, torque)
            else:
                vol = volumeEPP(ratio_stage, n_planets, torque)
            outputs["stage_ratios"] = ratio_stage

            # Cumulative Kfactor scaling based on values reported in Nejad's paper even though that was probably done with the buggy version of DriveSE
            K = np.mean([48.82 / 15216.504, 53.69 / 17401.453])

            # Shaft length factor
            Kshaft = 1.0  # if shaft_factor == 'normal' else 1.25

            # All factors into the mass
            m_gearbox = K * Kshaft * vol.sum()

            # Other gearbox elements that are just estimates: shrink disc and carrier
            m_gearbox += m_shrink_disc + m_carrier

        # Store outputs
        outputs["gearbox_mass"] = m_gearbox
        outputs["gearbox_I"] = I * m_gearbox
        outputs["gearbox_torque_density"] = torque / m_gearbox

    def _optimize_stages(self, config, n_planets, ratio_goal, torque):
        """Ratios of the stages with the least volume."""
        # Use double sided constraints to hack inequality constraints as COBYLA seems to work better than SLSQP here
        last = {"eep_3": [3.0], "eep_2": [2.0]}.get(config, [])  # fixed ratio of the last stage
        volume = volumeEPP if config == "epp" else volumeEEP
        goal = ratio_goal / np.prod(last)
        result = minimize(
            lambda x: np.real(volume(np.r_[x, last], n_planets, torque)),
            np.real(ratio_goal ** (1.0 / 3.0) * np.ones(3 - len(last))),
            method="cobyla",
            tol=1e-3,
            constraints=[
                {"type": "ineq", "fun": lambda x: np.prod(x) - goal},
                {"type": "ineq", "fun": lambda x: goal - np.prod(x)},
            ],
            options={"maxiter": 100, "disp": False},
        )
        return np.real(np.r_[result.x, last])

    def setup_partials(self):
        if self.options["direct_drive"]:
            return
        size = ["rotor_diameter", "gearbox_radius_user", "gearbox_length_user"]
        mass = ["rated_torque", "gearbox_mass_user"]
        if self.options["gearbox_torque_density"] <= 0.0:
            mass += ["gear_ratio", "machine_rating"]
            self.declare_partials("stage_ratios", "gear_ratio", method="cs")
        self.declare_partials("D_gearbox", size[:2], method="cs")
        self.declare_partials("L_gearbox", size[::2], method="cs")
        self.declare_partials("carrier_mass", "machine_rating", method="cs")
        self.declare_partials("carrier_I", ["machine_rating"] + size[:2], method="cs")
        self.declare_partials(["gearbox_mass", "gearbox_torque_density"], mass, method="cs")
        self.declare_partials("gearbox_I", mass + size, method="cs")
