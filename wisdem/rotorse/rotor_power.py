"""
Script that computes the regulation trajectory of the rotor and the annual energy production

Nikhar J. Abbas, Pietro Bortolotti
January 2020
"""

import functools
import logging

import wisdem.commonse.cnumpy as np
from openmdao.api import Group
from scipy.optimize import minimize_scalar
from wisdem.commonse.cnumpy import PchipInterpolator

from wisdem.ccblade.Polar import Polar
from wisdem.ccblade.ccblade_component import make_rotor
from wisdem.commonse.utilities import smooth_abs, smooth_min
from wisdem.commonse.distribution import WeibullWithMeanCDF
from wisdem.commonse.component import ExplicitComponent
from wisdem.commonse.solvers import brentq

logger = logging.getLogger("wisdem/weis")


class RotorPower(Group):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem(
            "powercurve",
            RegulatedPowerCurve(modeling_options=modeling_options),
            promotes=[
                "v_min",
                "v_max",
                "rated_power",
                "omega_min",
                "omega_max",
                "max_allowable_blade_tip_speed",
                "tsr_operational",
                "control_pitch",
                "drivetrainType",
                "r",
                "chord",
                "theta",
                "Rhub",
                "Rtip",
                "hub_height",
                "precone",
                "tilt",
                "yaw",
                "precurve",
                "precurveTip",
                "presweep",
                "presweepTip",
                "airfoils_aoa",
                "airfoils_Re",
                "airfoils_cl",
                "airfoils_cd",
                "airfoils_cm",
                "nBlades",
                "rho",
                "mu",
                "shearExp",
                "hubloss",
                "tiploss",
                "wakerotation",
                "usecd",
                "nSector",
            ],
        )
        self.add_subsystem("gust", GustETM(std=modeling_options["WISDEM"]["RotorSE"]["gust_std"]))
        self.add_subsystem("cdf", WeibullWithMeanCDF(nspline=modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"]))
        self.add_subsystem("aep", AEP(nspline=modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"]), promotes=["AEP"])

        # Connections to the gust calculation
        self.connect("powercurve.rated_V", "gust.V_hub")

        # Connections to the Weibull CDF
        self.connect("powercurve.V_spline", "cdf.x")

        # Connections to the aep computation component
        self.connect("cdf.F", "aep.CDF_V")
        self.connect("powercurve.P_spline", "aep.P")


class GustETM(ExplicitComponent):
    # OpenMDAO component that generates an "equivalent gust" wind speed by summing an user-defined wind speed at hub height with 3 times sigma. sigma is the turbulent wind speed standard deviation for the extreme turbulence model, see IEC-61400-1 Eq. 19 paragraph 6.3.2.3

    def initialize(self):
        # number of standard deviations for strength of gust
        self.options.declare("std", default=3.0)

    def setup(self):
        # Inputs
        self.add_input("V_mean", val=0.0, units="m/s", desc="IEC average wind speed for turbine class")
        self.add_input("V_hub", val=0.0, units="m/s", desc="hub height wind speed")
        self.add_discrete_input("turbulence_class", val="A", desc="IEC turbulence class")

        # Output
        self.add_output("V_gust", val=0.0, units="m/s", desc="gust wind speed")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        V_mean = np.scalar(inputs["V_mean"][0])
        V_hub = np.scalar(inputs["V_hub"][0])
        std = self.options["std"]
        turbulence_class = discrete_inputs["turbulence_class"]

        if turbulence_class.upper() == "A":
            Iref = 0.16
        elif turbulence_class.upper() == "B":
            Iref = 0.14
        elif turbulence_class.upper() == "C":
            Iref = 0.12
        else:
            raise ValueError("Unknown Turbulence Class: " + str(turbulence_class) + " . Permitted values are A / B / C")

        c = 2.0
        sigma = c * Iref * (0.072 * (V_mean / c + 3) * (V_hub / c - 4) + 10)
        V_gust = V_hub + std * sigma
        outputs["V_gust"] = V_gust


class RegulatedPowerCurve(Group):
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem("compute_power_curve", ComputePowerCurve(modeling_options=modeling_options), promotes=["*"])

        self.add_subsystem("compute_splines", ComputeSplines(modeling_options=modeling_options), promotes=["*"])


class ComputePowerCurve(ExplicitComponent):
    """
    Iteratively call CCBlade to compute the power curve.
    """

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("debug", default=False)

    def setup(self):
        modeling_options = self.options["modeling_options"]
        self.n_span = n_span = modeling_options["WISDEM"]["RotorSE"]["n_span"]
        self.n_aoa = n_aoa = modeling_options["WISDEM"]["RotorSE"]["n_aoa"]  # Number of angle of attacks
        self.n_Re = n_Re = modeling_options["WISDEM"]["RotorSE"]["n_Re"]  # Number of Reynolds, so far hard set at 1
        self.regulation_reg_III = modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"]
        self.fix_pitch_regI12 = modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"]
        self.n_pc = modeling_options["WISDEM"]["RotorSE"]["n_pc"]
        self.n_pc_spline = modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"]
        self._solution = None  # the last operating points

        # parameters
        self.add_input("v_min", val=0.0, units="m/s", desc="cut-in wind speed")
        self.add_input("v_max", val=0.0, units="m/s", desc="cut-out wind speed")
        self.add_input("rated_power", val=0.0, units="W", desc="electrical rated power")
        self.add_input("omega_min", val=0.0, units="rpm", desc="minimum allowed rotor rotation speed")
        self.add_input("omega_max", val=0.0, units="rpm", desc="maximum allowed rotor rotation speed")
        self.add_input("max_allowable_blade_tip_speed", val=0.0, units="m/s", desc="maximum allowed blade tip speed")
        self.add_input("tsr_operational", val=0.0, desc="tip-speed ratio in Region 2 (should be optimized externally)")
        self.add_input(
            "control_pitch",
            val=0.0,
            units="deg",
            desc="pitch angle in region 2 (and region 3 for fixed pitch machines)",
        )
        self.add_input("peak_thrust_shaving", val=1.0, desc="Scalar applied to the max torque within RotorSE for peak thrust shaving. Only used if `peak_thrust_shaving` is True.")

        self.add_discrete_input("drivetrainType", val="GEARED")
        self.add_input("gearbox_efficiency", val=1.0)
        self.add_input(
            "generator_efficiency",
            val=np.ones(self.n_pc),
            desc="Generator efficiency at various rpm values to support table lookup",
        )
        self.add_input(
            "lss_rpm",
            val=np.zeros(self.n_pc),
            units="rpm",
            desc="Low speed shaft RPM values at which the generator efficiency values are given",
        )

        self.add_input(
            "r",
            val=np.zeros(n_span),
            units="m",
            desc="radial locations where blade is defined (should be increasing and not go all the way to hub or tip)",
        )
        self.add_input("chord", val=np.zeros(n_span), units="m", desc="chord length at each section")
        self.add_input(
            "theta",
            val=np.zeros(n_span),
            units="deg",
            desc="twist angle at each section (positive decreases angle of attack)",
        )
        self.add_input("Rhub", val=0.0, units="m", desc="hub radius")
        self.add_input("Rtip", val=0.0, units="m", desc="tip radius")
        self.add_input("hub_height", val=0.0, units="m", desc="hub height")
        self.add_input("precone", val=0.0, units="deg", desc="precone angle")
        self.add_input("tilt", val=0.0, units="deg", desc="shaft tilt")
        self.add_input("yaw", val=0.0, units="deg", desc="yaw error")
        self.add_input("precurve", val=np.zeros(n_span), units="m", desc="precurve at each section")
        self.add_input("precurveTip", val=0.0, units="m", desc="precurve at tip")
        self.add_input("presweep", val=np.zeros(n_span), units="m", desc="presweep at each section")
        self.add_input("presweepTip", val=0.0, units="m", desc="presweep at tip")

        # self.add_discrete_input('airfoils',  val=[0]*n_span,                      desc='CCAirfoil instances')
        self.add_input("airfoils_cl", val=np.zeros((n_span, n_aoa, n_Re)), desc="lift coefficients, spanwise")
        self.add_input("airfoils_cd", val=np.zeros((n_span, n_aoa, n_Re)), desc="drag coefficients, spanwise")
        self.add_input("airfoils_cm", val=np.zeros((n_span, n_aoa, n_Re)), desc="moment coefficients, spanwise")
        self.add_input("airfoils_aoa", val=np.zeros((n_aoa)), units="deg", desc="angle of attack grid for polars")
        self.add_input("airfoils_Re", val=np.zeros((n_Re)), desc="Reynolds numbers of polars")
        self.add_discrete_input("nBlades", val=0, desc="number of blades")
        self.add_input("rho", val=1.225, units="kg/m**3", desc="density of air")
        self.add_input("mu", val=1.81e-5, units="kg/(m*s)", desc="dynamic viscosity of air")
        self.add_input("shearExp", val=0.0, desc="shear exponent")
        self.add_discrete_input(
            "nSector", val=4, desc="number of sectors to divide rotor face into in computing thrust and power"
        )
        self.add_discrete_input("tiploss", val=True, desc="include Prandtl tip loss model")
        self.add_discrete_input("hubloss", val=True, desc="include Prandtl hub loss model")
        self.add_discrete_input(
            "wakerotation",
            val=True,
            desc="include effect of wake rotation (i.e., tangential induction factor is nonzero)",
        )
        self.add_discrete_input("usecd", val=True, desc="use drag coefficient in computing induction factors")

        # outputs
        self.add_output("V", val=np.zeros(self.n_pc), units="m/s", desc="wind vector")
        self.add_output("Omega", val=np.zeros(self.n_pc), units="rpm", desc="rotor rotational speed")
        self.add_output("pitch", val=np.zeros(self.n_pc), units="deg", desc="rotor pitch schedule")
        self.add_output("P", val=np.zeros(self.n_pc), units="W", desc="rotor electrical power")
        self.add_output("P_aero", val=np.zeros(self.n_pc), units="W", desc="rotor mechanical power")
        self.add_output("T", val=np.zeros(self.n_pc), units="N", desc="rotor aerodynamic thrust")
        self.add_output("Q", val=np.zeros(self.n_pc), units="N*m", desc="rotor aerodynamic torque")
        self.add_output("M", val=np.zeros(self.n_pc), units="N*m", desc="blade root moment")
        self.add_output("Cp", val=np.zeros(self.n_pc), desc="rotor electrical power coefficient")
        self.add_output("Cp_aero", val=np.zeros(self.n_pc), desc="rotor aerodynamic power coefficient")
        self.add_output("Ct_aero", val=np.zeros(self.n_pc), desc="rotor aerodynamic thrust coefficient")
        self.add_output("Cq_aero", val=np.zeros(self.n_pc), desc="rotor aerodynamic torque coefficient")
        self.add_output("Cm_aero", val=np.zeros(self.n_pc), desc="rotor aerodynamic moment coefficient")
        self.add_output("ax_induct_rotor", val=np.zeros(self.n_pc), desc="rotor aerodynamic induction")

        self.add_output("V_R25", val=0.0, units="m/s", desc="region 2.5 transition wind speed")
        self.add_output("rated_V", val=0.0, units="m/s", desc="rated wind speed")
        self.add_output("rated_Omega", val=0.0, units="rpm", desc="rotor rotation speed at rated")
        self.add_output("rated_pitch", val=0.0, units="deg", desc="pitch setting at rated")
        self.add_output("rated_T", val=0.0, units="N", desc="rotor aerodynamic thrust at rated")
        self.add_output("rated_Q", val=0.0, units="N*m", desc="rotor aerodynamic torque at rated")
        self.add_output("rated_mech", val=0.0, units="W", desc="Mechanical shaft power at rated")
        self.add_output(
            "ax_induct_regII", val=np.zeros(n_span), desc="rotor axial induction at cut-in wind speed along blade span"
        )
        self.add_output(
            "tang_induct_regII",
            val=np.zeros(n_span),
            desc="rotor tangential induction at cut-in wind speed along blade span",
        )
        self.add_output(
            "aoa_regII",
            val=np.zeros(n_span),
            units="deg",
            desc="angle of attack distribution along blade span at cut-in wind speed",
        )
        self.add_output(
            "L_D",
            val=np.zeros(n_span),
            desc="Lift over drag distribution along blade span at cut-in wind speed",
        )
        self.add_output("Cp_regII", val=0.0, desc="power coefficient at cut-in wind speed")
        self.add_output("Ct_regII", val=0.0, desc="thrust coefficient at cut-in wind speed")
        self.add_output(
            "cl_regII", val=np.zeros(n_span), desc="lift coefficient distribution along blade span at cut-in wind speed"
        )
        self.add_output(
            "cd_regII", val=np.zeros(n_span), desc="drag coefficient distribution along blade span at cut-in wind speed"
        )
        self.add_output("rated_efficiency", val=1.0, desc="Efficiency at rated conditions")


    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Saving out inputs for easy debugging of troublesome cases
        if self.options["debug"]:
            np.savez(
                "debug.npz",
                v_min=inputs["v_min"],
                v_max=inputs["v_max"],
                rated_power=inputs["rated_power"],
                omega_min=inputs["omega_min"],
                omega_max=inputs["omega_max"],
                max_allowable_blade_tip_speed=inputs["max_allowable_blade_tip_speed"],
                peak_thrust_shaving=inputs["peak_thrust_shaving"],
                tsr_operational=inputs["tsr_operational"],
                control_pitch=inputs["control_pitch"],
                gearbox_efficiency=inputs["gearbox_efficiency"],
                generator_efficiency=inputs["generator_efficiency"],
                lss_rpm=inputs["lss_rpm"],
                r=inputs["r"],
                chord=inputs["chord"],
                theta=inputs["theta"],
                Rhub=inputs["Rhub"],
                Rtip=inputs["Rtip"],
                hub_height=inputs["hub_height"],
                precone=inputs["precone"],
                tilt=inputs["tilt"],
                yaw=inputs["yaw"],
                precurve=inputs["precurve"],
                precurveTip=inputs["precurveTip"],
                presweep=inputs["presweep"],
                presweepTip=inputs["presweepTip"],
                airfoils_cl=inputs["airfoils_cl"],
                airfoils_cd=inputs["airfoils_cd"],
                airfoils_cm=inputs["airfoils_cm"],
                airfoils_aoa=inputs["airfoils_aoa"],
                airfoils_Re=inputs["airfoils_Re"],
                rho=inputs["rho"],
                mu=inputs["mu"],
                shearExp=inputs["shearExp"],
                nBlades=discrete_inputs["nBlades"],
            )
        self.ccblade = make_rotor(inputs, discrete_inputs)
        one = lambda name: inputs[name][0]

        # Wind speeds, closer together in the middle of the range
        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, self.n_pc)))))
        grid1 = (grid0 - grid0[0]) / (grid0[-1] - grid0[0])
        U = grid1 * (one("v_max") - one("v_min")) + one("v_min")

        # Rtip is passed without cone to CCBlade, which multiplies it by the cos(cone) internally,
        # but it is also multiplied by cos(cone) to be used correctly in this script
        Rtip_cone = one("Rtip") * np.cos(np.deg2rad(one("precone")))
        tsr = one("tsr_operational")

        # Maximum rotor speed (rad/s)- either by TS or by control input
        limits = []
        if one("max_allowable_blade_tip_speed") > 0.0:
            limits.append(one("max_allowable_blade_tip_speed") / Rtip_cone)
        if one("omega_max") > 0.0:
            limits.append(one("omega_max") * np.pi / 30.0)
        Omega_max = functools.reduce(np.minimum, limits, np.inf)
        Omega_min = one("omega_min") * np.pi / 30.0
        U_limit = Omega_max * Rtip_cone / tsr  # wind speed where the rotor reaches its maximum speed

        # Rotor speed (rpm) from the tip speed ratio within the limits
        def speed(U):
            return np.maximum(np.minimum(U * tsr / Rtip_cone, Omega_max), Omega_min) * 30.0 / np.pi

        # Drivetrain efficiency as function of the rotor speed
        lss_rpm = inputs["lss_rpm"]
        gen_eff = inputs["generator_efficiency"]
        if not np.any(lss_rpm):
            lss_rpm = np.linspace(np.maximum(0.1, speed(U[0])), speed(U[-1]), self.n_pc - 1)
            _, gen_eff = compute_P_and_eff(
                one("rated_power") * lss_rpm / lss_rpm[-1],
                one("rated_power"),
                np.zeros(self.n_pc - 1),
                discrete_inputs["drivetrainType"],
                np.zeros((self.n_pc - 1, 2)),
            )
        driveEta = one("gearbox_efficiency") * gen_eff

        # The operating points are found with real numbers.  They are kept because derivatives are asked for at the same
        # inputs many times.
        key = [np.real(inputs[k]).ravel() for k in inputs] + [[hash(str(sorted(dict(discrete_inputs).items())))]]
        key = np.concatenate(key)
        if self._solution is None or not np.array_equal(key, self._solution[0]):
            real = {k: np.real(inputs[k]) for k in inputs}
            curve = _PowerCurve(make_rotor(real, discrete_inputs).rotor, np.real(lss_rpm), np.real(driveEta), real)
            curve.speed = lambda U: np.real(speed(U))
            curve.U_limit = np.real(U_limit)
            self._solution = key, curve.find(np.real(U), self.fix_pitch_regI12, self.regulation_reg_III)
        points = self._solution[1]

        # One Newton iteration, with complex numbers if the inputs are complex, makes them accurate and gives them the
        # derivatives that follow from their equations.
        curve = _PowerCurve(self.ccblade.rotor, lss_rpm, driveEta, inputs)
        curve.speed, curve.U_limit = speed, U_limit
        P_rated = one("rated_power")
        if points["found"]:
            max_T = None
            if points["unshaved"] is not None:
                U_rated, pitch_rated = curve.refine_rated(*points["unshaved"], max_T)
                max_T = one("peak_thrust_shaving") * curve.run(U_rated, speed(U_rated), pitch_rated).T
            U_rated, pitch_rated = curve.refine_rated(*points["rated"], max_T)
        else:
            # No rated conditions, so just assume last values
            max_T, U_rated, pitch_rated = None, U[-1] + 1e-6, None
        Omega_rated = speed(U_rated if points["found"] else U[-1])

        i_rated = points["i_rated"]
        Uhub = np.r_[U[:i_rated], U_rated, U[i_rated:]]
        Omega_rpm = np.r_[speed(U[:i_rated]), np.ones(self.n_pc - i_rated) * Omega_rated]
        pitch = curve.refine_pitch(Uhub, Omega_rpm, points["pitch"], points["kind"], max_T)
        if pitch_rated is not None:
            pitch[i_rated] = pitch_rated

        # ---- evaluate all points ----
        out = self.ccblade.rotor.evaluate(Uhub, Omega_rpm, pitch, coefficients="turbine")
        eff = np.interp(Omega_rpm, lss_rpm, driveEta)
        T, Q, M, P_aero, Cp_aero, Ct_aero, Cq_aero, Cm_aero = [
            np.array(out[key]) for key in ["T", "Q", "Mb", "P", "CP", "CT", "CQ", "CMb"]
        ]
        P = P_aero * eff
        Cp = Cp_aero * eff
        if not points["found"]:  # a repeated point
            for x in (T, Q, M, P_aero, P, Cp, Cp_aero, Ct_aero, Cq_aero, Cm_aero):
                x[-1] = x[-2]
        if points["found"] and not self.regulation_reg_III:
            i_3 = np.arange(self.n_pc) > i_rated
            wind = 0.5 * one("rho") * np.pi * Rtip_cone**2 * Uhub[i_3] ** 3
            P[i_3] = P_rated
            P_aero[i_3] = P_aero[i_rated]
            Q[i_3] = P_rated / (Omega_rpm[i_3] * np.pi / 30.0)
            Cp[i_3] = P_rated / wind
            Cp_aero[i_3] = P_aero[i_rated] / wind
            for x in (T, M, pitch, Ct_aero, Cq_aero, Cm_aero):
                x[i_3] = 0.0

        # Store outputs
        outputs["V"] = Uhub
        outputs["Omega"] = Omega_rpm
        outputs["pitch"] = pitch
        outputs["T"] = T
        outputs["Q"] = Q
        outputs["M"] = M
        outputs["P"] = P
        outputs["Cp"] = Cp
        outputs["P_aero"] = P_aero
        outputs["Cp_aero"] = Cp_aero
        outputs["Ct_aero"] = Ct_aero
        outputs["Cq_aero"] = Cq_aero
        outputs["Cm_aero"] = Cm_aero

        if U_limit < U[-1]:
            outputs["V_R25"] = U_limit
        outputs["rated_V"] = U_rated
        outputs["rated_Omega"] = Omega_rated
        outputs["rated_pitch"] = pitch[i_rated]
        outputs["rated_T"] = T[i_rated]
        outputs["rated_Q"] = Q[i_rated]
        outputs["rated_mech"] = P_aero[i_rated]
        outputs["rated_efficiency"] = eff[i_rated]

        # Flow along the blade
        r = inputs["r"]
        loads = self.ccblade.rotor.loads(Uhub, Omega_rpm, pitch, 0.0)
        a = loads.a * r
        outputs["ax_induct_rotor"] = np.sum(0.5 * (a[:, 1:] + a[:, :-1]) * np.diff(r), axis=1) * 2.0 / r[-1] ** 2.0
        i = np.argmin(np.abs(Omega_rpm / 30.0 * np.pi * Rtip_cone / Uhub - tsr))
        outputs["ax_induct_regII"] = loads.a[i]
        outputs["tang_induct_regII"] = loads.ap[i]
        outputs["aoa_regII"] = loads.alpha[i]
        outputs["cl_regII"] = loads.cl[i]
        outputs["cd_regII"] = loads.cd[i]
        outputs["L_D"] = loads.cl[i] / loads.cd[i]
        outputs["Cp_regII"] = Cp_aero[i]
        outputs["Ct_regII"] = Ct_aero[i]


class _PowerCurve:
    """Pitch angles and rated wind speed of a regulated rotor.

    The pitch angle at a wind speed is of one of these kinds:

    - "fixed": the minimum pitch angle, where the rotor turns with the optimal tip speed ratio
    - "best": maximum power, where the rotor speed is at one of its limits below rated power
    - "thrust": the thrust is at its limit
    - "power": rated power
    - "limit": rated power at the wind speed where the rotor reaches its maximum speed
    """

    H = 1e-2  # step in the pitch angle (deg) for differences

    def __init__(self, rotor, lss_rpm, efficiency, inputs):
        self.rotor, self.lss_rpm, self.efficiency = rotor, lss_rpm, efficiency
        self.P_rated, self.min_pitch = inputs["rated_power"][0], inputs["control_pitch"][0]
        self.shaving = inputs["peak_thrust_shaving"][0]
        self.Omega_min = inputs["omega_min"][0]
        self.tsr, self.Rtip = inputs["tsr_operational"][0], inputs["Rtip"][0] * np.cos(np.deg2rad(inputs["precone"][0]))

    def run(self, U, rpm, pitch):
        res = self.rotor.evaluate(U, rpm, pitch)
        res["P"] = res["P"] * np.interp(rpm, self.lss_rpm, self.efficiency)
        return res

    # ---- search with real numbers ----
    def _pitch(self, U, start, max_T, fix_low_speed, rated_rpm=None):
        """Pitch angle and kind at one wind speed.  Rated power is kept if rated_rpm, the rated rotor speed, is given."""
        rpm = self.speed(U) if rated_rpm is None else rated_rpm
        if rated_rpm is not None:
            f = lambda x: self.run(U, rpm, x).P / self.P_rated - 1.0
            try:
                pitch, kind = brentq(f, start, start + 15.0), "power"
            except ValueError:
                pitch, kind = minimize_scalar(lambda x: np.abs(f(x)), bounds=(start, start + 15.0), method="bounded").x, "fixed"
        elif np.abs(rpm - U * self.tsr / self.Rtip * 30.0 / np.pi) < 1e-9 * rpm or (fix_low_speed and rpm <= self.Omega_min):
            pitch, kind = self.min_pitch, "fixed"
        else:
            f = lambda x: -self.run(U, rpm, x).P / np.abs(self.P_rated)
            bounds = self.min_pitch, max(self.min_pitch, start) + 10.0
            pitch, kind = minimize_scalar(f, bounds=bounds, method="bounded", options={"xatol": 1e-5}).x, "best"
            if pitch < self.min_pitch + 2 * self.H or f(self.min_pitch) <= f(pitch):
                pitch, kind = self.min_pitch, "fixed"
        if max_T is not None and self.run(U, rpm, pitch).T > max_T:
            f = lambda x: self.run(U, rpm, x).T / max_T - 1.0
            pitch, kind = brentq(f, pitch, pitch + 30.0), "thrust"
        return pitch, kind

    def _below_rated(self, U, max_T, fix):
        """Points below rated power, and wind speed, pitch angle and kind at rated power or None."""
        points = []
        for i, Ui in enumerate(U):
            x = self._pitch(Ui, points[-1][0] if points else self.min_pitch, max_T, fix)
            if self.run(Ui, self.speed(Ui), x[0]).P >= self.P_rated:
                if i == 0:
                    raise ValueError("The rotor reaches rated power at the lowest wind speed")
                start = points[-1][0]
                at = lambda u: self._pitch(u, start, max_T, fix)
                f = lambda u: self.run(u, self.speed(u), at(u)[0]).P / self.P_rated - 1.0
                if U[i - 1] < self.U_limit <= Ui and f(self.U_limit * (1 - 1e-7)) < 0.0 <= f(self.U_limit * (1 + 1e-7)):
                    # Power jumps where the rotor reaches its maximum speed, because the pitch angle changes from the
                    # minimum to the best one.  Rated power is in between.
                    pitch = [at(self.U_limit * (1 + x))[0] for x in (-1e-7, 1e-7)]
                    g = lambda x: self.run(self.U_limit, self.speed(self.U_limit), x).P / self.P_rated - 1.0
                    return points, (self.U_limit, brentq(g, *pitch), "limit")
                U_rated = brentq(f, U[i - 1], Ui, xtol=1e-9)
                return points, (U_rated, *at(U_rated))
            points.append(x)
        return points, None

    def find(self, U, fix, region3):
        points, rated = self._below_rated(U, None, fix)
        found, unshaved, max_T = rated is not None, None, None
        if found and self.shaving < 1.0:
            unshaved = rated
            max_T = self.shaving * self.run(rated[0], self.speed(rated[0]), rated[1]).T
            points, rated = self._below_rated(U, max_T, fix)
            if rated is None:  # the thrust limit keeps the rotor below rated power
                raise ValueError("The rotor does not reach rated power with the limit on thrust from peak_thrust_shaving")
        i_rated = len(points)
        points.append((rated[1], rated[2].replace("limit", "power")) if found else points[-1])
        if found:
            rpm = self.speed(rated[0])
            for Ui in U[i_rated:]:
                points.append(self._pitch(Ui, points[-1][0], max_T, fix, rpm) if region3 else (0.0, "fixed"))
        pitch, kind = map(np.array, zip(*points))
        return dict(found=found, unshaved=unshaved, rated=rated, i_rated=i_rated, pitch=pitch, kind=kind)

    # ---- one Newton iteration, also with complex numbers ----
    def refine_pitch(self, U, rpm, pitch, kind, max_T):
        """Pitch angles closer to the solutions of their equations."""
        U, rpm, pitch, kind = map(np.atleast_1d, (U, rpm, pitch, kind))
        out = pitch + 0.0 * self.min_pitch
        at_minimum = (kind == "fixed") & (pitch == np.real(self.min_pitch))
        out[at_minimum] = self.min_pitch
        i = np.flatnonzero(kind != "fixed")
        if len(i) == 0:
            return out
        U, rpm, x, kind, n, h = U[i], rpm[i], pitch[i], kind[i], len(i), self.H
        res = self.run(np.tile(U, 3), np.tile(rpm, 3), np.r_[x - h, x, x + h])
        P, T = np.reshape(res.P, (3, n)) / self.P_rated, np.reshape(res.T, (3, n))
        limit = np.inf if max_T is None else max_T
        residual = np.where(kind == "best", (P[2] - P[0]) / (2 * h), np.where(kind == "power", P[1] - 1.0, T[1] / limit - 1.0))
        slope = np.where(
            kind == "best",
            (P[2] - 2 * P[1] + P[0]) / h**2,
            np.where(kind == "power", (P[2] - P[0]) / (2 * h), (T[2] - T[0]) / (2 * h * limit)),
        )
        slope = np.real(slope)
        out[i] = x - residual / np.where(slope == 0.0, np.inf, slope)
        return out

    def refine_rated(self, U, pitch, kind, max_T):
        """Rated wind speed and its pitch angle, closer to the solution."""
        if kind == "limit":
            return self.U_limit, self.refine_pitch(self.U_limit, self.speed(self.U_limit), pitch, "power", None)[0]
        h = 1e-4 * U
        at = lambda u: self.refine_pitch(u, self.speed(u), pitch, kind, max_T)[0]
        f = lambda u: self.run(u, self.speed(u), at(u)).P / self.P_rated - 1.0
        U = U - f(U) / np.real((f(U + h) - f(U - h)) / (2 * h))
        return U, at(U)


class ComputeSplines(ExplicitComponent):
    """
    Compute splined quantities for V, P, and Omega.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        self.n_pc = modeling_options["WISDEM"]["RotorSE"]["n_pc"]
        self.n_pc_spline = modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"]

        self.add_input("v_min", val=0.0, units="m/s", desc="cut-in wind speed")
        self.add_input("v_max", val=0.0, units="m/s", desc="cut-out wind speed")
        self.add_input("V", val=np.zeros(self.n_pc), units="m/s", desc="wind vector")
        self.add_input("Omega", val=np.zeros(self.n_pc), units="rpm", desc="rotor rotational speed")
        self.add_input("P", val=np.zeros(self.n_pc), units="W", desc="rotor electrical power")

        self.add_output("V_spline", val=np.zeros(self.n_pc_spline), units="m/s", desc="wind vector")
        self.add_output("P_spline", val=np.zeros(self.n_pc_spline), units="W", desc="rotor electrical power")
        self.add_output("Omega_spline", val=np.zeros(self.n_pc_spline), units="rpm", desc="omega")

    def compute(self, inputs, outputs):
        # Fit spline to powercurve for higher grid density
        V_spline = np.linspace(inputs["v_min"][0], inputs["v_max"][0], self.n_pc_spline)
        spline = PchipInterpolator(inputs["V"], inputs["P"])
        P_spline = spline(V_spline)
        spline = PchipInterpolator(inputs["V"], inputs["Omega"])
        Omega_spline = spline(V_spline)

        # outputs
        outputs["V_spline"] = V_spline.flatten()
        outputs["P_spline"] = P_spline.flatten()
        outputs["Omega_spline"] = Omega_spline.flatten()


# Class to define a constraint so that the blade cannot operate in stall conditions
class NoStallConstraint(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")
        self._stall_angles = {}

    def stall_angle(self, *polar):
        """Stall angle of a polar.  Values are kept, because most polars do not change with most design variables."""
        if any(np.any(np.imag(x)) for x in polar):
            return eval_unsteady(*polar)["alpha1"]
        polar = [np.real(x) for x in polar]
        key = b"".join(x.tobytes() for x in polar)
        if key not in self._stall_angles:
            self._stall_angles[key] = eval_unsteady(*polar)["alpha1"]
        return self._stall_angles[key]

    def setup(self):
        modeling_options = self.options["modeling_options"]
        self.n_span = n_span = modeling_options["WISDEM"]["RotorSE"]["n_span"]
        self.n_aoa = n_aoa = modeling_options["WISDEM"]["RotorSE"]["n_aoa"]  # Number of angle of attacks
        self.n_Re = n_Re = modeling_options["WISDEM"]["RotorSE"]["n_Re"]  # Number of Reynolds, so far hard set at 1

        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        self.add_input("aoa_along_span", val=np.zeros(n_span), units="deg", desc="Angle of attack along blade span")
        self.add_input("stall_margin", val=3.0, units="deg", desc="Minimum margin from the stall angle")
        self.add_input(
            "min_s",
            val=0.25,
            desc="Minimum nondimensional coordinate along blade span where to define the constraint (blade root typically stalls)",
        )
        self.add_input("airfoils_cl", val=np.zeros((n_span, n_aoa, n_Re)), desc="lift coefficients, spanwise")
        self.add_input("airfoils_cd", val=np.zeros((n_span, n_aoa, n_Re)), desc="drag coefficients, spanwise")
        self.add_input("airfoils_cm", val=np.zeros((n_span, n_aoa, n_Re)), desc="moment coefficients, spanwise")
        self.add_input("airfoils_aoa", val=np.zeros((n_aoa)), units="deg", desc="angle of attack grid for polars")

        self.add_output(
            "no_stall_constraint",
            val=np.zeros(n_span),
            desc="Constraint, ratio between angle of attack plus a margin and stall angle",
        )
        self.add_output(
            "stall_angle_along_span", val=np.zeros(n_span), units="deg", desc="Stall angle along blade span"
        )

    def compute(self, inputs, outputs):
        if len(self._stall_angles) > 20 * len(inputs["s"]):
            self._stall_angles.clear()

        i_min = np.argmin(np.abs(inputs["min_s"] - inputs["s"]))
        n_span = len(inputs["s"])

        for i in range(n_span):
            outputs["stall_angle_along_span"][i] = self.stall_angle(
                inputs["airfoils_aoa"], *(inputs["airfoils_" + c][i, :, 0] for c in ("cl", "cd", "cm"))
            )
            if outputs["stall_angle_along_span"][i] == 0:
                outputs["stall_angle_along_span"][i] = 1e-6  # To avoid nan

        for i in range(i_min, n_span):
            outputs["no_stall_constraint"][i] = (inputs["aoa_along_span"][i] + inputs["stall_margin"][0]) / outputs[
                "stall_angle_along_span"
            ][i]

            if outputs["stall_angle_along_span"][i] <= 1.0e-6:
                outputs["no_stall_constraint"][i] = 0.0

            logger.debug(
                "Blade is violating the minimum margin to stall at span location %.2f %%" % (np.real(inputs["s"][i]) * 100.0)
            )


class AEP(ExplicitComponent):
    def initialize(self):
        self.options.declare("nspline")

    def setup(self):
        n_pc_spline = self.options["nspline"]
        """integrate to find annual energy production"""

        # inputs
        self.add_input(
            "CDF_V",
            val=np.zeros(n_pc_spline),
            units="m/s",
            desc="cumulative distribution function evaluated at each wind speed",
        )
        self.add_input("P", val=np.zeros(n_pc_spline), units="W", desc="power curve (power)")
        self.add_input(
            "lossFactor", val=1.0, desc="multiplicative factor for availability and other losses (soiling, array, etc.)"
        )

        # outputs
        self.add_output("AEP", val=0.0, units="kW*h", desc="annual energy production")

    def compute(self, inputs, outputs):
        lossFactor = inputs["lossFactor"][0]
        P = inputs["P"]
        CDF_V = inputs["CDF_V"]

        factor = lossFactor / 1e3 * 365.0 * 24.0
        try:
            # Numpy v1/2 clash
            outputs["AEP"] = factor * np.trapezoid(P, CDF_V)  # in kWh
        except AttributeError:
            outputs["AEP"] = factor * np.trapz(P, CDF_V)  # in kWh


def compute_P_and_eff(aeroPower, ratedPower, Omega_rpm, drivetrainType, drivetrainEff):
    if not np.any(drivetrainEff):
        drivetrainType = drivetrainType.upper()
        if drivetrainType == "GEARED":
            constant = 0.01289
            linear = 0.08510
            quadratic = 0.0

        elif drivetrainType == "SINGLE_STAGE":
            constant = 0.01331
            linear = 0.03655
            quadratic = 0.06107

        elif drivetrainType == "MULTI_DRIVE":
            constant = 0.01547
            linear = 0.04463
            quadratic = 0.05790

        elif drivetrainType in ["PM_DIRECT_DRIVE", "DIRECT_DRIVE", "DIRECT DRIVE"]:
            constant = 0.01007
            linear = 0.02000
            quadratic = 0.06899

        elif drivetrainType == "CONSTANT_EFF":
            constant = 0.00
            linear = 0.07
            quadratic = 0.0
        else:
            raise ValueError("The drivetrain model is not supported! Please check rotor_power.py")

        Pbar0 = aeroPower / ratedPower

        # handle negative power case (with absolute value)
        Pbar1, dPbar1_dPbar0 = smooth_abs(Pbar0, dx=0.01)

        # truncate idealized power curve for purposes of efficiency calculation
        Pbar, dPbar_dPbar1, _ = smooth_min(Pbar1, 1.0, pct_offset=0.01)

        # compute efficiency
        eff = 1.0 - (constant / Pbar + linear + quadratic * Pbar)
        eff = np.maximum(eff, 1e-3)
    else:
        # Use table lookup from rpm to calculate total efficiency
        eff = np.interp(Omega_rpm, drivetrainEff[:, 0], drivetrainEff[:, 1])

    return aeroPower * eff, eff


def eval_unsteady(alpha, cl, cd, cm):
    # calculate unsteady coefficients from polars for OpenFAST's Aerodyn

    unsteady = {}
    Re = 1e6  # Does not factor into any calculations
    mypolar = Polar(Re=Re, alpha=alpha, cl=cl, cd=cd, cm=cm, compute_params=True, radians=False)
    (alpha0, alpha1, alpha2, cnSlope, cn1, cn2, cd0, cm0) = mypolar.unsteadyParams()
    unsteady["alpha0"] = alpha0
    unsteady["alpha1"] = alpha1
    unsteady["alpha2"] = alpha2
    unsteady["Cd0"] = cd0
    unsteady["Cm0"] = cm0
    unsteady["Cn1"] = cn1
    unsteady["Cn2"] = cn2
    unsteady["C_nalpha"] = cnSlope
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
