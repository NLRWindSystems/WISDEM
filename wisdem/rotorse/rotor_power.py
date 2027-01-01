"""
Script that computes the regulation trajectory of the rotor and the annual energy production

Nikhar J. Abbas, Pietro Bortolotti
January 2020
"""

import functools
import logging

import wisdem.commonse.cnumpy as np
from openmdao.api import Group
from wisdem.commonse.cnumpy import PchipInterpolator

from wisdem.ccblade.Polar import Polar, _find_alpha0
from wisdem.ccblade.ccblade_component import ROTOR_SCALARS, ROTOR_TABLES, make_rotor
from wisdem.ccblade.derivatives import (
    Dual,
    Inputs,
    RotorDerivatives,
    SparseJacobianComponent,
    choose,
    concatenate,
    interp,
    maximum,
    minimum,
    pchip_jacobian,
)
from wisdem.commonse.utilities import smooth_abs, smooth_min
from wisdem.commonse.distribution import WeibullWithMeanCDF
from wisdem.commonse.component import ExplicitComponent
from wisdem.commonse.solvers import bracketed_newton
from wisdem.rotorse.deflected_rotor import BEAM_INPUTS, DeflectedRotor, DeflectedRotorDerivatives, add_beam_inputs, deflected_rotor
from wisdem.drivetrainse.generator import N_LOAD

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
                "min_pitch_limit",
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
            ]
            + (BEAM_INPUTS if modeling_options["WISDEM"]["RotorSE"].get("aeroelastic_performance", False) else []),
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

    def setup_partials(self):
        self.declare_partials("V_gust", ["V_mean", "V_hub"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        c = 2.0
        Iref = {"A": 0.16, "B": 0.14, "C": 0.12}[discrete_inputs["turbulence_class"].upper()]
        slope = self.options["std"] * c * Iref * 0.072 / c
        partials["V_gust", "V_mean"] = slope * (inputs["V_hub"] / c - 4)
        partials["V_gust", "V_hub"] = 1.0 + slope * (inputs["V_mean"] / c + 3)


class RegulatedPowerCurve(Group):
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem("compute_power_curve", ComputePowerCurve(modeling_options=modeling_options), promotes=["*"])

        self.add_subsystem("compute_splines", ComputeSplines(modeling_options=modeling_options), promotes=["*"])


class ComputePowerCurve(SparseJacobianComponent):
    """
    Iteratively call CCBlade to compute the power curve.

    The derivatives are analytic.  Those of the pitch angles and of the rated wind speed follow from the equations that
    define them.  With the airfoil tables the Jacobian has about 470 x 84000 entries, too many for a dense matrix, but few
    of them are not zero.

    With the option aeroelastic_performance, the blades are bent and twisted by their loads at every operating point.
    """

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("debug", default=False)

    def _rotor(self, inputs, discrete_inputs):
        return (deflected_rotor if self.deflected else make_rotor)(inputs, discrete_inputs)

    def setup(self):
        modeling_options = self.options["modeling_options"]
        self.n_span = n_span = modeling_options["WISDEM"]["RotorSE"]["n_span"]
        self.n_aoa = n_aoa = modeling_options["WISDEM"]["RotorSE"]["n_aoa"]  # Number of angle of attacks
        self.n_Re = n_Re = modeling_options["WISDEM"]["RotorSE"]["n_Re"]  # Number of Reynolds, so far hard set at 1
        self.regulation_reg_III = modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"]
        self.fix_pitch_regI12 = modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"]
        self.n_pc = modeling_options["WISDEM"]["RotorSE"]["n_pc"]
        self.n_pc_spline = modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"]
        self.deflected = modeling_options["WISDEM"]["RotorSE"].get("aeroelastic_performance", False)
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
        self.add_input(
            "min_pitch_limit",
            val=0.0,
            units="deg",
            desc="smallest pitch angle in the regions where the pitch angle is searched for. No effect if larger than control_pitch",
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
        # The detailed generator models know the efficiency at any speed and power
        self.n_load = N_LOAD if modeling_options.get("flags", {}).get("generator", False) else 0
        if self.n_load > 0:
            self.add_input(
                "map_load",
                val=np.zeros(self.n_load),
                desc="Powers relative to rated power at which generator_efficiency_map is given",
            )
            self.add_input(
                "generator_efficiency_map",
                val=np.zeros(self.n_pc * self.n_load),
                desc="Generator efficiency at each lss_rpm, for one power after the other. Replaces generator_efficiency if not zero",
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

        if self.deflected:
            add_beam_inputs(self, n_span)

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


    def _grid(self):
        """Wind speeds between 0 and 1, closer together in the middle of the range."""
        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, self.n_pc)))))
        return (grid0 - grid0[0]) / (grid0[-1] - grid0[0])

    def _regulation(self, inputs, discrete_inputs):
        """Wind speeds, rotor speed as a function of the wind speed, and drivetrain efficiency as a function of rotor speed and power."""
        one = lambda name: inputs[name][0]

        U = self._grid() * (one("v_max") - one("v_min")) + one("v_min")

        # Rtip is passed without cone to CCBlade, which multiplies it by the cos(cone) internally,
        # but it is also multiplied by cos(cone) to be used correctly in this script
        Rtip_cone = one("Rtip") * np.cos(np.deg2rad(one("precone")))
        tsr = one("tsr_operational")

        # Maximum rotor speed (rad/s)- either by TS or by control input
        limits = []
        if np.real(one("max_allowable_blade_tip_speed")) > 0.0:
            limits.append(one("max_allowable_blade_tip_speed") / Rtip_cone)
        if np.real(one("omega_max")) > 0.0:
            limits.append(one("omega_max") * np.pi / 30.0)
        Omega_max = functools.reduce(np.minimum, limits) if limits else np.inf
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
        load = None
        if self._has_map(inputs):
            gen_eff, load = inputs["generator_efficiency_map"], inputs["map_load"]
        driveEta = DrivetrainEfficiency(lss_rpm, one("gearbox_efficiency") * gen_eff, load, one("rated_power"))
        return U, U_limit, speed, driveEta, Rtip_cone

    def _has_map(self, inputs):
        return self.n_load > 0 and np.any(inputs["generator_efficiency_map"])

    def _operating_points(self, inputs, discrete_inputs, ccblade, U, U_limit, speed, driveEta):
        """Pitch angles and rated conditions, and the object that finds them.

        They are found with real numbers, and kept because derivatives are asked for at the same inputs many times.
        """
        key = [np.real(inputs[k]).ravel() for k in inputs] + [[hash(str(sorted(dict(discrete_inputs).items())))]]
        key = np.concatenate(key)
        if self._solution is None or not np.array_equal(key, self._solution[0]):
            real = {k: np.real(inputs[k]) for k in inputs}
            ccblade = self._rotor(real, discrete_inputs) if np.iscomplexobj(U) else ccblade
            search = _PowerCurve(ccblade.rotor, driveEta.real, real)
            search.speed = lambda U: np.real(speed(U))
            search.U_limit = np.real(U_limit)
            self._solution = key, search.find(np.real(U), self.fix_pitch_regI12, self.regulation_reg_III), search
        return self._solution[1:]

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
                min_pitch_limit=inputs["min_pitch_limit"],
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
        self.ccblade = self._rotor(inputs, discrete_inputs)
        one = lambda name: inputs[name][0]
        U, U_limit, speed, driveEta, Rtip_cone = self._regulation(inputs, discrete_inputs)
        tsr = one("tsr_operational")
        points, search = self._operating_points(
            inputs, discrete_inputs, self.ccblade, U, U_limit, speed, driveEta
        )

        found, i_rated = points["rated"] is not None, points["i_rated"]
        P_rated = one("rated_power")
        if np.iscomplexobj(U):
            # The points follow from equations, which give their derivatives
            if "slope" not in points:
                search.find_slopes(points)
            curve = _PowerCurve(self.ccblade.rotor, driveEta, inputs)
            curve.speed, curve.U_limit = speed, U_limit
            max_T = None
            if points["unshaved"] is not None:
                U_rated, pitch_rated = curve.differentiate_rated(points["unshaved"], None)
                max_T = one("peak_thrust_shaving") * curve.run(U_rated, speed(U_rated), pitch_rated).T
            if found:
                U_rated, pitch_rated = curve.differentiate_rated(points["rated"], max_T)
        elif found:
            U_rated, pitch_rated = points["rated"]["U"], points["rated"]["pitch"]
        if not found:  # No rated conditions, so just assume last values
            U_rated = U[-1] + 1e-6
        Omega_rated = speed(U_rated if found else U[-1])

        Uhub = np.r_[U[:i_rated], U_rated, U[i_rated:]]
        Omega_rpm = np.r_[speed(U[:i_rated]), np.ones(self.n_pc - i_rated) * Omega_rated]
        pitch = points["pitch"].copy()
        if np.iscomplexobj(U):
            pitch = curve.differentiate_pitch(Uhub, Omega_rpm, pitch, points["kind"], points["slope"], max_T)
            if found:
                pitch[i_rated] = pitch_rated

        # ---- evaluate all points ----
        out = self.ccblade.rotor.evaluate(Uhub, Omega_rpm, pitch, coefficients="turbine")
        T, Q, M, P_aero, Cp_aero, Ct_aero, Cq_aero, Cm_aero = [
            np.array(out[key]) for key in ["T", "Q", "Mb", "P", "CP", "CT", "CQ", "CMb"]
        ]
        eff = driveEta(Omega_rpm, P_aero)
        P = P_aero * eff
        Cp = Cp_aero * eff
        if not found:  # a repeated point
            for x in (T, Q, M, P_aero, P, Cp, Cp_aero, Ct_aero, Cq_aero, Cm_aero):
                x[-1] = x[-2]
        if found and not self.regulation_reg_III:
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
        # The first point with the optimal tip speed ratio.  Without rounding, noise would pick one of several, and those at
        # higher wind speeds may have their thrust limited.
        i = np.argmin(np.round(np.abs(Omega_rpm / 30.0 * np.pi * Rtip_cone / Uhub - tsr), 8))
        outputs["ax_induct_regII"] = loads.a[i]
        outputs["tang_induct_regII"] = loads.ap[i]
        outputs["aoa_regII"] = loads.alpha[i]
        outputs["cl_regII"] = loads.cl[i]
        outputs["cd_regII"] = loads.cd[i]
        outputs["L_D"] = loads.cl[i] / loads.cd[i]
        outputs["Cp_regII"] = Cp_aero[i]
        outputs["Ct_regII"] = Ct_aero[i]

    def setup_partials(self):
        limits = ["omega_max", "max_allowable_blade_tip_speed", "tsr_operational", "Rtip", "precone"]
        control = ["v_min", "v_max", "rated_power", "omega_min", "control_pitch", "min_pitch_limit", "peak_thrust_shaving"]
        drivetrain = ["gearbox_efficiency", "generator_efficiency", "lss_rpm"]
        if self.n_load > 0:
            drivetrain += ["map_load", "generator_efficiency_map"]
        blade = ["r", "chord", "theta", "precurve", "presweep", "presweepTip"] + ROTOR_SCALARS + ROTOR_TABLES
        if self.deflected:
            blade += ["airfoils_cm"] + BEAM_INPUTS
        everything = list(dict.fromkeys(limits + control + drivetrain + blade))
        outputs = [k for k in self._var_rel_names["output"] if k != "V_R25"]
        self.declare_partials("V_R25", limits)
        self.declare_partials(outputs, everything)

    def derivatives(self, inputs, discrete_inputs):
        ccblade = self._rotor(inputs, discrete_inputs)
        regulation = self._regulation(inputs, discrete_inputs)
        points, search = self._operating_points(inputs, discrete_inputs, ccblade, *regulation[:4])
        if "slope" not in points:
            search.find_slopes(points)
        found, i_rated = points["rated"] is not None, points["i_rated"]

        # ---- the same steps as in compute, with derivatives ----
        # Values are taken from there, because rounding decides on which side of a kink they are.  The rotor speed is often
        # exactly at the end of the table of the efficiency.
        x, n_pc = Inputs(inputs), self.n_pc
        tsr, P_rated = x["tsr_operational"], x["rated_power"]
        cone, deg = x["precone"], np.pi / 180.0
        U = self._grid() * (x["v_max"] - x["v_min"]) + x["v_min"]
        R = x["Rtip"] * cone.map(np.cos(cone.v * deg), -np.sin(cone.v * deg) * deg)
        limits = []
        if inputs["max_allowable_blade_tip_speed"][0] > 0.0:
            limits.append(x["max_allowable_blade_tip_speed"] / R)
        if inputs["omega_max"][0] > 0.0:
            limits.append(x["omega_max"] * (np.pi / 30.0))
        Omega_max = functools.reduce(minimum, limits) if limits else None
        U_limit = Dual(regulation[1], (Omega_max * R / tsr).d) if limits else U.constant(np.inf)

        def speed(U):
            Omega = U * tsr / R
            Omega = minimum(Omega, Omega_max) if limits else Omega
            Omega = maximum(Omega, x["omega_min"] * (np.pi / 30.0)) * (30.0 / np.pi)
            return Dual(regulation[2](U.v), Omega.d)

        if np.any(inputs["lss_rpm"]):
            lss_rpm, gen_eff = x["lss_rpm"], x["generator_efficiency"]
        else:
            low, high = maximum(U.constant(0.1), speed(U[0])), speed(U[-1])
            lss_rpm = low + np.linspace(0.0, 1.0, n_pc - 1) * (high - low)
            load, none = lss_rpm / lss_rpm[-1], np.zeros(n_pc - 1)
            with np.complex_step():
                _, eff = compute_P_and_eff(
                    load.v + 1e-30j, 1.0, none, discrete_inputs["drivetrainType"], np.zeros((n_pc - 1, 2))
                )
            gen_eff = load.map(eff.real, eff.imag / 1e-30)
        load = None
        if self._has_map(inputs):
            gen_eff, load = x["generator_efficiency_map"], x["map_load"]
        values = regulation[3]
        driveEta = Dual(values.efficiency, (x["gearbox_efficiency"] * gen_eff).d)
        driveEta = DrivetrainEfficiency(Dual(values.rpm, lss_rpm.d), driveEta, load, P_rated)

        rotor = DeflectedRotorDerivatives(ccblade, x, discrete_inputs) if self.deflected else RotorDerivatives(ccblade, x)
        curve = _PowerCurveDerivatives(rotor, driveEta, P_rated, x["control_pitch"], x["min_pitch_limit"], speed, U_limit)
        max_T = None
        if points["unshaved"] is not None:
            U_rated, pitch_rated = curve.rated(points["unshaved"], None)
            max_T = x["peak_thrust_shaving"] * curve.run(U_rated, speed(U_rated), pitch_rated)["T"]
        if found:
            U_rated, pitch_rated = curve.rated(points["rated"], max_T)
        else:
            U_rated = U[-1] + 1e-6
        Omega_rated = speed(U_rated if found else U[-1])

        Uhub = concatenate((U[:i_rated], U_rated, U[i_rated:]))
        Omega_rpm = concatenate((speed(U[:i_rated]), Omega_rated[np.zeros(n_pc - i_rated, dtype=int)]))
        pitch = curve.pitch(Uhub, Omega_rpm, points["pitch"], points["kind"], points["slope"], max_T)
        all_points = np.arange(n_pc)
        if found:
            pitch = choose(all_points == i_rated, pitch_rated, pitch)

        # ---- evaluate all points ----
        keys = ["T", "Q", "Mb", "P", "CP", "CT", "CQ", "CMb"]
        out = curve.rotor.evaluate(Uhub, Omega_rpm, pitch, keys, coefficients="turbine")
        T, Q, M, P_aero, Cp_aero, Ct_aero, Cq_aero, Cm_aero = [out[k] for k in keys]
        eff = driveEta(Omega_rpm, P_aero)
        P, Cp = P_aero * eff, Cp_aero * eff
        if not found:  # a repeated point
            i = np.minimum(all_points, n_pc - 2)
            T, Q, M, P_aero, P = (y[i] for y in (T, Q, M, P_aero, P))
            Cp, Cp_aero, Ct_aero, Cq_aero, Cm_aero = (y[i] for y in (Cp, Cp_aero, Ct_aero, Cq_aero, Cm_aero))
        if found and not self.regulation_reg_III:
            below = all_points <= i_rated
            wind = 0.5 * np.pi * x["rho"] * R * R * Uhub * Uhub * Uhub
            zero = U.constant(0.0)
            P, P_aero = choose(below, P, P_rated), choose(below, P_aero, P_aero[i_rated])
            Q = choose(below, Q, P_rated / (Omega_rpm * (np.pi / 30.0)))
            Cp, Cp_aero = choose(below, Cp, P_rated / wind), choose(below, Cp_aero, P_aero / wind)
            T, M, pitch, Ct_aero, Cq_aero, Cm_aero = (choose(below, y, zero) for y in (T, M, pitch, Ct_aero, Cq_aero, Cm_aero))

        results = dict(V=Uhub, Omega=Omega_rpm, pitch=pitch, T=T, Q=Q, M=M, P=P, Cp=Cp, P_aero=P_aero)
        results.update(Cp_aero=Cp_aero, Ct_aero=Ct_aero, Cq_aero=Cq_aero, Cm_aero=Cm_aero)
        if U_limit.v[0] < U.v[-1]:
            results["V_R25"] = U_limit
        results.update(rated_V=U_rated, rated_Omega=Omega_rated, rated_pitch=pitch[i_rated], rated_T=T[i_rated])
        results.update(rated_Q=Q[i_rated], rated_mech=P_aero[i_rated], rated_efficiency=eff[i_rated])

        # Flow along the blade: the mean induction is an integral of a * r over r
        n, r = self.n_span, inputs["r"]
        ar = curve.rotor.loads(Uhub, Omega_rpm, pitch, U.constant(0.0), ["a"])["a"] * x["r"][np.tile(np.arange(n), n_pc)]
        mean = 0.5 * (ar.v.reshape(n_pc, n)[:, 1:] + ar.v.reshape(n_pc, n)[:, :-1])
        width = 0.5 * (np.r_[np.diff(r), 0.0] + np.r_[0.0, np.diff(r)])
        weights = np.repeat(np.arange(n_pc), n) == np.arange(n_pc)[:, None]
        integral = ar.apply(weights * np.tile(width, n_pc))
        integral.d = integral.d + x["r"].apply(np.c_[np.zeros(n_pc), mean] - np.c_[mean, np.zeros(n_pc)]).d
        results["ax_induct_rotor"] = 2.0 * integral / (x["r"][-1] * x["r"][-1])

        i = np.argmin(np.round(np.abs(Omega_rpm.v / 30.0 * np.pi * regulation[4] / Uhub.v - tsr.v), 8))
        flow = curve.rotor.loads(Uhub[i], Omega_rpm[i], pitch[i], U.constant(0.0), ["a", "ap", "alpha", "cl", "cd"])
        results.update(ax_induct_regII=flow["a"], tang_induct_regII=flow["ap"], aoa_regII=flow["alpha"])
        results.update(cl_regII=flow["cl"], cd_regII=flow["cd"], L_D=flow["cl"] / flow["cd"])
        results.update(Cp_regII=Cp_aero[i], Ct_regII=Ct_aero[i])
        return results


class DrivetrainEfficiency:
    """Efficiency from the rotor to the grid as a function of the rotor speed [rpm] and the power of the rotor.

    It is given at some speeds, either for one power each or for several of them, which are relative to the rated power.  The
    power relative to that at rated conditions finds the efficiency in the table, so that nothing has to be solved.  Outside
    of the table the closest value holds.  All arguments are arrays, or `Dual` arrays for derivatives.
    """

    def __init__(self, rpm, efficiency, load, P_rated):
        self.rpm, self.efficiency, self.load, self.P_rated = rpm, efficiency, load, P_rated

    @property
    def real(self):
        return DrivetrainEfficiency(*(None if v is None else np.real(v) for v in vars(self).values()))

    @staticmethod
    def _locate(x, table):
        """Entry of the table below x and the position between that and the next one."""
        v, t = (y.v if isinstance(y, Dual) else np.real(y) for y in (x, table))
        k = np.clip(np.searchsorted(t, v, side="right") - 1, 0, len(t) - 2)
        width = table[k + 1] - table[k]
        width = width + 1.0 * (t[k + 1] == t[k])
        return k, (x - table[k]) / width * (1.0 * ((v >= t[0]) & (v <= t[-1]))) + 1.0 * (v > t[-1])

    def __call__(self, rpm, P):
        e, n = self.efficiency, 1 if self.load is None else len(self.load)
        rpm, P = (y if isinstance(y, Dual) else np.ravel(y) for y in (rpm, P))
        k, x = self._locate(rpm, self.rpm)
        at_speed = lambda j: e[k * n + j] + (e[(k + 1) * n + j] - e[k * n + j]) * x
        if self.load is None:
            return at_speed(0)
        j, y = self._locate(P * e[-1] / self.P_rated, self.load)
        # The losses change nearly linearly with the power, unlike the efficiency
        low, high = self.load[j] * (1.0 - y), self.load[j + 1] * y
        return (at_speed(j) * low + at_speed(j + 1) * high) / (low + high)

    def slopes(self, rpm, P):
        """Values and derivatives in speed and power, with the mean of both sides at the entries of the table."""
        h, H = 1e-6 * rpm, 1e-6 * self.P_rated
        d_rpm = (self(rpm + h, P) - self(rpm - h, P)) / (2 * h)
        return self(rpm, P), d_rpm, (self(rpm, P + H) - self(rpm, P - H)) / (2 * H)


class _PowerCurve:
    """Pitch angles and rated wind speed of a regulated rotor.

    The pitch angle at a wind speed is of one of these kinds:

    - "fixed": the pitch angle of region 2, where the rotor turns with the optimal tip speed ratio
    - "lowest": the smallest pitch angle allowed, where the power would be largest below it
    - "best": maximum power, where the rotor speed is at one of its limits below rated power
    - "thrust": the thrust is at its limit
    - "power": rated power
    - "held": close to maximum power, without derivatives, where the power jumps at its maximum
    - "none": no pitch angle, because region 3 is left out

    The equations are solved with Newton's method and the derivatives of CCBlade.
    """

    H = 1e-4  # step in the pitch angle (deg) for the second derivatives of the power, from exact first ones

    def __init__(self, rotor, efficiency, inputs):
        self.rotor, self.efficiency = rotor, efficiency
        self.deflects = isinstance(rotor, DeflectedRotor)
        self.P_rated, self.fine_pitch = inputs["rated_power"][0], inputs["control_pitch"][0]
        limit = inputs["min_pitch_limit"][0]
        self.lowest = limit if np.real(limit) < np.real(self.fine_pitch) else self.fine_pitch
        self.shaving = inputs["peak_thrust_shaving"][0]
        self.Omega_min = inputs["omega_min"][0]
        self.tsr, self.Rtip = inputs["tsr_operational"][0], inputs["Rtip"][0] * np.cos(np.deg2rad(inputs["precone"][0]))

    def run(self, U, rpm, pitch):
        """Electrical power relative to rated power, and thrust."""
        res = self.rotor.evaluate(U, rpm, pitch)
        res["P"] = res["P"] * self.efficiency(rpm, res["P"]) / self.P_rated
        return res

    # ---- search with real numbers ----
    def slopes(self, U, rpm, pitch):
        """As run, with the derivatives P_x, T_x in the pitch angle, and P_U, T_U in the wind speed along the control
        curve: the rotor speed changes with the wind speed unless it is at a limit."""
        res = self.rotor.evaluate(U, rpm, pitch, derivatives=True)
        eff, eff_rpm, eff_P = self.efficiency.slopes(rpm, res["P"])
        change = (eff + res["P"] * eff_P) / self.P_rated  # of the electrical power with the power of the rotor
        d_rpm = np.where(self._optimal(U, rpm), rpm / U, 0.0)
        res["P_x"], res["T_x"] = res.d["P", "pitch"] * change, res.d["T", "pitch"]
        res["P_U"] = (res.d["P", "U"] + res.d["P", "Omega"] * d_rpm) * change + res["P"] * eff_rpm / self.P_rated * d_rpm
        res["T_U"] = res.d["T", "U"] + res.d["T", "Omega"] * d_rpm
        res["P"] = res["P"] * eff / self.P_rated
        return res

    def _optimal(self, U, rpm):
        """Whether the rotor turns with the optimal tip speed ratio."""
        return np.abs(rpm - U * self.tsr / self.Rtip * 30.0 / np.pi) < 1e-9 * rpm

    def _best(self, U, rpm, near=None):
        """Pitch angles of maximum power and their kinds.  With near, look for a maximum close to that pitch angle first."""
        n = len(U)

        def slope(x, i):
            res = self.slopes(np.tile(U[i], 2), np.tile(rpm[i], 2), np.r_[x, x + self.H])
            now, ahead = res.P_x.reshape(2, -1)
            return now, (ahead - now) / self.H

        if near is not None:
            x, ok = bracketed_newton(slope, np.full(n, near), max(near - 1.0, self.lowest), near + 1.0, falling=True)
            if np.all(ok):
                return x, np.full(n, "best", dtype=object)
        power = lambda x: self.run(np.repeat(U, x.shape[1]), np.repeat(rpm, x.shape[1]), x.ravel()).P.reshape(x.shape)
        # Look at the whole range first, and then closer around the largest value: the power can have several maxima, also
        # next to each other with wavy airfoil curves
        grid, P, top = np.zeros(0), np.zeros((n, 0)), np.zeros(n, dtype=int)
        while len(grid) == 0 or (np.any(top == len(grid) - 1) and len(grid) < 120):
            more = self.lowest + 0.5 * (len(grid) + np.arange(20))
            grid, P = np.r_[grid, more], np.c_[P, power(np.tile(more, (n, 1)))]
            top = np.argmax(P, axis=1)
        low, high = grid[np.maximum(top - 1, 0)], grid[np.minimum(top + 1, len(grid) - 1)]
        fine = low[:, None] + (high - low)[:, None] * np.linspace(0.0, 1.0, 11)
        P = power(fine)
        i, top = np.arange(n), np.argmax(P, axis=1)
        start = fine[i, top]
        x, ok = bracketed_newton(slope, start, fine[i, np.maximum(top - 1, 0)], fine[i, np.minimum(top + 1, 10)], falling=True)
        minimum = ~ok & (np.minimum(x, start) <= self.lowest + 1e-6)  # the power falls from the smallest pitch angle on
        for k in np.flatnonzero(~ok & ~minimum):
            # The power jumps at its maximum, because the equations of CCBlade have several solutions.  The jumps are small,
            # and a smooth maximum next to it is a better choice for derivatives.
            peaks = [m for m in range(1, 10) if P[k, m] >= max(P[k, m - 1], P[k, m + 1]) and m != top[k]]
            for m in sorted(peaks, key=lambda m: -P[k, m]):
                root, found = bracketed_newton(lambda x, _: slope(x, [k]), fine[k, m], fine[k, m - 1], fine[k, m + 1], falling=True)
                if found[0]:
                    x[k], ok[k] = root[0], True
                    break
        x = np.where(minimum, self.lowest, np.where(ok, x, start))
        lowest = "lowest" if self.lowest < self.fine_pitch else "fixed"
        return x, np.where(minimum, lowest, np.where(ok, "best", "held")).astype(object)

    def _excess_power(self, U, rpm):
        """Function of the pitch angle for bracketed_newton: power above rated power."""

        def f(x, i):
            res = self.slopes(U[i], rpm[i], x)
            return res.P - 1.0, res.P_x

        return f

    def _limit_thrust(self, U, rpm, x, max_T):
        """Larger pitch angles with the thrust max_T."""

        def excess(x, i):
            res = self.slopes(U[i], rpm[i], x)
            return res.T / max_T - 1.0, res.T_x / max_T

        x, ok = bracketed_newton(excess, x, x, x + 30.0, falling=True)
        if not np.all(ok):
            raise ValueError("No pitch angle keeps the thrust below the limit from peak_thrust_shaving")
        return x

    def _below_rated(self, U, max_T, fix, near=None):
        """Pitch angles and their kinds with the rotor speed of regions 1.5 to 2.5.  With fix = "all", the pitch angle of region 2."""
        rpm = self.speed(U)
        x, kind = np.full(len(U), float(self.fine_pitch)), np.full(len(U), "fixed", dtype=object)
        i = [] if fix == "all" else np.flatnonzero(~(self._optimal(U, rpm) | (fix & (rpm <= self.Omega_min))))
        if len(i) > 0:
            x[i], kind[i] = self._best(U[i], rpm[i], near)
        if max_T is not None:
            i = np.flatnonzero(self.run(U, rpm, x).T > max_T)
            if len(i) > 0:
                x[i], kind[i] = self._limit_thrust(U[i], rpm[i], x[i], max_T), "thrust"
        return x, kind

    def _rated(self, low, high, max_T, fix):
        """Rated conditions between two wind speeds."""

        def at(u, near=None):
            x, kind = self._below_rated(np.array([u]), max_T, fix, near)
            res = self.slopes(np.array([u]), self.speed(np.array([u])), x)
            slope = res.P_U[0]
            if kind[0] == "thrust":  # the pitch angle follows the thrust; for maximum power it makes no difference
                slope -= res.P_x[0] * res.T_U[0] / res.T_x[0]
            return x[0], kind[0], res.P[0] - 1.0, slope

        if low < self.U_limit <= high:
            # The pitch angle changes from the one of region 2 to the best one where the rotor reaches its maximum speed
            before, after = at(self.U_limit * (1 - 1e-7)), at(self.U_limit * (1 + 1e-7))
            if before[2] < 0.0 <= after[2] and before[0] != after[0]:
                # The power jumps there, and rated power is in between
                f = self._excess_power(np.array([self.U_limit]), np.array([self.speed(self.U_limit)]))
                ends = np.sort([before[0], after[0]])
                x, ok = bracketed_newton(f, np.mean(ends), *ends, falling=before[0] > after[0])
                if ok[0]:
                    return dict(U=self.U_limit, pitch=x[0], kind="power", jump="limit")
            if before[2] >= 0.0:
                high = self.U_limit * (1 - 1e-7)
            else:
                low = self.U_limit * (1 + 1e-7)
        near = [None]  # stay with the same maximum of the power, if there are several

        def power(u, _):
            x, kind, P, slope = at(u[0], near[0])
            near[0] = x if kind == "best" else None
            return np.array([P]), np.array([slope])

        u, ok = bracketed_newton(power, 0.5 * (low + high), low, high, falling=False)
        if not ok[0]:
            raise ValueError("The rated wind speed was not found between {} and {} m/s".format(low, high))
        x, kind = self._below_rated(u, max_T, fix, near[0])
        if np.abs(self.run(u, self.speed(u), x).P[0] - 1.0) < 1e-6:
            return dict(U=u[0], pitch=x[0], kind=kind[0], jump=None)
        # The pitch angle for the largest thrust, or for the largest power, jumps to another one at this wind speed, and
        # the power jumps over rated power.  Keep rated power with a larger pitch angle.
        for step in (1e-7, 1e-5, 1e-3):
            v = u * (1 + step)
            x, _ = self._below_rated(v, max_T, fix)
            x, ok = bracketed_newton(self._excess_power(v, self.speed(v)), x, x, x + 45.0, falling=True)
            if ok[0]:
                return dict(U=v[0], pitch=x[0], kind="power", jump="pitch")
        raise ValueError("The rotor has no pitch angle for rated power at {} m/s".format(u[0]))

    def _regions_1_and_2(self, U, max_T, fix):
        """Points below rated power, and rated conditions or None."""
        # Power at the pitch angle of region 2 shows how many points are needed
        n = 0
        while n < len(U):
            # Blades that bend may break down at wind speeds far beyond, so that these are left out
            part = U[n : n + 1] if self.deflects else U
            above = np.flatnonzero(self.run(part, self.speed(part), np.full(len(part), float(self.fine_pitch))).P >= 1.0)
            n += above[0] + 1 if len(above) else len(part)
            if len(above) > 0:
                break
        x, kind = self._below_rated(U[:n], max_T, fix)
        while True:
            P = self.run(U[:n], self.speed(U[:n]), x).P
            above = np.flatnonzero(P >= 1.0)
            if len(above) > 0:
                i = above[0]
                if i == 0:
                    raise ValueError("The rotor reaches rated power at the lowest wind speed")
                return x[:i], kind[:i], self._rated(U[i - 1], U[i], max_T, fix)
            if n == len(U):
                return x, kind, None
            more = self._below_rated(U[n : n + 1], max_T, fix)  # the limit on thrust moves rated power to higher wind speeds
            x, kind, n = np.r_[x, more[0]], np.r_[kind, more[1]], n + 1

    def _region_3(self, U, rated, rpm, max_T):
        """Pitch angles for rated power, from one wind speed to the next."""
        points, x, u, change, rpm = [], rated["pitch"], rated["U"], 0.0, np.array([rpm])
        for Ui in U:
            one = np.array([Ui])
            guess = x + change * (Ui - u)
            root, ok = bracketed_newton(self._excess_power(one, rpm), guess, max(self.lowest, x - 5.0), max(x, guess) + 45.0, falling=True)
            kind = "power"
            if not ok[0]:  # not enough wind for rated power at this rotor speed
                root, (kind,) = self._best(one, rpm)
            if max_T is not None and self.run(one, rpm, root).T[0] > max_T:
                root, kind = self._limit_thrust(one, rpm, root, max_T), "thrust"
            points.append((root[0], kind))
            change = max((root[0] - x) / (Ui - u), 0.0) if Ui > u else 0.0
            x, u = root[0], Ui
        return points

    def find(self, U, fix, region3):
        x, kind, rated = self._regions_1_and_2(U, None, fix)
        unshaved, max_T = None, None
        if rated is not None and self.shaving < 1.0:
            # As in ROSCO, the limit is a fraction of the thrust at rated power with the pitch angle of region 2.  The best pitch
            # angle would give a jump: it starts where the rotor reaches its largest speed, and with a little more power it
            # can have much less thrust.  Without rated power at the pitch angle of region 2 there is no other choice.
            unshaved = self._regions_1_and_2(U, None, "all")[2] or rated
            max_T = self.shaving * self.run(unshaved["U"], self.speed(unshaved["U"]), unshaved["pitch"]).T
            x, kind, rated = self._regions_1_and_2(U, max_T, fix)
            if rated is None:  # the thrust limit keeps the rotor below rated power
                raise ValueError("The rotor does not reach rated power with the limit on thrust from peak_thrust_shaving")
        points, i_rated = list(zip(x, kind)), len(x)
        if rated is None:
            points.append(points[-1])
        else:
            points.append((rated["pitch"], rated["kind"]))
            if region3:
                points += self._region_3(U[i_rated:], rated, self.speed(rated["U"]), max_T)
            else:
                points += [(0.0, "none")] * (len(U) - i_rated)
        pitch, kind = np.array([p[0] for p in points]), np.array([p[1] for p in points])
        rpm = self.speed(U if rated is None else np.minimum(U, rated["U"]))
        V = np.r_[U[:i_rated], U[-1] if rated is None else rated["U"], U[i_rated:]]
        rpm = np.r_[rpm[:i_rated], self.speed(V[i_rated]) * np.ones(len(V) - i_rated)]
        return dict(unshaved=unshaved, rated=rated, i_rated=i_rated, pitch=pitch, kind=kind, U=V, rpm=rpm, max_T=max_T)

    # ---- derivatives of the solutions ----
    def _pitch_slope(self, U, rpm, x, kind, max_T):
        """Derivatives in the pitch angle of the equations that define it."""
        slope = np.full(len(x), np.inf)
        i = np.flatnonzero(kind == "best")
        if len(i) > 0:
            res = self.slopes(np.tile(U[i], 2), np.tile(rpm[i], 2), np.r_[x[i] - self.H, x[i] + self.H])
            slope[i] = np.diff(res.P_x.reshape(2, -1), axis=0)[0] / (2 * self.H)
        i = np.flatnonzero((kind == "power") | (kind == "thrust"))
        if len(i) > 0:
            res = self.slopes(U[i], rpm[i], x[i])
            slope[i] = res.P_x if max_T is None else np.where(kind[i] == "power", res.P_x, res.T_x / max_T)
        return np.where(slope == 0.0, np.inf, slope)

    def find_slopes(self, points):
        """Add the slopes that the derivatives need.  They are the same for all directions."""
        points["slope"] = self._pitch_slope(points["U"], points["rpm"], points["pitch"], points["kind"], points["max_T"])
        for name, max_T in (("unshaved", None), ("rated", points["max_T"])):
            p = points[name]
            if p is None:
                continue
            U, rpm, x = (np.array([v]) for v in (p["U"], self.speed(p["U"]), p["pitch"]))
            p["slope"] = self._pitch_slope(U, rpm, x, np.array([p["kind"]]), max_T)
            res = self.slopes(U, rpm, x)
            p["slope_U"] = res.P_U[0]
            if p["kind"] == "thrust":
                p["slope_U"] -= res.P_x[0] * res.T_U[0] / res.T_x[0]

    def differentiate_pitch(self, U, rpm, pitch, kind, slope, max_T):
        """Pitch angles with the imaginary parts that keep their equations at zero."""
        out = pitch + 0.0 * self.fine_pitch
        out[kind == "fixed"] = self.fine_pitch
        out[kind == "lowest"] = self.lowest
        best, other = np.flatnonzero(kind == "best"), np.flatnonzero((kind == "power") | (kind == "thrust"))
        i, n = np.r_[best, best, other], len(best)
        if len(i) == 0:
            return out
        res = self.run(U[i], rpm[i], np.r_[pitch[best] - self.H, pitch[best] + self.H, pitch[other]])
        P, T = np.imag(res.P), res.T[2 * n :]
        out[best] -= 1j * (P[n : 2 * n] - P[:n]) / (2 * self.H) / slope[best]
        thrust = 0.0 if max_T is None else np.imag(T / max_T)
        out[other] -= 1j * np.where(kind[other] == "power", P[2 * n :], thrust) / slope[other]
        return out

    def differentiate_rated(self, rated, max_T):
        """Rated wind speed and its pitch angle, with the imaginary parts from their equations."""
        x, kind = np.array([rated["pitch"]]), np.array([rated["kind"]])
        at = lambda u: self.differentiate_pitch(np.array([u]), np.array([self.speed(u)]), x, kind, rated["slope"], max_T)[0]
        if rated["jump"] == "limit":
            return self.U_limit, at(self.U_limit)
        if rated["jump"] == "pitch":  # the wind speed of the jump is taken as constant
            return rated["U"], at(rated["U"])
        U = rated["U"] + 0.0 * self.fine_pitch
        U = U - 1j * np.imag(self.run(U, self.speed(U), at(U)).P) / rated["slope_U"]
        return U, at(U)


class _PowerCurveDerivatives:
    """Derivatives of the solutions of _PowerCurve for all inputs, from the implicit function theorem.

    The same steps as _PowerCurve.differentiate_pitch and differentiate_rated, which do it for one direction.
    """

    def __init__(self, rotor, efficiency, P_rated, fine_pitch, lowest, speed, U_limit):
        self.rotor, self.efficiency, self.P_rated = rotor, efficiency, P_rated
        self.fine_pitch, self.lowest, self.speed, self.U_limit = fine_pitch, lowest, speed, U_limit

    def run(self, U, rpm, pitch):
        """Electrical power relative to rated power, and thrust."""
        res = self.rotor.evaluate(U, rpm, pitch, ["P", "T"])
        res["P"] = res["P"] * self.efficiency(rpm, res["P"]) / self.P_rated
        return res

    def pitch(self, U, rpm, pitch, kind, slope, max_T):
        """Pitch angles whose derivatives keep their equations at zero."""
        pitch, slope = np.real(pitch), np.real(slope)  # complex arrays, if they were found during a complex step
        H = _PowerCurve.H
        out = choose(kind == "fixed", self.fine_pitch, choose(kind == "lowest", self.lowest, U.constant(pitch)))
        best, other = np.flatnonzero(kind == "best"), np.flatnonzero((kind == "power") | (kind == "thrust"))
        i, n = np.r_[best, best, other], len(best)
        if len(i) == 0:
            return out
        res = self.run(U[i], rpm[i], U.constant(np.r_[pitch[best] - H, pitch[best] + H, pitch[other]]))
        change = (res["P"][n : 2 * n] - res["P"][:n]) * (1 / (2 * H))
        if len(other) > 0:
            P, T = res["P"][2 * n :], res["T"][2 * n :]
            change = concatenate((change, P if max_T is None else choose(kind[other] == "power", P, T / max_T)))
        at = np.r_[best, other]
        change = change * (-1 / slope[at])
        row = np.zeros(len(pitch), dtype=int)
        row[at] = np.arange(len(at))
        solved = Dual(pitch, change.d[row])
        return choose(np.isin(np.arange(len(pitch)), at), solved, out)

    def rated(self, rated, max_T):
        """Rated wind speed and its pitch angle."""
        x, kind = np.array([rated["pitch"]]), np.array([rated["kind"]])
        at = lambda u: self.pitch(u, self.speed(u), x, kind, rated["slope"], max_T)
        U = self.fine_pitch.constant(np.real(rated["U"]))
        if rated["jump"] == "limit":
            U = self.U_limit
        elif rated["jump"] is None:
            U = Dual(U.v, (self.run(U, self.speed(U), at(U))["P"] * (-1 / np.real(rated["slope_U"]))).d)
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

    def setup_partials(self):
        t = np.linspace(0.0, 1.0, self.n_pc_spline)[:, None]
        self.declare_partials("V_spline", "v_min", val=1.0 - t)
        self.declare_partials("V_spline", "v_max", val=t)
        self.declare_partials("P_spline", ["v_min", "v_max", "V", "P"])
        self.declare_partials("Omega_spline", ["v_min", "v_max", "V", "Omega"])

    def compute_partials(self, inputs, partials):
        t = np.linspace(0.0, 1.0, self.n_pc_spline)
        V_spline = np.linspace(inputs["v_min"][0], inputs["v_max"][0], self.n_pc_spline)
        _, dx, dy, dq = pchip_jacobian(inputs["V"], np.c_[inputs["P"], inputs["Omega"]], V_spline)
        for i, k in enumerate(("P", "Omega")):
            partials[k + "_spline", "V"] = dx[:, i]
            partials[k + "_spline", k] = dy[:, i]
            partials[k + "_spline", "v_min"] = dq[:, i] * (1.0 - t)
            partials[k + "_spline", "v_max"] = dq[:, i] * t


# Class to define a constraint so that the blade cannot operate in stall conditions
class NoStallConstraint(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")
        self._stall_angles = {}
        self._stall_slopes = {}

    def stall_angle(self, *polar):
        """Stall angle of a polar.  Values are kept, because most polars do not change with most design variables."""
        if any(np.any(np.imag(x)) for x in polar):
            return eval_unsteady(*polar)["alpha1"]
        polar = [np.real(x) for x in polar]
        key = b"".join(x.tobytes() for x in polar)
        if key not in self._stall_angles:
            self._stall_angles[key] = eval_unsteady(*polar)["alpha1"]
        return self._stall_angles[key]

    def stall_slope(self, alpha, cl, cd, cm):
        """Derivatives of the stall angle in alpha, cl and cd, kept in the same way."""
        key = b"".join(x.tobytes() for x in (alpha, cl, cd, cm))
        if key not in self._stall_slopes:
            self._stall_slopes[key] = stall_angle_derivatives(alpha, cl, cd, self.stall_angle(alpha, cl, cd, cm))
        return self._stall_slopes[key]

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

    def setup_partials(self):
        i, outputs = np.arange(self.n_span), ["no_stall_constraint", "stall_angle_along_span"]
        self.declare_partials("no_stall_constraint", "aoa_along_span", rows=i, cols=i)
        self.declare_partials("no_stall_constraint", "stall_margin")
        self.declare_partials(outputs, "airfoils_aoa")
        # the stall angle of a station comes from its own table at the first Reynolds number
        cols = np.arange(self.n_span * self.n_aoa) * self.n_Re
        self.declare_partials(outputs, ["airfoils_cl", "airfoils_cd"], rows=np.repeat(i, self.n_aoa), cols=cols)

    def compute_partials(self, inputs, partials):
        if len(self._stall_slopes) > 20 * self.n_span:
            self._stall_slopes.clear()
        polars = [
            (inputs["airfoils_aoa"], *(inputs["airfoils_" + c][i, :, 0] for c in ("cl", "cd", "cm"))) for i in range(self.n_span)
        ]
        stall = np.array([self.stall_angle(*polar) for polar in polars])
        slopes = np.array([self.stall_slope(*polar) for polar in polars])  # stations, (alpha, cl, cd), angles of attack
        stall[stall == 0] = 1e-6
        i_min = np.argmin(np.abs(inputs["min_s"] - inputs["s"]))
        active = (np.arange(self.n_span) >= i_min) & (stall > 1.0e-6)
        partials["no_stall_constraint", "aoa_along_span"] = active / stall
        partials["no_stall_constraint", "stall_margin"] = active / stall
        change = -(inputs["aoa_along_span"] + inputs["stall_margin"]) * active / stall**2
        for of, factor in (("stall_angle_along_span", np.ones(self.n_span)), ("no_stall_constraint", change)):
            partials[of, "airfoils_aoa"] = factor[:, None] * slopes[:, 0]
            partials[of, "airfoils_cl"] = (factor[:, None] * slopes[:, 1]).ravel()
            partials[of, "airfoils_cd"] = (factor[:, None] * slopes[:, 2]).ravel()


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

    def setup_partials(self):
        self.declare_partials("AEP", ["CDF_V", "P", "lossFactor"])

    def compute_partials(self, inputs, partials):
        P, step = inputs["P"], np.diff(inputs["CDF_V"])
        hours = 365.0 * 24.0 / 1e3
        factor = inputs["lossFactor"][0] * hours
        mean = 0.5 * (P[1:] + P[:-1])
        partials["AEP", "P"] = factor * 0.5 * (np.r_[step, 0.0] + np.r_[0.0, step])
        partials["AEP", "CDF_V"] = factor * (np.r_[0.0, mean] - np.r_[mean, 0.0])
        partials["AEP", "lossFactor"] = hours * np.sum(mean * step)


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


def stall_angle_derivatives(alpha, cl, cd, stall):
    """Derivatives of the angle alpha1 of eval_unsteady, given as stall, in alpha (deg), cl and cd: an array with three rows.

    Follows Polar.unsteadyParams.  With the slope of the normal force coefficient, fitted around the angle without normal
    force, the stall angle is where the coefficient crosses a line with a part of that slope.
    """
    n, deg = len(alpha), np.pi / 180.0
    if stall == 0 or np.all(np.isclose(cl, cl[0], atol=1e-9)):  # cylinders
        return np.zeros((3, n))
    x = Inputs(dict(alpha=alpha, cl=cl, cd=cd))
    table = x["alpha"]
    fine = table
    if n < 720:
        fine = concatenate((table, table[0] + (table[-1] - table[0]) * np.linspace(0.0, 1.0, 720)))
        fine = fine[np.unique(fine.v, return_index=True)[1]]

    def normal_force(a):
        c = a.map(np.cos(a.v * deg), -np.sin(a.v * deg) * deg)
        s = a.map(np.sin(a.v * deg), np.cos(a.v * deg) * deg)
        return interp(a, table, x["cl"]) * c + interp(a, table, x["cd"]) * s

    def crossing(a, y):
        """Zero of the line through two points."""
        return a[0] - y[0] * (a[1] - a[0]) / (y[1] - y[0])

    segment = lambda a: fine[np.clip(np.searchsorted(fine.v, a, side="right") - 1, 0, len(fine) - 2) + np.arange(2)]
    c, s = np.cos(fine.v * deg), np.sin(fine.v * deg)
    cn = np.interp(fine.v, alpha, cl) * c + np.interp(fine.v, alpha, cd) * s
    zero = _find_alpha0(fine.v, cn, [-20, 20], direction="up", value_if_constant=0.0)
    near = segment(zero)
    force = normal_force(near)
    zero = crossing(near, force) if force.v[0] * force.v[1] <= 0 and force.v[0] != force.v[1] else fine.constant(zero)

    # least squares fit through the angle without normal force
    count = max(721, len(fine))
    grid = np.linspace(fine.v[0], fine.v[-1], count)
    t = np.linspace(0.0, 1.0, count)[(grid >= zero.v[0] - 5) & (grid <= zero.v[0] + 10)]
    a = fine[0] + t * (fine[-1] - fine[0])
    used = fine[max(np.searchsorted(fine.v, a.v[0]) - 2, 0) : np.searchsorted(fine.v, a.v[-1]) + 2]
    y, ones = interp(a, used, normal_force(used)), np.ones((1, len(t)))
    slope = ((a - zero) * y).apply(ones) / ((a - zero) * (a - zero)).apply(ones)

    def gap(a):
        return slope * ((1 + np.sqrt(0.7)) / 2) ** 2 * (a - zero) - normal_force(a)

    # alpha1 is the size of a crossing, which can be negative for unusual polars
    residual = [np.abs(np.interp(q, segment(q).v, gap(segment(q)).v)) for q in (stall, -stall)]
    side = -1.0 if residual[0] > 1e-9 and residual[1] < residual[0] else 1.0
    near = segment(side * stall)
    return side * crossing(near, gap(near)).d.toarray().reshape(3, n)
