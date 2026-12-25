import copy
import logging

import wisdem.commonse.cnumpy as np
import openmdao.api as om
from scipy import sparse
from moorpy.helpers import getLineProps, loadLineProps
from wisdem.commonse.cnumpy import PchipInterpolator

from wisdem.ccblade.Polar import Polar, _alpha_window_in_bounds, _find_alpha0, _find_linear_region
from wisdem.commonse.utilities import arc_length
from wisdem.rotorse.parametrize_rotor import ComputeReynolds, ParametrizeBladeAero, ParametrizeBladeStruct
from wisdem.rotorse.geometry_tools.geometry import remap2grid, trailing_edge_smoothing
from wisdem.commonse.component import STEP, ExplicitComponent, MatrixFreeComponent

logger = logging.getLogger("wisdem/weis")


def pchip_partials(x, y, q):
    """Values of PchipInterpolator(x, y)(q) and their derivatives.

    Parameters
    ----------
    x : numpy array[n]
        coordinates of the data points
    y : numpy array[n, ...]
        data, for several functions at once along further axes
    q : numpy array[m]
        points of evaluation

    Returns
    -------
    f : numpy array[m, ...]
        values
    f_q : numpy array[m, ...]
        derivatives by the point itself
    f_x, f_y : numpy arrays[m, n, ...]
        derivatives by the coordinates and by the data of the same function
    """
    n = len(x)
    along = lambda v: v.reshape(v.shape + (1,) * (y.ndim - 1))

    # The slope at a point depends on three neighbouring points, so that every third point can be perturbed at once
    slope_x, slope_y = np.zeros((n,) + y.shape), np.zeros((n,) + y.shape)
    first = np.clip(np.arange(n) - 1, 0, max(n - 3, 0))
    for c in range(min(n, 3)):
        step = 1j * STEP * (np.arange(n) % 3 == c)
        point = first + (c - first) % 3
        by_y = PchipInterpolator(x, y + along(step)).slope
        slope_y[np.arange(n), point] = by_y.imag / STEP
        slope_x[np.arange(n), point] = PchipInterpolator(x + step, y).slope.imag / STEP
    slope = by_y.real

    k = np.clip(np.searchsorted(x, q, side="right") - 1, 0, n - 2)
    h, s = along(x[k + 1] - x[k]), along(q - x[k])
    t, dy = s / h, y[k + 1] - y[k]
    a, b = slope[k], slope[k + 1]
    right, d_right = t**2 * (3 - 2 * t), 6 * t * (1 - t)  # weight of the data on the right
    w_a, w_b = s * (1 - t) ** 2, s * t * (t - 1)
    f = y[k] + right * dy + w_a * a + w_b * b
    f_q = d_right * dy / h + (1 - t) * (1 - 3 * t) * a + t * (3 * t - 2) * b
    f_h = -t / h * (d_right * dy - 2 * s * (1 - t) * a + s * (2 * t - 1) * b)

    w_a, w_b = w_a[:, np.newaxis], w_b[:, np.newaxis]
    f_x = w_a * slope_x[k] + w_b * slope_x[k + 1]
    f_y = w_a * slope_y[k] + w_b * slope_y[k + 1]
    i = np.arange(len(q))
    f_x[i, k] -= f_q + f_h
    f_x[i, k + 1] += f_h
    f_y[i, k] += 1 - right
    f_y[i, k + 1] += right
    return f, f_q, f_x, f_y


def arc_directions(points):
    """Unit vectors along the segments of curves with shape [..., n_points, n_dimensions]; zero for segments without length."""
    d = np.diff(points, axis=-2)
    length = np.sqrt(np.sum(d**2, axis=-1, keepdims=True))
    return d / np.where(length > 0.0, length, 1.0)


def arc_partials(directions, i):
    """Derivatives of the arc length up to point i of a curve by its points, from arc_directions."""
    d = np.zeros((len(directions) + 1, directions.shape[1]))
    d[1 : i + 1] = directions[:i]
    d[:i] -= directions[:i]
    return d


def trapezoid_partials(y, x):
    """Derivatives of the integral with the trapezoidal rule by y and x."""
    dx, dy = np.diff(x), y[1:] + y[:-1]
    return 0.5 * (np.r_[dx, 0.0] + np.r_[0.0, dx]), 0.5 * (np.r_[0.0, dy] - np.r_[dy, 0.0])


class SparseComponent(MatrixFreeComponent):
    """Component with analytic derivatives in sparse matrices whose pattern changes with the design.

    The rows and cols of declare_partials are fixed, and would have to include all entries that can ever be nonzero, which
    are tens of millions for tables of airfoils.  The method jacobian returns the matrices at a design, as a dictionary with
    the keys (of, wrt), and OpenMDAO gets their products with vectors, in the forward and in the reverse mode.
    """

    def jacobian(self, inputs, discrete_inputs):
        raise NotImplementedError("Please define a `jacobian` method.")

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode, discrete_inputs=None):
        point = self._point(inputs)
        if getattr(self, "_kept", None) is None or self._kept[0] != point:
            self._kept = point, self.jacobian(inputs, discrete_inputs)
        for (of, wrt), J in self._kept[1].items():
            if of in d_outputs and wrt in d_inputs:
                if mode == "fwd":
                    d_outputs[of] += (J @ d_inputs[wrt].ravel()).reshape(d_outputs[of].shape)
                else:
                    d_inputs[wrt] += (J.T @ d_outputs[of].ravel()).reshape(d_inputs[wrt].shape)



class WindTurbineOntologyOpenMDAO(om.Group):
    # Openmdao group with all wind turbine data

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        # Material dictionary inputs
        self.add_subsystem(
            "materials",
            Materials(mat_init_options=modeling_options["materials"], composites=modeling_options["flags"]["blade"]),
        )

        # Environment inputs
        if modeling_options["flags"]["environment"]:
            env_ivc = self.add_subsystem("env", om.IndepVarComp())
            env_ivc.add_output("rho_air", val=1.225, units="kg/m**3", desc="Density of air")
            env_ivc.add_output("mu_air", val=1.81e-5, units="kg/(m*s)", desc="Dynamic viscosity of air")
            env_ivc.add_output("shear_exp", val=0.2, desc="Shear exponent of the wind.")
            env_ivc.add_output("speed_sound_air", val=340.0, units="m/s", desc="Speed of sound in air.")
            env_ivc.add_output(
                "weibull_k", val=2.0, desc="Shape parameter of the Weibull probability density function of the wind."
            )
            env_ivc.add_output("rho_water", val=1025.0, units="kg/m**3", desc="Density of ocean water")
            env_ivc.add_output("mu_water", val=1.3351e-3, units="kg/(m*s)", desc="Dynamic viscosity of ocean water")
            env_ivc.add_output(
                "water_depth", val=0.0, units="m", desc="Water depth for analysis.  Values > 0 mean offshore"
            )
            env_ivc.add_output("Hsig_wave", val=0.0, units="m", desc="Significant wave height")
            env_ivc.add_output("Tsig_wave", val=0.0, units="s", desc="Significant wave period")
            env_ivc.add_output("G_soil", val=140e6, units="N/m**2", desc="Shear stress of soil")
            env_ivc.add_output("nu_soil", val=0.4, desc="Poisson ratio of soil")

        # Airfoil dictionary inputs
        if modeling_options["flags"]["airfoils"]:
            airfoils = om.IndepVarComp()
            rotorse_options = modeling_options["WISDEM"]["RotorSE"]
            n_af_master = rotorse_options["n_af_master"]  # Number of airfoils
            n_aoa = rotorse_options["n_aoa"]  # Number of angle of attacks
            n_Re = rotorse_options["n_Re"]  # Number of Reynolds, so far hard set at 1
            n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry
            airfoils.add_output(
                "ac",
                val=np.zeros(n_af_master),
                desc="1D array of the aerodynamic centers of each airfoil used along span.",
            )
            airfoils.add_output(
                "rthick_master",
                val=np.zeros(n_af_master),
                desc="1D array of the relative thicknesses of each airfoil used along span.",
            )
            airfoils.add_output(
                "aoa",
                val=np.zeros(n_aoa),
                units="deg",
                desc="1D array of the angles of attack used to define the polars of the airfoils. All airfoils defined in openmdao share this grid.",
            )
            airfoils.add_output(
                "Re",
                val=np.zeros(n_Re),
                desc="1D array of the Reynolds numbers used to define the polars of the airfoils. All airfoils defined in openmdao share this grid.",
            )
            airfoils.add_output(
                "cl",
                val=np.zeros((n_af_master, n_aoa, n_Re)),
                desc="4D array with the lift coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number, dimension 3 is along the number of tabs, which may describe multiple sets at the same station, for example in presence of a flap.",
            )
            airfoils.add_output(
                "cd",
                val=np.zeros((n_af_master, n_aoa, n_Re)),
                desc="4D array with the drag coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number, dimension 3 is along the number of tabs, which may describe multiple sets at the same station, for example in presence of a flap.",
            )
            airfoils.add_output(
                "cm",
                val=np.zeros((n_af_master, n_aoa, n_Re)),
                desc="4D array with the moment coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number, dimension 3 is along the number of tabs, which may describe multiple sets at the same station, for example in presence of a flap.",
            )
            # Airfoil coordinates
            airfoils.add_output(
                "coord_xy",
                val=np.zeros((n_af_master, n_xy, 2)),
                desc="3D array of the x and y airfoil coordinates of the n_af_master airfoils used along blade span.",
            )
            self.add_subsystem("airfoils", airfoils)

        # Wind turbine configuration inputs
        conf_ivc = self.add_subsystem("configuration", om.IndepVarComp())
        conf_ivc.add_discrete_output(
            "ws_class",
            val="",
            desc="IEC wind turbine class. I - offshore, II coastal, III - land-based, IV - low wind speed site.",
        )
        conf_ivc.add_discrete_output(
            "turb_class",
            val="",
            desc="IEC wind turbine category. A - high turbulence intensity (land-based), B - mid turbulence, C - low turbulence (offshore).",
        )
        conf_ivc.add_discrete_output(
            "gearbox_type", val="geared", desc="Gearbox configuration (geared, direct-drive, etc.)."
        )
        conf_ivc.add_discrete_output(
            "rotor_orientation", val="upwind", desc="Rotor orientation, either upwind or downwind."
        )
        conf_ivc.add_discrete_output(
            "upwind", val=True, desc="Convenient boolean for upwind (True) or downwind (False)."
        )
        conf_ivc.add_discrete_output("n_blades", val=3, desc="Number of blades of the rotor.")
        conf_ivc.add_output("rated_power", val=0.0, units="W", desc="Electrical rated power of the generator.")
        conf_ivc.add_output("lifetime", val=25.0, units="yr", desc="Turbine design lifetime.")

        conf_ivc.add_output(
            "rotor_diameter_user",
            val=0.0,
            units="m",
            desc="Diameter of the wind turbine rotor specified by the user, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )
        conf_ivc.add_output(
            "hub_height_user",
            val=0.0,
            units="m",
            desc="Height of the hub center over the ground (land-based) or the mean sea level (offshore) specified by the user.",
        )
        # Control inputs
        if modeling_options["flags"]["control"]:
            ctrl_ivc = self.add_subsystem("control", om.IndepVarComp())
            ctrl_ivc.add_output(
                "V_in", val=0.0, units="m/s", desc="Cut in wind speed. This is the wind speed where region II begins."
            )
            ctrl_ivc.add_output(
                "V_out", val=0.0, units="m/s", desc="Cut out wind speed. This is the wind speed where region III ends."
            )
            ctrl_ivc.add_output("minOmega", val=0.0, units="rpm", desc="Minimum allowed rotor speed.")
            ctrl_ivc.add_output("maxOmega", val=0.0, units="rpm", desc="Maximum allowed rotor speed.")
            ctrl_ivc.add_output("max_allowable_blade_tip_speed", val=0.0, units="m/s", desc="Maximum allowed blade tip speed.")
            ctrl_ivc.add_output("rated_TSR", val=0.0, desc="Constant tip speed ratio in region II.")
            ctrl_ivc.add_output("rated_pitch", val=0.0, units="deg", desc="Constant pitch angle in region II.")
            if "ROSCO" not in modeling_options:  # If using WEIS, peak_thrust_shaving will be set there
                ctrl_ivc.add_output(
                    "peak_thrust_shaving",
                    val=1.0,
                    desc="Scalar applied to the max thrust within RotorSE for peak thrust shaving.",
                )

        # Blade inputs and connections from airfoils
        if modeling_options["flags"]["blade"]:
            self.add_subsystem(
                "blade",
                Blade(
                    rotorse_options=modeling_options["WISDEM"]["RotorSE"],
                    opt_options=opt_options,
                    user_elastic=modeling_options["user_elastic"]["blade"],
                ),
            )
            self.connect("airfoils.rthick_master", "blade.interp_airfoils.rthick_master")
            self.connect("airfoils.ac", "blade.interp_airfoils.ac")
            self.connect("airfoils.coord_xy", "blade.interp_airfoils.coord_xy")
            self.connect("airfoils.aoa", "blade.interp_airfoils.aoa")
            self.connect("airfoils.cl", "blade.interp_airfoils.cl")
            self.connect("airfoils.cd", "blade.interp_airfoils.cd")
            self.connect("airfoils.cm", "blade.interp_airfoils.cm")

            self.connect("hub.radius", "blade.high_level_blade_props.hub_radius")
            self.connect("hub.cone", "blade.high_level_blade_props.cone")
            self.connect("configuration.rotor_diameter_user", "blade.high_level_blade_props.rotor_diameter_user")
            self.connect("configuration.n_blades", "blade.high_level_blade_props.n_blades")

        # Hub inputs
        if (
            modeling_options["flags"]["hub"]
            or modeling_options["flags"]["blade"]
            or modeling_options["user_elastic"]["hub"]
            or modeling_options["user_elastic"]["blade"]
        ):
            self.add_subsystem("hub", Hub(flags=modeling_options["flags"]))

        # Drivetrain inputs
        if (
            modeling_options["flags"]["drivetrain"]
            or modeling_options["flags"]["blade"]
            or modeling_options["user_elastic"]["drivetrain"]
            or modeling_options["user_elastic"]["blade"]
        ):
            self.add_subsystem(
                "drivetrain",
                Drivetrain(
                    flags=modeling_options["flags"], direct_drive=modeling_options["WISDEM"]["DriveSE"]["direct"]
                ),
            )

        # Generator inputs
        if modeling_options["flags"]["drivetrain"]:
            self.add_subsystem(
                "generator",
                Generator(
                    flags=modeling_options["flags"],
                    gentype=modeling_options["WISDEM"]["DriveSE"]["generator"]["type"],
                    n_pc=modeling_options["WISDEM"]["RotorSE"]["n_pc"],
                ),
            )

        if modeling_options["user_elastic"]["hub"] or modeling_options["user_elastic"]["drivetrain"]:
            # User wants to bypass all of DrivetrainSE with elastic summary properties
            drivese_ivc = om.IndepVarComp()
            drivese_ivc.add_output("hub_system_mass", val=0, units="kg")
            drivese_ivc.add_output("hub_system_I", val=np.zeros(6), units="kg*m**2")
            drivese_ivc.add_output("hub_system_cm", val=0.0, units="m")
            drivese_ivc.add_output("drivetrain_spring_constant", 0.0, units="N*m/rad")
            drivese_ivc.add_output("drivetrain_damping_coefficient", 0.0, units="N*m*s/rad")
            drivese_ivc.add_output("above_yaw_mass", 0.0, units="kg")
            drivese_ivc.add_output("above_yaw_cm", np.zeros(3), units="m")
            drivese_ivc.add_output("above_yaw_I", np.zeros(6), units="kg*m**2")
            drivese_ivc.add_output("above_yaw_I_TT", np.zeros(6), units="kg*m**2")
            drivese_ivc.add_output("yaw_mass", val=0.0, units="kg")
            drivese_ivc.add_output("rna_mass", 0.0, units="kg")
            drivese_ivc.add_output("rna_cm", np.zeros(3), units="m")
            drivese_ivc.add_output("rna_I_TT", np.zeros(6), units="kg*m**2")
            drivese_ivc.add_output("generator_rotor_I", val=np.zeros(3), units="kg*m**2")
            self.add_subsystem("drivese", drivese_ivc)

        # Tower inputs
        if modeling_options["flags"]["tower"]:
            tower_init_options = modeling_options["WISDEM"]["TowerSE"]
            n_height_tower = tower_init_options["n_height"]
            n_layers_tower = tower_init_options["n_layers"]
            ivc = self.add_subsystem("tower", om.IndepVarComp())
            ivc.add_output(
                "ref_axis",
                val=np.zeros((n_height_tower, 3)),
                units="m",
                desc="2D array of the coordinates (x,y,z) of the tower reference axis. The coordinate system is the global coordinate system of OpenFAST: it is placed at tower base with x pointing downwind, y pointing on the side and z pointing vertically upwards. A standard tower configuration will have zero x and y values and positive z values.",
            )
            ivc.add_output(
                "diameter",
                val=np.zeros(n_height_tower),
                units="m",
                desc="1D array of the outer diameter values defined along the tower axis.",
            )
            ivc.add_output(
                "cd",
                val=np.zeros(n_height_tower),
                desc="1D array of the drag coefficients defined along the tower height.",
            )
            ivc.add_output(
                "layer_thickness",
                val=np.zeros((n_layers_tower, n_height_tower)),
                units="m",
                desc="2D array of the thickness of the layers of the tower structure. The first dimension represents each layer, the second dimension represents each piecewise-constant entry of the tower sections.",
            )
            ivc.add_output(
                "outfitting_factor",
                val=0.0,
                desc="Multiplier that accounts for secondary structure mass inside of tower",
            )
            ivc.add_output(
                "tower_mass_user",
                val=0.0,
                units="kg",
                desc="Override bottom-up calculation of total tower mass with this value",
            )
            ivc.add_discrete_output(
                "layer_name", val=[], desc="1D array of the names of the layers modeled in the tower structure."
            )
            ivc.add_discrete_output(
                "layer_mat",
                val=[],
                desc="1D array of the names of the materials of each layer modeled in the tower structure.",
            )
            ivc.add_output(
                "lumped_mass",
                val=np.zeros(n_height_tower),
                units="kg",
                desc="1D array of the lumped mass values defined along the tower axis.",
            )

        # Monopile inputs
        if modeling_options["flags"]["monopile"]:
            self.add_subsystem("monopile", Monopile(fixedbottomse_options=modeling_options["WISDEM"]["FixedBottomSE"]))

        # Jacket inputs
        if modeling_options["flags"]["jacket"]:
            self.add_subsystem("jacket", Jacket(fixedbottomse_options=modeling_options["WISDEM"]["FixedBottomSE"]))

        # Floating substructure inputs
        if modeling_options["flags"]["floating"]:
            self.add_subsystem(
                "floating",
                Floating(floating_init_options=modeling_options["floating"], opt_options=self.options["opt_options"]),
            )
            self.add_subsystem("mooring", Mooring(options=modeling_options))
            self.connect("floating.joints_xyz", "mooring.joints_xyz")

        # Balance of station inputs
        if modeling_options["flags"]["bos"]:
            bos_ivc = self.add_subsystem("bos", om.IndepVarComp())
            bos_ivc.add_output("plant_turbine_spacing", 7, desc="Distance between turbines in rotor diameters")
            bos_ivc.add_output("plant_row_spacing", 7, desc="Distance between turbine rows in rotor diameters")
            bos_ivc.add_output("commissioning_cost_kW", 44.0, units="USD/kW")
            bos_ivc.add_output("decommissioning_cost_kW", 58.0, units="USD/kW")
            bos_ivc.add_output("distance_to_substation", 50.0, units="km")
            bos_ivc.add_output("distance_to_interconnection", 5.0, units="km")
            if modeling_options["flags"]["offshore"]:
                bos_ivc.add_output("site_distance", 40.0, units="km")
                bos_ivc.add_output("distance_to_landfall", 40.0, units="km")
                bos_ivc.add_output("port_cost_per_month", 2e6, units="USD/mo")
                bos_ivc.add_output("site_auction_price", 100e6, units="USD")
                bos_ivc.add_output("site_assessment_cost", 50e6, units="USD")
                bos_ivc.add_output("boem_review_cost", 0.0, units="USD")
                bos_ivc.add_output("installation_plan_cost", 2.5e5, units="USD")
                bos_ivc.add_output("construction_plan_cost", 1e6, units="USD")
                bos_ivc.add_output("construction_insurance", 44.0, units="USD/kW")
                bos_ivc.add_output("construction_financing", 183.0, units="USD/kW")
                bos_ivc.add_output("contingency", 316.0, units="USD/kW")
            else:
                bos_ivc.add_output("interconnect_voltage", 130.0, units="kV")

        # Operation and maintenance inputs
        if modeling_options["flags"]["opex"]:
            opex_ivc = self.add_subsystem("opex", om.IndepVarComp())
            opex_ivc.add_discrete_output(
                "workday_start", 7, desc="Hour of the day where any work-related activities begin"
            )
            opex_ivc.add_discrete_output(
                "workday_end", 19, desc="Hour of the day where any work-related activities end"
            )
            opex_ivc.add_output(
                "equipment_dispatch_distance",
                50,
                units="km",
                desc="Distance, in km, that servicing equipment must travel daily to reach the wind farm",
            )
            opex_ivc.add_discrete_output(
                "n_ctv", 3, desc="Number of crew transfer vessels that should be made available to the wind farm."
            )
            opex_ivc.add_discrete_output(
                "n_hlv",
                1,
                desc="Number of heavy lift vessels that should be made available to the wind farm (fixed-bottom simulations only)",
            )
            opex_ivc.add_discrete_output(
                "n_tugboat",
                2,
                desc="Number of tugboat groups that should be available to the port to tow floating turbines to port and back",
            )
            opex_ivc.add_discrete_output(
                "port_workday_start",
                6,
                desc="Hour of the day where any work-related activities begin for port-side repairs",
            )
            opex_ivc.add_discrete_output(
                "port_workday_end",
                18,
                desc="Hour of the day where any work-related activities end for port-side repairs",
            )
            opex_ivc.add_discrete_output(
                "n_port_crews",
                2,
                desc="Number of port-side crews available to work on simultaneous repairs for any at-port turbine",
            )
            opex_ivc.add_discrete_output(
                "max_port_operations", 2, desc="Number of turbines that can be at port at once"
            )
            opex_ivc.add_output(
                "repair_port_distance",
                116,
                units="km",
                desc="Distance, in km, that tugboats must travel to reach the wind farm for tow-to-port repairs",
            )
            opex_ivc.add_discrete_output(
                "maintenance_start",
                None,
                desc="Date of first maintenance event to determine regular interval timing. Can be set to prior to the starting year to ensure staggered starts.",
            )
            opex_ivc.add_discrete_output(
                "non_operational_start",
                None,
                desc="Starting date, in MM/DD format, for an annual period where the site is inaccessible",
            )
            opex_ivc.add_discrete_output(
                "non_operational_end",
                None,
                desc="Ending date, in MM/DD format, for an annual period where the site is inaccessible",
            )
            opex_ivc.add_discrete_output(
                "reduced_speed_start",
                None,
                desc="Starting date, in MM/DD format, for an annual period where traveling speed is reduced",
            )
            opex_ivc.add_discrete_output(
                "reduced_speed_end",
                None,
                desc="Ending date, in MM/DD format, for an annual period where traveling speed is reduced",
            )
            opex_ivc.add_output(
                "reduced_speed",
                0,
                units="km/h",
                desc="Reduced speed applied to servicing equipment in the reduced speed period",
            )
            opex_ivc.add_discrete_output("random_seed", 42, desc="Random seed for the internal random generator")

        # Cost analysis inputs
        if modeling_options["flags"]["costs"]:
            costs_ivc = self.add_subsystem("costs", om.IndepVarComp())
            costs_ivc.add_discrete_output("turbine_number", val=0, desc="Number of turbines at plant")
            costs_ivc.add_output("offset_tcc_per_kW", val=0.0, units="USD/kW", desc="Offset to turbine capital cost")
            costs_ivc.add_output("bos_per_kW", val=0.0, units="USD/kW", desc="Balance of station/plant capital cost")
            costs_ivc.add_output(
                "opex_per_kW", val=0.0, units="USD/kW/yr", desc="Average annual operational expenditures of the turbine"
            )
            costs_ivc.add_output("wake_loss_factor", val=0.0, desc="The losses in AEP due to waked conditions")
            costs_ivc.add_output("fixed_charge_rate", val=0.0, desc="Fixed charge rate for coe calculation")
            costs_ivc.add_output("labor_rate", 0.0, units="USD/h")
            costs_ivc.add_output("painting_rate", 0.0, units="USD/m**2")

            costs_ivc.add_output("blade_mass_cost_coeff", units="USD/kg", val=14.6)
            costs_ivc.add_output("hub_mass_cost_coeff", units="USD/kg", val=3.9)
            costs_ivc.add_output("pitch_system_mass_cost_coeff", units="USD/kg", val=22.1)
            costs_ivc.add_output("spinner_mass_cost_coeff", units="USD/kg", val=11.1)
            costs_ivc.add_output("lss_mass_cost_coeff", units="USD/kg", val=11.9)
            costs_ivc.add_output("bearing_mass_cost_coeff", units="USD/kg", val=4.5)
            costs_ivc.add_output("gearbox_torque_cost", units="USD/kN/m", val=50.0)
            costs_ivc.add_output("hss_mass_cost_coeff", units="USD/kg", val=6.8)
            costs_ivc.add_output("generator_mass_cost_coeff", units="USD/kg", val=12.4)
            costs_ivc.add_output("bedplate_mass_cost_coeff", units="USD/kg", val=2.9)
            costs_ivc.add_output("yaw_mass_cost_coeff", units="USD/kg", val=8.3)
            costs_ivc.add_output("converter_mass_cost_coeff", units="USD/kg", val=18.8)
            costs_ivc.add_output("transformer_mass_cost_coeff", units="USD/kg", val=18.8)
            costs_ivc.add_output("hvac_mass_cost_coeff", units="USD/kg", val=124.0)
            costs_ivc.add_output("cover_mass_cost_coeff", units="USD/kg", val=5.7)
            costs_ivc.add_output("elec_connec_machine_rating_cost_coeff", units="USD/kW", val=41.85)
            costs_ivc.add_output("platforms_mass_cost_coeff", units="USD/kg", val=17.1)
            costs_ivc.add_output("tower_mass_cost_coeff", units="USD/kg", val=2.9)
            costs_ivc.add_output("controls_machine_rating_cost_coeff", units="USD/kW", val=21.15)
            costs_ivc.add_output("crane_cost", units="USD", val=12e3)
            costs_ivc.add_output("electricity_price", val=0.04, units="USD/kW/h")
            costs_ivc.add_output("reserve_margin_price", val=120.0, units="USD/kW/yr")
            costs_ivc.add_output("capacity_credit", val=1.0)
            costs_ivc.add_output("benchmark_price", val=0.071, units="USD/kW/h")

        # Assembly setup
        self.add_subsystem("high_level_tower_props", ComputeHighLevelTowerProperties(modeling_options=modeling_options))
        self.connect("configuration.hub_height_user", "high_level_tower_props.hub_height_user")
        if modeling_options["flags"]["blade"]:
            self.connect("blade.high_level_blade_props.rotor_diameter", "high_level_tower_props.rotor_diameter")
            self.add_subsystem("af_3d", Airfoil3DCorrection(rotorse_options=modeling_options["WISDEM"]["RotorSE"]))
            self.connect("airfoils.aoa", "af_3d.aoa")
            self.connect("airfoils.Re", "af_3d.Re")
            self.connect("blade.interp_airfoils.cl_interp", "af_3d.cl")
            self.connect("blade.interp_airfoils.cd_interp", "af_3d.cd")
            self.connect("blade.interp_airfoils.cm_interp", "af_3d.cm")
            self.connect("blade.high_level_blade_props.rotor_diameter", "af_3d.rotor_diameter")
            self.connect("blade.high_level_blade_props.r_blade", "af_3d.r_blade")
            self.connect("blade.interp_airfoils.rthick_interp", "af_3d.rthick")
            self.connect("blade.pa.chord_param", "af_3d.chord")
            self.connect("control.rated_TSR", "af_3d.rated_TSR")
            self.connect("control.maxOmega", "blade.compute_reynolds.maxOmega")
            self.connect("control.V_out", "blade.compute_reynolds.V_out")
        if modeling_options["flags"]["tower"]:
            self.connect("tower.ref_axis", "high_level_tower_props.tower_ref_axis_user")
            self.add_subsystem("tower_grid", Compute_Grid(n_height=n_height_tower))
            self.connect("high_level_tower_props.tower_ref_axis", "tower_grid.ref_axis")
        if modeling_options["flags"]["drivetrain"] or modeling_options["flags"]["blade"]:
            self.connect("drivetrain.distance_tt_hub", "high_level_tower_props.distance_tt_hub")


class Blade(om.Group):
    # Openmdao group with components with the blade data coming from the input yaml file.
    def initialize(self):
        self.options.declare("rotorse_options")
        self.options.declare("opt_options")
        self.options.declare("user_elastic")

    def setup(self):
        # Options
        rotorse_options = self.options["rotorse_options"]
        opt_options = self.options["opt_options"]
        user_elastic = self.options["user_elastic"]

        # Optimization parameters initialized as indipendent variable component
        opt_var = om.IndepVarComp()
        opt_var.add_output(
            "s_opt_twist", val=np.ones(opt_options["design_variables"]["blade"]["aero_shape"]["twist"]["n_opt"])
        )
        opt_var.add_output(
            "s_opt_chord", val=np.ones(opt_options["design_variables"]["blade"]["aero_shape"]["chord"]["n_opt"])
        )
        opt_var.add_output(
            "twist_opt",
            val=np.ones(opt_options["design_variables"]["blade"]["aero_shape"]["twist"]["n_opt"]),
            units="rad",
        )
        opt_var.add_output(
            "chord_opt",
            units="m",
            val=np.ones(opt_options["design_variables"]["blade"]["aero_shape"]["chord"]["n_opt"]),
        )
        opt_var.add_output("af_position", val=np.ones(rotorse_options["n_af_master"]))

        if not user_elastic:
            for i in range(rotorse_options["n_layers"]):
                opt_var.add_output(
                    "s_opt_layer_%d" % i,
                    val=np.ones(opt_options["design_variables"]["blade"]["n_opt_struct"][i]),
                )
                opt_var.add_output(
                    "layer_%d_opt" % i,
                    units="m",
                    val=np.ones(opt_options["design_variables"]["blade"]["n_opt_struct"][i]),
                )
        else:
            user_KI = om.IndepVarComp()
            n_span = rotorse_options["n_span"]
            user_KI.add_output(
                "K11",
                val=np.zeros(n_span),
                desc="Distribution of the K11 element of the stiffness matrix along blade span. K11 corresponds to the shear stiffness along the x axis (in a blade, x points to the trailing edge)",
                units="N",
            )
            user_KI.add_output(
                "K22",
                val=np.zeros(n_span),
                desc="Distribution of the K22 element of the stiffness matrix along blade span. K22 corresponds to the shear stiffness along the y axis (in a blade, y points to the suction side)",
                units="N",
            )
            user_KI.add_output(
                "K33",
                val=np.zeros(n_span),
                desc="Distribution of the K33 element of the stiffness matrix along blade span. K33 corresponds to the axial stiffness along the z axis (in a blade, z runs along the span and points to the tip)",
                units="N",
            )
            user_KI.add_output(
                "K44",
                val=np.zeros(n_span),
                desc="Distribution of the K44 element of the stiffness matrix along blade span. K44 corresponds to the bending stiffness around the x axis (in a blade, x points to the trailing edge and K44 corresponds to the flapwise stiffness)",
                units="N*m**2",
            )
            user_KI.add_output(
                "K55",
                val=np.zeros(n_span),
                desc="Distribution of the K55 element of the stiffness matrix along blade span. K55 corresponds to the bending stiffness around the y axis (in a blade, y points to the suction side and K55 corresponds to the edgewise stiffness)",
                units="N*m**2",
            )
            user_KI.add_output(
                "K66",
                val=np.zeros(n_span),
                desc="Distribution of K66 element of the stiffness matrix along blade span. K66 corresponds to the torsional stiffness along the z axis (in a blade, z runs along the span and points to the tip)",
                units="N*m**2",
            )
            user_KI.add_output(
                "K12",
                val=np.zeros(n_span),
                desc="Distribution of the K12 element of the stiffness matrix along blade span. K12 is a cross term between shear terms",
                units="N",
            )
            user_KI.add_output(
                "K13",
                val=np.zeros(n_span),
                desc="Distribution of the K13 element of the stiffness matrix along blade span. K13 is a cross term shear - axial",
                units="N",
            )
            user_KI.add_output(
                "K14",
                val=np.zeros(n_span),
                desc="Distribution of the K14 element of the stiffness matrix along blade span. K14 is a cross term shear - bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K15",
                val=np.zeros(n_span),
                desc="Distribution of the K15 element of the stiffness matrix along blade span. K15 is a cross term shear - bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K16",
                val=np.zeros(n_span),
                desc="Distribution of the K16 element of the stiffness matrix along blade span. K16 is a cross term shear - torsion",
                units="N*m**2",
            )
            user_KI.add_output(
                "K23",
                val=np.zeros(n_span),
                desc="Distribution of the K23 element of the stiffness matrix along blade span. K23 is a cross term shear - axial",
                units="N*m**2",
            )
            user_KI.add_output(
                "K24",
                val=np.zeros(n_span),
                desc="Distribution of the K24 element of the stiffness matrix along blade span. K24 is a cross term shear - bending",
                units="N/m**2",
            )
            user_KI.add_output(
                "K25",
                val=np.zeros(n_span),
                desc="Distribution of the K25 element of the stiffness matrix along blade span. K25 is a cross term shear - bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K26",
                val=np.zeros(n_span),
                desc="Distribution of the K26 element of the stiffness matrix along blade span. K26 is a cross term shear - torsion",
                units="N*m**2",
            )
            user_KI.add_output(
                "K34",
                val=np.zeros(n_span),
                desc="Distribution of the K34 element of the stiffness matrix along blade span. K34 is a cross term axial - bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K35",
                val=np.zeros(n_span),
                desc="Distribution of the K35 element of the stiffness matrix along blade span. K35 is a cross term axial - bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K36",
                val=np.zeros(n_span),
                desc="Distribution of the K36 element of the stiffness matrix along blade span. K36 is a cross term axial - torsion",
                units="N*m**2",
            )
            user_KI.add_output(
                "K45",
                val=np.zeros(n_span),
                desc="Distribution of the K45 element of the stiffness matrix along blade span. K45 is a cross term flapwise bending - edgewise bending",
                units="N*m**2",
            )
            user_KI.add_output(
                "K46",
                val=np.zeros(n_span),
                desc="Distribution of the K46 element of the stiffness matrix along blade span. K46 is a cross term flapwise bending - torsion",
                units="N*m**2",
            )
            user_KI.add_output(
                "K56",
                val=np.zeros(n_span),
                desc="Distribution of the K56 element of the stiffness matrix along blade span. K56 is a cross term edgewise bending - torsion",
                units="N*m**2",
            )

            # mass matrix inputs
            user_KI.add_output(
                "mass",
                val=np.zeros(n_span),
                desc="Mass per unit length along the beam, expressed in kilogram per meter",
                units="kg/m",
            )
            user_KI.add_output(
                "cm_x",
                val=np.zeros(n_span),
                desc="Distance between the reference axis and the center of mass along the x axis",
                units="m",
            )
            user_KI.add_output(
                "cm_y",
                val=np.zeros(n_span),
                desc="Distance between the reference axis and the center of mass along the y axis",
                units="m",
            )
            user_KI.add_output(
                "i_edge",
                val=np.zeros(n_span),
                desc="Edgewise mass moment of inertia per unit span (around y axis)",
                units="kg*m**2",
            )
            user_KI.add_output(
                "i_flap",
                val=np.zeros(n_span),
                desc="Flapwise mass moment of inertia per unit span (around x axis)",
                units="kg*m**2",
            )
            user_KI.add_output(
                "i_plr",
                val=np.zeros(n_span),
                desc="Polar moment of inertia per unit span (around z axis). Please note that for beam-like structures iplr must be equal to iedge plus iflap.",
                units="kg*m**2",
            )
            user_KI.add_output(
                "i_cp",
                val=np.zeros(n_span),
                desc="Sectional cross-product of inertia per unit span (cross term x y)",
                units="kg*m**2",
            )

            self.add_subsystem("user_KI", user_KI)

        self.add_subsystem("opt_var", opt_var)

        ivc = self.add_subsystem("blade_indep_vars", om.IndepVarComp(), promotes=["*"])
        ivc.add_output(
            "ref_axis",
            val=np.zeros((rotorse_options["n_span"], 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the blade reference axis, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )
        # Import outer shape BEM
        self.add_subsystem("outer_shape", Blade_Outer_Shape(rotorse_options=rotorse_options))

        # Interpolate airfoil profiles and coordinates
        self.add_subsystem(
            "interp_airfoils",
            Blade_Interp_Airfoils(rotorse_options=rotorse_options),
        )
        # Connections from oute_shape_bem to interp_airfoils
        self.connect("outer_shape.s", "interp_airfoils.s")
        self.connect("outer_shape.rthick_yaml", "interp_airfoils.rthick_yaml")
        self.connect("opt_var.af_position", "interp_airfoils.af_position")
        
        # Parametrize blade outer shape
        self.add_subsystem(
            "pa", ParametrizeBladeAero(rotorse_options=rotorse_options, opt_options=opt_options)
        )  # Parameterize aero (chord and twist)
        # Connections to blade aero parametrization
        self.connect("opt_var.s_opt_twist", "pa.s_opt_twist")
        self.connect("opt_var.s_opt_chord", "pa.s_opt_chord")
        self.connect("opt_var.twist_opt", "pa.twist_opt")
        self.connect("opt_var.chord_opt", "pa.chord_opt")
        self.connect("outer_shape.s", "pa.s")
        self.connect("outer_shape.chord", "pa.chord_original")
        self.connect("outer_shape.section_offset_y", "pa.section_offset_y")
        self.connect("interp_airfoils.ac_interp", "pa.ac_interp")

        self.add_subsystem("high_level_blade_props", ComputeHighLevelBladeProperties(rotorse_options=rotorse_options))
        self.connect("ref_axis", "high_level_blade_props.blade_ref_axis_user")
        self.connect("pa.chord_param", "high_level_blade_props.chord")

        # TODO : Compute Reynolds here
        self.add_subsystem("compute_reynolds", ComputeReynolds(n_span=rotorse_options["n_span"]))
        self.connect("high_level_blade_props.r_blade", "compute_reynolds.r_blade")
        self.connect("high_level_blade_props.rotor_diameter", "compute_reynolds.rotor_diameter")

        self.add_subsystem(
            "compute_coord_xy_dim",
            Compute_Coord_XY_Dim(rotorse_options=rotorse_options),
        )
        self.connect("pa.twist_param", "compute_coord_xy_dim.twist")
        self.connect("high_level_blade_props.blade_ref_axis", "compute_coord_xy_dim.ref_axis")
        self.connect("pa.chord_param", "compute_coord_xy_dim.chord")
        self.connect("pa.section_offset_y_param", "compute_coord_xy_dim.section_offset_y")
        self.connect("interp_airfoils.coord_xy_interp", "compute_coord_xy_dim.coord_xy_interp")

        # If the flag is true, generate the 3D x,y,z points of the outer blade shape
        if rotorse_options["lofted_output"] == True:
            self.add_subsystem(
                "blade_lofted",
                Blade_Lofted_Shape(rotorse_options=rotorse_options),
            )
            self.connect("compute_coord_xy_dim.coord_xy_dim_twisted", "blade_lofted.coord_xy_dim_twisted")
            self.connect("high_level_blade_props.blade_ref_axis", "blade_lofted.ref_axis")

        # Import blade internal structure data and remap composites on the outer blade shape
        # when not using the user-defined elastic properties only
        if not user_elastic:
            self.add_subsystem(
                "structure",
                Blade_Structure(rotorse_options=rotorse_options),
            )

            self.add_subsystem(
                "ps", ParametrizeBladeStruct(rotorse_options=rotorse_options, opt_options=opt_options)
            )  # Parameterize struct (spar caps ss and ps)

            # Connections to blade struct parametrization
            for i in range(rotorse_options["n_layers"]):
                self.connect("opt_var.layer_%d_opt" % i, "ps.layer_%d_opt" % i)
                self.connect("opt_var.s_opt_layer_%d" % i, "ps.s_opt_layer_%d" % i)

            self.connect("outer_shape.s", ["structure.s", "ps.s"])
            self.connect("compute_coord_xy_dim.coord_xy_dim", "structure.coord_xy_dim")
            self.connect("structure.layer_thickness", "ps.layer_thickness_original")

        # Fatigue specific parameters
        fat_var = om.IndepVarComp()
        fat_var.add_output("sparU_sigma_ult", val=1.0, units="Pa")
        fat_var.add_output("sparU_wohlerA", val=1.0, units="Pa")
        fat_var.add_output("sparU_wohlerexp", val=1.0)
        fat_var.add_output("sparL_sigma_ult", val=1.0, units="Pa")
        fat_var.add_output("sparL_wohlerA", val=1.0, units="Pa")
        fat_var.add_output("sparL_wohlerexp", val=1.0)
        fat_var.add_output("teU_sigma_ult", val=1.0, units="Pa")
        fat_var.add_output("teU_wohlerA", val=1.0, units="Pa")
        fat_var.add_output("teU_wohlerexp", val=1.0)
        fat_var.add_output("teL_sigma_ult", val=1.0, units="Pa")
        fat_var.add_output("teL_wohlerA", val=1.0, units="Pa")
        fat_var.add_output("teL_wohlerexp", val=1.0)
        self.add_subsystem("fatigue", fat_var)


class Blade_Outer_Shape(om.Group):
    # Openmdao group with the blade outer shape data coming from the input yaml file.
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        n_af_master = rotorse_options["n_af_master"]
        self.n_span = n_span = rotorse_options["n_span"]

        ivc = self.add_subsystem("blade_outer_shape_indep_vars", om.IndepVarComp(), promotes=["*"])
        ivc.add_output(
            "af_position",
            val=np.zeros(n_af_master),
            desc="1D array of the non dimensional positions of the airfoils af_master defined along blade span.",
        )
        ivc.add_output(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        ivc.add_output(
            "chord", val=np.zeros(n_span), units="m", desc="1D array of the chord values defined along blade span."
        )
        ivc.add_output(
            "twist",
            val=np.zeros(n_span),
            units="deg",
            desc="1D array of the twist values defined along blade span. The twist is defined positive for negative rotations around the z axis (the same as in BeamDyn).",
        )
        ivc.add_output(
            "section_offset_y",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. 0 means that the airfoil is pinned at the leading edge, a positive offset means that the leading edge is upstream of the reference axis in local chordline coordinates, and a negative offset that the leading edge aft of the reference axis.",
        )
        ivc.add_output(
            "section_offset_x",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the chordline normal distance in meters from the reference axis. 0 means that the reference axis lies on the airfoil chordline, a positive offset means that the chordline is shifted in the direction of the suction side relative to the reference axis, and a negative offset that the section is shifted in the direction of the pressure side of the airfoil.",
        )
        ivc.add_output(
            "rthick_yaml",
            val=np.zeros(n_span),
            desc="1D array of the relative thickness values defined along blade span.",
        )


def trailing_edge_partials(xy):
    """Derivatives of trailing_edge_smoothing as rows, cols and values, of the coordinates that it changes.

    The coordinates have the indices of xy.ravel().
    """
    xy = xy.copy()
    n = len(xy)
    source = np.arange(2 * n)  # where the coordinates come from, as the two ends can change places
    entries = []
    if xy[-1, 1] < xy[0, 1]:
        xy[[0, -1], 1] = xy[[-1, 0], 1]
        source[[1, -1]] = source[[-1, 1]]
    x, y = xy.T
    ends = lambda low, high: np.split(i := np.flatnonzero((x > low) & (x < high)), np.flatnonzero(np.diff(i) > 1)[:1] + 1)
    (suction_ref, pressure_ref), (suction, pressure) = ends(0.85, 0.95), ends(0.95, 1.0)
    swapped = np.setdiff1d(np.flatnonzero(source != np.arange(2 * n)), 2 * np.r_[suction, pressure] + 1)
    if len(swapped) > 0:  # and not interpolated below
        entries.append((swapped, source[swapped], np.ones(len(swapped))))
    for ref, points in ((np.r_[pressure_ref, n - 1], pressure), (np.r_[0, suction_ref], suction)):
        if np.any(np.diff(x[ref]) <= 0.0):
            ref = ref[::-1]
        points_x = points.copy()
        if x[points[-1]] > np.max(x[ref]) and np.isclose(x[points[-1]], x[ref[-1]]):
            points_x[-1] = ref[-1]
        f, by_q, by_x, by_y = pchip_partials(x[ref], y[ref], x[points_x])
        for bound, outside in ((np.argmin(y[ref]), f < np.min(y[ref])), (np.argmax(y[ref]), f > np.max(y[ref]))):
            by_q[outside], by_x[outside], by_y[outside] = 0.0, 0.0, 0.0
            by_y[outside, bound] = 1.0
        rows = np.repeat(2 * points + 1, len(ref))
        entries.append((2 * points + 1, 2 * points_x, by_q))
        entries.append((rows, np.tile(2 * ref, len(points)), by_x.ravel()))
        entries.append((rows, source[np.tile(2 * ref + 1, len(points))], by_y.ravel()))
    return entries


class Blade_Interp_Airfoils(SparseComponent):
    # Openmdao component to interpolate airfoil coordinates and airfoil polars along the span of the blade for a predefined set of airfoils coming from component Airfoils.
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_af_master = n_af_master = rotorse_options["n_af_master"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_aoa = n_aoa = rotorse_options["n_aoa"]  # Number of angle of attacks
        self.n_Re = n_Re = rotorse_options["n_Re"]  # Number of Reynolds, so far hard set at 1
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry
        self.af_master = rotorse_options["af_master"]  # Names of the airfoils adopted along blade span

        self.add_input(
            "af_position",
            val=np.zeros(n_af_master),
            desc="1D array of the non dimensional positions of the airfoils af_master defined along blade span.",
        )
        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )

        # Airfoil properties
        self.add_input("ac", val=np.zeros(n_af_master), desc="1D array of the aerodynamic centers of each airfoil.")
        self.add_input(
            "rthick_master", val=np.zeros(n_af_master), desc="1D array of the relative thicknesses of each airfoil."
        )
        self.add_input(
            "aoa",
            val=np.zeros(n_aoa),
            units="deg",
            desc="1D array of the angles of attack used to define the polars of the airfoils. All airfoils defined in openmdao share this grid.",
        )
        self.add_input(
            "cl",
            val=np.zeros((n_af_master, n_aoa, n_Re)),
            desc="4D array with the lift coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_input(
            "cd",
            val=np.zeros((n_af_master, n_aoa, n_Re)),
            desc="4D array with the drag coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_input(
            "cm",
            val=np.zeros((n_af_master, n_aoa, n_Re)),
            desc="4D array with the moment coefficients of the airfoils. Dimension 0 is along the different airfoils defined in the yaml, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )

        # Airfoil coordinates
        self.add_input(
            "coord_xy",
            val=np.zeros((n_af_master, n_xy, 2)),
            desc="3D array of the x and y airfoil coordinates of the n_af_master airfoils used along span.",
        )
        self.add_input(
            "rthick_yaml",
            val=np.zeros(n_span),
            desc="1D array of the relative thicknesses of the blade defined along span.",
        )

        # Polars and coordinates interpolated along span
        self.add_output(
            "rthick_interp",
            val=np.zeros(n_span),
            desc="1D array of the relative thicknesses of the blade defined along span.",
        )
        self.add_output(
            "ac_interp",
            val=np.zeros(n_span),
            desc="1D array of the aerodynamic center of the blade defined along span.",
        )
        self.add_output(
            "cl_interp",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the lift coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_output(
            "cd_interp",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the drag coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_output(
            "cm_interp",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the moment coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_output(
            "coord_xy_interp",
            val=np.zeros((n_span, n_xy, 2)),
            desc="3D array of the non-dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The leading edge is place at x=0 and y=0.",
        )

    def compute(self, inputs, outputs):

        # Pchip does have an associated derivative method built-in:
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.derivative.html#scipy.interpolate.PchipInterpolator.derivative
        spline = PchipInterpolator
        if max(inputs["rthick_yaml"]) < 1.0e-6:
            rthick_spline = spline(inputs["af_position"], inputs["rthick_master"])
            outputs["rthick_interp"] = rthick_spline(inputs["s"])
        else:
            outputs["rthick_interp"] = inputs["rthick_yaml"]

        ac_spline = spline(inputs["af_position"], inputs["ac"])
        outputs["ac_interp"] = ac_spline(inputs["s"])

        # Spanwise interpolation of the profile coordinates with a pchip
        # Is this unique an issue? Does it assume no two airfoils have the same relative thickness?
        rthick_unique, indices = np.unique(inputs["rthick_master"], return_index=True)
        profile_spline = spline(rthick_unique, inputs["coord_xy"][indices, :, :])
        coord_xy_interp = np.flip(profile_spline(np.flip(outputs["rthick_interp"])), axis=0)

        for i in range(self.n_span):
            # Correction to move the leading edge (min x point) to (0,0)
            af_le = coord_xy_interp[i, np.argmin(coord_xy_interp[i, :, 0]), :]
            coord_xy_interp[i, :, 0] -= af_le[0]
            coord_xy_interp[i, :, 1] -= af_le[1]
            x = coord_xy_interp[i, :, 0]
            c = x[np.argmax(x)] - x[np.argmin(x)]
            coord_xy_interp[i, :, :] /= c
            # If the rel thickness is smaller than 0.4 apply a trailing ege smoothing step
            if outputs["rthick_interp"][i] < 0.4:
                coord_xy_interp[i, :, :] = trailing_edge_smoothing(coord_xy_interp[i, :, :])

        # Spanwise interpolation of the airfoil polars with a pchip
        cl_spline = spline(rthick_unique, inputs["cl"][indices, :, :])
        cl_interp = np.flip(cl_spline(np.flip(outputs["rthick_interp"])), axis=0)
        cd_spline = spline(rthick_unique, inputs["cd"][indices, :, :])
        cd_interp = np.flip(cd_spline(np.flip(outputs["rthick_interp"])), axis=0)
        cm_spline = spline(rthick_unique, inputs["cm"][indices, :, :])
        cm_interp = np.flip(cm_spline(np.flip(outputs["rthick_interp"])), axis=0)

        outputs["coord_xy_interp"] = coord_xy_interp
        outputs["cl_interp"] = cl_interp
        outputs["cd_interp"] = cd_interp
        outputs["cm_interp"] = cm_interp

    tables = {"coord_xy_interp": "coord_xy", "cl_interp": "cl", "cd_interp": "cd", "cm_interp": "cm"}

    def setup_partials(self):
        positions = ["af_position", "s", "rthick_master", "rthick_yaml"]
        self.declare_partials("rthick_interp", positions)
        self.declare_partials("ac_interp", ["af_position", "s", "ac"])
        for of, table in self.tables.items():
            self.declare_partials(of, positions + [table])

    def jacobian(self, inputs, discrete_inputs):
        n = self.n_span
        J = {}
        if max(inputs["rthick_yaml"]) < 1.0e-6:
            rthick, by_s, by_x, by_y = pchip_partials(inputs["af_position"], inputs["rthick_master"], inputs["s"])
            thickness = {"s": np.diag(by_s), "af_position": by_x, "rthick_master": by_y}
        else:
            rthick, thickness = inputs["rthick_yaml"], {"rthick_yaml": np.eye(n)}
        thickness = {k: sparse.csr_matrix(v) for k, v in thickness.items()}
        for k, v in thickness.items():
            J["rthick_interp", k] = v

        _, by_s, by_x, by_y = pchip_partials(inputs["af_position"], inputs["ac"], inputs["s"])
        for k, v in {"s": np.diag(by_s), "af_position": by_x, "ac": by_y}.items():
            J["ac_interp", k] = sparse.csr_matrix(v)

        rthick_unique, indices = np.unique(inputs["rthick_master"], return_index=True)
        for of, table in self.tables.items():
            y = inputs[table][indices].reshape(len(indices), -1)
            m = y.shape[1]
            f, by_q, by_x, by_y = pchip_partials(rthick_unique, y, rthick)
            station, airfoil = np.nonzero(np.any((by_x != 0.0) | (by_y != 0.0), axis=2))
            rows = (station[:, np.newaxis] * m + np.arange(m)).ravel()
            master = indices[airfoil]
            shape = (n * m, self.n_af_master)
            by_table = sparse.csr_matrix(
                (by_y[station, airfoil].ravel(), (rows, (master[:, np.newaxis] * m + np.arange(m)).ravel())), (n * m, inputs[table].size)
            )
            by_master = sparse.csr_matrix((by_x[station, airfoil].ravel(), (rows, np.repeat(master, m))), shape)
            by_rthick = sparse.csr_matrix((by_q.ravel(), (np.arange(n * m), np.repeat(np.arange(n), m))), (n * m, n))
            if table == "coord_xy":
                shaped = self.shape_partials(f.reshape(n, -1, 2), rthick)
                by_table, by_master, by_rthick = shaped @ by_table, shaped @ by_master, shaped @ by_rthick
            J[of, table] = by_table
            for k, v in thickness.items():
                J[of, k] = by_rthick @ v
            J[of, "rthick_master"] = by_master + J.get((of, "rthick_master"), 0.0 * by_master)
        return J

    def shape_partials(self, xy, rthick):
        """Derivatives of the final coordinates by the interpolated ones: leading edge at zero, unit chord, trailing edge."""
        n, m = xy.shape[:2]
        index = np.arange(xy.size).reshape(xy.shape)
        i = np.arange(n)
        le, te = np.argmin(xy[:, :, 0], axis=1), np.argmax(xy[:, :, 0], axis=1)
        chord = (xy[i, te, 0] - xy[i, le, 0])[:, np.newaxis, np.newaxis]
        xy = (xy - xy[i, le][:, np.newaxis, :]) / chord
        at = lambda points, c: np.broadcast_to(index[i, points, c][:, np.newaxis, np.newaxis], xy.shape)
        entries = [
            (1.0 / chord, index),
            (-1.0 / chord, np.broadcast_to(index[i, le][:, np.newaxis, :], xy.shape)),
            (-xy / chord, at(te, 0)),
            (xy / chord, at(le, 0)),
        ]
        values = np.concatenate([np.broadcast_to(v, xy.shape).ravel() for v, _ in entries])
        cols = np.concatenate([c.ravel() for _, c in entries])
        scaled = sparse.csr_matrix((values, (np.tile(index.ravel(), len(entries)), cols)), (xy.size, xy.size))

        keep = np.ones(xy.size)
        rows, cols, values = [], [], []
        for i in np.flatnonzero(rthick < 0.4):
            for r, c, v in trailing_edge_partials(xy[i]):
                keep[index[i].ravel()[r]] = 0.0
                rows.append(index[i].ravel()[r])
                cols.append(index[i].ravel()[c])
                values.append(v)
        smooth = sparse.diags(keep).tocsr()
        if rows:
            entries = np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))
            smooth = smooth + sparse.csr_matrix(entries, smooth.shape)
        return smooth @ scaled


class Compute_Coord_XY_Dim(ExplicitComponent):
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry

        self.add_input(
            "chord", val=np.zeros(n_span), units="m", desc="1D array of the chord values defined along blade span."
        )
        self.add_input(
            "section_offset_y",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. 0 means that the airfoil is pinned at the leading edge, a positive offset means that the leading edge is upstream of the reference axis in local chordline coordinates, and a negative offset that the leading edge aft of the reference axis.",
        )
        self.add_input(
            "twist",
            val=np.zeros(n_span),
            units="deg",
            desc="1D array of the twist values defined along blade span. The twist is defined positive for negative rotations around the z axis (the same as in BeamDyn).",
        )
        self.add_input(
            "coord_xy_interp",
            val=np.zeros((n_span, n_xy, 2)),
            desc="3D array of the non-dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The leading edge is place at x=0 and y=0.",
        )
        self.add_input(
            "ref_axis",
            val=np.zeros((n_span, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the blade reference axis, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )

        self.add_output(
            "coord_xy_dim",
            val=np.zeros((n_span, n_xy, 2)),
            units="m",
            desc="3D array of the dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The origin is placed at the pitch axis.",
        )
        self.add_output(
            "coord_xy_dim_twisted",
            val=np.zeros((n_span, n_xy, 2)),
            units="m",
            desc="3D array of the dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The origin is placed at the pitch axis.",
        )
        self.add_output("wetted_area", val=0.0, units="m**2", desc="The wetted (painted) surface area of the blade")
        self.add_output("projected_area", val=0.0, units="m**2", desc="The projected surface area of the blade")

    def compute(self, inputs, outputs):
        section_offset_y = inputs["section_offset_y"]
        chord = inputs["chord"]
        twist = inputs["twist"]
        coord_xy_interp = inputs["coord_xy_interp"]

        coord_xy_dim = copy.copy(coord_xy_interp)
        coord_xy_dim[:, :, 0] -= section_offset_y[:, np.newaxis] / chord[:, np.newaxis]
        coord_xy_dim = coord_xy_dim * chord[:, np.newaxis, np.newaxis]

        outputs["coord_xy_dim"] = coord_xy_dim

        coord_xy_twist = copy.copy(coord_xy_interp)
        x = coord_xy_dim[:, :, 0]
        y = coord_xy_dim[:, :, 1]
        coord_xy_twist[:, :, 0] = x * np.cos(np.deg2rad(twist[:, np.newaxis])) - y * np.sin(
            np.deg2rad(twist[:, np.newaxis])
        )
        coord_xy_twist[:, :, 1] = y * np.cos(np.deg2rad(twist[:, np.newaxis])) + x * np.sin(
            np.deg2rad(twist[:, np.newaxis])
        )
        outputs["coord_xy_dim_twisted"] = coord_xy_twist

        # Integrate along span for surface area
        i = np.arange(self.n_span)
        wetted_chord, projected_chord = [
            y[i, np.argmax(y, axis=1)] - y[i, np.argmin(y, axis=1)] for y in (coord_xy_dim[:, :, 1], coord_xy_twist[:, :, 1])
        ]
        try:
            # Numpy v1/2 clash
            outputs["wetted_area"] = np.trapezoid(wetted_chord, inputs["ref_axis"][:, 2])
            outputs["projected_area"] = np.trapezoid(projected_chord, inputs["ref_axis"][:, 2])
        except AttributeError:
            outputs["wetted_area"] = np.trapz(wetted_chord, inputs["ref_axis"][:, 2])
            outputs["projected_area"] = np.trapz(projected_chord, inputs["ref_axis"][:, 2])

    def setup_partials(self):
        n, m = self.n_span, self.n_xy
        station = np.repeat(np.arange(n), m)
        x, y = 2 * np.arange(n * m), 2 * np.arange(n * m) + 1
        both = np.repeat(np.arange(n), 2 * m)
        self.declare_partials("coord_xy_dim", "coord_xy_interp", rows=np.arange(2 * n * m), cols=np.arange(2 * n * m))
        self.declare_partials("coord_xy_dim", "chord", rows=np.arange(2 * n * m), cols=both)
        self.declare_partials("coord_xy_dim", "section_offset_y", rows=x, cols=station, val=-1.0)
        self.declare_partials("coord_xy_dim_twisted", "coord_xy_interp", rows=np.r_[x, x, y, y], cols=np.r_[x, y, y, x])
        self.declare_partials("coord_xy_dim_twisted", ["chord", "section_offset_y", "twist"], rows=np.arange(2 * n * m), cols=both)
        self.declare_partials("wetted_area", ["coord_xy_interp", "chord"])
        self.declare_partials("projected_area", ["coord_xy_interp", "chord", "twist"])  # the offset moves all points of a section
        self.declare_partials(["wetted_area", "projected_area"], "ref_axis", rows=np.zeros(n, dtype=int), cols=3 * np.arange(n) + 2)

    def compute_partials(self, inputs, partials):
        i = np.arange(self.n_span)
        chord, xy, z = inputs["chord"][:, np.newaxis], inputs["coord_xy_interp"], inputs["ref_axis"][:, 2]
        twist = np.deg2rad(inputs["twist"])[:, np.newaxis]
        cos, sin = np.cos(twist), np.sin(twist)
        partials["coord_xy_dim", "coord_xy_interp"] = np.repeat(chord, 2 * self.n_xy)
        partials["coord_xy_dim", "chord"] = xy.ravel()

        x, y = xy[:, :, 0] * chord - inputs["section_offset_y"][:, np.newaxis], xy[:, :, 1] * chord
        twisted = np.stack([x * cos - y * sin, y * cos + x * sin], axis=2)
        by_chord = np.stack([xy[:, :, 0] * cos - xy[:, :, 1] * sin, xy[:, :, 1] * cos + xy[:, :, 0] * sin], axis=2)
        by_offset = np.stack(np.broadcast_arrays(-cos, -sin, x)[:2], axis=2)
        by_twist = np.stack([-twisted[:, :, 1], twisted[:, :, 0]], axis=2) * np.pi / 180.0
        diagonal, side = np.repeat(chord * cos, self.n_xy), np.repeat(chord * sin, self.n_xy)
        partials["coord_xy_dim_twisted", "coord_xy_interp"] = np.r_[diagonal, -side, diagonal, side]
        partials["coord_xy_dim_twisted", "chord"] = by_chord.ravel()
        partials["coord_xy_dim_twisted", "section_offset_y"] = by_offset.ravel()
        partials["coord_xy_dim_twisted", "twist"] = by_twist.ravel()

        for of, height in (("wetted_area", y), ("projected_area", twisted[:, :, 1])):
            top, bottom = np.argmax(height, axis=1), np.argmin(height, axis=1)
            across = lambda v: v[i, top] - v[i, bottom]
            weights, partials[of, "ref_axis"] = trapezoid_partials(across(height), z)
            by_xy = np.zeros(xy.shape)
            if of == "wetted_area":
                partials[of, "chord"] = weights * across(xy[:, :, 1])
                by_xy[i, top, 1] += weights * chord[:, 0]
                by_xy[i, bottom, 1] -= weights * chord[:, 0]
            else:
                partials[of, "chord"] = weights * across(by_chord[:, :, 1])
                partials[of, "twist"] = weights * across(by_twist[:, :, 1])
                for point, sign in ((top, 1.0), (bottom, -1.0)):
                    by_xy[i, point, 0] += sign * weights * (chord * sin)[:, 0]
                    by_xy[i, point, 1] += sign * weights * (chord * cos)[:, 0]
            partials[of, "coord_xy_interp"] = by_xy.ravel()


class Blade_Lofted_Shape(ExplicitComponent):
    # Openmdao component to generate the x, y, z coordinates of the points describing the blade outer shape.
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry

        self.add_input(
            "ref_axis",
            val=np.zeros((n_span, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the blade reference axis, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )

        self.add_input(
            "coord_xy_dim_twisted",
            val=np.zeros((n_span, n_xy, 2)),
            units="m",
            desc="3D array of the dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The origin is placed at the pitch axis.",
        )
        self.add_output(
            "3D_shape",
            val=np.zeros((n_span * n_xy, 4)),
            units="m",
            desc="4D array of the s, and x, y, and z coordinates of the points describing the outer shape of the blade. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )

    def compute(self, inputs, outputs):
        k = 0
        for i in range(self.n_span):
            for j in range(self.n_xy):
                outputs["3D_shape"][k, :] = np.array(
                    [k, inputs["coord_xy_dim_twisted"][i, j, 1], inputs["coord_xy_dim_twisted"][i, j, 0], 0.0]
                ) + np.hstack([0, inputs["ref_axis"][i, :]])
                k = k + 1

            # Debug output
            np.savetxt(
                "3d_xyz_blade_lofted.dat",
                outputs["3D_shape"],
                header="\t point number [-]\t\t\t\t x [m] \t\t\t\t\t y [m]  \t\t\t\t z [m] \t\t\t\t The coordinate system follows the BeamDyn one.",
            )

    def setup_partials(self):
        n = self.n_span * self.n_xy
        points, station = np.arange(n), np.repeat(np.arange(self.n_span), self.n_xy)
        self.declare_partials("3D_shape", "coord_xy_dim_twisted", rows=np.r_[4 * points + 1, 4 * points + 2], cols=np.r_[2 * points + 1, 2 * points], val=1.0)
        rows, cols = [np.concatenate([a * v + k + b for k in range(3)]) for a, v, b in ((4, points, 1), (3, station, 0))]
        self.declare_partials("3D_shape", "ref_axis", rows=rows, cols=cols, val=1.0)


class Blade_Structure(om.Group):
    # Openmdao group with the blade internal structure data coming from the input yaml file.
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_webs = n_webs = rotorse_options["n_webs"]
        self.n_layers = n_layers = rotorse_options["n_layers"]

        ivc = self.add_subsystem("blade_struct_indep_vars", om.IndepVarComp(), promotes=["*"])

        ivc.add_output(
            "web_start_nd_yaml",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional start point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        ivc.add_output(
            "web_offset",
            val=np.zeros((n_webs, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a web with respect to the reference axis. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        ivc.add_discrete_output(
            "build_web",
            val=[False] * n_webs,
            desc="1D array of boolean values indicating whether to build a web from offset and rotation.",
        )
        ivc.add_output(
            "web_rotation",
            val=np.zeros(n_webs),
            units="deg",
            desc="1D array of the dimensional rotation of a web with respect to the reference axis. The dimension represents each web.",
        )
        ivc.add_output(
            "web_end_nd_yaml",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional end point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )

        ivc.add_output(
            "layer_thickness",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the thickness of the layers of the blade structure. The first dimension represents each layer, the second dimension represents span.",
        )
        ivc.add_output(
            "layer_start_nd_yaml",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the start_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        ivc.add_output(
            "layer_end_nd_yaml",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the end_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        ivc.add_discrete_output(
            "build_layer",
            val=np.zeros(n_layers),
            desc="1D array of boolean values indicating how to build a layer.",
        )
        ivc.add_discrete_output(
            "index_layer_start", val=np.zeros(n_layers), desc="Index used to fix a layer to another"
        )
        ivc.add_discrete_output("index_layer_end", val=np.zeros(n_layers), desc="Index used to fix a layer to another")
        ivc.add_output(
            "layer_width",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the width of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        ivc.add_output(
            "layer_offset",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a layer with respect to the reference axis. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        ivc.add_output(
            "layer_rotation",
            val=np.zeros(n_layers),
            units="deg",
            desc="1D array of the dimensional rotation of a layer with respect to the reference axis. The dimension represents each layer.",
        )
        ivc.add_output(
            "layer_fiber_orientation",
            val=np.zeros((n_layers, n_span)),
            units="deg",
            desc="2D array of the orientation of the layers of the blade structure. The first dimension represents each layer, the second dimension represents span.",
        )
        ivc.add_output(
            "joint_position",
            val=0.0,
            desc="Spanwise position of a blade segmentation joint.",
        )
        ivc.add_output("joint_mass", val=0.0, units="kg", desc="Mass of the blade spanwise joint.")
        ivc.add_output("joint_cost", val=0.0, units="USD", desc="Cost of the joint.")
        ivc.add_output("d_f", val=0.0, units="m", desc="Diameter of the blade root fastener.")
        ivc.add_output("sigma_max", val=0.0, units="Pa", desc="Max stress on each blade root bolt.")

        self.add_subsystem(
            "place_webs_caps",
            Place_Webs_Caps(rotorse_options=rotorse_options),
            promotes=["*"],
        )

        self.add_subsystem(
            "compute_structure",
            Compute_Blade_Structure(rotorse_options=rotorse_options),
            promotes=["*"],
        )


class Place_Webs_Caps(SparseComponent):
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_webs = n_webs = rotorse_options["n_webs"]
        self.n_layers = n_layers = rotorse_options["n_layers"]
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry
        self.place_webs_caps = rotorse_options["place_webs_caps"]

        # self.add_input(
        #     "chord", val=np.zeros(n_span), units="m", desc="1D array of the chord values defined along blade span."
        # )
        # self.add_input(
        #     "section_offset_y", val=np.zeros(n_span), units="m", desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. 0 means that the airfoil is pinned at the leading edge, a positive offset means that the leading edge is upstream of the reference axis in local chordline coordinates, and a negative offset that the leading edge aft of the reference axis.",
        # )
        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        self.add_discrete_input(
            "build_web",
            val=[False] * n_webs,
            desc="1D array of boolean values indicating whether to build a web from offset and rotation.",
        )
        self.add_input(
            "web_offset",
            val=np.zeros((n_webs, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a web with respect to the reference axis. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "layer_offset",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a layer with respect to the reference axis. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_discrete_input(
            "build_layer",
            val=np.zeros(n_layers),
            desc="1D array of boolean values indicating how to build a layer. 0 - start and end are set constant, 1 - from offset and rotation suction side, 2 - from offset and rotation pressure side, 3 - LE and width, 4 - TE SS width, 5 - TE PS width, 6 - locked to another layer. Negative values place the layer on webs (-1 first web, -2 second web, etc.).",
        )
        self.add_input(
            "layer_width",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the width of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        self.add_input(
            "coord_xy_dim",
            val=np.zeros((n_span, n_xy, 2)),
            units="m",
            desc="3D array of the dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The origin is placed at the pitch axis.",
        )

        # Outputs
        self.add_output(
            "web_offset_adjusted",
            val=np.zeros((n_webs, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a web with respect to the reference axis. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_output(
            "layer_offset_adjusted",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a layer with respect to the reference axis. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_output(
            "layer_width_adjusted",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the width of the layers. The first dimension represents each layer, the second dimension represents span.",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        if self.place_webs_caps:
            start = 0.1
            end = 0.9
            id = [np.argmin(np.abs(inputs["s"] - start)), np.argmin(np.abs(inputs["s"] - end))]

            x_tmax = np.zeros(2)

            # get coordinates of the two profiles at 10% and 90% span and find the x location of max thickness for each of the two profiles
            for i in range(2):
                x_tmax[i] = self.max_thickness(inputs["coord_xy_dim"][id[i]])[0]

            # Interpolate with constant slope extrapolation outside [0.1, 0.9]
            s_ref = inputs["s"][id]
            slope = (x_tmax[1] - x_tmax[0]) / (s_ref[1] - s_ref[0])
            x_tmax_interp = np.interp(inputs["s"], s_ref, x_tmax)
            
            # Apply constant slope extrapolation
            mask_below = inputs["s"] < s_ref[0]
            mask_above = inputs["s"] > s_ref[1]
            x_tmax_interp[mask_below] = x_tmax[0] + slope * (inputs["s"][mask_below] - s_ref[0])
            x_tmax_interp[mask_above] = x_tmax[1] + slope * (inputs["s"][mask_above] - s_ref[1])

            # Distance between the webs, with constant slope extrapolation
            x = inputs["coord_xy_dim"][:, :, 0]
            le_coord = x[np.arange(self.n_span), np.argmin(x, axis=1)]
            te_coord = x[np.arange(self.n_span), np.argmax(x, axis=1)]
            distance_webs = np.abs(inputs["web_offset"][1, id] - inputs["web_offset"][0, id])
            slope = (distance_webs[1] - distance_webs[0]) / (s_ref[1] - s_ref[0])
            distance_webs_interp = np.interp(inputs["s"], s_ref, distance_webs)
            distance_webs_interp[mask_below] = distance_webs[0] + slope * (inputs["s"][mask_below] - s_ref[0])
            distance_webs_interp[mask_above] = distance_webs[1] + slope * (inputs["s"][mask_above] - s_ref[1])

            # The webs must fit within the blade profile with a 5% chord margin from the leading and trailing edge.
            # If they do not, the distance between them is reduced by the same factor along the blade until they fit.
            margin = 0.05 * (te_coord - le_coord)
            room = np.minimum(x_tmax_interp - le_coord, te_coord - x_tmax_interp) - margin
            need = 0.5 * np.maximum(distance_webs_interp, 1e-6)
            factor = np.minimum(1.0, np.min(room / need))
            if factor < 0.1:
                logger.debug("The webs do not fit within the blade profile, even with a small distance between them. Please adjust the input parameters.")
                factor = np.maximum(factor, 0.1)
            distance_webs_interp = factor * distance_webs_interp

            for j in range(self.n_webs):
                if discrete_inputs["build_web"][j]:
                    outputs["web_offset_adjusted"][j, :] = x_tmax_interp - distance_webs_interp / 2 + j * distance_webs_interp / (self.n_webs - 1)

            outputs["layer_width_adjusted"] = inputs["layer_width"]
            for j in range(self.n_layers):
                if discrete_inputs["build_layer"][j] in [1, 2]: # from offset and rotation
                    outputs["layer_offset_adjusted"][j, :] = x_tmax_interp

                    # Check the layers fit within the blade profile with a 5% chord margin from the leading and trailing edge. If not, reduce the width to 50% of chord
                    for i in range(self.n_span):
                        caps_fit = True
                        k = 1
                        chord = te_coord[i] - le_coord[i]
                        while caps_fit:
                            k *=0.9
                            if outputs["layer_offset_adjusted"][j, i] - 0.5 * outputs["layer_width_adjusted"][j, i] < le_coord[i] + 0.05*chord:
                                outputs["layer_width_adjusted"][j, i] = k*chord
                                caps_fit = False
                            elif outputs["layer_offset_adjusted"][j, i] + 0.5 * outputs["layer_width_adjusted"][j, i] > te_coord[i] - 0.05*chord:
                                outputs["layer_width_adjusted"][j, i] = k*chord
                                caps_fit = False
                            if k < 0.1:
                                logger.debug("The layer width of the spar caps has been reduced to less than 10pc of the chord and it still does not fit within the blade profile. Please adjust the input parameters.")
                                break
        else:
            outputs["web_offset_adjusted"] = inputs["web_offset"]
            outputs["layer_offset_adjusted"] = inputs["layer_offset"]
            outputs["layer_width_adjusted"] = inputs["layer_width"]

    def setup_partials(self):
        if self.place_webs_caps:
            self.declare_partials("web_offset_adjusted", ["s", "web_offset", "coord_xy_dim"])
            self.declare_partials("layer_offset_adjusted", ["s", "coord_xy_dim"])
            self.declare_partials("layer_width_adjusted", ["layer_width", "coord_xy_dim"])
        else:
            for k in ("web_offset", "layer_offset", "layer_width"):
                self.declare_partials(k + "_adjusted", k)

    def jacobian(self, inputs, discrete_inputs):
        if not self.place_webs_caps:
            return {(k + "_adjusted", k): sparse.eye(inputs[k].size, format="csr") for k in ("web_offset", "layer_offset", "layer_width")}

        # Quantities at all stations, with their derivatives in sparse matrices that have a column for each s, web offset
        # and coordinate
        n, s, xy = self.n_span, inputs["s"], inputs["coord_xy_dim"]
        names = ["s", "web_offset", "coord_xy_dim"]
        ends = np.cumsum([0] + [inputs[k].size for k in names])
        entries = lambda values, rows, cols: sparse.csr_matrix((np.ravel(values), (np.ravel(rows), np.ravel(cols))), (n, ends[-1]))
        scale = lambda v, d: sparse.diags(np.broadcast_to(v, n)) @ d
        stations = np.arange(n)
        x_at = lambda station, point: ends[2] + 2 * (station * self.n_xy + point)

        i_le, i_te = np.argmin(xy[:, :, 0], axis=1), np.argmax(xy[:, :, 0], axis=1)
        le, te = xy[stations, i_le, 0], xy[stations, i_te, 0]
        d_le, d_te = (entries(np.ones(n), stations, x_at(stations, i)) for i in (i_le, i_te))

        # Values at the two reference stations, and the straight line through them
        ref = np.array([np.argmin(np.abs(s - 0.1)), np.argmin(np.abs(s - 0.9))])
        span = s[ref[1]] - s[ref[0]]
        t = (s - s[ref[0]]) / span

        def line(v, cols, values):
            """Line through the values v, whose derivatives have the given columns and values."""
            d = entries((v[1] - v[0]) / span * np.array([np.ones(n), t - 1.0, -t]).T, np.repeat(stations, 3), np.array([stations, 0 * stations + ref[0], 0 * stations + ref[1]]).T)
            for weight, c, dv in zip((1.0 - t, t), cols, values):
                d = d + entries(np.outer(weight, dv), np.repeat(stations, len(dv)), np.tile(c, n))
            return v[0] * (1.0 - t) + v[1] * t, d

        v, cols, values = np.zeros(2), [], []
        for k, i in enumerate(ref):
            v[k], points, weights = self.max_thickness(xy[i])
            cols.append(x_at(i, points))
            values.append(weights)
        x, d_x = line(v, cols, values)
        webs = inputs["web_offset"][:2, ref]
        sign = np.sign(webs[1] - webs[0])
        distance, d_distance = line(
            np.abs(webs[1] - webs[0]), [ends[1] + np.array([i, n + i]) for i in ref], [np.array([-1.0, 1.0]) * k for k in sign]
        )

        # The factor that makes the webs fit is set by one station
        front = np.where(x - le < te - x, 1.0, np.where(x - le > te - x, 0.0, 0.5))
        room = np.minimum(x - le, te - x) - 0.05 * (te - le)
        d_room = scale(2.0 * front - 1.0, d_x) + scale(0.05 - front, d_le) + scale(0.95 - front, d_te)
        need = 0.5 * np.maximum(distance, 1e-6)
        i = np.argmin(room / need)
        factor = room[i] / need[i]
        if 0.1 <= factor < 1.0:
            d_need = 0.5 * d_distance[i] if distance[i] > 1e-6 else 0.0 * d_distance[i]
            d_factor = d_room[i] / need[i] - factor / need[i] * d_need
            d_distance = factor * d_distance + sparse.csr_matrix(distance[:, np.newaxis]) @ d_factor
        else:
            d_distance = min(max(factor, 0.1), 1.0) * d_distance

        d_web, d_offset, d_width, own_width = [], [], [], np.ones((self.n_layers, n))
        nothing = sparse.csr_matrix((n, ends[-1]))
        for j in range(self.n_webs):
            built = discrete_inputs["build_web"][j]
            d_web.append(d_x + (j / (self.n_webs - 1) - 0.5) * d_distance if built else nothing)
        for j in range(self.n_layers):
            if discrete_inputs["build_layer"][j] in [1, 2]:
                half, margin = 0.5 * inputs["layer_width"][j], 0.05 * (te - le)
                reduced = (x - half < le + margin) | (x + half > te - margin)
                own_width[j] = ~reduced
                d_offset.append(d_x)
                d_width.append(scale(0.9 * reduced, d_te - d_le))
            else:
                d_offset.append(nothing)
                d_width.append(nothing)
        J = {("layer_width_adjusted", "layer_width"): sparse.diags(own_width.ravel()).tocsr()}
        for of, rows in (("web_offset_adjusted", d_web), ("layer_offset_adjusted", d_offset), ("layer_width_adjusted", d_width)):
            rows = sparse.vstack(rows, format="csc")
            for k, wrt in enumerate(names):
                if (of, wrt) not in (("layer_offset_adjusted", "web_offset"), ("layer_width_adjusted", "web_offset"), ("layer_width_adjusted", "s")):
                    J[of, wrt] = rows[:, ends[k] : ends[k + 1]].tocsr()
        return J

    @staticmethod
    def max_thickness(xy):
        """Position of the maximum thickness of a profile, and the points and weights whose sum it is."""
        x, y = xy[:, 0], xy[:, 1]
        i_le = np.argmin(x)
        # Common x-range of the two sides, which both start at the leading edge
        side1, side2 = np.arange(i_le, -1, -1), np.arange(i_le, len(x))
        i_te = min(side1[np.argmax(x[side1])], side2[np.argmax(x[side2])], key=lambda i: np.real(x[i]))
        n = int(1e3)
        xq = np.linspace(x[i_le], x[i_te], n)
        i_tmax = np.argmax(np.abs(np.interp(xq, x[side1], y[side1]) - np.interp(xq, x[side2], y[side2])))
        weight = i_tmax / (n - 1)
        return xq[i_tmax], np.array([i_le, i_te]), np.array([1.0 - weight, weight])


class Compute_Blade_Structure(ExplicitComponent):
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_webs = n_webs = rotorse_options["n_webs"]
        self.n_layers = n_layers = rotorse_options["n_layers"]
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry

        self.add_input(
            "web_start_nd_yaml",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional start point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "web_end_nd_yaml",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional end point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "web_offset_adjusted",
            val=np.zeros((n_webs, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a web with respect to the reference axis. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_input(
            "web_rotation",
            val=np.zeros(n_webs),
            units="deg",
            desc="1D array of the dimensional rotation of a web with respect to the reference axis. The dimension represents each web.",
        )
        self.add_discrete_input(
            "build_web",
            val=[False] * n_webs,
            desc="1D array of boolean values indicating whether to build a web from offset and rotation.",
        )
        self.add_input(
            "layer_start_nd_yaml",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the start_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        self.add_input(
            "layer_end_nd_yaml",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the end_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        self.add_input(
            "layer_width_adjusted",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the width of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        self.add_input(
            "layer_offset_adjusted",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the dimensional offset of a layer with respect to the reference axis. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )
        self.add_discrete_input(
            "build_layer",
            val=np.zeros(n_layers),
            desc="1D array of boolean values indicating how to build a layer. 0 - start and end are set constant, 1 - from offset and rotation suction side, 2 - from offset and rotation pressure side, 3 - LE and width, 4 - TE SS width, 5 - TE PS width, 6 - locked to another layer. Negative values place the layer on webs (-1 first web, -2 second web, etc.).",
        )
        self.add_discrete_input(
            "index_layer_start", val=np.zeros(n_layers), desc="Index used to fix a layer to another"
        )
        self.add_discrete_input("index_layer_end", val=np.zeros(n_layers), desc="Index used to fix a layer to another")
        self.add_input(
            "layer_rotation",
            val=np.zeros(n_layers),
            units="deg",
            desc="1D array of the dimensional rotation of a layer with respect to the reference axis. The dimension represents each layer.",
        )
        self.add_input(
            "coord_xy_dim",
            val=np.zeros((n_span, n_xy, 2)),
            units="m",
            desc="3D array of the dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The origin is placed at the pitch axis.",
        )

        # Outputs
        self.add_output(
            "web_start_nd",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional start point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_output(
            "web_end_nd",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional end point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each web, the second dimension represents each entry along blade span.",
        )
        self.add_output(
            "layer_start_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the start_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )
        self.add_output(
            "layer_end_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the end_nd_arc of the layers. The first dimension represents each layer, the second dimension represents span.",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):

        # Initialize arrays
        web_start_nd = np.zeros((self.n_webs, self.n_span))
        web_end_nd = np.zeros((self.n_webs, self.n_span))
        layer_start_nd = np.zeros((self.n_layers, self.n_span))
        layer_end_nd = np.zeros((self.n_layers, self.n_span))

        # Compute the start and end points of the webs
        for j in range(self.n_webs):
            for i in range(self.n_span):

                xy_coord_i = inputs["coord_xy_dim"][i, :, :]
                web_offset = inputs["web_offset_adjusted"][j, i]
                idx_web_ss, idx_web_ps = [
                    self.nearest_point(xy_coord_i, inputs["web_rotation"][j], web_offset, side) for side in (1, 2)
                ]
                xy_arc_i = arc_length(xy_coord_i)
                web_start_nd[j, i] = xy_arc_i[idx_web_ss] / xy_arc_i[-1]
                web_end_nd[j, i] = xy_arc_i[idx_web_ps] / xy_arc_i[-1]

        if np.any(np.real(web_start_nd) < 0):
            logger.debug("Web start points must be larger than 0. Setting the value to 0.")
            web_start_nd[np.real(web_start_nd) < 0] = 0
        if np.any(np.real(web_start_nd) > 1):
            logger.debug("Web start points must be smaller than 1. Setting the value to 1.")
            web_start_nd[np.real(web_start_nd) > 1] = 1
        if np.any(np.real(web_end_nd) < 0):
            logger.debug("Web end points must be larger than 0. Setting the value to 0.")
            web_end_nd[np.real(web_end_nd) < 0] = 0
        if np.any(np.real(web_end_nd) > 1):
            logger.debug("Web end points must be smaller than 1. Setting the value to 1.")
            web_end_nd[np.real(web_end_nd) > 1] = 1

        outputs["web_start_nd"] = web_start_nd
        outputs["web_end_nd"] = web_end_nd

        # Compute the start and end points of the layers
        for j in range(self.n_layers):
            if discrete_inputs["build_layer"][j] == 0:
                layer_start_nd[j, :] = inputs["layer_start_nd_yaml"][j, :]
                layer_end_nd[j, :] = inputs["layer_end_nd_yaml"][j, :]

            elif discrete_inputs["build_layer"][j] == 1 or discrete_inputs["build_layer"][j] == 2:
                for i in range(self.n_span):

                    xy_coord_i = inputs["coord_xy_dim"][i, :, :]
                    layer_offset = inputs["layer_offset_adjusted"][j, i]
                    side = discrete_inputs["build_layer"][j]
                    idx_layer = self.nearest_point(xy_coord_i, inputs["layer_rotation"][j], layer_offset, side)
                    xy_arc_i = arc_length(xy_coord_i)
                    arc_L_i = xy_arc_i[-1]
                    width_i = inputs["layer_width_adjusted"][j, i]

                    layer_start_nd[j, i] = (xy_arc_i[idx_layer] - 0.5 * width_i) / arc_L_i
                    layer_end_nd[j, i] = (xy_arc_i[idx_layer] + 0.5 * width_i) / arc_L_i

            elif discrete_inputs["build_layer"][j] == 3:
                for i in range(self.n_span):
                    xy_coord_i = inputs["coord_xy_dim"][i, :, :]
                    xy_arc_i = arc_length(xy_coord_i)
                    arc_L_i = xy_arc_i[-1]
                    idx_le = np.argmin(xy_coord_i[:, 0])
                    LE_loc_i = xy_arc_i[idx_le]
                    width_i = inputs["layer_width_adjusted"][j, i]

                    layer_start_nd[j, i] = (LE_loc_i - 0.5 * width_i) / arc_L_i
                    layer_end_nd[j, i] = (LE_loc_i + 0.5 * width_i) / arc_L_i

            elif discrete_inputs["build_layer"][j] == 4:
                for i in range(self.n_span):
                    xy_coord_i = inputs["coord_xy_dim"][i, :, :]
                    xy_arc_i = arc_length(xy_coord_i)
                    arc_L_i = xy_arc_i[-1]
                    width_i = inputs["layer_width_adjusted"][j, i]

                    layer_start_nd[j, i] = 0.0
                    layer_end_nd[j, i] = width_i / arc_L_i

            elif discrete_inputs["build_layer"][j] == 5:
                for i in range(self.n_span):
                    xy_coord_i = inputs["coord_xy_dim"][i, :, :]
                    xy_arc_i = arc_length(xy_coord_i)
                    arc_L_i = xy_arc_i[-1]
                    width_i = inputs["layer_width_adjusted"][j, i]

                    layer_start_nd[j, i] = 1.0 - width_i / arc_L_i
                    layer_end_nd[j, i] = 1.0

            elif discrete_inputs["build_layer"][j] == 6:
                # start a layer from the end of another layer, and end where the other starts
                layer_start_nd[j, :] = layer_end_nd[int(discrete_inputs["index_layer_start"][j]), :]
                layer_end_nd[j, :] = layer_start_nd[int(discrete_inputs["index_layer_end"][j]), :]

        if np.any(np.real(layer_start_nd) < 0):
            logger.debug("Layer start points must be larger than 0. Setting the value to 0.")
            layer_start_nd[np.real(layer_start_nd) < 0] = 0
        if np.any(np.real(layer_start_nd) > 1):
            logger.debug("Layer start points must be smaller than 1. Setting the value to 1.")
            layer_start_nd[np.real(layer_start_nd) > 1] = 1
        if np.any(np.real(layer_end_nd) < 0):
            logger.debug("Layer end points must be larger than 0. Setting the value to 0.")
            layer_end_nd[np.real(layer_end_nd) < 0] = 0
        if np.any(np.real(layer_end_nd) > 1):
            logger.debug("Layer end points must be smaller than 1. Setting the value to 1.")
            layer_end_nd[np.real(layer_end_nd) > 1] = 1

        outputs["layer_start_nd"] = layer_start_nd
        outputs["layer_end_nd"] = layer_end_nd

    @staticmethod
    def nearest_point(xy, rotation, offset, side):
        """Index of the profile point on a side, 1 for suction and 2 for pressure, that is closest to an offset."""
        idx_le = np.argmin(xy[:, 0])
        theta = np.deg2rad(rotation)
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        x = (xy @ rotation_matrix.T)[:, 0]
        if side == 1:
            return np.argmin(np.abs(x[:idx_le] - offset))
        return np.argmin(np.abs(x[idx_le:] - offset)) + idx_le

    def setup_partials(self):
        """Webs and layers sit at the nearest points of the profiles, so that they do not depend on offsets and rotations."""
        n, m = self.n_span, 2 * self.n_xy
        for name, count in (("web", self.n_webs), ("layer", self.n_layers)):
            rows = np.repeat(np.arange(count * n), m)
            cols = np.tile(np.arange(n * m), count)
            self.declare_partials([name + "_start_nd", name + "_end_nd"], "coord_xy_dim", rows=rows, cols=cols)

        # A layer can start and end at others, which are only known when the model runs
        layer, other, station = [v.ravel() for v in np.meshgrid(np.arange(self.n_layers), np.arange(self.n_layers), np.arange(n), indexing="ij")]
        self.declare_partials(
            ["layer_start_nd", "layer_end_nd"], ["layer_start_nd_yaml", "layer_end_nd_yaml", "layer_width_adjusted"],
            rows=layer * n + station, cols=other * n + station,
        )  # fmt: skip

    def compute_partials(self, inputs, partials, discrete_inputs):
        n, xy = self.n_span, inputs["coord_xy_dim"]
        directions = arc_directions(xy)
        arcs = np.array([arc_length(p) for p in xy])
        length = arcs[:, -1]
        d_length = np.array([arc_partials(d, self.n_xy - 1) for d in directions])

        def position(i, point):
            """Relative position of a point of the profile and its derivatives by the coordinates."""
            s = arcs[i, point] / length[i]
            return s, (arc_partials(directions[i], point) - s * d_length[i]) / length[i]

        for of, side in (("web_start_nd", 1), ("web_end_nd", 2)):
            d_xy = np.zeros((self.n_webs,) + xy.shape)
            for j in range(self.n_webs):
                for i in range(n):
                    point = self.nearest_point(xy[i], inputs["web_rotation"][j], inputs["web_offset_adjusted"][j, i], side)
                    d_xy[j, i] = position(i, point)[1]
            partials[of, "coord_xy_dim"] = d_xy.ravel()

        # Values and derivatives of the start and the end of the layers, in this order along the first axis
        k, width = self.n_layers, inputs["layer_width_adjusted"]
        value = np.zeros((2, k, n))
        d_xy = np.zeros((2, k) + xy.shape)
        d_yaml, d_width = np.zeros((2, 2, k, k, n)), np.zeros((2, k, k, n))  # by the values of the other layers, second to last
        for j, build in enumerate(discrete_inputs["build_layer"]):
            if build == 0:
                for e, name in enumerate(("layer_start_nd_yaml", "layer_end_nd_yaml")):
                    value[e, j] = inputs[name][j]
                    d_yaml[e, e, j, j] = 1.0
            elif build in (1, 2, 3, 4, 5):
                # Start and end are position + weight * width / length
                weights = {4: (0.0, 1.0), 5: (-1.0, 0.0)}.get(build, (-0.5, 0.5))
                for i in range(n):
                    if build == 3:
                        point = np.argmin(xy[i, :, 0])
                    elif build == 4:
                        point = 0
                    elif build == 5:
                        point = self.n_xy - 1
                    else:
                        point = self.nearest_point(xy[i], inputs["layer_rotation"][j], inputs["layer_offset_adjusted"][j, i], build)
                    s, d_s = position(i, point)
                    for e, weight in enumerate(weights):
                        value[e, j, i] = s + weight * width[j, i] / length[i]
                        d_xy[e, j, i] = d_s - weight * width[j, i] / length[i] ** 2 * d_length[i]
                        d_width[e, j, j, i] = weight / length[i]
            elif build == 6:
                for e, name in enumerate(("index_layer_start", "index_layer_end")):
                    other = int(discrete_inputs[name][j])
                    value[e, j], d_xy[e, j] = value[1 - e, other], d_xy[1 - e, other]
                    d_yaml[e, :, j], d_width[e, j] = d_yaml[1 - e, :, other], d_width[1 - e, other]

        inside = (value >= 0.0) & (value <= 1.0)
        for e, of in enumerate(("layer_start_nd", "layer_end_nd")):
            partials[of, "coord_xy_dim"] = (d_xy[e] * inside[e][:, :, np.newaxis, np.newaxis]).ravel()
            free = inside[e][:, np.newaxis, :]
            partials[of, "layer_start_nd_yaml"] = (d_yaml[e, 0] * free).ravel()
            partials[of, "layer_end_nd_yaml"] = (d_yaml[e, 1] * free).ravel()
            partials[of, "layer_width_adjusted"] = (d_width[e] * free).ravel()


class Hub(om.Group):
    # Openmdao group with the hub data coming from the input yaml file.
    def initialize(self):
        self.options.declare("flags")

    def setup(self):
        ivc = self.add_subsystem("hub_indep_vars", om.IndepVarComp(), promotes=["*"])

        ivc.add_output(
            "cone",
            val=0.0,
            units="deg",
            desc="Cone angle of the rotor. It defines the angle between the rotor plane and the blade pitch axis. A standard machine has positive values.",
        )
        # ivc.add_output('drag_coeff',   val=0.0,                desc='Drag coefficient to estimate the aerodynamic forces generated by the hub.') # GB: this doesn't connect to anything
        ivc.add_output("diameter", val=0.0, units="m")

        exec_comp = om.ExecComp(
            "radius = 0.5 * diameter",
            units="m",
            radius={
                "desc": "Radius of the hub. It defines the distance of the blade root from the rotor center along the coned line."
            },
        )
        self.add_subsystem("compute_radius", exec_comp, promotes=["*"])

        if self.options["flags"]["hub"]:
            ivc.add_output("flange_t2shell_t", val=0.0)
            ivc.add_output("flange_OD2hub_D", val=0.0)
            ivc.add_output("flange_ID2flange_OD", val=0.0)
            ivc.add_output("hub_stress_concentration", val=0.0)
            ivc.add_discrete_output("n_front_brackets", val=0)
            ivc.add_discrete_output("n_rear_brackets", val=0)
            ivc.add_output("clearance_hub_spinner", val=0.0, units="m")
            ivc.add_output("spin_hole_incr", val=0.0)
            ivc.add_output("pitch_system_scaling_factor", val=0.54)
            ivc.add_output("hub_in2out_circ", val=1.2)
            ivc.add_discrete_output("hub_material", val="steel")
            ivc.add_discrete_output("spinner_material", val="carbon")
            ivc.add_output("hub_shell_mass_user", val=0.0, units="kg")
            ivc.add_output("spinner_mass_user", val=0.0, units="kg")
            ivc.add_output("pitch_system_mass_user", val=0.0, units="kg")
            ivc.add_output("hub_system_mass_user", val=0, units="kg")
            ivc.add_output("hub_system_I_user", val=np.zeros(6), units="kg*m**2")
            ivc.add_output("hub_system_cm_user", val=0.0, units="m")


class Drivetrain(om.Group):
    # Openmdao group with the hub data coming from the input yaml file.
    def initialize(self):
        self.options.declare("flags")
        self.options.declare("direct_drive")

    def setup(self):
        ivc = self.add_subsystem("nac_indep_vars", om.IndepVarComp(), promotes=["*"])

        # Common direct and geared
        ivc.add_output(
            "uptilt", val=0.0, units="deg", desc="Shaft uptilt angle. A standard machine has positive values."
        )
        ivc.add_output(
            "distance_tt_hub", val=0.0, units="m", desc="Vertical distance from tower top plane to hub flange"
        )
        ivc.add_output("overhang", val=0.0, units="m", desc="Horizontal distance from tower top edge to hub flange")
        ivc.add_output("gearbox_efficiency", val=1.0, desc="Efficiency of the gearbox. Set to 1.0 for direct-drive")
        ivc.add_output("gearbox_mass_user", val=0.0, units="kg", desc="User override of gearbox mass.")
        ivc.add_output(
            "gearbox_radius_user",
            val=0.0,
            units="m",
            desc="User override of gearbox radius (only used if gearbox_mass_user is > 0).",
        )
        ivc.add_output(
            "gearbox_length_user",
            val=0.0,
            units="m",
            desc="User override of gearbox length (only used if gearbox_mass_user is > 0).",
        )
        ivc.add_output("gear_ratio", val=1.0, desc="Total gear ratio of drivetrain (use 1.0 for direct)")

        if self.options["flags"]["drivetrain"]:
            ivc.add_output(
                "distance_hub_mb", val=0.0, units="m", desc="Distance from hub flange to first main bearing along shaft"
            )
            ivc.add_output(
                "distance_mb_mb", val=0.0, units="m", desc="Distance from first to second main bearing along shaft"
            )
            ivc.add_output("lss_diameter", val=np.zeros(2), units="m", desc="Diameter of low speed shaft")
            ivc.add_output("lss_wall_thickness", val=np.zeros(2), units="m", desc="Thickness of low speed shaft")
            ivc.add_output("lss_mass_user", val=0.0, units="kg", desc="User override of low speed shaft mass.")
            ivc.add_output("damping_ratio", val=0.0, desc="Damping ratio for the drivetrain system")
            ivc.add_output(
                "brake_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of brake mass with this value",
            )
            ivc.add_output(
                "hvac_mass_coeff",
                val=0.025,
                units="kg/kW/m",
                desc="Regression-based scaling coefficient on machine rating to get HVAC system mass",
            )
            ivc.add_output(
                "converter_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of converter mass with this value",
            )
            ivc.add_output(
                "transformer_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of transformer mass with this value",
            )
            ivc.add_output(
                "platform_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of platform mass with this value",
            )
            ivc.add_output(
                "cover_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of cover mass with this value",
            )
            ivc.add_output(
                "mb1_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of first main bearing mass with this value",
            )
            ivc.add_output(
                "mb2_mass_user",
                val=0.0,
                units="kg",
                desc="Override regular regression-based calculation of second main bearing mass with this value",
            )
            ivc.add_discrete_output("mb1Type", val="CARB", desc="Type of main bearing: CARB / CRB / SRB / TRB")
            ivc.add_discrete_output("mb2Type", val="SRB", desc="Type of main bearing: CARB / CRB / SRB / TRB")
            ivc.add_discrete_output(
                "uptower", val=True, desc="If power electronics are located uptower (True) or at tower base (False)"
            )
            ivc.add_discrete_output(
                "lss_material", val="steel", desc="Material name identifier for the low speed shaft"
            )
            ivc.add_discrete_output(
                "hss_material", val="steel", desc="Material name identifier for the high speed shaft"
            )
            ivc.add_discrete_output("bedplate_material", val="steel", desc="Material name identifier for the bedplate")
            ivc.add_output(
                "bedplate_mass_user",
                val=0.0,
                units="kg",
                desc="Override bottom-up calculation of bedplate mass with this value",
            )

            if self.options["direct_drive"]:
                # Direct only
                ivc.add_output(
                    "nose_diameter",
                    val=np.zeros(2),
                    units="m",
                    desc="Diameter of nose (also called turret or spindle)",
                )
                ivc.add_output(
                    "nose_wall_thickness",
                    val=np.zeros(2),
                    units="m",
                    desc="Thickness of nose (also called turret or spindle)",
                )
                ivc.add_output(
                    "bedplate_wall_thickness",
                    val=np.zeros(4),
                    units="m",
                    desc="Thickness of hollow elliptical bedplate",
                )
            else:
                # Geared only
                ivc.add_output("hss_length", val=0.0, units="m", desc="Length of high speed shaft")
                ivc.add_output("hss_diameter", val=np.zeros(2), units="m", desc="Diameter of high speed shaft")
                ivc.add_output(
                    "hss_wall_thickness", val=np.zeros(2), units="m", desc="Wall thickness of high speed shaft"
                )
                ivc.add_output("hss_mass_user", val=0.0, units="kg", desc="User override of high speed shaft mass.")
                ivc.add_output("bedplate_flange_width", val=0.0, units="m", desc="Bedplate I-beam flange width")
                ivc.add_output("bedplate_flange_thickness", val=0.0, units="m", desc="Bedplate I-beam flange thickness")
                ivc.add_output("bedplate_web_thickness", val=0.0, units="m", desc="Bedplate I-beam web thickness")
                ivc.add_discrete_output(
                    "gear_configuration",
                    val="eep",
                    desc="3-letter string of Es or Ps to denote epicyclic or parallel gear configuration",
                )
                ivc.add_discrete_output(
                    "planet_numbers", val=[3, 3, 0], desc="Number of planets for epicyclic stages (use 0 for parallel)"
                )

            ivc.add_output("yaw_system_mass_user", 0.0, units="kg")
            ivc.add_output("above_yaw_mass_user", 0.0, units="kg")
            ivc.add_output("above_yaw_cm_user", np.zeros(3), units="m")
            ivc.add_output("above_yaw_I_user", np.zeros(6), units="kg*m**2")
            # ivc.add_output("above_yaw_I_TT_user", np.zeros(6), units="kg*m**2")
            ivc.add_output("drivetrain_spring_constant_user", val=0, units="N*m/rad")
            ivc.add_output("drivetrain_damping_coefficient_user", val=0, units="N*m*s/rad")


class Generator(om.Group):
    # Openmdao group with the hub data coming from the input yaml file.
    def initialize(self):
        self.options.declare("flags")
        self.options.declare("gentype")
        self.options.declare("n_pc")

    def setup(self):
        ivc = self.add_subsystem("gen_indep_vars", om.IndepVarComp(), promotes=["*"])

        # Generator inputs
        ivc.add_output("L_generator", val=0.0, units="m", desc="Generator length along shaft")
        ivc.add_output("generator_mass_user", val=0.0, units="kg")
        ivc.add_output("generator_rotor_I_user", val=np.zeros(3), units="kg*m**2")

        if not self.options["flags"]["generator"]:
            # If using simple (regression) generator scaling, this is an optional input to override default values
            n_pc = self.options["n_pc"]
            ivc.add_output("generator_radius_user", val=0.0, units="m")
            ivc.add_output("generator_efficiency_user", val=np.zeros((n_pc, 2)))
        else:
            ivc.add_output("B_r", val=1.2, units="T")
            ivc.add_output("P_Fe0e", val=1.0, units="W/kg")
            ivc.add_output("P_Fe0h", val=4.0, units="W/kg")
            ivc.add_output("S_N", val=-0.002)
            ivc.add_output("alpha_p", val=0.5 * np.pi * 0.7)
            ivc.add_output("b_r_tau_r", val=0.45)
            ivc.add_output("b_ro", val=0.004, units="m")
            ivc.add_output("b_s_tau_s", val=0.45)
            ivc.add_output("b_so", val=0.004, units="m")
            ivc.add_output("cofi", val=0.85)
            ivc.add_output("freq", val=60, units="Hz")
            ivc.add_output("h_i", val=0.001, units="m")
            ivc.add_output("h_sy0", val=0.0)
            ivc.add_output("h_w", val=0.005, units="m")
            ivc.add_output("k_fes", val=0.9)
            ivc.add_output("k_fillr", val=0.7)
            ivc.add_output("k_fills", val=0.65)
            ivc.add_output("k_s", val=0.2)
            ivc.add_discrete_output("m", val=3)
            ivc.add_output("mu_0", val=np.pi * 4e-7, units="m*kg/s**2/A**2")
            ivc.add_output("mu_r", val=1.06, units="m*kg/s**2/A**2")
            ivc.add_output("p", val=3.0)
            ivc.add_output("phi", val=90, units="deg")
            ivc.add_discrete_output("q1", val=6)
            ivc.add_discrete_output("q2", val=4)
            ivc.add_output("ratio_mw2pp", val=0.7)
            ivc.add_output("resist_Cu", val=1.8e-8 * 1.4, units="ohm/m")
            ivc.add_output("sigma", val=40e3, units="Pa")
            ivc.add_output("y_tau_p", val=1.0)
            ivc.add_output("y_tau_pr", val=10.0 / 12)

            ivc.add_output("I_0", val=0.0, units="A")
            ivc.add_output("d_r", val=0.0, units="m")
            ivc.add_output("h_m", val=0.0, units="m")
            ivc.add_output("h_0", val=0.0, units="m")
            ivc.add_output("h_s", val=0.0, units="m")
            ivc.add_output("len_s", val=0.0, units="m")
            ivc.add_output("n_r", val=0.0)
            ivc.add_output("rad_ag", val=0.0, units="m")
            ivc.add_output("t_wr", val=0.0, units="m")

            ivc.add_output("n_s", val=0.0)
            ivc.add_output("b_st", val=0.0, units="m")
            ivc.add_output("d_s", val=0.0, units="m")
            ivc.add_output("t_ws", val=0.0, units="m")

            ivc.add_output("rho_Copper", val=0.0, units="kg*m**-3")
            ivc.add_output("rho_Fe", val=0.0, units="kg*m**-3")
            ivc.add_output("rho_Fes", val=0.0, units="kg*m**-3")
            ivc.add_output("rho_PM", val=0.0, units="kg*m**-3")

            ivc.add_output("C_Cu", val=0.0, units="USD/kg")
            ivc.add_output("C_Fe", val=0.0, units="USD/kg")
            ivc.add_output("C_Fes", val=0.0, units="USD/kg")
            ivc.add_output("C_PM", val=0.0, units="USD/kg")

            if self.options["gentype"] in ["pmsg_outer"]:
                ivc.add_output("N_c", 0.0)
                ivc.add_output("b", 0.0)
                ivc.add_output("c", 0.0)
                ivc.add_output("E_p", 0.0, units="V")
                ivc.add_output("h_yr", val=0.0, units="m")
                ivc.add_output("h_ys", val=0.0, units="m")
                ivc.add_output("h_sr", 0.0, units="m", desc="Structural Mass")
                ivc.add_output("h_ss", 0.0, units="m")
                ivc.add_output("t_r", 0.0, units="m")
                ivc.add_output("t_s", 0.0, units="m")

                ivc.add_output("u_allow_pcent", 0.0)
                ivc.add_output("y_allow_pcent", 0.0)
                ivc.add_output("z_allow_deg", 0.0, units="deg")
                ivc.add_output("B_tmax", 0.0, units="T")

            if self.options["gentype"] in ["eesg", "pmsg_arms", "pmsg_disc"]:
                ivc.add_output("tau_p", val=0.0, units="m")
                ivc.add_output("h_ys", val=0.0, units="m")
                ivc.add_output("h_yr", val=0.0, units="m")
                ivc.add_output("b_arm", val=0.0, units="m")

            elif self.options["gentype"] in ["scig", "dfig"]:
                ivc.add_output("B_symax", val=0.0, units="T")
                ivc.add_output("S_Nmax", val=-0.2)


class Compute_Grid(ExplicitComponent):
    """
    Compute the non-dimensional grid for a tower or monopile.

    Using the dimensional `ref_axis` array, this component computes the
    non-dimensional grid, height (vertical distance) and length (curve distance)
    of a tower or monopile.
    """

    def initialize(self):
        self.options.declare("n_height")

    def setup(self):
        n_height = self.options["n_height"]

        self.add_input(
            "ref_axis",
            val=np.zeros((n_height, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the tower reference axis. The coordinate system is the global coordinate system of OpenFAST: it is placed at tower base with x pointing downwind, y pointing on the side and z pointing vertically upwards. A standard tower configuration will have zero x and y values and positive z values.",
        )

        self.add_output(
            "s",
            val=np.zeros(n_height),
            desc="1D array of the non-dimensional grid defined along the tower axis (0-tower base, 1-tower top)",
        )
        self.add_output("height", val=0.0, units="m", desc="Scalar of the tower height computed along the z axis.")
        self.add_output(
            "length",
            val=0.0,
            units="m",
            desc="Scalar of the tower length computed along its curved axis. A standard straight tower will be as high as long.",
        )
        self.add_output(
            "foundation_height",
            val=0.0,
            units="m",
            desc="Foundation height in respect to the ground level.",
        )

    def compute(self, inputs, outputs):
        # Compute tower height and tower length (a straight tower will be high as long)
        outputs["foundation_height"] = inputs["ref_axis"][0, 2]
        outputs["height"] = inputs["ref_axis"][-1, 2] - inputs["ref_axis"][0, 2]
        myarc = arc_length(inputs["ref_axis"])
        outputs["length"] = myarc[-1]

        if myarc[-1] > 0.0:
            outputs["s"] = myarc / myarc[-1]

    def setup_partials(self):
        n = self.options["n_height"]
        self.declare_partials("foundation_height", "ref_axis", rows=[0], cols=[2], val=1.0)
        self.declare_partials("height", "ref_axis", rows=[0, 0], cols=[2, 3 * n - 1], val=[-1.0, 1.0])
        self.declare_partials(["length", "s"], "ref_axis")

    def compute_partials(self, inputs, partials):
        n = self.options["n_height"]
        directions = arc_directions(inputs["ref_axis"])
        arcs = arc_length(inputs["ref_axis"])
        d_arcs = np.array([arc_partials(directions, i).ravel() for i in range(n)])
        partials["length", "ref_axis"] = d_arcs[-1]
        if arcs[-1] > 0.0:
            partials["s", "ref_axis"] = (d_arcs - np.outer(arcs / arcs[-1], d_arcs[-1])) / arcs[-1]


class Monopile(om.Group):
    def initialize(self):
        self.options.declare("fixedbottomse_options")

    def setup(self):
        fixedbottomse_options = self.options["fixedbottomse_options"]
        n_height = fixedbottomse_options["n_height"]
        n_layers = fixedbottomse_options["n_layers"]

        ivc = self.add_subsystem("monopile_indep_vars", om.IndepVarComp(), promotes=["*"])
        ivc.add_output(
            "diameter",
            val=np.zeros(n_height),
            units="m",
            desc="1D array of the outer diameter values defined along the tower axis.",
        )
        ivc.add_discrete_output(
            "layer_name",
            val=n_layers * [""],
            desc="1D array of the names of the layers modeled in the tower structure.",
        )
        ivc.add_discrete_output(
            "layer_mat",
            val=n_layers * [""],
            desc="1D array of the names of the materials of each layer modeled in the tower structure.",
        )
        ivc.add_output(
            "layer_thickness",
            val=np.zeros((n_layers, n_height)),
            units="m",
            desc="2D array of the thickness of the layers of the tower structure. The first dimension represents each layer, the second dimension represents each piecewise-constant entry of the tower sections.",
        )
        ivc.add_output(
            "outfitting_factor", val=0.0, desc="Multiplier that accounts for secondary structure mass inside of tower"
        )
        ivc.add_output("transition_piece_mass", val=0.0, units="kg", desc="point mass of transition piece")
        ivc.add_output("transition_piece_cost", val=0.0, units="USD", desc="cost of transition piece")
        ivc.add_output("gravity_foundation_mass", val=0.0, units="kg", desc="extra mass of gravity foundation")
        ivc.add_output(
            "monopile_mass_user",
            val=0.0,
            units="kg",
            desc="Override bottom-up calculation of total monopile mass with this value",
        )

        self.add_subsystem("compute_monopile_grid", Compute_Grid(n_height=n_height), promotes=["*"])


class Jacket(om.Group):
    def initialize(self):
        self.options.declare("fixedbottomse_options")

    def setup(self):
        fixedbottomse_options = self.options["fixedbottomse_options"]
        n_bays = fixedbottomse_options["n_bays"]
        n_legs = fixedbottomse_options["n_legs"]

        ivc = self.add_subsystem("jacket_indep_vars", om.IndepVarComp(), promotes=["*"])
        ivc.add_output(
            "foot_head_ratio",
            val=1.5,
            desc="Ratio of radius of foot (bottom) of jacket to head.",
        )
        ivc.add_output(
            "r_head",
            val=0.0,
            units="m",
            desc="Radius of head (top) of jacket, in meters.",
        )
        ivc.add_output(
            "height",
            val=0.0,
            units="m",
            desc="Overall jacket height, meters.",
        )
        ivc.add_output(
            "leg_diameter",
            val=0.0,
            units="m",
            desc="Leg diameter, meters. Constant throughout each leg.",
        )
        ivc.add_output(
            "leg_thickness",
            val=0.0,
            units="m",
            desc="Leg thickness, meters. Constant throughout each leg.",
        )
        ivc.add_output(
            "brace_diameters",
            val=np.zeros((n_bays)),
            units="m",
            desc="Brace diameter, meters. Array starts at the bottom of the jacket.",
        )
        ivc.add_output(
            "brace_thicknesses",
            val=np.zeros((n_bays)),
            units="m",
            desc="Brace thickness, meters. Array starts at the bottom of the jacket.",
        )
        ivc.add_output(
            "bay_spacing",
            val=np.zeros((n_bays + 1)),
            desc="Bay nodal spacing. Array starts at the bottom of the jacket.",
        )
        ivc.add_output(
            "outfitting_factor", val=0.0, desc="Multiplier that accounts for secondary structure mass inside of jacket"
        )
        ivc.add_output("transition_piece_mass", val=0.0, units="kg", desc="point mass of transition piece")
        ivc.add_output("transition_piece_cost", val=0.0, units="USD", desc="cost of transition piece")
        ivc.add_output("gravity_foundation_mass", val=0.0, units="kg", desc="extra mass of gravity foundation")
        ivc.add_output(
            "jacket_mass_user",
            val=0.0,
            units="kg",
            desc="Override bottom-up calculation of total jacket mass with this value",
        )


class Floating(om.Group):
    def initialize(self):
        self.options.declare("floating_init_options")
        self.options.declare("opt_options")

    def setup(self):
        floating_init_options = self.options["floating_init_options"]
        float_opt = self.options["opt_options"]["design_variables"]["floating"]
        n_joints = floating_init_options["joints"]["n_joints"]
        n_members = floating_init_options["members"]["n_members"]

        jivc = self.add_subsystem("joints", om.IndepVarComp(), promotes=["*"])
        jivc.add_output("location_in", val=np.zeros((n_joints, 3)), units="m")
        jivc.add_output("transition_node", val=np.zeros(3), units="m")
        jivc.add_output("transition_piece_mass", val=0.0, units="kg", desc="point mass of transition piece")
        jivc.add_output("transition_piece_cost", val=0.0, units="USD", desc="cost of transition piece")

        # Rigid body IVCs
        if floating_init_options["rigid_bodies"]["n_bodies"] > 0:
            rb_ivc = self.add_subsystem("rigid_bodies", om.IndepVarComp(), promotes=["*"])
        for k in range(floating_init_options["rigid_bodies"]["n_bodies"]):
            rb_ivc.add_output(f"rigid_body_{k}_node", val=np.zeros(3), units="m", desc="location of rigid body")
            rb_ivc.add_output(f"rigid_body_{k}_mass", val=0.0, units="kg", desc="point mass of rigid body")
            rb_ivc.add_output(f"rigid_body_{k}_inertia", val=np.zeros(3), units="kg*m**2", desc="inertia of rigid body")

        # Additions for optimizing individual nodes or multiple nodes concurrently
        self.add_subsystem("nodedv", NodeDVs(options=floating_init_options["joints"]), promotes=["*"])
        for k in range(len(floating_init_options["joints"]["design_variable_data"])):
            jivc.add_output(f"jointdv_{k}", val=0.0, units="m")

        # Members added in groups to allow for symmetry
        member_link_data = floating_init_options["members"]["linked_members"]
        for k in range(len(member_link_data)):
            name_member = member_link_data[k][0]
            memidx = floating_init_options["members"]["name"].index(name_member)
            n_geom = floating_init_options["members"]["n_geom"][memidx]
            n_height = floating_init_options["members"]["n_height"][memidx]
            n_layers = floating_init_options["members"]["n_layers"][memidx]
            n_ballasts = floating_init_options["members"]["n_ballasts"][memidx]
            n_bulkheads = floating_init_options["members"]["n_bulkheads"][memidx]
            n_axial_joints = floating_init_options["members"]["n_axial_joints"][memidx]

            ivc = self.add_subsystem(f"memgrp{k}", om.IndepVarComp())
            ivc.add_output("s_in", val=np.zeros(n_geom))
            ivc.add_output("s", val=np.zeros(n_height))

            member_shape_assigned = False
            for i, kgrp in enumerate(float_opt["members"]["groups"]):
                memname = kgrp["names"][0]
                idx = floating_init_options["members"]["name2idx"][memname]
                if idx == k:
                    if "diameter" in float_opt["members"]["groups"][i]:
                        if float_opt["members"]["groups"][i]["diameter"]["constant"]:
                            ivc.add_output("outer_diameter_in", val=0.0, units="m")
                        else:
                            ivc.add_output("outer_diameter_in", val=np.zeros(n_geom), units="m")
                        ivc.add_output("ca_usr_geom", val=-1.0 * np.ones(n_geom))
                        ivc.add_output("cd_usr_geom", val=-1.0 * np.ones(n_geom))
                        member_shape_assigned = True
                    if "side_length_a" in float_opt["members"]["groups"][i]:
                        if float_opt["members"]["groups"][i]["side_length_a"]["constant"]:
                            ivc.add_output("side_length_a_in", val=0.0, units="m")
                        else:
                            ivc.add_output("side_length_a_in", val=np.zeros(n_geom), units="m")
                        member_shape_assigned = True
                        ivc.add_output("ca_usr_geom", val=-1.0 * np.ones(n_geom))
                        ivc.add_output("cd_usr_geom", val=-1.0 * np.ones(n_geom))
                    if "side_length_b" in float_opt["members"]["groups"][i]:
                        if float_opt["members"]["groups"][i]["side_length_b"]["constant"]:
                            ivc.add_output("side_length_b_in", val=0.0, units="m")
                        else:
                            ivc.add_output("side_length_b_in", val=np.zeros(n_geom), units="m")
                        ivc.add_output("cay_usr_geom", val=-1.0 * np.ones(n_geom))
                        ivc.add_output("cdy_usr_geom", val=-1.0 * np.ones(n_geom))
                        member_shape_assigned = True

            if not member_shape_assigned:
                # Use the memidx to query the correct member_shape
                if floating_init_options["members"]["outer_shape"][memidx] == "circular":
                    ivc.add_output("outer_diameter_in", val=np.zeros(n_geom), units="m")
                    ivc.add_output("ca_usr_geom", val=-1.0 * np.ones(n_geom))
                    ivc.add_output("cd_usr_geom", val=-1.0 * np.ones(n_geom))
                elif floating_init_options["members"]["outer_shape"][memidx] == "rectangular":
                    ivc.add_output("side_length_a_in", val=np.zeros(n_geom), units="m")
                    ivc.add_output("side_length_b_in", val=np.zeros(n_geom), units="m")
                    ivc.add_output("ca_usr_geom", val=-1.0 * np.ones(n_geom))
                    ivc.add_output("cd_usr_geom", val=-1.0 * np.ones(n_geom))
                    ivc.add_output("cay_usr_geom", val=-1.0 * np.ones(n_geom))
                    ivc.add_output("cdy_usr_geom", val=-1.0 * np.ones(n_geom))

            ivc.add_discrete_output("layer_materials", val=[""] * n_layers)
            ivc.add_output("layer_thickness_in", val=np.zeros((n_layers, n_geom)), units="m")
            ivc.add_output("bulkhead_grid", val=np.zeros(n_bulkheads))
            ivc.add_output("bulkhead_thickness", val=np.zeros(n_bulkheads), units="m")
            ivc.add_output("ballast_grid", val=np.zeros((n_ballasts, 2)))
            ivc.add_output("ballast_volume", val=np.zeros(n_ballasts), units="m**3")
            ivc.add_discrete_output("ballast_materials", val=[""] * n_ballasts)
            ivc.add_output("grid_axial_joints", val=np.zeros(n_axial_joints))
            ivc.add_output("outfitting_factor", 0.0)
            ivc.add_output("ring_stiffener_web_height", 0.0, units="m")
            ivc.add_output("ring_stiffener_web_thickness", 0.0, units="m")
            ivc.add_output("ring_stiffener_flange_width", 0.0, units="m")
            ivc.add_output("ring_stiffener_flange_thickness", 0.0, units="m")
            ivc.add_output("ring_stiffener_spacing", 0.0)
            ivc.add_output("axial_stiffener_web_height", 0.0, units="m")
            ivc.add_output("axial_stiffener_web_thickness", 0.0, units="m")
            ivc.add_output("axial_stiffener_flange_width", 0.0, units="m")
            ivc.add_output("axial_stiffener_flange_thickness", 0.0, units="m")
            ivc.add_output("axial_stiffener_spacing", 0.0, units="deg")
            ivc.add_output(
                "member_mass_user",
                0.0,
                units="kg",
                desc="Override bottom-up calculation of total member mass with this value",
            )

            # Use the memidx to query the correct member_shape
            self.add_subsystem(
                f"memgrid{k}",
                MemberGrid(
                    n_height=n_height,
                    n_geom=n_geom,
                    n_layers=n_layers,
                    member_shape=floating_init_options["members"]["outer_shape"][memidx],
                ),
            )
            self.connect(f"memgrp{k}.s_in", f"memgrid{k}.s_in")
            self.connect(f"memgrp{k}.s", f"memgrid{k}.s_grid")
            # Here looping all dv member groups
            if floating_init_options["members"]["outer_shape"][memidx] == "circular":
                self.connect(f"memgrp{k}.outer_diameter_in", f"memgrid{k}.outer_diameter_in")
                self.connect(f"memgrp{k}.ca_usr_geom", f"memgrid{k}.ca_usr_geom")
                self.connect(f"memgrp{k}.cd_usr_geom", f"memgrid{k}.cd_usr_geom")
            elif floating_init_options["members"]["outer_shape"][memidx] == "rectangular":
                self.connect(f"memgrp{k}.side_length_a_in", f"memgrid{k}.side_length_a_in")
                self.connect(f"memgrp{k}.side_length_b_in", f"memgrid{k}.side_length_b_in")
                self.connect(f"memgrp{k}.ca_usr_geom", f"memgrid{k}.ca_usr_geom")
                self.connect(f"memgrp{k}.cd_usr_geom", f"memgrid{k}.cd_usr_geom")
                self.connect(f"memgrp{k}.cay_usr_geom", f"memgrid{k}.cay_usr_geom")
                self.connect(f"memgrp{k}.cdy_usr_geom", f"memgrid{k}.cdy_usr_geom")

            self.connect(f"memgrp{k}.layer_thickness_in", f"memgrid{k}.layer_thickness_in")

        self.add_subsystem("alljoints", AggregateJoints(floating_init_options=floating_init_options), promotes=["*"])

        for i in range(n_members):
            name_member = floating_init_options["members"]["name"][i]
            idx = floating_init_options["members"]["name2idx"][name_member]
            self.connect(f"memgrp{idx}.grid_axial_joints", f"member{i}_{name_member}:grid_axial_joints")
            if floating_init_options["members"]["outer_shape"][i] == "circular":
                self.connect(f"memgrid{idx}.outer_diameter", f"member{i}_{name_member}:outer_diameter")
            elif floating_init_options["members"]["outer_shape"][i] == "rectangular":
                # TODO: AggregatedJoints hasn't included rectangular yet, so no connection now
                print("WARNING: AggregatedJoints hasn't included rectangular yet")
                # self.connect(f"memgrid{idx}.side_length_a", f"member{i}_{name_member}:side_length_a")
                # self.connect(f"memgrid{idx}.side_length_b", f"member{i}_{name_member}:side_length_b")
            self.connect(f"memgrp{idx}.s", f"member{i}_{name_member}:s")


# Component that links certain nodes together in a specific dimension for optimization
class NodeDVs(ExplicitComponent):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        n_joints = opt["n_joints"]
        self.add_input("location_in", val=np.zeros((n_joints, 3)), units="m")

        for k in range(len(opt["design_variable_data"])):
            self.add_input(f"jointdv_{k}", val=0.0, units="m")

        self.add_output("location", val=np.zeros((n_joints, 3)), units="m")

    def compute(self, inputs, outputs):
        opt = self.options["options"]

        xyz = inputs["location_in"].copy()
        for i, linked_node_dict in enumerate(opt["design_variable_data"]):
            idx = linked_node_dict["indices"]
            dim = linked_node_dict["dimension"]
            xyz[idx, dim] = inputs[f"jointdv_{i}"]

        outputs["location"] = xyz

    def setup_partials(self):
        opt = self.options["options"]
        n = 3 * opt["n_joints"]
        source = np.full(n, -1, dtype=int).reshape((-1, 3))  # the last design variable that sets a coordinate
        for i, linked_node_dict in enumerate(opt["design_variable_data"]):
            source[linked_node_dict["indices"], linked_node_dict["dimension"]] = i
        free = np.flatnonzero(source < 0)
        if len(free) > 0:
            self.declare_partials("location", "location_in", rows=free, cols=free, val=1.0)
        for i in np.unique(source[source >= 0]):
            rows = np.flatnonzero(source == i)
            self.declare_partials("location", f"jointdv_{i}", rows=rows, cols=np.zeros(len(rows), dtype=int), val=1.0)


# Component that interpolates the diameter/thickness nodes to all of the other points needed in the member discretization
# TODO: This can be cleaned by generalizing the variables, set variables as options and loop all required variables to interpolate
class MemberGrid(ExplicitComponent):
    def initialize(self):
        self.options.declare("n_layers")
        self.options.declare("n_height")
        self.options.declare("n_geom")
        self.options.declare("member_shape")

    def setup(self):
        n_layers = self.options["n_layers"]
        n_height = self.options["n_height"]
        n_geom = self.options["n_geom"]
        member_shape = self.options["member_shape"]

        self.add_input("s_in", val=np.zeros(n_geom))
        self.add_input("s_grid", val=np.zeros(n_height))
        if member_shape == "circular":
            self.add_input("outer_diameter_in", shape_by_conn=True, units="m")
            self.add_input("ca_usr_geom", shape_by_conn=True)
            self.add_input("cd_usr_geom", shape_by_conn=True)
        elif member_shape == "rectangular":
            self.add_input("side_length_a_in", shape_by_conn=True, units="m")
            self.add_input("side_length_b_in", shape_by_conn=True, units="m")
            self.add_input("ca_usr_geom", shape_by_conn=True)
            self.add_input("cd_usr_geom", shape_by_conn=True)
            self.add_input("cay_usr_geom", shape_by_conn=True)
            self.add_input("cdy_usr_geom", shape_by_conn=True)

        self.add_input("layer_thickness_in", val=np.zeros((n_layers, n_geom)), units="m")

        if member_shape == "circular":
            self.add_output("outer_diameter", val=np.zeros(n_height), units="m")
            self.add_output("ca_usr_grid", val=-1.0 * np.ones(n_height))
            self.add_output("cd_usr_grid", val=-1.0 * np.ones(n_height))
        elif member_shape == "rectangular":
            self.add_output("side_length_a", val=np.zeros(n_height), units="m")
            self.add_output("side_length_b", val=np.zeros(n_height), units="m")
            self.add_output("ca_usr_grid", val=-1.0 * np.ones(n_height))
            self.add_output("cd_usr_grid", val=-1.0 * np.ones(n_height))
            self.add_output("cay_usr_grid", val=-1.0 * np.ones(n_height))
            self.add_output("cdy_usr_grid", val=-1.0 * np.ones(n_height))

        self.add_output("layer_thickness", val=np.zeros((n_layers, n_height)), units="m")

    def compute(self, inputs, outputs):
        n_layers = self.options["n_layers"]
        member_shape = self.options["member_shape"]

        s_in = inputs["s_in"]
        s_grid = inputs["s_grid"]

        if member_shape == "circular":
            if len(inputs["outer_diameter_in"]) > 1:
                outputs["outer_diameter"] = PchipInterpolator(s_in, inputs["outer_diameter_in"])(s_grid)
            else:
                outputs["outer_diameter"][:] = inputs["outer_diameter_in"]
            outputs["ca_usr_grid"] = PchipInterpolator(s_in, inputs["ca_usr_geom"])(s_grid)
            outputs["cd_usr_grid"] = PchipInterpolator(s_in, inputs["cd_usr_geom"])(s_grid)
        elif member_shape == "rectangular":
            if len(inputs["side_length_a_in"]) > 1:
                outputs["side_length_a"] = PchipInterpolator(s_in, inputs["side_length_a_in"])(s_grid)
                outputs["side_length_b"] = PchipInterpolator(s_in, inputs["side_length_b_in"])(s_grid)
            else:
                outputs["side_length_a"][:] = inputs["side_length_a_in"]
                outputs["side_length_b"][:] = inputs["side_length_b_in"]
            outputs["ca_usr_grid"] = PchipInterpolator(s_in, inputs["ca_usr_geom"])(s_grid)
            outputs["cd_usr_grid"] = PchipInterpolator(s_in, inputs["cd_usr_geom"])(s_grid)
            outputs["cay_usr_grid"] = PchipInterpolator(s_in, inputs["cay_usr_geom"])(s_grid)
            outputs["cdy_usr_grid"] = PchipInterpolator(s_in, inputs["cdy_usr_geom"])(s_grid)

        for k in range(n_layers):
            outputs["layer_thickness"][k, :] = PchipInterpolator(s_in, inputs["layer_thickness_in"][k, :])(s_grid)

    def setup_partials(self):
        n_layers, n_height, n_geom = (self.options[k] for k in ("n_layers", "n_height", "n_geom"))
        grid = np.arange(n_height)
        for of, wrt in self.interpolated():
            self.declare_partials(of, [wrt, "s_in"])
            self.declare_partials(of, "s_grid", rows=grid, cols=grid)
        layer, i, k = [v.ravel() for v in np.meshgrid(np.arange(n_layers), grid, np.arange(n_geom), indexing="ij")]
        rows = layer * n_height + i
        self.declare_partials("layer_thickness", "layer_thickness_in", rows=rows, cols=layer * n_geom + k)
        self.declare_partials("layer_thickness", "s_in", rows=rows, cols=k)
        self.declare_partials("layer_thickness", "s_grid", rows=np.arange(n_layers * n_height), cols=np.tile(grid, n_layers))

    def interpolated(self):
        """Names of the outputs and inputs, without the layers."""
        if self.options["member_shape"] == "circular":
            geometry, coefficients = ["outer_diameter"], ["ca_usr", "cd_usr"]
        else:
            geometry, coefficients = ["side_length_a", "side_length_b"], ["ca_usr", "cd_usr", "cay_usr", "cdy_usr"]
        return [(k, k + "_in") for k in geometry] + [(k + "_grid", k + "_geom") for k in coefficients]

    def compute_partials(self, inputs, partials):
        s_in, s_grid = inputs["s_in"], inputs["s_grid"]
        for of, wrt in self.interpolated():
            if len(inputs[wrt]) > 1:
                _, partials[of, "s_grid"], partials[of, "s_in"], partials[of, wrt] = pchip_partials(s_in, inputs[wrt], s_grid)
            else:
                partials[of, "s_grid"], partials[of, "s_in"], partials[of, wrt] = 0.0, 0.0, 1.0
        _, by_grid, by_s, by_t = pchip_partials(s_in, inputs["layer_thickness_in"].T, s_grid)
        partials["layer_thickness", "s_grid"] = by_grid.T.ravel()
        partials["layer_thickness", "s_in"] = np.moveaxis(by_s, 2, 0).ravel()
        partials["layer_thickness", "layer_thickness_in"] = np.moveaxis(by_t, 2, 0).ravel()


class AggregateJoints(ExplicitComponent):
    def initialize(self):
        self.options.declare("floating_init_options")

    def setup(self):
        floating_init_options = self.options["floating_init_options"]
        n_joints = floating_init_options["joints"]["n_joints"]
        n_joints_tot = len(floating_init_options["joints"]["name2idx"])
        n_members = floating_init_options["members"]["n_members"]

        self.add_input("location", val=np.zeros((n_joints, 3)), units="m")

        for i in range(n_members):
            iname = floating_init_options["members"]["name"][i]
            i_axial_joints = floating_init_options["members"]["n_axial_joints"][i]
            i_grid = len(floating_init_options["members"]["grid_member_" + iname])

            self.add_input(f"member{i}_{iname}:s", val=np.zeros(i_grid))
            self.add_input(f"member{i}_{iname}:outer_diameter", val=np.zeros(i_grid), units="m")
            self.add_input(f"member{i}_{iname}:grid_axial_joints", val=np.zeros(i_axial_joints))

            self.add_output(f"member{i}_{iname}:joint1", val=np.zeros(3), units="m")
            self.add_output(f"member{i}_{iname}:joint2", val=np.zeros(3), units="m")
            self.add_output(f"member{i}_{iname}:height", val=0.0, units="m")
            self.add_output(f"member{i}_{iname}:s_ghost1", val=0.0)
            self.add_output(f"member{i}_{iname}:s_ghost2", val=1.0)

        self.add_output("joints_xyz", val=np.zeros((n_joints_tot, 3)), units="m")

    def compute(self, inputs, outputs):
        # Unpack options
        floating_init_options = self.options["floating_init_options"]
        memopt = floating_init_options["members"]
        n_joints = floating_init_options["joints"]["n_joints"]
        n_members = memopt["n_members"]
        name2idx = floating_init_options["joints"]["name2idx"]
        n_joint_tot = len(name2idx)
        NULL = -9999.0

        # Unpack inputs
        locations = inputs["location"].copy()
        joints_xyz = NULL * np.ones(outputs["joints_xyz"].shape)

        # Handle relative joints
        joint_names = floating_init_options["joints"]["name"]
        for i_joint in range(floating_init_options["joints"]["n_joints"]):
            rel_joint = floating_init_options["joints"]["relative"][i_joint]  # name of joint relative to this joint
            if rel_joint != "origin":  # is a relative joint
                if rel_joint not in joint_names:
                    raise Exception(
                        f"The relative joint {joint_names[i_joint]} is not relative to an existing joint.  Relative joint provided: {rel_joint}"
                    )

                rel_joint_location = locations[name2idx[rel_joint]]
                relative_dimensions = np.array(
                    floating_init_options["joints"]["relative_dims"][i_joint]
                )  # These joints are relative
                locations[i_joint][relative_dimensions] += rel_joint_location[relative_dimensions]
        
        # Handle cylindrical coordinate joints
        icyl = floating_init_options["joints"]["cylindrical"]
        locations_xyz = locations.copy()
        locations_xyz[icyl, 0] = locations[icyl, 0] * np.cos(np.deg2rad(locations[icyl, 1]))
        locations_xyz[icyl, 1] = locations[icyl, 0] * np.sin(np.deg2rad(locations[icyl, 1]))


        joints_xyz[:n_joints, :] = locations_xyz.copy()

        # Initial biggest radius at each node
        node_r = np.zeros(n_joint_tot)
        intersects = np.zeros(n_joint_tot)

        if n_joints + sum(memopt["n_axial_joints"]) > n_joint_tot:
            raise Exception(
                f'WISDEM has detected {n_joints + sum(memopt["n_axial_joints"])}, but only {n_joint_tot} have been defined in the yaml'
            )

        # Now add axial joints
        member_list = list(range(n_members))
        count = n_joints
        while count < n_joint_tot:
            for k in member_list[:]:
                # Get the end joint locations for members and then compute the axial joint loc
                joint1xyz = joints_xyz[name2idx[memopt["joint1"][k]], :]
                joint2xyz = joints_xyz[name2idx[memopt["joint2"][k]], :]

                # Check if we are ready to compute xyz position of axial joints in this member
                if np.all(joint1xyz != NULL) and np.all(joint2xyz != NULL):
                    member_list.remove(k)
                else:
                    continue

                i_axial_joints = memopt["n_axial_joints"][k]
                if i_axial_joints == 0:
                    continue

                iname = memopt["name"][k]
                s = inputs[f"member{k}_{iname}:s"]
                Rk = 0.5 * inputs[f"member{k}_{iname}:outer_diameter"]
                dxyz = joint2xyz - joint1xyz

                for a in range(i_axial_joints):
                    s_axial = inputs[f"member{k}_{iname}:grid_axial_joints"][a]
                    joints_xyz[count, :] = joint1xyz + s_axial * dxyz

                    Ra = PchipInterpolator(s, Rk)(s_axial)
                    node_r[count] = np.maximum(node_r[count], Ra)
                    intersects[count] += 1

                    count += 1

        # Record starting and ending location for each member now.
        # Also log biggest radius at each node intersection to compute ghost nodes
        for k in range(n_members):
            iname = memopt["name"][k]
            joint1id = name2idx[memopt["joint1"][k]]
            joint2id = name2idx[memopt["joint2"][k]]
            joint1xyz = joints_xyz[joint1id, :]
            joint2xyz = joints_xyz[joint2id, :]
            hk = np.sqrt(np.sum((joint2xyz - joint1xyz) ** 2))
            outputs[f"member{k}_{iname}:joint1"] = joint1xyz
            outputs[f"member{k}_{iname}:joint2"] = joint2xyz
            outputs[f"member{k}_{iname}:height"] = hk

            # Largest radius at connection points for this member,
            # Don't check radius and add an intersection if the member is parallel to the one it's connecting to
            # The ghost node calculations pre-suppose that joints join orthogonal members, but if the member is parallel to another, the
            # no_intersect flag should be used.  no_intersect should be used for modeling heave plates
            if not floating_init_options["members"]["no_intersect"][k]:
                Rk = 0.5 * inputs[f"member{k}_{iname}:outer_diameter"]
                node_r[joint1id] = np.maximum(node_r[joint1id], Rk[0])
                node_r[joint2id] = np.maximum(node_r[joint2id], Rk[-1])
                intersects[joint1id] += 1
                intersects[joint2id] += 1

        # Store the ghost node non-dimensional locations
        for k in range(n_members):
            iname = memopt["name"][k]
            joint1id = name2idx[memopt["joint1"][k]]
            joint2id = name2idx[memopt["joint2"][k]]
            hk = outputs[f"member{k}_{iname}:height"]
            Rk = 0.5 * inputs[f"member{k}_{iname}:outer_diameter"]
            s_ghost1 = 0.0
            s_ghost2 = 1.0
            if intersects[joint1id] > 1 and np.real(node_r[joint1id]) > np.real(Rk[0]):
                s_ghost1 = node_r[joint1id] / hk
            if intersects[joint2id] > 1 and np.real(node_r[joint2id]) > np.real(Rk[-1]):
                s_ghost2 = 1.0 - node_r[joint2id] / hk
            outputs[f"member{k}_{iname}:s_ghost1"] = s_ghost1
            outputs[f"member{k}_{iname}:s_ghost2"] = s_ghost2

        # Store outputs
        outputs["joints_xyz"] = joints_xyz

    def axial_joints(self):
        """Index of the joint, index of the member and position in its list for all axial joints, in the order of compute."""
        opt = self.options["floating_init_options"]
        name2idx, memopt = opt["joints"]["name2idx"], opt["members"]
        known, count, out = set(range(opt["joints"]["n_joints"])), opt["joints"]["n_joints"], []
        members = list(range(memopt["n_members"]))
        while count < len(name2idx):
            for k in members[:]:
                if not {name2idx[memopt["joint1"][k]], name2idx[memopt["joint2"][k]]} <= known:
                    continue
                members.remove(k)
                for a in range(memopt["n_axial_joints"][k]):
                    out.append((count, k, a))
                    known.add(count)
                    count += 1
        return out

    def setup_partials(self):
        opt = self.options["floating_init_options"]
        name2idx, memopt = opt["joints"]["name2idx"], opt["members"]
        names = [f"member{k}_{name}" for k, name in enumerate(memopt["name"][: memopt["n_members"]])]
        ends = [[name2idx[memopt[joint][k]] for joint in ("joint1", "joint2")] for k in range(len(names))]

        # Inputs on which the position and the largest radius at the joints depend
        position, radius = [{"location"} for _ in name2idx], [set() for _ in name2idx]
        for i, k, _ in self.axial_joints():
            position[i] = position[ends[k][0]] | position[ends[k][1]] | {names[k] + ":grid_axial_joints"}
            radius[i] |= {names[k] + ":" + v for v in ("s", "outer_diameter", "grid_axial_joints")}
        for k, name in enumerate(names):
            if not memopt["no_intersect"][k]:
                for i in ends[k]:
                    radius[i].add(name + ":outer_diameter")

        self.declare_partials("joints_xyz", sorted(set.union(*position)))
        for name, (i, j) in zip(names, ends):
            self.declare_partials(name + ":joint1", sorted(position[i]))
            self.declare_partials(name + ":joint2", sorted(position[j]))
            self.declare_partials(name + ":height", sorted(position[i] | position[j]))
            self.declare_partials(name + ":s_ghost1", sorted(position[i] | position[j] | radius[i]))
            self.declare_partials(name + ":s_ghost2", sorted(position[i] | position[j] | radius[j]))

    def compute_partials(self, inputs, partials):
        opt = self.options["floating_init_options"]
        name2idx, memopt = opt["joints"]["name2idx"], opt["members"]
        n_joints, n_joint_tot, n_members = opt["joints"]["n_joints"], len(name2idx), memopt["n_members"]
        names = [f"member{k}_{name}" for k, name in enumerate(memopt["name"][:n_members])]
        ends = [[name2idx[memopt[joint][k]] for joint in ("joint1", "joint2")] for k in range(n_members)]

        # Derivatives have all inputs along the last axis
        sizes = [inputs[k].size for k in inputs]
        columns = {k: slice(end - size, end) for k, size, end in zip(inputs, sizes, np.cumsum(sizes))}
        xyz, d_xyz = np.zeros((n_joint_tot, 3)), np.zeros((n_joint_tot, 3, sum(sizes)))
        xyz[:n_joints] = inputs["location"]
        d_xyz[:n_joints, :, columns["location"]] = np.eye(3 * n_joints).reshape(n_joints, 3, -1)
        for i, other in enumerate(opt["joints"]["relative"][:n_joints]):
            if other != "origin":
                dims = np.array(opt["joints"]["relative_dims"][i])
                for v in (xyz, d_xyz):
                    v[i][dims] += v[name2idx[other]][dims]
        for i in np.arange(n_joints)[opt["joints"]["cylindrical"]]:
            r, (cos, sin) = xyz[i, 0], (f(np.deg2rad(xyz[i, 1])) for f in (np.cos, np.sin))
            turn = np.array([[cos, -r * sin * np.pi / 180.0], [sin, r * cos * np.pi / 180.0]])
            xyz[i, :2] = r * cos, r * sin
            d_xyz[i, :2] = turn @ d_xyz[i, :2]

        radius, d_radius, intersects = np.zeros(n_joint_tot), np.zeros((n_joint_tot, sum(sizes))), np.zeros(n_joint_tot)

        def join(i, r, d_r):
            """A member with radius r meets joint i; equal radii share the derivative, as in cnumpy.maximum."""
            if abs(r - radius[i]) <= 1e-14 * min(r, radius[i]):
                d_radius[i] = 0.5 * (d_radius[i] + d_r)
            elif r > radius[i]:
                radius[i], d_radius[i] = r, d_r
            intersects[i] += 1

        for i, k, a in self.axial_joints():
            name, (i1, i2) = names[k], ends[k]
            s_axial = inputs[name + ":grid_axial_joints"][a]
            xyz[i] = xyz[i1] + s_axial * (xyz[i2] - xyz[i1])
            d_xyz[i] = (1.0 - s_axial) * d_xyz[i1] + s_axial * d_xyz[i2]
            d_xyz[i, :, columns[name + ":grid_axial_joints"].start + a] += xyz[i2] - xyz[i1]
            r, by_q, by_s, by_d = pchip_partials(inputs[name + ":s"], inputs[name + ":outer_diameter"], np.array([s_axial]))
            d_r = np.zeros(sum(sizes))
            d_r[columns[name + ":grid_axial_joints"].start + a] = 0.5 * by_q[0]
            d_r[columns[name + ":s"]], d_r[columns[name + ":outer_diameter"]] = 0.5 * by_s[0], 0.5 * by_d[0]
            join(i, 0.5 * r[0], d_r)

        for k, name in enumerate(names):
            if not memopt["no_intersect"][k]:
                for i, end in zip(ends[k], (0, -1)):
                    d_r = np.zeros(sum(sizes))
                    d_r[columns[name + ":outer_diameter"]][end] = 0.5
                    join(i, 0.5 * inputs[name + ":outer_diameter"][end], d_r)

        J = {"joints_xyz": d_xyz.reshape(3 * n_joint_tot, -1)}
        for name, (i1, i2) in zip(names, ends):
            axis = xyz[i2] - xyz[i1]
            height = np.sqrt(np.sum(axis**2))
            J[name + ":joint1"], J[name + ":joint2"] = d_xyz[i1], d_xyz[i2]
            J[name + ":height"] = d_height = axis @ (d_xyz[i2] - d_xyz[i1]) / height
            for ghost, i, end, sign in ((":s_ghost1", i1, 0, 1.0), (":s_ghost2", i2, -1, -1.0)):
                inside = intersects[i] > 1 and radius[i] > 0.5 * inputs[name + ":outer_diameter"][end]
                J[name + ghost] = sign * (d_radius[i] - radius[i] / height * d_height) / height if inside else 0.0 * d_height
        for of, d in J.items():
            for wrt, column in columns.items():
                if (of, wrt) in partials:
                    partials[of, wrt] = d[..., column]


class Mooring(om.Group):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        mooring_init_options = self.options["options"]["mooring"]

        n_nodes = mooring_init_options["n_nodes"]
        n_lines = mooring_init_options["n_lines"]

        n_design = 1 if mooring_init_options["symmetric"] else n_lines

        ivc = self.add_subsystem("mooring", om.IndepVarComp(), promotes=["*"])

        ivc.add_discrete_output("node_names", val=[""] * n_nodes)
        ivc.add_discrete_output("n_lines", val=0)  # Needed for ORBIT
        ivc.add_output("nodes_location", val=np.zeros((n_nodes, 3)), units="m")
        ivc.add_output("nodes_mass", val=np.zeros(n_nodes), units="kg")
        ivc.add_output("nodes_volume", val=np.zeros(n_nodes), units="m**3")
        ivc.add_output("nodes_added_mass", val=np.zeros(n_nodes))
        ivc.add_output("nodes_drag_area", val=np.zeros(n_nodes), units="m**2")
        ivc.add_discrete_output("nodes_joint_name", val=[""] * n_nodes)
        ivc.add_output("unstretched_length_in", val=np.zeros(n_design), units="m")
        ivc.add_discrete_output("line_id", val=[""] * n_lines)
        ivc.add_output("line_diameter_in", val=np.zeros(n_design), units="m")
        ivc.add_output("line_mass_density_coeff", val=np.zeros(n_lines), units="kg/m**3")
        ivc.add_output("line_stiffness_coeff", val=np.zeros(n_lines), units="N/m**2")
        ivc.add_output("line_breaking_load_coeff", val=np.zeros(n_lines), units="N/m**2")
        ivc.add_output("line_cost_rate_coeff", val=np.zeros(n_lines), units="USD/m**3")
        ivc.add_output("line_transverse_added_mass_coeff", val=np.zeros(n_lines), units="kg/m**3")
        ivc.add_output("line_tangential_added_mass_coeff", val=np.zeros(n_lines), units="kg/m**3")
        ivc.add_output("line_transverse_drag_coeff", val=np.zeros(n_lines), units="N/m**2")
        ivc.add_output("line_tangential_drag_coeff", val=np.zeros(n_lines), units="N/m**2")
        ivc.add_output("anchor_mass", val=np.zeros(n_lines), units="kg")
        ivc.add_output("anchor_cost", val=np.zeros(n_lines), units="USD")
        ivc.add_output("anchor_max_vertical_load", val=1e30 * np.ones(n_lines), units="N")
        ivc.add_output("anchor_max_lateral_load", val=1e30 * np.ones(n_lines), units="N")

        self.add_subsystem("moorprop", MooringProperties(mooring_init_options=mooring_init_options), promotes=["*"])
        self.add_subsystem("moorjoint", MooringJoints(options=self.options["options"]), promotes=["*"])


class MooringProperties(ExplicitComponent):
    def initialize(self):
        self.options.declare("mooring_init_options")

    def setup(self):
        mooring_init_options = self.options["mooring_init_options"]
        n_lines = mooring_init_options["n_lines"]
        n_design = 1 if mooring_init_options["symmetric"] else n_lines
        self.line_props = loadLineProps("default")

        self.add_input("unstretched_length_in", val=np.zeros(n_design), units="m")
        self.add_input("line_diameter_in", val=np.zeros(n_design), units="m")
        self.add_input("line_mass_density_coeff", val=np.zeros(n_lines), units="kg/m**3")
        self.add_input("line_stiffness_coeff", val=np.zeros(n_lines), units="N/m**2")
        self.add_input("line_breaking_load_coeff", val=np.zeros(n_lines), units="N/m**2")
        self.add_input("line_cost_rate_coeff", val=np.zeros(n_lines), units="USD/m**3")
        self.add_input("line_transverse_added_mass_coeff", val=np.zeros(n_lines), units="kg/m**3")
        self.add_input("line_tangential_added_mass_coeff", val=np.zeros(n_lines), units="kg/m**3")
        self.add_input("line_transverse_drag_coeff", val=np.zeros(n_lines), units="N/m**2")
        self.add_input("line_tangential_drag_coeff", val=np.zeros(n_lines), units="N/m**2")

        self.add_output("unstretched_length", val=np.zeros(n_lines), units="m")
        self.add_output("line_diameter", val=np.zeros(n_lines), units="m")
        self.add_output("line_mass_density", val=np.zeros(n_lines), units="kg/m")
        self.add_output("line_stiffness", val=np.zeros(n_lines), units="N")
        self.add_output("line_breaking_load", val=np.zeros(n_lines), units="N")
        self.add_output("line_cost_rate", val=np.zeros(n_lines), units="USD/m")
        self.add_output("line_transverse_added_mass", val=np.zeros(n_lines), units="kg/m")
        self.add_output("line_tangential_added_mass", val=np.zeros(n_lines), units="kg/m")
        self.add_output("line_transverse_drag", val=np.zeros(n_lines))
        self.add_output("line_tangential_drag", val=np.zeros(n_lines))

    def compute(self, inputs, outputs):
        n_lines = self.options["mooring_init_options"]["n_lines"]
        line_mat = self.options["mooring_init_options"]["line_material"]
        outputs["line_diameter"] = d = inputs["line_diameter_in"] * np.ones(n_lines)
        outputs["unstretched_length"] = inputs["unstretched_length_in"] * np.ones(n_lines)
        d2 = d * d

        for i_line, lm in enumerate(line_mat):
            if lm == "custom":
                for var in self.properties + self.coefficients:
                    outputs[var][i_line] = d2[i_line] * inputs[var + "_coeff"][i_line]
                line_props = None

            elif lm == "chain_stud":
                line_props = getLineProps(1e3 * d[i_line] / 1.89, material="chain_studlink", lineProps=self.line_props)
            else:
                line_props = getLineProps(1e3 * d[i_line] / 1.8, material="chain", lineProps=self.line_props)
            if line_props is not None:
                outputs["line_mass_density"][i_line] = line_props["m"]
                outputs["line_stiffness"][i_line] = line_props["EA"]
                outputs["line_breaking_load"][i_line] = line_props["MBL"]
                outputs["line_cost_rate"][i_line] = line_props["cost"]

                outputs["line_transverse_added_mass"][i_line] = line_props["Ca"]
                outputs["line_tangential_added_mass"][i_line] = line_props["CaAx"]
                outputs["line_transverse_drag"][i_line] = line_props["Cd"]
                outputs["line_tangential_drag"][i_line] = line_props["CdAx"]

    properties = ["line_mass_density", "line_stiffness", "line_breaking_load", "line_cost_rate"]
    coefficients = ["line_transverse_added_mass", "line_tangential_added_mass", "line_transverse_drag", "line_tangential_drag"]

    def setup_partials(self):
        opt = self.options["mooring_init_options"]
        lines = np.arange(opt["n_lines"])
        design = 0 * lines if opt["symmetric"] else lines
        self.declare_partials("line_diameter", "line_diameter_in", rows=lines, cols=design, val=1.0)
        self.declare_partials("unstretched_length", "unstretched_length_in", rows=lines, cols=design, val=1.0)
        self.declare_partials(self.properties + self.coefficients, "line_diameter_in", rows=lines, cols=design)
        custom = np.array([i for i in lines if opt["line_material"][i] == "custom"], dtype=int)
        if len(custom) > 0:
            for k in self.properties + self.coefficients:
                self.declare_partials(k, k + "_coeff", rows=custom, cols=custom)

    def compute_partials(self, inputs, partials):
        opt = self.options["mooring_init_options"]
        # Every line only depends on its own diameter
        by_diameter = self.directional_derivative(inputs, {"line_diameter_in": np.ones(inputs["line_diameter_in"].shape)})
        d = (inputs["line_diameter_in"] * np.ones(opt["n_lines"]))[[lm == "custom" for lm in opt["line_material"]]]
        for k in self.properties + self.coefficients:
            partials[k, "line_diameter_in"] = by_diameter[k]
            if len(d) > 0:
                partials[k, k + "_coeff"] = d**2


class MooringJoints(ExplicitComponent):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        mooring_init_options = self.options["options"]["mooring"]
        n_nodes = mooring_init_options["n_nodes"]
        n_attach = mooring_init_options["n_attach"]
        n_lines = mooring_init_options["n_lines"]
        n_anchors = mooring_init_options["n_anchors"]

        self.add_discrete_input("nodes_joint_name", val=[""] * n_nodes)
        self.add_input("nodes_location", val=np.zeros((n_nodes, 3)), units="m")
        self.add_input("joints_xyz", shape_by_conn=True, units="m")

        self.add_output("mooring_nodes", val=np.zeros((n_nodes, 3)), units="m")
        self.add_output("fairlead_nodes", val=np.zeros((n_attach, 3)), units="m")
        self.add_output("fairlead", val=np.zeros(n_lines), units="m")
        self.add_output("fairlead_radius", val=np.zeros(n_attach), units="m")
        self.add_output("anchor_nodes", val=np.zeros((n_anchors, 3)), units="m")
        self.add_output("anchor_radius", val=np.zeros(n_anchors), units="m")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        mooring_init_options = self.options["options"]["mooring"]
        n_nodes = mooring_init_options["n_nodes"]

        node_joints = discrete_inputs["nodes_joint_name"]
        node_loc = inputs["nodes_location"].copy()
        joints_loc = inputs["joints_xyz"]
        idx_map = self.options["options"]["floating"]["joints"]["name2idx"]

        # Find mooring nodes
        # Use mooring node name that correpsonds to floating joint location
        for k in range(n_nodes):
            if node_joints[k] == "":
                continue
            idx = idx_map[node_joints[k]]
            node_loc[k, :] = joints_loc[idx, :]
        outputs["mooring_nodes"] = node_loc

        # node_loc = np.unique(node_loc, axis=0)      # this step re-orders!  I'm not sure how there would be duplicates, unless there were duplicate mooring nodes
        depth = np.abs(node_loc[:, 2].min())

        ifair = np.where(np.array(mooring_init_options["node_type"]) == "vessel")[0]
        ianch = np.where(np.array(mooring_init_options["node_type"]) == "fixed")[0]

        z_fair = node_loc[ifair, 2].mean()
        z_anch = node_loc[ianch, 2].mean()

        node_fair = node_loc[ifair, :]
        node_anch = node_loc[ianch, :]
        ang_fair = np.arctan2(node_fair[:, 1], node_fair[:, 0])
        ang_anch = np.arctan2(node_anch[:, 1], node_anch[:, 0])
        node_fair = np.unique(node_fair[np.argsort(ang_fair), :], axis=0)
        node_anch = np.unique(node_anch[np.argsort(ang_anch), :], axis=0)

        outputs["fairlead_nodes"] = node_fair
        outputs["anchor_nodes"] = node_anch
        outputs["fairlead"] = -z_fair  # Positive is defined below the waterline here
        outputs["fairlead_radius"] = np.sqrt(np.sum(node_fair[:, :2] ** 2, axis=1))
        outputs["anchor_radius"] = np.sqrt(np.sum(node_anch[:, :2] ** 2, axis=1))

    def setup_partials(self):
        self.declare_partials("*", ["nodes_location", "joints_xyz"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        mooring_init_options = self.options["options"]["mooring"]
        idx_map = self.options["options"]["floating"]["joints"]["name2idx"]
        n_nodes = mooring_init_options["n_nodes"]
        joints = [idx_map[name] if name != "" else -1 for name in discrete_inputs["nodes_joint_name"][:n_nodes]]
        own = np.array([k < 0 for k in joints])
        nodes = np.where(own[:, np.newaxis], inputs["nodes_location"], inputs["joints_xyz"][joints])

        # Derivatives of the nodes, with axes for the node, its coordinate and the inputs
        d_nodes = {k: np.zeros((n_nodes, 3) + inputs[k].shape) for k in ("nodes_location", "joints_xyz")}
        for k in range(n_nodes):
            source, i = ("nodes_location", k) if own[k] else ("joints_xyz", joints[k])
            d_nodes[source][k, np.arange(3), i, np.arange(3)] = 1.0
        d_nodes = {k: v.reshape((n_nodes, 3, -1)) for k, v in d_nodes.items()}

        ends = {}
        for name, kind in (("fairlead", "vessel"), ("anchor", "fixed")):
            idx = np.flatnonzero(np.array(mooring_init_options["node_type"]) == kind)
            order = idx[np.argsort(np.arctan2(nodes[idx, 1], nodes[idx, 0]))]
            ends[name] = order[np.unique(nodes[order], axis=0, return_index=True)[1]]
        vessel = np.flatnonzero(np.array(mooring_init_options["node_type"]) == "vessel")
        for wrt, d in d_nodes.items():
            partials["mooring_nodes", wrt] = d.reshape((3 * n_nodes, -1))
            partials["fairlead", wrt] = np.tile(-d[vessel, 2].mean(axis=0), (mooring_init_options["n_lines"], 1))
            for name, idx in ends.items():
                partials[name + "_nodes", wrt] = d[idx].reshape((3 * len(idx), -1))
                radius = np.sqrt(np.sum(nodes[idx, :2] ** 2, axis=1))
                outward = nodes[idx, :2] / np.where(radius > 0.0, radius, 1.0)[:, np.newaxis]
                partials[name + "_radius", wrt] = np.sum(outward[:, :, np.newaxis] * d[idx, :2], axis=1)


class ComputeMaterialsProperties(ExplicitComponent):
    # Openmdao component with the wind turbine materials coming from the input yaml file. The inputs and outputs are arrays where each entry represents a material

    def initialize(self):
        self.options.declare("mat_init_options")
        self.options.declare("composites", default=True)

    def setup(self):
        mat_init_options = self.options["mat_init_options"]
        self.n_mat = n_mat = mat_init_options["n_mat"]

        self.add_discrete_input("name", val=n_mat * [""], desc="1D array of names of materials.")
        self.add_discrete_input(
            "orth",
            val=np.zeros(n_mat),
            desc="1D array of flags to set whether a material is isotropic (0) or orthtropic (1). Each entry represents a material.",
        )
        self.add_input(
            "rho_fiber",
            val=np.zeros(n_mat),
            units="kg/m**3",
            desc="1D array of the density of the fibers of the materials.",
        )
        self.add_input(
            "rho",
            val=np.zeros(n_mat),
            units="kg/m**3",
            desc="1D array of the density of the materials. For composites, this is the density of the laminate.",
        )
        self.add_input(
            "rho_area_dry",
            val=np.zeros(n_mat),
            units="kg/m**2",
            desc="1D array of the dry aerial density of the composite fabrics. Non-composite materials are kept at 0.",
        )
        self.add_input(
            "ply_t_from_yaml",
            val=np.zeros(n_mat),
            units="m",
            desc="1D array of the ply thicknesses of the materials. Non-composite materials are kept at 0.",
        )
        self.add_input(
            "fvf_from_yaml",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber volume fraction of the composite materials. Non-composite materials are kept at 0.",
        )
        self.add_input(
            "fwf_from_yaml",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber weight- fraction of the composite materials. Non-composite materials are kept at 0.",
        )

        self.add_output(
            "ply_t",
            val=np.zeros(n_mat),
            units="m",
            desc="1D array of the ply thicknesses of the materials. Non-composite materials are kept at 0.",
        )
        self.add_output(
            "fvf",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber volume fraction of the composite materials. Non-composite materials are kept at 0.",
        )
        self.add_output(
            "fwf",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber weight- fraction of the composite materials. Non-composite materials are kept at 0.",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        density_resin = 0.0
        for i in range(self.n_mat):
            if discrete_inputs["name"][i] == "resin":
                density_resin = inputs["rho"][i]
                id_resin = i
        if self.options["composites"] and density_resin == 0.0:
            raise Exception(
                "Warning: a material named resin is not defined in the input yaml.  This is required for blade composite analysis"
            )

        fvf = np.zeros(self.n_mat)
        fwf = np.zeros(self.n_mat)
        ply_t = np.zeros(self.n_mat)

        for i in range(self.n_mat):
            if discrete_inputs["orth"][i] == 1:  # It's a composite
                # Formula to estimate the fiber volume fraction fvf from the laminate and the fiber densities
                fvf[i] = (inputs["rho"][i] - density_resin) / (inputs["rho_fiber"][i] - density_resin)
                if np.real(inputs["fvf_from_yaml"][i]) > 0.0:
                    if np.abs(fvf[i] - inputs["fvf_from_yaml"][i]) > 1e-3:
                        raise ValueError(
                            "Error: the fvf of composite "
                            + discrete_inputs["name"][i]
                            + " specified in the yaml is equal to "
                            + str(inputs["fvf_from_yaml"][i] * 100)
                            + "%, but this value is not compatible to the other values provided. Given the fiber, laminate and resin densities, it should instead be equal to "
                            + str(fvf[i] * 100.0)
                            + "%."
                        )
                    else:
                        outputs["fvf"][i] = inputs["fvf_from_yaml"][i]
                else:
                    outputs["fvf"][i] = fvf[i]

                # Formula to estimate the fiber weight fraction fwf from the fiber volume fraction and the fiber densities
                fwf[i] = (
                    inputs["rho_fiber"][i]
                    * outputs["fvf"][i]
                    / (density_resin + ((inputs["rho_fiber"][i] - density_resin) * outputs["fvf"][i]))
                )
                if np.real(inputs["fwf_from_yaml"][i]) > 0.0:
                    if np.abs(fwf[i] - inputs["fwf_from_yaml"][i]) > 1e-3:
                        raise ValueError(
                            "Error: the fwf of composite "
                            + discrete_inputs["name"][i]
                            + " specified in the yaml is equal to "
                            + str(inputs["fwf_from_yaml"][i] * 100)
                            + "%, but this value is not compatible to the other values provided. It should instead be equal to "
                            + str(fwf[i] * 100.0)
                            + "%"
                        )
                    else:
                        outputs["fwf"][i] = inputs["fwf_from_yaml"][i]
                else:
                    outputs["fwf"][i] = fwf[i]

                # Formula to estimate the plyt thickness ply_t of a laminate from the aerial density, the laminate density and the fiber weight fraction
                ply_t[i] = inputs["rho_area_dry"][i] / inputs["rho"][i] / outputs["fwf"][i]
                if np.real(inputs["ply_t_from_yaml"][i]) > 0.0:
                    if np.abs(ply_t[i] - inputs["ply_t_from_yaml"][i]) > 1.0e-4:
                        raise ValueError(
                            "Error: the ply_t of composite "
                            + discrete_inputs["name"][i]
                            + " specified in the yaml is equal to "
                            + str(inputs["ply_t_from_yaml"][i])
                            + "m, but this value is not compatible to the other values provided. It should instead be equal to "
                            + str(ply_t[i])
                            + "m. Alternatively, adjust the aerial density to "
                            + str(outputs["ply_t"][i] * inputs["rho"][i] * outputs["fwf"][i])
                            + " kg/m2."
                        )
                    else:
                        outputs["ply_t"][i] = inputs["ply_t_from_yaml"][i]
                else:
                    outputs["ply_t"][i] = ply_t[i]

    def setup_partials(self):
        materials = np.arange(self.n_mat)
        self.declare_partials(["fvf", "fwf", "ply_t"], "rho")  # all depend on the density of the resin
        self.declare_partials(["fvf", "fwf", "ply_t"], ["rho_fiber", "fvf_from_yaml"], rows=materials, cols=materials)
        self.declare_partials(["fwf", "ply_t"], "fwf_from_yaml", rows=materials, cols=materials)
        self.declare_partials("ply_t", ["ply_t_from_yaml", "rho_area_dry"], rows=materials, cols=materials)

    def compute_partials(self, inputs, partials, discrete_inputs):
        n = self.n_mat
        resin = [i for i in range(n) if discrete_inputs["name"][i] == "resin"][-1:]
        r = inputs["rho"][resin[0]] if resin else 0.0
        wrt = ["rho", "resin", "rho_fiber", "fvf_from_yaml", "fwf_from_yaml", "ply_t_from_yaml", "rho_area_dry"]
        d = {of: {k: np.zeros(n) for k in wrt} for of in ("fvf", "fwf", "ply_t")}
        for i in np.flatnonzero(np.asarray(discrete_inputs["orth"]) == 1):
            rho, fiber, area = (inputs[k][i] for k in ("rho", "rho_fiber", "rho_area_dry"))
            if inputs["fvf_from_yaml"][i] > 0.0:
                v = inputs["fvf_from_yaml"][i]
                d["fvf"]["fvf_from_yaml"][i] = 1.0
            else:
                v = (rho - r) / (fiber - r)
                d["fvf"]["rho"][i] = 1.0 / (fiber - r)
                d["fvf"]["rho_fiber"][i] = -v / (fiber - r)
                d["fvf"]["resin"][i] = (v - 1.0) / (fiber - r)
            if inputs["fwf_from_yaml"][i] > 0.0:
                w = inputs["fwf_from_yaml"][i]
                d["fwf"]["fwf_from_yaml"][i] = 1.0
            else:
                total = r + (fiber - r) * v
                w = fiber * v / total
                for k in wrt:
                    d["fwf"][k][i] = fiber * r / total**2 * d["fvf"][k][i]
                d["fwf"]["rho_fiber"][i] += v * r * (1.0 - v) / total**2
                d["fwf"]["resin"][i] -= fiber * v * (1.0 - v) / total**2
            if inputs["ply_t_from_yaml"][i] > 0.0:
                d["ply_t"]["ply_t_from_yaml"][i] = 1.0
            else:
                for k in wrt:
                    d["ply_t"][k][i] = -area / rho / w**2 * d["fwf"][k][i]
                d["ply_t"]["rho_area_dry"][i] = 1.0 / rho / w
                d["ply_t"]["rho"][i] -= area / rho**2 / w
        for of in d:
            by_rho = np.diag(d[of]["rho"])
            if resin:
                by_rho[:, resin[0]] += d[of]["resin"]
            partials[of, "rho"] = by_rho
            for k in wrt[2:]:
                if (of, k) in partials:
                    partials[of, k] = d[of][k]


class Materials(om.Group):
    # Openmdao group with the wind turbine materials coming from the input yaml file.
    # The inputs and outputs are arrays where each entry represents a material

    def initialize(self):
        self.options.declare("mat_init_options")
        self.options.declare("composites", default=True)

    def setup(self):
        mat_init_options = self.options["mat_init_options"]
        self.n_mat = n_mat = mat_init_options["n_mat"]

        ivc = self.add_subsystem("materials_indep_vars", om.IndepVarComp(), promotes=["*"])

        ivc.add_discrete_output(
            "orth",
            val=np.zeros(n_mat),
            desc="1D array of flags to set whether a material is isotropic (0) or orthtropic (1). Each entry represents a material.",
        )
        ivc.add_output(
            "E",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the Youngs moduli of the materials. Each row represents a material, the three columns represent E11, E22 and E33.",
        )
        ivc.add_output(
            "G",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the shear moduli of the materials. Each row represents a material, the three columns represent G12, G13 and G23.",
        )
        ivc.add_output(
            "nu",
            val=np.zeros([n_mat, 3]),
            desc="2D array of the Poisson ratio of the materials. Each row represents a material, the three columns represent nu12, nu13 and nu23.",
        )
        ivc.add_output(
            "Xt",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the Ultimate Tensile Strength (UTS) of the materials. Each row represents a material, the three columns represent Xt12, Xt13 and Xt23.",
        )
        ivc.add_output(
            "Xc",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the Ultimate Compressive Strength (UCS) of the materials. Each row represents a material, the three columns represent Xc12, Xc13 and Xc23.",
        )
        ivc.add_output(
            "S",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the Ultimate Shear Strength (USS) of the materials. Each row represents a material, the three columns represent S12, S13 and S23.",
        )
        ivc.add_output(
            "sigma_y",
            val=np.zeros(n_mat),
            units="Pa",
            desc="Yield stress of the material (in the principle direction for composites).",
        )
        ivc.add_output(
            "wohler_exp",
            val=np.zeros(n_mat),
            desc="Exponent of S-N Wohler fatigue curve in the form of S = A*N^-(1/m).",
        )
        ivc.add_output(
            "wohler_intercept",
            val=np.zeros(n_mat),
            desc="Stress-intercept (A) of S-N Wohler fatigue curve in the form of S = A*N^-(1/m), taken as ultimate stress unless otherwise specified.",
        )
        ivc.add_output(
            "unit_cost", val=np.zeros(n_mat), units="USD/kg", desc="1D array of the unit costs of the materials."
        )
        ivc.add_output(
            "waste", val=np.zeros(n_mat), desc="1D array of the non-dimensional waste fraction of the materials."
        )
        ivc.add_output(
            "roll_mass",
            val=np.zeros(n_mat),
            units="kg",
            desc="1D array of the roll mass of the composite fabrics. Non-composite materials are kept at 0.",
        )

        ivc.add_discrete_output("name", val=n_mat * [""], desc="1D array of names of materials.")
        ivc.add_output(
            "rho_fiber",
            val=np.zeros(n_mat),
            units="kg/m**3",
            desc="1D array of the density of the fibers of the materials.",
        )
        ivc.add_output(
            "rho",
            val=np.zeros(n_mat),
            units="kg/m**3",
            desc="1D array of the density of the materials. For composites, this is the density of the laminate.",
        )
        ivc.add_output(
            "rho_area_dry",
            val=np.zeros(n_mat),
            units="kg/m**2",
            desc="1D array of the dry aerial density of the composite fabrics. Non-composite materials are kept at 0.",
        )
        ivc.add_output(
            "ply_t_from_yaml",
            val=np.zeros(n_mat),
            units="m",
            desc="1D array of the ply thicknesses of the materials. Non-composite materials are kept at 0.",
        )
        ivc.add_output(
            "fvf_from_yaml",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber volume fraction of the composite materials. Non-composite materials are kept at 0.",
        )
        ivc.add_output(
            "fwf_from_yaml",
            val=np.zeros(n_mat),
            desc="1D array of the non-dimensional fiber weight- fraction of the composite materials. Non-composite materials are kept at 0.",
        )

        self.add_subsystem(
            "compute_materials_properties",
            ComputeMaterialsProperties(mat_init_options=mat_init_options, composites=self.options["composites"]),
            promotes=["*"],
        )


class ComputeHighLevelBladeProperties(ExplicitComponent):
    # Openmdao component that computes rotor quantities, such as the rotor coordinate of the blade stations
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]

        n_span = rotorse_options["n_span"]

        self.add_input(
            "blade_ref_axis_user",
            val=np.zeros((n_span, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the blade reference axis, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )
        self.add_input(
            "rotor_diameter_user",
            val=0.0,
            units="m",
            desc="Diameter of the rotor specified by the user, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )
        self.add_input(
            "hub_radius",
            val=0.0,
            units="m",
            desc="Radius of the hub. It defines the distance of the blade root from the rotor center along the coned line.",
        )
        self.add_input(
            "cone",
            val=0.0,
            units="deg",
            desc="Cone angle of the rotor. It defines the angle between the rotor plane and the blade pitch axis. A standard machine has positive values.",
        )
        self.add_input(
            "chord", val=np.zeros(n_span), units="m", desc="1D array of the chord values defined along blade span."
        )
        self.add_discrete_input("n_blades", val=3, desc="Number of blades of the rotor.")

        self.add_output(
            "rotor_diameter",
            val=0.0,
            units="m",
            desc="Scalar of the rotor diameter, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )
        self.add_output(
            "r_blade",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the dimensional spanwise grid defined along the rotor (hub radius to blade tip projected on the plane)",
        )
        self.add_output(
            "Rtip",
            val=0.0,
            units="m",
            desc="Distance between rotor center and blade tip along z axis of the blade root c.s.",
        )
        self.add_output(
            "blade_ref_axis",
            val=np.zeros((n_span, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the blade reference axis scaled based on rotor diameter, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.",
        )
        self.add_output("prebend", val=np.zeros(n_span), units="m", desc="Blade prebend at each section")
        self.add_output("prebendTip", val=0.0, units="m", desc="Blade prebend at tip")
        self.add_output("presweep", val=np.zeros(n_span), units="m", desc="Blade presweep at each section")
        self.add_output("presweepTip", val=0.0, units="m", desc="Blade presweep at tip")
        self.add_output(
            "blade_length",
            val=0.0,
            units="m",
            desc="Scalar of the 3D blade length computed along its axis, scaled based on the user defined rotor diameter.",
        )
        self.add_output("blade_solidity", val=0.0, desc="Blade solidity")
        self.add_output("rotor_solidity", val=0.0, desc="Rotor solidity")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        outputs["blade_ref_axis"][:, 0] = inputs["blade_ref_axis_user"][:, 0]
        outputs["blade_ref_axis"][:, 1] = inputs["blade_ref_axis_user"][:, 1]
        # Scale z if the blade length provided by the user does not match the rotor diameter. D = (blade length + hub radius) * 2
        if np.real(inputs["rotor_diameter_user"]) != 0.0:  # not switched by a complex step
            outputs["rotor_diameter"] = inputs["rotor_diameter_user"]
            outputs["blade_ref_axis"][:, 2] = (
                inputs["blade_ref_axis_user"][:, 2]
                * inputs["rotor_diameter_user"]
                / (
                    (inputs["blade_ref_axis_user"][-1, 2] + inputs["hub_radius"])
                    * 2.0
                    * np.cos(np.deg2rad(inputs["cone"][0]))
                )
            )
        # If the user does not provide a rotor diameter, this is computed from the hub diameter and the blade length
        else:
            outputs["rotor_diameter"] = (
                (inputs["blade_ref_axis_user"][-1, 2] + inputs["hub_radius"])
                * 2.0
                * np.cos(np.deg2rad(inputs["cone"][0]))
            )
            outputs["blade_ref_axis"][:, 2] = inputs["blade_ref_axis_user"][:, 2]
        outputs["r_blade"] = outputs["blade_ref_axis"][:, 2] + inputs["hub_radius"]
        outputs["Rtip"] = outputs["r_blade"][-1]
        outputs["blade_length"] = arc_length(outputs["blade_ref_axis"])[-1]
        outputs["prebend"] = outputs["blade_ref_axis"][:, 0]
        outputs["prebendTip"] = outputs["blade_ref_axis"][-1, 0]
        outputs["presweep"] = outputs["blade_ref_axis"][:, 1]
        outputs["presweepTip"] = outputs["blade_ref_axis"][-1, 1]
        try:
            # Numpy v1/2 clash
            outputs["blade_solidity"] = np.trapezoid(inputs["chord"], outputs["r_blade"]) / (
                np.pi * outputs["rotor_diameter"] ** 2.0 / 4.0
            )
        except AttributeError:
            outputs["blade_solidity"] = np.trapz(inputs["chord"], outputs["r_blade"]) / (
                np.pi * outputs["rotor_diameter"] ** 2.0 / 4.0
            )
        outputs["rotor_solidity"] = outputs["blade_solidity"] * discrete_inputs["n_blades"]

    def setup_partials(self):
        n = self.options["rotorse_options"]["n_span"]
        i = np.arange(n)
        axis, scale = "blade_ref_axis_user", ["rotor_diameter_user", "hub_radius", "cone"]
        for k, name in enumerate(("prebend", "presweep")):
            self.declare_partials(name, axis, rows=i, cols=3 * i + k, val=1.0)
            self.declare_partials(name + "Tip", axis, rows=[0], cols=[3 * (n - 1) + k], val=1.0)
        z = 3 * i + 2
        tip = np.full(n - 1, z[-1])  # its z-coordinate scales all others
        self.declare_partials("blade_ref_axis", axis, rows=np.r_[3 * i, 3 * i + 1, z, z[:-1]], cols=np.r_[3 * i, 3 * i + 1, z, tip])
        self.declare_partials("blade_ref_axis", scale, rows=3 * i + 2, cols=0 * i)
        self.declare_partials("r_blade", axis, rows=np.r_[i, i[:-1]], cols=np.r_[z, tip])
        self.declare_partials("r_blade", scale)
        self.declare_partials(["rotor_diameter", "Rtip"], axis, rows=[0], cols=[3 * n - 1])
        self.declare_partials(["rotor_diameter", "Rtip"], scale)
        self.declare_partials("blade_length", [axis] + scale)
        self.declare_partials(["blade_solidity", "rotor_solidity"], [axis, "chord"] + scale)

    def compute_partials(self, inputs, partials, discrete_inputs):
        axis, diameter, hub = inputs["blade_ref_axis_user"], inputs["rotor_diameter_user"][0], inputs["hub_radius"][0]
        z, cone, deg = axis[:, 2], np.deg2rad(inputs["cone"][0]), np.pi / 180.0
        n, tip, cos = len(z), z[-1] + hub, np.cos(cone)

        # Derivatives of the rotor diameter and of the scaled z-coordinates; those by z are those by the one of the tip
        if diameter != 0.0:
            factor = diameter / (2.0 * tip * cos)
            d_diameter = {"tip": 0.0, "hub_radius": 0.0, "cone": 0.0, "rotor_diameter_user": 1.0}
            by_tip = -z * factor / tip
            d_z = {"tip": by_tip, "hub_radius": by_tip, "cone": z * factor * np.tan(cone) * deg, "rotor_diameter_user": z * factor / diameter}
        else:
            factor, diameter = 1.0, 2.0 * tip * cos
            d_diameter = {"tip": 2.0 * cos, "hub_radius": 2.0 * cos, "cone": -2.0 * tip * np.sin(cone) * deg, "rotor_diameter_user": 0.0}
            d_z = {k: np.zeros(n) for k in d_diameter}
        ones = np.ones(n)
        new = np.c_[axis[:, :2], z * factor]
        d_length = arc_partials(arc_directions(new), n - 1)
        area = np.pi * diameter**2 / 4.0
        chord, r = inputs["chord"], new[:, 2] + hub
        by_chord, by_r = trapezoid_partials(chord, r)
        solidity = np.sum(0.5 * (chord[1:] + chord[:-1]) * np.diff(r)) / area

        d_solidity = {"chord": by_chord / area}
        for k in ("hub_radius", "cone", "rotor_diameter_user", "tip"):
            d_r = d_z[k] + (1.0 if k == "hub_radius" else 0.0)
            d_solidity[k] = by_r @ d_r / area - 2.0 * solidity / diameter * d_diameter[k]
            if k != "tip":
                partials["rotor_diameter", k] = d_diameter[k]
                partials["blade_ref_axis", k] = d_z[k]
                partials["r_blade", k] = d_r
                partials["Rtip", k] = d_r[-1]
                partials["blade_length", k] = d_length[:, 2] @ d_z[k]

        user = "blade_ref_axis_user"
        partials["rotor_diameter", user] = d_diameter["tip"]
        by_z = factor * ones
        by_z[-1] += d_z["tip"][-1]
        partials["blade_ref_axis", user] = np.r_[ones, ones, by_z, d_z["tip"][:-1]]
        partials["r_blade", user] = np.r_[by_z, d_z["tip"][:-1]]
        partials["Rtip", user] = factor + d_z["tip"][-1]
        by_tip = np.zeros(n)
        by_tip[-1] = 1.0
        d_length[:, 2] = factor * d_length[:, 2] + d_length[:, 2] @ d_z["tip"] * by_tip
        partials["blade_length", user] = d_length.ravel()
        by_axis = np.zeros((n, 3))
        by_axis[:, 2] = factor * by_r / area + d_solidity.pop("tip") * by_tip
        d_solidity[user] = by_axis.ravel()
        for k, v in d_solidity.items():
            partials["blade_solidity", k] = v
            partials["rotor_solidity", k] = v * discrete_inputs["n_blades"]


class ComputeHighLevelTowerProperties(ExplicitComponent):
    # Openmdao component that computes tower quantities, such as the hub height, and the blade-tower clearance
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        if modeling_options["flags"]["tower"]:
            n_height_tower = modeling_options["WISDEM"]["TowerSE"]["n_height_tower"]
        else:
            n_height_tower = 0

        self.add_input(
            "tower_ref_axis_user",
            val=np.zeros((n_height_tower, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the tower reference axis. The coordinate system is the global coordinate system of OpenFAST: it is placed at tower base with x pointing downwind, y pointing on the side and z pointing vertically upwards. A standard tower configuration will have zero x and y values and positive z values.",
        )
        self.add_input("distance_tt_hub", val=0.0, units="m", desc="Vertical distance from tower top to hub center.")
        self.add_input("hub_height_user", val=0.0, units="m", desc="Height of the hub specified by the user.")
        self.add_input(
            "rotor_diameter",
            val=0.0,
            units="m",
            desc="Scalar of the rotor diameter, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )

        self.add_output(
            "tower_ref_axis",
            val=np.zeros((n_height_tower, 3)),
            units="m",
            desc="2D array of the coordinates (x,y,z) of the tower reference axis. The coordinate system is the global coordinate system of OpenFAST: it is placed at tower base with x pointing downwind, y pointing on the side and z pointing vertically upwards. A standard tower configuration will have zero x and y values and positive z values.",
        )
        self.add_output(
            "hub_height",
            val=0.0,
            units="m",
            desc="Height of the hub in the global reference system, i.e. distance rotor center to ground.",
        )

    def compute(self, inputs, outputs):
        modeling_options = self.options["modeling_options"]
        user = np.real(inputs["hub_height_user"][0]) != 0.0  # not switched by a complex step
        if user:
            outputs["hub_height"] = inputs["hub_height_user"]

        if modeling_options["flags"]["tower"]:
            if user:
                z_base = inputs["tower_ref_axis_user"][0, 2]
                z_current = inputs["tower_ref_axis_user"][:, 2] - z_base
                h_needed = inputs["hub_height_user"] - inputs["distance_tt_hub"] - z_base
                z_new = z_current * h_needed / z_current[-1]
                outputs["tower_ref_axis"][:, 2] = z_new + z_base
            else:
                outputs["hub_height"] = inputs["tower_ref_axis_user"][-1, 2] + inputs["distance_tt_hub"]
                outputs["tower_ref_axis"] = inputs["tower_ref_axis_user"]

        if outputs["hub_height"][0] == 0.0:
            raise Exception(
                "The hub height cannot be set.  Please set it in the top level 'assembly' section in the yaml file and/or define the tower reference axis"
            )

        if modeling_options["flags"]["blade"] and inputs["rotor_diameter"] > 2.0 * outputs["hub_height"]:
            raise Exception(
                "The rotor blade extends past the ground or water line. Please adjust hub height and/or rotor diameter."
            )

    def setup_partials(self):
        self.declare_partials("hub_height", ["hub_height_user", "distance_tt_hub"])
        if self.options["modeling_options"]["flags"]["tower"]:
            self.declare_partials("hub_height", "tower_ref_axis_user")
            self.declare_partials("tower_ref_axis", ["tower_ref_axis_user", "hub_height_user", "distance_tt_hub"])

    def compute_partials(self, inputs, partials):
        tower, axis = self.options["modeling_options"]["flags"]["tower"], inputs["tower_ref_axis_user"]
        n = len(axis)
        user = inputs["hub_height_user"][0] != 0.0
        partials["hub_height", "hub_height_user"] = 1.0 if user else 0.0
        partials["hub_height", "distance_tt_hub"] = 1.0 if tower and not user else 0.0
        if not tower:
            return
        d_hub = np.zeros(3 * n)
        if user:
            # z_new = z_base + (z - z_base) * needed / current
            z, base = axis[:, 2], axis[0, 2]
            current = z[-1] - base
            factor = (inputs["hub_height_user"][0] - inputs["distance_tt_hub"][0] - base) / current
            share = (z - base) / current
            d_axis = np.zeros((n, 3, n, 3))
            d_axis[np.arange(n), 2, np.arange(n), 2] = factor
            d_axis[:, 2, 0, 2] += 1.0 - factor - share + share * factor
            d_axis[:, 2, -1, 2] -= share * factor
            d_height = np.zeros((n, 3))
            d_height[:, 2] = share
        else:
            d_hub[-1] = 1.0
            d_axis, d_height = np.eye(3 * n), np.zeros((n, 3))
        partials["hub_height", "tower_ref_axis_user"] = d_hub
        partials["tower_ref_axis", "tower_ref_axis_user"] = d_axis.reshape((3 * n, 3 * n))
        partials["tower_ref_axis", "hub_height_user"] = d_height.ravel()
        partials["tower_ref_axis", "distance_tt_hub"] = -d_height.ravel()


def lift_line_partials(alpha, cl):
    """Slope of the linear region and angle of zero lift, as in Polar.cl_linear_slope, and their derivatives.

    Returns slope, alpha0, d_slope and d_alpha0; the last two are arrays[2, n] with the derivatives by alpha and by cl.
    """
    d_slope, d_alpha0 = np.zeros((2, len(alpha))), np.zeros((2, len(alpha)))
    alpha0 = _find_alpha0(alpha, cl, _alpha_window_in_bounds(alpha, [-30, 30]))
    if np.all(cl == cl[0]):
        return 0.0, alpha0, d_slope, d_alpha0
    i = np.clip(np.searchsorted(alpha, alpha0, side="right") - 1, 0, len(alpha) - 2)
    if cl[i] * cl[i + 1] < 0.0:
        dx, dy = alpha[i + 1] - alpha[i], cl[i + 1] - cl[i]
        d_alpha0[0, i : i + 2] = cl[i + 1] / dy, -cl[i] / dy
        d_alpha0[1, i : i + 2] = -dx * cl[i + 1] / dy**2, dx * cl[i] / dy**2

    if np.nanmin(cl) > 0 or np.nanmax(cl) < 0:
        window = [alpha[0], alpha[-1]]
    else:
        window = alpha0 + np.array([-5, +20])
    window = _alpha_window_in_bounds(alpha, window)
    region = np.flatnonzero((alpha >= window[0]) & (alpha <= window[1]) & ~np.isnan(cl))
    y = cl[region]
    region = region[np.flatnonzero(y == np.min(y))[-1] : np.argmax(y) + 1]
    if len(region) >= 4:
        start, end = _find_linear_region(alpha[region], cl[region], max(3, int(len(region) / 2)), alpha0)[2:]
        region = region[start : end + 1]

    # Least squares fit of a line through alpha0
    x, y = alpha[region] - alpha0, cl[region]
    slope = x @ y / (x @ x)
    by_x = (y - 2.0 * slope * x) / (x @ x)
    d_slope[0, region], d_slope[1, region] = by_x, x / (x @ x)
    d_slope -= np.sum(by_x) * d_alpha0
    return slope, alpha0, d_slope, d_alpha0


class Airfoil3DCorrection(SparseComponent):
    def initialize(self):
        self.options.declare("rotorse_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.af_correction = rotorse_options["3d_af_correction"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_aoa = n_aoa = rotorse_options["n_aoa"]  # Number of angle of attacks
        self.n_Re = n_Re = rotorse_options["n_Re"]  # Number of Reynolds, so far hard set at 1
        self.add_input(
            "aoa",
            val=np.zeros(n_aoa),
            units="deg",
            desc="1D array of the angles of attack used to define the polars of the airfoils. All airfoils defined in openmdao share this grid.",
        )
        self.add_input(
            "Re",
            val=np.zeros(n_Re),
            desc="1D array of the Reynolds numbers used to define the polars of the airfoils. All airfoils defined in openmdao share this grid.",
        )
        self.add_input(
            "cl",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the lift coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_input(
            "cd",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the drag coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_input(
            "cm",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="4D array with the moment coefficients of the airfoils. Dimension 0 is along the blade span for n_span stations, dimension 1 is along the angles of attack, dimension 2 is along the Reynolds number.",
        )
        self.add_input("rated_TSR", val=0.0, desc="Constant tip speed ratio in region II.")
        self.add_input(
            "r_blade",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the dimensional spanwise grid defined along the rotor (hub radius to blade tip projected on the plane)",
        )
        self.add_input(
            "rotor_diameter",
            val=0.0,
            units="m",
            desc="Diameter of the wind turbine rotor specified by the user, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )
        self.add_input(
            "rthick",
            val=np.zeros(n_span),
            desc="1D array of the relative thicknesses of the blade defined along span.",
        )
        self.add_input(
            "chord", val=np.zeros(n_span), units="m", desc="1D array of the chord values defined along blade span."
        )
        # Outputs
        self.add_output(
            "cl_corrected",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="Lift coefficient corrected with CCBlade.Polar.",
        )
        self.add_output(
            "cd_corrected",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="Drag coefficient corrected with CCBlade.Polar.",
        )
        self.add_output(
            "cm_corrected",
            val=np.zeros((n_span, n_aoa, n_Re)),
            desc="Moment coefficient corrected with CCblade.Polar.",
        )

    def compute(self, inputs, outputs):
        cl_corrected = np.zeros((self.n_span, self.n_aoa, self.n_Re))
        cd_corrected = np.zeros((self.n_span, self.n_aoa, self.n_Re))
        cm_corrected = np.zeros((self.n_span, self.n_aoa, self.n_Re))
        for i in range(self.n_span):
            if (
                inputs["rthick"][i] < 0.7 and self.af_correction
            ):  # Only apply 3D correction to airfoils thinner than 70% to avoid numerical problems at blade root
                logger.info("3D correction applied to airfoil polars for section " + str(i))
                for j in range(self.n_Re):
                    polar = Polar(
                        Re=inputs["Re"][j],
                        alpha=inputs["aoa"],
                        cl=inputs["cl"][i, :, j],
                        cd=inputs["cd"][i, :, j],
                        cm=inputs["cm"][i, :, j],
                    )
                    polar3d = polar.correction3D(
                        inputs["r_blade"][i] / (inputs["rotor_diameter"][0] / 2),
                        inputs["chord"][i] / inputs["r_blade"][i],
                        inputs["rated_TSR"],
                    )
                    cl_corrected[i, :, j] = PchipInterpolator(polar3d.alpha, polar3d.cl)(inputs["aoa"])
                    cd_corrected[i, :, j] = PchipInterpolator(polar3d.alpha, polar3d.cd)(inputs["aoa"])
                    cm_corrected[i, :, j] = PchipInterpolator(polar3d.alpha, polar3d.cm)(inputs["aoa"])
            else:
                cl_corrected[i, :, :] = inputs["cl"][i, :, :]
                cd_corrected[i, :, :] = inputs["cd"][i, :, :]
                cm_corrected[i, :, :] = inputs["cm"][i, :, :]
        outputs["cl_corrected"] = cl_corrected
        outputs["cd_corrected"] = cd_corrected
        outputs["cm_corrected"] = cm_corrected

    def setup_partials(self):
        for k in ("cl", "cd", "cm"):
            self.declare_partials(k + "_corrected", k)
        if self.af_correction:
            self.declare_partials("cl_corrected", ["aoa", "rated_TSR", "r_blade", "rotor_diameter", "chord"])

    def jacobian(self, inputs, discrete_inputs):
        """Derivatives of Polar.correction3D with its default options: the method of Du and Selig for lift, no change of drag.

        The lift is cl + adj * g * (alpha - alpha0 - cl / slope), with adj from the angle of attack, g from the position on the
        blade, and slope and alpha0 of the linear region from a few points of the polar.
        """
        n_aoa, n_Re = self.n_aoa, self.n_Re
        size = self.n_span * n_aoa * n_Re
        J = {(k + "_corrected", k): sparse.eye(size, format="csr") for k in ("cl", "cd", "cm")}
        if not self.af_correction:
            return J

        alpha, r, chord = inputs["aoa"], inputs["r_blade"], inputs["chord"]
        radius, tsr = 0.5 * inputs["rotor_diameter"][0], inputs["rated_TSR"][0]
        limits = np.array([-180.0, -45.0, -25.0, 25.0, 45.0, 180.0])
        adj = np.interp(np.radians(alpha), np.radians(limits), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        adj_alpha = np.array([0.0, 1.0, 0.0, -1.0, 0.0])[np.clip(np.searchsorted(limits, alpha, side="right") - 1, 0, 4)] / 20.0

        index = np.arange(size).reshape(self.n_span, n_aoa, n_Re)
        diagonal, rows, cols, values = np.ones(index.shape), [], [], []
        by_alpha = np.zeros((self.n_span, n_Re, n_aoa, n_aoa))
        by_scalar = {k: np.zeros(index.shape) for k in ("rated_TSR", "r_blade", "rotor_diameter", "chord")}
        for i in np.flatnonzero(inputs["rthick"] < 0.7):
            # The factor of Du and Selig in 1/deg, g = pi/180 * (a * c * (1 - p) / (1 + p) - 1), with p = c**e
            c, position = chord[i] / r[i], r[i] / radius
            lam = tsr / np.sqrt(1.0 + tsr**2)
            inner = np.abs(position) <= 1e-4
            e = 1.0 / lam / (1e-4 if inner else position)
            p, a = c**e, 1.6 / 0.1267
            g = np.radians(a * c * (1.0 - p) / (1.0 + p) - 1.0)
            g_p = -np.radians(a * c * 2.0 / (1.0 + p) ** 2)
            g_c = np.radians(a * (1.0 - p) / (1.0 + p)) + g_p * e * p / c
            g_e = g_p * p * np.log(c)
            d_g = {
                "rated_TSR": -g_e * e / (tsr * (1.0 + tsr**2)),
                "r_blade": -g_c * c / r[i] - (0.0 if inner else g_e * e / r[i]),
                "rotor_diameter": 0.0 if inner else 0.5 * g_e * e / radius,
                "chord": g_c / r[i],
            }
            for j in range(n_Re):
                cl = inputs["cl"][i, :, j]
                slope, alpha0, d_slope, d_alpha0 = lift_line_partials(alpha, cl)
                if np.degrees(np.abs(slope)) <= 1e-4 or g / slope < 0.0:
                    continue
                change = g * (alpha - alpha0 - cl / slope)
                free = adj * (np.abs(change) <= 0.25)
                diagonal[i, :, j] = 1.0 - g / slope * free
                by_slope, by_alpha0 = g * cl / slope**2 * free, -g * free
                for k in by_scalar:
                    by_scalar[k][i, :, j] = d_g[k] * (alpha - alpha0 - cl / slope) * free
                block = np.outer(by_slope, d_slope[1]) + np.outer(by_alpha0, d_alpha0[1])
                m, k = np.nonzero(block)
                rows.append(index[i, m, j])
                cols.append(index[i, k, j])
                values.append(block[m, k])
                by_alpha[i, j] = np.outer(by_slope, d_slope[0]) + np.outer(by_alpha0, d_alpha0[0])
                by_alpha[i, j] += np.diag(g * free + np.clip(change, -0.25, 0.25) * adj_alpha)

        J["cl_corrected", "cl"] = sparse.diags(diagonal.ravel()).tocsr()
        if rows:
            entries = np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))
            J["cl_corrected", "cl"] = J["cl_corrected", "cl"] + sparse.csr_matrix(entries, (size, size))
        J["cl_corrected", "aoa"] = sparse.csr_matrix(np.moveaxis(by_alpha, 1, 2).reshape(size, n_aoa))
        station = np.repeat(np.arange(self.n_span), n_aoa * n_Re)
        for k, v in by_scalar.items():
            if inputs[k].size == 1:
                J["cl_corrected", k] = sparse.csr_matrix(v.reshape(size, 1))
            else:
                J["cl_corrected", k] = sparse.csr_matrix((v.ravel(), (np.arange(size), station)), (size, self.n_span))
        return J
