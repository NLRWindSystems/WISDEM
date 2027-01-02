import wisdem.commonse.cnumpy as np
import openmdao.api as om

from wisdem.rotorse.deflected_blade import blade_deflects
from wisdem.rotorse.rotor import RotorAngles, RotorSE, RotorSEPerf, RotorSEProp
from wisdem.towerse.tower import TowerHeel, TowerSE, TowerSEPerf, TowerSEProp
from wisdem.orbit.orbit_api import Orbit
from wisdem.wombat.fatigue_failures import FatigueFailures
from wisdem.wombat.wombat_api import Wombat
from wisdem.floatingse.floating import FloatingSE, FloatingSEPerf, FloatingSEProp
from wisdem.fixed_bottomse.jacket import JacketSE, JacketSEPerf, JacketSEProp
from wisdem.glue_code.gc_RunTools import Outputs_2_Screen
from wisdem.drivetrainse.drivetrain import DrivetrainSE
from wisdem.drivetrainse.generator import Generator as GeneratorDesign
from wisdem.drivetrainse.drive_components import ElasticRNA
from wisdem.rawt.integration import PLACES, RAWT, Layout, TurbineLoads
from wisdem.rawt.platform_inputs import PlatformInputs
from wisdem.fixed_bottomse.monopile import MonopileSE, MonopileSEPerf, MonopileSEProp
from wisdem.glue_code.gc_WT_DataStruc import WindTurbineOntologyOpenMDAO
from wisdem.nrelcsm.nrel_csm_cost_2015 import Turbine_CostsSE_2015
from wisdem.commonse.turbine_constraints import TurbineConstraints, tower_frequencies
from wisdem.plant_financese.plant_finance import PlantFinance
from wisdem.landbosse.landbosse_omdao.landbosse import LandBOSSE
from wisdem.commonse.component import ExplicitComponent


class WT_RNTA_Prop(om.Group):
    # Openmdao group to compute most of the mass properties of the components

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        # Analysis components
        self.add_subsystem(
            "wt_init",
            WindTurbineOntologyOpenMDAO(modeling_options=modeling_options, opt_options=opt_options),
            promotes=["*"],
        )

        if modeling_options["flags"]["blade"]:
            self.add_subsystem("rotor_angles", RotorAngles())
            self.add_subsystem("rotorse", RotorSEProp(modeling_options=modeling_options, opt_options=opt_options))

        if modeling_options["flags"]["tower"]:
            self.add_subsystem("towerse", TowerSEProp(modeling_options=modeling_options))

        if modeling_options["flags"]["monopile"]:
            self.add_subsystem("fixedse", MonopileSEProp(modeling_options=modeling_options))

        elif modeling_options["flags"]["jacket"]:
            self.add_subsystem("fixedse", JacketSEProp(modeling_options=modeling_options))


class WT_RNA(om.Group):
    # Openmdao group to iterate on the rated torque - turbine efficiency

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        if modeling_options["flags"]["blade"] and modeling_options["flags"]["drivetrain"]:
            self.linear_solver = lbgs = om.LinearBlockGS()
            self.nonlinear_solver = nlbgs = om.NonlinearBlockGS()
            nlbgs.options["maxiter"] = modeling_options["General"]["solver_maxiter"]
            nlbgs.options["atol"] = 1e-2
            nlbgs.options["rtol"] = 1e-8
            nlbgs.options["iprint"] = 2

        if modeling_options["flags"]["blade"]:
            self.add_subsystem("rotorse", RotorSEPerf(modeling_options=modeling_options, opt_options=opt_options))

        if modeling_options["flags"]["drivetrain"]:
            self.add_subsystem("drivese", DrivetrainSE(modeling_options=modeling_options))

        elif modeling_options["user_elastic"]["drivetrain"]:
            self.add_subsystem("drivese", ElasticRNA(n_dlcs=modeling_options["WISDEM"]["n_dlc"]))


class WT_RNTA(om.Group):
    # Openmdao group to run the analysis of the wind turbine

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        nLC = modeling_options["WISDEM"]["n_dlc"]
        opt_options = self.options["opt_options"]

        # Analysis components
        self.add_subsystem(
            "wt_prop", WT_RNTA_Prop(modeling_options=modeling_options, opt_options=opt_options), promotes=["*"]
        )

        elastic_drivetrain = modeling_options["user_elastic"]["drivetrain"]
        if modeling_options["flags"]["blade"] or modeling_options["flags"]["drivetrain"] or elastic_drivetrain:
            self.add_subsystem(
                "wt_rna", WT_RNA(modeling_options=modeling_options, opt_options=opt_options), promotes=["*"]
            )

        if modeling_options["flags"]["tower"]:
            self.add_subsystem("towerse", TowerSEPerf(modeling_options=modeling_options))

        if modeling_options["flags"]["monopile"]:
            self.add_subsystem("fixedse", MonopileSEPerf(modeling_options=modeling_options))

        elif modeling_options["flags"]["jacket"]:
            self.add_subsystem("fixedse", JacketSEPerf(modeling_options=modeling_options))

        elif modeling_options["flags"]["floating"]:
            self.add_subsystem("floatingse", FloatingSE(modeling_options=modeling_options))
            if modeling_options["flags"]["tower"]:
                self.add_subsystem("towerse_heel", TowerHeel(modeling_options=modeling_options))

        if modeling_options["flags"]["rawt"]:
            self.add_subsystem("rawt", RAWT(modeling_options=modeling_options, expected=modeling_options["flags"]["fatigue_failures"]))

        # After the substructures, because it uses their frequencies
        if modeling_options["flags"]["blade"] and modeling_options["flags"]["tower"]:
            self.add_subsystem("tcons", TurbineConstraints(modeling_options=modeling_options))

        if modeling_options["flags"]["costs"]:
            self.add_subsystem("tcc", Turbine_CostsSE_2015(verbosity=modeling_options["General"]["verbosity"]))

        if modeling_options["flags"]["blade"]:
            n_span = modeling_options["WISDEM"]["RotorSE"]["n_span"]

            self.connect("blade.pa.chord_param", "blade.compute_reynolds.chord")
            self.connect("env.rho_air", "blade.compute_reynolds.rho")
            self.connect("env.mu_air", "blade.compute_reynolds.mu")

            # Conncetions to ccblade
            self.connect("blade.pa.chord_param", "rotorse.chord")
            self.connect("blade.pa.twist_param", "rotorse.ccblade.theta_in")
            self.connect("blade.opt_var.s_opt_chord", "rotorse.ccblade.s_opt_chord")
            self.connect("blade.opt_var.s_opt_twist", "rotorse.ccblade.s_opt_theta")
            self.connect("blade.outer_shape.s", "rotorse.s")
            self.connect("blade.high_level_blade_props.r_blade", "rotorse.r")
            self.connect("blade.high_level_blade_props.Rtip", "rotorse.Rtip")
            self.connect("hub.radius", "rotorse.Rhub")
            self.connect("blade.interp_airfoils.rthick_interp", "rotorse.ccblade.rthick")
            self.connect("airfoils.aoa", "rotorse.airfoils_aoa")
            self.connect("airfoils.Re", "rotorse.airfoils_Re")
            self.connect("af_3d.cl_corrected", "rotorse.airfoils_cl")
            self.connect("af_3d.cd_corrected", "rotorse.airfoils_cd")
            self.connect("af_3d.cm_corrected", "rotorse.airfoils_cm")
            self.connect("high_level_tower_props.hub_height", "rotorse.hub_height")
            self.connect("configuration.upwind", ["rotor_angles.upwind", "rotorse.rs.curvature.upwind"])
            self.connect("hub.cone", "rotor_angles.cone")
            self.connect("drivetrain.uptilt", "rotor_angles.uptilt")
            self.connect("rotor_angles.precone", "rotorse.precone")
            self.connect("rotor_angles.tilt", "rotorse.tilt")

            self.connect("blade.high_level_blade_props.prebend", "rotorse.precurve")
            self.connect("blade.high_level_blade_props.prebendTip", "rotorse.precurveTip")
            self.connect("blade.high_level_blade_props.presweep", "rotorse.presweep")
            self.connect("blade.high_level_blade_props.presweepTip", "rotorse.presweepTip")

            if modeling_options["flags"]["control"]:
                self.connect("control.rated_pitch", "rotorse.pitch")
                self.connect("control.min_pitch_limit", "rotorse.min_pitch_limit")
                if "ROSCO" not in modeling_options:  # If using WEIS, connection will happen there
                    self.connect("control.peak_thrust_shaving", "rotorse.rp.powercurve.peak_thrust_shaving")
            self.connect("control.rated_TSR", "rotorse.tsr")
            self.connect("env.rho_air", "rotorse.rho_air")
            self.connect("env.mu_air", "rotorse.mu_air")
            self.connect("env.shear_exp", "rotorse.shearExp")
            self.connect(
                "configuration.n_blades",
                ["rotorse.nBlades", "rotorse.re.n_blades"],
            )
            self.connect("configuration.ws_class", "rotorse.wt_class.turbine_class")

            # Connections to RotorPower
            self.connect("rotorse.wt_class.V_mean", "rotorse.rp.cdf.xbar")
            self.connect("rotorse.wt_class.V_mean", "rotorse.rp.gust.V_mean")
            self.connect("control.V_in", "rotorse.rp.v_min")
            self.connect("control.V_out", "rotorse.rp.v_max")
            self.connect("configuration.rated_power", "rotorse.rp.rated_power")
            self.connect("control.minOmega", "rotorse.rp.omega_min")
            self.connect("control.maxOmega", "rotorse.rp.omega_max")
            self.connect("control.max_allowable_blade_tip_speed", "rotorse.rp.max_allowable_blade_tip_speed")
            self.connect("configuration.gearbox_type", "rotorse.rp.drivetrainType")
            self.connect("drivetrain.gearbox_efficiency", "rotorse.rp.powercurve.gearbox_efficiency")
            if modeling_options["flags"]["drivetrain"]:
                self.connect("drivese.lss_rpm", "rotorse.rp.powercurve.lss_rpm")
                self.connect("drivese.generator_efficiency", "rotorse.rp.powercurve.generator_efficiency")
                if modeling_options["flags"]["generator"]:
                    for name in ("map_load", "generator_efficiency_map"):
                        self.connect("drivese.generator." + name, "rotorse.rp.powercurve." + name)
            self.connect("env.weibull_k", "rotorse.rp.cdf.k")
            self.connect("configuration.turb_class", "rotorse.rp.gust.turbulence_class")

            if not modeling_options["user_elastic"]["blade"]:
                self.connect("blade.interp_airfoils.coord_xy_interp", "rotorse.re.coord_xy_interp")

            rotor_parts = ["rs"] if blade_deflects(modeling_options["WISDEM"]["RotorSE"]) else []
            if modeling_options["WISDEM"]["RotorSE"]["aeroelastic_performance"]:
                rotor_parts.append("rp")
            for part in rotor_parts:
                self.connect("rotorse.re.K", f"rotorse.{part}.K")
                self.connect("rotorse.re.I", f"rotorse.{part}.I")
                self.connect("blade.pa.section_offset_y_param", f"rotorse.{part}.section_offset_y")

            # Connections to rotor elastic and frequency analysis
            if not modeling_options["user_elastic"]["blade"]:
                self.connect("configuration.n_blades", "rotorse.rs.constr.blade_number")
                self.connect("drivetrain.uptilt", "rotorse.re.precomp.uptilt")
                self.connect("blade.pa.section_offset_y_param", "rotorse.re.section_offset_y")
                self.connect("blade.ps.layer_thickness_param", "rotorse.re.precomp.layer_thickness")

                self.connect("blade.structure.layer_fiber_orientation", "rotorse.re.precomp.fiber_orientation")
                self.connect("blade.structure.layer_start_nd", "rotorse.re.precomp.layer_start_nd")
                self.connect("blade.structure.layer_end_nd", "rotorse.re.precomp.layer_end_nd")
                self.connect("blade.structure.web_start_nd", "rotorse.re.precomp.web_start_nd")
                self.connect("blade.structure.web_end_nd", "rotorse.re.precomp.web_end_nd")
                self.connect("blade.structure.joint_position", "rotorse.re.precomp.joint_position")
                self.connect("blade.structure.build_layer", "rotorse.re.precomp.build_layer")
                # joint mass as user input from yaml
                self.connect("blade.structure.joint_mass", "rotorse.re.precomp.joint_mass")
                self.connect("materials.name", "rotorse.re.precomp.mat_name")
                self.connect("materials.orth", "rotorse.re.precomp.orth")
                self.connect("materials.E", "rotorse.re.precomp.E")
                self.connect("materials.G", "rotorse.re.precomp.G")
                self.connect("materials.nu", "rotorse.re.precomp.nu")
                self.connect("materials.rho", "rotorse.re.precomp.rho")

                # Connections from blade struct parametrization to rotor load anlysis
                spars_tereinf = modeling_options["WISDEM"]["RotorSE"]["spars_tereinf"]
                self.connect("blade.opt_var.s_opt_layer_%d" % spars_tereinf[0], "rotorse.rs.constr.s_opt_spar_cap_ss")
                self.connect("blade.opt_var.s_opt_layer_%d" % spars_tereinf[1], "rotorse.rs.constr.s_opt_spar_cap_ps")
                self.connect("blade.opt_var.s_opt_layer_%d" % spars_tereinf[2], "rotorse.rs.constr.s_opt_te_ss")
                self.connect("blade.opt_var.s_opt_layer_%d" % spars_tereinf[3], "rotorse.rs.constr.s_opt_te_ps")

                # Connections to RotorStructure
                self.connect("blade.structure.d_f", "rotorse.rs.brs.d_f")
                self.connect("blade.structure.sigma_max", "rotorse.rs.brs.sigma_max")
                self.connect("blade.pa.chord_param", "rotorse.rs.brs.rootD", src_indices=[0])
                self.connect("blade.ps.layer_thickness_param", "rotorse.rs.brs.layer_thickness")
                self.connect("blade.structure.layer_start_nd", "rotorse.rs.brs.layer_start_nd")
                self.connect("blade.structure.layer_end_nd", "rotorse.rs.brs.layer_end_nd")

                # If blade is segmented
                if modeling_options["WISDEM"]["RotorSE"]["id_joint_position"] > 0:
                    # Connections to RotorCost
                    # Inputs to be split between inner and outer blade portions
                    self.connect("blade.high_level_blade_props.blade_length", "rotorse.split.blade_length")
                    self.connect("blade.outer_shape.s", "rotorse.split.s")
                    self.connect("blade.pa.chord_param", "rotorse.split.chord")
                    self.connect("blade.interp_airfoils.coord_xy_interp", "rotorse.split.coord_xy_interp")
                    self.connect("blade.ps.layer_thickness_param", "rotorse.split.layer_thickness")
                    self.connect("blade.structure.layer_start_nd", "rotorse.split.layer_start_nd")
                    self.connect("blade.structure.layer_end_nd", "rotorse.split.layer_end_nd")
                    self.connect("blade.structure.web_start_nd", "rotorse.split.web_start_nd")
                    self.connect("blade.structure.web_end_nd", "rotorse.split.web_end_nd")
                    self.connect("blade.structure.joint_position", "rotorse.split.joint_position")

                    self.connect("blade.structure.joint_cost", "rotorse.total_bc.joint_cost")

                    # Common inputs to blade cost model
                    self.connect("materials.name", ["rotorse.rc_in.mat_name", "rotorse.rc_out.mat_name"])
                    self.connect("materials.orth", ["rotorse.rc_in.orth", "rotorse.rc_out.orth"])
                    self.connect("materials.rho", ["rotorse.rc_in.rho", "rotorse.rc_out.rho"])
                    self.connect("materials.unit_cost", ["rotorse.rc_in.unit_cost", "rotorse.rc_out.unit_cost"])
                    self.connect("materials.waste", ["rotorse.rc_in.waste", "rotorse.rc_out.waste"])
                    self.connect("materials.rho_fiber", ["rotorse.rc_in.rho_fiber", "rotorse.rc_out.rho_fiber"])
                    self.connect("materials.ply_t", ["rotorse.rc_in.ply_t", "rotorse.rc_out.ply_t"])
                    self.connect("materials.fwf", ["rotorse.rc_in.fwf", "rotorse.rc_out.fwf"])
                    self.connect("materials.fvf", ["rotorse.rc_in.fvf", "rotorse.rc_out.fvf"])
                    self.connect("materials.roll_mass", ["rotorse.rc_in.roll_mass", "rotorse.rc_out.roll_mass"])
                    self.connect(
                        "blade.structure.build_layer",
                        ["rotorse.rc_in.build_layer", "rotorse.rc_out.build_layer"],
                    )
                else:
                    self.connect("blade.high_level_blade_props.blade_length", "rotorse.rc.blade_length")
                    self.connect("blade.outer_shape.s", "rotorse.rc.s")
                    self.connect("blade.pa.chord_param", "rotorse.rc.chord")
                    self.connect("blade.interp_airfoils.coord_xy_interp", "rotorse.rc.coord_xy_interp")
                    self.connect("blade.ps.layer_thickness_param", "rotorse.rc.layer_thickness")
                    self.connect("blade.structure.layer_start_nd", "rotorse.rc.layer_start_nd")
                    self.connect("blade.structure.layer_end_nd", "rotorse.rc.layer_end_nd")
                    self.connect("blade.structure.build_layer", "rotorse.rc.build_layer")
                    self.connect("blade.structure.web_start_nd", "rotorse.rc.web_start_nd")
                    self.connect("blade.structure.web_end_nd", "rotorse.rc.web_end_nd")
                    self.connect("materials.name", "rotorse.rc.mat_name")
                    self.connect("materials.orth", "rotorse.rc.orth")
                    self.connect("materials.rho", "rotorse.rc.rho")
                    self.connect("materials.unit_cost", "rotorse.rc.unit_cost")
                    self.connect("materials.waste", "rotorse.rc.waste")
                    self.connect("materials.rho_fiber", "rotorse.rc.rho_fiber")
                    self.connect("materials.ply_t", "rotorse.rc.ply_t")
                    self.connect("materials.fwf", "rotorse.rc.fwf")
                    self.connect("materials.fvf", "rotorse.rc.fvf")
                    self.connect("materials.roll_mass", "rotorse.rc.roll_mass")

            else:
                # connections for user-defined blade elastic properties
                # stiffness matrix
                self.connect("blade.user_KI.K11", "rotorse.re.K11")
                self.connect("blade.user_KI.K22", "rotorse.re.K22")
                self.connect("blade.user_KI.K33", "rotorse.re.K33")
                self.connect("blade.user_KI.K44", "rotorse.re.K44")
                self.connect("blade.user_KI.K55", "rotorse.re.K55")
                self.connect("blade.user_KI.K66", "rotorse.re.K66")
                self.connect("blade.user_KI.K12", "rotorse.re.K12")
                self.connect("blade.user_KI.K13", "rotorse.re.K13")
                self.connect("blade.user_KI.K14", "rotorse.re.K14")
                self.connect("blade.user_KI.K15", "rotorse.re.K15")
                self.connect("blade.user_KI.K16", "rotorse.re.K16")
                self.connect("blade.user_KI.K23", "rotorse.re.K23")
                self.connect("blade.user_KI.K24", "rotorse.re.K24")
                self.connect("blade.user_KI.K25", "rotorse.re.K25")
                self.connect("blade.user_KI.K26", "rotorse.re.K26")
                self.connect("blade.user_KI.K34", "rotorse.re.K34")
                self.connect("blade.user_KI.K35", "rotorse.re.K35")
                self.connect("blade.user_KI.K36", "rotorse.re.K36")
                self.connect("blade.user_KI.K45", "rotorse.re.K45")
                self.connect("blade.user_KI.K46", "rotorse.re.K46")
                self.connect("blade.user_KI.K56", "rotorse.re.K56")

                # mass matrix
                self.connect("blade.user_KI.mass", "rotorse.re.mass")
                self.connect("blade.user_KI.cm_x", "rotorse.re.cm_x")
                self.connect("blade.user_KI.cm_y", "rotorse.re.cm_y")
                self.connect("blade.user_KI.i_edge", "rotorse.re.i_edge")
                self.connect("blade.user_KI.i_flap", "rotorse.re.i_flap")
                self.connect("blade.user_KI.i_plr", "rotorse.re.i_plr")
                self.connect("blade.user_KI.i_cp", "rotorse.re.i_cp")

        # Connections to DriveSE
        if modeling_options["flags"]["drivetrain"]:
            self.connect("hub.diameter", "drivese.hub_diameter")
            self.connect("hub.hub_in2out_circ", "drivese.hub_in2out_circ")
            self.connect("hub.flange_t2shell_t", "drivese.flange_t2shell_t")
            self.connect("hub.flange_OD2hub_D", "drivese.flange_OD2hub_D")
            self.connect("hub.flange_ID2flange_OD", "drivese.flange_ID2flange_OD")
            self.connect("hub.hub_stress_concentration", "drivese.hub_stress_concentration")
            self.connect("hub.n_front_brackets", "drivese.n_front_brackets")
            self.connect("hub.n_rear_brackets", "drivese.n_rear_brackets")
            self.connect("hub.clearance_hub_spinner", "drivese.clearance_hub_spinner")
            self.connect("hub.spin_hole_incr", "drivese.spin_hole_incr")
            self.connect("hub.pitch_system_scaling_factor", "drivese.pitch_system_scaling_factor")
            self.connect("hub.pitch_system_mass_user", "drivese.pitch_system_mass_user")
            self.connect("hub.hub_shell_mass_user", "drivese.hub_shell_mass_user")
            self.connect("hub.spinner_mass_user", "drivese.spinner_mass_user")
            self.connect("rotorse.wt_class.V_extreme50", "drivese.spinner_gust_ws")
            self.connect("hub.hub_system_mass_user", "drivese.hub_system_mass_user")
            self.connect("hub.hub_system_cm_user", "drivese.hub_system_cm_user")
            self.connect("hub.hub_system_I_user", "drivese.hub_system_I_user")
            self.connect("drivetrain.drivetrain_spring_constant_user", "drivese.drivetrain_spring_constant_user")
            self.connect(
                "drivetrain.drivetrain_damping_coefficient_user", "drivese.drivetrain_damping_coefficient_user"
            )
            self.connect("drivetrain.yaw_system_mass_user", "drivese.yaw_system_mass_user")
            self.connect("drivetrain.above_yaw_mass_user", "drivese.above_yaw_mass_user")
            self.connect("drivetrain.above_yaw_cm_user", "drivese.above_yaw_cm_user")
            self.connect("drivetrain.above_yaw_I_user", "drivese.above_yaw_I_user")

            self.connect("configuration.n_blades", "drivese.n_blades")

            self.connect("blade.high_level_blade_props.rotor_diameter", "drivese.rotor_diameter")
            self.connect("configuration.upwind", "drivese.upwind")
            self.connect("control.minOmega", "drivese.minimum_rpm")
            self.connect("rotorse.rp.powercurve.rated_Omega", "drivese.rated_rpm")
            self.connect("rotorse.rp.powercurve.rated_Q", "drivese.rated_torque")
            self.connect("configuration.rated_power", "drivese.machine_rating")
            if modeling_options["flags"]["tower"]:
                self.connect("tower.diameter", "drivese.D_top", src_indices=[-1])

            self.connect("rotorse.rs.aero_hub_loads.Fhub", "drivese.F_aero_hub")
            self.connect("rotorse.rs.aero_hub_loads.Mhub", "drivese.M_aero_hub")
            self.connect("rotorse.rs.frame.root_M", "drivese.pitch_system.BRFM", src_indices=[1])

            self.connect("blade.pa.chord_param", "drivese.blade_root_diameter", src_indices=[0])
            self.connect("rotorse.rs.curvature.blades_cg_hubcc", "drivese.blades_cm")
            self.connect("rotorse.blade_mass", "drivese.blade_mass")
            self.connect("rotorse.mass_all_blades", "drivese.blades_mass")
            self.connect("rotorse.I_all_blades", "drivese.blades_I")

            self.connect("drivetrain.distance_hub_mb", "drivese.L_h1")
            self.connect("drivetrain.distance_mb_mb", "drivese.L_12")
            self.connect("generator.L_generator", "drivese.L_generator")
            self.connect("drivetrain.overhang", "drivese.overhang")
            self.connect("drivetrain.distance_tt_hub", "drivese.drive_height")
            self.connect("drivetrain.uptilt", "drivese.tilt")
            self.connect("drivetrain.gear_ratio", "drivese.gear_ratio")
            self.connect("drivetrain.damping_ratio", "drivese.damping_ratio")
            self.connect("drivetrain.mb1Type", "drivese.bear1.bearing_type")
            self.connect("drivetrain.mb2Type", "drivese.bear2.bearing_type")
            self.connect("drivetrain.lss_diameter", "drivese.lss_diameter")
            self.connect("drivetrain.lss_wall_thickness", "drivese.lss_wall_thickness")
            self.connect("drivetrain.lss_mass_user", "drivese.lss_mass_user")
            self.connect("drivetrain.uptower", "drivese.uptower")
            self.connect("drivetrain.brake_mass_user", "drivese.brake_mass_user")
            self.connect("drivetrain.bedplate_mass_user", "drivese.bedplate_mass_user")
            self.connect("drivetrain.mb1_mass_user", "drivese.bear1.mb_mass_user")
            self.connect("drivetrain.mb2_mass_user", "drivese.bear2.mb_mass_user")
            self.connect("drivetrain.hvac_mass_coeff", "drivese.hvac_mass_coeff")
            self.connect("drivetrain.converter_mass_user", "drivese.converter_mass_user")
            self.connect("drivetrain.transformer_mass_user", "drivese.transformer_mass_user")
            self.connect("drivetrain.platform_mass_user", "drivese.platform_mass_user")
            self.connect("drivetrain.cover_mass_user", "drivese.cover_mass_user")

            if modeling_options["WISDEM"]["DriveSE"]["direct"]:
                self.connect("drivetrain.nose_diameter", "drivese.nose_diameter")
                self.connect("drivetrain.nose_wall_thickness", "drivese.nose_wall_thickness")
                self.connect("drivetrain.bedplate_wall_thickness", "drivese.bedplate_wall_thickness")
            else:
                self.connect("drivetrain.hss_length", "drivese.L_hss")
                self.connect("drivetrain.hss_diameter", "drivese.hss_diameter")
                self.connect("drivetrain.hss_wall_thickness", "drivese.hss_wall_thickness")
                self.connect("drivetrain.hss_material", "drivese.hss_material")
                self.connect("drivetrain.hss_mass_user", "drivese.hss_mass_user")
                self.connect("drivetrain.planet_numbers", "drivese.planet_numbers")
                self.connect("drivetrain.gear_configuration", "drivese.gear_configuration")
                self.connect("drivetrain.gearbox_mass_user", "drivese.gearbox_mass_user")
                self.connect("drivetrain.gearbox_radius_user", "drivese.gearbox_radius_user")
                self.connect("drivetrain.gearbox_length_user", "drivese.gearbox_length_user")
                self.connect("drivetrain.bedplate_flange_width", "drivese.bedplate_flange_width")
                self.connect("drivetrain.bedplate_flange_thickness", "drivese.bedplate_flange_thickness")
                self.connect("drivetrain.bedplate_web_thickness", "drivese.bedplate_web_thickness")

            self.connect("hub.hub_material", "drivese.hub_material")
            self.connect("hub.spinner_material", "drivese.spinner_material")
            self.connect("drivetrain.lss_material", "drivese.lss_material")
            self.connect("drivetrain.bedplate_material", "drivese.bedplate_material")
            self.connect("materials.name", "drivese.material_names")
            self.connect("materials.E", "drivese.E_mat")
            self.connect("materials.G", "drivese.G_mat")
            self.connect("materials.rho", "drivese.rho_mat")
            self.connect("materials.sigma_y", "drivese.Xy_mat")
            self.connect("materials.Xt", "drivese.Xt_mat")
            self.connect("materials.wohler_exp", "drivese.wohler_exp_mat")
            self.connect("materials.wohler_intercept", "drivese.wohler_A_mat")
            self.connect("materials.unit_cost", "drivese.unit_cost_mat")

            self.connect("generator.generator_mass_user", "drivese.generator_mass_user")
            if not modeling_options["flags"]["generator"]:
                self.connect("generator.generator_radius_user", "drivese.generator_radius_user")
                self.connect("generator.generator_efficiency_user", "drivese.generator_efficiency_user")
            else:
                gentype = modeling_options["WISDEM"]["DriveSE"]["generator"]["type"]
                for name in GeneratorDesign.file_inputs(gentype):
                    self.connect("generator." + name, "drivese.generator." + name)

                gen_inputs = GeneratorDesign.find_design(gentype).INPUTS
                if "D_nose" in gen_inputs:
                    self.connect("drivetrain.nose_diameter", "drivese.generator.D_nose", src_indices=[-1])
                if "D_shaft" in gen_inputs:
                    # The shaft that carries the rotor of the generator, at the side of the generator
                    if modeling_options["WISDEM"]["DriveSE"]["direct"]:
                        self.connect("drivetrain.lss_diameter", "drivese.generator.D_shaft", src_indices=[0])
                    else:
                        self.connect("drivetrain.hss_diameter", "drivese.generator.D_shaft", src_indices=[-1])

        # The user gives the mass properties of the hub and the drivetrain
        if elastic_drivetrain:
            self.connect("configuration.upwind", "drivese.upwind")
            self.connect("drivetrain.uptilt", "drivese.tilt")
            self.connect("drivetrain.overhang", "drivese.overhang")
            self.connect("drivetrain.distance_tt_hub", "drivese.drive_height")
            self.connect("hub.diameter", "drivese.hub_diameter")
            if modeling_options["flags"]["blade"]:
                self.connect("rotorse.rs.aero_hub_loads.Fhub", "drivese.F_aero_hub")
                self.connect("rotorse.rs.aero_hub_loads.Mhub", "drivese.M_aero_hub")
                self.connect("rotorse.rs.curvature.blades_cg_hubcc", "drivese.blades_cm")
                self.connect("rotorse.mass_all_blades", "drivese.blades_mass")
                self.connect("rotorse.I_all_blades", "drivese.blades_I")

        # Connections to TowerSE
        if modeling_options["flags"]["tower"]:
            if modeling_options["flags"]["drivetrain"] or modeling_options["user_elastic"]["drivetrain"]:
                self.connect("drivese.rna_I_TT", "towerse.rna_I")
                self.connect("drivese.rna_cm", "towerse.rna_cg")
                self.connect("drivese.rna_mass", "towerse.rna_mass")
                self.connect("drivese.base_F", "towerse.tower.rna_F")
                self.connect("drivese.base_M", "towerse.tower.rna_M")
            if modeling_options["flags"]["blade"]:
                self.connect("rotorse.rp.gust.V_gust", "towerse.env.Uref")
            self.connect("high_level_tower_props.hub_height", "towerse.wind_reference_height")
            self.connect("high_level_tower_props.hub_height", "towerse.hub_height")
            self.connect("env.rho_air", "towerse.rho_air")
            self.connect("env.mu_air", "towerse.mu_air")
            self.connect("env.shear_exp", "towerse.shearExp")
            self.connect("tower_grid.foundation_height", "towerse.foundation_height")
            self.connect("tower.diameter", "towerse.tower_outer_diameter_in")
            self.connect("tower.cd", "towerse.tower_cd_in")
            self.connect("tower_grid.height", "towerse.tower_height")
            self.connect("tower_grid.s", "towerse.tower_s")
            self.connect("tower.layer_thickness", "towerse.tower_layer_thickness")
            self.connect("tower.outfitting_factor", "towerse.outfitting_factor_in")
            self.connect("tower.tower_mass_user", "towerse.tower_mass_user")
            self.connect("tower.layer_mat", "towerse.tower_layer_materials")
            self.connect("materials.name", "towerse.material_names")
            self.connect("materials.E", "towerse.E_mat")
            self.connect("materials.G", "towerse.G_mat")
            self.connect("materials.rho", "towerse.rho_mat")
            self.connect("materials.sigma_y", "towerse.sigma_y_mat")
            self.connect("materials.Xt", "towerse.sigma_ult_mat")
            self.connect("materials.wohler_exp", "towerse.wohler_exp_mat")
            self.connect("materials.wohler_intercept", "towerse.wohler_A_mat")
            self.connect("materials.unit_cost", "towerse.unit_cost_mat")
            if modeling_options["flags"]["costs"]:
                self.connect("costs.labor_rate", "towerse.labor_cost_rate")
                self.connect("costs.painting_rate", "towerse.painting_cost_rate")
            self.connect("tower.lumped_mass", "towerse.lumped_mass_in")

        if modeling_options["flags"]["monopile"] or modeling_options["flags"]["jacket"]:
            self.connect("materials.E", "fixedse.E_mat")
            self.connect("materials.G", "fixedse.G_mat")
            self.connect("materials.rho", "fixedse.rho_mat")
            self.connect("materials.name", "fixedse.material_names")
            self.connect("materials.unit_cost", "fixedse.unit_cost_mat")
            self.connect("materials.sigma_y", "fixedse.sigma_y_mat")
            if modeling_options["flags"]["tower"]:
                self.connect("towerse.tower_mass", "fixedse.tower_mass")
                self.connect("towerse.tower_cost", "fixedse.tower_cost")
                self.connect("towerse.turbine_mass", "fixedse.turbine_mass")
                self.connect("towerse.turbine_cg_base", "fixedse.turbine_cg")
                self.connect("towerse.turbine_I_base", "fixedse.turbine_I")
                self.connect("towerse.tower.turbine_F", "fixedse.turbine_F")
                self.connect("towerse.tower.turbine_M", "fixedse.turbine_M")
                self.connect("tower.diameter", "fixedse.tower_base_diameter", src_indices=[0])
                self.connect("tower_grid.foundation_height", "fixedse.tower_foundation_height")
            if modeling_options["flags"]["costs"]:
                self.connect("costs.painting_rate", "fixedse.painting_cost_rate")
                self.connect("costs.labor_rate", "fixedse.labor_cost_rate")

        if modeling_options["flags"]["monopile"]:
            if modeling_options["flags"]["blade"]:
                self.connect("rotorse.rp.gust.V_gust", "fixedse.env.Uref")
            self.connect("high_level_tower_props.hub_height", "fixedse.wind_reference_height")
            self.connect("env.rho_air", "fixedse.rho_air")
            self.connect("env.mu_air", "fixedse.mu_air")
            self.connect("env.shear_exp", "fixedse.shearExp")
            self.connect("env.water_depth", "fixedse.water_depth")
            self.connect("env.rho_water", "fixedse.rho_water")
            self.connect("env.mu_water", "fixedse.mu_water")
            if modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"]:
                self.connect("env.G_soil", "fixedse.G_soil")
                self.connect("env.nu_soil", "fixedse.nu_soil")
                for k in ("lateral", "z", "phi"):
                    self.connect("fixedse.soil.k_" + k, "fixedse.monopile.k_soil_" + k)
            self.connect("env.Hsig_wave", "fixedse.Hsig_wave")
            self.connect("env.Tsig_wave", "fixedse.Tsig_wave")
            self.connect("monopile.diameter", "fixedse.monopile_outer_diameter_in")
            self.connect("monopile.diameter", "fixedse.monopile_top_diameter", src_indices=[-1])
            self.connect("monopile.foundation_height", "fixedse.monopile_foundation_height")
            self.connect("monopile.outfitting_factor", "fixedse.outfitting_factor_in")
            self.connect("monopile.height", "fixedse.monopile_height")
            self.connect("monopile.s", "fixedse.monopile_s")
            self.connect("monopile.layer_thickness", "fixedse.monopile_layer_thickness")
            self.connect("monopile.layer_mat", "fixedse.monopile_layer_materials")
            self.connect("materials.Xt", "fixedse.sigma_ult_mat")
            self.connect("materials.wohler_exp", "fixedse.wohler_exp_mat")
            self.connect("materials.wohler_intercept", "fixedse.wohler_A_mat")
            self.connect("monopile.transition_piece_cost", "fixedse.transition_piece_cost")
            self.connect("monopile.transition_piece_mass", "fixedse.transition_piece_mass")
            self.connect("monopile.gravity_foundation_mass", "fixedse.gravity_foundation_mass")
            self.connect("monopile.monopile_mass_user", "fixedse.monopile_mass_user")
            if modeling_options["flags"]["tower"]:
                self.connect("towerse.nodes_xyz", "fixedse.tower_xyz")
                self.connect("towerse.outer_diameter_full", "fixedse.tower_outer_diameter_full")
                self.connect("towerse.t_full", "fixedse.tower_t_full")
                self.connect("towerse.sigma_y_full", "fixedse.tower_sigma_y_full")
                self.connect("towerse.qdyn", "fixedse.tower_qdyn")
                self.connect("tower_grid.height", "fixedse.tower_bending_height")

                for var in ["A", "Asx", "Asy", "Ixx", "Iyy", "J0", "rho", "E", "G"]:
                    self.connect(f"towerse.section_{var}", f"fixedse.tower_{var}")
                for var in ["Px", "Py", "Pz"]:
                    self.connect(f"towerse.{var}", f"fixedse.tower_{var}")
            if modeling_options["flags"]["drivetrain"] or modeling_options["user_elastic"]["drivetrain"]:
                self.connect("drivese.base_F", "fixedse.monopile.rna_F")
                self.connect("drivese.base_M", "fixedse.monopile.rna_M")
                self.connect("drivese.rna_I_TT", "fixedse.rna_I")
                self.connect("drivese.rna_cm", "fixedse.rna_cg")
                self.connect("drivese.rna_mass", "fixedse.rna_mass")

        if modeling_options["flags"]["jacket"]:
            if modeling_options["flags"]["tower"]:
                self.connect("towerse.nodes_xyz", "fixedse.tower_xyz")
                for var in ["A", "Asx", "Asy", "Ixx", "Iyy", "J0", "rho", "E", "G"]:
                    self.connect(f"towerse.section_{var}", f"fixedse.tower_{var}")
                for var in ["Px", "Py", "Pz"]:
                    self.connect(f"towerse.{var}", f"fixedse.tower_{var}")
                if modeling_options["flags"]["drivetrain"] or modeling_options["user_elastic"]["drivetrain"]:
                    self.connect("drivese.base_F", "fixedse.rna_F")
                    self.connect("drivese.base_M", "fixedse.rna_M")
                    self.connect("drivese.rna_I_TT", "fixedse.rna_I")
                    self.connect("drivese.rna_cm", "fixedse.rna_cg")
                    self.connect("drivese.rna_mass", "fixedse.rna_mass")
            self.connect("jacket.transition_piece_cost", "fixedse.transition_piece_cost")
            self.connect("jacket.transition_piece_mass", "fixedse.transition_piece_mass")
            self.connect("jacket.foot_head_ratio", "fixedse.foot_head_ratio")
            self.connect("jacket.r_head", "fixedse.r_head")
            self.connect("jacket.height", "fixedse.height")
            self.connect("jacket.leg_diameter", "fixedse.leg_diameter")
            self.connect("jacket.leg_thickness", "fixedse.leg_thickness")
            self.connect("jacket.brace_diameters", "fixedse.brace_diameters")
            self.connect("jacket.brace_thicknesses", "fixedse.brace_thicknesses")
            self.connect("jacket.bay_spacing", "fixedse.bay_spacing")
            self.connect("jacket.jacket_mass_user", "fixedse.jacket_mass_user")

        if modeling_options["flags"]["floating"]:
            self.connect("env.rho_water", "floatingse.rho_water")
            self.connect("env.water_depth", "floatingse.water_depth")
            self.connect("env.mu_water", "floatingse.mu_water")
            self.connect("env.Hsig_wave", "floatingse.Hsig_wave")
            self.connect("env.Tsig_wave", "floatingse.Tsig_wave")
            self.connect("env.rho_air", "floatingse.rho_air")
            self.connect("env.mu_air", "floatingse.mu_air")
            self.connect("env.shear_exp", "floatingse.shearExp")
            self.connect("high_level_tower_props.hub_height", "floatingse.wind_reference_height")
            if modeling_options["flags"]["blade"]:
                self.connect("rotorse.rp.gust.V_gust", "floatingse.env.Uref")
            self.connect("materials.name", "floatingse.material_names")
            self.connect("materials.E", "floatingse.E_mat")
            self.connect("materials.G", "floatingse.G_mat")
            self.connect("materials.rho", "floatingse.rho_mat")
            self.connect("materials.sigma_y", "floatingse.sigma_y_mat")
            self.connect("materials.Xt", "floatingse.sigma_ult_mat")
            self.connect("materials.wohler_exp", "floatingse.wohler_exp_mat")
            self.connect("materials.wohler_intercept", "floatingse.wohler_A_mat")
            self.connect("materials.unit_cost", "floatingse.unit_cost_mat")
            self.connect("floating.transition_node", "floatingse.transition_node")
            self.connect("floating.transition_piece_mass", "floatingse.transition_piece_mass")
            self.connect("floating.transition_piece_cost", "floatingse.transition_piece_cost")
            if modeling_options["flags"]["costs"]:
                self.connect("costs.painting_rate", "floatingse.painting_cost_rate")
                self.connect("costs.labor_rate", "floatingse.labor_cost_rate")

            # Rigid bodies
            for k in range(modeling_options["floating"]["rigid_bodies"]["n_bodies"]):
                self.connect(f"floating.rigid_body_{k}_node", f"floatingse.rigid_body_{k}_node")
                self.connect(f"floating.rigid_body_{k}_mass", f"floatingse.rigid_body_{k}_mass")
                self.connect(f"floating.rigid_body_{k}_inertia", f"floatingse.rigid_body_{k}_inertia")

            if modeling_options["flags"]["tower"]:
                self.connect("towerse.turbine_mass", "floatingse.turbine_mass")
                self.connect("towerse.turbine_center_of_mass", "floatingse.turbine_cg")
                self.connect("towerse.turbine_I_base", "floatingse.turbine_I")
                self.connect("towerse.tower.turbine_F", "floatingse.turbine_F")
                self.connect("towerse.tower.turbine_M", "floatingse.turbine_M")
                self.connect("towerse.nodes_xyz", "floatingse.tower_xyz")
                for var in ["A", "Asx", "Asy", "Ixx", "Iyy", "J0", "rho", "E", "G"]:
                    self.connect(f"towerse.section_{var}", f"floatingse.tower_{var}")
                    self.connect(f"towerse.section_{var}", f"towerse_heel.section_{var}")
                for var in ["nodes_xyz", "lumped_mass", "Px", "Py", "Pz", "qdyn", "z_full", "outer_diameter_full", "t_full"]:
                    self.connect(f"towerse.{var}", f"towerse_heel.{var}")
                for var in ["rho_full", "E_full", "G_full", "sigma_y_full"]:
                    self.connect(f"towerse.{var}", f"towerse_heel.{var}")
                self.connect("tower_grid.height", "towerse_heel.tower_height")
                self.connect("floatingse.platform_offset", "towerse_heel.platform_offset")
            if modeling_options["flags"]["drivetrain"] or modeling_options["user_elastic"]["drivetrain"]:
                self.connect("drivese.rna_I_TT", "floatingse.rna_I")
                self.connect("drivese.rna_cm", "floatingse.rna_cg")
                self.connect("drivese.rna_mass", "floatingse.rna_mass")
                if modeling_options["flags"]["tower"]:
                    self.connect("drivese.rna_I_TT", "towerse_heel.rna_I")
                    self.connect("drivese.rna_cm", "towerse_heel.rna_cg")
                    self.connect("drivese.rna_mass", "towerse_heel.rna_mass")
                    self.connect("drivese.base_F", "towerse_heel.rna_F")
                    self.connect("drivese.base_M", "towerse_heel.rna_M")

            # Connections between the members and the platform are made in FloatingSE
            for k, kname in enumerate(modeling_options["floating"]["members"]["name"]):
                idx = modeling_options["floating"]["members"]["name2idx"][kname]
                if modeling_options["floating"]["members"]["outer_shape"][k] == "circular":
                    self.connect(
                        f"floating.memgrid{idx}.outer_diameter", f"floatingse.member{k}_{kname}.outer_diameter_in"
                    )
                    self.connect(f"floating.memgrid{idx}.ca_usr_grid", f"floatingse.member{k}_{kname}.ca_usr_grid")
                    self.connect(f"floating.memgrid{idx}.cd_usr_grid", f"floatingse.member{k}_{kname}.cd_usr_grid")
                elif modeling_options["floating"]["members"]["outer_shape"][k] == "rectangular":
                    self.connect(
                        f"floating.memgrid{idx}.side_length_a", f"floatingse.member{k}_{kname}.side_length_a_in"
                    )
                    self.connect(
                        f"floating.memgrid{idx}.side_length_b", f"floatingse.member{k}_{kname}.side_length_b_in"
                    )
                    self.connect(f"floating.memgrid{idx}.ca_usr_grid", f"floatingse.member{k}_{kname}.ca_usr_grid")
                    self.connect(f"floating.memgrid{idx}.cay_usr_grid", f"floatingse.member{k}_{kname}.cay_usr_grid")
                    self.connect(f"floating.memgrid{idx}.cd_usr_grid", f"floatingse.member{k}_{kname}.cd_usr_grid")
                    self.connect(f"floating.memgrid{idx}.cdy_usr_grid", f"floatingse.member{k}_{kname}.cdy_usr_grid")
                self.connect(f"floating.memgrid{idx}.layer_thickness", f"floatingse.member{k}_{kname}.layer_thickness")
                self.connect(
                    f"floating.memgrp{idx}.outfitting_factor", f"floatingse.member{k}_{kname}.outfitting_factor_in"
                )
                self.connect(f"floating.memgrp{idx}.s", f"floatingse.member{k}_{kname}.s_in")

                for var in [
                    "layer_materials",
                    "bulkhead_grid",
                    "bulkhead_thickness",
                    "ballast_grid",
                    "ballast_volume",
                    "ballast_materials",
                    "grid_axial_joints",
                    "ring_stiffener_web_height",
                    "ring_stiffener_web_thickness",
                    "ring_stiffener_flange_width",
                    "ring_stiffener_flange_thickness",
                    "ring_stiffener_spacing",
                    "axial_stiffener_web_height",
                    "axial_stiffener_web_thickness",
                    "axial_stiffener_flange_width",
                    "axial_stiffener_flange_thickness",
                    "axial_stiffener_spacing",
                ]:
                    self.connect(f"floating.memgrp{idx}.{var}", f"floatingse.member{k}_{kname}.{var}")

                self.connect(f"floating.memgrp{idx}.member_mass_user", f"floatingse.member{k}_{kname}:mass_user")

                for var in ["joint1", "joint2"]:
                    self.connect(f"floating.member{k}_{kname}:{var}", f"floatingse.member{k}_{kname}:{var}")

                for var in ["s_ghost1", "s_ghost2"]:
                    self.connect(f"floating.member{k}_{kname}:{var}", f"floatingse.member{k}_{kname}.{var}")

            # Mooring connections
            for var in [
                "mooring_nodes",
                "nodes_mass",
                "nodes_volume",
                "unstretched_length",
                "line_diameter",
                "line_mass_density",
                "line_stiffness",
                "line_breaking_load",
                "line_cost_rate",
                "anchor_mass",
                "anchor_cost",
                "anchor_max_vertical_load",
                "anchor_max_lateral_load",
            ]:
                self.connect(f"mooring.{var}", f"floatingse.{var}")
            self.connect("mooring.fairlead_nodes", "floatingse.mooring_fairlead_joints")

        # Response of the whole turbine to turbulent wind and waves
        if modeling_options["flags"]["rawt"]:
            self._connect_rawt(modeling_options)

        # Connections to turbine constraints
        if modeling_options["flags"]["blade"] and modeling_options["flags"]["tower"]:
            self.connect("configuration.rotor_orientation", "tcons.rotor_orientation")
            self.connect("rotorse.rs.tip_pos.tip_deflection", "tcons.tip_deflection")
            self.connect("blade.high_level_blade_props.Rtip", "tcons.Rtip")
            self.connect("blade.high_level_blade_props.blade_ref_axis", "tcons.ref_axis_blade")
            self.connect("hub.cone", "tcons.precone")
            self.connect("drivetrain.uptilt", "tcons.tilt")
            self.connect("drivetrain.overhang", "tcons.overhang")
            self.connect("drivetrain.distance_tt_hub", "tcons.distance_tt_hub")
            self.connect("high_level_tower_props.tower_ref_axis", "tcons.ref_axis_tower")
            self.connect("tower.diameter", "tcons.outer_diameter_full")
            self.connect(tower_frequencies(modeling_options["flags"]), "tcons.tower_freq", src_indices=[0])
            self.connect("configuration.n_blades", "tcons.blade_number")
            self.connect("rotorse.rp.powercurve.rated_Omega", "tcons.rated_Omega")

        # Connections to turbine capital cost
        if modeling_options["flags"]["costs"]:
            self.connect("configuration.n_blades", "tcc.blade_number")
            self.connect("configuration.rated_power", "tcc.machine_rating")
            if modeling_options["flags"]["blade"]:
                self.connect("rotorse.blade_mass", "tcc.blade_mass")
                self.connect("rotorse.total_bc.total_blade_cost", "tcc.blade_cost_external")

            if modeling_options["flags"]["drivetrain"]:
                self.connect("drivese.hub_mass", "tcc.hub_mass")
                self.connect("drivese.pitch_mass", "tcc.pitch_system_mass")
                self.connect("drivese.spinner_mass", "tcc.spinner_mass")
                self.connect("drivese.lss_mass", "tcc.lss_mass")
                self.connect("drivese.mean_bearing_mass", "tcc.main_bearing_mass")
                self.connect("drivese.gearbox_mass", "tcc.gearbox_mass")
                self.connect("drivese.gearbox_torque_density", "tcc.gearbox_torque_density")
                self.connect("drivese.hss_mass", "tcc.hss_mass")
                self.connect("drivese.brake_mass", "tcc.brake_mass")
                self.connect("drivese.generator_mass", "tcc.generator_mass")
                self.connect("drivese.total_bedplate_mass", "tcc.bedplate_mass")
                self.connect("drivese.yaw_mass", "tcc.yaw_mass")
                self.connect("drivese.converter_mass", "tcc.converter_mass")
                self.connect("drivese.converter.Cost_B2B", "tcc.converter_cost_external")
                self.connect("drivese.transformer_mass", "tcc.transformer_mass")
                self.connect("drivese.hvac_mass", "tcc.hvac_mass")
                self.connect("drivese.cover_mass", "tcc.cover_mass")
                self.connect("drivese.platform_mass", "tcc.platforms_mass")

                if modeling_options["flags"]["generator"]:
                    self.connect("drivese.generator_cost", "tcc.generator_cost_external")

            if modeling_options["flags"]["tower"]:
                self.connect("towerse.tower_mass", "tcc.tower_mass")
                self.connect("towerse.tower_cost", "tcc.tower_cost_external")

            # The cost coefficients of all components
            self.connect("costs.blade_mass_cost_coeff", "tcc.blade_mass_cost_coeff")
            self.connect("costs.hub_mass_cost_coeff", "tcc.hub_mass_cost_coeff")
            self.connect("costs.pitch_system_mass_cost_coeff", "tcc.pitch_system_mass_cost_coeff")
            self.connect("costs.spinner_mass_cost_coeff", "tcc.spinner_mass_cost_coeff")
            self.connect("costs.lss_mass_cost_coeff", "tcc.lss_mass_cost_coeff")
            self.connect("costs.bearing_mass_cost_coeff", "tcc.bearing_mass_cost_coeff")
            self.connect("costs.gearbox_torque_cost", "tcc.gearbox_torque_cost")
            self.connect("costs.hss_mass_cost_coeff", "tcc.hss_mass_cost_coeff")
            self.connect("costs.generator_mass_cost_coeff", "tcc.generator_mass_cost_coeff")
            self.connect("costs.bedplate_mass_cost_coeff", "tcc.bedplate_mass_cost_coeff")
            self.connect("costs.yaw_mass_cost_coeff", "tcc.yaw_mass_cost_coeff")
            self.connect("costs.converter_mass_cost_coeff", "tcc.converter_mass_cost_coeff")
            self.connect("costs.transformer_mass_cost_coeff", "tcc.transformer_mass_cost_coeff")
            self.connect("costs.hvac_mass_cost_coeff", "tcc.hvac_mass_cost_coeff")
            self.connect("costs.cover_mass_cost_coeff", "tcc.cover_mass_cost_coeff")
            self.connect("costs.elec_connec_machine_rating_cost_coeff", "tcc.elec_connec_machine_rating_cost_coeff")
            self.connect("costs.platforms_mass_cost_coeff", "tcc.platforms_mass_cost_coeff")
            self.connect("costs.tower_mass_cost_coeff", "tcc.tower_mass_cost_coeff")
            self.connect("costs.controls_machine_rating_cost_coeff", "tcc.controls_machine_rating_cost_coeff")
            self.connect("costs.crane_cost", "tcc.crane_cost")

        # Final component for inverse design objective
        if opt_options["inverse_design"]:
            self.add_subsystem("inverse_design", InverseDesign(opt_options=opt_options))

            for name in opt_options["inverse_design"]:
                indices = opt_options["inverse_design"][name]["indices"]
                short_name = name.replace(".", "_")
                self.connect(name, f"inverse_design.{short_name}", src_indices=indices)

    def _connect_rawt(self, modeling_options):
        """Connections to RAWT"""
        monopile = modeling_options["flags"]["monopile"]
        connect = lambda source, *targets, **k: self.connect(source, ["rawt." + x for x in targets], **k)

        # Tower and pile
        if monopile:
            full = "fixedse.monopile.monopile_tower_"
            section = lambda k: full + k + "_sec"
            names = {"z_full": "z", "outer_diameter_full": "outer_diameter", "t_full": "thickness", "sigma_y_full": "sigma_y_full", "bending_height": "bending_height"}
            for k, v in names.items():
                connect(full + k, v)
            connect("env.rho_water", "rho_water")
            connect("env.water_depth", "water_depth")
            connect("monopile.transition_piece_mass", "transition_piece_mass")
            connect("monopile.gravity_foundation_mass", "gravity_foundation_mass")
            if modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"]:
                connect("env.G_soil", "G_soil")
                connect("env.nu_soil", "nu_soil")
        else:
            section = lambda k: "towerse.section_" + k
            connect("towerse.z_global", "z")
            connect("towerse.outer_diameter_full", "outer_diameter")
            connect("towerse.t_full", "thickness")
            connect("towerse.sigma_y_full", "sigma_y_full")
            connect("tower_grid.height", "bending_height")
        if modeling_options["flags"]["floating"]:
            self._connect_rawt_platform(modeling_options, connect)
        for k in ("E", "G", "rho"):
            connect(section(k), k)
        for k in ("A", "Asx", "Asy", "Ixx", "Iyy", "J0"):
            connect(section(k), "section_" + k)
        connect("tower.lumped_mass", "lumped_mass")
        connect("tower.cd", "tower_cd")
        connect("high_level_tower_props.hub_height", "hub_height")

        # Rotor and nacelle
        connect("drivese.rna_mass", "rna_mass")
        connect("drivese.rna_cm", "rna_cm")
        connect("drivese.rna_I_TT", "rna_I")
        connect("drivese.hub_system_I", "hub_I")
        connect("drivese.generator_rotor_I", "generator_rotor_I")
        connect("drivetrain.gear_ratio", "gear_ratio")
        connect("drivetrain.overhang", "overhang")
        connect("rotorse.I_all_blades", "blades_I")
        connect("blade.high_level_blade_props.r_blade", "r")
        connect("blade.pa.chord_param", "chord")
        connect("rotorse.theta", "theta")
        connect("blade.high_level_blade_props.prebend", "precurve")
        connect("blade.high_level_blade_props.prebendTip", "precurve_tip")
        connect("blade.high_level_blade_props.presweep", "presweep")
        connect("blade.high_level_blade_props.presweepTip", "presweep_tip")
        connect("airfoils.aoa", "airfoils_aoa")
        connect("airfoils.Re", "airfoils_Re")
        for k in ("cl", "cd", "cm"):
            connect("af_3d." + k + "_corrected", "airfoils_" + k)
        connect("rotor_angles.precone", "precone")
        connect("rotor_angles.tilt", "tilt")
        for k in ("V", "Omega", "pitch", "rated_Omega"):
            connect("rotorse.rp.powercurve." + k, k)
        connect("control.rated_pitch", "fine_pitch")
        if modeling_options["WISDEM"]["RAWT"]["blade_shapes"] > 0 or modeling_options["WISDEM"]["RAWT"]["drivetrain_fatigue"]:
            for k in ("rhoA", "EIxx", "EIyy", "EIxy"):
                connect("rotorse." + k, k)
        connect("configuration.n_blades", "n_blades")
        connect("configuration.upwind", "upwind")

        # Stresses in blades and drivetrain
        if modeling_options["WISDEM"]["RAWT"]["blade_fatigue"]:
            connect("rotorse.EA", "EA")
            for k in ("EI11", "EI22", "alpha"):
                connect("rotorse.rs.frame." + k, k)
            for k in TurbineLoads.POINTS:
                connect("rotorse." + k, k)
            connect("configuration.rotor_orientation", "clearance.rotor_orientation")
            connect("blade.high_level_blade_props.Rtip", "clearance.Rtip")
            connect("blade.high_level_blade_props.blade_ref_axis", "clearance.ref_axis_blade")
            connect("hub.cone", "clearance.precone")
            connect("drivetrain.uptilt", "clearance.tilt")
            connect("drivetrain.overhang", "clearance.overhang")
            connect("drivetrain.distance_tt_hub", "clearance.distance_tt_hub")
            connect("high_level_tower_props.tower_ref_axis", "clearance.ref_axis_tower")
            connect("tower.diameter", "clearance.outer_diameter_full")
        if modeling_options["WISDEM"]["RAWT"]["drivetrain_fatigue"]:
            connect("drivese.lss_load2stress", "shaft_load2stress")
            connect("drivese.bedplate_load2stress", "bedplate_load2stress")

        # Site and time
        connect("env.rho_air", "rho_air")
        connect("env.mu_air", "mu_air")
        connect("env.shear_exp", "shear_exp")
        connect("rotorse.wt_class.V_mean", "V_mean")
        connect("env.weibull_k", "weibull_k")
        connect("control.V_in", "V_in")
        connect("control.V_out", "V_out")
        connect("configuration.lifetime", "lifetime")


    def _connect_rawt_platform(self, modeling_options, connect):
        """Connections of the platform and the moorings to RAWT"""
        connect("env.rho_water", "rho_water")
        connect("env.water_depth", "water_depth")
        connect("floating.transition_piece_mass", "transition_piece_mass")
        connect("floatingse.pitch_period", "platform_pitch_period")
        platform, members = PlatformInputs(modeling_options), modeling_options["floating"]["members"]
        for k, name in enumerate(platform.names):
            idx = members["name2idx"][members["name"][k]]
            for x, _, _ in platform.member_inputs(k):
                if x in ("joint1", "joint2", "s_ghost1", "s_ghost2"):
                    source = f"floating.{name}:{x}"
                elif x == "mass_user":
                    source = f"floating.memgrp{idx}.member_mass_user"
                elif x in ("ballast_grid", "ballast_volume", "bulkhead_grid", "bulkhead_thickness"):
                    source = f"floating.memgrp{idx}.{x}"
                elif x.endswith("usr_grid"):
                    source = f"floating.memgrid{idx}.{x}"
                else:
                    source = f"floatingse.{name}.{x}"
                connect(source, f"{name}_{x}")
        connect("mooring.mooring_nodes", "mooring_nodes")
        for x, _ in platform.LINES:
            connect("mooring." + x, x)
        connect("mooring.line_breaking_load", "line_breaking_load")
        for k in range(platform.n_bodies):
            connect(f"floating.rigid_body_{k}_node", f"rigid_body_{k}_node")
            connect(f"floating.rigid_body_{k}_mass", f"rigid_body_{k}_mass")


class InverseDesign(ExplicitComponent):
    """
    Component that takes in an arbitrary set of user-defined inputs and computes
    the root-mean-square (RMS) difference between the values in the model and
    a set of reference values.

    This is useful for inverse design problems where we are trying to design a
    wind turbine system that has a certain set of properties. Specifically, we
    might be trying to match performance values from a report by allowing the
    optimizer to select the design variable values that most closely produce a
    system that has those properties.

    """

    def initialize(self):
        self.options.declare("opt_options")

    def setup(self):
        opt_options = self.options["opt_options"]

        # Loop through all of the keys in the inverse_design definition
        for name in opt_options["inverse_design"]:
            item = opt_options["inverse_design"][name]

            indices = item["indices"]

            # Grab the short name for each parameter to match
            short_name = name.replace(".", "_")

            # Only apply units if they're provided by the user
            if "units" in item:
                units = item["units"]
            else:
                units = None

            self.add_input(
                short_name,
                val=np.zeros(len(indices)),
                units=units,
            )

        # Create a singular output called objective
        self.add_output(
            "objective",
            val=0.0,
        )

    def compute(self, inputs, outputs):
        opt_options = self.options["opt_options"]

        total = 0.0
        # Loop through all of the keys in the inverse_design definition
        for name in opt_options["inverse_design"]:
            item = opt_options["inverse_design"][name]

            # Grab the short name for each parameter to match
            short_name = name.replace(".", "_")

            # Grab the reference value provided by the user
            ref_value = item["ref_value"]

            # Compute the mean square difference between the parameter
            # value outputted from the model and the reference value. Sum this
            # to `total` to get the total across all parameters
            total += np.sum(((inputs[short_name] - ref_value) / (np.abs(ref_value) + 1.0)) ** 2)

        # Take the square root of the total
        rms_total = np.sqrt(total)
        outputs["objective"] = rms_total

    def setup_partials(self):
        self.declare_partials("objective", "*")

    def compute_partials(self, inputs, partials):
        slopes, total = {}, 0.0
        for name, item in self.options["opt_options"]["inverse_design"].items():
            ref_value = np.asarray(item["ref_value"])
            weight = 1.0 / (np.abs(ref_value) + 1.0)
            short_name = name.replace(".", "_")
            error = (inputs[short_name] - ref_value) * weight
            slopes[short_name] = error * weight
            total += np.sum(error**2)
        for name, slope in slopes.items():  # the root has no derivative at a perfect match
            partials["objective", name] = slope / np.sqrt(total) if total > 0.0 else 0.0


class WindPark(om.Group):
    # Openmdao group to run the cost analysis of a wind park

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def _add_fatigue_failures(self, modeling_options):
        """Failures of the parts for which RAWT calculates the fatigue, for WOMBAT."""
        own, L = modeling_options["WISDEM"]["RAWT"], Layout(modeling_options)
        m, pile, shapes, connections, slopes = len(L.nodes) - 1, L.foot, {}, {}, {}
        places = np.arange(4 * m).reshape(2, m, 2)  # of the damage of the welds: end of a section, section, direction
        for name, at in (("monopile", slice(0, pile)), ("tower", slice(pile, m))):
            if places[:, at].size:
                shapes[name] = places[:, at].size
                connections["rawt.expected.damage", name] = dict(src_indices=places[:, at].ravel(), flat_src_indices=True)
        if own["blade_fatigue"]:
            laminates = modeling_options["rawt"]["laminates"]
            shapes["blade"], slopes["blade"] = (len(laminates), len(own["blade_sections"])), max(x[2] for x in laminates)
            connections["rawt.expected_parts.damage_blade", "blade"] = {}
        if own["drivetrain_fatigue"]:
            for name, n in zip(("shaft", "bedplate"), PLACES[bool(modeling_options["WISDEM"]["DriveSE"]["direct"])]):
                shapes[name] = n
                connections["rawt.expected_parts.damage_" + name, name] = {}
        uncertainty = modeling_options["WISDEM"]["OpEx"]["stress_uncertainty"]
        self.add_subsystem("fatigue_failures", FatigueFailures(shapes=shapes, slopes=slopes, stress_uncertainty=uncertainty))
        for (source, name), more in connections.items():
            self.connect(source, "fatigue_failures.damage_" + name, **more)
        self.connect("configuration.lifetime", "fatigue_failures.lifetime")
        if "monopile" in shapes:
            self.connect("fixedse.monopile_cost", "fatigue_failures.monopile_cost")
        self.connect("towerse.tower_cost", "fatigue_failures.tower_cost")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        self.add_subsystem("wt", WT_RNTA(modeling_options=modeling_options, opt_options=opt_options), promotes=["*"])

        model_bos = modeling_options["WISDEM"]["BOS"]["flag"]
        is_offshore = modeling_options["flags"]["offshore"]
        if model_bos:
            if is_offshore:
                self.add_subsystem(
                    "orbit",
                    Orbit(
                        floating=modeling_options["flags"]["floating"],
                        jacket=modeling_options["flags"]["jacket"],
                        jacket_legs=modeling_options["WISDEM"]["FixedBottomSE"]["n_legs"],
                        quiet=modeling_options["WISDEM"]["BOS"]["quiet"],
                        weather_file=modeling_options["WISDEM"]["BOS"]["weather_file"],
                        weather_series=modeling_options["WISDEM"]["BOS"]["weather_series"],
                        start_month=modeling_options["WISDEM"]["BOS"]["installation_start_month"],
                    ),
                )
            else:
                self.add_subsystem("landbosse", LandBOSSE())

        if modeling_options["flags"]["fatigue_failures"]:
            self._add_fatigue_failures(modeling_options)

        if modeling_options["flags"]["opex"]:
            if model_bos:
                if is_offshore:
                    scenario = "osw-floating" if modeling_options["flags"]["floating"] else "osw-fixed"
                    self.add_subsystem("wombat", Wombat(scenario=scenario))
                else:
                    self.add_subsystem("wombat", Wombat(scenario="lbw"))

        if modeling_options["flags"]["blade"]:
            self.add_subsystem("financese", PlantFinance(verbosity=modeling_options["General"]["verbosity"]))
            self.add_subsystem("outputs_2_screen", Outputs_2_Screen(verbosity=modeling_options["General"]["verbosity"]))

        # BOS inputs
        if model_bos:
            if is_offshore:
                # Inputs into ORBIT
                self.connect("configuration.rated_power", "orbit.turbine_rating")
                self.connect("env.water_depth", "orbit.site_depth")
                self.connect("costs.turbine_number", "orbit.number_of_turbines")
                self.connect("configuration.n_blades", "orbit.number_of_blades")
                self.connect("high_level_tower_props.hub_height", "orbit.hub_height")
                self.connect("blade.high_level_blade_props.rotor_diameter", "orbit.turbine_rotor_diameter")
                self.connect("tower_grid.height", "orbit.tower_length")
                if modeling_options["flags"]["tower"]:
                    self.connect("towerse.tower_mass", "orbit.tower_mass")
                if modeling_options["flags"]["monopile"]:
                    self.connect("fixedse.monopile_mass", "orbit.monopile_mass")
                    self.connect("fixedse.monopile_cost", "orbit.monopile_cost")
                    self.connect("monopile.height", "orbit.monopile_length")
                    self.connect("monopile.transition_piece_mass", "orbit.transition_piece_mass")
                    self.connect("monopile.transition_piece_cost", "orbit.transition_piece_cost")
                    self.connect("monopile.diameter", "orbit.monopile_diameter", src_indices=[0])
                elif modeling_options["flags"]["jacket"]:
                    self.connect("fixedse.r_foot", "orbit.jacket_r_foot")
                    self.connect("jacket.height", "orbit.jacket_length")
                    self.connect("fixedse.jacket_mass", "orbit.jacket_mass")
                    self.connect("fixedse.jacket_cost", "orbit.jacket_cost")
                    self.connect("jacket.transition_piece_mass", "orbit.transition_piece_mass")
                    self.connect("jacket.transition_piece_cost", "orbit.transition_piece_cost")
                elif modeling_options["flags"]["floating"]:
                    self.connect("mooring.n_lines", "orbit.num_mooring_lines")
                    self.connect("floatingse.line_mass", "orbit.mooring_line_mass", src_indices=[0])
                    self.connect("mooring.line_diameter", "orbit.mooring_line_diameter", src_indices=[0])
                    self.connect("mooring.unstretched_length", "orbit.mooring_line_length", src_indices=[0])
                    self.connect("floatingse.mooring_anchor_mass", "orbit.anchor_mass", src_indices=[0])
                    self.connect("floatingse.line_cost", "orbit.mooring_line_cost", src_indices=[0])
                    self.connect("floatingse.mooring_anchor_cost", "orbit.mooring_anchor_cost", src_indices=[0])
                    self.connect("floating.transition_piece_mass", "orbit.transition_piece_mass")
                    self.connect("floating.transition_piece_cost", "orbit.transition_piece_cost")
                    self.connect("floatingse.platform_cost", "orbit.floating_substructure_cost")
                if modeling_options["flags"]["drivetrain"]:
                    self.connect("drivese.nacelle_mass", "orbit.nacelle_mass")
                self.connect("rotorse.blade_mass", "orbit.blade_mass")
                self.connect("tcc.turbine_cost_kW", "orbit.turbine_capex")
                self.connect("rotorse.wt_class.V_mean", "orbit.site_mean_windspeed")
                self.connect("rotorse.rp.powercurve.rated_V", "orbit.turbine_rated_windspeed")
                self.connect("bos.plant_turbine_spacing", "orbit.plant_turbine_spacing")
                self.connect("bos.plant_row_spacing", "orbit.plant_row_spacing")
                self.connect("bos.commissioning_cost_kW", "orbit.commissioning_cost_kW")
                self.connect("bos.decommissioning_cost_kW", "orbit.decommissioning_cost_kW")
                self.connect("bos.distance_to_substation", "orbit.plant_substation_distance")
                self.connect("bos.distance_to_interconnection", "orbit.interconnection_distance")
                self.connect("bos.site_distance", "orbit.site_distance")
                self.connect("bos.distance_to_landfall", "orbit.site_distance_to_landfall")
                self.connect("bos.port_cost_per_month", "orbit.port_cost_per_month")
                self.connect("bos.construction_insurance", "orbit.construction_insurance")
                self.connect("bos.construction_financing", "orbit.construction_financing")
                self.connect("bos.contingency", "orbit.contingency")
                self.connect("bos.site_auction_price", "orbit.site_auction_price")
                self.connect("bos.site_assessment_cost", "orbit.site_assessment_cost")
                self.connect("bos.construction_plan_cost", "orbit.construction_plan_cost")
                self.connect("bos.installation_plan_cost", "orbit.installation_plan_cost")
                self.connect("bos.boem_review_cost", "orbit.boem_review_cost")
            else:
                # Inputs into LandBOSSE
                self.connect("high_level_tower_props.hub_height", "landbosse.hub_height_meters")
                self.connect("costs.turbine_number", "landbosse.num_turbines")
                self.connect("tcc.turbine_cost_kW", "landbosse.turbine_capex_kW")
                self.connect("configuration.rated_power", "landbosse.turbine_rating_MW")
                self.connect("env.shear_exp", "landbosse.wind_shear_exponent")
                self.connect("blade.high_level_blade_props.rotor_diameter", "landbosse.rotor_diameter_m")
                self.connect("configuration.n_blades", "landbosse.number_of_blades")
                if modeling_options["flags"]["blade"]:
                    self.connect("rotorse.rp.powercurve.rated_T", "landbosse.rated_thrust_N")
                    self.connect("rotorse.wt_class.V_extreme50", "landbosse.gust_velocity_m_per_s")
                    self.connect("blade.compute_coord_xy_dim.projected_area", "landbosse.blade_surface_area")
                self.connect("towerse.tower_mass", "landbosse.tower_mass")
                if modeling_options["flags"]["drivetrain"]:
                    self.connect("drivese.nacelle_mass", "landbosse.nacelle_mass")
                    self.connect("drivese.hub_system_mass", "landbosse.hub_mass")
                self.connect("rotorse.blade_mass", "landbosse.blade_mass")
                self.connect("tower_grid.foundation_height", "landbosse.foundation_height")
                self.connect("bos.plant_turbine_spacing", "landbosse.turbine_spacing_rotor_diameters")
                self.connect("bos.plant_row_spacing", "landbosse.row_spacing_rotor_diameters")
                self.connect("bos.commissioning_cost_kW", "landbosse.commissioning_cost_kW")
                self.connect("bos.decommissioning_cost_kW", "landbosse.decommissioning_cost_kW")
                self.connect("bos.distance_to_substation", "landbosse.trench_len_to_substation_km")
                self.connect("bos.distance_to_interconnection", "landbosse.distance_to_interconnect_mi")
                self.connect("bos.interconnect_voltage", "landbosse.interconnect_voltage_kV")

        # OPEX inputs
        if modeling_options["flags"]["opex"] and model_bos:
            self.connect("configuration.lifetime", "wombat.years")
            self.connect("opex.workday_start", "wombat.workday_start")
            self.connect("opex.workday_end", "wombat.workday_end")
            self.connect("opex.equipment_dispatch_distance", "wombat.equipment_dispatch_distance")
            self.connect("opex.n_ctv", "wombat.n_ctv")
            self.connect("opex.n_hlv", "wombat.n_hlv")
            self.connect("opex.n_tugboat", "wombat.n_tugboat")
            self.connect("opex.port_workday_start", "wombat.port_workday_start")
            self.connect("opex.port_workday_end", "wombat.port_workday_end")
            self.connect("opex.n_port_crews", "wombat.n_port_crews")
            self.connect("opex.max_port_operations", "wombat.max_port_operations")
            self.connect("opex.repair_port_distance", "wombat.repair_port_distance")
            self.connect("opex.maintenance_start", "wombat.maintenance_start")
            self.connect("opex.non_operational_start", "wombat.non_operational_start")
            self.connect("opex.non_operational_end", "wombat.non_operational_end")
            self.connect("opex.reduced_speed_start", "wombat.reduced_speed_start")
            self.connect("opex.reduced_speed_end", "wombat.reduced_speed_end")
            self.connect("opex.reduced_speed", "wombat.reduced_speed")
            self.connect("opex.random_seed", "wombat.random_seed")
            if modeling_options["flags"]["fatigue_failures"]:
                self.connect("fatigue_failures.failures", "wombat.fatigue_failures")
            self.connect("tcc.turbine_cost_kW", "wombat.turbine_capex_kw")
            self.connect("configuration.rated_power", "wombat.turbine_capacity")

            if is_offshore:
                self.connect("orbit.layout", "wombat.layout")
                self.connect("orbit.capacity", "wombat.project_capacity")
            else:
                self.connect("landbosse.layout", "wombat.layout")
                self.connect("landbosse.capacity", "wombat.project_capacity")

        # Inputs to plantfinancese from wt group
        if modeling_options["flags"]["blade"]:
            self.connect("rotorse.rp.AEP", "financese.turbine_aep")
            self.connect("tcc.turbine_cost_kW", "financese.tcc_per_kW")

            if modeling_options["flags"]["bos"]:
                if is_offshore:
                    self.connect("orbit.total_capex_kW", "financese.bos_per_kW")
                else:
                    self.connect("landbosse.total_capex_kW", "financese.bos_per_kW")
            else:
                self.connect("costs.bos_per_kW", "financese.bos_per_kW")

            # Inputs to plantfinancese from input yaml
            if modeling_options["flags"]["control"]:
                self.connect("configuration.rated_power", "financese.machine_rating")
            self.connect("costs.turbine_number", "financese.turbine_number")
            if modeling_options["flags"]["opex"] and model_bos:
                self.connect("wombat.annual_opex_per_kW", "financese.opex_per_kW")
                self.connect("wombat.energy_availability", "financese.availability")
            else:
                self.connect("costs.opex_per_kW", "financese.opex_per_kW")
            self.connect("costs.offset_tcc_per_kW", "financese.offset_tcc_per_kW")
            self.connect("costs.wake_loss_factor", "financese.wake_loss_factor")
            self.connect("costs.fixed_charge_rate", "financese.fixed_charge_rate")
            self.connect("costs.electricity_price", "financese.electricity_price")
            self.connect("costs.reserve_margin_price", "financese.reserve_margin_price")
            self.connect("costs.capacity_credit", "financese.capacity_credit")
            self.connect("costs.benchmark_price", "financese.benchmark_price")

        # Connections to outputs to screen
        if modeling_options["flags"]["blade"]:
            self.connect("rotorse.rp.AEP", "outputs_2_screen.aep")
            self.connect("financese.lcoe", "outputs_2_screen.lcoe")
            self.connect("rotorse.blade_mass", "outputs_2_screen.blade_mass")
            self.connect("rotorse.rs.tip_pos.tip_deflection", "outputs_2_screen.tip_deflection")
