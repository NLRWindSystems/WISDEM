import openmdao.api as om

from wisdem.rotorse.deflected_blade import blade_deflects
from wisdem.rotorse.blade_cost import BladeCost, BladeSplit, TotalBladeCosts
from wisdem.rotorse.rotor_power import RotorPower, NoStallConstraint
from wisdem.commonse.component import ExplicitComponent
from wisdem.commonse.turbine_class import TurbineClass
from wisdem.rotorse.rotor_structure import RotorStructure
from wisdem.rotorse.rotor_elasticity import RotorElasticity
from wisdem.ccblade.ccblade_component import CCBladeTwist


class RotorAngles(ExplicitComponent):
    """
    Cone and tilt with the signs of the coordinate systems of RotorSE and CCBlade.

    The geometry file has positive angles for both upwind and downwind rotors: the blades lean away from the tower, and the
    hub is at the higher end of the shaft.  In RotorSE, a positive cone leans the blades upwind, and a positive tilt lifts
    the upwind end of the shaft, so that both angles are negative for a downwind rotor.

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    cone : float, [deg]
        Cone angle, positive away from the tower
    uptilt : float, [deg]
        Shaft tilt, positive with the hub at the higher end

    Returns
    -------
    precone : float, [deg]
        Cone angle, positive in upwind direction
    tilt : float, [deg]
        Rotation about the y-axis of the yaw-aligned coordinate system
    """

    def setup(self):
        self.add_discrete_input("upwind", True)
        self.add_input("cone", 0.0, units="deg")
        self.add_input("uptilt", 0.0, units="deg")
        self.add_output("precone", 0.0, units="deg")
        self.add_output("tilt", 0.0, units="deg")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        side = 1.0 if discrete_inputs["upwind"] else -1.0
        outputs["precone"] = side * inputs["cone"]
        outputs["tilt"] = side * inputs["uptilt"]

    def setup_partials(self):
        self.declare_partials("precone", "cone")
        self.declare_partials("tilt", "uptilt")

    def compute_partials(self, inputs, partials, discrete_inputs):
        side = 1.0 if discrete_inputs["upwind"] else -1.0
        partials["precone", "cone"] = partials["tilt", "uptilt"] = side


class RotorSEProp(om.Group):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        ivc = om.IndepVarComp()
        ivc.add_discrete_output("hubloss", val=modeling_options["WISDEM"]["RotorSE"]["hubloss"])
        ivc.add_discrete_output("tiploss", val=modeling_options["WISDEM"]["RotorSE"]["tiploss"])
        ivc.add_discrete_output("wakerotation", val=modeling_options["WISDEM"]["RotorSE"]["wakerotation"])
        ivc.add_discrete_output("usecd", val=modeling_options["WISDEM"]["RotorSE"]["usecd"])
        ivc.add_discrete_output("nSector", val=modeling_options["WISDEM"]["RotorSE"]["n_sector"])
        self.add_subsystem("ivc", ivc, promotes=["*"])
        
        promoteGeom = [
            "A",
            "EA",
            "EIxx",
            "EIyy",
            "EIxy",
            "GJ",
            "rhoA",
            "rhoJ",
            "xu_spar",
            "xl_spar",
            "yu_spar",
            "yl_spar",
            "xu_te",
            "xl_te",
            "yu_te",
            "yl_te",
        ]

        promoteCC = [
            "chord",
            "theta",
            "r",
            "Rtip",
            "Rhub",
            "hub_height",
            "precone",
            "tilt",
            "precurve",
            "presweep",
            "airfoils_aoa",
            "airfoils_Re",
            "airfoils_cl",
            "airfoils_cd",
            "airfoils_cm",
            "nBlades",
            ("rho", "rho_air"),
            ("mu", "mu_air"),
            "shearExp",
            "hubloss",
            "tiploss",
            "wakerotation",
            "usecd",
            "nSector",
            "yaw",
        ]

        self.add_subsystem(
            "ccblade",
            CCBladeTwist(modeling_options=modeling_options, opt_options=opt_options),
            promotes=promoteCC + ["pitch", "tsr", "precurveTip", "presweepTip"],
        )  # Run standalone CCBlade and possibly determine optimal twist from user-defined margin to stall

        self.add_subsystem("wt_class", TurbineClass())

        re_promote_add = ["r", "blade_mass", "blade_cg_hubcs", "blade_moment_of_inertia",
                          "mass_all_blades", "I_all_blades"]
        if not modeling_options["user_elastic"]["blade"]:
            re_promote_add = re_promote_add + ["chord", "theta", "precurve", "presweep"]
        self.add_subsystem(
            "re",
            RotorElasticity(modeling_options=modeling_options, opt_options=opt_options),
            promotes=promoteGeom + re_promote_add,
        )

        # If monolithic blades and not user defined elastic properties, add the blade cost component
        if modeling_options["WISDEM"]["RotorSE"]["id_joint_position"] == 0 and not modeling_options["user_elastic"]["blade"]:
            # Can't estimate blade cost with user defined blade elastic properties
            n_span = modeling_options["WISDEM"]["RotorSE"]["n_span"]
            self.add_subsystem(
                "rc", BladeCost(mod_options=modeling_options, opt_options=opt_options, n_span=n_span, root=True)
            )

            if modeling_options["WISDEM"]["RotorSE"]["id_joint_position"] == 0:
                self.add_subsystem("total_bc", TotalBladeCosts(modeling_options=modeling_options))        
                self.connect("rc.total_blade_cost", "total_bc.inner_blade_cost")



class RotorSEPerf(om.Group):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        promoteGeom = [
            "A",
            "EA",
            "EIxx",
            "EIyy",
            "EIxy",
            "GJ",
            "rhoA",
            "rhoJ",
            "xu_spar",
            "xl_spar",
            "yu_spar",
            "yl_spar",
            "xu_te",
            "xl_te",
            "yu_te",
            "yl_te",
        ]

        promoteCC = [
            "chord",
            "theta",
            "r",
            "Rtip",
            "Rhub",
            "hub_height",
            "precone",
            "tilt",
            "precurve",
            "presweep",
            "airfoils_aoa",
            "airfoils_Re",
            "airfoils_cl",
            "airfoils_cd",
            "airfoils_cm",
            "nBlades",
            ("rho", "rho_air"),
            ("mu", "mu_air"),
            "shearExp",
            "hubloss",
            "tiploss",
            "wakerotation",
            "usecd",
            "nSector",
            "yaw",
        ]

        self.add_subsystem(
            "rp",
            RotorPower(modeling_options=modeling_options),
            promotes=promoteCC + ["precurveTip", "presweepTip", ("tsr_operational", "tsr"), ("control_pitch", "pitch"), "min_pitch_limit"],
        )

        self.add_subsystem(
            "stall_check",
            NoStallConstraint(modeling_options=modeling_options),
            promotes=["s", "airfoils_aoa", "airfoils_cl", "airfoils_cd", "airfoils_cm"],
        )

        # promotion list for RotorStructure
        promoteRS = ["precurveTip", "presweepTip", "blade_cg_hubcs"]
        if not modeling_options["user_elastic"]["blade"]:
            # Can't promote s when designConstraint component is not added
            promoteRS = promoteRS+["s"]

        self.add_subsystem(
            "rs",
            RotorStructure(modeling_options=modeling_options, opt_options=opt_options, freq_run=False),
            promotes=promoteGeom + promoteCC + promoteRS,
        )

        if modeling_options["WISDEM"]["RotorSE"]["id_joint_position"] > 0 and not modeling_options["user_elastic"]["blade"]:
            self.add_subsystem("split", BladeSplit(mod_options=modeling_options, opt_options=opt_options))
            n_span_in = modeling_options["WISDEM"]["RotorSE"]["id_joint_position"] + 1
            n_span_out = (
                modeling_options["WISDEM"]["RotorSE"]["n_span"]
                - modeling_options["WISDEM"]["RotorSE"]["id_joint_position"]
            )
            self.add_subsystem(
                "rc_in", BladeCost(mod_options=modeling_options, opt_options=opt_options, n_span=n_span_in, root=True)
            )
            self.add_subsystem(
                "rc_out",
                BladeCost(mod_options=modeling_options, opt_options=opt_options, n_span=n_span_out, root=False),
            )
            # Inner blade portion inputs
            self.connect("split.blade_length_inner", "rc_in.blade_length")
            self.connect("split.s_inner", "rc_in.s")
            self.connect("split.chord_inner", "rc_in.chord")
            self.connect("split.coord_xy_interp_inner", "rc_in.coord_xy_interp")
            self.connect("split.layer_thickness_inner", "rc_in.layer_thickness")
            self.connect("split.layer_start_nd_inner", "rc_in.layer_start_nd")
            self.connect("split.layer_end_nd_inner", "rc_in.layer_end_nd")
            self.connect("split.web_start_nd_inner", "rc_in.web_start_nd")
            self.connect("split.web_end_nd_inner", "rc_in.web_end_nd")
            # Outer blade portion inputs
            self.connect("split.blade_length_outer", "rc_out.blade_length")
            self.connect("split.s_outer", "rc_out.s")
            self.connect("split.chord_outer", "rc_out.chord")
            self.connect("split.coord_xy_interp_outer", "rc_out.coord_xy_interp")
            self.connect("split.layer_thickness_outer", "rc_out.layer_thickness")
            self.connect("split.layer_start_nd_outer", "rc_out.layer_start_nd")
            self.connect("split.layer_end_nd_outer", "rc_out.layer_end_nd")
            self.connect("split.web_start_nd_outer", "rc_out.web_start_nd")
            self.connect("split.web_end_nd_outer", "rc_out.web_end_nd")

            self.add_subsystem("total_bc", TotalBladeCosts(modeling_options=modeling_options))

            self.connect("rc_in.total_blade_cost", "total_bc.inner_blade_cost")
            self.connect("rc_out.total_blade_cost", "total_bc.outer_blade_cost")

        # Connection from ra to rs for the rated conditions
        self.connect("rp.gust.V_gust", ["rs.aero_gust.V_load", "rs.aero_hub_loads.V_load"])
        self.connect(
            "rp.powercurve.rated_Omega", ["rs.Omega_load", "rs.tot_loads_gust.aeroloads_Omega"]
        )
        if not modeling_options["user_elastic"]["blade"]:
            # constr is not available when user defined blade elastic properties are used
            # TODO YL: move it back when constr is available for user defined blade elastic properties
            self.connect("rp.powercurve.rated_Omega", "rs.constr.rated_Omega")
        self.connect("rp.powercurve.rated_pitch", ["rs.pitch_load", "rs.tot_loads_gust.aeroloads_pitch"])

        # Connections to the stall check
        if modeling_options["flags"]["blade"]:
            self.connect("rp.powercurve.aoa_regII", "stall_check.aoa_along_span")



class RotorSE(om.Group):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        
        self.add_subsystem("prop", RotorSEProp(modeling_options=modeling_options), promotes=["*"])
        self.add_subsystem("perf", RotorSEPerf(modeling_options=modeling_options), promotes=["*"])

        # Stiffness and inertia of the sections for the deflected shape
        for k in ("K", "I"):
            if blade_deflects(modeling_options["WISDEM"]["RotorSE"]):
                self.connect("re." + k, "rs." + k)
            if modeling_options["WISDEM"]["RotorSE"].get("aeroelastic_performance", False):
                self.connect("re." + k, "rp." + k)

        # Connections to RotorPower
        self.connect("wt_class.V_mean", "rp.cdf.xbar")
        self.connect("wt_class.V_mean", "rp.gust.V_mean")

        # Connections to the stall check
        if not modeling_options["flags"]["blade"]:
            self.connect("ccblade.alpha", "stall_check.aoa_along_span")
            
