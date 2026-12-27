import numpy as np
import openmdao.api as om

from wisdem.drivetrainse.generator import Generator
from wisdem.optimization_drivers.whole_numbers import optimize_whole_numbers

opt_flag = False
n_pc = 20

# Example optimization of a generator for costs on a 5 MW reference turbine
prob = om.Problem(reports=False)
prob.model = Generator(design="eesg", n_pc=n_pc)

if opt_flag:
    # add optimizer and set-up problem.  Numbers of poles, turns and arms may be fractions at first.
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options["optimizer"] = "SLSQP"
    prob.driver.options["tol"] = 1e-5

    # Target efficiency.  About 0.918 is the highest that these constraints allow
    Eta_Target = 0.910

    eps = 1e-6

    # Set up design variables and bounds for a SCIG designed for a 5MW turbine
    # Design variables
    prob.model.add_design_var("rad_ag", lower=0.5, upper=9.0)
    prob.model.add_design_var("len_s", lower=0.5, upper=2.5)
    prob.model.add_design_var("h_s", lower=0.06, upper=0.15, ref=1e-1)
    prob.model.add_design_var("pole_pairs", lower=40.0, upper=300.0, ref=1e2)
    prob.model.add_design_var("field_turns", lower=10, upper=300, ref=1e2)
    prob.model.add_design_var("field_current", lower=1, upper=500, ref=1e2)
    prob.model.add_design_var("n_arms_rotor", lower=5.0, upper=15.0, ref=1e1)
    prob.model.add_design_var("h_yr", lower=0.01, upper=0.25, ref=1e-1)
    prob.model.add_design_var("h_ys", lower=0.01, upper=0.25, ref=1e-1)
    prob.model.add_design_var("arm_width_rotor", lower=0.1, upper=1.5)
    prob.model.add_design_var("arm_depth_rotor", lower=0.1, upper=1.5)
    prob.model.add_design_var("arm_thickness_rotor", lower=0.001, upper=0.2, ref=1e-1)
    prob.model.add_design_var("n_arms_stator", lower=5.0, upper=15.0, ref=1e1)
    prob.model.add_design_var("arm_width_stator", lower=0.1, upper=1.5)
    prob.model.add_design_var("arm_depth_stator", lower=0.1, upper=1.5)
    prob.model.add_design_var("arm_thickness_stator", lower=0.001, upper=0.2, ref=1e-1)

    # Constraints
    prob.model.add_constraint("B_gfm", lower=0.617031, upper=1.057768)
    prob.model.add_constraint("B_pc", upper=2.0)
    prob.model.add_constraint("E_p", lower=500.0, upper=5000.0, ref=1e3, indices=[-1])
    prob.model.add_constraint("field_current_density", upper=6.0)
    prob.model.add_constraint("n_brushes", upper=6)
    prob.model.add_constraint("Power_ratio", upper=2 - eps)
    prob.model.add_constraint("tau_p", lower=0.04, upper=0.2, ref=1e-1)
    prob.model.add_constraint("B_symax", upper=2.0 - eps)
    prob.model.add_constraint("B_rymax", upper=2.0 - eps)
    prob.model.add_constraint("B_tmax", upper=2.0 - eps)
    prob.model.add_constraint("B_g", lower=0.7, upper=1.2)
    prob.model.add_constraint("con_radial_stator", lower=0.0 + eps, ref=1e-4)
    prob.model.add_constraint("con_tangential_stator", lower=0.0 + eps, ref=1e-3)
    prob.model.add_constraint("con_axial_stator", lower=0.0 + eps, ref=1e-2)
    prob.model.add_constraint("con_radial_rotor", lower=0.0 + eps, ref=1e-4)
    prob.model.add_constraint("con_axial_rotor", lower=0.0 + eps, ref=1e-2)
    prob.model.add_constraint("con_torque", lower=0.0 + eps, ref=1e1)
    prob.model.add_constraint("con_arm_width_stator", lower=0.0 - eps, ref=1e-2)
    prob.model.add_constraint("electrical_loading", upper=60000.0 - eps, ref=1e5, indices=[-1])
    prob.model.add_constraint("current_density_stator", upper=6.0)
    prob.model.add_constraint("conductor_area_stator", lower=5.0, upper=300, ref=1e2)
    prob.model.add_constraint("K_rad", lower=0.2 + eps, upper=0.27)
    prob.model.add_constraint("slot_aspect_ratio_stator", lower=4.0, upper=10.0)
    prob.model.add_constraint("generator_efficiency", lower=Eta_Target, ref=1e-1, indices=[-1])
    prob.model.add_constraint("con_tangential_rotor", lower=0.0 + eps, ref=1e-3)
    prob.model.add_constraint("con_arm_width_rotor", lower=0.0 + eps, ref=1e-2)

    Objective_function = "generator_cost"
    prob.model.add_objective(Objective_function, scaler=1e-6)


prob.setup()

# Specify Target machine parameters
prob["machine_rating"] = 5000000.0
prob["rated_torque"] = 4.143289e6
prob["shaft_rpm"] = np.linspace(2, 12.1, n_pc)  # 8.68                # rpm 9.6
prob["shear_stress_allow"] = 48.373e3
# Initial design variables
prob["rad_ag"] = 3.2
prob["len_s"] = 1.4
prob["h_s"] = 0.060
prob["pole_pairs"] = 59.0
prob["field_current"] = 69
prob["field_turns"] = 100
prob["h_ys"] = 0.130
prob["h_yr"] = 0.120
prob["n_arms_stator"] = 5
prob["arm_width_stator"] = 0.470
prob["n_arms_rotor"] = 5
prob["arm_width_rotor"] = 0.480
prob["arm_depth_rotor"] = 0.510
prob["arm_depth_stator"] = 0.400
prob["arm_thickness_rotor"] = 0.140
prob["arm_thickness_stator"] = 0.070
prob["D_shaft"] = 2 * 0.43  # 10MW: 0.523950817,#5MW: 0.43, #3MW:0.363882632 #1.5MW: 0.2775  0.75MW: 0.17625
prob["slots_per_pole_phase_stator"] = 2
# ---------------------------------------------------
prob["E"] = 2e11
prob["G"] = 79.3e9

# Specific costs
prob["C_Cu"] = 4.786  # Unit cost of Copper $/kg
prob["C_Fe"] = 0.556  # Unit cost of Iron $/kg
prob["C_Fes"] = 0.50139  # specific cost of Structural_mass $/kg
prob["C_PM"] = 95.0

# Material properties
prob["rho_Fe"] = 7700.0  # Steel density Kg/m3
prob["rho_Fes"] = 7850  # structural Steel density Kg/m3
prob["rho_Copper"] = 8900.0  # copper density Kg/m3

# Run optimization
if opt_flag:
    # Whole numbers of poles, turns and arms: each one is fixed at the better one of its neighbors, with all else optimized again
    relaxed, best = optimize_whole_numbers(prob, {"pole_pairs": 1, "field_turns": 1, "n_arms_rotor": 1, "n_arms_stator": 1})
    print("Objective with fractions {:.4f}, and with whole numbers {:.4f}".format(relaxed, best))
else:
    prob.run_model()

prob.model.list_inputs(units=True)
prob.model.list_outputs(units=True)
print("Efficiency table:")
print(" rpm     converter  transformer  generator   ")
print("-------------------------------------------")
print(np.c_[prob["shaft_rpm"],
            prob["converter_efficiency"],
            prob["transformer_efficiency"],
            prob["generator_efficiency"],
            ])
