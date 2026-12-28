import numpy as np
import openmdao.api as om

from wisdem.drivetrainse.generator import Generator
from wisdem.optimization_drivers.whole_numbers import optimize_whole_numbers

opt_flag = False
n_pc = 20

# Example optimization of a geared, medium-speed generator for costs on a 15 MW turbine with a gear ratio of 120
prob = om.Problem(reports=False)
prob.model = Generator(design="ms_pmsg", n_pc=n_pc)

if opt_flag:
    # add optimizer and set-up problem.  Numbers of poles and turns may be fractions at first.
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options["optimizer"] = "SLSQP"
    prob.driver.options["maxiter"] = 300

    # Design variables
    prob.model.add_design_var("rad_ag", lower=0.5, upper=2.0)
    prob.model.add_design_var("len_s", lower=0.5, upper=2.5)
    prob.model.add_design_var("len_ag", lower=0.006, upper=0.009, ref=1e-2)
    prob.model.add_design_var("h_s", lower=0.04, upper=0.15, ref=1e-1)
    prob.model.add_design_var("slot_width_ratio_stator", lower=0.3, upper=0.6)
    prob.model.add_design_var("pole_pairs", lower=4.0, upper=10.0, ref=1e1)
    prob.model.add_design_var("turns_per_coil", lower=1.0, upper=12.0)
    prob.model.add_design_var("h_m", lower=0.005, upper=0.075, ref=1e-2)
    prob.model.add_design_var("h_yr", lower=0.02, upper=0.25, ref=1e-1)
    prob.model.add_design_var("h_ys", lower=0.02, upper=0.25, ref=1e-1)
    prob.model.add_design_var("cylinder_thickness_rotor", lower=0.045, upper=0.25, ref=1e-1)
    prob.model.add_design_var("cylinder_thickness_stator", lower=0.045, upper=0.25, ref=1e-1)

    # What the cooling allows.  Without these limits the optimum is a tiny machine that would melt.
    prob.model.add_constraint("con_current_density", lower=0.0)
    prob.model.add_constraint("con_electrical_loading", lower=0.0, ref=1e4)
    prob.model.add_constraint("con_torque", lower=0.0)
    # Voltage for a converter with 3.3 kV between the phases, and a power factor of the generator of at least 0.95
    prob.model.add_constraint("no_load_voltage_rated", lower=0.9 * 3300 / np.sqrt(3), upper=1.1 * 3300 / np.sqrt(3), ref=1e3)
    prob.model.add_constraint("reactance_ratio", upper=np.sin(2 * np.arccos(0.95)), indices=[-1])
    # The iron must not saturate, and a short circuit must not demagnetize the magnets
    prob.model.add_constraint("B_tmax", upper=1.8)
    prob.model.add_constraint("B_symax", upper=1.6)
    prob.model.add_constraint("B_rymax", upper=1.6)
    prob.model.add_constraint("B_magnet_min", lower=0.2)
    prob.model.add_constraint("slot_aspect_ratio_stator", lower=2.0, upper=8.0)
    prob.model.add_constraint("eandm_efficiency", lower=0.98, ref=1e-1, indices=[-1])
    # Structure
    for name in ("radial_rotor", "radial_stator", "tangential_rotor", "tangential_stator"):
        prob.model.add_constraint("con_" + name, lower=0.0, ref=1e-3)
    for name in ("axial_rotor", "axial_stator"):
        prob.model.add_constraint("con_" + name, lower=0.0, ref=1e-2)

    prob.model.add_objective("generator_cost", ref=1e5)

prob.setup()

# Target machine parameters
prob["machine_rating"] = 15e6
prob["shaft_rpm"] = 120 * np.linspace(5.0, 7.49, n_pc)

# What cooling with air allows, from Barter et al., Applied Energy 344 (2023).  These are high values: generators of
# manufacturers are often heavier.
prob["current_density_allow"] = 6.0
prob["electrical_loading_allow"] = 65e3
prob["shear_stress_allow"] = 50e3

# Winding: the phases have parallel paths because the voltage needs few turns in series.
# The number of poles has to be a multiple of the number of paths.
prob["slots_per_pole_phase_stator"] = 2
prob["coil_span_stator"] = 5.0 / 6.0
prob["parallel_paths"] = 4
prob["turns_per_coil"] = 2.0
prob["pole_pairs"] = 10.0

# Active parts
prob["rad_ag"] = 0.90
prob["len_s"] = 0.74
prob["len_ag"] = 0.006
prob["h_s"] = 0.05
prob["slot_width_ratio_stator"] = 0.375
prob["h_m"] = 0.017
prob["h_yr"] = 0.07
prob["h_ys"] = 0.07
prob["ratio_mw2pp"] = 0.7
prob["B_r"] = 1.279
prob["k_fes"] = 0.95

# Structure
prob["D_shaft"] = 0.6
prob["cylinder_thickness_rotor"] = 0.045
prob["cylinder_thickness_stator"] = 0.045
prob["n_arms_rotor"] = 6.0
prob["arm_width_rotor"] = 0.2
prob["arm_depth_rotor"] = 0.4
prob["arm_thickness_rotor"] = 0.02
prob["n_arms_stator"] = 5.0
prob["arm_width_stator"] = 0.2
prob["arm_depth_stator"] = 0.3
prob["arm_thickness_stator"] = 0.02
prob["radial_allow_percent"] = 10.0
prob["axial_allow_percent"] = 2.0
prob["E"] = 2e11
prob["G"] = 79.3e9

# Specific costs
prob["C_Cu"] = 7.3  # Unit cost of Copper $/kg
prob["C_Fe"] = 1.56  # Unit cost of Iron $/kg
prob["C_Fes"] = 4.44  # specific cost of Structural_mass $/kg
prob["C_PM"] = 66.72

# Run optimization
if opt_flag:
    # The number of pole pairs is a multiple of 2 for 4 parallel paths
    relaxed, best = optimize_whole_numbers(prob, {"pole_pairs": 2, "turns_per_coil": 1})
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
