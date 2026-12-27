# Import the modules
import numpy as np
import openmdao.api as om

from wisdem.drivetrainse.generator import Generator
from wisdem.optimization_drivers.whole_numbers import optimize_whole_numbers

# ---

# Problem setup

# Whether or not to run optimization
opt_flag = False

# Number of points in efficiency table
n_pc = 20

# Initialize problem instance
prob = om.Problem(reports=False)
prob.model = Generator(design="pmsg_outer", n_pc=n_pc)
# ---

# Pose optimization problem
if opt_flag:
    # Add optimizer and set-up problem.  The number of pole pairs may be a fraction at first.
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options["optimizer"] = "SLSQP"
    prob.driver.options["tol"] = 1e-6

    # prob.driver = om.pyOptSparseDriver()
    # prob.driver.options["optimizer"] = 'CONMIN' # 'SNOPT'

    # Target efficiency
    Eta_Target = 0.955

    # Design variables
    prob.model.add_design_var("rad_ag", lower=3.0, upper=6.0)
    prob.model.add_design_var("len_s", lower=1.5, upper=2.5)
    prob.model.add_design_var("h_s", lower=0.1, upper=1.00)
    prob.model.add_design_var("pole_pairs", lower=50.0, upper=100.0, ref=1e2)
    prob.model.add_design_var("h_m", lower=0.01, upper=0.2, ref=1e-1)
    prob.model.add_design_var("h_yr", lower=0.035, upper=0.22, ref=1e-1)
    prob.model.add_design_var("h_ys", lower=0.035, upper=0.22, ref=1e-1)
    prob.model.add_design_var("B_tmax", lower=1, upper=2.0)
    prob.model.add_design_var("current_density_design", lower=2.0, upper=6.0, ref=1e1)
    prob.model.add_design_var("disc_thickness_rotor", lower=0.05, upper=0.3, ref=1e-1)
    prob.model.add_design_var("disc_thickness_stator", lower=0.05, upper=0.3, ref=1e-1)
    prob.model.add_design_var("cylinder_thickness_stator", lower=0.04, upper=0.2, ref=1e-1)
    prob.model.add_design_var("cylinder_thickness_rotor", lower=0.04, upper=0.2, ref=1e-1)

    # Constraints
    prob.model.add_constraint("B_symax", lower=0.0, upper=2.0)
    prob.model.add_constraint("B_rymax", lower=0.0, upper=2.0)
    prob.model.add_constraint("tooth_width_stator", lower=0.01, ref=1e-2)
    prob.model.add_constraint("B_g", lower=1.19, upper=1.2)
    prob.model.add_constraint("conductor_area_stator", lower=5.0, upper=3000, ref=1e3)
    prob.model.add_constraint("K_rad", lower=0.15, upper=0.3)
    prob.model.add_constraint("slot_aspect_ratio_stator", lower=4.0, upper=10.0)
    prob.model.add_constraint("generator_efficiency", lower=Eta_Target, indices=[-1])
    prob.model.add_constraint("electrical_loading", upper=110000.0, ref=1e5, indices=[-1])
    prob.model.add_constraint("con_torque", lower=0.0, ref=1e1)
    prob.model.add_constraint("slot_fill_stator", upper=0.65)
    prob.model.add_constraint("con_radial_rotor", lower=0.0, ref=1e-3)
    prob.model.add_constraint("con_axial_rotor", lower=0.0, ref=1e-2)
    prob.model.add_constraint("con_radial_stator", lower=0.0, ref=1e-3)
    prob.model.add_constraint("con_axial_stator", lower=0.0, ref=1e-2)

    Objective_function = "generator_cost"
    prob.model.add_objective(Objective_function, scaler=1e-5)
    # ----

# Input parameter initialization
prob.setup()

# Specify Target machine parameters
prob["machine_rating"] = 15e6
prob["shaft_rpm"] = np.linspace(5.0, 7.56, n_pc)
prob["rated_torque"] = 21030561.0

# Drivetrain
prob["D_shaft"] = 3.0
prob["D_nose"] = 2.2

# Generator inputs
prob["B_r"] = 1.279
prob["B_tmax"] = 1.88378905
prob["turns_per_coil"] = 2.0  # sets the voltage
prob["current_density_design"] = 3.39
prob["P_Fe0e"] = 1.0
prob["P_Fe0h"] = 4.0
prob["slot_pole_numerator"] = 2
prob["slot_pole_denominator"] = 5
prob["slot_opening_height"] = 0.005
prob["h_m"] = 0.0995385122
prob["h_s"] = 0.37694491492
prob["cylinder_thickness_rotor"] = 0.04677
prob["cylinder_thickness_stator"] = 0.04651
prob["h_w"] = 0.005
prob["h_yr"] = 0.0361759511
prob["h_ys"] = 0.03618114528
prob["k_fes"] = 0.8
prob["k_fills"] = 0.65
prob["len_s"] = 2.23961662
prob["n_phases"] = 3
prob["mu_0"] = 1.2566370614359173e-06  # np.pi*4e-7
prob["mu_r"] = 1.06
prob["pole_pairs"] = 100
prob["tilt_transport"] = 1.5707963267948966  # 90 deg
prob["rad_ag"] = 0.5 * 10.25246718
prob["ratio_mw2pp"] = 0.8
prob["resist_Cu"] = 2.52e-8  # 1.8e-8*1.4
prob["shear_stress_allow"] = 60e3
prob["disc_thickness_rotor"] = 0.061
prob["disc_thickness_stator"] = 0.061
prob["radial_allow_percent"] = 8.5
prob["axial_allow_percent"] = 1.0
prob["twist_allow"] = 0.05

# Specific costs
prob["C_Cu"] = 4.786  # Unit cost of Copper $/kg
prob["C_Fe"] = 0.556  # Unit cost of Iron $/kg
prob["C_Fes"] = 0.50139  # specific cost of Structural_mass $/kg
prob["C_PM"] = 95.0

# Material properties
prob["rho_Fe"] = 7700.0  # Steel density Kg/m3
prob["rho_Fes"] = 7850  # structural Steel density Kg/m3
prob["rho_Copper"] = 8900.0  # copper density Kg/m3
prob["rho_PM"] = 7450.0  # typical density Kg/m3 of neodymium magnets (added 2019 09 18) - for pmsg_[disc|arms]
prob["E"] = 2e11
prob["G"] = 79.3e9
# ---

# Run optimization and print results
if opt_flag:
    # The winding with 12 slots for 10 poles repeats after 5 pole pairs.  Fix their number at the better one of its neighbors,
    # with all else optimized again.
    relaxed, best = optimize_whole_numbers(prob, {"pole_pairs": 5})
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
# --
