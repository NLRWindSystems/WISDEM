import numpy as np
import openmdao.api as om

from wisdem.drivetrainse.generator import Generator

opt_flag = False
n_pc = 20

# Example optimization of a generator for costs on a 5 MW reference turbine
prob = om.Problem(reports=False)
prob.model = Generator(design="dfig", n_pc=n_pc)

if opt_flag:
    # add optimizer and set-up problem.  The numbers of poles and slots are fixed.
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options["optimizer"] = "SLSQP"

    # Target efficiency
    Eta_Target = 0.930

    eps = 1e-6

    # Design variables
    prob.model.add_design_var("rad_ag", lower=0.2, upper=1.0)
    prob.model.add_design_var("len_s", lower=0.4, upper=2.0)
    prob.model.add_design_var("h_s", lower=0.04, upper=0.1)
    prob.model.add_design_var("B_symax", lower=1.0, upper=2.0 - eps)
    prob.model.add_design_var("magnetizing_current", lower=5.0, upper=100.0, ref=1e2)
    prob.model.add_design_var("slip_max", lower=-0.3, upper=-0.1)

    # Constraints
    prob.model.add_constraint("generator_efficiency", lower=Eta_Target, indices=[-1])
    prob.model.add_constraint("E_p", lower=500.0 + eps, upper=5000.0 - eps, ref=1e3, indices=[-1])
    prob.model.add_constraint("con_torque", lower=0.0 + eps)
    prob.model.add_constraint("B_g", lower=0.7, upper=1.2)
    prob.model.add_constraint("B_trmax", upper=2.0 - eps)
    prob.model.add_constraint("B_tsmax", upper=2.0 - eps)
    prob.model.add_constraint("electrical_loading", upper=60000.0 - eps, ref=1e5, indices=[-1])
    prob.model.add_constraint("current_density_stator", upper=6.0)
    prob.model.add_constraint("current_density_rotor", upper=6.0)
    prob.model.add_constraint("slot_aspect_ratio_stator", lower=4.0, upper=10.0)
    prob.model.add_constraint("K_rad", lower=0.2, upper=1.5)
    prob.model.add_constraint("D_ratio", lower=1.37, upper=1.4)
    prob.model.add_constraint("Current_ratio", lower=0.1, upper=0.3)

    Objective_function = "generator_cost"
    prob.model.add_objective(Objective_function, scaler=1e-5)


prob.setup()

# Specify Target machine parameters

prob["machine_rating"] = 5000000.0
prob["k_fills"] = 0.4  # round wires
prob["shaft_rpm"] = np.linspace(200, 1200.0, n_pc)
prob["coil_span_stator"] = 12.0 / 15.0
prob["shear_stress_allow"] = 21.5e3
prob["rad_ag"] = 0.61  # 0.493167295965 #0.61 #meter
prob["len_s"] = 0.49  # 1.06173588215 #0.49 #meter
prob["h_s"] = 0.08  # 0.1 # 0.08 #meter
prob["magnetizing_current"] = 40.0  # 40.0191207049 #40.0 #Ampere
prob["B_symax"] = 1.3  # 1.59611292026 #1.3 #Tesla
prob["slip_max"] = -0.2  # -0.3 #-0.2
prob["k_fillr"] = 0.55
prob["slots_per_pole_phase_stator"] = 5
prob["slot_height_rotor"] = 0.1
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
prob["rho_Copper"] = 8900.0  # copper density Kg/m3

# Run optimization
if opt_flag:
    prob.run_driver()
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
