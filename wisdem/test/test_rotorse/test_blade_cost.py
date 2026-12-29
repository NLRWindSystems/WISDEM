import os
import unittest

import numpy as np
import openmdao.api as om

from wisdem.rotorse.blade_cost import BladeCost, BladeSplit, StandaloneBladeCost, TotalBladeCosts, initialize_omdao_prob
from wisdem.glue_code.gc_LoadInputs import WindTurbineOntologyPython
from wisdem.glue_code.gc_PoseOptimization import PoseOptimization
from wisdem.test.test_rotorse.test_rotor_structure import assert_partials

wisdem_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
example_dir02 = os.path.join(wisdem_dir, "examples", "02_reference_turbines")  # get path example 02_reference_turbines
example_dir03 = os.path.join(wisdem_dir, "examples", "03_blade")  # get path example 03_blade
fname_opt_options = os.path.join(example_dir02, "analysis_options.yaml")
accuracy = 0


class TestBC(unittest.TestCase):
    def testBladeCostIEA3p4(self):
        fname_modeling_options = os.path.join(example_dir02, "modeling_options_iea3p4.yaml")
        fname_wt_input = os.path.join(example_dir02, "IEA-3p4-130-RWT.yaml")
        wt_initial = WindTurbineOntologyPython(fname_wt_input, fname_modeling_options, fname_opt_options)
        wt_init, modeling_options, opt_options = wt_initial.get_input_data()
        modeling_options["WISDEM"]["RotorSE"]["flag"] = False
        modeling_options["WISDEM"]["DriveSE"]["flag"] = False
        modeling_options["WISDEM"]["TowerSE"]["flag"] = False
        modeling_options["flags"]["blade"] = True
        modeling_options["flags"]["drivetrain"] = False
        modeling_options["flags"]["tower"] = False
        modeling_options["user_elastic"]["blade"] = False
        wt_opt = om.Problem(
            reports=False, model=StandaloneBladeCost(modeling_options=modeling_options, opt_options=opt_options)
        )
        wt_opt.setup(derivatives=False)
        myopt = PoseOptimization(wt_init, modeling_options, opt_options)
        wt_opt = myopt.set_initial(wt_opt, wt_init)
        wt_opt = initialize_omdao_prob(wt_opt, modeling_options, wt_init, opt_options)
        wt_opt.run_model()

        self.assertAlmostEqual(wt_opt["rc.total_labor_hours"][0], 991.3502384, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_non_gating_ct"][0], 132.4646287, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_metallic_parts_cost"][0], 4667.408050425351, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_consumable_cost_w_waste"][0], 7352.03816427098, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_mat_cost_w_waste"][0], 73061.84564924994, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_labor"][0], 58572.6138, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_utility"][0], 717.1047205, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_variable_cost"][0], 132351.5642, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_equipment"][0], 3493.651247, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_tooling"][0], 10726.23795, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_building"][0], 619.2215502, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_maintenance_cost"][0], 3856.72443, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_labor_overhead"][0], 17571.78414, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.cost_capital"][0], 8285.688829, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_fixed_cost"][0], 44553.30814, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_cost"][0], 176904.8723, places=accuracy)

    def test_partials(self):
        # Monolithic blade, and blade with a joint, where the cost is found for the inner and outer part
        for folder, blade, modeling in (
            (example_dir02, "IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml"),
            (example_dir03, "BAR_USC.yaml", "modeling_options.yaml"),
        ):
            wt = WindTurbineOntologyPython(os.path.join(folder, blade), os.path.join(folder, modeling), fname_opt_options)
            wt_init, options, opt_options = wt.get_input_data()
            for k in ("RotorSE", "DriveSE", "TowerSE"):
                options["WISDEM"][k]["flag"] = False
            options["flags"].update(blade=True, drivetrain=False, tower=False)
            options["user_elastic"]["blade"] = False
            prob = om.Problem(reports=False, model=StandaloneBladeCost(modeling_options=options, opt_options=opt_options))
            prob.setup()
            prob = PoseOptimization(wt_init, options, opt_options).set_initial(prob, wt_init)
            prob = initialize_omdao_prob(prob, options, wt_init, opt_options)
            prob.run_model()
            for comp in prob.model.system_iter(typ=(BladeCost, BladeSplit, TotalBladeCosts)):
                with self.subTest(blade=blade, component=comp.name):
                    names = [k for k in ("mod_options", "opt_options", "modeling_options", "n_span", "root") if k in comp.options]
                    inputs = {k: np.array(comp._inputs[k]) for k in comp._inputs}
                    # The size of the teams is found such that the cycle time in the mold has a given value.  Its derivatives are
                    # zero, except for the accuracy of the solver.
                    comp = type(comp)(**{k: comp.options[k] for k in names}), dict(comp._discrete_inputs)
                    assert_partials(comp[0], inputs, comp[1], floor=1e-4)

    def testBladeCostIEA10(self):
        fname_modeling_options = os.path.join(example_dir02, "modeling_options_iea10.yaml")
        fname_wt_input = os.path.join(example_dir02, "IEA-10-198-RWT.yaml")
        wt_initial = WindTurbineOntologyPython(fname_wt_input, fname_modeling_options, fname_opt_options)
        wt_init, modeling_options, opt_options = wt_initial.get_input_data()
        modeling_options["WISDEM"]["RotorSE"]["flag"] = False
        modeling_options["WISDEM"]["DriveSE"]["direct"] = False
        modeling_options["WISDEM"]["DriveSE"]["flag"] = False
        modeling_options["WISDEM"]["TowerSE"]["flag"] = False
        modeling_options["flags"]["blade"] = True
        modeling_options["flags"]["drivetrain"] = False
        modeling_options["flags"]["tower"] = False
        modeling_options["user_elastic"]["blade"] = False
        wt_opt = om.Problem(
            reports=False, model=StandaloneBladeCost(modeling_options=modeling_options, opt_options=opt_options)
        )
        wt_opt.setup(derivatives=False)
        myopt = PoseOptimization(wt_init, modeling_options, opt_options)
        wt_opt = myopt.set_initial(wt_opt, wt_init)
        wt_opt = initialize_omdao_prob(wt_opt, modeling_options, wt_init, opt_options)
        wt_opt.run_model()

        self.assertAlmostEqual(wt_opt["rc.total_labor_hours"][0], 2035.015365, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_non_gating_ct"][0], 239.7963258, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_metallic_parts_cost"][0], 7621.331066101973, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_consumable_cost_w_waste"][0], 12909.592687574073, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_mat_cost_w_waste"][0], 200625.38632374577, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_labor"][0], 120458.5298, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_utility"][0], 3461.567344, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_variable_cost"][0], 324545.4835, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_equipment"][0], 9306.806169, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_tooling"][0], 37579.76583, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_building"][0], 2902.125677, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_maintenance_cost"][0], 13218.03581, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_labor_overhead"][0], 36137.55895, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.cost_capital"][0], 26137.36097, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_fixed_cost"][0], 125281.6534, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_cost"][0], 449827.1369, places=accuracy)

    def testBladeCostIEA15(self):
        fname_modeling_options = os.path.join(example_dir02, "modeling_options_iea15.yaml")
        fname_wt_input = os.path.join(example_dir02, "IEA-15-240-RWT.yaml")
        wt_initial = WindTurbineOntologyPython(fname_wt_input, fname_modeling_options, fname_opt_options)
        wt_init, modeling_options, opt_options = wt_initial.get_input_data()
        modeling_options["WISDEM"]["RotorSE"]["flag"] = False
        modeling_options["WISDEM"]["DriveSE"]["direct"] = False
        modeling_options["WISDEM"]["DriveSE"]["flag"] = False
        modeling_options["WISDEM"]["TowerSE"]["flag"] = False
        modeling_options["flags"]["blade"] = True
        modeling_options["flags"]["drivetrain"] = False
        modeling_options["flags"]["tower"] = False
        modeling_options["user_elastic"]["blade"] = False
        wt_opt = om.Problem(
            reports=False, model=StandaloneBladeCost(modeling_options=modeling_options, opt_options=opt_options)
        )
        wt_opt.setup(derivatives=False)
        myopt = PoseOptimization(wt_init, modeling_options, opt_options)
        wt_opt = myopt.set_initial(wt_opt, wt_init)
        wt_opt = initialize_omdao_prob(wt_opt, modeling_options, wt_init, opt_options)
        wt_opt.run_model()

        self.assertAlmostEqual(wt_opt["rc.total_labor_hours"][0], 3265.260519, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_non_gating_ct"][0], 298.0045286, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_metallic_parts_cost"][0], 8885.378951968672, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_consumable_cost_w_waste"][0], 15449.199713513908, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_mat_cost_w_waste"][0], 373248.92899153935, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_labor"][0], 193158.6771, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_utility"][0], 4310.991748, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_variable_cost"][0], 570718.5978, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_equipment"][0], 31029.25312, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_tooling"][0], 40557.80091, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_cost_building"][0], 3244.415728, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_maintenance_cost"][0], 22794.24827, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_labor_overhead"][0], 57947.60312, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.cost_capital"][0], 44887.87773, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.blade_fixed_cost"][0], 200461.1989, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc.total_blade_cost"][0], 771179.7967, places=accuracy)

    def testBladeCostBAR_USC(self):
        fname_modeling_options = os.path.join(example_dir03, "modeling_options.yaml")
        fname_wt_input = os.path.join(example_dir03, "BAR_USC.yaml")
        wt_initial = WindTurbineOntologyPython(fname_wt_input, fname_modeling_options, fname_opt_options)
        wt_init, modeling_options, opt_options = wt_initial.get_input_data()
        modeling_options["WISDEM"]["RotorSE"]["flag"] = False
        modeling_options["WISDEM"]["RotorSE"]["place_webs_caps"] = False
        modeling_options["WISDEM"]["DriveSE"]["flag"] = False
        modeling_options["WISDEM"]["TowerSE"]["flag"] = False
        modeling_options["flags"]["blade"] = True
        modeling_options["flags"]["drivetrain"] = False
        modeling_options["flags"]["tower"] = False
        modeling_options["user_elastic"]["blade"] = False
        wt_opt = om.Problem(
            reports=False, model=StandaloneBladeCost(modeling_options=modeling_options, opt_options=opt_options)
        )
        wt_opt.setup(derivatives=False)
        myopt = PoseOptimization(wt_init, modeling_options, opt_options)
        wt_opt = myopt.set_initial(wt_opt, wt_init)
        wt_opt = initialize_omdao_prob(wt_opt, modeling_options, wt_init, opt_options)
        wt_opt.run_model()

        # Seems like this used to be a jointed blade (with groups, rc_in and rc_out) but now is not?
        self.assertAlmostEqual(wt_opt["rc_in.total_labor_hours"][0], 1953.873212, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_non_gating_ct"][0], 224.6673801, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_metallic_parts_cost"][0], 6482.081656404547, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_consumable_cost_w_waste"][0], 9544.750659016909, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_blade_mat_cost_w_waste"][0], 291145.97155238746, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_cost_labor"][0], 115652.6523, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_cost_utility"][0], 2111.619511, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.blade_variable_cost"][0], 408910.2433, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_cost_equipment"][0], 12236.75745, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_cost_tooling"][0], 21503.94599, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_cost_building"][0], 1203.210296, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_maintenance_cost"][0], 9779.186695, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_labor_overhead"][0], 34695.79568, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.cost_capital"][0], 22018.80901, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.blade_fixed_cost"][0], 101437.7051, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_in.total_blade_cost"][0], 510347.9484, places=accuracy)
        
        self.assertAlmostEqual(wt_opt["rc_out.total_labor_hours"][0], 377.5930356, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_non_gating_ct"][0], 74.27405292931572, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_metallic_parts_cost"][0], 3428.7668145723205, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_consumable_cost_w_waste"][0], 3047.517386308622, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_blade_mat_cost_w_waste"][0], 30311.35853288354, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_cost_labor"][0], 22264.36744, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_cost_utility"][0], 173.6457821, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.blade_variable_cost"][0], 52749.37176, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_cost_equipment"][0], 1499.326178, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_cost_tooling"][0], 2548.2868240772104, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_cost_building"][0], 182.44777955979856, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_maintenance_cost"][0], 1226.629272, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_labor_overhead"][0], 6679.310232, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.cost_capital"][0], 2840.397716, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.blade_fixed_cost"][0], 14976.8713, places=accuracy)
        self.assertAlmostEqual(wt_opt["rc_out.total_blade_cost"][0], 67726.24305, places=accuracy)
        self.assertAlmostEqual(wt_opt["total_bc.total_blade_cost"][0], 596674.1915, places=accuracy)

if __name__ == '__main__':
    unittest.main()
