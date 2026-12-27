import unittest

import numpy as np
import openmdao.api as om

import wisdem.drivetrainse.hub as hub


def check_partials(test, comp, noise=1e-12):
    """Compare all partial derivatives, also those that are not declared, with complex steps of compute along random directions.

    noise is the error, relative to the size of the output, that is allowed where a derivative is nearly zero.
    """
    rng = np.random.default_rng(0)
    comp.run_linearize()
    inputs = {k: comp._inputs[k].copy() for k in comp._inputs}
    for wrt, x in inputs.items():
        direction = rng.uniform(-1, 1, x.shape) * np.maximum(np.abs(x), 1e-3 * np.max(np.abs(x)) + 1e-9)
        expected = comp.directional_derivative(inputs, {wrt: direction})
        for vector in (comp._dinputs, comp._doutputs, comp._dresiduals):
            vector.set_val(0.0)
        comp._dinputs[wrt] = direction
        comp.run_apply_linear("fwd")
        for of, d in expected.items():
            limit = 1e-6 * np.max(np.abs(d)) + noise * np.max(np.abs(comp._outputs[of])) + 1e-14
            error = np.max(np.abs(comp._dresiduals[of] - d))
            test.assertLessEqual(error, limit, "{}: {} with respect to {}".format(type(comp).__name__, of, wrt))


class TestHub(unittest.TestCase):
    def testMaxTorque(self):
        torq = hub.FindMaxTorque()
        inputs = {}
        outputs = {}

        inputs["blades_I"] = np.ones(6)
        inputs["blades_I"][0] = 1e3
        inputs["rated_rpm"] = np.array([ 10.0 ])
        inputs["stop_time"] = np.array([ 5.0 ])

        torq.compute(inputs, outputs)
        self.assertAlmostEqual(outputs["max_torque"], 1e4 * np.pi / 30.0 / 5.0)

    def testPitch(self):
        pitch = hub.PitchSystem()
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}

        inputs["blade_mass"] = np.array([ 17740.0 ])  # kg
        discrete_inputs["n_blades"] = 3
        inputs["hub_diameter"] = np.array([ 4.0 ])
        inputs["rho"] = np.array([ 7850.0 ])
        inputs["Xy"] = np.array([ 250e6 ])
        inputs["pitch_system_mass_user"] = np.array([ 0.0 ])

        AirDensity = 1.225  # kg/(m^3)
        Solidity = 0.0517
        RatedWindSpeed = 11.05  # m/s
        rotor_diameter = 126.0
        inputs["BRFM"] = (
            (3.06 * np.pi / 8)
            * AirDensity
            * (RatedWindSpeed**2)
            * (Solidity * (rotor_diameter**3))
            / discrete_inputs["n_blades"]
        )

        inputs["pitch_system_scaling_factor"] = 1.0

        pitch.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        m = outputs["pitch_mass"]
        self.assertAlmostEqual(outputs["pitch_I"][0], m * 4)
        self.assertAlmostEqual(outputs["pitch_I"][1], m * 2)
        self.assertAlmostEqual(outputs["pitch_I"][2], m * 2)

        inputs["pitch_system_mass_user"] = np.array([ 100.0 ])
        pitch.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        self.assertEqual(outputs["pitch_mass"], 100.0)

    def testHubMass(self):
        myhub = hub.HubShell()
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        discrete_inputs["n_blades"] = 3
        inputs["flange_t2shell_t"] = 4.0
        inputs["flange_OD2hub_D"] = 0.5
        inputs["flange_ID2flange_OD"] = 0.8
        inputs["hub_in2out_circ"] = 1.2
        inputs["hub_stress_concentration"] = 2.5
        discrete_inputs["n_front_brackets"] = 3
        discrete_inputs["n_rear_brackets"] = 3
        inputs["clearance_hub_spinner"] = 0.5
        inputs["spin_hole_incr"] = 1.2
        inputs["blade_root_diameter"] = 4.5
        inputs["hub_diameter"] = 6.235382907247958
        inputs["rho"] = 7200.0
        inputs["Xy"] = 200.0e6
        inputs["metal_cost"] = 3.00
        inputs['max_torque'] = 199200777.51

        # Regression check
        inputs["hub_shell_mass_user"] = np.array([0.0])
        myhub.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        self.assertAlmostEqual(outputs["hub_mass"], 79417.52737564275)

        # Override check
        inputs["hub_shell_mass_user"] = np.array([100.0])
        myhub.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        self.assertEqual(outputs["hub_mass"], 100.0)

    def testSpinnerMass(self):
        spinner = hub.Spinner()
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        discrete_inputs["n_blades"] = 3
        inputs["flange_t2shell_t"] = 4.0
        inputs["flange_OD2hub_D"] = 0.5
        inputs["flange_ID2flange_OD"] = 0.8
        inputs["hub_in2out_circ"] = 1.2
        inputs["hub_stress_concentration"] = 2.5
        discrete_inputs["n_front_brackets"] = 3
        discrete_inputs["n_rear_brackets"] = 3
        inputs["clearance_hub_spinner"] = 0.5
        inputs["spin_hole_incr"] = 1.2
        inputs["blade_root_diameter"] = 4.5
        inputs["hub_diameter"] = 6.235382907247958
        inputs["rho"] = 7200.0
        inputs['max_torque'] = 199200777.51
        inputs["spinner_gust_ws"] = 70
        inputs["composite_Xt"] = 60.0e6
        # inputs['spinner.composite_SF']           = 1.5
        inputs["composite_rho"] = 1600.0
        inputs["Xy"] = 225.0e6
        # inputs['spinner.metal_SF']               = 1.5
        inputs["metal_rho"] = 7850.0
        inputs["composite_cost"] = 7.00
        inputs["metal_cost"] = 3.00

        # Regression check
        inputs["spinner_mass_user"] = np.array([0.0])
        spinner.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        self.assertAlmostEqual(outputs["spinner_mass"], 1393.1009978176617)

        # Override check
        inputs["spinner_mass_user"] = np.array([100.0])
        spinner.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        self.assertEqual(outputs["spinner_mass"], 100.0)

        
    def testRegression(self):
        opt = {}
        opt["hub_gamma"] = 2.0
        opt["spinner_gamma"] = 1.5
        hub_prob = om.Problem(reports=False, model=hub.Hub_System(modeling_options=opt))
        hub_prob.setup()

        hub_prob["blades_I"] = 1e3 * np.ones(6)
        hub_prob["blades_I"][0] = 199200777.51 * 30.0 * 5 / 10.0 / np.pi
        hub_prob["rated_rpm"] = 10.0
        hub_prob["stop_time"] = 5.0
        hub_prob["n_blades"] = 3
        hub_prob["flange_t2shell_t"] = 4.0
        hub_prob["flange_OD2hub_D"] = 0.5
        hub_prob["flange_ID2flange_OD"] = 0.8
        hub_prob["hub_in2out_circ"] = 1.2
        hub_prob["hub_stress_concentration"] = 2.5
        hub_prob["n_front_brackets"] = 3
        hub_prob["n_rear_brackets"] = 3
        hub_prob["clearance_hub_spinner"] = 0.5
        hub_prob["spin_hole_incr"] = 1.2
        hub_prob["blade_root_diameter"] = 4.5
        hub_prob["hub_diameter"] = 6.235382907247958

        hub_prob["pitch_system.blade_mass"] = 17000.0
        hub_prob["pitch_system.BRFM"] = 1.0e6
        hub_prob["pitch_system_scaling_factor"] = 0.54
        hub_prob["pitch_system.rho"] = 7850.0
        hub_prob["pitch_system.Xy"] = 371.0e6

        hub_prob["hub_shell.rho"] = 7200.0
        hub_prob["hub_shell.Xy"] = 200.0e6
        hub_prob["hub_shell.metal_cost"] = 3.00

        hub_prob["spinner_gust_ws"] = 70
        hub_prob["spinner.composite_Xt"] = 60.0e6
        # hub_prob['spinner.composite_SF']           = 1.5
        hub_prob["spinner.composite_rho"] = 1600.0
        hub_prob["spinner.Xy"] = 225.0e6
        # hub_prob['spinner.metal_SF']               = 1.5
        hub_prob["spinner.metal_rho"] = 7850.0
        hub_prob["spinner.composite_cost"] = 7.00
        hub_prob["spinner.metal_cost"] = 3.00

        hub_prob.run_model()

        self.assertAlmostEqual(hub_prob["pitch_system.pitch_mass"][0], 6202.76603773585)
        self.assertAlmostEqual(hub_prob["hub_shell.hub_mass"][0], 79417.52737564275)
        self.assertAlmostEqual(hub_prob["hub_shell.hub_cost"][0], 238252.58212692826)
        self.assertAlmostEqual(hub_prob["hub_shell.hub_cm"][0], 2.8681137824204033)
        self.assertAlmostEqual(hub_prob["hub_shell.hub_I"][0], 514625.57739416)
        self.assertAlmostEqual(hub_prob["spinner.spinner_mass"][0], 1393.1009978176617)  # 1704.965737284796)
        self.assertAlmostEqual(hub_prob["spinner.spinner_diameter"][0], 7.235382907247958)
        self.assertAlmostEqual(hub_prob["spinner.spinner_cost"][0], 7678.042964192897)  # 9395.05078685929)
        self.assertAlmostEqual(hub_prob["spinner.spinner_cm"][0], 3.117691453623979)
        self.assertAlmostEqual(hub_prob["spinner.spinner_I"][0], 12154.984015448832)  # 14876.04367239)
        self.assertAlmostEqual(hub_prob["adder.hub_system_mass"][0], 87013.39441119626)  # 87325.2591506634)
        self.assertAlmostEqual(hub_prob["adder.hub_system_cost"][0], 245930.62509112115)  # 247647.63291378756)
        self.assertAlmostEqual(hub_prob["adder.hub_system_cm"][0], 2.872109568415645)  # 2.8729866151188928)
        self.assertAlmostEqual(hub_prob["adder.hub_system_I"][0], 587071.4472964063)  # 589792.50695335)

    def testAdderOverrides(self):
        inputs = {
            "pitch_mass": 1e3, "hub_mass": 3e3, "spinner_mass": 1e3, "pitch_cost": 4.0, "hub_cost": 5.0, "spinner_cost": 6.0,
            "hub_cm": 2.0, "spinner_cm": 3.0, "hub_system_mass_user": 1e4, "hub_system_cm_user": 0.0,
        }  # fmt: skip
        inputs = {k: np.array([v]) for k, v in inputs.items()}
        for k in ("pitch_I", "hub_I", "spinner_I", "hub_system_I_user"):
            inputs[k] = np.zeros(6)
        adder, outputs = hub.Hub_Adder(), {}

        # The mass is scaled, which does not move its centre
        adder.compute(inputs, outputs)
        self.assertAlmostEqual(outputs["hub_system_mass"], 1e4)
        self.assertAlmostEqual(outputs["hub_system_cost"][0], 2 * (4.0 + 5.0 + 6.0))
        self.assertAlmostEqual(outputs["hub_system_cm"], 2.2)
        np.testing.assert_almost_equal(outputs["hub_system_I"], 2 * (4e3 * 0.2**2 + 1e3 * 0.8**2) * np.r_[0, 1, 1, 0, 0, 0])

        inputs["hub_system_cm_user"] = np.array([2.5])
        adder.compute(inputs, outputs)
        self.assertAlmostEqual(outputs["hub_system_cm"], 2.5)
        np.testing.assert_almost_equal(outputs["hub_system_I"], 2 * 5e3 * 0.5**2 * np.r_[0, 1, 1, 0, 0, 0])

        inputs["hub_system_I_user"] = np.arange(1.0, 7.0)
        adder.compute(inputs, outputs)
        np.testing.assert_almost_equal(outputs["hub_system_I"], np.arange(1.0, 7.0))

    def testPartials(self):
        values = {
            "blades_I": 1e6 * np.arange(1.0, 7.0), "rated_rpm": 10.0, "stop_time": 5.0, "flange_t2shell_t": 4.0,
            "flange_OD2hub_D": 0.5, "flange_ID2flange_OD": 0.8, "hub_in2out_circ": 1.2, "hub_stress_concentration": 2.5,
            "clearance_hub_spinner": 0.5, "spin_hole_incr": 1.2, "blade_root_diameter": 4.5, "hub_diameter": 6.2,
            "spinner_gust_ws": 70.0, "composite_Xt": 60.0e6, "composite_rho": 1600.0, "Xy": 225.0e6, "metal_rho": 7850.0,
            "composite_cost": 7.0, "metal_cost": 3.0, "max_torque": 1.9e8, "rho": 7200.0, "blade_mass": 17000.0,
            "pitch_system_scaling_factor": 0.54, "BRFM": -1.0e8, "pitch_mass": 6e3, "hub_mass": 8e4, "spinner_mass": 1.4e3,
            "pitch_cost": 10.0, "hub_cost": 2e5, "spinner_cost": 7e3, "hub_cm": 2.9, "spinner_cm": 3.1,
            "pitch_I": 1e4 * np.arange(1.0, 7.0), "hub_I": 2e4 * np.arange(1.0, 7.0), "spinner_I": 3e3 * np.arange(1.0, 7.0),
            "n_blades": 3, "n_front_brackets": 3, "n_rear_brackets": 3,
        }  # fmt: skip
        users = {
            "hub_shell_mass_user": 1e4, "spinner_mass_user": 1e3, "pitch_system_mass_user": 5e3, "hub_system_mass_user": 1e5,
            "hub_system_cm_user": 2.5, "hub_system_I_user": 1e5 * np.arange(1.0, 7.0),
        }  # fmt: skip
        for given in [()] + [(k,) for k in users] + [("hub_system_mass_user", "hub_system_cm_user")]:
            for component in (hub.FindMaxTorque, hub.HubShell, hub.Spinner, hub.PitchSystem, hub.Hub_Adder):
                p = om.Problem(reports=False)
                comp = p.model.add_subsystem("comp", component())
                p.setup(force_alloc_complex=True)
                for k in list(comp._var_rel_names["input"]) + list(comp._discrete_inputs):
                    if k in values or k in given:
                        p["comp." + k] = users[k] if k in given else values[k]
                p.run_model()
                check_partials(self, comp)


if __name__ == "__main__":
    unittest.main()
