import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.drivetrainse.gearbox as gb


class TestGearbox(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        # 5MW inputs
        self.discrete_inputs["gear_configuration"] = "eep"
        self.discrete_inputs["shaft_factor"] = "normal"
        self.discrete_inputs["planet_numbers"] = [3, 3, 0]
        self.inputs["gear_ratio"] = 97.0
        self.inputs["rotor_diameter"] = 126.0
        self.inputs["rated_torque"] = 3946e3
        self.inputs["machine_rating"] = 5e3
        self.inputs["gearbox_mass_user"] = 0.0
        self.inputs["gearbox_length_user"] = 0.0
        self.inputs["gearbox_radius_user"] = 0.0
        for k in self.inputs:
            self.inputs[k] = np.array( [self.inputs[k]] )

        self.myobj = gb.Gearbox(direct_drive=False, gearbox_torque_density=0.0)

    def testDirectDrive(self):
        self.myobj = gb.Gearbox(direct_drive=True)
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(self.outputs["stage_ratios"], 0.0)
        npt.assert_equal(self.outputs["gearbox_mass"], 0.0)
        npt.assert_equal(self.outputs["gearbox_I"], 0.0)
        npt.assert_equal(self.outputs["L_gearbox"], 0.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.0)

    def testEEP(self):
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("eep", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testEEP3(self):
        self.discrete_inputs["gear_configuration"] = "eep_3"
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("eep3", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        npt.assert_equal(self.outputs["stage_ratios"][-1], 3.0)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testEEP2(self):
        self.discrete_inputs["gear_configuration"] = "eep_2"
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("eep2", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        npt.assert_equal(self.outputs["stage_ratios"][-1], 2.0)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testEEP_planet4_1(self):
        self.discrete_inputs["gear_configuration"] = "eep"
        self.discrete_inputs["planet_numbers"] = [4, 3, 0]
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("eep_4-1", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testEEP_planet4_2(self):
        self.discrete_inputs["gear_configuration"] = "eep"
        self.discrete_inputs["planet_numbers"] = [3, 4, 0]
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("eep_4-2", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testEPP(self):
        self.discrete_inputs["gear_configuration"] = "epp"
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("epp", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 126.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 126.0)

    def testLargeMachine(self):
        self.inputs["gear_ratio"] = np.array([ 200.0 ])
        self.inputs["rotor_diameter"] = np.array([ 200.0 ])
        self.inputs["rotor_torque"] = np.array([ 10e3 ])
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # print("large", self.outputs["stage_ratios"], self.outputs["gearbox_mass"])
        npt.assert_almost_equal(np.prod(self.outputs["stage_ratios"]), self.inputs["gear_ratio"], 1)
        # npt.assert_equal(self.outputs['gearbox_mass'], 0.0)
        npt.assert_equal(
            self.outputs["gearbox_I"][0], 0.5 * self.outputs["gearbox_mass"] * 0.25 * self.outputs["D_gearbox"] ** 2
        )
        npt.assert_almost_equal(
            self.outputs["gearbox_I"][1:],
            self.outputs["gearbox_mass"]
            * (0.75 * self.outputs["D_gearbox"] ** 2 + self.outputs["L_gearbox"] ** 2)
            / 12.0,
        )
        npt.assert_equal(self.outputs["L_gearbox"], 0.015 * 200.0)
        npt.assert_equal(self.outputs["D_gearbox"], 0.012 * 200.0)

    def testUserOverride(self):
        self.inputs["gear_ratio"] = np.array([ 200.0 ])
        self.inputs["rotor_diameter"] = np.array([ 200.0 ])
        self.inputs["rotor_torque"] = np.array([ 10e3 ])
        self.inputs["gearbox_mass_user"] = np.array([ 10.0 ])
        self.inputs["gearbox_length_user"] = np.array([ 3.0 ])
        self.inputs["gearbox_radius_user"] = np.array([ 2.0 ])
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(self.outputs["gearbox_mass"], 10.0)
        npt.assert_equal(self.outputs["L_gearbox"], 3.0)
        npt.assert_equal(self.outputs["D_gearbox"], 4.0)
        npt.assert_equal(self.outputs["gearbox_I"][0], 0.5 * 10 * 0.25 * 4**2)
        npt.assert_almost_equal(self.outputs["gearbox_I"][1:], 10 * (0.75 * 4**2 + 3**2) / 12.0)


def run_gearbox(density=0.0, **values):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("c", gb.Gearbox(direct_drive=False, gearbox_torque_density=density), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    defaults = dict(gear_ratio=97.0, rotor_diameter=126.0, rated_torque=3946e3, machine_rating=5e3)
    for k, v in {**defaults, **values}.items():
        prob[k] = v
    prob.run_model()
    return prob


class TestPartials(unittest.TestCase):
    of = ["stage_ratios", "gearbox_mass", "gearbox_I", "gearbox_torque_density", "L_gearbox", "D_gearbox", "carrier_mass", "carrier_I"]

    def check(self, steps, tol, **values):
        prob = run_gearbox(**values)
        J = prob.compute_totals(self.of, list(steps))
        for wrt, h in steps.items():
            x = prob[wrt][0]
            ends = [run_gearbox(**{**values, wrt: x + s * h}) for s in (1, -1)]
            for of in self.of:
                fd = (ends[0][of] - ends[1][of]) / (2 * h)
                scale = (np.abs(prob[of]).max() or 1.0) / x
                npt.assert_allclose(J[of, wrt][:, 0] / scale, fd / scale, atol=tol, err_msg=of + " wrt " + wrt)

    def testOptimizedStages(self):
        # The step for the ratio is wide because of the tolerance of the optimizer
        for config in ("eep", "eep_2", "eep_3", "epp"):
            for planets in ([3, 3, 0], [4, 3, 0]):
                self.check({"gear_ratio": 6.0}, 1e-2, gear_configuration=config, planet_numbers=planets)
            self.check({"machine_rating": 1.0, "rotor_diameter": 0.1}, 1e-5, gear_configuration=config)

    def testOther(self):
        steps = {"rated_torque": 1e3, "machine_rating": 1.0, "rotor_diameter": 0.01, "gear_ratio": 0.01}
        self.check(steps, 1e-6, density=200.0)
        user = {"gearbox_mass_user": 5e4, "gearbox_radius_user": 1.5, "gearbox_length_user": 2.0}
        self.check({**steps, "gearbox_mass_user": 1.0, "gearbox_radius_user": 1e-4, "gearbox_length_user": 1e-4}, 1e-6, **user)


if __name__ == "__main__":
    unittest.main()
