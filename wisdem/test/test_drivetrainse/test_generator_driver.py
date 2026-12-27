import unittest

import numpy as np
import numpy.testing as npt

import wisdem.drivetrainse.generator as gen
from wisdem.test.test_drivetrainse.test_components import check_partials


class TestGenerators(unittest.TestCase):
    def testMofI(self):
        inputs = {}
        outputs = {}
        myobj = gen.MofI()

        inputs["rotor_mass"] = np.array([40.0])
        inputs["stator_mass"] = np.array([60.0])
        inputs["gyration_rotor"] = np.array([3.0])
        inputs["gyration_stator"] = np.array([2.0])
        inputs["len_s"] = np.array([2.0])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["rotor_I"], [360.0, 180.0 + 40.0 / 3.0, 180.0 + 40.0 / 3.0])
        npt.assert_almost_equal(outputs["stator_I"], [240.0, 120.0 + 20.0, 120.0 + 20.0])
        npt.assert_almost_equal(outputs["generator_I"], outputs["rotor_I"] + outputs["stator_I"])

    def testLoadFraction(self):
        prob = check_partials(gen.LoadFraction(n_pc=4), {"shaft_rpm": np.array([2.0, 4.0, 6.0, 8.0])})
        npt.assert_allclose(prob["load_fraction"], [1 / 64, 1 / 8, 27 / 64, 1.0])
        npt.assert_equal(prob["rated_rpm"], 8.0)

    def testCost(self):
        inputs = {}
        outputs = {}
        myobj = gen.Cost()

        inputs["C_Cu"] = np.array([ 2.0 ])
        inputs["C_Fe"] = np.array([ 0.5 ])
        inputs["C_Fes"] = np.array([ 4.0 ])
        inputs["C_PM"] = np.array([ 3.0 ])

        inputs["Copper"] = np.array([ 10.0 ])
        inputs["Iron"] = np.array([ 0.0 ])
        inputs["mass_PM"] = np.array([ 0.0 ])
        inputs["Structural_mass"] = np.array([ 0.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["generator_cost"], (1.26 * 2.0 * 10 + 96.2 * 0.064 * 10.0) / 0.619)
 
        inputs["Copper"] = np.array([ 0.0 ])
        inputs["Iron"] = np.array([ 10.0 ])
        inputs["mass_PM"] = np.array([ 0.0 ])
        inputs["Structural_mass"] = np.array([ 0.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["generator_cost"], (1.21 * 0.5 * 10 + 26.9 * 0.064 * 10.0) / 0.684)

        inputs["Copper"] = np.array([ 0.0 ])
        inputs["Iron"] = np.array([ 0.0 ])
        inputs["mass_PM"] = np.array([ 10.0 ])
        inputs["Structural_mass"] = np.array([ 0.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["generator_cost"], (1.0 * 3.0 * 10 + 79.0 * 0.064 * 10.0) / 0.619)

        inputs["Copper"] = np.array([ 0.0 ])
        inputs["Iron"] = np.array([ 0.0 ])
        inputs["mass_PM"] = np.array([ 0.0 ])
        inputs["Structural_mass"] = np.array([ 10.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["generator_cost"], (1.21 * 4.0 * 10 + 15.9 * 0.064 * 10.0) / 0.684)

    def testEff(self):
        inputs = {}
        outputs = {}
        myobj = gen.PowerElectronicsEff()

        inputs["machine_rating"] = np.array([ 2e6 ])
        inputs["load_fraction"] = np.linspace(0.0, 1.0, 11)
        inputs["load_fraction"][0] = 1e-4
        inputs["eandm_efficiency"] = np.ones(inputs["load_fraction"].shape)
        myobj.compute(inputs, outputs)
        npt.assert_array_less(outputs["converter_efficiency"], 1.0)
        npt.assert_array_less(0.97, outputs["converter_efficiency"][4:])
        npt.assert_array_less(outputs["transformer_efficiency"], 1.0)
        npt.assert_array_less(0.97, outputs["transformer_efficiency"][4:])
        npt.assert_almost_equal(
            outputs["generator_efficiency"], outputs["transformer_efficiency"] * outputs["converter_efficiency"]
        )

        inputs["machine_rating"] = 20e6
        myobj.compute(inputs, outputs)
        npt.assert_array_less(outputs["converter_efficiency"], 1.0)
        npt.assert_array_less(0.97, outputs["converter_efficiency"][4:])
        npt.assert_array_less(outputs["transformer_efficiency"], 1.0)
        npt.assert_array_less(0.97, outputs["transformer_efficiency"][4:])
        npt.assert_almost_equal(
            outputs["generator_efficiency"], outputs["transformer_efficiency"] * outputs["converter_efficiency"]
        )


class TestPartials(unittest.TestCase):
    def testPartials(self):
        rng = np.random.default_rng(0)
        names = {k for pair in gen.Constraints.DIFFERENCES.values() for k in pair}
        prob = check_partials(gen.Constraints(), {k: rng.uniform(1.0, 2.0) for k in names})
        npt.assert_equal(prob["con_torque"], prob["torque_volume"] - prob["torque_volume_required"])
        npt.assert_equal(prob["con_radial_rotor"], prob["radial_allow_rotor"] - prob["radial_deflection_rotor"])

        values = {"rotor_mass": 60.0, "stator_mass": 40.0, "gyration_rotor": 3.0, "gyration_stator": 2.5, "len_s": 2.0}
        check_partials(gen.MofI(), values)

        values = {"C_Cu": 2.0, "C_Fe": 0.5, "C_Fes": 4.0, "C_PM": 3.0}
        check_partials(gen.Cost(), {**values, "Copper": 10.0, "Iron": 20.0, "mass_PM": 3.0, "Structural_mass": 40.0})

        values = {"machine_rating": 5e6, "load_fraction": np.linspace(0.02, 1.0, 20), "eandm_efficiency": np.linspace(0.8, 0.95, 20)}
        check_partials(gen.PowerElectronicsEff(), values)


if __name__ == "__main__":
    unittest.main()
