import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om
from openmdao.api import Group, Problem
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.plant_financese.plant_finance as pf


class TestPlantFinance(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.discrete_inputs = {}
        self.outputs = {}

        self.inputs["machine_rating"] = 1000.0
        self.inputs["tcc_per_kW"] = 1.2e3
        self.inputs["offset_tcc_per_kW"] = 0.0
        self.inputs["bos_per_kW"] = 7.7e3
        self.inputs["opex_per_kW"] = 7e2
        self.inputs["fixed_charge_rate"] = 0.12
        self.inputs["turbine_aep"] = 1.6e7
        self.inputs["plant_aep_in"] = 1.6e7 * 50
        self.inputs["wake_loss_factor"] = 0.15
        self.inputs["availability"] = 1.0

        self.discrete_inputs["turbine_number"] = 50

        self.inputs["electricity_price"] = 0.04
        self.inputs["reserve_margin_price"] = 120
        self.inputs["capacity_credit"] = 1.0
        self.inputs["benchmark_price"] = 0.071

        self.mypfin = pf.PlantFinance(verbosity=True)

    def testRun(self):
        # Plant AEP way
        self.mypfin.compute(self.inputs, self.outputs, self.discrete_inputs, {})

        C = 0.12 * (1.2e3 + 7.7e3) + 7e2
        E = (1.6e7 * 50.0) / (1e3 * 50)
        V = (1.6e7 * 50.0) / (1e3 * 50) * 0.04 + 120.0 * 1.0
        lcoe = C / E
        plcoe = C / V * 0.071
        self.assertEqual(self.outputs["lcoe"], lcoe)
        self.assertEqual(self.outputs["plcoe"], plcoe)

        # Wake loss way
        self.inputs["plant_aep_in"] = 0.0
        self.mypfin.compute(self.inputs, self.outputs, self.discrete_inputs, {})

        C = 0.12 * (1.2e3 + 7.7e3) + 7e2
        E = (1.6e7 * 50.0 * (1 - 0.15)) / (1e3 * 50)
        V = (1.6e7 * 50.0 * (1 - 0.15)) / (1e3 * 50) * 0.04 + 120.0 * 1.0
        lcoe = C / E
        plcoe = C / V * 0.071
        self.assertEqual(self.outputs["lcoe"], lcoe)
        self.assertEqual(self.outputs["plcoe"], plcoe)

    def testAvailability(self):
        """Lost energy increases the LCOE, with and without the energy of the plant as input."""
        for plant_aep in (0.0, 1.6e7 * 50):
            self.inputs["plant_aep_in"] = plant_aep
            full, part = {}, {}
            self.mypfin.compute(self.inputs, full, self.discrete_inputs, {})
            self.mypfin.compute({**self.inputs, "availability": 0.95}, part, self.discrete_inputs, {})
            self.assertAlmostEqual(part["plant_aep"] / full["plant_aep"], 0.95)
            self.assertAlmostEqual(part["lcoe"] * 0.95 / full["lcoe"], 1.0)

    def testDerivatives(self):
        prob = Problem(reports=False)
        root = prob.model = Group()
        root.add_subsystem("pf", pf.PlantFinance(), promotes=["*"])
        prob.setup()
        for k in self.inputs.keys():
            prob[k] = self.inputs[k]
        for k in self.discrete_inputs.keys():
            prob[k] = self.discrete_inputs[k]
        # prob.check_partials()


class TestPartials(unittest.TestCase):
    def check(self, component, discrete=None, **values):
        """Compare the partials with complex steps at random inputs, some of which can be given."""
        rng = np.random.default_rng(1)
        p = om.Problem(reports=False)
        p.model.add_subsystem("comp", component, promotes=["*"])
        p.setup(force_alloc_complex=True)
        p.final_setup()
        for k in list(component._inputs):
            p.set_val(k, values.get(k, rng.uniform(1.0, 3.0)))
        for k, v in (discrete or {}).items():
            p.set_val(k, v)
        p.run_model()
        assert_check_partials(p.check_partials(method="cs", out_stream=None), atol=1e-8, rtol=1e-8)

    def test_branches(self):
        for plant_aep in (0.0, 9.0):
            self.check(pf.PlantFinance(), dict(turbine_number=7), plant_aep_in=plant_aep, wake_loss_factor=0.15)


if __name__ == "__main__":
    unittest.main()
