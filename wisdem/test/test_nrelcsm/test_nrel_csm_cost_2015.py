import unittest

import numpy as np
import openmdao.api as om
from openmdao.api import Problem
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.nrelcsm.nrel_csm_cost_2015 as csm

from wisdem.nrelcsm.nrel_csm_cost_2015 import Turbine_CostsSE_2015


class TestNewAssembly(unittest.TestCase):
    def setUp(self):
        turbine = Turbine_CostsSE_2015(verbosity=False)
        self.prob = Problem(turbine, reports=False)
        self.prob.setup()

        self.prob["blade_mass"] = 17650.67  # inline with the windpact estimates
        self.prob["hub_mass"] = 31644.5
        self.prob["pitch_system_mass"] = 17004.0
        self.prob["spinner_mass"] = 1810.5
        self.prob["lss_mass"] = 31257.3
        # bearingsMass'] = 9731.41
        self.prob["main_bearing_mass"] = 9731.41 / 2
        self.prob["gearbox_mass"] = 30237.60
        self.prob["hss_mass"] = 1492.45
        self.prob["generator_mass"] = 16699.85
        self.prob["bedplate_mass"] = 93090.6
        self.prob["yaw_mass"] = 11878.24
        self.prob["tower_mass"] = 434559.0
        self.prob["converter_mass"] = 1000.0
        self.prob["hvac_mass"] = 1000.0
        self.prob["cover_mass"] = 1000.0
        self.prob["platforms_mass"] = 1000.0
        self.prob["transformer_mass"] = 1000.0

        # other inputs
        self.prob["machine_rating"] = 5000.0
        self.prob["blade_number"] = 3
        self.prob["crane"] = True
        self.prob["main_bearing_number"] = 2

    def test1(self):
        self.prob.run_model()

        self.assertEqual(np.round(self.prob["rotor_cost"][0], 2), 1292397.85)
        self.assertEqual(np.round(self.prob["generator_cost"][0], 2), 207078.14)
        self.assertEqual(np.round(self.prob["transformer_cost"][0], 2), 18800.00)
        self.assertEqual(np.round(self.prob["turbine_cost"][0], 2), 4316627.09)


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

    def test_all(self):
        for name, component in vars(csm).items():
            if isinstance(component, type) and name.endswith(("2015", "2020")) and not issubclass(component, om.Group):
                with self.subTest(name):
                    self.check(component())

    def test_branches(self):
        self.check(csm.PlatformsMainframeCost2015(), dict(crane=True), platforms_mass=5e3)
        self.check(csm.BladeCost2015(), blade_cost_external=0.5)
        self.check(csm.GeneratorCost2015(), generator_cost_external=0.5)
        self.check(csm.TowerCost2015(), tower_cost_external=0.5)
        self.check(csm.ConverterCost2015(), converter_cost_external=0.0)


if __name__ == "__main__":
    unittest.main()
