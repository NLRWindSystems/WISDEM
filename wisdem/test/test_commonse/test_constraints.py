import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt
from openmdao.utils.assert_utils import assert_check_partials

from wisdem.commonse.turbine_class import TurbineClass
from wisdem.commonse.turbine_constraints import TowerModes, TipDeflectionConstraint
from wisdem.commonse.utilization_constraints import GeometricConstraints


class TestPartials(unittest.TestCase):
    def check(self, comp, **inputs):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", comp, promotes=["*"])
        prob.setup(force_alloc_complex=True)
        for k, v in inputs.items():
            prob.set_val(k, v)
        prob.run_model()
        assert_check_partials(prob.check_partials(out_stream=None, method="cs"), atol=1e-9, rtol=1e-9)
        return prob

    def testTurbineClass(self):
        prob = self.check(TurbineClass(), turbine_class="II")
        npt.assert_allclose(prob["V_mean"], 8.5)
        prob = self.check(TurbineClass(), V_mean_overwrite=9.0, V_extreme50_overwrite=60.0)
        npt.assert_allclose(prob.compute_totals(of=["V_extreme50"], wrt=["V_extreme50_overwrite"])["V_extreme50", "V_extreme50_overwrite"], 1.0)

    def testTowerModes(self):
        for freq in (0.1, 0.25, 0.3, 0.6):  # each side of 1P and 3P
            self.check(TowerModes(gamma=1.1), rated_Omega=12.0, tower_freq=freq, blade_number=3)

    def testTipDeflection(self):
        options = {"WISDEM": {"RotorSE": {"n_span": 4}, "TowerSE": {"n_height_tower": 5}}}
        blade, tower = np.zeros((4, 3)), np.zeros((5, 3))
        blade[:, 0], blade[:, 1], tower[:, 2] = [0.0, -0.1, -0.8, -3.0], [0.0, 0.1, 0.2, 0.5], np.linspace(0.0, 90.0, 5)
        inputs = dict(tip_deflection=5.0, Rtip=63.0, ref_axis_blade=blade, precone=2.5, tilt=5.0, overhang=5.0, distance_tt_hub=2.4, ref_axis_tower=tower)
        for orientation in ("upwind", "downwind"):
            for d in (np.linspace(6.0, 3.8, 5), np.zeros(5)):
                self.check(TipDeflectionConstraint(modeling_options=options), rotor_orientation=orientation, outer_diameter_full=d, **inputs)

    def testTipDeflectionSide(self):
        """A mirrored rotor has the same clearance, and only blades that bend toward the tower use it up."""
        options = {"WISDEM": {"RotorSE": {"n_span": 2}, "TowerSE": {"n_height_tower": 2}}}
        tower = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 90.0]])
        inputs = dict(Rtip=60.0, precone=2.0, tilt=5.0, overhang=5.0, distance_tt_hub=2.4, max_allowable_td_ratio=1.5)
        inputs.update(ref_axis_tower=tower, outer_diameter_full=[8.0, 4.0])
        a = np.deg2rad(7.0)
        height = 92.4 - 60.0 * np.cos(a) - 3.0 * np.sin(a) * -1.0
        clearance = 5.0 + 60.0 * np.sin(a) + 3.0 * np.cos(a) - (4.0 - 2.0 * height / 90.0)
        for orientation, side in (("upwind", 1.0), ("downwind", -1.0)):
            blade = np.array([[0.0, 0.0, 0.0], [-3.0 * side, 0.0, 58.0]])
            for deflection in (4.0, -4.0):
                prob = self.check(TipDeflectionConstraint(modeling_options=options), rotor_orientation=orientation,
                                  ref_axis_blade=blade, tip_deflection=deflection, **inputs)
                npt.assert_allclose(prob["blade_tip_tower_clearance"], clearance)
                npt.assert_allclose(prob["tip_deflection_ratio"], 1.5 * side * deflection / clearance)

    def testGeometry(self):
        for flag in (True, False):
            self.check(GeometricConstraints(nPoints=5, diamFlag=flag), d=[6.0, 6.0, 5.0, 5.5, 4.0], t=[0.05, 0.04, 0.04, 0.03])
        self.check(GeometricConstraints(nPoints=2), d=[6.0, 5.0], t=[0.05])


if __name__ == "__main__":
    unittest.main()
