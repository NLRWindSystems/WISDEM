import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

from wisdem.commonse.turbine_constraints import TipDeflectionConstraint


class TestTipDeflection(unittest.TestCase):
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
                prob = om.Problem(reports=False)
                prob.model.add_subsystem("comp", TipDeflectionConstraint(modeling_options=options), promotes=["*"])
                prob.setup()
                for k, v in dict(rotor_orientation=orientation, ref_axis_blade=blade, tip_deflection=deflection, **inputs).items():
                    prob.set_val(k, v)
                prob.run_model()
                npt.assert_allclose(prob["blade_tip_tower_clearance"], clearance)
                npt.assert_allclose(prob["tip_deflection_ratio"], 1.5 * side * deflection / clearance)


if __name__ == "__main__":
    unittest.main()
