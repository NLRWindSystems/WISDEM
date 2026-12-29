import unittest

import numpy as np
import numpy.testing as npt

import wisdem.commonse.utilities as util
import wisdem.floatingse.constraints as cons
from wisdem.commonse import gravity
from wisdem.commonse.cylinder_member import NULL, MEMMAX


class TestConstraints(unittest.TestCase):
    def testAll(self):
        inputs = {}
        outputs = {}

        opt = {}
        opt["floating"] = {}
        opt["WISDEM"] = {}
        opt["WISDEM"]["FloatingSE"] = {}
        opt["floating"]["members"] = {}
        opt["floating"]["members"]["n_members"] = n_member = 6
        opt["floating"]["members"]["n_ballasts"] = [2] * 6
        opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        opt["mooring"] = {}
        opt["mooring"]["n_attach"] = 3

        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            inputs[f"member{k}_{kname}:nodes_xyz"] = NULL * np.ones((MEMMAX, 3))
            inputs[f"member{k}_{kname}:constr_ballast_capacity"] = np.array([0.6])
            # semi-like members with 2m spacing
            x = 2 * np.cos(k*(2*np.pi)/n_member)
            y = 2 * np.sin(k*(2*np.pi)/n_member)
            inputs[f"member{k}_{kname}:nodes_xyz"][:2, :] = np.array([[x, y, -1], [x, y, 1]])

        inputs["Hsig_wave"] = np.array([ 10.0 ])
        inputs["variable_ballast_mass"] = np.array([ 3.0 ])
        inputs["fairlead"] = np.array([ 20.0 ])
        inputs["rho_water"] = np.array([ 1e3 ])
        inputs["operational_heel"] = np.array([ np.deg2rad(5.0) ])
        inputs["survival_heel"] = np.array([ np.deg2rad(20.0) ])
        inputs["platform_Iwaterx"] = np.array([ 1e4 ])
        inputs["platform_Iwatery"] = np.array([ 1e4 ])
        inputs["platform_displacement"] = np.array([ 1e5 ])
        inputs["platform_center_of_buoyancy"] = np.ones(3)
        inputs["system_center_of_mass"] = np.array([0.0, 0.0, 5.0])
        inputs["transition_node"] = np.array([0.0, 0.0, 10.0])
        inputs["turbine_F"] = np.array([1e2, 1e1, 0.0]).reshape((-1, 1))
        inputs["turbine_M"] = np.array([2e1, 2e2, 0.0]).reshape((-1, 1))
        inputs["max_surge_restoring_force"] = np.array([ 1e5 ])
        inputs["operational_heel_restoring_force"] = -2e5 * np.ones(6)
        inputs["survival_heel_restoring_force"] = 3e5 * np.ones(6)

        myobj = cons.FloatingConstraints(modeling_options=opt)

        myobj.compute(inputs, outputs)
        _, free2 = util.rotate(0.0, 0.0, 2.0, -4.0, -np.deg2rad(20))   # need to check when freeboard goes below surface, opposite direction
        _, draft2 = util.rotate(0.0, 0.0, 2.0, -6.0, np.deg2rad(20))
        npt.assert_equal(outputs["constr_fixed_margin"], 0.6 * np.ones(6))
        self.assertEqual(outputs["constr_fairlead_wave"], 1.1 * 0.5)
        self.assertEqual(outputs["metacentric_height_roll"], 0.1 - (5 - 1))
        self.assertEqual(outputs["metacentric_height_pitch"], 0.1 - (5 - 1))
        self.assertEqual(outputs["constr_mooring_surge"], 1e5 - 1e2)
        water = 1e8 * gravity * (0.1 - (5 - 1)) * np.sin(np.deg2rad(5.0))
        lines = 2e5 - 5 * 2e5
        npt.assert_allclose(outputs["constr_mooring_heel"], water + lines - 1e2 * (10 - 5) - 2e2)
        npt.assert_almost_equal(outputs["constr_freeboard_heel_margin"], (-4.0 - free2), decimal = 8)
        npt.assert_almost_equal(outputs["constr_draft_heel_margin"], -(-6.0 - draft2), decimal = 8)


class TestRigidModes(unittest.TestCase):
    def testPitch(self):
        """A platform without mooring lines swings about its center of mass with the metacentric height as lever arm."""
        x = dict(system_mass=1e7, rho_water=1025.0, platform_displacement=1e7 / 1025.0, platform_Awater=100.0)
        x.update(metacentric_height_roll=20.0, metacentric_height_pitch=10.0)
        x = {k: np.array([v]) for k, v in x.items()}
        x.update(system_center_of_mass=np.array([0.0, 0.0, -80.0]), system_I=np.array([2e10, 2e10, 1e8, 0.0, 0.0, 0.0]))
        x.update(platform_added_mass=np.zeros(6), mooring_stiffness=np.zeros((6, 6)))
        y = {}
        cons.RigidModes().compute(x, y)
        arm = 1e7 * gravity
        npt.assert_allclose(y["heave_period"], 2 * np.pi * np.sqrt(1e7 / (1025.0 * gravity * 100.0)))
        npt.assert_allclose(y["roll_period"], 2 * np.pi * np.sqrt(2e10 / (20.0 * arm)))
        npt.assert_allclose(y["pitch_period"], 2 * np.pi * np.sqrt(2e10 / (10.0 * arm)))


if __name__ == "__main__":
    unittest.main()
