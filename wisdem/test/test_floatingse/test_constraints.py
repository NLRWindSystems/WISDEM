import unittest

import numpy as np
import numpy.testing as npt

import wisdem.commonse.utilities as util
import wisdem.floatingse.constraints as cons
from wisdem.commonse.cylinder_member import NULL
from wisdem.floatingse.floating_system import platform_sizes
from wisdem.test.test_floatingse.partials import problem, assert_partials


class TestConstraints(unittest.TestCase):
    def testAll(self):
        inputs = {}
        outputs = {}

        opt = {}
        opt["floating"] = {}
        opt["WISDEM"] = {}
        opt["WISDEM"]["n_dlc"] = 1
        opt["WISDEM"]["FloatingSE"] = {}
        opt["floating"]["members"] = {}
        opt["floating"]["members"]["n_members"] = n_member = 6
        opt["floating"]["members"]["n_height"] = [3] * n_member
        opt["floating"]["members"]["n_bulkheads"] = [0] * n_member
        opt["floating"]["members"]["n_axial_joints"] = [0] * n_member
        opt["floating"]["members"]["n_ballasts"] = [2] * 6
        opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        opt["mooring"] = {}
        opt["mooring"]["n_attach"] = 3
        n_max = platform_sizes(opt)[0][0]

        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            inputs[f"member{k}_{kname}:nodes_xyz"] = NULL * np.ones((n_max, 3))
            inputs[f"member{k}_{kname}:constr_ballast_capacity"] = np.array([0.6])
            # semi-like members with 2m spacing
            x = 2 * np.cos(k*(2*np.pi)/n_member)
            y = 2 * np.sin(k*(2*np.pi)/n_member)
            inputs[f"member{k}_{kname}:nodes_xyz"][:2, :] = np.array([[x, y, -1], [x, y, 1]])

        inputs["Hsig_wave"] = np.array([ 10.0 ])
        inputs["variable_ballast_mass"] = np.array([ 3.0 ])
        inputs["fairlead"] = np.array([ 20.0 ])
        inputs["fairlead_radius"] = np.array([ 10.0 ])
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
        inputs["operational_heel_restoring_force"] = 2e5 * np.ones(6)
        inputs["survival_heel_restoring_force"] = 3e5 * np.ones(6)

        myobj = cons.FloatingConstraints(modeling_options=opt)
        myobj.setup()

        myobj.compute(inputs, outputs)
        _, free2 = util.rotate(0.0, 0.0, 2.0, -4.0, -np.deg2rad(20))   # need to check when freeboard goes below surface, opposite direction
        _, draft2 = util.rotate(0.0, 0.0, 2.0, -6.0, np.deg2rad(20))
        npt.assert_equal(outputs["constr_fixed_margin"], 0.6 * np.ones(6))
        self.assertEqual(outputs["constr_fairlead_wave"], 1.1 * 0.5)
        self.assertEqual(outputs["metacentric_height_roll"], 0.1 - (5 - 1))
        self.assertEqual(outputs["metacentric_height_pitch"], 0.1 - (5 - 1))
        self.assertEqual(outputs["constr_mooring_surge"], 1e5 - 1e2)
        self.assertEqual(outputs["constr_mooring_heel"], 10 * 2e5 + (5 + 20) * 4e5 + 2e5 - 1e2 * (10 - 5) - 2e2)
        npt.assert_almost_equal(outputs["constr_freeboard_heel_margin"], (-4.0 - free2), decimal = 8)
        npt.assert_almost_equal(outputs["constr_draft_heel_margin"], -(-6.0 - draft2), decimal = 8)

        # Partials, with two load cases, a member upside down and one above the water
        opt["WISDEM"]["n_dlc"] = 2
        opt["floating"]["members"]["n_ballasts"] = [1, 0, 2, 1, 1, 1]
        for k in ("turbine_F", "turbine_M"):
            inputs[k] = np.c_[inputs[k], 1.5 * inputs[k] + 1.0]
        for k, kname in enumerate(opt["floating"]["members"]["name"]):
            inputs[f"member{k}_{kname}:constr_ballast_capacity"] = np.full(opt["floating"]["members"]["n_ballasts"][k], 0.6)
        inputs["member1_b:nodes_xyz"][:3, :] = [[3.0, 1.0, 2.0], [3.0, 1.0, 1.0], [3.5, 0.5, -4.0]]
        inputs["member2_c:nodes_xyz"][:2, 2] = [1.0, 5.0]
        inputs["fairlead"] = np.array([-20.0])
        assert_partials(problem(cons.FloatingConstraints(modeling_options=opt), inputs))


class TestRigidModes(unittest.TestCase):
    def testPartials(self):
        rng = np.random.default_rng(0)
        inputs = dict(platform_Awater=400.0, system_mass=2e7, system_center_of_mass=[0.1, 0.2, -10.0], rho_water=1025.0)
        inputs.update(platform_displacement=2.1e4, metacentric_height_roll=12.0, metacentric_height_pitch=11.0)
        inputs.update(platform_added_mass=1e7 * (1 + rng.random(6)), system_I=1e10 * (1 + rng.random(6)))
        inputs["mooring_stiffness"] = np.diag([1e5, 1.1e5, 2e4, 1e8, 1e8, 2e8]) + 10.0 * rng.random((6, 6))
        p = problem(cons.RigidModes(), inputs)
        assert_partials(p)
        npt.assert_allclose(p["surge_period"], 2 * np.pi * np.sqrt((2e7 + p["platform_added_mass"][0]) / p["mooring_stiffness"][0, 0]))
        p["metacentric_height_roll"] = -100.0  # unstable
        assert_partials(p)


if __name__ == "__main__":
    unittest.main()
