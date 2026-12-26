import unittest

import numpy as np
import numpy.testing as npt

import wisdem.commonse.utilities as util
import wisdem.floatingse.constraints as cons
from wisdem.commonse import gravity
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
        opt["mooring"]["node_type"] = ["vessel"] * 3 + ["fixed"] * 3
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
        inputs["mooring_fairlead_joints"] = np.array([[10.0, 0.0, -20.0], [-5.0, 8.0, -22.0], [-5.0, -8.0, -21.0]])
        inputs["water_depth"] = np.array([ 200.0 ])
        inputs["max_surge_fraction"] = np.array([ 0.1 ])
        inputs["platform_offset"] = np.array([[12.0, 5.0, -1.0, np.deg2rad(3.0), np.deg2rad(4.0), 0.1]]).T
        inputs["operational_heel"] = np.array([ np.deg2rad(5.0) ])
        inputs["survival_heel"] = np.array([ np.deg2rad(20.0) ])
        inputs["platform_Iwaterx"] = np.array([ 1e4 ])
        inputs["platform_Iwatery"] = np.array([ 1e4 ])
        inputs["platform_displacement"] = np.array([ 1e5 ])
        inputs["platform_center_of_buoyancy"] = np.ones(3)
        inputs["system_center_of_mass"] = np.array([0.0, 0.0, 5.0])

        myobj = cons.FloatingConstraints(modeling_options=opt)
        myobj.setup()

        myobj.compute(inputs, outputs)
        _, free2 = util.rotate(0.0, 0.0, 2.0, -4.0, -np.deg2rad(20))   # need to check when freeboard goes below surface, opposite direction
        _, draft2 = util.rotate(0.0, 0.0, 2.0, -6.0, np.deg2rad(20))
        npt.assert_equal(outputs["constr_fixed_margin"], 0.6 * np.ones(6))
        self.assertEqual(outputs["constr_fairlead_wave"], 1.1 * 0.5)
        self.assertEqual(outputs["metacentric_height_roll"], 0.1 - (5 - 1))
        self.assertEqual(outputs["metacentric_height_pitch"], 0.1 - (5 - 1))
        npt.assert_allclose(outputs["constr_mooring_surge"], 13.0 / 20.0)
        npt.assert_allclose(outputs["constr_mooring_heel"], 1.0)
        npt.assert_almost_equal(outputs["constr_freeboard_heel_margin"], (-4.0 - free2), decimal = 8)
        npt.assert_almost_equal(outputs["constr_draft_heel_margin"], -(-6.0 - draft2), decimal = 8)

        # Partials, with two load cases, a member upside down and one above the water
        opt["WISDEM"]["n_dlc"] = 2
        opt["floating"]["members"]["n_ballasts"] = [1, 0, 2, 1, 1, 1]
        inputs["platform_offset"] = np.c_[inputs["platform_offset"], [-14.0, 1.0, -1.0, 0.02, -0.03, 0.1]]
        for k, kname in enumerate(opt["floating"]["members"]["name"]):
            inputs[f"member{k}_{kname}:constr_ballast_capacity"] = np.full(opt["floating"]["members"]["n_ballasts"][k], 0.6)
        inputs["member1_b:nodes_xyz"][:3, :] = [[3.0, 1.0, 2.0], [3.0, 1.0, 1.0], [3.5, 0.5, -4.0]]
        inputs["member2_c:nodes_xyz"][:2, 2] = [1.0, 5.0]
        inputs["mooring_fairlead_joints"][0, 2] = 3.0
        p = problem(cons.FloatingConstraints(modeling_options=opt), inputs)
        npt.assert_allclose(p["constr_mooring_surge"], np.hypot(14.0, 1.0) / 20.0)
        npt.assert_allclose(p["constr_mooring_heel"], 1.0)
        assert_partials(p)


class TestRigidModes(unittest.TestCase):
    def inputs(self):
        """A spar with a waterplane of 80 m2, whose center of mass is 10 m below that of buoyancy."""
        inputs = dict(system_mass=8e6, system_center_of_mass=[0.0, 0.0, -75.0], rho_water=1025.0, platform_displacement=8e3)
        inputs.update(platform_center_of_buoyancy=[0.0, 0.0, -65.0], platform_waterplane=[80.0, 0.0, 0.0, 500.0, 500.0, 0.0])
        inputs.update(platform_added_mass=np.zeros((6, 6)), system_I=[2e10, 2e10, 1.5e8, 0.0, 0.0, 0.0])
        inputs["mooring_stiffness"] = np.diag([4e4, 5e4, 1e4, 0.0, 0.0, 1e8])
        return inputs

    def testUncoupled(self):
        """Without springs in surge, the platform turns about its center of mass."""
        inputs = self.inputs()
        inputs["mooring_stiffness"] = np.diag([0.0, 0.0, 1e4, 0.0, 0.0, 1e8])
        p = problem(cons.RigidModes(), inputs)
        # Weight and buoyancy are not the same, because the lines carry the difference
        pitch = 1025.0 * gravity * (500.0 - 8e3 * 65.0) + gravity * 8e6 * 75.0
        npt.assert_allclose(p["pitch_period"], 2.0 * np.pi * np.sqrt(2e10 / pitch), rtol=1e-6)
        npt.assert_allclose(p["roll_period"], p["pitch_period"])
        npt.assert_allclose(p["heave_period"], 2.0 * np.pi * np.sqrt(8e6 / (1025.0 * gravity * 80.0 + 1e4)))
        npt.assert_allclose(p["yaw_period"], 2.0 * np.pi * np.sqrt(1.5e8 / 1e8))
        self.assertGreater(p["surge_period"][0], 1e4)

    def testCoupled(self):
        """The periods follow from the eigenvalues of all six motions, and are named by their motions."""
        inputs = self.inputs()
        A = np.diag([8e6, 8e6, 2e5, 4e10, 4e10, 0.0])
        A[0, 4] = A[4, 0] = -5.2e8
        A[1, 3] = A[3, 1] = 5.2e8
        inputs["platform_added_mass"] = A
        p = problem(cons.RigidModes(), inputs)
        M, _, K = p.model.comp.matrices({k: p.model.comp._inputs[k] for k in p.model.comp._inputs})
        lam = np.linalg.eigvals(np.linalg.solve(M, K)).real
        npt.assert_allclose(np.sort(p["rigid_body_periods"]), np.sort(2.0 * np.pi / np.sqrt(lam)), rtol=1e-6)
        names = ("surge", "sway", "heave", "roll", "pitch", "yaw")
        npt.assert_array_equal(p["rigid_body_periods"], [p[f"{k}_period"][0] for k in names])
        # The platform also turns when it moves, because the springs are not at its center of mass
        self.assertGreater(p["surge_period"][0], 2.0 * np.pi * np.sqrt(1.6e7 / 4e4))
        self.assertLess(p["sway_period"][0], p["surge_period"][0])
        self.assertLess(p["pitch_period"][0], 0.5 * p["surge_period"][0])

    def testPartials(self):
        rng = np.random.default_rng(0)
        inputs = self.inputs()
        inputs["platform_added_mass"] = np.diag([8e6, 8.5e6, 2e5, 4e10, 4.4e10, 1e7])
        inputs["system_center_of_mass"], inputs["platform_center_of_buoyancy"] = [0.1, 0.2, -75.0], [0.3, 0.1, -65.0]
        inputs["mooring_stiffness"] = inputs["mooring_stiffness"] + 1e3 * rng.random((6, 6))
        inputs["platform_waterplane"] = [80.0, 10.0, -20.0, 500.0, 700.0, 30.0]
        p = problem(cons.RigidModes(), inputs)
        p.model.comp.derivative_method = "fd"  # the eigenvalues are not analytic, only as the reference
        assert_partials(p, rtol=1e-5, atol=1e-5)
        p["system_center_of_mass"] = [0.1, 0.2, -40.0]  # unstable
        assert_partials(p, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
