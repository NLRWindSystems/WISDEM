import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

import wisdem.floatingse.floating_system as sys
from wisdem.commonse import gravity as g
from wisdem.commonse.cylinder_member import NULL
from wisdem.commonse.utilities import assembleI
from wisdem.test.test_floatingse.partials import problem, set_inputs, assert_partials


class TestPlatform(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        self.opt = {}
        self.opt["floating"] = {}
        self.opt["WISDEM"] = {}
        self.opt["WISDEM"]["FloatingSE"] = {}
        self.opt["floating"]["members"] = {}
        self.opt["floating"]["members"]["n_members"] = n_member = 6
        self.opt["floating"]["members"]["n_height"] = [3] * n_member
        self.opt["floating"]["members"]["n_bulkheads"] = [0] * n_member
        self.opt["floating"]["members"]["n_ballasts"] = [1] * n_member
        self.opt["floating"]["members"]["n_axial_joints"] = [0] * n_member
        self.opt["floating"]["members"]["outer_shape"] = n_member * ["circular"]
        self.opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        self.opt["floating"]["rigid_bodies"] = {}
        self.opt["floating"]["rigid_bodies"]["n_bodies"] = 0
        self.opt["WISDEM"]["FloatingSE"]["frame3dd"] = {}
        self.opt["WISDEM"]["FloatingSE"]["frame3dd"]["shear"] = True
        self.opt["WISDEM"]["FloatingSE"]["frame3dd"]["geom"] = True
        self.opt["WISDEM"]["FloatingSE"]["frame3dd"]["tol"] = 1e-8
        self.opt["WISDEM"]["FloatingSE"]["frame3dd"]["modal"] = False
        self.opt["WISDEM"]["FloatingSE"]["gamma_f"] = 1.35  # Safety factor on loads
        self.opt["WISDEM"]["FloatingSE"]["gamma_m"] = 1.3  # Safety factor on materials
        self.opt["WISDEM"]["FloatingSE"]["gamma_n"] = 1.0  # Safety factor on consequence of failure
        self.opt["WISDEM"]["FloatingSE"]["gamma_b"] = 1.1  # Safety factor on buckling
        self.opt["WISDEM"]["FloatingSE"]["gamma_fatigue"] = 1.755  # Not used
        self.opt["mooring"] = {}
        self.opt["mooring"]["n_attach"] = 3

        self.n_max = n_max = sys.platform_sizes(self.opt)[0][0]
        for k in range(n_member):
            kname = self.opt["floating"]["members"]["name"][k]
            self.inputs[f"member{k}_{kname}:nodes_xyz"] = NULL * np.ones((n_max, 3))
            self.inputs[f"member{k}_{kname}:nodes_r"] = NULL * np.ones(n_max)

        for var in [
            "D",
            "t",
            "A",
            "Asx",
            "Asy",
            "Ixx",
            "Iyy",
            "J0",
            "rho",
            "E",
            "G",
            "TorsC",
            "sigma_y",
            "L_bay",
        ]:
            for k in range(n_member):
                kname = self.opt["floating"]["members"]["name"][k]
                self.inputs[f"member{k}_{kname}:section_{var}"] = NULL * np.ones(n_max)

        self.inputs["member0_a:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [1, 0, 0]])
        self.inputs["member1_b:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0.5, 1, 0]])
        self.inputs["member2_c:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 0]])
        self.inputs["member3_d:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [0, 0, 1]])
        self.inputs["member4_e:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0, 0, 1]])
        self.inputs["member5_f:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 1]])
        for k in range(n_member):
            kname = self.opt["floating"]["members"]["name"][k]
            L = np.sqrt(np.sum(np.diff(self.inputs[f"member{k}_{kname}:nodes_xyz"][:2, :], axis=0) ** 2))
            self.inputs[f"member{k}_{kname}:nodes_r"][:2] = 0.1 * k * np.ones(2)
            self.inputs[f"member{k}_{kname}:section_D"][:1] = 2.0
            self.inputs[f"member{k}_{kname}:section_t"][:1] = 0.1
            self.inputs[f"member{k}_{kname}:section_A"][:1] = 0.5 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_Asx"][:1] = 0.5 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_Asy"][:1] = 0.5 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_Ixx"][:1] = 2 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_Iyy"][:1] = 2 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_J0"][:1] = 2 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_rho"][:1] = 1e3 / (0.5 * k * np.ones(1) + 1) / L
            self.inputs[f"member{k}_{kname}:section_E"][:1] = 3 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_G"][:1] = 4 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_TorsC"][:1] = 4 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_sigma_y"][:1] = 5 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:section_L_bay"][:1] = 6 * k * np.ones(1) + 1
            self.inputs[f"member{k}_{kname}:buoyancy_force"] = np.array([ 1e2 ])
            self.inputs[f"member{k}_{kname}:displacement"] = np.array([ 1e1 ])
            self.inputs[f"member{k}_{kname}:center_of_buoyancy"] = self.inputs[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            self.inputs[f"member{k}_{kname}:center_of_mass"] = self.inputs[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            self.inputs[f"member{k}_{kname}:total_mass"] = np.array([ 1e3 ])
            self.inputs[f"member{k}_{kname}:total_cost"] = np.array([ 2e3 ])
            self.inputs[f"member{k}_{kname}:I_total"] = 1e2 + np.arange(6)
            self.inputs[f"member{k}_{kname}:Awater"] = np.array([ 5.0 ])
            self.inputs[f"member{k}_{kname}:Iwaterx"] = np.array([ 15.0 ])
            self.inputs[f"member{k}_{kname}:Iwatery"] = np.array([ 15.0 ])
            self.inputs[f"member{k}_{kname}:added_mass"] = np.arange(36).reshape((6, 6))
            self.inputs[f"member{k}_{kname}:ballast_mass"] = np.array([ 1e2 ])
            self.inputs[f"member{k}_{kname}:variable_ballast_capacity"] = np.array([ 10 + k ])
            self.inputs[f"member{k}_{kname}:variable_ballast_spts"] = np.linspace(0, 0.5, 10)
            self.inputs[f"member{k}_{kname}:variable_ballast_Vpts"] = np.arange(10)
            self.inputs[f"member{k}_{kname}:waterline_centroid"] = self.inputs[f"member{k}_{kname}:nodes_xyz"][:2, :2].mean(axis=0)

        myones = np.ones(2)

        self.inputs["mooring_neutral_load"] = np.zeros((3, 3))
        self.inputs["mooring_neutral_load"][:, 0] = [200, -100.0, -100]
        self.inputs["mooring_neutral_load"][:, 1] = [0.0, 50, -50]
        self.inputs["mooring_neutral_load"][:, 2] = -1e3
        self.inputs["mooring_fairlead_joints"] = np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]])
        self.inputs["mooring_stiffness"] = 5 * np.eye(6)
        self.inputs["transition_node"] = self.inputs["member5_f:nodes_xyz"][1, :]
        self.inputs["turbine_mass"] = np.array([ 1e4 ])
        self.inputs["turbine_cg"] = np.array([0, 0, 50])
        self.inputs["turbine_I"] = 1e6 * np.ones(6)
        self.inputs["transition_piece_mass"] = np.array([ 1e3 ])
        self.inputs["transition_piece_cost"] = np.array([ 3e3 ])
        self.inputs["rho_water"] = np.array([ 1e3 ])

    def testTetrahedron(self):
        myobj = sys.PlatformFrame(options=self.opt)
        myobj.setup()
        myobj.node_mem2glob = {}
        myobj.node_glob2mem = {}
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        # Check NULLs and implied number of nodes / elements
        npt.assert_equal(self.outputs["platform_nodes"][4:, :], NULL)
        npt.assert_equal(self.outputs["platform_Fnode"][4:, :], NULL)
        npt.assert_equal(self.outputs["platform_Rnode"][4:], NULL)
        npt.assert_equal(self.outputs["platform_elem_n1"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_n2"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_D"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_t"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_A"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_Asx"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_Asy"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_Ixx"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_Iyy"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_J0"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_rho"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_E"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_G"][6:], NULL)
        npt.assert_equal(self.outputs["platform_elem_sigma_y"][6:], NULL)

        npt.assert_equal(
            self.outputs["platform_nodes"][:4, :],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        )
        npt.assert_equal(
            self.outputs["platform_Fnode"][:4, :],
            1.5e2 * np.array([[0.0, 0.0, 1.0]] * 4),  # half of the buoyancy of three members
        )
        npt.assert_equal(self.outputs["platform_Rnode"][:4], 0.1 * np.r_[3, 5, 5, 4])
        npt.assert_equal(self.outputs["platform_elem_n1"][:6], np.r_[0, 3, 2, 0, 3, 2])
        npt.assert_equal(self.outputs["platform_elem_n2"][:6], np.r_[3, 2, 0, 1, 1, 1])
        npt.assert_equal(self.outputs["platform_elem_D"][:6], 2.0)
        npt.assert_equal(self.outputs["platform_elem_t"][:6], 0.1)
        npt.assert_equal(self.outputs["platform_elem_A"][:6], 0.5 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_Asx"][:6], 0.5 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_Asy"][:6], 0.5 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_Ixx"][:6], 2 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_Iyy"][:6], 2 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_J0"][:6], 2 * np.arange(6) + 1)
        # npt.assert_equal(self.outputs["platform_elem_rho"][:6], 3 * np.arange(6)+1)
        npt.assert_equal(self.outputs["platform_elem_E"][:6], 3 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_G"][:6], 4 * np.arange(6) + 1)
        npt.assert_equal(self.outputs["platform_elem_sigma_y"][:6], 5 * np.arange(6) + 1)
        # Numbers of the members, each held by others at both ends
        self.assertEqual(self.discrete_outputs["platform_elem_memid"][:7], [0, 1, 2, 3, 4, 5, -1])
        self.assertEqual(self.discrete_outputs["platform_elem_k_buckling"][:6], [1.0] * 6)
        npt.assert_equal(self.outputs["platform_displacement"], 6e1)
        centroid = np.array([0.375, 0.25, 0.25])
        x, y = np.array([self.inputs[f"member{k}_{v}:nodes_xyz"][:2, :2].mean(axis=0) for k, v in enumerate("abcdef")]).T

        npt.assert_equal(self.outputs["platform_center_of_buoyancy"], centroid)
        npt.assert_equal(self.outputs["platform_centroid"], centroid)
        cg = (6e3 * centroid + 1e3 * np.array([0.0, 0.0, 1.0])) / 7e3
        npt.assert_equal(self.outputs["platform_hull_center_of_mass"], cg)
        npt.assert_equal(self.outputs["platform_ballast_mass"], 6e2)
        npt.assert_equal(self.outputs["platform_hull_mass"], 6e3 + 1e3 - 6e2)
        npt.assert_equal(self.outputs["platform_cost"], 6 * 2e3 + 3e3)
        npt.assert_equal(self.outputs["platform_Awater"], 30)
        npt.assert_allclose(self.outputs["platform_Iwaterx"], 6 * 15 + 5 * np.sum((y - y.mean()) ** 2))
        npt.assert_allclose(self.outputs["platform_Iwatery"], 6 * 15 + 5 * np.sum((x - x.mean()) ** 2))
        waterplane = [30.0, 5 * x.sum(), 5 * y.sum(), 90 + 5 * x @ x, 90 + 5 * y @ y, 5 * x @ y]
        npt.assert_allclose(self.outputs["platform_waterplane"], waterplane)
        npt.assert_allclose(self.outputs["platform_waterplane_node"][:4], np.array([[7.5, 22.5, 22.5]] * 4))
        npt.assert_equal(self.outputs["platform_added_mass"], 6 * np.arange(36).reshape((6, 6)))
        npt.assert_equal(self.outputs["platform_variable_capacity"], 10 + np.arange(6))
        npt.assert_equal(self.outputs["transition_piece_I"], 1e3 * 0.5**2 * np.r_[0.5, 0.5, 1.0, np.zeros(3)])
        npt.assert_array_less(1e2, self.outputs["platform_I_hull"] - self.outputs["transition_piece_I"])

    def testPlatformTurbineSystem(self):
        myobj = sys.PlatformFrame(options=self.opt)
        myobj.setup()
        myobj.node_mem2glob = {}
        myobj.node_glob2mem = {}
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
        for k in self.outputs:
            self.inputs[k] = self.outputs[k]
        for k in self.discrete_outputs:
            self.discrete_inputs[k] = self.discrete_outputs[k]
        myobj = sys.PlatformTurbineSystem(options=self.opt)
        myobj.setup()
        myobj.compute(self.inputs, self.outputs)

        npt.assert_equal(self.outputs["system_structural_mass"], 6e3 + 1e4 + 1e3)
        npt.assert_equal(
            self.outputs["system_structural_center_of_mass"],
            (6e3 * np.array([0.375, 0.25, 0.25]) + 1e3 * np.array([0.0, 0.0, 1.0]) + 1e4 * np.array([0.0, 0.0, 50.0]))
            / 1.7e4,
        )
        npt.assert_equal(self.outputs["variable_ballast_mass"], 6e4 - self.outputs["system_structural_mass"] - 3e3 / g)
        npt.assert_almost_equal(
            self.outputs["constr_variable_margin"],
            self.outputs["variable_ballast_mass"] / 1e3 / (10 + np.arange(6)).sum(),
        )
        frac = (10 + np.arange(6)) / (10 + np.arange(6)).sum()
        V_frac = self.outputs["variable_ballast_mass"] / 1e3 * frac
        npt.assert_almost_equal(self.outputs["member_variable_volume"], V_frac)
        s_cg = np.interp(0.5 * V_frac, np.arange(10), np.linspace(0, 0.5, 10))
        s_end = np.interp(V_frac, np.arange(10), np.linspace(0, 0.5, 10))
        npt.assert_almost_equal(self.outputs["member_variable_height"], s_end)
        cg_mem = np.zeros((6, 3))
        for k in range(6):
            kname = self.opt["floating"]["members"]["name"][k]
            cg_mem[k, :] = (
                s_cg[k] * np.diff(self.inputs[f"member{k}_{kname}:nodes_xyz"][:2, :], axis=0)
                + self.inputs[f"member{k}_{kname}:nodes_xyz"][0, :]
            )
        cg_var = np.dot(V_frac, cg_mem) / (self.outputs["variable_ballast_mass"] / 1e3)
        npt.assert_allclose(self.outputs["system_mass"], 6e3 + 1e4 + 1e3 + self.outputs["variable_ballast_mass"], 1e-6)
        npt.assert_almost_equal(
            self.outputs["system_center_of_mass"],
            (
                (6e3 + 1e4 + 1e3) * self.outputs["system_structural_center_of_mass"]
                + self.outputs["variable_ballast_mass"] * cg_var
            )
            / self.outputs["system_mass"],
        )
        npt.assert_array_less(self.outputs["platform_I_hull"][:3], self.outputs["platform_I_total"][:3])
        npt.assert_allclose(self.outputs["platform_mass"], 6e3 + 1e3 + self.outputs["variable_ballast_mass"], 1e-6)

        # The variable ballast in a vertical member is a cylinder along z
        npt.assert_allclose(self.outputs["member3_d:variable_ballast_I"][3:], 0.0, atol=1e-12)

    def testInertia(self):
        """Inertia of an inclined slender member and of the turbine, moved to the center of mass of the system."""
        for k in "abcdef":
            i = "abcdef".index(k)
            for name in ("total_mass", "ballast_mass", "displacement", "variable_ballast_capacity"):
                self.inputs[f"member{i}_{k}:{name}"] = np.zeros(1)
            self.inputs[f"member{i}_{k}:I_total"] = np.zeros(6)
        m, L = 1e3, np.sqrt(2.0)  # member4 goes from (1, 0, 0) to (0, 0, 1)
        self.inputs["member4_e:total_mass"] = np.array([m])
        self.inputs["member4_e:displacement"] = np.array([1.0])
        self.inputs["member4_e:I_total"] = m * L**2 / 12.0 * np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.inputs["transition_piece_mass"] = np.zeros(1)
        # The turbine is a point mass
        R = self.inputs["turbine_cg"] - self.inputs["transition_node"]
        self.inputs["turbine_I"] = 1e4 * np.array([R @ R, R @ R, 0.0, 0.0, 0.0, 0.0])

        for component in (sys.PlatformFrame, sys.PlatformTurbineSystem):
            prob = problem(component(options=self.opt), self.inputs)
            self.outputs = {k: prob[k] for k in prob.model.comp._var_rel_names["output"]}
            self.inputs.update(self.outputs)
            if component is sys.PlatformFrame:
                hull = assembleI(self.outputs["platform_I_hull"])

        u = np.array([-1.0, 0.0, 1.0]) / L
        I_rod = m * L**2 / 12.0 * (np.eye(3) - np.outer(u, u))
        self.assertGreater(I_rod[0, 2], 0.0)
        npt.assert_allclose(hull, I_rod, atol=1e-9)

        between = self.inputs["turbine_cg"] - np.array([0.5, 0.0, 0.5])
        reduced = m * 1e4 / (m + 1e4)
        I = I_rod + reduced * (between @ between * np.eye(3) - np.outer(between, between))
        npt.assert_allclose(assembleI(self.outputs["system_I"]), I, rtol=1e-6, atol=1.0)

    def testFillCenter(self):
        """Center of the water in two spaces, of which the first has four times the area of the second one."""
        s = np.r_[np.linspace(0.0, 0.2, 10), np.linspace(0.3, 1.0, 10), [1.0] * 10]
        V = np.r_[np.linspace(0.0, 0.8, 10), 0.8 + np.linspace(0.0, 0.7, 10), [1.5] * 10]
        npt.assert_allclose(sys.fill_center(0.4, V, s), 0.05)
        npt.assert_allclose(sys.fill_center(0.8, V, s), 0.1)
        npt.assert_allclose(sys.fill_center(1.2, V, s), (0.8 * 0.1 + 0.4 * 0.5) / 1.2)
        npt.assert_allclose(sys.fill_center(1.5, V, s), (0.8 * 0.1 + 0.7 * 0.65) / 1.5)
        self.assertEqual(sys.fill_center(0.0, V, s), 0.0)
        value, dV = sys.fill_center_slopes(1.2, V, s)[:2]
        npt.assert_allclose(dV, (0.7 - value) / 1.2)

    def testPartials(self):
        """Partials with a rectangular member and a rigid body, also after the numbers of nodes and elements have changed."""
        self.opt["floating"]["members"]["outer_shape"][1] = "rectangular"
        self.opt["floating"]["rigid_bodies"]["n_bodies"] = 1
        body = {"rigid_body_0_node": [0.3, 0.2, 2.0], "rigid_body_0_mass": 50.0, "rigid_body_0_inertia": [3.0, 4.0, 5.0]}
        self.inputs.update(body)
        size = np.where(self.inputs["member1_b:section_D"] == NULL, NULL, 2.0)
        self.inputs["member1_b:section_a"], self.inputs["member1_b:section_b"] = size, size
        self.inputs["member0_a:added_mass"] = np.arange(36).reshape((6, 6)) + 100.0
        self.inputs["transition_node"] = np.array([0.0, 0.1, 1.2])
        platform = problem(sys.PlatformFrame(options=self.opt), self.inputs)
        assert_partials(platform)
        inputs = {**self.inputs, **{k: platform[k] for k in platform.model.comp._var_rel_names["output"]}}
        system = problem(sys.PlatformTurbineSystem(options=self.opt), inputs)
        assert_partials(system)

        # Two elements in the first member, and its other end away from the second one
        xyz = self.inputs["member0_a:nodes_xyz"].copy()
        xyz[:3, :] = [[0, 0, 0], [0.6, 0.1, 0.1], [1.1, 0.1, 0.2]]
        changes = {"member0_a:nodes_xyz": xyz}
        for k, v in self.inputs.items():
            if k.startswith("member0_a:section_"):
                changes[k] = np.where(np.arange(self.n_max) == 1, 1.5 * v[0], v)
        before = platform["platform_elem_n1"].copy(), platform["platform_elem_n2"].copy()
        for p in (platform, system):
            set_inputs(p, changes)
            assert_partials(p)
        self.assertEqual(np.sum(platform["platform_elem_n1"] != NULL), 7)
        self.assertTrue(np.any(platform["platform_elem_n1"][1:7] != before[0][:6]))


class TestGroup(unittest.TestCase):
    def testRunAll(self):
        opt = {}
        opt["floating"] = {}
        opt["WISDEM"] = {}
        opt["WISDEM"]["FloatingSE"] = {}
        opt["floating"]["members"] = {}
        opt["floating"]["members"]["n_members"] = n_member = 6
        opt["floating"]["members"]["n_height"] = [2] * n_member
        opt["floating"]["members"]["n_bulkheads"] = [4] * n_member
        opt["floating"]["members"]["n_layers"] = [1] * n_member
        opt["floating"]["members"]["n_ballasts"] = [0] * n_member
        opt["floating"]["members"]["n_axial_joints"] = [1] * n_member
        opt["floating"]["members"]["outer_shape"] = n_member * ["circular"]
        opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        opt["floating"]["rigid_bodies"] = {}
        opt["floating"]["rigid_bodies"]["n_bodies"] = 0
        opt["mooring"] = {}
        opt["mooring"]["n_attach"] = 3
        opt["mooring"]["n_anchors"] = 3

        opt["materials"] = {}
        opt["materials"]["n_mat"] = 2

        prob = om.Problem(reports=False)
        prob.model = sys.FloatingSystem(modeling_options=opt)
        prob.setup()

        prob["member0_a:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [1, 0, 0]])
        prob["member1_b:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0.5, 1, 0]])
        prob["member2_c:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 0]])
        prob["member3_d:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [0, 0, 1]])
        prob["member4_e:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0, 0, 1]])
        prob["member5_f:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 1]])
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            L = np.sqrt(np.sum(np.diff(prob[f"member{k}_{kname}:nodes_xyz"][:, 2], axis=0) ** 2))
            prob[f"member{k}_{kname}:nodes_r"][:2] = 0.1 * k * np.ones(2)
            prob[f"member{k}_{kname}:section_D"][:1] = 2.0
            prob[f"member{k}_{kname}:section_t"][:1] = 0.1
            prob[f"member{k}_{kname}:section_A"][:1] = 0.5 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_Asx"][:1] = 0.5 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_Asy"][:1] = 0.5 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_Ixx"][:1] = 2 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_Iyy"][:1] = 2 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_J0"][:1] = 2 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_rho"][:1] = 1e3 / (0.5 * k * np.ones(1) + 1) / L
            prob[f"member{k}_{kname}:section_E"][:1] = 3 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_G"][:1] = 4 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_TorsC"][:1] = 4 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:section_sigma_y"][:1] = 5 * k * np.ones(1) + 1
            prob[f"member{k}_{kname}:buoyancy_force"] = 1e2
            prob[f"member{k}_{kname}:displacement"] = 1e1
            prob[f"member{k}_{kname}:center_of_buoyancy"] = prob[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            prob[f"member{k}_{kname}:center_of_mass"] = prob[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            prob[f"member{k}_{kname}:total_mass"] = 1e3
            prob[f"member{k}_{kname}:total_cost"] = 2e3
            prob[f"member{k}_{kname}:Awater"] = 5.0
            prob[f"member{k}_{kname}:Iwaterx"] = 15.0
            prob[f"member{k}_{kname}:Iwatery"] = 15.0
            prob[f"member{k}_{kname}:added_mass"] = np.arange(36).reshape((6, 6))

        # Set environment to that used in OC3 testing campaign
        prob["rho_water"] = 1025.0  # Density of water [kg/m^3]

        prob["mooring_neutral_load"] = np.zeros((3, 3))
        prob["mooring_neutral_load"][:, 0] = [200, -100.0, -100]
        prob["mooring_neutral_load"][:, 1] = [0.0, 50, -50]
        prob["mooring_neutral_load"][:, 2] = -1e3
        prob["transition_piece_mass"] = 1e3
        prob["transition_piece_cost"] = 1e4
        prob["transition_node"] = prob["member4_e:nodes_xyz"][0, :]

        prob.run_model()
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
