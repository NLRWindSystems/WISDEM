import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.floatingse.floating_frame as frame
import wisdem.commonse.utilities as util
from wisdem.commonse import gravity
from wisdem.commonse.cross_sections import Rectangle, Tube
import wisdem.floatingse.floating_system as sys
from wisdem.test.test_floatingse.partials import problem, set_inputs, assert_partials
from wisdem.commonse.cylinder_member import NULL
from wisdem.floatingse.constraints import RigidModes


class TestFrame(unittest.TestCase):
    def testTetrahedron(self):
        inputs = {}
        outputs = {}

        opt = {}
        opt["floating"] = {}
        opt["flags"] = {}
        opt["flags"]["floating"] = True
        opt["flags"]["tower"] = False
        opt["WISDEM"] = {}
        opt["WISDEM"]["n_dlc"] = 1
        opt["WISDEM"]["FloatingSE"] = {}
        opt["floating"]["members"] = {}
        opt["floating"]["members"]["n_members"] = n_member = 6
        opt["floating"]["members"]["n_height"] = [3] * n_member
        opt["floating"]["members"]["n_bulkheads"] = [0] * n_member
        opt["floating"]["members"]["n_ballasts"] = [1] * n_member
        opt["floating"]["members"]["n_axial_joints"] = [0] * n_member
        opt["floating"]["members"]["outer_shape"] = n_member * ["circular"]
        opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        opt["floating"]["rigid_bodies"] = {}
        opt["floating"]["rigid_bodies"]["n_bodies"] = 0
        opt["WISDEM"]["FloatingSE"]["frame3dd"] = {}
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["shear"] = True
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["geom"] = True
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["tol"] = 1e-8
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["modal"] = False
        opt["WISDEM"]["FloatingSE"]["gamma_f"] = 1.35  # Safety factor on loads
        opt["WISDEM"]["FloatingSE"]["gamma_m"] = 1.3  # Safety factor on materials
        opt["WISDEM"]["FloatingSE"]["gamma_n"] = 1.0  # Safety factor on consequence of failure
        opt["WISDEM"]["FloatingSE"]["gamma_b"] = 1.1  # Safety factor on buckling
        opt["WISDEM"]["FloatingSE"]["gamma_fatigue"] = 1.755  # Not used
        opt["mooring"] = {}
        opt["mooring"]["n_attach"] = 3
        opt["mooring"]["node_type"] = ["vessel"] * 3 + ["fixed"] * 3
        n_max = sys.platform_sizes(opt)[0][0]

        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            for var in ["Px", "Py", "Pz", "qdyn"]:
                inputs[f"member{k}_{kname}:{var}"] = NULL * np.ones((n_max, 1))

            inputs[f"member{k}_{kname}:Px"][:2, :] = 1.0
            inputs[f"member{k}_{kname}:Py"][:2, :] = 2.0
            inputs[f"member{k}_{kname}:Pz"][:2, :] = 3.0
            inputs[f"member{k}_{kname}:qdyn"][:2, :] = 4.0

        myobj = frame.PlatformLoads(options=opt)
        myobj.setup()
        myobj.compute(inputs, outputs)

        npt.assert_equal(outputs["platform_elem_Px1"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_Py1"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_Pz1"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_Px2"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_Py2"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_Pz2"][6:, :], NULL)
        npt.assert_equal(outputs["platform_elem_qdyn"][6:, :], NULL)

        npt.assert_equal(outputs["platform_elem_Px1"][:6, :], 1.0)
        npt.assert_equal(outputs["platform_elem_Py1"][:6, :], 2.0)
        npt.assert_equal(outputs["platform_elem_Pz1"][:6, :], 3.0)
        npt.assert_equal(outputs["platform_elem_Px2"][:6, :], 1.0)
        npt.assert_equal(outputs["platform_elem_Py2"][:6, :], 2.0)
        npt.assert_equal(outputs["platform_elem_Pz2"][:6, :], 3.0)
        npt.assert_equal(outputs["platform_elem_qdyn"][:6, :], 4.0)

    def testAnalysis(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}

        opt = {}
        opt["floating"] = {}
        opt["WISDEM"] = {}
        opt["WISDEM"]["n_dlc"] = 1
        opt["WISDEM"]["FloatingSE"] = {}
        opt["floating"]["members"] = {}
        opt["floating"]["members"]["n_members"] = n_member = 6
        opt["floating"]["members"]["n_height"] = [3] * n_member
        opt["floating"]["members"]["n_bulkheads"] = [0] * n_member
        opt["floating"]["members"]["n_ballasts"] = [1] * n_member
        opt["floating"]["members"]["n_axial_joints"] = [0] * n_member
        opt["floating"]["members"]["outer_shape"] = n_member * ["circular"]
        opt["floating"]["members"]["name"] = [chr(ord('a') + i) for i in range(n_member)]  # a though f
        opt["floating"]["rigid_bodies"] = {}
        opt["floating"]["rigid_bodies"]["n_bodies"] = 0
        opt["WISDEM"]["FloatingSE"]["frame3dd"] = {}
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["shear"] = True
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["geom"] = True
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["tol"] = 1e-8
        opt["WISDEM"]["FloatingSE"]["frame3dd"]["modal"] = False
        opt["WISDEM"]["FloatingSE"]["gamma_f"] = 1.35  # Safety factor on loads
        opt["WISDEM"]["FloatingSE"]["gamma_m"] = 1.3  # Safety factor on materials
        opt["WISDEM"]["FloatingSE"]["gamma_n"] = 1.0  # Safety factor on consequence of failure
        opt["WISDEM"]["FloatingSE"]["gamma_b"] = 1.1  # Safety factor on buckling
        opt["WISDEM"]["FloatingSE"]["gamma_fatigue"] = 1.755  # Not used
        opt["mooring"] = {}
        opt["mooring"]["n_attach"] = 3
        opt["mooring"]["node_type"] = ["vessel"] * 3 + ["fixed"] * 3
        n_max = sys.platform_sizes(opt)[0][0]

        inputs["tower_nodes"] = NULL * np.ones((n_max, 3))
        inputs["tower_Rnode"] = NULL * np.ones(n_max)
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            inputs[f"member{k}_{kname}:nodes_xyz"] = NULL * np.ones((n_max, 3))
            inputs[f"member{k}_{kname}:nodes_r"] = NULL * np.ones(n_max)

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
            "Px",
            "Py",
            "Pz",
            "qdyn",
        ]:
            inputs["tower_elem_" + var] = NULL * np.ones(n_max)
            for k in range(n_member):
                kname = opt["floating"]["members"]["name"][k]
                if var in ["Px", "Py", "Pz", "qdyn"]:
                    inputs[f"member{k}_{kname}:{var}"] = NULL * np.ones((n_max, 1))
                else:
                    inputs[f"member{k}_{kname}:section_{var}"] = NULL * np.ones(n_max)

        inputs["member0_a:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [1, 0, 0]])
        inputs["member1_b:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0.5, 1, 0]])
        inputs["member2_c:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 0]])
        inputs["member3_d:nodes_xyz"][:2, :] = np.array([[0, 0, 0], [0, 0, 1]])
        inputs["member4_e:nodes_xyz"][:2, :] = np.array([[1, 0, 0], [0, 0, 1]])
        inputs["member5_f:nodes_xyz"][:2, :] = np.array([[0.5, 1, 0], [0, 0, 1]])
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            L = np.sqrt(np.sum(np.diff(inputs[f"member{k}_{kname}:nodes_xyz"][:2, :], axis=0) ** 2))
            inputs[f"member{k}_{kname}:nodes_r"][:2] = 0.1 * k * np.ones(2)
            inputs[f"member{k}_{kname}:section_D"][:1] = 2.0
            inputs[f"member{k}_{kname}:section_t"][:1] = 0.1
            inputs[f"member{k}_{kname}:section_A"][:1] = 0.5 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_Asx"][:1] = 0.5 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_Asy"][:1] = 0.5 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_Ixx"][:1] = 2 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_Iyy"][:1] = 2 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_J0"][:1] = 2 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_rho"][:1] = 1e3 / (0.5 * k * np.ones(1) + 1) / L
            inputs[f"member{k}_{kname}:section_E"][:1] = 3 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_G"][:1] = 4 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_TorsC"][:1] = 4 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_sigma_y"][:1] = 5 * k * np.ones(1) + 1
            inputs[f"member{k}_{kname}:section_L_bay"][:1] = L
            inputs[f"member{k}_{kname}:buoyancy_force"] = np.array([ 1e2 ])
            inputs[f"member{k}_{kname}:displacement"] = np.array([ 1e1 ])
            inputs[f"member{k}_{kname}:center_of_buoyancy"] = inputs[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            inputs[f"member{k}_{kname}:center_of_mass"] = inputs[f"member{k}_{kname}:nodes_xyz"][:2, :].mean(axis=0)
            inputs[f"member{k}_{kname}:total_mass"] = np.array([ 1e3 ])
            inputs[f"member{k}_{kname}:total_cost"] = np.array([ 2e3 ])
            inputs[f"member{k}_{kname}:I_total"] = 1e2 + np.arange(6)
            inputs[f"member{k}_{kname}:Awater"] = np.array([ 5.0 ])
            inputs[f"member{k}_{kname}:Iwaterx"] = np.array([ 15.0 ])
            inputs[f"member{k}_{kname}:Iwatery"] = np.array([ 15.0 ])
            inputs[f"member{k}_{kname}:added_mass"] = np.arange(36).reshape((6, 6))
            inputs[f"member{k}_{kname}:ballast_mass"] = np.array([ 1e2 ])
            inputs[f"member{k}_{kname}:variable_ballast_capacity"] = np.array([ 10 + k ])
            inputs[f"member{k}_{kname}:variable_ballast_spts"] = np.linspace(0, 0.5, 10)
            inputs[f"member{k}_{kname}:variable_ballast_Vpts"] = np.arange(10)
            inputs[f"member{k}_{kname}:waterline_centroid"] = inputs[f"member{k}_{kname}:nodes_xyz"][:2, :2].mean(axis=0)
            inputs[f"member{k}_{kname}:Px"][:2, :] = 1.0
            inputs[f"member{k}_{kname}:Py"][:2, :] = 2.0
            inputs[f"member{k}_{kname}:Pz"][:2, :] = 3.0
            inputs[f"member{k}_{kname}:qdyn"][:2, :] = 4.0

        inputs["mooring_neutral_load"] = np.zeros((3, 3))
        inputs["mooring_neutral_load"][:, 0] = [200, -100.0, -100]
        inputs["mooring_neutral_load"][:, 1] = [0.0, 50, -50]
        inputs["mooring_neutral_load"][:, 2] = -1e3
        inputs["mooring_fairlead_joints"] = np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]])
        inputs["mooring_stiffness"] = 5 * np.eye(6)
        inputs["transition_node"] = inputs["member0_a:nodes_xyz"][1, :]
        inputs["turbine_mass"] = np.array([ 1e4 ])
        inputs["turbine_cg"] = np.array([0, 0, 50])
        inputs["turbine_I"] = 1e6 * np.ones(6)
        inputs["transition_piece_mass"] = np.array([ 1e3 ])
        inputs["transition_piece_cost"] = np.array([ 3e3 ])
        inputs["rho_water"] = np.array([ 1e3 ])

        inputs["turbine_F"] = 1e3 * np.ones((3, 1))
        inputs["turbine_M"] = 1e4 * np.ones((3, 1))

        myobj = sys.PlatformFrame(options=opt)
        myobj.setup()
        myobj.node_mem2glob = {}
        myobj.node_glob2mem = {}
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        myobj = sys.PlatformTurbineSystem(options=opt)
        myobj.setup()
        myobj.compute(inputs, outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        myobj = frame.PlatformLoads(options=opt)
        myobj.setup()
        myobj.compute(inputs, outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        inputs["platform_offset"] = np.array([[3.0, -1.0, 0.2, 0.03, 0.06, 0.02]]).T
        inputs["mooring_load"] = inputs["mooring_neutral_load"][:, :, np.newaxis]
        p = problem(frame.PlatformBalance(options=opt), inputs)
        for k in ("platform_node_force", "platform_gravity", "platform_acceleration"):
            inputs[k] = p[k]
        self.check_balance(inputs, opt)

        # The inertia of a member about its axis is that of Ixx + Iyy, also if its torsion constant is another
        turns = []
        for x, y in ((0.0, 0.0), (1e3, 0.0), (0.0, 1e3), (400.0, 600.0)):
            bend = {"platform_elem_Ixx": inputs["platform_elem_Ixx"] + x, "platform_elem_Iyy": inputs["platform_elem_Iyy"] + y}
            p = problem(frame.PlatformBalance(options=opt), {**inputs, **bend, "platform_elem_J0": 0.1 * inputs["platform_elem_J0"]})
            turns.append(p["platform_acceleration"][3:].copy())
        npt.assert_allclose(turns[2:], [turns[1]] * 2, rtol=1e-8)
        self.assertGreater(np.linalg.norm(turns[1] - turns[0]), 1e-3 * np.linalg.norm(turns[0]))

        opt["WISDEM"]["FloatingSE"]["frame3dd"]["geom"] = False  # this soft material would buckle
        p = problem(frame.FrameAnalysis(options=opt), inputs)
        n = np.sum(inputs["platform_elem_A"] != NULL)
        self.assertTrue(np.all(np.isfinite(p["platform_Fz"][:n])) and np.all(p["platform_Fz"][n:] == NULL))

        # The node that is held has no reaction, because all forces are in balance
        comp = p.model.comp
        scale = np.abs(inputs["platform_node_force"][:, :3]).max()
        reactions = comp.model({k: comp._inputs[k] for k in comp._inputs}).static().reactions
        npt.assert_allclose(reactions, 0.0, atol=1e-8 * scale)

        # Partials, with two load cases and with fairleads at one node or more, also after a change of the numbers
        opt["WISDEM"]["n_dlc"] = 2
        two = {k: np.concatenate((v, np.where(v == NULL, v, 1.3 * v + 0.1)), axis=-1) for k, v in inputs.items() if np.shape(v)[1:] and np.shape(v)[-1] == 1}
        inputs.update(two)
        inputs["platform_offset"] = np.array([[3.0, -1.0, 0.2, 0.03, 0.06, 0.02], [5.0, 0.5, -0.1, -0.02, 0.1, 0.0]]).T
        assert_partials(problem(frame.PlatformLoads(options=opt), inputs))
        for k in range(1, 3):
            inputs["mooring_fairlead_joints"] = np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]])[[0, 0, k]]
            p = problem(frame.PlatformBalance(options=opt), inputs)
            assert_partials(p)
            for name in ("platform_node_force", "platform_gravity", "platform_acceleration"):
                inputs[name] = p[name]
            self.check_balance(inputs, opt)
            p = problem(frame.FrameAnalysis(options=opt), inputs)
            assert_partials(p, rtol=1e-6, atol=1e-6)
        nodes, first = inputs["platform_nodes"].copy(), inputs["platform_elem_n1"].copy()
        order = [2, 0, 3, 1]
        nodes[:4] = nodes[order]
        renumber = lambda e: np.r_[np.argsort(order)[e[:n].astype(int)], e[n:]]
        change = {"platform_nodes": nodes, "platform_elem_n1": renumber(first), "platform_elem_n2": renumber(inputs["platform_elem_n2"])}
        forces = p["platform_Fz"].copy()
        change["platform_node_force"] = np.r_[inputs["platform_node_force"][order], inputs["platform_node_force"][4:]]
        set_inputs(p, change)
        assert_partials(p, rtol=1e-6, atol=1e-6)
        npt.assert_allclose(p["platform_Fz"], forces, rtol=1e-6)

    def check_balance(self, inputs, opt):
        """Forces and moments about the origin of everything that acts on the frame."""
        nodes = inputs["platform_nodes"][:4]
        n = np.sum(inputs["platform_elem_A"] != NULL)
        ends = nodes[np.c_[inputs["platform_elem_n1"], inputs["platform_elem_n2"]][:n].astype(int)]
        for k in range(inputs["platform_offset"].shape[1]):
            f, g = inputs["platform_node_force"][:4, :, k], inputs["platform_gravity"][:, k]
            force, moment = f[:, :3].sum(axis=0), f[:, 3:].sum(axis=0) + np.cross(nodes, f[:, :3]).sum(axis=0)
            size = np.abs(f[:, :3]).sum()
            for e, (a, b) in enumerate(ends):
                L = np.linalg.norm(b - a)
                w = inputs["platform_elem_rho"][e] * inputs["platform_elem_A"][e] * L * g
                w = w + L * util.member_axes(b - a).T @ [inputs[f"platform_elem_P{c}1"][e, k] for c in "xyz"]  # the loads are uniform
                force, moment = force + w, moment + np.cross(0.5 * (a + b), w)
            masses = frame.PlatformMasses(opt)
            for name, cg, _ in masses.names:
                w = np.sum(inputs[name]) * g
                force, moment = force + w, moment + np.cross(inputs[cg], w)
            npt.assert_allclose(force, 0.0, atol=1e-9 * size)
            npt.assert_allclose(moment, 0.0, atol=1e-9 * size * 50.0)


class TestTowerModal(unittest.TestCase):
    def modes(self, platform, geom=False, springs=1.0):
        """Uniform tower without RNA on a platform with a mass relative to that of the tower."""
        n, L = 41, 100.0
        A, I, E, rho = 0.5, 0.4, 2e11, 8000.0
        prob = om.Problem(reports=False)
        opt = {"shear": False, "geom": geom, "modal_method": 1, "tol": 1e-9, "shift": 0.0}
        prob.model.add_subsystem("tower", frame.TowerModal(n_full=n, frame3dd_opt=opt), promotes=["*"])
        prob.setup()
        prob["tower_xyz"] = np.c_[np.zeros((n, 2)), np.linspace(10.0, 10.0 + L, n)]
        for k, v in dict(A=A, Asx=A / 2, Asy=A / 2, Ixx=I, Iyy=I, J0=2 * I, rho=rho, E=E, G=8e10).items():
            prob["tower_" + k] = v
        m = platform * rho * A * L
        prob["platform_mass"] = m
        prob["platform_total_center_of_mass"] = np.array([0.0, 0.0, 10.0])
        prob["platform_I_total"] = np.r_[m * np.ones(3) * L**2, np.zeros(3)]
        # Springs that balance the weights, which would tip it over
        tilt = gravity * (rho * A * L * (10.0 + 0.5 * L) + m * 10.0)
        prob["mooring_stiffness"] = np.diag([1e-4 * m, 1e-4 * m, 1e-4 * m, springs * tilt, springs * tilt, m])
        prob.run_model()
        return prob, np.sqrt(E * I / (rho * A * L**4)) / (2 * np.pi)

    def testFreeFree(self):
        """Without a platform the tower is a beam with two free ends.  With a very heavy one the base stands still."""
        for platform, roots in ((1e-5, (4.7300407, 7.8532046)), (1e4, (1.8751041, 4.6940911))):
            prob, f = self.modes(platform)
            for k in ("fore_aft_freqs", "side_side_freqs"):
                # the rotary inertia of the sections, not in the exact values, takes off up to 0.5%
                npt.assert_allclose(prob[k][:2], f * np.array(roots) ** 2, rtol=0.006)
            npt.assert_allclose(prob["f1"], min(prob["fore_aft_freqs"][0], prob["side_side_freqs"][0]))

        # The shapes are relative to the motion of the base
        prob, _ = self.modes(1e-5)
        b, s = 4.7300407, np.linspace(0, 1, 21)
        c = (np.cosh(b) - np.cos(b)) / (np.sinh(b) - np.sin(b))
        y = np.cosh(b * s) + np.cos(b * s) - c * (np.sinh(b * s) + np.sin(b * s))
        y = y - 2.0 + 2.0 * b * c * s  # without displacement and slope at s = 0
        poly = s[:, np.newaxis] ** np.arange(2, 7) @ prob["fore_aft_modes"][0]
        npt.assert_allclose(poly, y / y[-1], atol=0.01)

    def testWeight(self):
        """The weight of the tower lowers the frequencies a little and does not make it unstable."""
        plain, heavy = self.modes(10.0, springs=1.2)[0]["fore_aft_freqs"], self.modes(10.0, geom=True, springs=1.2)[0]["fore_aft_freqs"]
        npt.assert_array_less(heavy[:2], plain[:2])
        npt.assert_allclose(heavy[:2], plain[:2], rtol=0.05)

    def testRigid(self):
        """The lowest six modes of a stiff tower with its platform are the rigid ones of RigidModes."""
        inputs = dict(rho_water=1025.0, platform_displacement=8e3, platform_center_of_buoyancy=[0.0, 0.0, -65.0])
        inputs.update(platform_waterplane=[80.0, 0.0, 0.0, 500.0, 500.0, 0.0])
        inputs["mooring_stiffness"] = np.diag([4e4, 5e4, 1e4, 1e8, 1e8, 1e8])
        inputs["platform_added_mass"] = A = np.diag([8e6, 8e6, 2e5, 4e10, 4e10, 0.0])
        A[0, 4] = A[4, 0] = -5.2e8
        A[1, 3] = A[3, 1] = 5.2e8
        L, rhoA, E = 80.0, 4000.0, 2e13
        for geom in (False, True):
            prob, _ = self.modes(10.0, geom=geom, springs=1.2)
            prob["tower_xyz"][:, 2] = np.linspace(10.0, 10.0 + L, 41)
            prob["tower_rho"], prob["tower_A"], prob["tower_E"], prob["tower_G"] = rhoA, 1.0, E, E
            m, z, I = 7e6, -85.0, 6e9
            prob["platform_mass"], prob["platform_total_center_of_mass"], prob["platform_I_total"] = m, [0.0, 0.0, z], [I, I, 1e8, 0.0, 0.0, 0.0]
            for k, v in inputs.items():
                prob[k] = v
            prob.run_model()
            comp = prob.model.tower
            freq = comp.model({k: comp._inputs[k] for k in comp._inputs}).modes(8).freq[:6]

            tower = rhoA * L
            total = m + tower
            cg = (m * z + tower * 50.0) / total
            J = I + m * (z - cg) ** 2 + tower * (L**2 / 12.0 + (50.0 - cg) ** 2)
            more = dict(system_mass=total, system_center_of_mass=[0.0, 0.0, cg], system_I=[J, J, 1e8, 0.0, 0.0, 0.0])
            rigid = problem(RigidModes(), {**inputs, **more})
            npt.assert_allclose(np.sort(freq), np.sort(1.0 / rigid["rigid_body_periods"]), rtol=2e-3)

    def testPartials(self):
        for geom in (False, True):
            prob, _ = self.modes(10.0, geom=geom, springs=1.2)
            m = prob["platform_mass"][0]
            prob["tower_Iyy"] *= 1.1  # no repeated frequencies
            prob["rna_mass"], prob["rna_cg"] = 0.05 * m, [-3.0, 0.4, 2.0]
            prob["rna_I"] = m * np.array([5.0, 5.0, 5.0, 0.1, 0.2, 0.1])
            prob["platform_added_mass"] = added = m * np.diag([0.5, 0.4, 0.8, 2e3, 3e3, 1e3])
            added[0, 4] = added[4, 0] = -10.0 * m
            prob["platform_total_center_of_mass"] = [0.5, -0.3, -5.0]
            prob["mooring_stiffness"] = prob["mooring_stiffness"] + m * np.diag([1e-2, 1e-2, 0.1, 100.0, 100.0, 10.0])
            prob["rho_water"], prob["platform_displacement"] = 1025.0, 1.1 * m / 1025.0
            prob["platform_center_of_buoyancy"], prob["platform_waterplane"] = [0.5, 0.2, -3.0], [50.0, 10.0, -20.0, 900.0, 800.0, 30.0]
            prob.model.comp = prob.model.tower
            assert_partials(prob, rtol=1e-5, atol=1e-5)


class TestFloatingPost(unittest.TestCase):
    """Two circular members and a rectangular one, the first with a connection inside of a joint, and two load cases."""

    names = ("D", "a", "b", "t", "L", "L_bay", "A", "Asx", "Asy", "Ixx", "Iyy", "J0", "TorsC", "E", "G", "sigma_y")

    def outputs(self, keep=slice(None), scale=1.0, partials=False):
        E, G, fy = 2e11, 7.9e10, 3.5e8
        rows = []
        for d, L, bay in ((0.01, 3.0, 50.0), (6.0, 10.0, 7.0), (6.0, 10.0, 12.0), (4.0, 20.0, 50.0)):  # with and without rings
            s = Tube(max(d, 0.1), 0.04 if d > 1 else 0.01)
            rows.append([d, 0, 0, s.t, L, bay, s.Area, s.Asx, s.Asy, s.Ixx, s.Iyy, s.J0, s.TorsConst, E, G, fy])
        s = Rectangle(8.0, 5.0, 0.03)
        rows.append([0, 8.0, 5.0, 0.03, 30.0, 30.0, s.Area, s.Asx, s.Asy, s.Ixx, s.Iyy, s.J0, s.TorsConst, E, G, fy])
        rows, memid = np.array(rows, dtype=float)[keep], np.array([0, 0, 0, 1, 2])[keep]
        loads = scale * 1e6 * np.array([[-3, 1], [-4, 1], [-5, 2], [-6, 3], [-7, 4.0]])[keep]
        n = len(rows)
        comp = frame.FloatingPost(options=dict(gamma_f=1.2, gamma_m=1.1, gamma_n=1.0, gamma_b=1.0), n_dlc=2, n_elem=8)
        p = om.Problem(reports=False)
        p.model.add_subsystem("comp", comp, promotes=["*"])
        p.setup()
        for k, v in zip(self.names, rows.T):
            p["platform_elem_" + k][:n] = v
        p["platform_elem_memid"][:n] = list(memid)
        p["platform_elem_k_buckling"][:n] = [2.0 if k == 0 else 1.0 for k in memid]
        p["platform_elem_qdyn"][:n] = 100.0
        for k, f in (("Fz", 1.0), ("Vx", 0.2), ("Vy", 0.1), ("Mxx", 1.0), ("Myy", 3.0), ("Mzz", 0.5)):
            p["platform_" + k][:n] = f * loads
        p.run_model()
        if partials:
            assert_partials(p)
        return [p["constr_platform_" + k][:n] for k in ("stress", "shell_buckling", "global_buckling")], rows, loads

    def testLoadsOfEachElement(self):
        (stress, shell, buckling), rows, loads = self.outputs()
        npt.assert_equal(np.array([stress[0], shell[0], buckling[0]]), 0.0)  # inside of the joint
        self.assertTrue(np.all(stress[1:] > 0) and np.all(shell[1:4] > 0) and np.all(buckling[1:] > 0))
        # each member as if it was alone
        for keep in (slice(1, 3), slice(3, 4), slice(4, 5)):
            for full, alone in zip((stress, shell, buckling), self.outputs(keep)[0]):
                npt.assert_allclose(full[keep], alone, rtol=1e-12)

    def testPartials(self):
        for scale in (0.1, 1.0, 10.0, -1.0):  # also with loads that are too large, and with tension
            self.outputs(scale=scale, partials=True)

    def testStress(self):
        (stress, _, _), rows, loads = self.outputs()
        for i in (3, 4):
            v = dict(zip(self.names, rows[i]))
            F = loads[i, 0]
            x, y = (v["D"],) * 2 if i == 3 else (v["a"], v["b"])
            M = np.hypot(1, 3) * abs(F) * x / 2 / v["Iyy"] if i == 3 else abs(F) * (y / 2 / v["Ixx"] + 3 * x / 2 / v["Iyy"])
            axial = abs(F) / v["A"] + M
            if i == 3:
                shear = 0.5 * abs(F) * x / 2 / v["J0"] + np.hypot(0.2, 0.1) * abs(F) / v["Asx"]
                hoop = -100.0 * (x - v["t"]) / 2 / v["t"]
                expect = 1.32 * np.sqrt(axial**2 - axial * hoop + hoop**2 + 3 * shear**2) / v["sigma_y"]
            else:
                shear = np.hypot(*(0.5 * abs(F) / v["TorsC"] + c * abs(F) / v[k] for c, k in ((0.2, "Asx"), (0.1, "Asy"))))
                hoop = -100.0 * x / 2 / v["t"]
                expect = 1.32**2 * (axial**2 - axial * hoop + hoop**2 + 3 * shear**2) / v["sigma_y"] ** 2
            npt.assert_allclose(stress[i, 0], expect, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
