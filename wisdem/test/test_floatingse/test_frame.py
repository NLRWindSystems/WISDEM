import unittest

import numpy as np
import numpy.testing as npt

import wisdem.commonse.utilization_eurocode as util_euro
import wisdem.floatingse.floating_frame as frame
import wisdem.floatingse.floating_system as sys
from wisdem.commonse.cylinder_member import NULL, MEMMAX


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

        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            for var in ["Px", "Py", "Pz", "qdyn"]:
                inputs[f"member{k}_{kname}:{var}"] = NULL * np.ones((MEMMAX, 1))

            inputs[f"member{k}_{kname}:Px"][:2, :] = 1.0
            inputs[f"member{k}_{kname}:Py"][:2, :] = 2.0
            inputs[f"member{k}_{kname}:Pz"][:2, :] = 3.0
            inputs[f"member{k}_{kname}:qdyn"][:2, :] = 4.0

        myobj = frame.PlatformLoads(options=opt)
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

        inputs["tower_nodes"] = NULL * np.ones((MEMMAX, 3))
        inputs["tower_Rnode"] = NULL * np.ones(MEMMAX)
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            inputs[f"member{k}_{kname}:nodes_xyz"] = NULL * np.ones((MEMMAX, 3))
            inputs[f"member{k}_{kname}:nodes_r"] = NULL * np.ones(MEMMAX)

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
            "Px",
            "Py",
            "Pz",
            "qdyn",
        ]:
            inputs["tower_elem_" + var] = NULL * np.ones(MEMMAX)
            for k in range(n_member):
                kname = opt["floating"]["members"]["name"][k]
                if var in ["Px", "Py", "Pz", "qdyn"]:
                    inputs[f"member{k}_{kname}:{var}"] = NULL * np.ones((MEMMAX, 1))
                else:
                    inputs[f"member{k}_{kname}:section_{var}"] = NULL * np.ones(MEMMAX)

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
            inputs[f"member{k}_{kname}:idx_cb"] = np.array([ 0 ], dtype=np.int_)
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
            inputs[f"member{k}_{kname}:added_mass"] = np.arange(6)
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
        myobj.node_mem2glob = {}
        myobj.node_glob2mem = {}
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        myobj = sys.PlatformTurbineSystem(options=opt)
        myobj.compute(inputs, outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        myobj = frame.PlatformLoads(options=opt)
        myobj.compute(inputs, outputs)
        for k in outputs:
            inputs[k] = outputs[k]
        for k in discrete_outputs:
            discrete_inputs[k] = discrete_outputs[k]
        myobj = frame.FrameAnalysis(options=opt)
        myobj.compute(inputs, outputs)
        self.assertTrue(True)


class TestPost(unittest.TestCase):
    """Stress and buckling of two circular members with a ghost section, and a rectangular one, for two load cases."""

    def setUp(self):
        from wisdem.commonse.cross_sections import Rectangle, Tube

        opt = dict(gamma_f=1.35, gamma_m=1.3, gamma_n=1.0, gamma_b=1.1)
        members = {"platform_elem_memid": np.array([0, 1, 1, 2, 2])}
        self.post = frame.FloatingPost(options=opt, shape=["circular", "circular", "rectangular"], n_dlc=2, members=members)
        tube, box = Tube(np.array([8.0, 6.0, 1.0]), np.array([0.05, 0.04, 0.05])), Rectangle(np.full(2, 7.0), np.full(2, 4.0), np.full(2, 0.05))
        x = {k: np.r_[getattr(tube, k), getattr(box, k)] for k in ("Asx", "Asy", "Ixx", "Iyy", "J0")}
        x.update(A=np.r_[tube.Area, box.Area], TorsC=np.r_[tube.TorsConst, box.TorsConst], t=np.r_[tube.t, box.t])
        x.update(D=np.array([8.0, 6.0, 1e-2, 0.0, 0.0]), a=np.array([0.0, 0.0, 0.0, 7.0, 7.0]), b=np.array([0.0, 0.0, 0.0, 4.0, 4.0]))
        x.update(L=np.array([10.0, 12.0, 3.0, 9.0, 11.0]), E=np.full(5, 2e11), G=np.full(5, 7.9e10), sigma_y=np.full(5, 3.45e8))
        self.x = {}
        for k, v in x.items():
            self.x["platform_elem_" + k] = np.r_[v, np.full(frame.NELEM_MAX - 5, NULL)]
        self.loads = dict(Fz=-1e7, Vx=-2e6, Vy=1e6, Mxx=3e7, Myy=-5e7, Mzz=2e7)
        scale = np.array([[1.0, 0.5], [0.8, 1.2], [1.0, 1.0], [0.7, 1.1], [0.9, 0.4]])
        for k, v in dict(elem_qdyn=1e3, **self.loads).items():
            self.x["platform_" + k] = np.full((frame.NELEM_MAX, 2), NULL)
            self.x["platform_" + k][:5] = v * scale
        self.scale, self.tube, self.box = scale, tube, box

    def run_post(self, x):
        y = {}
        self.post.compute(x, y)
        return {k[len("constr_platform_") :]: v for k, v in y.items()}

    def testStress(self):
        y = self.run_post(self.x)["stress"]
        npt.assert_equal(y[5:], NULL)
        npt.assert_equal(y[2], 0.0)
        F = self.loads
        gamma = 1.35 * 1.3

        # compression adds to bending
        tube, i = self.tube, 0
        axial = 1e7 / tube.Area[i] + np.hypot(F["Mxx"], F["Myy"]) * 4.0 / tube.Iyy[i]
        shear = F["Mzz"] * 4.0 / tube.J0[i] + np.hypot(F["Vx"], F["Vy"]) / tube.Asx[i]
        hoop = -1e3 * 3.975 / 0.05
        ref = gamma * np.sqrt(axial**2 + hoop**2 - axial * hoop + 3.0 * shear**2) / 3.45e8
        self.assertAlmostEqual(y[0, 0], ref, 8)

        box = self.box  # with side a = 7 m along x and side b = 4 m along y
        axial = 1e7 / box.Area[0] + 3e7 * 2.0 / box.Ixx[0] + 5e7 * 3.5 / box.Iyy[0]
        torsion = 2e7 / box.TorsConst[0]
        shear2 = (torsion + 2e6 / box.Asx[0]) ** 2 + (torsion + 1e6 / box.Asy[0]) ** 2
        hoop = -1e3 * 3.5 / 0.05
        s, k = 0.7, (axial, hoop, shear2)
        ref = util_euro.YieldCriterionEurocode(s * k[0], s * k[1], s * np.sqrt(k[2]), gamma, 3.45e8)
        npt.assert_allclose(y[3, 0], ref, rtol=1e-9)

    def testLoadCases(self):
        """Each load case gives the same result alone, and stronger loads give a higher utilization."""
        y = self.run_post(self.x)
        for k in range(2):
            x = dict(self.x)
            for name in ("elem_qdyn", *self.loads):
                x["platform_" + name] = self.x["platform_" + name][:, [k, k]]
            one = self.run_post(x)
            for name, v in y.items():
                npt.assert_allclose(one[name][:, 0], v[:, k], err_msg=name)
        for name, v in y.items():
            kept = [0, 1] if name == "shell_buckling" else [0, 1, 3, 4]
            npt.assert_array_equal(v[kept, 0] > v[kept, 1], self.scale[kept, 0] > self.scale[kept, 1], name)
            self.assertTrue(np.all(v[kept] > 0.0), name)


if __name__ == "__main__":
    unittest.main()
