import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.commonse.utilities as util
import wisdem.commonse.cylinder_member as member
from wisdem.commonse import gravity as g
from wisdem.commonse.cross_sections import Tube

NULL = member.NULL
NHEIGHT = 6
NPTS = member.get_nfull(NHEIGHT)
myones = np.ones((NPTS,))
secones = np.ones((NPTS - 1,))


class TestInputs(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        # Test land based, 1 material
        self.inputs["s_in"] = np.linspace(0, 1, 5)
        self.inputs["layer_thickness"] = 0.25 * np.ones((1, 5))
        self.inputs["s_const1"] = 0.0
        self.inputs["s_const2"] = 0.0
        self.inputs["joint1"] = np.zeros(3)
        self.inputs["joint2"] = np.r_[np.zeros(2), 1e2]
        self.inputs["outer_diameter_in"] = 8 * np.ones(5)
        self.discrete_inputs["layer_materials"] = ["steel"]
        self.discrete_inputs["ballast_materials"] = ["slurry", "slurry", "seawater"]
        self.inputs["E_mat"] = 1e9 * np.ones((2, 3))
        self.inputs["E_user"] = 0.0
        self.inputs["G_mat"] = 1e8 * np.ones((2, 3))
        self.inputs["sigma_y_mat"] = np.array([1e7, 1e7])
        self.inputs["sigma_ult_mat"] = 1e7 * np.ones((2, 3))
        self.inputs["wohler_exp_mat"] = np.array([1e1, 1e1])
        self.inputs["wohler_A_mat"] = np.array([1e1, 1e1])
        self.inputs["rho_mat"] = np.array([1e4, 1e5])
        self.inputs["rho_water"] = 1e3
        self.inputs["unit_cost_mat"] = np.array([1e1, 2e1])
        self.inputs["outfitting_factor_in"] = 1.05
        self.discrete_inputs["material_names"] = ["steel", "slurry"]
        self.opt = {}
        self.opt["n_height"] = [5]
        self.opt["n_layers"] = [1]
        self.opt["n_ballasts"] = [3]
        self.shape = "circular"

    def testDiscYAML_1Material(self):
        outputs = {}
        myobj = member.DiscretizationYAML(options=self.opt, idx=0, n_mat=2, shape=self.shape)
        myobj.compute(self.inputs, outputs, self.discrete_inputs, self.discrete_outputs)

        myones = np.ones(4)
        self.assertEqual(outputs["height"], 100.0)
        npt.assert_equal(outputs["section_height"], 25.0 * myones)
        npt.assert_equal(outputs["outer_diameter"], self.inputs["outer_diameter_in"])
        npt.assert_equal(outputs["wall_thickness"], 0.25 * myones)
        npt.assert_equal(outputs["E"], 1e9 * myones)
        npt.assert_equal(outputs["G"], 1e8 * myones)
        npt.assert_equal(outputs["sigma_y"], 1e7 * myones)
        npt.assert_equal(outputs["sigma_ult"], 1e7 * myones)
        npt.assert_equal(outputs["rho"], 1e4 * myones)
        npt.assert_equal(outputs["unit_cost"], 1e1 * myones)
        npt.assert_equal(outputs["outfitting_factor"], 1.05 * myones)
        npt.assert_equal(outputs["ballast_density"], np.array([1e5, 1e5, 1e3]))
        npt.assert_equal(outputs["ballast_unit_cost"], np.array([2e1, 2e1, 0.0]))
        A = np.pi * (16 - 3.75**2)
        I = (256.0 - 3.75**4) * np.pi / 4.0
        npt.assert_equal(outputs["z_param"], 100 * np.linspace(0, 1, 5))
        npt.assert_equal(outputs["sec_loc"], np.linspace(0, 1, 4))
        # npt.assert_equal(outputs["str_tw"], np.zeros(nout))
        # npt.assert_equal(outputs["tw_iner"], np.zeros(nout))
        npt.assert_equal(outputs["mass_den"], 1.05 * 1e4 * A * myones)
        npt.assert_equal(outputs["foreaft_iner"], 1.05 * 1e4 * I * myones)
        npt.assert_equal(outputs["sideside_iner"], 1.05 * 1e4 * I * myones)
        npt.assert_equal(outputs["foreaft_stff"], 1e9 * I * myones)
        npt.assert_equal(outputs["sideside_stff"], 1e9 * I * myones)
        npt.assert_equal(outputs["tor_stff"], 1e8 * 2 * I * myones)
        npt.assert_equal(outputs["axial_stff"], 1e9 * A * myones)
        # npt.assert_equal(outputs["cg_offst"], np.zeros(nout))
        # npt.assert_equal(outputs["sc_offst"], np.zeros(nout))
        # npt.assert_equal(outputs["tc_offst"], np.zeros(nout))

    def testDiscYAML_2Materials(self):
        outputs = {}

        # Test land based, 2 materials
        self.inputs["layer_thickness"] = np.array([[0.2, 0.2, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1, 0.1]])
        self.discrete_inputs["layer_materials"] = ["steel", "other"]
        self.inputs["E_mat"] = 1e9 * np.vstack((np.ones((2, 3)), 2 * np.ones((1, 3))))
        self.inputs["G_mat"] = 1e8 * np.vstack((np.ones((2, 3)), 2 * np.ones((1, 3))))
        self.inputs["sigma_y_mat"] = np.array([1e7, 1e7, 2e7])
        self.inputs["sigma_ult_mat"] = 1e7 * np.vstack((np.ones((2, 3)), 2 * np.ones((1, 3))))
        self.inputs["wohler_exp_mat"] = np.array([1e1, 1e1, 1e1])
        self.inputs["wohler_A_mat"] = np.array([1e1, 1e1, 1e1])
        self.inputs["rho_mat"] = np.array([1e4, 1e5, 2e4])
        self.inputs["unit_cost_mat"] = np.array([1e1, 2e1, 2e1])
        self.discrete_inputs["material_names"] = ["steel", "slurry", "other"]
        self.opt["n_layers"] = [2]
        myobj = member.DiscretizationYAML(options=self.opt, idx=0, n_mat=3, shape=self.shape)
        myobj.compute(self.inputs, outputs, self.discrete_inputs, self.discrete_outputs)

        # Define mixtures
        v = np.r_[np.mean([0.2, 0]), np.mean([0.1, 0.0])]
        vv = v / v.sum()
        x = np.r_[1, 2]
        xx1 = np.sum(x * vv)  # Mass weighted
        xx2 = 0.5 * np.sum(vv * x) + 0.5 / np.sum(vv / x)  # Volumetric method
        xx3 = np.sum(x * x * vv) / xx1  # Mass-cost weighted
        self.assertEqual(outputs["height"], 100.0)
        npt.assert_equal(outputs["section_height"], 25.0 * np.ones(4))
        npt.assert_equal(outputs["outer_diameter"], self.inputs["outer_diameter_in"])
        npt.assert_almost_equal(outputs["wall_thickness"], np.array([0.2, 0.2, v.sum(), 0.1]))
        npt.assert_almost_equal(outputs["E"], 1e9 * np.array([1, 1, xx2, 2]))
        npt.assert_almost_equal(outputs["G"], 1e8 * np.array([1, 1, xx2, 2]))
        npt.assert_almost_equal(outputs["sigma_y"], 1e7 * np.array([1, 1, xx2, 2]))
        npt.assert_almost_equal(outputs["sigma_ult"], 1e7 * np.array([1, 1, xx2, 2]))
        npt.assert_almost_equal(outputs["rho"], 1e4 * np.array([1, 1, xx1, 2]))
        npt.assert_almost_equal(outputs["unit_cost"], 1e1 * np.array([1, 1, xx3, 2]))
        npt.assert_equal(outputs["outfitting_factor"], 1.05 * np.ones(4))
        npt.assert_equal(outputs["ballast_density"], np.array([1e5, 1e5, 1e3]))
        npt.assert_equal(outputs["ballast_unit_cost"], np.array([2e1, 2e1, 0.0]))

    def test_sconst(self):
        outputs = {}
        self.inputs["s_const1"] = 0.1
        myobj = member.DiscretizationYAML(options=self.opt, idx=0, n_mat=2, shape=self.shape)
        myobj.compute(self.inputs, outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(outputs["s"], np.array([0.0, 0.1, 0.5, 0.75, 1.0]))

        self.inputs["s_const1"] = 0.0
        self.inputs["s_const2"] = 0.9
        myobj.compute(self.inputs, outputs, self.discrete_inputs, self.discrete_outputs)
        npt.assert_equal(outputs["s"], np.array([0.0, 0.25, 0.5, 0.9, 1.0]))


class TestFullDiscretization(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}

        self.inputs["s"] = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
        self.inputs["height"] = 1e1
        self.member_shape_variables = ["outer_diameter"]
        self.inputs["outer_diameter"] = 5.0 * np.ones(5)
        self.inputs["wall_thickness"] = 0.05 * np.ones(4)
        self.inputs["unit_cost"] = 1.0 * np.ones(4)
        self.inputs["E"] = 2e9 * np.ones(4)
        self.inputs["G"] = 2e7 * np.ones(4)
        self.inputs["sigma_y"] = 3e9 * np.ones(4)
        self.inputs["sigma_ult"] = 3e9 * np.ones(4)
        self.inputs["rho"] = 7850 * np.ones(4)
        self.inputs["outfitting_factor"] = 1.05 * np.ones(4)
        self.inputs["unit_cost"] = 7.0 * np.ones(4)
        self.inputs["joint1"] = np.zeros(3)
        self.inputs["joint2"] = np.r_[np.zeros(2), 1e2]

        self.mydis = member.MemberDiscretization(n_height=5, n_refine=2, member_shape_variables=self.member_shape_variables)

    def testRefine2(self):
        self.mydis.compute(self.inputs, self.outputs)
        npt.assert_array_equal(self.outputs["z_full"], np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0]))
        npt.assert_array_equal(self.outputs["outer_diameter_full"], 5.0 * np.ones(9))
        npt.assert_array_equal(self.outputs["t_full"], 0.05 * np.ones(8))
        npt.assert_array_equal(self.outputs["E_full"], 2e9 * np.ones(8))
        npt.assert_array_equal(self.outputs["G_full"], 2e7 * np.ones(8))
        npt.assert_array_equal(self.outputs["nu_full"], 49 * np.ones(8))
        npt.assert_array_equal(self.outputs["sigma_y_full"], 3e9 * np.ones(8))
        # npt.assert_array_equal(self.outputs["sigma_ult_full"], 3e9 * np.ones(8))
        npt.assert_array_equal(self.outputs["rho_full"], 7850 * np.ones(8))
        npt.assert_array_equal(self.outputs["unit_cost_full"], 7 * np.ones(8))
        npt.assert_array_equal(self.outputs["outfitting_full"], 1.05 * np.ones(8))

        npt.assert_almost_equal(self.outputs["s_full"], np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]))
        for k in self.inputs["s"]:
            self.assertIn(k, self.outputs["s_full"])

    def testRefineInterp(self):
        self.inputs["outer_diameter"] = np.array([5.0, 5.0, 6.0, 7.0, 7.0])
        self.inputs["wall_thickness"] = 1e-2 * np.array([5.0, 5.0, 6.0, 7.0])
        self.mydis.compute(self.inputs, self.outputs)
        npt.assert_almost_equal(self.outputs["s_full"], np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]))
        npt.assert_array_equal(self.outputs["z_full"], np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0]))
        npt.assert_array_equal(self.outputs["outer_diameter_full"], np.array([5.0, 5.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.0, 7.0]))
        npt.assert_array_equal(self.outputs["t_full"], 1e-2 * np.array([5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 7.0, 7.0]))
        npt.assert_array_equal(self.outputs["E_full"], 2e9 * np.ones(8))
        npt.assert_array_equal(self.outputs["G_full"], 2e7 * np.ones(8))
        npt.assert_array_equal(self.outputs["nu_full"], 49 * np.ones(8))
        npt.assert_array_equal(self.outputs["sigma_y_full"], 3e9 * np.ones(8))
        # npt.assert_array_equal(self.outputs["sigma_ult_full"], 3e9 * np.ones(8))
        npt.assert_array_equal(self.outputs["rho_full"], 7850 * np.ones(8))
        npt.assert_array_equal(self.outputs["unit_cost_full"], 7 * np.ones(8))
        npt.assert_array_equal(self.outputs["outfitting_full"], 1.05 * np.ones(8))


class TestMemberComponent(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}

        self.inputs["s_full"] = np.linspace(0, 1, NPTS)
        self.inputs["z_full"] = 100 * np.linspace(0, 1, NPTS)
        self.inputs["height"] = 100
        self.inputs["outer_diameter_full"] = 10.0 * myones
        self.inputs["t_full"] = 0.05 * secones
        self.inputs["rho_full"] = 1e3 * secones
        self.inputs["E_full"] = 1e6 * secones
        self.inputs["G_full"] = 1e5 * secones
        self.inputs["sigma_y_full"] = 2e5 * secones
        # self.inputs["sigma_ult_full"] = 2e5 * secones
        self.inputs["outfitting_full"] = 1.1 * secones
        self.inputs["unit_cost_full"] = 1.0 * secones
        self.inputs["painting_cost_rate"] = 10.0
        self.inputs["labor_cost_rate"] = 2.0

        self.inputs["bulkhead_grid"] = np.array([0.0, 0.08, 0.16, 0.48, 0.88, 1.0])
        nbulk = len(self.inputs["bulkhead_grid"])
        self.inputs["bulkhead_thickness"] = 1.0 * np.ones(nbulk)

        self.inputs["ring_stiffener_web_thickness"] = 0.2
        self.inputs["ring_stiffener_flange_thickness"] = 0.3
        self.inputs["ring_stiffener_web_height"] = 0.5
        self.inputs["ring_stiffener_flange_width"] = 1.0
        self.inputs["ring_stiffener_spacing"] = 0.2  # non-dimensional ring stiffener spacing

        self.inputs["axial_stiffener_web_thickness"] = 0.0
        self.inputs["axial_stiffener_flange_thickness"] = 0.0
        self.inputs["axial_stiffener_web_height"] = 0.0
        self.inputs["axial_stiffener_flange_width"] = 0.0
        self.inputs["axial_stiffener_spacing"] = 0.0

        self.inputs["ballast_grid"] = np.array([[0.0, 0.08], [0.08, 0.16], [0.16, 0.48]])
        self.inputs["ballast_density"] = np.array([2e3, 4e3, 1e2])
        self.inputs["ballast_volume"] = np.pi * np.array([10.0, 10.0, 0.0])
        self.inputs["ballast_unit_cost"] = np.array([2.0, 4.0, 0.0])

        self.inputs["grid_axial_joints"] = np.array([0.44, 0.55, 0.66])
        self.inputs["joint1"] = np.array([20.0, 10.0, -30.0])
        self.inputs["joint2"] = np.array([25.0, 10.0, 15.0])
        self.inputs["s_ghost1"] = 0.0
        self.inputs["s_ghost2"] = 1.0

        self.inputs["total_mass_user"] = 0.0

        opt = {}
        opt["n_height"] = [NHEIGHT]
        opt["n_ballasts"] = [3]
        opt["n_bulkheads"] = [nbulk]
        opt["n_axial_joints"] = [3]
        opt["outer_shape"] = ["circular"]
        self.mem = member.MemberComplex(options=opt, idx=0)
        self.mem.setup()
        self.mem.sections = member.SortedDict()

    def testSortedDict(self):
        # Test create list
        self.mem.add_section(0.0, 0.5, "sec0")
        self.mem.add_section(0.5, 1.0, "sec1")
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.5, 1.0])
        self.assertEqual(list(self.mem.sections.values()), ["sec0", "sec1", None])

        # Test adding a node
        self.mem.add_node(0.25)
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.25, 0.5, 1.0])
        self.assertEqual(list(self.mem.sections.values()), ["sec0", "sec0", "sec1", None])
        self.mem.sections[0.25] = "sec2"
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.25, 0.5, 1.0])
        self.assertEqual(list(self.mem.sections.values()), ["sec0", "sec2", "sec1", None])
        self.mem.add_node(0.25)
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.25, 0.5, 1.0])
        self.assertEqual(list(self.mem.sections.values()), ["sec0", "sec2", "sec1", None])

        # Test inserting a section
        self.mem.insert_section(0.75, 0.8, "sec3")
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.25, 0.5, 0.75, 0.8, 1.0])
        self.assertEqual(list(self.mem.sections.values()), ["sec0", "sec2", "sec1", "sec3", "sec1", None])
        self.mem.insert_section(0.45, 0.55, "sec4")
        self.assertEqual(list(self.mem.sections.keys()), [0.0, 0.25, 0.45, 0.5, 0.55, 0.75, 0.8, 1.0])
        self.assertEqual(
            list(self.mem.sections.values()), ["sec0", "sec2", "sec4", "sec4", "sec1", "sec3", "sec1", None]
        )

    def testMainSections(self):
        self.mem.add_main_sections(self.inputs, self.outputs)

        m = np.pi * 0.25 * (10.0**2 - 9.9**2) * 1e3 * 1.1 * 100.0
        Iax = 0.5 * m * 0.25 * (10.0**2 + 9.9**2)
        Ix = (1 / 12.0) * m * (3 * 0.25 * (10.0**2 + 9.9**2) + 100**2) + m * 50 * 50  # parallel axis on last term
        self.assertAlmostEqual(self.outputs["shell_mass"], m)
        self.assertAlmostEqual(self.outputs["shell_z_cg"], 50.0)
        npt.assert_almost_equal(self.outputs["shell_I_base"], [Ix, Ix, Iax, 0.0, 0.0, 0.0], decimal=5)
        self.assertGreater(self.outputs["shell_cost"], 1e3)

        key = list(self.mem.sections.keys())
        self.assertEqual(key, self.inputs["s_full"].tolist())
        for k in key:
            if k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
            else:
                self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
                self.assertAlmostEqual(self.mem.sections[k].t, 0.05)
                self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
                self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
                self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)

    def testMainSectionsWithAxial(self):
        self.inputs["axial_stiffener_web_thickness"] = 0.2
        self.inputs["axial_stiffener_flange_thickness"] = 0.3
        self.inputs["axial_stiffener_web_height"] = 0.5
        self.inputs["axial_stiffener_flange_width"] = 1.0
        self.inputs["axial_stiffener_spacing"] = 0.25 * np.pi

        self.mem.add_main_sections(self.inputs, self.outputs)

        A_stiff = 0.2 * 0.5 + 1 * 0.3
        n_stiff = 8
        m = np.pi * 0.25 * (10.0**2 - 9.9**2) * 1e3 * 1.1 * 100.0
        Iax = 0.5 * m * 0.25 * (10.0**2 + 9.9**2)
        Ix = (1 / 12.0) * m * (3 * 0.25 * (10.0**2 + 9.9**2) + 100**2) + m * 50 * 50  # parallel axis on last term
        m += n_stiff * A_stiff * 1e3 * 1.1 * 100.0
        Iz_stiff = n_stiff * (0.2 * 0.5 * (0.5 * 9.9 - 0.25) ** 2 + 1 * 0.3 * (0.5 * 9.9 - 0.5 - 0.15) ** 2)
        Iax += Iz_stiff * 1e3 * 1.1 * 100
        self.assertAlmostEqual(self.outputs["shell_mass"], m)
        self.assertAlmostEqual(self.outputs["shell_z_cg"], 50.0)
        self.assertAlmostEqual(self.outputs["shell_I_base"][2], Iax, 5)
        self.assertGreater(self.outputs["shell_cost"], 1e3)

        key = list(self.mem.sections.keys())
        self.assertEqual(key, self.inputs["s_full"].tolist())
        for k in key:
            if k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
            else:
                self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
                self.assertAlmostEqual(self.mem.sections[k].t, 0.05 + n_stiff * A_stiff / (2 * np.pi * 4.7))
                self.assertAlmostEqual(
                    self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2) + n_stiff * A_stiff
                )
                self.assertAlmostEqual(
                    self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64 + Iz_stiff
                )
                self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
                self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
                self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)

    def testMainSectionsWithGhost(self):
        self.inputs["s_ghost1"] = 0.0
        self.inputs["s_ghost2"] = 0.9
        self.mem.add_main_sections(self.inputs, self.outputs)

        m = np.pi * 0.25 * (10.0**2 - 9.9**2) * 1e3 * 1.1 * 90.0
        Iax = 0.5 * m * 0.25 * (10.0**2 + 9.9**2)
        Ix = (1 / 12.0) * m * (3 * 0.25 * (10.0**2 + 9.9**2) + 90**2) + m * 45 * 45
        self.assertAlmostEqual(self.outputs["shell_mass"], m)
        self.assertAlmostEqual(self.outputs["shell_z_cg"], 45.0)
        npt.assert_almost_equal(self.outputs["shell_I_base"], [Ix, Ix, Iax, 0.0, 0.0, 0.0], decimal=5)
        self.assertGreater(self.outputs["shell_cost"], 0.9 * 1e3)
        key = list(self.mem.sections.keys())
        npt.assert_equal(key, np.unique(np.r_[0.9, self.inputs["s_full"].tolist()]))
        for k in key:
            if k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
            else:
                if k < 0.9:
                    self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.05)
                    self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                    self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)
                else:
                    self.assertAlmostEqual(self.mem.sections[k].D, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].A, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].J0, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e8)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e7)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e7)

    def testBulk(self):
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_bulkhead_sections(self.inputs, self.outputs)
        bgrid = self.inputs["bulkhead_grid"]

        s_full = self.inputs["s_full"]
        key = list(self.mem.sections.keys())
        bulks = np.vstack(([0.0, 0.01], np.c_[bgrid[1:-1] - 0.005, bgrid[1:-1] + 0.005], [0.99, 1.0]))
        expect = np.unique(np.r_[s_full, bulks.flatten()])
        npt.assert_almost_equal(key, expect)
        for k in key:
            inbulk = np.any(np.logical_and(k >= bulks[:, 0], k < bulks[:, 1]))
            if inbulk:
                self.assertAlmostEqual(self.mem.sections[k].t, 5.0)
                self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 0**2))
                self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
            elif k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
                continue
            else:
                self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].t, 0.05)
                self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)

            self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
            self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
            self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
            self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)

        nbulk = len(bgrid)
        R_i = 0.5 * 10 - 0.05
        m_bulk = 1.1 * 1e3 * np.pi * R_i**2 * 1.0
        npt.assert_almost_equal(self.outputs["bulkhead_mass"], m_bulk * nbulk)
        npt.assert_almost_equal(self.outputs["bulkhead_z_cg"], 100 * bgrid.mean())

        J0 = 0.50 * m_bulk * R_i**2
        I0 = 0.25 * m_bulk * R_i**2

        I = np.zeros(6)
        I[2] = nbulk * J0
        for k in bgrid:
            I[0] += I0 + m_bulk * (100 * k) ** 2
        I[1] = I[0]
        npt.assert_almost_equal(self.outputs["bulkhead_I_base"], I)

        self.assertGreater(self.outputs["bulkhead_cost"], 2e3)

    def testBulkWithGhost(self):
        self.inputs["s_ghost1"] = 0.0
        self.inputs["s_ghost2"] = 0.9
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_bulkhead_sections(self.inputs, self.outputs)
        bgrid = np.minimum(0.9, self.inputs["bulkhead_grid"])

        s_full = self.inputs["s_full"]
        key = list(self.mem.sections.keys())
        bulks = np.vstack(([0.0, 0.01], np.c_[bgrid[1:-1] - 0.005, bgrid[1:-1] + 0.005], [0.89, 0.9]))
        expect = np.unique(np.r_[s_full, 0.9, bulks.flatten()])
        npt.assert_almost_equal(key, expect)
        for k in key:
            inbulk = np.any(np.logical_and(k >= bulks[:, 0], k < bulks[:, 1]))
            if inbulk:
                self.assertAlmostEqual(self.mem.sections[k].t, 5.0)
                self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 0**2))
                self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 0**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
            elif k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
                continue
            else:
                if k < 0.9:
                    self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.05)
                    self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)
                else:
                    self.assertAlmostEqual(self.mem.sections[k].A, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].J0, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].D, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e8)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e7)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e7)

        nbulk = len(bgrid)
        R_i = 0.5 * 10 - 0.05
        m_bulk = 1.1 * 1e3 * np.pi * R_i**2 * 1.0
        npt.assert_almost_equal(self.outputs["bulkhead_mass"], m_bulk * nbulk)
        npt.assert_almost_equal(self.outputs["bulkhead_z_cg"], 100 * bgrid.mean())

        J0 = 0.50 * m_bulk * R_i**2
        I0 = 0.25 * m_bulk * R_i**2

        I = np.zeros(6)
        I[2] = nbulk * J0
        for k in bgrid:
            I[0] += I0 + m_bulk * (100 * k) ** 2
        I[1] = I[0]
        npt.assert_almost_equal(self.outputs["bulkhead_I_base"], I)

        self.assertGreater(self.outputs["bulkhead_cost"], 2e3)

    def testStiff(self):
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_ring_stiffener_sections(self.inputs, self.outputs)

        s_stiff = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        z_stiff = 100 * s_stiff

        Rwo = 0.5 * (10 - 2 * 0.05)
        Rwi = Rwo - 0.5
        Rfi = Rwi - 0.3
        self.assertEqual(self.outputs["flange_spacing_ratio"], 0.1)
        nout = np.where(self.outputs["stiffener_radius_ratio"] == NULL)[0][0]
        self.assertEqual(nout, 5)
        npt.assert_almost_equal(self.outputs["stiffener_radius_ratio"][nout:], NULL)
        npt.assert_almost_equal(self.outputs["stiffener_radius_ratio"][:nout], 1 - Rfi / 5)
        self.assertEqual(self.outputs["constr_flange_compactness"], 0.375 * np.sqrt(5) * 2 * 0.3)
        self.assertEqual(self.outputs["constr_web_compactness"], np.sqrt(5) * 0.2 / 0.5)

        # Test Mass
        A1 = np.pi * (Rwo**2 - Rwi**2)
        A2 = np.pi * (Rwi**2 - Rfi**2)
        V1 = A1 * 0.2
        V2 = A2 * 1.0
        m1 = V1 * 1e3
        m2 = V2 * 1e3
        m = m1 + m2
        f = 0.2
        self.assertAlmostEqual(self.outputs["stiffener_mass"], m * 5)
        self.assertAlmostEqual(self.outputs["stiffener_z_cg"], 50.0)
        self.assertGreater(self.outputs["stiffener_cost"], 1e3)

        # Test moment
        I_web = member.I_cyl(Rwi, Rwo, 0.2, m1)
        I_fl = member.I_cyl(Rfi, Rwi, 1.0, m2)
        I_sec = (I_web + I_fl).flatten()

        I = np.zeros(6)
        I[0] = np.sum(I_sec[0] + m * z_stiff**2.0)
        I[1] = I[0]
        I[2] = 5 * I_sec[2]
        npt.assert_almost_equal(self.outputs["stiffener_I_base"], I)

        s_full = self.inputs["s_full"]
        key = list(self.mem.sections.keys())
        stiffs = np.array([[0.095, 0.105], [0.295, 0.305], [0.495, 0.505], [0.695, 0.705], [0.895, 0.905]])
        expect = np.unique(np.r_[s_full, stiffs.flatten()])
        npt.assert_almost_equal(key, expect)
        for k in key:
            instiff = np.any(np.logical_and(k >= stiffs[:, 0], k < stiffs[:, 1]))
            if instiff:
                a = f * A1 + A2 + np.pi * 0.25 * (10.0**2 - 9.9**2)
                self.assertAlmostEqual(self.mem.sections[k].A, a)
                self.assertGreater(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertGreater(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertGreater(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].t, 5 - np.sqrt(25 - a / np.pi))
            elif k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
                continue
            else:
                self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].t, 0.05)

            self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
            self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
            self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
            self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
            self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)

    def testStiffWithGhost(self):
        self.inputs["s_ghost1"] = 0.0
        self.inputs["s_ghost2"] = 0.9
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_ring_stiffener_sections(self.inputs, self.outputs)

        s_stiff = np.array([0.1, 0.3, 0.5, 0.7])
        z_stiff = 100 * s_stiff

        Rwo = 0.5 * (10 - 2 * 0.05)
        Rwi = Rwo - 0.5
        Rfi = Rwi - 0.3
        self.assertEqual(self.outputs["flange_spacing_ratio"], 0.1)
        nout = np.where(self.outputs["stiffener_radius_ratio"] == NULL)[0][0]
        self.assertEqual(nout, 4)
        npt.assert_almost_equal(self.outputs["stiffener_radius_ratio"][nout:], NULL)
        npt.assert_almost_equal(self.outputs["stiffener_radius_ratio"][:nout], 1 - Rfi / 5)
        self.assertEqual(self.outputs["constr_flange_compactness"], 0.375 * np.sqrt(5) * 2 * 0.3)
        self.assertEqual(self.outputs["constr_web_compactness"], np.sqrt(5) * 0.2 / 0.5)

        # Test Mass
        A1 = np.pi * (Rwo**2 - Rwi**2)
        A2 = np.pi * (Rwi**2 - Rfi**2)
        V1 = A1 * 0.2
        V2 = A2 * 1.0
        m1 = V1 * 1e3
        m2 = V2 * 1e3
        m = m1 + m2
        f = 0.2
        self.assertAlmostEqual(self.outputs["stiffener_mass"], m * 4)
        self.assertAlmostEqual(self.outputs["stiffener_z_cg"], s_stiff.mean() * 100)
        self.assertGreater(self.outputs["stiffener_cost"], 1e3)

        # Test moment
        I_web = member.I_cyl(Rwi, Rwo, 0.2, m1)
        I_fl = member.I_cyl(Rfi, Rwi, 1.0, m2)
        I_sec = (I_web + I_fl).flatten()

        I = np.zeros(6)
        I[0] = np.sum(I_sec[0] + m * z_stiff**2.0)
        I[1] = I[0]
        I[2] = 4 * I_sec[2]
        npt.assert_almost_equal(self.outputs["stiffener_I_base"], I)

        s_full = self.inputs["s_full"]
        key = list(self.mem.sections.keys())
        stiffs = np.array([[0.095, 0.105], [0.295, 0.305], [0.495, 0.505], [0.695, 0.705]])
        expect = np.unique(np.r_[s_full, 0.9, stiffs.flatten()])
        npt.assert_almost_equal(key, expect)
        for k in key:
            instiff = np.any(np.logical_and(k >= stiffs[:, 0], k < stiffs[:, 1]))
            if instiff:
                a = f * A1 + A2 + np.pi * 0.25 * (10.0**2 - 9.9**2)
                self.assertAlmostEqual(self.mem.sections[k].A, a)
                self.assertGreater(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertGreater(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertGreater(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                self.assertAlmostEqual(self.mem.sections[k].t, 5 - np.sqrt(25 - a / np.pi))
                self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
            elif k == 1.0:
                self.assertEqual(self.mem.sections[k], None)
                continue
            else:
                if k < 0.9:
                    self.assertAlmostEqual(self.mem.sections[k].A, np.pi * 0.25 * (10.0**2 - 9.9**2))
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].J0, 2 * np.pi * (10.0**4 - 9.9**4) / 64)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.05)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 1.1 * 1e3)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e6)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e5)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e5)
                    self.assertAlmostEqual(self.mem.sections[k].D, 10.0)
                else:
                    self.assertAlmostEqual(self.mem.sections[k].A, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Ixx, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].Iyy, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].J0, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].t, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].rho, 0.01)
                    self.assertAlmostEqual(self.mem.sections[k].E, 1e8)
                    self.assertAlmostEqual(self.mem.sections[k].G, 1e7)
                    self.assertAlmostEqual(self.mem.sections[k].sigy, 2e7)
                    self.assertAlmostEqual(self.mem.sections[k].D, 0.01)

    def testBallast(self):
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_circular_ballast_sections(self.inputs, self.outputs)

        area = 0.25 * np.pi * 9.9**2
        h = 10 * np.pi / area
        cg_perm = (2 * 0.5 * h + 4 * (8 + 0.5 * h)) / 6
        m_perm = np.pi * 6e4

        I_perm = np.zeros(6)
        I_perm[2] = 0.5 * m_perm * 0.25 * 9.9**2
        I_perm[0] = (
            m_perm * (3 * 0.25 * 9.9**2 + h**2) / 12.0
            + (1 / 3) * m_perm * (0.5 * h) ** 2
            + (2 / 3) * m_perm * (8 + 0.5 * h) ** 2
        )
        I_perm[1] = I_perm[0]

        self.assertAlmostEqual(self.outputs["ballast_mass"], m_perm)
        self.assertAlmostEqual(self.outputs["ballast_cost"], np.pi * 20e4)
        self.assertAlmostEqual(self.outputs["ballast_z_cg"], cg_perm)
        npt.assert_almost_equal(self.outputs["ballast_height"], np.r_[h, h, 0.0] / 100)
        npt.assert_almost_equal(self.outputs["ballast_I_base"], I_perm)
        self.assertAlmostEqual(self.outputs["variable_ballast_capacity"], area * 32)
        npt.assert_almost_equal(self.outputs["variable_ballast_Vpts"], area * 32 / 9.0 * np.arange(10))
        npt.assert_almost_equal(self.outputs["variable_ballast_spts"], np.linspace(0.16, 0.48, 10))

    def testBallastWithGhost(self):
        self.inputs["s_ghost1"] = 0.1
        self.inputs["s_ghost2"] = 1.0
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_circular_ballast_sections(self.inputs, self.outputs)

        area = 0.25 * np.pi * 9.9**2
        h = 10 * np.pi / area
        cg_perm = (2 * (10 + 0.5 * h) + 4 * (18 + 0.5 * h)) / 6
        m_perm = np.pi * 6e4

        I_perm = np.zeros(6)
        I_perm[2] = 0.5 * m_perm * 0.25 * 9.9**2
        I_perm[0] = (
            m_perm * (3 * 0.25 * 9.9**2 + h**2) / 12.0
            + (1 / 3) * m_perm * (10 + 0.5 * h) ** 2
            + (2 / 3) * m_perm * (18 + 0.5 * h) ** 2
        )
        I_perm[1] = I_perm[0]

        self.assertAlmostEqual(self.outputs["ballast_mass"], m_perm)
        self.assertAlmostEqual(self.outputs["ballast_cost"], np.pi * 20e4)
        self.assertAlmostEqual(self.outputs["ballast_z_cg"], cg_perm)
        npt.assert_almost_equal(self.outputs["ballast_I_base"], I_perm, 6)
        self.assertAlmostEqual(self.outputs["variable_ballast_capacity"], area * 32)
        npt.assert_almost_equal(self.outputs["variable_ballast_Vpts"], area * 32 / 9.0 * np.arange(10))
        npt.assert_almost_equal(self.outputs["variable_ballast_spts"], np.linspace(0.26, 0.58, 10))

    def testMassProp(self):
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_bulkhead_sections(self.inputs, self.outputs)
        self.mem.add_ring_stiffener_sections(self.inputs, self.outputs)
        self.mem.add_circular_ballast_sections(self.inputs, self.outputs)
        self.mem.compute_mass_properties(self.inputs, self.outputs)

        m_shell = np.pi * 0.25 * (10.0**2 - 9.9**2) * 1e3 * 1.1 * 100.0
        R_i = 0.5 * 10 - 0.05
        cg_shell = 50

        nbulk = len(self.inputs["bulkhead_grid"])
        m_bulk = 1.1 * 1e3 * np.pi * R_i**2 * 1.0
        cg_bulk = 100 * self.inputs["bulkhead_grid"].mean()

        Rwo = 0.5 * (10 - 2 * 0.05)
        Rwi = Rwo - 0.5
        Rfi = Rwi - 0.3
        A1 = np.pi * (Rwo**2 - Rwi**2)
        A2 = np.pi * (Rwi**2 - Rfi**2)
        V1 = A1 * 0.2
        V2 = A2 * 1.0
        m1 = V1 * 1e3
        m2 = V2 * 1e3
        m_stiff = m1 + m2
        cg_stiff = 50.0

        area = 0.25 * np.pi * 9.9**2
        h = 10 * np.pi / area
        cg_perm = (2 * 0.5 * h + 4 * (8 + 0.5 * h)) / 6
        m_perm = np.pi * 6e4

        m_tot = m_shell + nbulk * m_bulk + 5 * m_stiff + m_perm
        self.assertAlmostEqual(self.outputs["total_mass"], m_tot)
        self.assertAlmostEqual(self.outputs["structural_mass"], m_tot - m_perm)
        self.assertAlmostEqual(
            self.outputs["z_cg"], (50 * (m_shell + 5 * m_stiff) + nbulk * m_bulk * cg_bulk + m_perm * cg_perm) / m_tot
        )
        self.assertEqual(
            self.outputs["total_cost"],
            self.outputs["shell_cost"]
            + self.outputs["ballast_cost"]
            + self.outputs["bulkhead_cost"]
            + self.outputs["stiffener_cost"],
        )
        self.assertEqual(
            self.outputs["structural_cost"],
            self.outputs["shell_cost"] + self.outputs["bulkhead_cost"] + self.outputs["stiffener_cost"],
        )

    def testNodalFinish(self):
        self.outputs["z_cg"] = 40.0
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.nodal_discretization(self.inputs, self.outputs)

        s_full = self.inputs["s_full"]
        s_all = self.outputs["s_all"]
        nout = np.where(s_all == NULL)[0][0]
        self.assertEqual(nout, len(s_full) + 3)
        npt.assert_almost_equal(s_all[nout:], NULL)
        npt.assert_almost_equal(s_all[:nout], np.sort(np.r_[s_full, 0.44, 0.55, 0.66]))

        npt.assert_almost_equal(self.outputs["center_of_mass"], np.array([22, 10, -12]))
        npt.assert_almost_equal(self.outputs["nodes_xyz_all"][nout:, :], NULL)
        npt.assert_almost_equal(self.outputs["nodes_xyz_all"][:nout, 0], 20 + s_all[:nout] * 5)
        npt.assert_almost_equal(self.outputs["nodes_xyz_all"][:nout, 1], 10)
        npt.assert_almost_equal(self.outputs["nodes_xyz_all"][:nout, 2], -30 + s_all[:nout] * 45)

        nelem = nout - 1
        for var in ["D", "t", "A", "Ixx", "Iyy", "J0", "rho", "G", "E", "sigma_y"]:
            npt.assert_almost_equal(self.outputs["section_" + var][nelem:], NULL)
        npt.assert_almost_equal(self.outputs["section_D"][:nelem], 10.0)
        npt.assert_almost_equal(self.outputs["section_t"][:nelem], 0.05)
        npt.assert_almost_equal(self.outputs["section_Ixx"][:nelem], np.pi * (10.0**4 - 9.9**4) / 64)
        npt.assert_almost_equal(self.outputs["section_Iyy"][:nelem], np.pi * (10.0**4 - 9.9**4) / 64)
        npt.assert_almost_equal(self.outputs["section_J0"][:nelem], 2 * np.pi * (10.0**4 - 9.9**4) / 64)
        npt.assert_almost_equal(self.outputs["section_rho"][:nelem], 1.1 * 1e3)
        npt.assert_almost_equal(self.outputs["section_E"][:nelem], 1e6)
        npt.assert_almost_equal(self.outputs["section_G"][:nelem], 1e5)
        npt.assert_almost_equal(self.outputs["section_sigma_y"][:nelem], 2e5)
        # npt.assert_almost_equal(self.outputs["section_sigma_ult"][:nelem], 2e5)

    def testCompute(self):
        self.mem.compute(self.inputs, self.outputs)
        # 2 points added for bulkheads and stiffeners
        # Bulkheads at 0,1 only get 1 new point
        nbulk = len(self.inputs["bulkhead_grid"])
        s_all = self.outputs["s_all"]
        nout = np.where(s_all == NULL)[0][0]
        self.assertEqual(nout, NPTS + 3 + 2 * nbulk - 2 + 2 * 5)

    def testUserMass(self):
        self.inputs["total_mass_user"] = 123456.0
        self.mem.compute(self.inputs, self.outputs)
        self.assertEqual(self.outputs["total_mass"], 123456.0)

    def testDeconflict(self):
        self.inputs["bulkhead_grid"] = np.array([0.0, 0.1, 1.0])
        self.mem.add_main_sections(self.inputs, self.outputs)
        self.mem.add_ring_stiffener_sections(self.inputs, self.outputs)

        s_full = self.inputs["s_full"]
        key = list(self.mem.sections.keys())
        stiffs = np.array([[0.075, 0.085], [0.295, 0.305], [0.495, 0.505], [0.695, 0.705], [0.895, 0.905]])
        expect = np.unique(np.r_[s_full, stiffs.flatten()])
        npt.assert_almost_equal(key, expect)


class TestHydro(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        # For Geometry call
        n_height = 4
        npts = member.get_nfull(n_height)
        self.inputs["s_full"] = np.linspace(0, 1.0, npts)
        self.inputs["z_full"] = np.linspace(0, 50.0, npts)
        self.inputs["outer_diameter_full"] = 10.0 * np.ones(npts)
        self.inputs["s_all"] = np.linspace(0, 1.0, 2 * npts)
        self.inputs["nodes_xyz"] = np.c_[
            1 * np.ones(2 * npts), 2 * np.ones(2 * npts), np.linspace(0, 50.0, 2 * npts) - 75
        ]
        self.inputs["rho_water"] = 1e3
        self.inputs["s_ghost1"] = 0.0
        self.inputs["s_ghost2"] = 1.0
        self.inputs["joint1"] = self.inputs["nodes_xyz"][0, :]
        self.inputs["joint2"] = self.inputs["nodes_xyz"][-1, :]

        self.hydro = member.MemberHydro(n_full=npts)

    def testVerticalSubmerged(self):
        npts = self.inputs["s_full"].size
        self.hydro.compute(self.inputs, self.outputs)

        rho_w = self.inputs["rho_water"]
        V_expect = np.pi * 25.0 * 50.0
        cb_expect = np.array([1.0, 2.0, -50])
        Ixx = 0  # 0.25 * np.pi * 1e4
        Axx = 0  # np.pi * 1e2
        self.assertAlmostEqual(self.outputs["displacement"], V_expect)
        self.assertAlmostEqual(self.outputs["buoyancy_force"], V_expect * rho_w * g)
        npt.assert_almost_equal(self.outputs["center_of_buoyancy"], cb_expect)
        self.assertEqual(self.outputs["idx_cb"], npts - 1)  # Halfway node point
        self.assertAlmostEqual(self.outputs["Iwaterx"], Ixx)
        self.assertAlmostEqual(self.outputs["Awater"], Axx)
        npt.assert_equal(self.outputs["waterline_centroid"], [0.0, 0.0])
        npt.assert_almost_equal(self.outputs["z_dim"], np.linspace(0, 50.0, npts) - 75)
        npt.assert_almost_equal(self.outputs["d_eff"], self.inputs["outer_diameter_full"])

        m_a = np.zeros(6)
        m_a[:2] = V_expect * rho_w
        m_a[2] = 0.5 * (8.0 / 3.0) * rho_w * 125
        m_a[3:5] = np.pi * rho_w * 25.0 * ((-25 - cb_expect[-1]) ** 3.0 - (-75 - cb_expect[-1]) ** 3.0) / 3.0
        npt.assert_almost_equal(self.outputs["added_mass"], m_a, decimal=-5)

        self.inputs["s_ghost1"] = 0.25
        self.inputs["s_ghost2"] = 0.75
        self.hydro.compute(self.inputs, self.outputs)
        self.assertAlmostEqual(self.outputs["displacement"], 0.5 * V_expect)

    def testVerticalWaterplane(self):
        npts = self.inputs["s_full"].size
        self.inputs["nodes_xyz"] = np.c_[1 * np.ones(npts), 2 * np.ones(npts), np.linspace(0, 50.0, npts) - 25]
        self.inputs["joint1"] = self.inputs["nodes_xyz"][0, :]
        self.inputs["joint2"] = self.inputs["nodes_xyz"][-1, :]
        self.hydro.compute(self.inputs, self.outputs)

        rho_w = self.inputs["rho_water"]
        V_expect = np.pi * 25.0 * 25.0
        cb_expect = np.array([1.0, 2.0, -12.5])
        Ixx = 0.25 * np.pi * 625
        Axx = np.pi * 25
        self.assertAlmostEqual(self.outputs["displacement"], V_expect)
        self.assertAlmostEqual(self.outputs["buoyancy_force"], V_expect * rho_w * g)
        npt.assert_almost_equal(self.outputs["center_of_buoyancy"], cb_expect)
        self.assertEqual(self.outputs["idx_cb"], int(0.5 * npts - 1))
        self.assertAlmostEqual(self.outputs["Iwaterx"], Ixx)
        self.assertAlmostEqual(self.outputs["Awater"], Axx)
        npt.assert_equal(self.outputs["waterline_centroid"], [1.0, 2.0])
        npt.assert_almost_equal(self.outputs["z_dim"], np.linspace(0, 50.0, npts) - 25)
        npt.assert_almost_equal(self.outputs["d_eff"], self.inputs["outer_diameter_full"])

        m_a = np.zeros(6)
        m_a[:2] = V_expect * rho_w
        m_a[2] = 0.5 * (8.0 / 3.0) * rho_w * 125
        m_a[3:5] = np.pi * rho_w * 25.0 * ((0 - cb_expect[-1]) ** 3.0 - (-25 - cb_expect[-1]) ** 3.0) / 3.0
        npt.assert_almost_equal(self.outputs["added_mass"], m_a, decimal=-5)

    def test45deg(self):
        npts = self.inputs["s_full"].size
        xy = np.linspace(0, 50.0, npts) - 25
        self.inputs["nodes_xyz"] = np.c_[xy, np.zeros(npts), xy]
        self.inputs["joint1"] = self.inputs["nodes_xyz"][0, :]
        self.inputs["joint2"] = self.inputs["nodes_xyz"][-1, :]
        self.hydro.compute(self.inputs, self.outputs)

        rho_w = self.inputs["rho_water"]
        V_expect = np.pi * 25.0 * 25.0
        cb_expect = np.array([-12.5, 0.0, -12.5])
        Ixx = 0.25 * np.pi * 625
        Axx = np.pi * 25
        self.assertAlmostEqual(self.outputs["displacement"], V_expect)
        self.assertAlmostEqual(self.outputs["buoyancy_force"], V_expect * rho_w * g)
        npt.assert_almost_equal(self.outputs["center_of_buoyancy"], cb_expect)
        self.assertEqual(self.outputs["idx_cb"], int(0.5 * npts - 1))
        self.assertAlmostEqual(self.outputs["Iwaterx"], Ixx)
        self.assertAlmostEqual(self.outputs["Awater"], Axx)
        npt.assert_almost_equal(self.outputs["waterline_centroid"], [0.0, 0.0])
        npt.assert_almost_equal(self.outputs["z_dim"], np.linspace(0, 50.0, npts) - 25)
        npt.assert_almost_equal(self.outputs["d_eff"], self.inputs["outer_diameter_full"] / np.cos(0.25 * np.pi))

        m_a = np.zeros(6)
        m_a[:2] = V_expect * rho_w
        m_a[2] = 0.5 * (8.0 / 3.0) * rho_w * 125
        m_a[3:5] = np.pi * rho_w * 25.0 * ((0 - cb_expect[-1]) ** 3.0 - (-25 - cb_expect[-1]) ** 3.0) / 3.0
        for k in range(6):
            self.assertAlmostEqual(self.outputs["added_mass"][k], m_a[k], -5)


class TestGlobal2Member(unittest.TestCase):
    def testMemax(self):
        n_height = 4
        npts = member.get_nfull(n_height)
        myobj = member.Global2MemberLoads(n_full=npts, memmax=True)

        inputs = {}
        outputs = {}
        inputs["s_full"] = np.linspace(0, 1.0, npts)
        inputs["s_all"] = NULL * np.ones(member.MEMMAX)
        inputs["s_all"][: 2 * npts] = np.linspace(0, 1.0, 2 * npts)
        inputs["joint1"] = np.zeros(3)
        inputs["joint2"] = np.r_[np.zeros(2), 1e2]

        Px = NULL * np.ones(member.MEMMAX)
        Py = NULL * np.ones(member.MEMMAX)
        Pz = NULL * np.ones(member.MEMMAX)
        qdyn = NULL * np.ones(member.MEMMAX)
        inputs["Px_global"] = np.zeros(npts)
        inputs["Py_global"] = np.zeros(npts)
        inputs["Pz_global"] = np.ones(npts)
        inputs["qdyn_global"] = 2 * np.ones(npts)
        Px[: (2 * npts)] = 1.0
        Py[: (2 * npts)] = 0.0
        Pz[: (2 * npts)] = 0.0
        qdyn[: (2 * npts)] = 2.0

        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px"], Px)
        npt.assert_almost_equal(outputs["Py"], Py)
        npt.assert_almost_equal(outputs["Pz"], Pz)
        npt.assert_almost_equal(outputs["qdyn"], qdyn)

        inputs["Px_global"] = np.ones(npts)
        inputs["Py_global"] = np.zeros(npts)
        inputs["Pz_global"] = np.zeros(npts)
        Px[: (2 * npts)] = 0.0
        Py[: (2 * npts)] = 0.0
        Pz[: (2 * npts)] = -1.0
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px"], Px)
        npt.assert_almost_equal(outputs["Py"], Py)
        npt.assert_almost_equal(outputs["Pz"], Pz)
        npt.assert_almost_equal(outputs["qdyn"], qdyn)

    def testFull(self):
        n_height = 4
        npts = member.get_nfull(n_height)
        myobj = member.Global2MemberLoads(n_full=npts, memmax=False)

        inputs = {}
        outputs = {}
        inputs["s_full"] = np.linspace(0, 1.0, npts)
        inputs["s_all"] = np.linspace(0, 1.0, 2 * npts)
        inputs["joint1"] = np.zeros(3)
        inputs["joint2"] = np.r_[np.zeros(2), 1e2]

        inputs["Px_global"] = np.zeros(npts)
        inputs["Py_global"] = np.zeros(npts)
        inputs["Pz_global"] = np.ones(npts)
        inputs["qdyn_global"] = 2 * np.ones(npts)
        Px = np.ones(npts)
        Py = np.zeros(npts)
        Pz = np.zeros(npts)
        qdyn = 2 * np.ones(npts)

        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px"], Px)
        npt.assert_almost_equal(outputs["Py"], Py)
        npt.assert_almost_equal(outputs["Pz"], Pz)
        npt.assert_almost_equal(outputs["qdyn"], qdyn)

        inputs["Px_global"] = np.ones(npts)
        inputs["Py_global"] = np.zeros(npts)
        inputs["Pz_global"] = np.zeros(npts)
        Px = np.zeros(npts)
        Py = np.zeros(npts)
        Pz = -np.ones(npts)
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px"], Px)
        npt.assert_almost_equal(outputs["Py"], Py)
        npt.assert_almost_equal(outputs["Pz"], Pz)
        npt.assert_almost_equal(outputs["qdyn"], qdyn)


class TestPartials(unittest.TestCase):
    """Partials of all components against complex steps of compute, which also finds pairs that are not declared."""

    def check(self, comp, tol=1e-7, **inputs):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", comp, promotes=["*"])
        prob.setup(force_alloc_complex=True)
        for k, v in inputs.items():
            prob.set_val(k, v)
        prob.run_model()
        assert_check_partials(prob.check_partials(out_stream=None, method="cs"), atol=tol, rtol=tol)
        return prob

    def testYAML(self):
        rng = np.random.default_rng(1)
        n, n_mat = 6, 3
        opt = dict(n_height=[n], n_layers=[2], n_ballasts=[3])
        inputs = {k + "_mat": rng.uniform(1.0, 2.0, (n_mat, 3)) for k in ("E", "G", "sigma_ult")}
        inputs.update({k + "_mat": rng.uniform(1.0, 2.0, n_mat) for k in ("sigma_y", "wohler_exp", "wohler_A", "rho", "unit_cost")})
        inputs.update(
            s_in=[0.0, 0.15, 0.4, 0.6, 0.9, 1.0], joint1=[1.0, 2.0, -30.0], joint2=[4.0, -3.0, 20.0], rho_water=1025.0, outfitting_factor_in=1.1,
            layer_thickness=rng.uniform(0.02, 0.05, (2, n)), layer_materials=["steel", "glass"], material_names=["glass", "sand", "steel"],
            ballast_materials=["sand", "seawater", ""],
        )  # fmt: skip
        circular, rectangular = dict(outer_diameter_in=np.linspace(8.0, 5.0, n)), dict(
            side_length_a_in=np.linspace(8.0, 5.0, n), side_length_b_in=np.linspace(6.0, 7.1, n)
        )  # no square section, where the formula of the shear area changes
        for shape, sides in (("circular", circular), ("rectangular", rectangular)):
            for more in ({}, dict(s_const1=0.2, s_const2=0.8), dict(E_user=3.0), dict(wohler_A_mat=[0.0, 1.2, 1.7])):
                comp = member.DiscretizationYAML(options=opt, idx=0, n_mat=n_mat, shape=shape)
                self.check(comp, **{**inputs, **sides, **more})
            comp = member.DiscretizationYAML(options=opt, idx=0, n_mat=n_mat, shape=shape)
            prob = self.check(comp, **{**inputs, **sides})  # without fatigue data
            prob.set_val("wohler_A_mat", np.zeros(n_mat))
            prob.run_model()
            npt.assert_array_equal(prob["wohler_A"], 0.0)
            self.assertTrue(all(np.all(np.isfinite(v)) for v in prob.compute_totals(["wohler_A"], ["wohler_A_mat", "layer_thickness"]).values()))

        # Two nodes, and a horizontal member of isotropic material
        opt = dict(n_height=[2], n_layers=[2], n_ballasts=[0])
        inputs.update(s_in=[0.0, 1.0], layer_thickness=0.03 * np.ones((2, 2)), joint2=[4.0, -3.0, -30.0], sigma_ult_mat=np.ones((n_mat, 3)))
        inputs.pop("ballast_materials")
        self.check(member.DiscretizationYAML(options=opt, idx=0, n_mat=n_mat, shape="circular"), outer_diameter_in=[5.0, 6.0], **inputs)

    def testDiscretization(self):
        rng = np.random.default_rng(2)
        n = 4
        inputs = {k: rng.uniform(1.0, 2.0, n - 1) for k in ("wall_thickness", "E", "G", "sigma_y", "rho", "unit_cost", "outfitting_factor")}
        inputs.update(s=[0.0, 0.2, 0.7, 1.0], height=50.0, joint1=[1.0, 2.0, -30.0], joint2=[4.0, -3.0, 20.0])
        for shapes in (["outer_diameter", "ca_usr_grid"], ["side_length_a", "side_length_b", "cd_usr_grid"]):
            for n_refine in (1, 3):
                values = {k: rng.uniform(4.0, 6.0, n) for k in shapes}
                self.check(member.MemberDiscretization(n_height=n, n_refine=n_refine, member_shape_variables=shapes), **inputs, **values)

    def testShell(self):
        rng = np.random.default_rng(3)
        n = 6
        inputs = {k + "_full": rng.uniform(1.0, 2.0, n - 1) for k in ("E", "G", "sigma_y", "outfitting", "unit_cost")}
        s = np.array([0.0, 0.2, 0.35, 0.6, 0.8, 1.0])
        inputs.update(s_full=s, z_full=60.0 * s - 5.0, t_full=rng.uniform(0.03, 0.06, n - 1), rho_full=rng.uniform(7e3, 8e3, n - 1))
        inputs.update(outer_diameter_full=[8.0, 8.0, 7.0, 7.5, 6.0, 5.0], labor_cost_rate=1.5, painting_cost_rate=20.0)
        for ghosts in ({}, dict(s_ghost1=0.25, s_ghost2=0.7)):
            for mass in (0.0, 5e5):
                self.check(member.ShellMassCost(n_full=n), shell_mass_user=mass, **inputs, **ghosts)

    def testComplex(self):
        """Complex steps against finite differences, with bulkheads and ballast that end at nodes of the shell."""
        n = 5
        opt = dict(n_height=[n], n_layers=[1], n_bulkheads=[3], n_ballasts=[2], n_axial_joints=[2])
        s = np.linspace(0.0, 1.0, n)
        rng = np.random.default_rng(6)
        inputs = dict(
            joint1=[20.0, 10.0, -30.0], joint2=[25.0, 10.0, 15.0], height=50.0, s_full=s, z_full=50.0 * s, t_full=[0.05, 0.045, 0.04, 0.035],
            E_full=2e11 * rng.uniform(0.9, 1.1, 4), G_full=8e10 * rng.uniform(0.9, 1.1, 4), sigma_y_full=3e8 * rng.uniform(0.9, 1.1, 4),
            rho_full=7800.0 * rng.uniform(0.9, 1.1, 4), unit_cost_full=[1.0, 1.1, 1.2, 1.3], outfitting_full=[1.05, 1.06, 1.07, 1.08],
            labor_cost_rate=1.5, painting_cost_rate=20.0, grid_axial_joints=[0.44, 0.7], bulkhead_grid=[0.25, 0.5, 0.9],
            bulkhead_thickness=[0.05, 0.06, 0.04], ballast_grid=[[0.0, 0.25], [0.25, 0.5]], ballast_density=[2600.0, 1025.0],
            ballast_volume=[100.0, 0.0], ballast_unit_cost=[0.1, 0.0],
        )  # fmt: skip
        ring = dict(web_height=0.5, web_thickness=0.02, flange_width=0.4, flange_thickness=0.03, spacing=0.13)  # no ring at a bulkhead
        circular = {"ring_stiffener_" + k: v for k, v in ring.items()}
        circular.update(outer_diameter_full=np.linspace(10.0, 8.0, n))
        rectangular = dict(side_length_a_full=np.linspace(10.0, 8.0, n), side_length_b_full=np.linspace(6.0, 7.0, n))
        for shape, sides in (("circular", circular), ("rectangular", rectangular)):
            for ghosts in ({}, dict(s_ghost1=0.05, s_ghost2=0.95)):
                comp = member.MemberComplex(options={**opt, "outer_shape": [shape]}, idx=0)
                prob = self.check(comp, **inputs, **sides, **ghosts)
                nodes = np.sum(prob["s_all"] != NULL)
                before = {k: prob[k].copy() for k in comp._var_rel_names["output"]}
                prob.model.run_linearize()
                for wrt in comp._var_rel_names["input"]:
                    if wrt in ("s_full", "bulkhead_grid", "ballast_grid", "s_ghost1", "s_ghost2", "total_mass_user"):
                        continue  # kinks, and jumps where nodes would change places
                    x = prob[wrt].copy()
                    change = 1e-6 * x * rng.uniform(0.5, 1.0, x.shape)
                    after = []
                    for sign in (1.0, -1.0):
                        prob[wrt] = x + sign * change
                        prob.run_model()
                        after.append({k: prob[k].copy() for k in before})
                    prob[wrt] = x
                    self.assertEqual(np.sum(after[0]["s_all"] != NULL), nodes)
                    comp._dresiduals.set_val(0.0)
                    comp._dinputs.set_val(0.0)
                    comp._dinputs[wrt] = change
                    prob.run_model()
                    prob.model.run_linearize()
                    comp.run_apply_linear("fwd")
                    for of, v in before.items():
                        difference = 0.5 * (after[0][of] - after[1][of])
                        size = np.max(np.abs(v[v != NULL]), initial=1e-3)
                        npt.assert_allclose(comp._dresiduals[of], difference, atol=1e-9 * size, err_msg=f"{of} {wrt}")

    def testHydro(self):
        n = 5
        s = np.array([0.0, 0.3, 0.5, 0.8, 1.0])
        joint1 = np.array([10.0, 5.0, -30.0])
        for top in (15.0, -10.0):  # through the water surface and below
            for ghosts in ({}, dict(s_ghost1=0.1, s_ghost2=0.9)):
                joint2 = np.array([14.0, 3.0, top])
                xyz = joint1 + np.outer(s, joint2 - joint1)
                inputs = dict(joint1=joint1, joint2=joint2, nodes_xyz=xyz, s_full=s, z_full=40.0 * s, rho_water=1025.0, **ghosts)
                self.check(member.MemberHydro(n_full=n), outer_diameter_full=np.linspace(8.0, 6.0, n), **inputs)
                sides = dict(side_length_a_full=np.linspace(8.0, 6.0, n), side_length_b_full=np.linspace(5.0, 7.0, n))
                self.check(member.RectangularMemberHydro(n_full=n), **sides, **inputs)
        xyz = xyz + np.array([0.0, 0.0, 50.0])
        inputs.update(joint1=xyz[0], joint2=xyz[-1], nodes_xyz=xyz)
        self.check(member.MemberHydro(n_full=n), outer_diameter_full=np.linspace(8.0, 6.0, n), **inputs)  # above the water

    def testLoads(self):
        rng = np.random.default_rng(4)
        n = 4
        s_all = NULL * np.ones(member.MEMMAX)
        s_all[:7] = [0.0, 0.1, 0.3, 0.45, 0.6, 0.9, 1.0]
        loads = {k + "_global": rng.uniform(-1e3, 1e3, n) for k in ("Px", "Py", "Pz", "qdyn")}
        for joint2 in ([4.0, -3.0, 20.0], [9.0, 2.0, -30.0], [-9.0, 2.1, -30.0]):  # any direction, along x, and close to -x
            inputs = dict(joint1=[1.0, 2.0, -30.0], joint2=joint2, s_full=[0.0, 0.3, 0.7, 1.0], **loads)
            self.check(member.Global2MemberLoads(n_full=n, memmax=True), s_all=s_all, **inputs)
            self.check(member.Global2MemberLoads(n_full=n), **inputs)
        for n_dlc in (1, 2):
            self.check(member.LoadMux(n_full=n, n_dlc=n_dlc))

    def testPostFrame(self):
        rng = np.random.default_rng(5)
        n, n_dlc = 7, 2
        d, t = np.linspace(8.0, 5.0, n), np.linspace(0.05, 0.03, n - 1)
        tube = Tube(0.5 * (d[:-1] + d[1:]), t)
        inputs = dict(outer_diameter_full=d, t_full=t, z_full=np.linspace(0.0, 90.0, n) + rng.uniform(-3.0, 3.0, n), bending_height=90.0)
        inputs.update({"section_" + k: getattr(tube, k) for k in ("Asx", "Asy", "Ixx", "Iyy", "J0")}, section_A=tube.Area)
        inputs.update(E_full=2e11 * np.ones(n - 1), G_full=7.9e10 * np.ones(n - 1), sigma_y_full=np.linspace(3.5e8, 3.4e8, n - 1))
        for k, size in dict(Fz=-1e7, Vx=1e6, Vy=2e5, Mxx=1e7, Myy=8e7, Mzz=5e6).items():
            inputs["cylinder_" + k] = size * rng.uniform(0.5, 1.5, (n - 1, n_dlc))
        inputs["qdyn"] = rng.uniform(500.0, 1500.0, (n, n_dlc))
        for method in ("eurocode", "dnvgl"):
            opt = dict(buckling_method=method, buckling_length=30.0, gamma_f=1.35, gamma_m=1.3, gamma_n=1.0, gamma_b=1.1)
            for scale in (1.0, 30.0):  # the second one has no buckling strength left in the DNV method
                values = {k: v * scale if k.startswith("cylinder_M") else v for k, v in inputs.items()}
                self.check(member.CylinderPostFrame(modeling_options=opt, n_dlc=n_dlc, n_full=n), tol=1e-6, **values)


class TestGroup(unittest.TestCase):
    def testStandard(self):
        opt = {}
        opt["n_height"] = [5]
        opt["n_layers"] = [1]
        opt["n_bulkheads"] = nbulk = [0]
        opt["n_ballasts"] = [0]
        opt["n_axial_joints"] = [0]

        prob = om.Problem(reports=False)

        prob.model = member.MemberStandard(column_options=opt, idx=0, n_mat=2)

        prob.setup()
        prob["s_in"] = np.linspace(0, 1, 5)
        prob["layer_thickness"] = 0.05 * np.ones((1, 5))
        prob["height"] = 1e2
        prob["outer_diameter_in"] = 10 * np.ones(5)
        prob["layer_materials"] = ["steel"]
        prob["ballast_materials"] = ["slurry", "seawater"]
        prob["E_mat"] = 1e9 * np.ones((2, 3))
        prob["G_mat"] = 1e8 * np.ones((2, 3))
        prob["sigma_y_mat"] = np.array([1e7, 1e7])
        prob["sigma_ult_mat"] = 1e7 * np.ones((2, 3))
        prob["wohler_exp_mat"] = np.array([1e1, 1e1])
        prob["wohler_A_mat"] = np.array([1e1, 1e1])
        prob["rho_mat"] = np.array([1e4, 1e5])
        prob["rho_water"] = 1025.0
        prob["unit_cost_mat"] = np.array([1e1, 2e1])
        prob["outfitting_factor_in"] = 1.1
        prob["material_names"] = ["steel", "slurry"]
        prob["painting_cost_rate"] = 10.0
        prob["labor_cost_rate"] = 2.0

        prob["joint1"] = np.array([20.0, 10.0, -30.0])
        prob["joint2"] = np.array([25.0, 10.0, 15.0])
        prob["s_ghost1"] = 0.0
        prob["s_ghost2"] = 1.0

        prob.run_model()
        out_list = prob.model.list_outputs(prom_name=True, units=False, out_stream=None)
        for k in out_list:
            if np.all(k[1]["val"] == 0.0) or np.all(k[1]["val"] == NULL):
                name = k[1]["prom_name"]
                if (
                    name.find("Py") > 0
                    or name.find("Pz") > 0
                    or name.find("beta") > 0
                    or name.find("offst") > 0
                    or name.find("tw") >= 0
                    or name.find("ballast") >= 0
                ):
                    continue
                print(f"{name} is all zero!")
        self.assertTrue(True)

    def testDetailed(self):
        opt = {}
        opt["n_height"] = [5]
        opt["n_layers"] = [1]
        opt["n_bulkheads"] = nbulk = [4]
        opt["n_ballasts"] = [2]
        opt["n_axial_joints"] = [3]
        opt["outer_shape"] = ["circular"]

        prob = om.Problem(reports=False)

        prob.model = member.MemberDetailed(column_options=opt, idx=0, n_mat=2)

        prob.setup()
        prob["s_in"] = np.linspace(0, 1, 5)
        prob["layer_thickness"] = 0.05 * np.ones((1, 5))
        prob["height"] = 1e2
        prob["outer_diameter_in"] = 10 * np.ones(5)
        prob["layer_materials"] = ["steel"]
        prob["ballast_materials"] = ["slurry", "seawater"]
        prob["E_mat"] = 1e9 * np.ones((2, 3))
        prob["G_mat"] = 1e8 * np.ones((2, 3))
        prob["sigma_y_mat"] = np.array([1e7, 1e7])
        prob["sigma_ult_mat"] = 1e7 * np.ones((2, 3))
        prob["wohler_exp_mat"] = np.array([1e1, 1e1])
        prob["wohler_A_mat"] = np.array([1e1, 1e1])
        prob["rho_mat"] = np.array([1e4, 1e5])
        prob["rho_water"] = 1025.0
        prob["unit_cost_mat"] = np.array([1e1, 2e1])
        prob["outfitting_factor_in"] = 1.1
        prob["material_names"] = ["steel", "slurry"]
        prob["painting_cost_rate"] = 10.0
        prob["labor_cost_rate"] = 2.0

        prob["bulkhead_grid"] = np.array([0.0, 0.1, 0.2, 1.0])
        prob["bulkhead_thickness"] = 1.0 * np.ones(nbulk)

        prob["ring_stiffener_web_thickness"] = 0.2
        prob["ring_stiffener_flange_thickness"] = 0.3
        prob["ring_stiffener_web_height"] = 0.5
        prob["ring_stiffener_flange_width"] = 1.0
        prob["ring_stiffener_spacing"] = 0.2  # non-dimensional ring stiffener spacing

        prob["axial_stiffener_web_thickness"] = 0.2
        prob["axial_stiffener_flange_thickness"] = 0.3
        prob["axial_stiffener_web_height"] = 0.5
        prob["axial_stiffener_flange_width"] = 1.0
        prob["axial_stiffener_spacing"] = 0.25 * np.pi

        prob["ballast_grid"] = np.array([[0.0, 0.1], [0.1, 0.2]])
        prob["ballast_volume"] = np.pi * np.array([10.0, 0.0])

        prob["grid_axial_joints"] = np.array([0.44, 0.55, 0.66])
        prob["joint1"] = np.array([20.0, 10.0, -30.0])
        prob["joint2"] = np.array([25.0, 10.0, 15.0])
        prob["s_ghost1"] = 0.0
        prob["s_ghost2"] = 1.0

        prob.run_model()
        out_list = prob.model.list_outputs(prom_name=True, units=False, out_stream=None)
        for k in out_list:
            if np.all(k[1]["val"] == 0.0) or np.all(k[1]["val"] == NULL):
                name = k[1]["prom_name"]
                if (
                    name.find("Py") > 0
                    or name.find("Pz") > 0
                    or name.find("beta") > 0
                    or name.find("offst") > 0
                    or name.find("tw") >= 0
                ):
                    continue
                print(f"{name} is all zero!")
        self.assertTrue(True)


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestInputs),
        unittest.TestLoader().loadTestsFromTestCase(TestFullDiscretization),
        unittest.TestLoader().loadTestsFromTestCase(TestMemberComponent),
        unittest.TestLoader().loadTestsFromTestCase(TestHydro),
        unittest.TestLoader().loadTestsFromTestCase(TestGlobal2Member),
        unittest.TestLoader().loadTestsFromTestCase(TestGroup),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
