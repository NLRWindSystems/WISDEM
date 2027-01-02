import copy
import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

import wisdem.fixed_bottomse.monopile as mon
from wisdem.commonse import gravity as g

npts = 100
myones = np.ones((npts,))


def run_component(comp, inputs):
    p = om.Problem(reports=False)
    p.model.add_subsystem("comp", comp)
    p.setup(force_alloc_complex=True)
    for k, v in inputs.items():
        p.set_val("comp." + k, v)
    p.run_model()
    return p


def check_partials(comp, loose=()):
    """Compare compute_partials with the complex step of compute, for a random change of each input, at the current point.

    loose are outputs with larger rounding errors.
    """
    comp.run_linearize()
    rng = np.random.default_rng(0)
    x = {k: comp._inputs[k].copy() for k in comp._inputs}
    for k, v in x.items():
        dx = rng.uniform(-1, 1, v.shape) * np.maximum(np.abs(v), 1e-3)
        ref = comp.directional_derivative(x, {k: dx})
        comp._dinputs.set_val(0.0)
        comp._dresiduals.set_val(0.0)
        comp._dinputs[k] = dx
        comp.run_apply_linear("fwd")
        for of, r in ref.items():
            if r.size:
                tol = (3e-5 if of in loose else 1e-6) * np.max(np.abs(r)) + 1e-11 * np.max(np.abs(comp._outputs[of])) + 1e-20  # the second for rounding errors
                npt.assert_allclose(comp._dresiduals[of], r, atol=tol, rtol=0, err_msg=of + " " + k)


def check_reverse(comp):
    """The products with the transposed Jacobian have to fit those with the Jacobian: y (J x) = (y J) x for each input."""
    comp.run_linearize()
    rng = np.random.default_rng(0)
    y = {k: rng.uniform(-1, 1, comp._outputs[k].shape) / max(np.max(np.abs(comp._outputs[k])), 1e-3) for k in comp._outputs}
    x = {k: rng.uniform(-1, 1, comp._inputs[k].shape) for k in comp._inputs}
    comp._dinputs.set_val(0.0)
    for k, v in y.items():
        comp._dresiduals[k] = v
    comp.run_apply_linear("rev")
    reverse = {k: np.sum(comp._dinputs[k] * v) for k, v in x.items()}
    comp._doutputs.set_val(0.0)  # has the result of the reverse product, and would add to the forward one
    for k, v in x.items():
        comp._dinputs.set_val(0.0)
        comp._dresiduals.set_val(0.0)
        comp._dinputs[k] = v
        comp.run_apply_linear("fwd")
        terms = [np.sum(comp._dresiduals[of] * w) for of, w in y.items()]
        npt.assert_allclose(reverse[k], np.sum(terms), rtol=1e-7, atol=1e-9 * np.sum(np.abs(terms)), err_msg=k)


def frame_inputs(n_full, n_full_tow, nLC, n_refine, soil):
    """A monopile of 60 m, with 20 m below the sea floor, and a tower of 80 m if n_full_tow is not zero."""
    rng = np.random.default_rng(1)
    x = {"suctionpile_depth": 20.0}
    z = np.r_[np.linspace(-50.0, -30.0, n_refine + 1), np.linspace(-30.0, 10.0, n_full - n_refine)[1:]]
    parts = [("nodes_xyz", "section_", "", z)]
    if n_full_tow > 0:
        parts.append(("tower_xyz", "tower_", "tower_", np.linspace(10.0, 90.0, n_full_tow)))
    for xyz, section, load, z in parts:
        n = len(z)
        x[xyz] = np.c_[np.zeros((n, 2)), z]
        d, t = np.linspace(8.0, 7.0, n - 1), 0.07 * rng.uniform(0.9, 1.1, n - 1)
        inertia = np.pi / 8 * d**3 * t
        values = dict(A=np.pi * d * t, Asx=np.pi * d * t / 2, Asy=np.pi * d * t / 2, Ixx=inertia, Iyy=inertia, J0=2 * inertia)
        values.update(E=2e11, G=8e10, rho=7850.0)
        x.update({section + k: v for k, v in values.items()})
        for k, size in (("Px", -1e2), ("Py", 5e2), ("Pz", -5e3)):
            x[load + k] = size * rng.uniform(0.5, 1.0, (n, nLC))
        pre = "" if section == "section_" else "tower_"
        x.update({pre + k: rng.uniform(1.0, 2.0, n - i) for i, k in enumerate(("outer_diameter_full", "t_full"))})
        x[pre + "sigma_y_full"], x[pre + "qdyn"] = 3e8 * rng.uniform(1.0, 2.0, n - 1), rng.uniform(1.0, 2.0, (n, nLC))
        x[pre + "bending_height"] = 40.0
    top = "rna_" if n_full_tow > 0 else "turbine_"
    x.update({top + "mass": 5e5, top + "cg": [-4.0, 0.2, 3.0], top + "I": [2e8, 1.5e8, 1.2e8, 1e5, 1e6, 1e4]})
    x[top + "F"] = np.array([[1.5e6], [1e5], [-5e6]]) * rng.uniform(0.7, 1.0, (3, nLC))
    x[top + "M"] = np.array([[1e7], [2e7], [3e6]]) * rng.uniform(0.7, 1.0, (3, nLC))
    x.update(transition_piece_mass=1e5, transition_piece_I=[1e6, 1e6, 2e6, 0.0, 0.0, 0.0])
    x.update(gravity_foundation_mass=1e5, gravity_foundation_I=[1e6, 1e6, 2e6, 0.0, 0.0, 0.0])
    if soil:
        x.update(k_soil_lateral=np.linspace(4e8, 1e8, 2 * n_refine).reshape(n_refine, 2), k_soil_z=5e9, k_soil_phi=1e11)
    return x


class TestPartials(unittest.TestCase):
    def testMass(self):
        x = dict(monopile_height=60.0, tower_foundation_height=10.0, monopile_foundation_height=-50.0, tower_base_diameter=7.0)
        comp = mon.PreDiscretization()
        run_component(comp, {**x, "monopile_top_diameter": 8.0, "water_depth": 30.0})
        check_partials(comp)
        x = dict(cylinder_mass=1e6, cylinder_cost=1e6, cylinder_z_cg=-20.0, cylinder_I_base=1e9 * np.arange(1, 7))
        x.update(transition_piece_mass=1e5, transition_piece_cost=1e5, gravity_foundation_mass=2e5, tower_mass=5e5, tower_cost=1e6)
        comp = mon.MonopileMass(npts=5)
        run_component(comp, {**x, "z_full": np.linspace(-50, 10, 5), "outer_diameter_full": np.linspace(9, 7, 5)})
        check_partials(comp)

    def testFrame(self):
        """With all kinds of supports, with and without the tower, and with two load cases."""
        opt = dict(n_refine=3, n_full=7, nLC=2, frame3dd_opt=dict(shear=True, geom=True))
        for n_tow in (0, 7):
            for soil, gravity in ((True, False), (False, False), (False, True)):
                with self.subTest(n_tow=n_tow, soil=soil, gravity=gravity):
                    comp = mon.MonopileFrame(n_full_tow=n_tow, soil_springs=soil, gravity_foundation=gravity, **opt)
                    run_component(comp, frame_inputs(7, n_tow, 2, 3, soil))
                    check_partials(comp)
                    check_reverse(comp)

    def testTowerLoads(self):
        """The base of the structure carries the loads along the monopile and along the tower, each on its own nodes."""
        x = frame_inputs(7, 7, 1, 3, False)
        x["tower_Pz"] = -np.linspace(10.0, 90.0, 7)[:, np.newaxis] ** 2  # local z-axes point against the global x-axis
        comp = mon.MonopileFrame(n_full=7, n_full_tow=7, nLC=1, frame3dd_opt=dict(shear=True, geom=False), gravity_foundation=True)
        run_component(comp, x)
        integral = lambda load, xyz: np.sum(0.5 * (x[load][1:, 0] + x[load][:-1, 0]) * np.diff(x[xyz][:, 2]))
        total = x["rna_F"][0, 0] - integral("Pz", "nodes_xyz") - integral("tower_Pz", "tower_xyz")
        npt.assert_allclose(-comp.frame.static(0).reactions[0, 0], total, rtol=1e-9)

    def testPileSection(self):
        x = {**frame_inputs(7, 0, 1, 3, False), "suctionpile_depth": 35.0}
        with self.assertRaisesRegex(ValueError, "pile below the sea floor needs one section with 4 nodes"):
            run_component(mon.MonopileFrame(n_full=7, n_full_tow=0, nLC=1, frame3dd_opt=dict(shear=True, geom=True)), x)


class TestPreDiscretization(unittest.TestCase):
    def testAll(self):
        inputs = {}
        outputs = {}
        inputs["monopile_height"] = 60.0
        inputs["monopile_foundation_height"] = -50.0
        inputs["tower_foundation_height"] = 10.0
        inputs["tower_base_diameter"] = 10.0
        inputs["monopile_top_diameter"] = 10.0
        inputs["water_depth"] = 30.0

        mydis = mon.PreDiscretization()
        mydis.compute(inputs, outputs)
        self.assertEqual(outputs["transition_piece_height"], 10.0)
        self.assertEqual(outputs["z_start"], -50.0)
        npt.assert_array_equal(outputs["joint1"], np.array([0.0, 0.0, -50.0]))
        npt.assert_array_equal(outputs["joint2"], np.array([0.0, 0.0, 10.0]))
        self.assertEqual(outputs["suctionpile_depth"], 20.0)
        self.assertEqual(outputs["s_const1"], 20.0 / 60.0)
        self.assertEqual(outputs["bending_height"], 40.0)
        self.assertEqual(outputs["constr_diam_consistency"], 1.0)

    def testBadHeight(self):
        inputs = {}
        outputs = {}
        inputs["monopile_height"] = 70.0
        inputs["monopile_foundation_height"] = -50.0
        inputs["tower_foundation_height"] = 10.0
        inputs["tower_base_diameter"] = 5.0
        inputs["monopile_top_diameter"] = 10.0
        inputs["water_depth"] = 30.0

        mydis = mon.PreDiscretization()
        mydis.compute(inputs, outputs)
        self.assertEqual(outputs["transition_piece_height"], 10.0)
        self.assertEqual(outputs["z_start"], -60.0)
        npt.assert_array_equal(outputs["joint1"], np.array([0.0, 0.0, -60.0]))
        npt.assert_array_equal(outputs["joint2"], np.array([0.0, 0.0, 10.0]))
        self.assertEqual(outputs["suctionpile_depth"], 30.0)
        self.assertEqual(outputs["s_const1"], 30.0 / 70.0)
        self.assertEqual(outputs["bending_height"], 40.0)
        self.assertEqual(outputs["constr_diam_consistency"], 0.5)


class TestMass(unittest.TestCase):
    def testAll(self):
        inputs = {}
        outputs = {}
        inputs["cylinder_mass"] = 10.0
        inputs["cylinder_cost"] = 100.0
        inputs["cylinder_z_cg"] = 50.0
        inputs["cylinder_I_base"] = 20 * np.ones(6)
        inputs["transition_piece_mass"] = 2.0
        inputs["transition_piece_cost"] = 5.0
        inputs["gravity_foundation_mass"] = 3.0
        inputs["tower_mass"] = 30.0
        inputs["tower_cost"] = 300.0
        inputs["z_full"] = np.linspace(-30, 10, 5)
        inputs["outer_diameter_full"] = 10.0 * np.ones(5)

        mydis = mon.MonopileMass(npts=5)
        mydis.compute(inputs, outputs)
        self.assertEqual(outputs["monopile_mass"], 10.0 + 2 + 3)
        self.assertEqual(outputs["monopile_cost"], 100 + 5)
        self.assertEqual(outputs["monopile_z_cg"], (10 * 50 + 2 * 10 - 3 * 30) / 15.0)
        self.assertEqual(outputs["structural_mass"], 10.0 + 2 + 3 + 30)
        self.assertEqual(outputs["structural_cost"], 100.0 + 5 + 300)
        I_root = np.r_[0.5 * 25, 0.5 * 25, 25, np.zeros(3)]
        npt.assert_equal(outputs["transition_piece_I"], 2 * I_root)
        npt.assert_equal(outputs["gravity_foundation_I"], 0.5 * 3 * I_root)
        npt.assert_equal(
            outputs["monopile_I_base"],
            20 * np.ones(6) + 0.5 * 3 * I_root + 2 * I_root + 2 * 40**2 * np.r_[1, 1, np.zeros(4)],
        )


class TestMonopileSE(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        # Store analysis options
        self.modeling_options = {}
        self.modeling_options["materials"] = {}
        self.modeling_options["materials"]["n_mat"] = 1

        self.modeling_options["WISDEM"] = {}
        self.modeling_options["WISDEM"]["n_dlc"] = 1
        self.modeling_options["WISDEM"]["FixedBottomSE"] = {}
        self.modeling_options["WISDEM"]["FixedBottomSE"]["buckling_method"] = "eurocode"
        self.modeling_options["WISDEM"]["FixedBottomSE"]["buckling_length"] = 30.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = 0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_layers"] = 0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = 3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_refine"] = 3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["wind"] = "PowerWind"

        self.modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"] = False
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gravity_foundation"] = False

        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_f"] = 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_m"] = 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_n"] = 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_b"] = 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_fatigue"] = 1.0

        # Simplified the options available to the user
        self.modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"] = {}
        self.modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"]["shear"] = True
        self.modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"]["geom"] = True
        self.modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"]["tol"] = 1e-9

        self.modeling_options["flags"] = {}
        self.modeling_options["flags"]["tower"] = False
        self.modeling_options["WISDEM"]["TowerSE"] = {}
        self.modeling_options["WISDEM"]["TowerSE"]["n_height"] = 0

    def checkMassesAndLoads(self, prob, m_grav):
        """Turbine and transition piece at the top node, gravity foundation at the bottom, and only the turbine without weight."""
        frame = prob.model.perf.monopile.frame
        self.assertEqual(frame.n_nodes, 7)
        cg = 10.0 * np.ones(3)
        I_turb = 20.0 * np.ones(6)  # is too small to be about the node, and so is taken about the mass centre
        shell = np.r_[0.5, 0.5, 1.0, np.zeros(3)]
        npt.assert_allclose(
            frame.get("point_mass"),
            [np.r_[1e5, cg, I_turb], np.r_[1e2, np.zeros(3), 1e2 * 25 * shell], np.r_[m_grav, np.zeros(3), m_grav * 25 * 0.5 * shell]],
        )
        force = frame.get("case0.node_force")
        npt.assert_equal(force[:-1], 0.0)
        weight = np.array([0.0, 0.0, 1e5 * g])  # is part of the loads, and must not count twice
        npt.assert_allclose(force[-1], np.r_[np.array([2e3, 3e3, 4e3]) + weight, np.array([2e4, 3e4, 4e4]) + np.cross(cg, weight)])
        npt.assert_equal(frame.get("case0.gravity"), [0.0, 0.0, -g])
        # The reactions carry the weight of the pile, the transition piece and the gravity foundation, but not the turbine
        total = frame.mass - 1e5
        npt.assert_allclose(total, prob["monopile_mass"][0], rtol=1e-9)

    def testProblemFixedPile(self):
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = 3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_layers"] = 1
        self.modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"] = True
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gravity_foundation"] = False

        prob = om.Problem(reports=False)
        prob.model = mon.MonopileSE(modeling_options=self.modeling_options)
        prob.setup()

        prob["water_depth"] = 30.0
        prob["transition_piece_mass"] = 1e2
        prob["transition_piece_cost"] = 1e3
        prob["gravity_foundation_mass"] = 0.0  # 1e4

        hval = np.array([15.0, 30.0])
        prob["monopile_s"] = np.cumsum(np.r_[0, hval]) / hval.sum()
        prob["monopile_foundation_height"] = -45.0
        prob["monopile_height"] = hval.sum()
        prob["monopile_outer_diameter_in"] = 10.0 * np.ones(3)
        prob["monopile_top_diameter"] = 10.0
        prob["monopile_layer_thickness"] = 0.1 * np.ones((1, 3))
        prob["outfitting_factor_in"] = 1.0
        prob["monopile_layer_materials"] = ["steel"]
        prob["material_names"] = ["steel"]
        prob["E_mat"] = 1e9 * np.ones((1, 3))
        prob["G_mat"] = 1e8 * np.ones((1, 3))
        prob["rho_mat"] = 1e4
        prob["sigma_y_mat"] = 1e8
        prob["sigma_ult_mat"] = 1e8 * np.ones((1, 3))
        prob["wohler_exp_mat"] = 1e1
        prob["wohler_A_mat"] = 1e1

        prob["yaw"] = 0.0
        prob["G_soil"] = 1e7
        prob["nu_soil"] = 0.5
        prob["wind_reference_height"] = 80.0
        prob["z0"] = 0.0
        prob["ca_usr"] = 0.0
        prob["cd_usr"] = -1.0
        prob["rho_air"] = 1.225
        prob["mu_air"] = 1.7934e-5
        prob["shearExp"] = 0.2
        prob["rho_water"] = 1025.0
        prob["mu_water"] = 1.3351e-3
        prob["beta_wind"] = prob["beta_wave"] = 0.0
        prob["Hsig_wave"] = 0.0
        prob["Tsig_wave"] = 1e3
        prob["env.Uref"] = 15.0
        prob["turbine_F"] = 1e3 * np.arange(2, 5)
        prob["turbine_M"] = 1e4 * np.arange(2, 5)
        prob["turbine_mass"] = 1e5
        prob["turbine_cg"] = 1e1 * np.ones(3)
        prob["turbine_I"] = 2e1 * np.ones(6)
        prob.run_model()

        # All other tests from above
        mass_dens = 1e4 * (5.0**2 - 4.9**2) * np.pi
        npt.assert_equal(prob["z_start"], -45.0)
        npt.assert_equal(prob["transition_piece_height"], 0.0)
        npt.assert_equal(prob["suctionpile_depth"], 15.0)
        npt.assert_equal(prob["z_param"], np.array([-45.0, -30.0, 0.0]))
        npt.assert_almost_equal(prob["monopile_mass"], mass_dens * 45.0 + 1e2)

        # Springs along the pile sideways, and at its tip vertically and against twist
        frame = prob.model.perf.monopile.frame
        self.assertFalse(np.any(frame.fixed))
        K = np.zeros((6, 6))
        K[2, 2] = 4 * 1e7 * 5.0 / 0.5 * (1 + 0.6 * 0.5 * 15.0 / 5.0)
        K[5, 5] = 16 * 1e7 * 5.0**3 / 3
        npt.assert_allclose(frame.get("node_matrix"), [np.r_[np.zeros(3), K.ravel(), np.zeros(36)]])  # no offset and no mass
        expect = np.zeros((6, 2, 6))
        expect[:3, :, :2] = 2.0 * 2 * 1e7 * 1.5  # factor times Young's modulus
        npt.assert_allclose(frame.get("foundation"), expect)
        self.checkMassesAndLoads(prob, 0.0)

        # npt.assert_almost_equal(prob["monopile.mudline_F"], [4.61183362e04, 1.59353875e03, -2.94077236e07], 0)
        # npt.assert_almost_equal(prob["monopile.mudline_M"], [-248566.38259147, -3286049.81237828, 40000.0], 0)

    def testProblemFixedPile_GBF(self):
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = 3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_layers"] = 1
        self.modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"] = False
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gravity_foundation"] = True

        prob = om.Problem(reports=False)
        prob.model = mon.MonopileSE(modeling_options=self.modeling_options)
        prob.setup()

        prob["water_depth"] = 30.0
        prob["transition_piece_mass"] = 1e2
        prob["transition_piece_cost"] = 1e3
        prob["gravity_foundation_mass"] = 1e4

        hval = np.array([15.0, 30.0])
        prob["monopile_s"] = np.cumsum(np.r_[0, hval]) / hval.sum()
        prob["monopile_foundation_height"] = -45.0
        prob["monopile_height"] = hval.sum()
        prob["monopile_outer_diameter_in"] = 10.0 * np.ones(3)
        prob["monopile_top_diameter"] = 10.0
        prob["monopile_layer_thickness"] = 0.1 * np.ones(3).reshape((1, 3))
        prob["outfitting_factor_in"] = 1.0
        prob["monopile_layer_materials"] = prob["monopile_layer_materials"] = ["steel"]
        prob["material_names"] = ["steel"]
        prob["E_mat"] = 1e9 * np.ones((1, 3))
        prob["G_mat"] = 1e8 * np.ones((1, 3))
        prob["rho_mat"] = 1e4
        prob["sigma_y_mat"] = 1e8
        prob["sigma_ult_mat"] = 1e8 * np.ones((1, 3))
        prob["wohler_exp_mat"] = 1e1
        prob["wohler_A_mat"] = 1e1

        prob["yaw"] = 0.0
        prob["wind_reference_height"] = 80.0
        prob["z0"] = 0.0
        prob["cd_usr"] = -1.0
        prob["rho_air"] = 1.225
        prob["mu_air"] = 1.7934e-5
        prob["shearExp"] = 0.2
        prob["rho_water"] = 1025.0
        prob["mu_water"] = 1.3351e-3
        prob["beta_wind"] = prob["beta_wave"] = 0.0
        prob["Hsig_wave"] = 0.0
        prob["Tsig_wave"] = 1e3
        prob["env.Uref"] = 15.0
        prob["turbine_F"] = 1e3 * np.arange(2, 5)
        prob["turbine_M"] = 1e4 * np.arange(2, 5)
        prob["turbine_mass"] = 1e5
        prob["turbine_cg"] = 1e1 * np.ones(3)
        prob["turbine_I"] = 2e1 * np.ones(6)
        prob.run_model()

        # All other tests from above
        mass_dens = 1e4 * (5.0**2 - 4.9**2) * np.pi
        npt.assert_equal(prob["z_start"], -45.0)
        npt.assert_equal(prob["transition_piece_height"], 0.0)
        npt.assert_equal(prob["suctionpile_depth"], 15.0)
        npt.assert_equal(prob["z_param"], np.array([-45.0, -30.0, 0.0]))
        npt.assert_almost_equal(prob["monopile_mass"], mass_dens * 45.0 + 1e2 + 1e4)

        fixed = prob.model.perf.monopile.frame.fixed
        npt.assert_equal(np.flatnonzero(fixed.any(axis=1)), [0])
        self.assertTrue(np.all(fixed[0]))
        self.checkMassesAndLoads(prob, 1e4)

        # npt.assert_almost_equal(prob["monopile.mudline_F"], [3.74393291e04, 1.84264671e03, -3.39826364e07], 0)
        # npt.assert_almost_equal(prob["monopile.mudline_M"], [-294477.83027742, -2732413.3684215, 40000.0], 0)

    def testAddedMassForces(self):
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = 3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_layers"] = 1
        self.modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"] = False
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gravity_foundation"] = False

        prob = om.Problem(reports=False)
        prob.model = mon.MonopileSE(modeling_options=self.modeling_options)
        prob.setup()

        prob["water_depth"] = 30.0
        prob["transition_piece_mass"] = 0.0
        prob["transition_piece_cost"] = 0.0
        prob["gravity_foundation_mass"] = 0.0

        hval = np.array([15.0, 30.0])
        prob["monopile_s"] = np.cumsum(np.r_[0, hval]) / hval.sum()
        prob["monopile_foundation_height"] = -45.0
        prob["monopile_height"] = hval.sum()
        prob["monopile_outer_diameter_in"] = 10.0 * np.ones(3)
        prob["monopile_top_diameter"] = 10.0
        prob["monopile_layer_thickness"] = 0.1 * np.ones((1, 3))
        prob["outfitting_factor_in"] = 1.0
        prob["monopile_layer_materials"] = prob["monopile_layer_materials"] = ["steel"]
        prob["material_names"] = ["steel"]
        prob["E_mat"] = 1e9 * np.ones((1, 3))
        prob["G_mat"] = 1e8 * np.ones((1, 3))
        prob["rho_mat"] = 1e4
        prob["sigma_y_mat"] = 1e8
        prob["sigma_ult_mat"] = 1e8 * np.ones((1, 3))
        prob["wohler_exp_mat"] = 1e1
        prob["wohler_A_mat"] = 1e1

        prob["yaw"] = 0.0
        # prob["G_soil"] = 1e7
        # prob["nu_soil"] = 0.5
        prob["wind_reference_height"] = 80.0
        prob["z0"] = 0.0
        prob["ca_usr"] = 0.0
        prob["cd_usr"] = -1.0
        prob["rho_air"] = 1.225
        prob["mu_air"] = 1.7934e-5
        prob["shearExp"] = 0.2
        prob["rho_water"] = 1025.0
        prob["mu_water"] = 1.3351e-3
        prob["beta_wind"] = prob["beta_wave"] = 0.0
        prob["Hsig_wave"] = 0.0
        prob["Tsig_wave"] = 1e3
        prob["env.Uref"] = 15.0
        prob["turbine_F"] = 1e3 * np.arange(2, 5)
        prob["turbine_M"] = 1e4 * np.arange(2, 5)
        prob.run_model()

        myFz = copy.copy(prob["monopile.monopile_Fz"])

        prob["transition_piece_mass"] = 1e2
        prob.run_model()
        myFz[3:] -= 1e2 * g  # the transition piece is at the top node, so that all sections above the mudline carry it
        npt.assert_allclose(prob["monopile.monopile_Fz"], myFz, rtol=1e-6)  # axial force along the bent pile

        prob["gravity_foundation_mass"] = 1e3
        prob.run_model()
        # myFz[0] -= 1e3*g
        npt.assert_allclose(prob["monopile.monopile_Fz"], myFz, rtol=1e-6)  # axial force along the bent pile

    def testSoilOptions(self):
        """Softer soil near the sea floor lowers the frequency, and few elements are enough for all profiles."""
        opt = self.modeling_options["WISDEM"]["FixedBottomSE"]
        opt.update(n_layers=1, soil_springs=True)

        def model(n_refine=3, inputs=None, **soil):
            opt.update(n_refine=n_refine, **soil)
            prob = om.Problem(reports=False)
            prob.model = mon.MonopileSE(modeling_options=copy.deepcopy(self.modeling_options))
            prob.setup()
            prob["water_depth"] = 30.0
            prob["monopile_s"] = np.array([0.0, 0.5, 1.0])
            prob["monopile_foundation_height"] = -60.0
            prob["monopile_height"] = 60.0
            prob["monopile_outer_diameter_in"] = 8.0 * np.ones(3)
            prob["monopile_top_diameter"] = 8.0
            prob["monopile_layer_thickness"] = 0.08 * np.ones((1, 3))
            prob["outfitting_factor_in"] = 1.0
            prob["monopile_layer_materials"] = ["steel"]
            prob["material_names"] = ["steel"]
            prob["E_mat"] = 2e11 * np.ones((1, 3))
            prob["G_mat"] = 7.9e10 * np.ones((1, 3))
            prob["rho_mat"] = 7850.0
            prob["sigma_y_mat"] = 3.5e8
            if opt["soil_springs"]:
                prob["G_soil"] = 5e7
                prob["nu_soil"] = 0.4
            prob["env.Uref"] = 15.0
            prob["wind_reference_height"] = 80.0
            prob["Hsig_wave"] = 0.0
            prob["Tsig_wave"] = 1e3
            prob["turbine_mass"] = 1e6
            prob["turbine_F"] = np.array([[2e6], [1e5], [0.0]])
            for k, v in (inputs or {}).items():
                prob[k] = v
            prob.run_model()
            return prob

        def frequency(*args, **kwargs):
            return model(*args, **kwargs)["f1"][0]

        clamped = frequency(soil_springs=False)
        f = [frequency(soil_springs=True, soil_profile=p) for p in ("uniform", "parabolic", "linear")]
        self.assertTrue(clamped > f[0] > f[1] > f[2])
        self.assertGreater(frequency(soil_profile="uniform", soil_reaction_factor=4.0), f[0])
        for p, coarse in zip(("uniform", "parabolic", "linear"), f):
            npt.assert_allclose(coarse, frequency(12, soil_profile=p, soil_reaction_factor=2.0), rtol=7e-3)

        # Derivatives through the soil and the frame
        prob = model(soil_profile="parabolic")
        of, wrt = ["f1", "monopile.top_deflection", "post.constr_stress"], ["G_soil", "nu_soil", "monopile_outer_diameter_in", "monopile_layer_thickness"]
        J, h = prob.compute_totals(of, wrt), 1e-5
        for k in wrt:
            x = prob[k].copy()
            up, down = (model(soil_profile="parabolic", inputs={k: x * (1 + s * h)}) for s in (1, -1))
            for o in of:
                fd = (up[o] - down[o]).ravel() / (2 * h)
                npt.assert_allclose(J[o, k] @ x.ravel(), fd, atol=1e-5 * np.max(np.abs(prob[o])), err_msg=o + " " + k)
                self.assertGreater(np.max(np.abs(fd)), 1e-4 * np.max(np.abs(prob[o])))

    def testExampleRegression(self):
        # --- geometry ----
        h_param = np.diff(np.array([-60.0, -30.0, 10.0]))
        d_param = np.array([6.0, 6.0, 5.5])
        t_param = 1.3 * np.array([0.027, 0.023, 0.019])
        z_foundation = -60.0
        yaw = 0.0
        Koutfitting = 1.07

        # --- material props ---
        E = 210e9
        G = 80.8e9
        rho = 8500.0
        sigma_y = 450.0e6
        sigma_ult = wohler_A = 500e6
        wohler_exp = 4.0

        # --- wind ---
        wind_zref = 90.0
        wind_z0 = 0.0
        shearExp = 0.2
        cd_usr = -1.0
        # ---------------

        # --- wave ---
        water_depth = 30.0
        soilG = 140e6
        soilnu = 0.4
        Hsig = 4.0
        Tsig = 10.0
        # ---------------

        # --- costs ---
        material_cost = 5.0
        labor_cost = 100.0 / 60.0
        painting_cost = 30.0
        # ---------------

        # two load cases.  TODO: use a case iterator

        # # --- loading case 1: max Thrust ---
        wind_Uref1 = 11.73732
        Fx1 = 1284744.19620519
        Fy1 = 0.0
        Fz1 = -2914124.84400512
        Mxx1 = 3963732.76208099
        Myy1 = -2275104.79420872
        Mzz1 = -346781.68192839
        # # ---------------

        # # --- loading case 2: max wind speed ---
        wind_Uref2 = 70.0
        Fx2 = 930198.60063279
        Fy2 = 0.0
        Fz2 = -2883106.12368949
        Mxx2 = -1683669.22411597
        Myy2 = -2522475.34625363
        Mzz2 = 147301.97023764
        # # ---------------

        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_height"] = len(d_param)
        self.modeling_options["WISDEM"]["FixedBottomSE"]["n_layers"] = 1
        self.modeling_options["WISDEM"]["n_dlc"] = 2
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_f"] = 1.35
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_m"] = 1.3
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_n"] = 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_b"] = 1.1
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gamma_fatigue"] = 1.35 * 1.3 * 1.0
        self.modeling_options["WISDEM"]["FixedBottomSE"]["soil_springs"] = True
        self.modeling_options["WISDEM"]["FixedBottomSE"]["gravity_foundation"] = False

        def fill_prob():
            prob = om.Problem(reports=False)
            prob.model = mon.MonopileSE(modeling_options=self.modeling_options)
            prob.setup()

            if self.modeling_options["WISDEM"]["FixedBottomSE"]["wind"] == "PowerWind":
                prob["shearExp"] = shearExp

            # assign values to params

            # --- geometry ----
            prob["water_depth"] = water_depth
            prob["monopile_s"] = np.cumsum(np.r_[0.0, h_param]) / h_param.sum()
            prob["monopile_foundation_height"] = z_foundation
            prob["tower_foundation_height"] = z_foundation + h_param.sum()
            prob["monopile_height"] = h_param.sum()
            prob["monopile_outer_diameter_in"] = d_param
            prob["monopile_top_diameter"] = d_param[-1]
            prob["monopile_layer_thickness"] = t_param.reshape((1, len(t_param)))
            prob["outfitting_factor_in"] = Koutfitting
            prob["monopile_layer_materials"] = ["steel"]
            prob["material_names"] = ["steel"]
            prob["yaw"] = yaw
            prob["G_soil"] = soilG
            prob["nu_soil"] = soilnu
            prob["Hsig_wave"] = Hsig
            prob["Tsig_wave"] = Tsig
            # --- material props ---
            prob["E_mat"] = E * np.ones((1, 3))
            prob["G_mat"] = G * np.ones((1, 3))
            prob["rho_mat"] = rho
            prob["sigma_y_mat"] = sigma_y
            prob["sigma_ult_mat"] = sigma_ult * np.ones((1, 3))
            prob["wohler_exp_mat"] = wohler_exp
            prob["wohler_A_mat"] = wohler_A

            # --- costs ---
            prob["unit_cost_mat"] = [material_cost]
            prob["labor_cost_rate"] = labor_cost
            prob["painting_cost_rate"] = painting_cost
            # -----------

            # --- wind & wave ---
            prob["wind_reference_height"] = wind_zref
            prob["z0"] = wind_z0
            prob["cd_usr"] = cd_usr
            prob["ca_usr"] = 0.0  # inertia coefficient of 1
            prob["rho_air"] = 1.225
            prob["mu_air"] = 1.7934e-5

            # # --- loading case 1: max Thrust ---
            # # --- loading case 2: max Wind Speed ---
            prob["env1.Uref"] = wind_Uref1
            prob["env2.Uref"] = wind_Uref2

            prob["turbine_F"] = np.c_[[Fx1, Fy1, Fz1], [Fx2, Fy2, Fz2]]
            prob["turbine_M"] = np.c_[[Mxx1, Myy1, Mzz1], [Mxx2, Myy2, Mzz2]]

            return prob

        # # --- run ---
        prob = fill_prob()
        prob.run_model()
        npt.assert_almost_equal(prob["z_full"], [0.0, 10.0, 20.0, 30.0, 43.33333333, 56.66666667, 70.0])
        npt.assert_almost_equal(prob["outer_diameter_full"], [6.0, 6.0, 6.0, 6.0, 5.833333333, 5.6666667, 5.5])
        npt.assert_almost_equal(prob["t_full"], [0.0325, 0.0325, 0.0325, 0.0273, 0.0273, 0.0273])

        npt.assert_almost_equal(prob["monopile_mass"], [344802.1109282])
        npt.assert_almost_equal(prob["monopile_z_cg"], [32.9740276])
        npt.assert_almost_equal(prob["constr_d_to_t"], [184.6153846, 210.6227106])
        npt.assert_almost_equal(prob["constr_taper"], [1.0, 0.9166667])
        npt.assert_almost_equal(prob["env1.Uref"], [11.73732])
        npt.assert_almost_equal(prob["env2.Uref"], [70.0])
        npt.assert_almost_equal(prob["f1"], [2.5607696], 3)
        npt.assert_almost_equal(prob["monopile.top_deflection"], [0.113284914, 0.0870855005], 3)
        npt.assert_almost_equal(
            prob["post.constr_stress"].T,
            [
                [0.0465981589, 0.159536565, 0.327161604, 0.29528099, 0.151444605, 0.0650945524],
                [0.0440317967, 0.131309963, 0.269479233, 0.248788508, 0.123112264, 0.0527721668],
            ],
           3,
        )
        npt.assert_almost_equal(
            prob["post.constr_global_buckling"].T,
            [
                [0.117299639, 0.194626076, 0.323820305, 0.270930294, 0.183658723, 0.131631388],
                [0.115754538, 0.175887831, 0.275440209, 0.230334845, 0.159803296, 0.12381071],
            ],
            2,
        )
        npt.assert_almost_equal(
            prob["post.constr_shell_buckling"].T,
            [
                [0.00612933166, 0.069189698, 0.726736135, 1.86731154, 0.67497893, 0.103858762],
                [0.00533601299, 0.0472808042, 0.676379076, 1.8256644, 0.658346293, 0.100558286],
            ],
            3,
        )
        npt.assert_almost_equal(prob["monopile.mudline_F"][0, :], [1892912.86, 1572184.04], 2)
        npt.assert_array_less(np.abs(prob["monopile.mudline_F"][1, :]), 1e2, 2)
        npt.assert_almost_equal(prob["monopile.mudline_F"][2, :], [-4665110.94, -4634092.22], 2)
        npt.assert_almost_equal(
            prob["monopile.mudline_M"].T,
            [
                [3997312.32, 61039393.6, -339790.558],
                [-1697862.6, 47719329.9, 144991.008],
            ],
            1,
        )

        # Now regression on DNV-GL C202 methods
        self.modeling_options["WISDEM"]["FixedBottomSE"]["buckling_method"] = "dnvgl"
        prob = fill_prob()
        prob.run_model()

        npt.assert_almost_equal(prob["z_full"], [0.0, 10.0, 20.0, 30.0, 43.33333333, 56.66666667, 70.0])
        npt.assert_almost_equal(prob["outer_diameter_full"], [6.0, 6.0, 6.0, 6.0, 5.833333333, 5.6666667, 5.5])
        npt.assert_almost_equal(prob["t_full"], [0.0325, 0.0325, 0.0325, 0.0273, 0.0273, 0.0273])

        npt.assert_almost_equal(prob["monopile_mass"], [344802.1109282])
        npt.assert_almost_equal(prob["monopile_z_cg"], [32.9740276])
        npt.assert_almost_equal(prob["constr_d_to_t"], [184.6153846, 210.6227106])
        npt.assert_almost_equal(prob["constr_taper"], [1.0, 0.9166667])
        npt.assert_almost_equal(prob["env1.Uref"], [11.73732])
        npt.assert_almost_equal(prob["env2.Uref"], [70.0])
        npt.assert_almost_equal(prob["f1"], [2.5607696], 3)
        npt.assert_almost_equal(prob["monopile.top_deflection"], [0.113284914, 0.0870855005], 3)
        npt.assert_almost_equal(
            prob["post.constr_stress"].T,
            [
                [0.0465981589, 0.159536565, 0.327161604, 0.29528099, 0.151444605, 0.0650945524],
                [0.0440317967, 0.131309963, 0.269479233, 0.248788508, 0.123112264, 0.0527721668],
            ],
            2,
        )
        # In the fourth section the hoop stress alone is above the strength of the shell, so that little is left for the column
        npt.assert_almost_equal(
            prob["post.constr_global_buckling"].T,
            [
                [0.0520062235, 0.155271721, 0.440664716, 19.3350599, 0.247599665, 0.0663],
                [0.05, 0.1303, 0.3538, 15.189, 0.1881, 0.0545],
            ],
            2,
        )
        npt.assert_almost_equal(
            prob["post.constr_shell_buckling"].T,
            [
                [0.0608976226, 0.230496499, 0.796955676, 1.96084958, 0.924555918, 0.261547435],
                [0.05567041, 0.187564747, 0.740833853, 1.90750965, 0.887721896, 0.241753373],
            ],
            2,
        )
        npt.assert_almost_equal(prob["monopile.mudline_F"][0, :], [1892912.86, 1572184.04], 2)
        npt.assert_array_less(np.abs(prob["monopile.mudline_F"][1, :]), 1e2, 2)
        npt.assert_almost_equal(prob["monopile.mudline_F"][2, :], [-4665110.94, -4634092.22], 2)
        npt.assert_almost_equal(
            prob["monopile.mudline_M"].T,
            [
                [3997312.32, 61039393.6, -339790.558],
                [-1697862.6, 47719329.9, 144991.008],
            ],
            1,
        )


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestPartials),
        unittest.TestLoader().loadTestsFromTestCase(TestPreDiscretization),
        unittest.TestLoader().loadTestsFromTestCase(TestMass),
        unittest.TestLoader().loadTestsFromTestCase(TestMonopileSE),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
