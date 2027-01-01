import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

from wisdem.commonse import gravity as g
from wisdem.commonse.component import ExplicitComponent
from wisdem.commonse.cross_sections import Tube
from wisdem.commonse.frame import ModeShapes, frame_model, mass_about_node
from wisdem.fixed_bottomse.jacket import JacketPost, JacketSE
from wisdem.fixed_bottomse.monopile import SECTION_INPUTS
from wisdem.test.test_fixed_bottomse.test_monopile import check_partials, run_component


class Test(unittest.TestCase):
    def options(self, n_dlc=1):
        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["n_dlc"] = n_dlc
        modeling_options["WISDEM"]["FixedBottomSE"] = {}
        modeling_options["WISDEM"]["FixedBottomSE"]["mud_brace"] = True
        modeling_options["WISDEM"]["FixedBottomSE"]["n_legs"] = 3
        modeling_options["WISDEM"]["FixedBottomSE"]["n_bays"] = 2
        modeling_options["WISDEM"]["FixedBottomSE"]["gamma_f"] = 1.0
        modeling_options["WISDEM"]["FixedBottomSE"]["gamma_m"] = 1.0
        modeling_options["WISDEM"]["FixedBottomSE"]["gamma_n"] = 1.0
        modeling_options["WISDEM"]["FixedBottomSE"]["gamma_b"] = 1.0
        modeling_options["WISDEM"]["FixedBottomSE"]["material"] = "steel"
        modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"] = {}
        modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"]["shear"] = 1
        modeling_options["WISDEM"]["FixedBottomSE"]["frame3dd"]["geom"] = 1
        modeling_options["WISDEM"]["FixedBottomSE"]["save_truss_figures"] = False
        modeling_options["materials"] = {}
        modeling_options["materials"]["n_mat"] = 1
        return modeling_options

    def problem(self, modeling_options):
        prob = om.Problem(reports=False, model=JacketSE(modeling_options=modeling_options))

        prob.setup(force_alloc_complex=True)

        prob["material_names"] = ["steel"]
        prob["E_mat"] = 1e10 * np.ones((1, 3))
        prob["G_mat"] = 1e8 * np.ones((1, 3))
        prob["rho_mat"] = 1e4
        prob["sigma_y_mat"] = 1e8
        return prob

    def testAll(self):
        prob = self.problem(self.options())
        prob["turbine_F"], prob["turbine_M"] = [[1e5], [2e4], [-1e6]], [[1e6], [3e6], [1e5]]
        prob["turbine_mass"], prob["transition_piece_mass"], prob["gravity_foundation_mass"] = 1e5, 1e4, 1e3
        prob.run_model()

        frame = prob.model.perf.frame3dd.frame
        xyz = prob["jacket_nodes"]
        npt.assert_equal(frame.get("xyz"), xyz)
        npt.assert_equal(np.flatnonzero(frame.fixed.all(axis=1)), [0, 4, 8])  # the feet of the three legs
        npt.assert_equal(xyz[[0, 4, 8]], prob["leg_nodes"][:, 0])
        self.assertEqual(np.count_nonzero(frame.fixed), 18)

        # Crossings of the braces are on both straight lines between nodes of the bays
        bay = prob["bay_nodes"]
        for i in range(3):
            for j in range(2):
                cross = xyz[12 + 9 + 2 * i + j]
                for a, b in ((bay[i, j], bay[(i + 1) % 3, j + 1]), (bay[(i + 1) % 3, j], bay[i, j + 1])):
                    npt.assert_allclose(np.cross(cross - a, b - a), 0.0, atol=1e-9)

        # The legs carry the loads and all weights except that of the turbine, which is part of its loads
        weight = g * (frame.mass - 1e5)
        npt.assert_allclose(frame.mass - 1e5, prob["jacket_mass"][0] + 1.1e4, rtol=1e-4)  # and the ghost members
        npt.assert_allclose(prob["jacket_base_F"][:, 0], [1e5, 2e4, -1e6 - weight], rtol=1e-6)

    def tower_options(self, **kwargs):
        opt = self.options(**kwargs)
        opt["flags"] = {"tower": True}
        opt["WISDEM"]["TowerSE"] = {"n_height": 4, "n_refine": 3}
        return opt

    def set_steel(self, prob):
        prob["E_mat"], prob["G_mat"], prob["rho_mat"], prob["sigma_y_mat"] = 2e11, 7.7e10, 7850.0, 3.5e8
        prob["brace_diameters"], prob["brace_thicknesses"] = [0.8, 0.7], [0.03, 0.02]

    def set_tower(self, prob):
        """A steel tower with the base far from the origin, loads along it, and an RNA."""
        n = len(prob["tower_xyz"])
        tube = Tube(np.linspace(6.0, 4.0, n - 1), np.linspace(0.04, 0.02, n - 1))
        prob["tower_xyz"][:, 2] = np.linspace(20.0, 90.0, n)
        prob["tower_A"], prob["tower_rho"], prob["tower_E"], prob["tower_G"] = tube.Area, 8000.0, 2e11, 7.7e10
        for k in ("Asx", "Asy", "Ixx", "Iyy", "J0"):
            prob["tower_" + k] = getattr(tube, k)
        n_dlc = prob["rna_F"].shape[1]
        rng = np.random.default_rng(3)
        for k, size in (("Px", -100.0), ("Py", 50.0), ("Pz", -300.0)):
            prob["tower_" + k] = size * rng.uniform(0.5, 1.0, (n, n_dlc))
        prob["rna_F"] = np.array([[1e6], [2e4], [-3.5e6]]) * rng.uniform(0.9, 1.0, (3, n_dlc))
        prob["rna_M"] = np.array([[4e6], [3e6], [1e6]]) * rng.uniform(0.5, 1.0, (3, n_dlc))
        prob["rna_mass"], prob["rna_cg"], prob["rna_I"] = 3.5e5, [-1.0, 0.1, 2.0], [4e7, 3e7, 2e7, 1e4, 1e5, 1e4]

    def testTower(self):
        """The jacket carries the same loads as with those of the tower at its base, but bends together with the tower."""
        opt = self.tower_options()
        opt["WISDEM"]["FixedBottomSE"]["frame3dd"]["geom"] = 0  # otherwise the tower also has loads due to its deflection
        both = self.problem(opt)
        self.set_steel(both)
        self.set_tower(both)
        both.run_model()

        alone = self.problem(self.options())
        alone.model.options["modeling_options"]["WISDEM"]["FixedBottomSE"]["frame3dd"]["geom"] = 0
        self.set_steel(alone)
        z = both["tower_xyz"][:, 2] - both["tower_xyz"][0, 2]
        L, mid = np.diff(z), 0.5 * (z[1:] + z[:-1])
        weight = 8000.0 * g * both["tower_A"] * L
        F, M = both["rna_F"][:, 0].copy(), both["rna_M"][:, 0] + np.cross([0.0, 0.0, z[-1]], both["rna_F"][:, 0])
        P = np.stack((-both["tower_Pz"][:, 0], both["tower_Py"][:, 0], both["tower_Px"][:, 0]), axis=1)  # along global axes
        for i in range(len(L)):
            total = 0.5 * L[i] * (P[i] + P[i + 1])
            F += total - [0.0, 0.0, weight[i]]
            # linear load along the element
            arm = z[i] * total[:2] + L[i] ** 2 * (P[i, :2] / 6 + P[i + 1, :2] / 3)
            M += [-arm[1], arm[0], 0.0]
        alone["turbine_F"], alone["turbine_M"] = F[:, np.newaxis], M[:, np.newaxis]
        alone.run_model()
        for k in ("jacket_base_F", "jacket_base_M", "jacket_Fz", "jacket_Myy", "jacket_deflection", "constr_stress"):
            npt.assert_allclose(both[k], alone[k], rtol=1e-5, atol=1e-5 * np.max(np.abs(alone[k])), err_msg=k)

        # With a rigid jacket the tower has the frequencies and modes that it has with a fixed base
        soft = both["structural_frequencies"].copy()
        both["E_mat"], both["G_mat"], both["rho_mat"] = 2e14, 7.7e13, 1.0
        both.run_model()
        xyz = both["tower_xyz"]
        section = np.stack([both["tower_" + k] for k in SECTION_INPUTS], axis=1)
        n = len(xyz)
        mass = mass_about_node(3.5e5, both["rna_cg"], both["rna_I"])[0]
        ends = np.c_[np.arange(n - 1), np.arange(1, n)]
        fixed = frame_model(xyz, ends, section, {0: "all"}, masses=([n - 1], mass[np.newaxis]), cases=[{}]).modes(6, case=0)
        npt.assert_allclose(both["structural_frequencies"][:2], fixed.freq[:2], rtol=2e-3)
        for i, name in enumerate(("fore_aft", "side_side")):
            expected = ModeShapes(fixed, i, 1).coeffs[0]
            s = np.linspace(0.0, 1.0, 21)[:, np.newaxis] ** np.arange(2, 7)
            npt.assert_allclose(s @ both["tower_" + name + "_modes"][0], s @ expected, atol=1e-2)
        self.assertLess(soft[0], 0.99 * fixed.freq[0])

    def testTransitionPiece(self):
        """The mass of the transition piece counts at the top, together with that of the turbine."""
        y = []
        for m_turb, m_trans in ((1e6, 0.0), (0.0, 1e6), (6e5, 4e5), (1e6, 1e6)):
            prob = self.problem(self.options())
            prob["E_mat"], prob["G_mat"] = 2e11 * np.ones((1, 3)), 8e10 * np.ones((1, 3))
            prob["turbine_mass"], prob["transition_piece_mass"] = m_turb, m_trans
            prob["turbine_F"] = np.array([[0.0], [0.0], [-9.80665 * m_turb]])
            prob.run_model()
            y.append((prob["f1"][0], prob["jacket_base_F"][2, 0], prob["jacket_Fz"][:, 0].copy()))
        for f1, F, Fz in y[1:3]:
            npt.assert_allclose((f1, F), y[0][:2], rtol=1e-3)
            npt.assert_allclose(Fz, y[0][2], rtol=1e-3, atol=1.0)
        self.assertLess(y[3][0], 0.95 * y[0][0])

    def testPaintedArea(self):
        """The cost of painting counts all braces, also those of the mud line."""
        prob = self.problem(self.options())
        cost = []
        for rate in (0.0, 1.0):
            prob["painting_cost_rate"] = rate
            prob.run_model()
            cost.append(prob["jacket_cost"][0])
        braces = slice(18, -3)  # after two elements for each of the three legs and three bays, and before the ghost members
        area = np.pi * np.sum(prob["jacket_elem_D"][braces] * prob["jacket_elem_L"][braces])
        self.assertEqual(prob["jacket_elem_D"][braces].size, 4 * 6 + 3)
        npt.assert_allclose(cost[1] - cost[0], 2 * area / (1 - 0.118), rtol=1e-9)

    # Outputs with larger rounding errors, which differ between platforms: the first two frequencies are nearly the same, so that
    # their mode shapes react to the last digits of the inputs.  Weight on the axis has almost no effect on the moment and the
    # deflection, next to that of the other loads.
    LOOSE = ["f1", "f2", "structural_frequencies", "jacket_base_M", "top_deflection"]

    def testPartials(self):
        prob = self.problem(self.options(n_dlc=2))
        rng = np.random.default_rng(1)
        prob["E_mat"], prob["G_mat"], prob["rho_mat"], prob["sigma_y_mat"] = 2e11, 7.7e10, 7850.0, 3.5e8
        prob["bay_spacing"] = [0.1, 0.55, 0.9]
        prob["tower_base_diameter"], prob["tower_foundation_height"], prob["transition_piece_mass"] = 6.0, 20.0, 1e4
        prob["brace_diameters"], prob["brace_thicknesses"] = [0.8, 0.7], [0.03, 0.02]
        prob["turbine_F"] = np.array([[1e5], [2e4], [-1e6]]) * rng.uniform(0.5, 1.0, (3, 2))
        prob["turbine_M"] = np.array([[1e6], [3e6], [1e5]]) * rng.uniform(0.5, 1.0, (3, 2))
        prob["turbine_mass"], prob["turbine_cg"], prob["turbine_I"] = 1e5, [-1.0, 0.2, 30.0], [2e8, 2e8, 1e7, 1e4, 1e5, 1e4]
        prob["gravity_foundation_mass"], prob["tower_mass"] = 1e3, 1e5
        prob["unit_cost_mat"], prob["labor_cost_rate"], prob["painting_cost_rate"] = 1.1, 1.0, 30.0
        for m_user in (0.0, 5e5):
            prob["jacket_mass_user"] = m_user
            prob.run_model()
            for comp in prob.model.system_iter(recurse=True, typ=ExplicitComponent):
                with self.subTest(comp=comp.name, m_user=m_user):
                    check_partials(comp, loose=self.LOOSE)

    def testPartialsWithTower(self):
        prob = self.problem(self.tower_options(n_dlc=2))
        self.set_steel(prob)
        self.set_tower(prob)
        prob["bay_spacing"] = [0.1, 0.55, 0.9]
        prob["tower_base_diameter"], prob["transition_piece_mass"], prob["gravity_foundation_mass"] = 6.0, 1e4, 1e3
        prob["leg_thickness"] = 0.05
        prob.run_model()
        check_partials(prob.model.perf.frame3dd, loose=self.LOOSE + ["tower_fore_aft_modes", "tower_side_side_modes"])

    def testBucklingPartials(self):
        """Each leg or brace buckles on its own, and loads above the Euler load of a brace are not safe."""
        rng = np.random.default_rng(2)
        opt = self.options(n_dlc=2)
        for load in (1.0, 300.0):
            with self.subTest(load=load):
                comp = JacketPost(modeling_options=opt)
                n = 18 + 24 + 3 + 3
                vary = lambda x, *shape: x * rng.uniform(0.9, 1.1, (n, *shape))
                x = dict(L=vary(5.0), D=vary(1.2), t=vary(0.05), A=vary(0.18), Asx=vary(0.09), Iyy=vary(0.03), J0=vary(0.06))
                x.update(E=vary(2e11), G=vary(7.7e10), sigma_y=vary(3.5e8), qdyn=load * vary(1e3, 2))
                x = {"jacket_elem_" + k: v for k, v in x.items()}
                for k, size in (("Fz", 3e6), ("Vx", 1e5), ("Vy", 1e5), ("Mxx", 5e5), ("Myy", 5e5), ("Mzz", 1e5)):
                    x["jacket_" + k] = load * size * rng.uniform(-1.0, 1.0, (n, 2))
                run_component(comp, x)
                check_partials(comp)
                alone = comp._outputs["constr_global_buckling"].copy()
                self.assertEqual(np.all(alone < 1.0), load == 1.0)
                # the other tubes do not matter
                x["jacket_elem_L"][10:] *= 2.0
                run_component(comp := JacketPost(modeling_options=opt), x)
                npt.assert_allclose(comp._outputs["constr_global_buckling"][:10], alone[:10], rtol=1e-12)

    def testStress(self):
        """Tension and compression add to the bending stress, and the torsional stress is that at the outer radius."""
        n = 18 + 24 + 3 + 3
        x = dict(L=5.0, D=1.2, t=0.05, A=0.18, Asx=0.09, Asy=0.09, Ixx=0.03, Iyy=0.03, J0=0.06)
        x.update(E=2e11, G=7.7e10, sigma_y=3.5e8)
        x = {"jacket_elem_" + k: v * np.ones(n) for k, v in x.items()}
        x["jacket_elem_qdyn"] = np.zeros((n, 2))
        for k, v in (("Fz", 3e6), ("Vx", 0.0), ("Vy", 0.0), ("Mxx", 0.0), ("Myy", 5e5), ("Mzz", 1e5)):
            x["jacket_" + k] = v * np.ones((n, 2))
        x["jacket_Fz"][:, 1] *= -1.0
        prob = run_component(JacketPost(modeling_options=self.options(n_dlc=2)), x)

        axial = 3e6 / 0.18 + 5e5 * 0.6 / 0.03
        shear = 1e5 * 0.6 / 0.06
        npt.assert_allclose(prob["comp.constr_stress"], np.sqrt(axial**2 + 3.0 * shear**2) / 3.5e8, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
