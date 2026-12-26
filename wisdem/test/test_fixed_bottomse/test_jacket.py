import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

from wisdem.commonse import gravity as g
from wisdem.commonse.component import ExplicitComponent
from wisdem.fixed_bottomse.jacket import JacketPost, JacketSE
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
                    check_partials(comp, loose=["f1", "f2", "structural_frequencies"])  # f1 and f2 are nearly the same

    def testBucklingPartials(self):
        """The critical stress for global buckling depends on all elements, or only on their yield stress if it is at its lower bound."""
        rng = np.random.default_rng(2)
        opt = self.options(n_dlc=2)
        for load, free in ((1.0, True), (300.0, False)):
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
                check, (Fz, M, hoop, shear) = comp._checks(comp._inputs)[1:]
                by_util = comp._critical_stress(check, check.axial_stresses(Fz[:, 0], M[:, 0])[1], hoop[:, 0], shear[:, 0])[3]
                self.assertEqual(by_util is not None, free)
                check_partials(comp)


if __name__ == "__main__":
    unittest.main()
