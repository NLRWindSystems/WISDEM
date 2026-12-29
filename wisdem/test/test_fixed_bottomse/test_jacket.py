import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt

#from wisdem.commonse import gravity as g
from wisdem.fixed_bottomse.jacket import JacketPost, JacketSE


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

    def testAll(self):
        modeling_options = self.options()
        prob = om.Problem(reports=False, model=JacketSE(modeling_options=modeling_options))

        prob.setup()

        prob["material_names"] = ["steel"]
        prob["E_mat"] = 1e10 * np.ones((1, 3))
        prob["G_mat"] = 1e8 * np.ones((1, 3))
        prob["rho_mat"] = 1e4
        prob["sigma_y_mat"] = 1e8

        prob.run_model()

    def problem(self, modeling_options):
        prob = om.Problem(reports=False, model=JacketSE(modeling_options=modeling_options))
        prob.setup()
        prob["material_names"] = ["steel"]
        prob["E_mat"] = 2e11 * np.ones((1, 3))
        prob["G_mat"] = 8e10 * np.ones((1, 3))
        prob["rho_mat"] = 8e3
        prob["sigma_y_mat"] = 3.5e8
        return prob

    def testCrossings(self):
        """The braces of each face cross in the middle between its legs, also if the face is normal to the x or y axis."""
        for n_legs in (3, 4):
            options = self.options()
            options["WISDEM"]["FixedBottomSE"]["n_legs"] = n_legs
            prob = self.problem(options)
            prob.run_model()
            xyz, bay = prob["jacket_nodes"], prob["bay_nodes"]
            cross = xyz[-1 - 2 * n_legs : -1].reshape((n_legs, 2, 3))
            for i in range(n_legs):
                for j in range(2):
                    n1, n2 = bay[i, j], bay[(i + 1) % n_legs, j + 1]
                    n3, n4 = bay[(i + 1) % n_legs, j], bay[i, j + 1]
                    for a, b in ((n1, n2), (n3, n4)):
                        npt.assert_allclose(np.cross(b - a, cross[i, j] - a), 0.0, atol=1e-8 * np.sum((b - a) ** 2))

    def testTransitionPiece(self):
        """The mass of the transition piece counts at the top, together with that of the turbine."""
        y = []
        for m_turb, m_trans in ((1e6, 0.0), (0.0, 1e6), (6e5, 4e5), (1e6, 1e6)):
            prob = self.problem(self.options())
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
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", JacketPost(modeling_options=self.options(n_dlc=2)), promotes=["*"])
        prob.setup()
        for k, v in x.items():
            prob[k] = v
        prob.run_model()

        axial = 3e6 / 0.18 + 5e5 * 0.6 / 0.03
        shear = 1e5 * 0.6 / 0.06
        npt.assert_allclose(prob["constr_stress"], np.sqrt(axial**2 + 3.0 * shear**2) / 3.5e8, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
