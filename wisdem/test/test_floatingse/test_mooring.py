import unittest

import numpy as np
import numpy.testing as npt

import wisdem.floatingse.mooring as mm
from wisdem.test.test_floatingse.partials import problem, assert_partials


class TestMooring(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}

        myones = np.ones(1)
        self.inputs["fairlead"] = 10.0 * myones
        self.inputs["fairlead_radius"] = 11.0 * myones
        self.inputs["anchor_radius"] = 250.0 * myones
        self.inputs["anchor_mass"] = 100.0 * myones
        self.inputs["anchor_cost"] = 10.0 * myones
        self.inputs["anchor_max_vertical_load"] = np.array([ 1e10 ])
        self.inputs["anchor_max_lateral_load"] = np.array([ 1e10 ])

        self.inputs["rho_water"] = np.array([ 1e3 ])
        self.inputs["water_depth"] = np.array([ 200.0 ])  # 100.0

        self.inputs["line_length"] = 0.6 * (self.inputs["water_depth"] + self.inputs["anchor_radius"]) * myones
        self.inputs["line_diameter"] = 0.1 * myones
        self.inputs["line_mass_density_coeff"] = 10.0 * myones
        self.inputs["line_stiffness_coeff"] = 2e6 * myones
        self.inputs["line_breaking_load_coeff"] = 30.0 * myones
        self.inputs["line_cost_rate_coeff"] = 40.0 * myones
        self.inputs["max_surge_fraction"] = np.array([ 0.2 ])
        self.inputs["survival_heel"] = np.array([ np.deg2rad(10.0) ])
        self.inputs["operational_heel"] = np.array([ np.deg2rad(5.0) ])

        opt = {}
        opt["n_attach"] = 3
        opt["n_anchors"] = 6
        opt["line_anchor"] = ["custom"]  # ["drag_embedment"]
        opt["line_material"] = ["custom"]  # ["chain"]

        self.mymap = mm.Mooring(options=opt, gamma=1.35)

    def testGeometry(self):
        self.mymap.compute(self.inputs, self.outputs)
        npt.assert_equal(self.outputs["constr_mooring_length"], 0.6 * 450 / (0.95 * 440))

        self.inputs["line_length"] = np.array([ 150.0 ])
        self.mymap.compute(self.inputs, self.outputs)
        npt.assert_equal(self.outputs["constr_mooring_length"], 150 / (200 - 10 - 1.35 * 11 * np.sin(np.deg2rad(10))))

    def testRunMap(self):
        self.mymap.compute(self.inputs, self.outputs)

        npt.assert_almost_equal(self.outputs["mooring_neutral_load"].sum(axis=0)[:2], 0.0, decimal=2)
        npt.assert_equal(self.outputs["mooring_neutral_load"].shape[0], 3)
        npt.assert_array_less(1.0, self.outputs["constr_axial_load"])
        npt.assert_array_less(1e3, self.outputs["max_surge_restoring_force"])

        npt.assert_almost_equal(self.outputs["operational_heel_restoring_force"][[1, 3, 5]], 0.0, 2)
        npt.assert_array_less(0.0, self.outputs["operational_heel_restoring_force"][0])
        npt.assert_array_less(1e3, np.abs(self.outputs["operational_heel_restoring_force"][2]))
        npt.assert_array_less(1e3, np.abs(self.outputs["operational_heel_restoring_force"][4]))

        npt.assert_almost_equal(self.outputs["survival_heel_restoring_force"][[1, 3, 5]], 0.0, 2)
        npt.assert_array_less(
            self.outputs["operational_heel_restoring_force"][0], self.outputs["survival_heel_restoring_force"][0]
        )
        npt.assert_array_less(1e3, np.abs(self.outputs["survival_heel_restoring_force"][2]))
        npt.assert_array_less(
            np.abs(self.outputs["operational_heel_restoring_force"][4]),
            np.abs(self.outputs["survival_heel_restoring_force"][4]),
        )

        npt.assert_almost_equal(self.outputs["mooring_mass"], 6 * 270 * 0.1 + 6 * 100)
        npt.assert_almost_equal(self.outputs["mooring_cost"], 6 * 270 * 0.4 + 6 * 10)

    def testRunMap_MoorProps(self):
        opt = {}
        opt["n_attach"] = 3
        opt["n_anchors"] = 6
        opt["line_anchor"] = ["drag_embedment"]
        opt["line_material"] = ["chain"]

        mymap = mm.Mooring(options=opt, gamma=1.35)

        mymap.compute(self.inputs, self.outputs)
                                                          # Number of lines, length, mass density
        npt.assert_almost_equal(self.outputs["mooring_mass"], 6 * 270 * 61.72839506 + 6 * 0, 3)
        chain = 6 * 270 * 159.5679012345679
        anchors = self.outputs["mooring_cost"] - chain
        npt.assert_allclose(anchors, 2518946.46, rtol=1e-4)

        # The default limits of 1e30 N are far larger than the loads, and must not hide them
        self.inputs["anchor_max_vertical_load"] = self.inputs["anchor_max_lateral_load"] = np.array([1e30])
        mymap.compute(self.inputs, self.outputs)
        npt.assert_allclose(self.outputs["mooring_cost"] - chain, anchors)

    def testPartials(self):
        """Simple formulas and finite differences, for lines with a catenary and for taut ones."""
        custom = {"n_attach": 3, "n_anchors": 3, "line_anchor": ["custom"], "line_material": ["custom"]}
        chain = {"n_attach": 3, "n_anchors": 3, "line_anchor": ["drag_embedment"], "line_material": ["chain"]}
        change = {"line_mass_density_coeff": 2e4, "line_stiffness_coeff": 9e10, "line_breaking_load_coeff": 1e9}
        self.inputs.update({k: np.array([v]) for k, v in change.items()}, line_length=np.array([360.0]))
        for opt in (custom, chain):
            p = problem(mm.Mooring(options=opt, gamma=1.35), self.inputs)
            assert_partials(p, rtol=0.02, atol=0.02, skip=["mooring_plot_matrix"])
        # Against the finite differences of OpenMDAO with other steps, forward and reverse
        for L in (360.0, 150.0):
            p = problem(mm.Mooring(options=custom, gamma=1.35), {**self.inputs, "line_length": np.array([L])})
            data = p.check_partials(out_stream=None, method="fd", form="central", step=2e-3, step_calc="rel_avg")["comp"]
            for (of, wrt), v in data.items():
                if of == "mooring_plot_matrix":
                    continue
                simple = of in ("constr_mooring_length", "line_mass", "mooring_mass", "mooring_cost")
                x, y = p.get_val(wrt), p.get_val(of)  # changes of y for a change of x by its size
                scale = np.abs(x).max() / max(np.abs(y).max(), 1e-10)
                for J in (v["J_fwd"], v["J_rev"]):
                    fd = v["J_fd"] * scale
                    tol = 1e-5 if simple else 0.02
                    npt.assert_allclose(J * scale, fd, rtol=0, atol=tol * (1 + np.abs(fd).max()), err_msg=f"{of} {wrt}")

    def testAnchorLoads(self):
        opt = {"n_attach": 3, "n_anchors": 6, "line_anchor": ["drag_embedment"], "line_material": ["chain"]}
        mymap = mm.Mooring(options=opt, gamma=1.35)
        self.inputs["survival_heel"] = np.zeros(1)
        mymap.compute(self.inputs, self.outputs)
        lateral = (1e10 - self.outputs["constr_anchor_lateral"]) / 1.35
        vertical = (1e10 - self.outputs["constr_anchor_vertical"]) / 1.35

        # Without heel all anchors carry the same load.  With the weight of the lines in water, their upward pull
        # balances the pull on the platform
        npt.assert_allclose(lateral, lateral[0], rtol=1e-4)
        npt.assert_allclose(vertical, vertical[0], rtol=1e-4)
        line = 270 * 9.81 * (61.72839506 - 1025.0 * np.pi / 4 * (0.1) ** 2)
        npt.assert_allclose(-self.outputs["mooring_neutral_load"][:, 2].sum(), vertical.sum() + 6 * line, rtol=1e-4)

        # A slack chain lies on the seabed and does not lift the anchor
        self.inputs["line_length"] = np.array([420.0])
        mymap.compute(self.inputs, self.outputs)
        npt.assert_allclose(self.outputs["constr_anchor_vertical"], 1e10)
        npt.assert_array_less(self.outputs["constr_anchor_lateral"], 1e10)


if __name__ == "__main__":
    unittest.main()
