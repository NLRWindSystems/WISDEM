import unittest

import numpy as np
import numpy.testing as npt

import wisdem.floatingse.mooring as mm
from wisdem.glue_code.gc_WT_DataStruc import MooringProperties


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
        npt.assert_almost_equal(self.outputs["line_cost"], 270 * 0.4)
        npt.assert_almost_equal(self.outputs["mooring_anchor_cost"], 10)
        npt.assert_almost_equal(self.outputs["mooring_anchor_mass"], 100)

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

    def testMaterials(self):
        """Lines get the properties of their own material, and custom lines do not change those of other lines."""
        materials = ["custom", "wire", "chain", "polyester", "custom"]
        opt = dict(n_lines=5, symmetric=False, line_material=materials)
        x, y = {}, {}
        x["line_diameter_in"], x["unstretched_length_in"] = 0.1 * np.arange(1.0, 6.0), 500.0 * np.ones(5)
        names = ["line_mass_density", "line_stiffness", "line_breaking_load", "line_cost_rate", "line_transverse_added_mass",
                 "line_tangential_added_mass", "line_transverse_drag", "line_tangential_drag"]  # fmt: skip
        for i, k in enumerate(names):
            x[k + "_coeff"], y[k] = (i + 1.0) * np.arange(5.0), np.zeros(5)
        MooringProperties(mooring_init_options=opt).compute(x, y)
        for i, k in enumerate(names):
            npt.assert_allclose(y[k][[0, 4]], x[k + "_coeff"][[0, 4]] * x["line_diameter_in"][[0, 4]] ** 2)
        # Mass per volume of chain and wire is much larger than that of polyester
        volume = np.pi / 4 * x["line_diameter_in"] ** 2
        rho = y["line_mass_density"][1:4] / volume[1:4]
        self.assertTrue(4e3 < rho[0] < 9e3 and 5e3 < rho[1] < 9e3 and 5e2 < rho[2] < 2e3)
        for i in (1, 2, 3):
            self.assertAlmostEqual(y["line_mass_density"][i], mm.library_line(materials[i], 0.1 * (i + 1))["m"])
        with self.assertRaises(ValueError):
            mm.library_line("rope", 0.1)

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
