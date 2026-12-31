import unittest

import numpy as np
import numpy.testing as npt

import wisdem.floatingse.mooring as mm
from wisdem.commonse import gravity
from wisdem.glue_code.gc_WT_DataStruc import MooringProperties
from wisdem.test.test_floatingse.partials import problem


def chain(options, nodes, length, diameter=0.12, depth=200.0):
    """Inputs for equal chains."""
    n_lines, n_nodes, n_anchors = len(options["line_ends"]), len(options["node_type"]), len(options["anchors"])
    inputs = dict(water_depth=depth, rho_water=1025.0, mooring_nodes=nodes, nodes_mass=np.zeros(n_nodes), nodes_volume=np.zeros(n_nodes))
    lines = dict(unstretched_length=length, line_diameter=1.8 * diameter, line_mass_density=2e4 * diameter**2)
    lines.update(line_stiffness=8.5e10 * diameter**2, line_breaking_load=1e9 * diameter**2, line_cost_rate=500.0)
    inputs.update({k: v * np.ones(n_lines) for k, v in lines.items()})
    anchors = dict(anchor_mass=100.0, anchor_cost=10.0, anchor_max_vertical_load=1e10, anchor_max_lateral_load=1e10)
    inputs.update({k: v * np.ones(n_anchors) for k, v in anchors.items()})
    inputs.update(max_surge_fraction=0.1, survival_heel=np.deg2rad(10.0))
    return inputs


def catenary(H, w, h, EA):
    """Horizontal length, unstretched length off the seabed and top tension of a line that touches the seabed."""
    V = np.sqrt((w * h + H) ** 2 - H**2)
    for _ in range(50):  # height for this V, with stretch
        z = (np.hypot(H, V) - H) / w + V**2 / (2.0 * w * EA)
        V -= (z - h) / (V / (w * np.hypot(H, V)) + V / (w * EA))
    return H / w * np.arcsinh(V / H) + H * V / (w * EA), V / w, np.hypot(H, V)


class TestLines(unittest.TestCase):
    def testMaterials(self):
        """Lines get the properties of their own material, and custom lines do not change those of other lines."""
        materials = ["custom", "wire", "chain", "polyester", "hmpe", "custom"]
        d = 0.1 * np.arange(1.0, 7.0)
        names = MooringProperties.properties + MooringProperties.coefficients
        inputs = {k + "_coeff": (i + 1.0) * np.arange(6.0) for i, k in enumerate(names)}
        inputs.update(line_diameter_in=d, unstretched_length_in=500.0 * np.ones(6))

        def lines(materials):
            options = dict(n_lines=6, symmetric=False, line_material=materials)
            return problem(MooringProperties(mooring_init_options=options), inputs)

        p = lines(materials)
        for k in names:
            npt.assert_allclose(p[k][[0, 5]], inputs[k + "_coeff"][[0, 5]] * d[[0, 5]] ** 2)
        for i in range(1, 5):
            alone = lines([materials[i]] * 6)
            for k in names:
                self.assertEqual(p[k][i], alone[k][i])
        # Mass per volume of chain and wire is much larger than that of the ropes
        rho = p["line_mass_density"] / (np.pi / 4 * d**2)
        self.assertTrue(4e3 < rho[1] < 9e3 and 5e3 < rho[2] < 9e3 and 5e2 < rho[3] < 2e3 and 5e2 < rho[4] < 2e3)
        with self.assertRaises(ValueError):
            lines(["rope"] * 6)


class TestMooring(unittest.TestCase):
    def setUp(self):
        self.options, self.nodes = mm.symmetric_mooring(3, 6, 11.0, 10.0, 600.0, 200.0)
        self.inputs = chain(self.options, self.nodes, 640.0)

    def run_mooring(self, options=None, soil="medium clay", **change):
        return problem(mm.Mooring(options=options or self.options, gamma=1.35, soil=soil), {**self.inputs, **change})

    def testCatenary(self):
        """The forces of a line are those of the equations of a catenary on the seabed."""
        p = self.run_mooring()
        d, m, EA = p["line_diameter"][0], p["line_mass_density"][0], p["line_stiffness"][0]
        w = gravity * m - 1025.0 * 9.81 * np.pi / 4.0 * d**2
        load = p["mooring_neutral_load"]
        a = self.nodes[self.options["n_attach"], :2]
        npt.assert_allclose(load.sum(axis=0)[:2], 0.0, atol=1.0)
        # Find the horizontal force, and compare the vertical one of the two lines at a fairlead
        distance = np.linalg.norm(a - self.nodes[0, :2])
        low, high = 1e3, 1e7
        for _ in range(100):
            H = np.sqrt(low * high)
            x, s, T = catenary(H, w, 190.0, EA)
            short = x + (640.0 - s) * (1.0 + H / EA) < distance
            low, high = (H, high) if short else (low, H)
        npt.assert_allclose(-load[0, 2], 2.0 * w * s, rtol=1e-3)

    def testMotion(self):
        """The largest loads are those of the most loaded line, and the stiffness is the slope of the forces."""
        p = self.run_mooring()
        system = mm.MooringSystem({k: np.atleast_1d(p[k]) for k in mm.MooringSystem.names}, self.options)
        K = np.zeros((6, 6))
        for i, h in enumerate([1e-2] * 3 + [1e-4] * 3):
            e = h * np.eye(6)[i]
            K[:, i] = -(system.move(e) - system.move(-e)) / (2.0 * h)
        npt.assert_allclose(p["mooring_stiffness"], K, atol=1e-3 * np.abs(K).max())
        npt.assert_allclose(K[:2, :2], K[0, 0] * np.eye(2), atol=1e-3 * K[0, 0])  # symmetric lines
        self.assertGreater(p["max_surge_restoring_force"][0], 0.0)
        system.move(np.r_[20.0 * np.cos(np.pi), 0.0, np.zeros(4)])
        self.assertTrue(np.all(p["mooring_max_tension"].max() >= system.tensions() * (1.0 - 1e-9)))
        npt.assert_allclose(p["constr_axial_load"], 1.35 * p["mooring_max_tension"].max() / p["line_breaking_load"][0])
        # A larger offset has more tension
        self.assertLess(p["mooring_max_tension"].max(), self.run_mooring(max_surge_fraction=0.15)["mooring_max_tension"].max())

    def testMassCostLength(self):
        p = self.run_mooring()
        line = 640.0 * p["line_mass_density"][0]
        npt.assert_allclose(p["line_mass"], line)
        npt.assert_allclose(p["line_cost"], 640.0 * p["line_cost_rate"])
        npt.assert_allclose(p["mooring_mass"], 6 * line + 6 * 100.0)
        npt.assert_allclose(p["mooring_cost"], 6 * 640.0 * 500.0 + 6 * 10.0)
        between = np.linalg.norm(self.nodes[3, :2] - self.nodes[0, :2])
        npt.assert_allclose(p["constr_mooring_length"], 640.0 / (0.95 * (between + 190.0)))
        self.assertEqual(p["mooring_plot_matrix"].shape, (6, mm.NPTS_PLOT, 3))
        npt.assert_allclose(p["mooring_plot_matrix"][0, [0, -1]], self.nodes[[0, 3]], atol=1e-3)

    def testTaut(self):
        """Tendons: they pull the platform down in surge, and must not become slack with heel."""
        options, nodes = mm.symmetric_mooring(3, 3, 30.0, 40.0, 30.0, 200.0)
        inputs = chain(options, nodes, 158.0)
        p = problem(mm.Mooring(options=options, gamma=1.35), inputs)
        npt.assert_allclose(p["constr_mooring_length"], 158.0 / (160.0 - 1.35 * 30.0 * np.sin(np.deg2rad(10.0))))
        T = -p["mooring_neutral_load"][:, 2].sum()
        # Without vertical force from outside, the restoring force is the pull times the angle of the tendons
        x = 20.0 / 160.0
        npt.assert_allclose(p["max_surge_restoring_force"], T * x / np.sqrt(1.0 - x**2), rtol=0.03)
        self.compare_totals(p)

    def testSegments(self):
        """A chain in two pieces is the same as one, and a clump weight at the joint changes it."""
        options, nodes = mm.symmetric_mooring(3, 3, 11.0, 10.0, 600.0, 200.0)
        one = problem(mm.Mooring(options=options, gamma=1.35), chain(options, nodes, 640.0))
        pieces = dict(options, node_type=options["node_type"] + ["free"] * 3, line_ends=[(0, 6), (1, 7), (2, 8), (6, 3), (7, 4), (8, 5)])
        joints = 0.5 * (nodes[:3] + nodes[3:])
        inputs = chain(pieces, np.r_[nodes, joints], 320.0)
        two = problem(mm.Mooring(options=pieces, gamma=1.35), inputs)
        npt.assert_allclose(two["mooring_neutral_load"], one["mooring_neutral_load"], rtol=1e-3, atol=10.0)
        npt.assert_allclose(two["constr_mooring_length"], one["constr_mooring_length"])
        npt.assert_allclose(two["mooring_stiffness"][0, 0], one["mooring_stiffness"][0, 0], rtol=1e-2)
        npt.assert_allclose(two["mooring_max_tension"].max(), one["mooring_max_tension"].max(), rtol=1e-2)
        inputs["nodes_mass"] = np.r_[np.zeros(6), 3e4 * np.ones(3)]
        heavy = problem(mm.Mooring(options=pieces, gamma=1.35), inputs)
        self.assertGreater(heavy["mooring_stiffness"][0, 0], 1.02 * two["mooring_stiffness"][0, 0])

    def testUnequalLines(self):
        """Lines do not need to be symmetric: the platform feels the difference."""
        length = 640.0 * np.ones(6)
        length[:2] = 620.0
        p = self.run_mooring(unstretched_length=length)
        pull = p["mooring_neutral_load"].sum(axis=0)
        first = self.nodes[0, :2] / 11.0
        self.assertGreater(pull[:2] @ first, 1e3)
        self.assertGreater(p["mooring_max_tension"][0], 1.05 * p["mooring_max_tension"][2:].max())

    def testAnchorSizing(self):
        """All types with the soils that MoorPy knows, sized for the largest loads."""
        for kind, soils in mm.SOILS.items():
            options = dict(self.options, anchors=[kind] * 6)
            masses = []
            for soil in soils:
                p = self.run_mooring(options, soil)
                self.assertTrue(np.all(p["mooring_anchor_mass"] > 0.0) and np.all(p["mooring_anchor_cost"] > 0.0), (kind, soil))
                npt.assert_allclose(p["mooring_mass"], p["line_mass"].sum() + p["mooring_anchor_mass"].sum())
                for i in range(6):
                    expect = mm.size_anchor(kind, *p["mooring_anchor_design_load"][i], soil)
                    npt.assert_allclose((p["mooring_anchor_mass"][i], p["mooring_anchor_cost"][i]), expect)
                masses.append(p["mooring_anchor_mass"][0])
            if len(soils) > 1:
                self.assertGreater(np.ptp(masses), 0.0)
            self.assertLess(*(mm.size_anchor(kind, f * 1e6, 0.0, soils[0])[0] for f in (1.0, 2.0)))
        with self.assertRaisesRegex(ValueError, "sand"):
            self.run_mooring(dict(self.options, anchors=["suction"] * 6), "sand")
        with self.assertRaisesRegex(ValueError, "custom"):
            self.run_mooring(dict(self.options, anchors=["magic"] * 6))

    def testAnchorLoads(self):
        # A long chain lies on the seabed and does not lift the anchor
        p = self.run_mooring(dict(self.options, anchors=["drag_embedment"] * 6), max_surge_fraction=0.02, survival_heel=0.0)
        npt.assert_allclose(p["mooring_anchor_design_load"][:, 1], 0.0, atol=1e-6)
        npt.assert_allclose(p["constr_anchor_vertical"], 0.0, atol=1e-6)
        npt.assert_allclose(p["constr_anchor_lateral"], 1e10 - 1.35 * p["mooring_anchor_design_load"][:, 0])
        # A short one does, which a drag embedment anchor cannot take
        p = self.run_mooring(dict(self.options, anchors=["drag_embedment"] * 6), unstretched_length=622.0 * np.ones(6))
        self.assertTrue(np.all(p["constr_anchor_vertical"] < -1e3))
        p = self.run_mooring(unstretched_length=622.0 * np.ones(6))
        self.assertTrue(np.all(p["constr_anchor_vertical"] > 0.0))

    def testPartials(self):
        """The derivatives along changes of all inputs, against finite differences of the outputs with another step."""
        different = 640.0 + np.array([0.0, 1.0, 2.5, 2.0, 4.0, 5.0])
        for kind in ("custom", "suction"):
            for length in (640.0 * np.ones(6), different):
                p = self.run_mooring(dict(self.options, anchors=[kind] * 6), unstretched_length=length)
                self.compare_totals(p)

    def compare_totals(self, p):
        """For the same relative change of all lines, which keeps equal lines equal."""
        comp = p.model.comp
        of = [k for k in comp._var_rel_names["output"] if k != "mooring_plot_matrix"]
        wrt = [k for k in comp._var_rel_names["input"] if np.any(p[k]) and k != "mooring_nodes"]
        J = p.compute_totals(of, wrt)
        for name in wrt:
            x = p[name].copy()
            sides = []
            for sign in (1.0, -1.0):
                p[name] = x * (1.0 + sign * 3e-4)
                p.run_model()
                sides.append({k: p[k].copy() for k in of})
            p[name] = x
            for k in of:
                fd, size = (sides[0][k] - sides[1][k]).ravel() / 6e-4, np.abs(p[k]).max()
                npt.assert_allclose(J[k, name] @ x.ravel(), fd, rtol=0, atol=0.01 * np.abs(fd).max() + 1e-3 * size, err_msg=f"{k} {name}")

    def testPaths(self):
        """The lines between an anchor and the platform, also with a bridle."""
        options = dict(node_type=["vessel", "vessel", "free", "fixed"], line_ends=[(0, 2), (2, 1), (3, 2)])
        self.assertEqual(mm.line_paths(options, np.array([5.0, 4.0, 100.0])), [(1, [2, 1])])
        options["line_ends"] = [(0, 2), (2, 1), (3, 3)]
        with self.assertRaisesRegex(ValueError, "no line to the platform"):
            mm.line_paths(options, np.ones(3))


if __name__ == "__main__":
    unittest.main()
