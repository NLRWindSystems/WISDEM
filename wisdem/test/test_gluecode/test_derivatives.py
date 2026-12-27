"""Gradients of the optimizations from the derivatives of all components."""

import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

from wisdem.commonse import cnumpy
from wisdem.glue_code.gc_LoadInputs import WindTurbineOntologyPython
from wisdem.glue_code.gc_PoseOptimization import PoseOptimization
from wisdem.glue_code.gc_WT_DataStruc import Place_Webs_Caps
from wisdem.glue_code.gc_WT_InitModel import yaml2openmdao
from wisdem.glue_code.glue_code import WindPark

examples = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))), "examples"
)
CASES = {
    "tower": ("05_tower_monopile", "nrel5mw_tower.yaml", "modeling_options.yaml", "analysis_options.yaml"),
    "monopile": ("05_tower_monopile", "nrel5mw_monopile.yaml", "modeling_options_monopile.yaml", "analysis_options_monopile.yaml"),
    "spar": ("09_floating", "nrel5mw-spar_oc3.yaml", "modeling_options_noRNA_spar.yaml", "analysis_options_sparopt.yaml"),
    "semi": ("09_floating", "nrel5mw-semi_oc4.yaml", "modeling_options_noRNA_semi.yaml", "analysis_options_semiopt.yaml"),
    "jacket": ("17_jacket", "nrel5mw_jacket.yaml", "modeling_options_jacket.yaml", "analysis_options_jacket.yaml"),
    "blade": ("03_blade", "BAR_USC.yaml", "modeling_options.yaml", "analysis_options_aerostruct.yaml"),
}


def problem(case, folder, complex_step=False):
    """The model of an example, set up like in run_wisdem and run once."""
    files = [os.path.join(examples, CASES[case][0], f) for f in CASES[case][1:]]
    turbine, modeling, analysis = WindTurbineOntologyPython(*files).get_input_data()
    if case == "semi":
        analysis["merit_figure"] = "platform_mass"  # without costs of the plant
        for name in ("stress", "global_buckling", "shell_buckling"):  # of the tower, which leans with the platform
            analysis["constraints"]["tower"][name]["flag"] = True
    pose = PoseOptimization(turbine, modeling, analysis)
    p = om.Problem(model=WindPark(modeling_options=modeling, opt_options=analysis), reports=False)
    p.options["work_dir"] = folder
    p.driver = om.ScipyOptimizeDriver()
    p = pose.set_objective(p)
    p = pose.set_design_variables(p, turbine)
    p = pose.set_constraints(p)
    p.setup(mode="fwd", force_alloc_complex=complex_step)
    p.set_solver_print(level=-1)
    p = yaml2openmdao(p, modeling, turbine, analysis)
    p = pose.set_initial(p, turbine)
    p.run_model()
    return p


class TestTotalDerivatives(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def testComplexStep(self):
        """Against the complex step through the whole model, which is exact."""
        for case in ("tower", "monopile", "spar"):
            with self.subTest(case=case):
                p = problem(case, self.folder, complex_step=True)
                J = p.compute_totals()
                with cnumpy.complex_step():
                    p.model.approx_totals(method="cs", step=1e-30)
                    ref = p.compute_totals()
                self.assertEqual(J.keys(), ref.keys())
                self.assertTrue(any(np.any(v) for v in ref.values()))
                for key in ref:
                    npt.assert_allclose(J[key], ref[key], atol=1e-9 * max(np.max(np.abs(ref[key])), 1e-12), err_msg=str(key))

    def testFiniteDifferences(self):
        """Along one change of all design variables, for models with parts that only take real numbers."""
        for case, step, tol in (("semi", 1e-5, 1e-3), ("jacket", 1e-5, 1e-3), ("blade", 1e-4, 2e-2)):
            with self.subTest(case=case):
                p = problem(case, self.folder)
                part = lambda meta: slice(None) if meta["indices"] is None else meta["indices"].as_array()
                variables = {v["name"]: part(v) for v in p.model.get_design_vars().values()}
                responses = {v["name"]: part(v) for v in p.model.get_responses().values()}
                fixed = ("jointdv_0", "jointdv_1", "grid_axial_joints")  # would tilt the horizontal members of the semi
                rng = np.random.default_rng(1)
                for k, i in variables.items():  # splines through constant data have kinks, so start from a varied design
                    if not k.endswith(fixed):
                        x = p.get_val(k).copy()
                        x.reshape(-1)[i] *= rng.uniform(0.95, 1.05, x.reshape(-1)[i].shape)
                        p.set_val(k, x)
                p.run_model()
                J = p.compute_totals()
                x0 = {k: p.get_val(k).copy() for k in variables}
                dx = {k: np.zeros(v.size) for k, v in x0.items()}
                for k, i in variables.items():
                    if k.endswith(fixed):
                        continue
                    dx[k][i] = x0[k].ravel()[i] * rng.uniform(0.2, 1.0, dx[k][i].shape)

                def outputs(h):
                    for k, v in x0.items():
                        p.set_val(k, v + h * dx[k].reshape(v.shape))
                    p.run_model()
                    return {k: p.get_val(k).ravel()[i].copy() for k, i in responses.items()}

                now, up, down = outputs(0.0), outputs(step), outputs(-step)
                for of in now:
                    fd = (up[of] - down[of]) / (2 * step)
                    d = sum(J[of, k] @ dx[k][i] for k, i in variables.items())
                    size = max(np.max(np.abs(fd)), 1e-4 * np.max(np.abs(now[of])), 1e-10)
                    npt.assert_allclose(d, fd, atol=tol * size, err_msg=of)


class TestTowerOnMonopile(unittest.TestCase):
    def testModeShapes(self):
        """The tower polynomials come from the monopile and tower together, without the motion of the tower base."""
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            p = problem("monopile", folder)
            comp = p.model.wt.fixedse.monopile
            modal = comp.frame.modes(20, case=comp.options["nLC"] - 1)
        n = len(p.get_val("fixedse.tower_xyz"))
        z = comp.frame.get("xyz")[-n:, 2]
        s = (z - z[0]) / (z[-1] - z[0])
        x = np.moveaxis(modal.shapes, 2, 0)  # displacements and rotations of all modes and nodes
        for name, y, slope in (("fore_aft", x[0], x[4]), ("side_side", x[1], -x[3])):
            freq = p.get_val("fixedse." + name + "_freqs")
            coeffs = p.get_val("fixedse.tower_" + name + "_modes")
            clamped = p.get_val("towerse.tower." + name + "_freqs")
            for i in range(2):
                self.assertLess(freq[i], 0.95 * clamped[i])  # softer than a tower with a fixed base
                m = np.argmin(np.abs(modal.freq - freq[i]))
                y0, slope0 = y[m, -n], slope[m, -n]
                self.assertGreater(abs(slope0) * (z[-1] - z[0]), 0.05 * np.max(np.abs(y[m])))  # the base rotates
                bend = y[m, -n:] - y0 - slope0 * (z - z[0])
                poly = s[:, np.newaxis] ** np.arange(2, 7) @ coeffs[i]
                npt.assert_allclose(poly / np.max(np.abs(poly)), bend / bend[-1] / np.max(np.abs(bend / bend[-1])), atol=0.02)


class TestFrequencyConstraint(unittest.TestCase):
    def constraints(self, tower, fixed, name="monopile"):
        """Limits by name, for a tower on a monopile or jacket with these ranges of frequency_1 (None: no constraint)."""
        files = [os.path.join(examples, CASES[name][0], f) for f in CASES[name][1:]]
        turbine, modeling, analysis = WindTurbineOntologyPython(*files).get_input_data()
        for part, limits in (("tower", tower), (name, fixed)):
            option = analysis["constraints"][part]["frequency_1"]
            option["flag"] = limits is not None
            if limits is not None:
                option["lower_bound"], option["upper_bound"] = limits
        p = om.Problem(model=om.Group(), reports=False)
        PoseOptimization(turbine, modeling, analysis).set_constraints(p)
        return {k: (v["lower"], v["upper"]) for k, v in p.model._static_responses.items() if "frequencies" in k}

    def testRanges(self):
        """The tower and its substructure have the same frequency, and one constraint with the range that satisfies both."""
        name = "fixedse.structural_frequencies"
        for fixed in ("monopile", "jacket"):
            with self.subTest(fixed):
                self.assertEqual(self.constraints((0.13, 0.4), None, fixed), {name: (0.13, 0.4)})
                self.assertEqual(self.constraints(None, (0.1, 0.2), fixed), {name: (0.1, 0.2)})
                self.assertEqual(self.constraints((0.13, 0.4), (0.1, 0.2), fixed), {name: (0.13, 0.2)})
                with self.assertRaises(ValueError):
                    self.constraints((0.3, 0.4), (0.1, 0.2), fixed)


class TestOption(unittest.TestCase):
    def testUsesPartials(self):
        class Derived(PoseOptimization):  # as in WEIS, whose components may have no derivatives
            pass

        for cls, option, expected in (
            (PoseOptimization, "auto", True),
            (PoseOptimization, "partials", True),
            (PoseOptimization, "finite_difference", False),
            (Derived, "auto", False),
            (Derived, "partials", True),
        ):
            options = {"driver": {"optimization": {"flag": True, "derivatives": option}}}
            self.assertEqual(cls({}, {}, options).uses_partials(), expected)


class TestPlaceWebsCaps(unittest.TestCase):
    def run_model(self, distance, width):
        n = 5
        t = np.linspace(0, 2 * np.pi, 41)
        profile = np.c_[0.5 + 0.5 * np.cos(t), 0.12 * np.sin(t)]  # an ellipse of length one, thickest in the middle
        chord = np.linspace(4.0, 1.0, n)
        options = dict(n_span=n, n_webs=2, n_layers=1, n_xy=41, place_webs_caps=True)
        p = om.Problem(reports=False)
        p.model.add_subsystem("c", Place_Webs_Caps(rotorse_options=options), promotes=["*"])
        p.setup(mode="fwd")
        p["s"] = np.linspace(0, 1, n)
        p["build_web"], p["build_layer"] = [True, True], np.ones(1)
        p["coord_xy_dim"] = chord[:, None, None] * profile
        p["web_offset"] = np.outer([-0.5, 0.5], distance * chord)
        p["layer_width"] = width * chord[None, :]
        p.run_model()
        return p, chord

    def testFits(self):
        p, chord = self.run_model(0.3, 0.2)
        gap = np.diff(p["web_offset_adjusted"], axis=0)[0]
        npt.assert_allclose(gap, np.interp(p["s"], p["s"][[0, 4]], gap[[0, 4]]))  # linear along the blade
        npt.assert_allclose(gap[2], 0.3 * chord[2], rtol=0.02)
        npt.assert_allclose(p["layer_width_adjusted"][0], 0.2 * chord)

    def testDoesNotFit(self):
        """Webs further apart than the chord are moved together, without an endless loop."""
        p, chord = self.run_model(1.5, 0.2)
        x = p["coord_xy_dim"][:, :, 0]
        self.assertTrue(np.all(p["web_offset_adjusted"] >= x.min(axis=1) + 0.05 * chord - 1e-9))
        self.assertTrue(np.all(p["web_offset_adjusted"] <= x.max(axis=1) - 0.05 * chord + 1e-9))


if __name__ == "__main__":
    unittest.main()
