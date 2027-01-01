"""Tests of the module RAWT in WISDEM: its fatigue check, and the whole turbine on land and on a monopile."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import openmdao.api as om
import yaml
from openmdao.utils.assert_utils import assert_check_partials

from wisdem.rawt import welds
from wisdem.glue_code.runWISDEM import run_wisdem
from wisdem.rawt.integration import TubeFatigue, bin_probabilities, load_cases

ROOT = Path(__file__).resolve().parents[3]
TURBINES = ROOT / "examples" / "02_reference_turbines"
OPTIONS = dict(wind_speeds=[6.0, 11.0, 18.0], turbulence="", wave_heights=[], wave_periods=[], wave_peak_factor=0.0, extreme_cases=[])


class Nodes:
    """One pile and two tower sections, each of two parts."""

    n_full, nodes, foot = 7, np.array([0, 2, 4, 6]), 1


def fatigue(**options):
    p = om.Problem()
    p.model.add_subsystem("c", TubeFatigue(layout=Nodes(), speeds=[6.0, 11.0, 18.0], n_case=4, **options), promotes=["*"])
    p.setup(force_alloc_complex=True)
    p["outer_diameter"] = np.linspace(8.0, 5.0, 7)
    p["thickness"] = np.repeat([0.06, 0.03, 0.02], 2)
    p["z"] = [-30.0, -15.0, 5.0, 25.0, 45.0, 65.0, 80.0]
    p["moment_spectral"] = (1e7 * (2 + np.cos(np.arange(6 * 4 * 2))).reshape(6, 4, 2, 1)) ** 2 * [1.0, 0.3, 0.15, 0.12]
    p["V_mean"] = 8.5
    p.run_model()
    return p


class TestParts(unittest.TestCase):
    def test_probabilities(self):
        speeds = np.arange(3.5, 25.0, 1.0)
        p = bin_probabilities(speeds, 3.0, 25.0, 8.5, 2.0)
        scale = 8.5 / 0.886226925
        self.assertAlmostEqual(p.sum(), np.exp(-((3 / scale) ** 2)) - np.exp(-((25 / scale) ** 2)), 9)
        density = 2 * speeds / scale**2 * np.exp(-((speeds / scale) ** 2))
        np.testing.assert_allclose(p, density, rtol=0.02)

    def test_load_cases(self):
        extreme = [dict(wind_speed=40.0, turbulence=0.11, status="parked", wave_height=9.0, wave_period=13.0)]
        cases, n = load_cases({**OPTIONS, "extreme_cases": extreme}, "B", True)
        self.assertEqual((n, len(cases)), (3, 4))
        self.assertEqual([c.wind_speed for c in cases], [6.0, 11.0, 18.0, 40.0])
        self.assertAlmostEqual(cases[3].waves[0].height, 9.0)
        self.assertFalse(load_cases(OPTIONS, "B", False)[0][0].waves)
        with self.assertRaises(ValueError):
            load_cases({**OPTIONS, "wind_speeds": [8.0, 6.0]}, "B", False)
        with self.assertRaises(ValueError):
            load_cases({**OPTIONS, "wave_heights": [1.0]}, "B", True)

    def test_fatigue_by_hand(self):
        p = fatigue(gamma=1.1)
        share = bin_probabilities([6.0, 11.0, 18.0], 3.0, 25.0, 8.5, 2.0)
        z, D, t, seconds = p["z"], p["outer_diameter"], p["thickness"], share * p["lifetime"][0] * 365.25 * 86400
        kink = lambda i: 0.5 * ((D[i + 1] - D[i]) / (z[i + 1] - z[i]) - (D[i] - D[i - 1]) / (z[i] - z[i - 1]))
        # Lower end of the pile, upper end of it with the flange of the tower, and both sides of the weld in the tower: 60, 30 and 20 mm
        for row, node, wall, other, where in ((0, 0, 0, 0, "seawater"), (3, 2, 0, 0, "air"), (4, 4, 2, 4, "air"), (2, 4, 4, 2, "air")):
            curve = welds.Curve.dnv("D", where)
            I = np.pi / 64 * (D[node] ** 4 - (D[node] - 2 * t[wall]) ** 4)
            peak = welds.wall_factor(D[node], t[wall], t[other]) + welds.cone_factor(D[node], t[wall], t[other], kink(4) if node == 4 else 0.0) - 1.0
            factor = 1.1 * max(t[wall] / 0.025, 1.0) ** 0.2 * peak * D[node] / 2 / I
            np.testing.assert_allclose(p["stress_factor"][row], factor)
            damage = lambda u: np.sum(seconds * curve.damage(p["moment_spectral"][node, :3, 1].T * (factor / u) ** 2))
            np.testing.assert_allclose(p["damage"][row, 1], damage(1.0), rtol=1e-10)
            np.testing.assert_allclose(damage(p["constr_fatigue"][row, 1]), 1.0, rtol=1e-9)
        self.assertGreater(p["stress_factor"][2] * 1.5, p["stress_factor"][4])
        # steel without protection fails earlier, and land has no water
        self.assertGreater(fatigue(water="corrosion")["damage"][0, 0], fatigue()["damage"][0, 0])
        self.assertLess(fatigue(water=None)["damage"][0, 0], fatigue()["damage"][0, 0])

    def test_fatigue_partials(self):
        """Against central differences, since incomplete gamma functions take no complex numbers.  Pairs that are not declared must be zero."""
        for options in ({}, dict(weld_class="C1", water="corrosion", misalignment=0.1)):
            p = fatigue(**options)
            p["outer_diameter"] = [8.0, 8.0, 7.9, 7.0, 6.2, 5.8, 5.0]
            p.run_model()
            data = p.check_partials(method="fd", form="central", step=1e-5, step_calc="rel_avg", compact_print=True, out_stream=None)
            for (of, wrt), x in data["c"].items():
                size = np.abs(x["J_fd"]).max()
                np.testing.assert_allclose(x.get("J_fwd", 0.0) + 0.0 * x["J_fd"], x["J_fd"], atol=1e-5 * size + 1e-30, err_msg=of + " " + wrt)
        p["moment_spectral"][2] = 0.0  # no load, as below the sea floor
        p.run_model()
        J = p.compute_totals(["constr_fatigue", "damage"], ["moment_spectral", "thickness"])
        self.assertTrue(np.all(p["constr_fatigue"][[1, 3]] == 0.0))
        self.assertTrue(all(np.all(np.isfinite(x)) for x in J.values()))

    def test_same_as_rawt(self):
        """The method is a copy of the repository RAWT, which stays its source.  Skipped if that is not next to WISDEM."""
        source = ROOT.parent / "RAWT" / "rawt"
        if not (source / "fixed.py").is_file():
            self.skipTest("no folder RAWT next to WISDEM")
        here = ROOT / "wisdem" / "rawt"
        names = lambda folder: {str(x.relative_to(folder)) for x in folder.rglob("*.py")}
        self.assertEqual(names(here) - {"integration.py"}, names(source))
        for name in sorted(names(source)):
            self.assertEqual((here / name).read_text(), (source / name).read_text(), name)


def turbine(name, options, folder, analysis=None, **rawt):
    """Results of a reference turbine with the module RAWT."""
    with open(TURBINES / options) as f:
        modeling = yaml.safe_load(f)
    modeling["General"]["verbosity"] = False
    modeling["WISDEM"]["RAWT"] = {"flag": True, "wind_speeds": [8.0, 14.0], **rawt}
    modeling["WISDEM"]["RotorSE"].update(n_aoa=60, n_span=20)
    analysis = dict(analysis or {}, general={"folder_output": folder, "fname_output": "out"})
    files = [os.path.join(folder, x) for x in ("modeling.yaml", "analysis.yaml")]
    for file, x in zip(files, (modeling, analysis)):
        with open(file, "w") as f:
            yaml.safe_dump(x, f)
    # the design variables without an optimization, and without the long simulation of operation and maintenance
    with mock.patch.object(om.Problem, "run_driver", om.Problem.run_model), mock.patch.dict(os.environ, {"WISDEM_SKIP_OPEX": "1"}):
        return run_wisdem(str(TURBINES / name), *files)[0]


def design(part, bounds):
    return {k: {"flag": True, "lower_bound": a, "upper_bound": b} for k, (a, b) in zip(("outer_diameter", "layer_thickness"), bounds)}


class TestTurbines(unittest.TestCase):
    def derivatives(self, p, names, of, tol):
        """Derivatives along one direction, against central differences."""
        J = p.compute_totals(of=of, wrt=list(names), driver_scaling=False)
        cons = {c["name"]: c for c in p.model.get_constraints().values()}

        def results():
            p.run_model()
            return {o: p[o].ravel()[cons[o]["indices"]()] if cons[o]["indices"] is not None else p[o].ravel().copy() for o in of}

        for name in names:
            x = p[name].copy()
            index = [v["indices"] for v in p.model.get_design_vars().values() if v["name"] == name][0]
            at = np.arange(x.size) if index is None else index()
            d = np.zeros(x.size)
            d[at] = x.ravel()[at] * (1 + 0.3 * np.cos(np.arange(len(at))))
            h, y = 1e-4, []
            for sign in (1, -1):
                p[name] = x + sign * h * d.reshape(x.shape)
                y.append(results())
            p[name] = x
            for o in of:
                fd = (y[0][o] - y[1][o]) / (2 * h)
                np.testing.assert_allclose(J[o, name] @ d[at], fd, atol=tol * np.abs(fd).max(), rtol=0, err_msg=o + " " + name)

    def test_land(self):
        constraints = {"tower": {k: {"flag": True} for k in ("fatigue", "dynamic_stress", "dynamic_global_buckling", "dynamic_shell_buckling", "nacelle_acceleration")},
                       "drivetrain": {"rotor_overspeed": {"flag": True, "upper_bound": 1.3}}}  # fmt: skip
        analysis = {"design_variables": {"tower": design("tower", ((2.0, 10.0), (0.005, 0.1)))}, "constraints": constraints, "merit_figure": "tower_mass",
                    "driver": {"optimization": {"flag": True}}}  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            p = turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, analysis)
            # the same tower as in TowerSE
            a = p.model.wt.rawt.loads._state[1]
            np.testing.assert_allclose(p["rawt.frequencies"][:2], p["towerse.tower.structural_frequencies"][:2], rtol=0.01)
            np.testing.assert_allclose(a.turbine.members[0].mass(), p["towerse.tower_mass"][0], rtol=1e-3)
            # aerodynamic power in rated operation is that of RotorSE
            np.testing.assert_allclose(a.operations[1].power, np.max(p["rotorse.rp.powercurve.P_aero"]), rtol=0.01)
            # the axial force is the weight above, downwards
            weight = 9.80665 * (p["towerse.tower_mass"][0] + p["drivese.rna_mass"][0])
            np.testing.assert_allclose(p["rawt.loads.cylinder_Fz"][0, 0], -weight, rtol=0.03)
            self.assertTrue(0.3 < p["rawt.constr_fatigue"].max() < 1.5)
            self.assertTrue(np.all(p["rawt.overspeed"] > 0.5))
            of = ["rawt.constr_fatigue", "rawt.constr_stress", "rawt.constr_shell_buckling", "rawt.constr_global_buckling", "rawt.acceleration", "rawt.overspeed"]
            self.derivatives(p, ["tower.layer_thickness"], of, 1e-4)
            self.derivatives(p, ["tower.diameter"], of[:4], 0.05)  # the change of the shadow on the rotor is left out

    def test_monopile(self):
        """Constraints for the pile alone, and derivatives for the pile and for the blade, which needs finite differences."""
        constraints = {"monopile": {k: {"flag": True} for k in ("fatigue", "dynamic_stress", "dynamic_shell_buckling")}}
        blade = {"aero_shape": {"chord": {"flag": True, "n_opt": 4, "index_start": 1, "index_end": 3}}}
        analysis = {"design_variables": {"monopile": design("monopile", ((5.0, 12.0), (0.005, 0.2))), "blade": blade}, "constraints": constraints,
                    "merit_figure": "structural_mass", "driver": {"optimization": {"flag": True}}}  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            p = turbine("IEA-15-240-RWT.yaml", "modeling_options_iea15.yaml", folder, analysis, wind_speeds=[11.0])
            np.testing.assert_allclose(p["rawt.frequencies"][:2], p["fixedse.structural_frequencies"][:2], rtol=0.01)
            z, foot = p["rawt.z"], p["tower.ref_axis"][0, 2]
            sections = {c["name"]: len(c["indices"]()) for c in p.model.get_constraints().values()}
            self.assertEqual(sections["rawt.constr_stress"], np.sum(z[:-1] < foot - 1e-6))
            of = list(sections)
            self.derivatives(p, ["monopile.layer_thickness", "blade.opt_var.chord_opt"], of, 2e-3)

    def test_wrong_use(self):
        """RAWT needs the forward mode, and modules for the rotor and nacelle."""
        with tempfile.TemporaryDirectory() as folder:
            p = turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, wind_speeds=[10.0])
            loads = p.model.wt.rawt.loads
            with self.assertRaises(NotImplementedError):
                loads.compute_jacvec_product(loads._inputs, {}, {}, "rev")

    def test_option_off(self):
        """Constraints with these loads need the module."""
        analysis = {"constraints": {"tower": {"fatigue": {"flag": True}}}, "driver": {"optimization": {"flag": True}}, "merit_figure": "tower_mass",
                    "design_variables": {"tower": design("tower", ((2.0, 10.0), (0.005, 0.1)))}}  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "RAWT"):
                turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, analysis, flag=False)
