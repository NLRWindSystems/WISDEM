"""Tests of the module RAWT in WISDEM: its fatigue check, and the whole turbine on land and on a monopile."""

import os
import logging
import tempfile
import unittest
import contextlib
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import openmdao.api as om
import yaml
from openmdao.utils.assert_utils import assert_check_partials

from wisdem.rawt import welds
from wisdem.rawt.wisdem import blade_factors, strain_factors
from wisdem.glue_code.runWISDEM import run_wisdem
from wisdem.drivetrainse.load_factors import LoadFactors
from wisdem.rawt.integration import RotorPartFatigue, TubeFatigue, bin_probabilities, load_cases
from wisdem.rawt.platform import PlatformMember
from wisdem.rawt.platform_inputs import PlatformLimits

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

    def parts(self):
        """Two laminates at three places, and a shaft and bedplate with four."""
        p = om.Problem()
        o = dict(laminates=[(0.012, 0.009, 10.0), (0.014, 0.011, 9.0)], n_section=3, gamma_mean=2.2, gamma_range=1.5, classes=dict(shaft="C", bedplate="D"))
        p.model.add_subsystem("c", RotorPartFatigue(speeds=[6.0, 11.0, 18.0], n_case=4, n_place=dict(shaft=4, bedplate=4), gamma=1.2, **o), promotes=["*"])
        p.setup()
        wave = lambda *n: 1 + 0.4 * np.cos(np.arange(np.prod(n))).reshape(n)
        p["blade_del"], p["blade_mean"] = 1.2e-3 * wave(4, 2, 3), 6e-4 * (wave(4, 2, 3) * np.array([1, -1, 1]))
        p["shaft_del"] = 1e6 * wave(4, 2, 4) * np.array([10.0, 30.0, 60.0, 200.0])
        p["bedplate_del"] = 0.7 * p["shaft_del"][:, :, ::-1]
        p["V_mean"] = 8.5
        p.run_model()
        return p

    def test_rotor_parts_by_hand(self):
        p = self.parts()
        seconds = bin_probabilities([6.0, 11.0, 18.0], 3.0, 25.0, 8.5, 2.0) * p["lifetime"][0] * 365.25 * 86400
        # with the ranges over the result the damage is 1, for the mean strain as it is
        for i, (T, C, m) in enumerate(((0.012, 0.009, 10.0), (0.014, 0.011, 9.0))):
            R, M = p["blade_del"][:3, i] * 1.5 / p["constr_blade_fatigue"][i], p["blade_mean"][:3, i] * 2.2
            cycles = ((T + C - np.abs(2 * M - T + C)) / R) ** m
            np.testing.assert_allclose(np.sum(seconds[:, None] / cycles, axis=0), 1.0, rtol=1e-10)
        curve = welds.Curve.dnv("C", "air")
        x = p["shaft_del"][:3] * 1.2 / p["constr_shaft_fatigue"]
        each = [np.sum(seconds[:, None] * x[:, k] ** m / a, axis=0) for k, (a, m) in enumerate(((curve.a1, curve.m1), (curve.a2, curve.m2)))]
        np.testing.assert_allclose(np.minimum(*each), 1.0, rtol=1e-10)

    def test_rotor_parts_partials(self):
        p = self.parts()
        data = p.check_partials(method="fd", form="central", step=1e-5, step_calc="rel_avg", compact_print=True, out_stream=None)
        for (of, wrt), x in data["c"].items():
            np.testing.assert_allclose(x.get("J_fwd", 0.0) + 0.0 * x["J_fd"], x["J_fd"], atol=1e-5 * np.abs(x["J_fd"]).max() + 1e-30, err_msg=of + " " + wrt)

    def test_platform_limits(self):
        p = om.Problem()
        p.model.add_subsystem("c", PlatformLimits(n_lines=2, parked=[False, False, True], gamma=1.35), promotes=["*"])
        p.setup(force_alloc_complex=True)
        p["platform_max"] = np.array([[12.0, 5.0, 1.0, 0.03, 0.04, 0.1], [3.0, 4.0, 0.5, 0.0, 0.1, 0.1], [20.0, 0.0, 2.0, 0.06, 0.08, 0.1]])
        p["tension_max"] = np.array([[4e6, 2e6], [3e6, 3e6], [9e6, 1e6]])
        p["line_breaking_load"], p["water_depth"], p["max_surge_fraction"], p["operational_heel"], p["survival_heel"] = [2e7, 1e7], 200.0, 0.1, 0.1, 0.2
        p.run_model()
        np.testing.assert_allclose(p["platform_offset"], [13.0, 5.0, 20.0])
        np.testing.assert_allclose(p["platform_heel"], np.degrees([0.05, 0.1, 0.1]))
        np.testing.assert_allclose(p["constr_platform_offset"], [0.65, 0.25, 1.0])
        np.testing.assert_allclose(p["constr_platform_heel"], [0.5, 1.0, 0.5])
        np.testing.assert_allclose(p["constr_mooring_tension"][2], 1.35 * np.array([0.45, 0.1]))
        assert_check_partials(p.check_partials(method="cs", compact_print=True, out_stream=None))

    def test_same_as_rawt(self):
        """The method is a copy of the repository RAWT, which stays its source.  Skipped if that is not next to WISDEM."""
        source = ROOT.parent / "RAWT" / "rawt"
        if not (source / "fixed.py").is_file():
            self.skipTest("no folder RAWT next to WISDEM")
        here = ROOT / "wisdem" / "rawt"
        names = lambda folder: {str(x.relative_to(folder)) for x in folder.rglob("*.py")}
        self.assertEqual(names(here) - {"integration.py", "platform_inputs.py"}, names(source))
        for name in sorted(names(source)):
            self.assertEqual((here / name).read_text(), (source / name).read_text(), name)


@contextlib.contextmanager
def run_folder():
    """A temporary folder for a run.  Windows deletes no open files, so that the log file of WISDEM has to be closed first."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            yield folder
        finally:
            logger = logging.getLogger("wisdem/weis")
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)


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
        with run_folder() as folder:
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
        with run_folder() as folder:
            p = turbine("IEA-15-240-RWT.yaml", "modeling_options_iea15.yaml", folder, analysis, wind_speeds=[11.0])
            np.testing.assert_allclose(p["rawt.frequencies"][:2], p["fixedse.structural_frequencies"][:2], rtol=0.01)
            z, foot = p["rawt.z"], p["tower.ref_axis"][0, 2]
            sections = {c["name"]: len(c["indices"]()) for c in p.model.get_constraints().values()}
            self.assertEqual(sections["rawt.constr_stress"], np.sum(z[:-1] < foot - 1e-6))
            of = list(sections)
            self.derivatives(p, ["monopile.layer_thickness", "blade.opt_var.chord_opt"], of, 2e-3)

    def test_floating(self):
        """Mass, water and periods as in FloatingSE, and derivatives for tower, platform and moorings."""
        flag = {"flag": True}
        constraints = {"tower": {"fatigue": flag}, "floating": {k: flag for k in ("dynamic_offset", "dynamic_heel", "dynamic_mooring_tension")}}
        columns = {"names": ["column1", "column2", "column3"], "flag": True, "diameter": {"lower_bound": 5.0, "upper_bound": 20.0, "constant": True}}
        variables = {"tower": {k: v for k, v in design("tower", ((2.0, 10.0), (0.005, 0.1))).items() if k == "layer_thickness"}, "floating": {"members": {"groups": [columns]}},
                     "mooring": {"line_length": {"flag": True, "lower_bound": 100.0, "upper_bound": 1000.0}}}  # fmt: skip
        analysis = {"design_variables": variables, "constraints": constraints, "merit_figure": "structural_mass", "driver": {"optimization": flag}}
        files = [str(Path("..") / "09_floating" / x) for x in ("IEA-15-240-RWT_VolturnUS-S.yaml", "modeling_options.yaml")]
        with run_folder() as folder:
            p = turbine(*files, folder, analysis, wind_speeds=[14.0], strip_length=5.0, multiples=1)
            loads = p.model.wt.rawt.loads
            a = loads._state[1]
            for member, name in zip(a.members, loads.platform.names):
                sea = [b for b in member.ballast if b[2] == 1025.0]  # variable, which FloatingSE adds for the whole platform
                empty = PlatformMember(member, a.turbine.site).mass() - PlatformMember(replace(member, ballast=sea), a.turbine.site).mass() + PlatformMember(
                    replace(member, ballast=[]), a.turbine.site).mass()  # fmt: skip
                np.testing.assert_allclose(empty, p[f"floatingse.{name}.total_mass"][0], rtol=1e-3)
            np.testing.assert_allclose(a.platform.volume[0], p["floatingse.platform_displacement"][0], rtol=1e-6)
            np.testing.assert_allclose(a.platform.mass + p["floating.transition_piece_mass"][0], p["floatingse.platform_mass"][0], rtol=1e-3)
            np.testing.assert_allclose(1 / p["rawt.frequencies"][[0, 5]], p["floatingse.rigid_body_periods"][[0, 2]], rtol=0.01)  # surge, and heave
            np.testing.assert_allclose(1 / p["rawt.frequencies"][3], p["floatingse.pitch_period"][0], rtol=0.04)
            # the controller is tuned as that of the model in OpenFAST
            np.testing.assert_allclose(a.turbine.control.float_kp, -9.198, rtol=0.05)
            self.assertTrue(np.all(p["rawt.loads.tension_max"] > p["rawt.loads.tension_mean"]) and p["rawt.loads.tension_mean"].min() > 1e6)
            self.assertTrue(0.3 < p["rawt.constr_platform_heel"][0] < 0.8 and 0.5 < p["rawt.constr_platform_offset"][0] < 1.2)
            self.assertTrue(0.1 < p["rawt.constr_mooring_tension"].max() < 0.4)
            of = ["rawt.constr_fatigue", "rawt.constr_platform_offset", "rawt.constr_platform_heel", "rawt.constr_mooring_tension"]
            names = [v["name"] for v in p.model.get_design_vars().values()]
            self.assertEqual(len(names), 3)
            self.derivatives(p, names, of, 5e-3)

    def check_load_factors(self, p):
        """Stresses for loads at the hub, against the static stresses of DriveSE without any weight."""
        now = next(p.model.system_iter(typ=LoadFactors, recurse=True))
        c = LoadFactors(**{k: now.options[k] for k in ("modeling_options", "direct_drive")})  # without size effect
        q = om.Problem()
        q.model.add_subsystem("c", c, promotes=["*"])
        q.setup()
        for k in c.names:
            q[k] = now._inputs[k]
        q["tilt"] = 0.0
        q.run_model()
        lss = c.inner.model.lss
        for k, M in ((4, 1e5), (5, 1e5), (2, 0.0)):  # moments about y and z, and the force along z, minus the stress by the weight
            f = q["lss_load2stress"][..., k] * 1e5
            size = np.hypot(f[:, 1], f[:, 2]).reshape(-1, 2).max(axis=1)
            model, tube, _ = lss.model(lss._inputs, True)
            e = model.static(k).end_forces - model.static(6).end_forces  # both ends
            moment = np.maximum(np.hypot(e[:, 4], e[:, 5]), np.hypot(e[:, 10], e[:, 11]))
            used = size > 0
            self.assertGreater(used.sum(), 1)
            np.testing.assert_allclose(size[used], (moment / tube.S)[used], rtol=1e-3)
        self.assertTrue(np.all(np.abs(p["drivese.bedplate_load2stress"]).max(axis=0) >= np.abs(now._now["bedplate_load2stress"]).max(axis=0)))

    def test_blade_and_drivetrain(self):
        """Fatigue of blades, shaft and bedplate and the deflection of the tip, with derivatives for a spar cap and for the shaft."""
        flag = {"flag": True}
        constraints = {"blade": {"fatigue": flag, "dynamic_tip_deflection": {"flag": True, "margin": 1.3}}, "drivetrain": {"lss_fatigue": flag, "bedplate_fatigue": flag}}
        variables = {"blade": {"structure": [{"layer_name": "Spar_Cap_SS", "n_opt": 4, "index_start": 1, "index_end": 3, "max_decrease": 0.5, "max_increase": 1.5}]},
                     "drivetrain": {"lss_diameter": {"flag": True, "lower_bound": 0.5, "upper_bound": 6.0},
                                    "bedplate_flange_thickness": {"flag": True, "lower_bound": 0.01, "upper_bound": 0.2}}}  # fmt: skip
        analysis = {"design_variables": variables, "constraints": constraints, "merit_figure": "blade_mass", "driver": {"optimization": {"flag": True}}}
        with run_folder() as folder:
            p = turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, analysis, wind_speeds=[10.0], blade_fatigue=True, drivetrain_fatigue=True,
                        blade_shapes=2, multiples=2, blade_sections=[0.0, 0.2, 0.5])  # fmt: skip
            loads = p.model.wt.rawt.loads
            # the strains are those of RotorSE
            x = loads._inputs
            f = strain_factors(x["xu_spar"], x["yu_spar"], x["EA"], x["EI11"], x["EI22"], x["alpha"])
            E = x["EA"][0] / p["rotorse.A"][0]
            np.testing.assert_allclose(E * f[0], blade_factors(p["rotorse.rs.strains.axial_root_sparU_load2stress"]), rtol=1e-10)
            # spar caps: pressure on the suction side, tension on the other one
            self.assertTrue(np.all(p["rawt.loads.blade_mean"][0, 0, 1:] < 0) and np.all(p["rawt.loads.blade_mean"][0, 1, 1:] > 0))
            self.assertTrue(0.2 < p["rawt.constr_blade_fatigue"][:, 1:].max() < 2.0)
            # the clearance is that of the static check, with another margin
            ratio = lambda a: p[a + "_ratio"][0] / p[{"rawt.tip_deflection": "rawt.tip_deflection", "tcons.tip_deflection": "rotorse.rs.tip_pos.tip_deflection"}[a]][0]
            np.testing.assert_allclose(ratio("rawt.tip_deflection") / ratio("tcons.tip_deflection"), 1.3 / 1.4175, rtol=1e-6)
            self.check_load_factors(p)
            of = ["rawt.constr_blade_fatigue", "rawt.tip_deflection_ratio", "rawt.constr_shaft_fatigue", "rawt.constr_bedplate_fatigue"]
            self.derivatives(p, ["blade.opt_var.layer_2_opt"], of[:2], 3e-3)
            self.derivatives(p, ["drivetrain.lss_diameter"], of[2:3], 3e-3)
            self.derivatives(p, ["drivetrain.bedplate_flange_thickness"], of[3:], 0.03)  # the change of the mass on the tower is left out

    def test_missing_options(self):
        """Constraints that need an option of the module, and an option that needs flexible blades."""
        base = {"merit_figure": "blade_mass", "driver": {"optimization": {"flag": True}},
                "design_variables": {"drivetrain": {"lss_diameter": {"flag": True, "lower_bound": 0.5, "upper_bound": 6.0}}}}  # fmt: skip
        with run_folder() as folder:
            run = lambda part, k, **o: turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, {**base, "constraints": {part: {k: {"flag": True}}}}, **o)
            with self.assertRaisesRegex(ValueError, "drivetrain_fatigue"):
                run("drivetrain", "lss_fatigue")
            with self.assertRaisesRegex(ValueError, "blade_shapes"):
                run("blade", "fatigue", blade_fatigue=True)

    def test_wrong_use(self):
        """RAWT needs the forward mode, and modules for the rotor and nacelle."""
        with run_folder() as folder:
            p = turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, wind_speeds=[10.0])
            loads = p.model.wt.rawt.loads
            with self.assertRaises(NotImplementedError):
                loads.compute_jacvec_product(loads._inputs, {}, {}, "rev")

    def test_option_off(self):
        """Constraints with these loads need the module."""
        analysis = {"constraints": {"tower": {"fatigue": {"flag": True}}}, "driver": {"optimization": {"flag": True}}, "merit_figure": "tower_mass",
                    "design_variables": {"tower": design("tower", ((2.0, 10.0), (0.005, 0.1)))}}  # fmt: skip
        with run_folder() as folder:
            with self.assertRaisesRegex(ValueError, "RAWT"):
                turbine("IEA-3p4-130-RWT.yaml", "modeling_options_iea3p4.yaml", folder, analysis, flag=False)
