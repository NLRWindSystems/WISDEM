"""Interface of WOMBAT, and its failures by fatigue from RAWT."""

import contextlib
import io
import unittest
from copy import deepcopy

import numpy as np
import numpy.testing as npt
import openmdao.api as om
from scipy.stats import norm

from wisdem.orbit.orbit_api import Orbit
from wisdem.wombat.fatigue_failures import PARTS, FatigueFailures, add_fatigue_failures
from wisdem.wombat.wombat_api import FAILURES, Wombat, WombatWisdem


class TestFatigueFailures(unittest.TestCase):
    def component(self, shapes, **options):
        p = om.Problem(reports=False)
        p.model.add_subsystem("f", FatigueFailures(shapes=shapes, **options), promotes=["*"])
        p.setup(force_alloc_complex=True)
        return p

    def testProbability(self):
        """Against a simulation with the distributions of DNVGL-RP-C203, section 9.1: cycles in tests, Miner's rule, and the normally distributed stress."""
        rng, n = np.random.default_rng(1), 1000000
        p = self.component({"tower": 1})
        for D in (0.5, 1.0, 2.0, 3.0):
            p.set_val("damage_tower", D)
            p.run_model()
            miner = np.exp(np.sqrt(np.log(1 + 0.3**2)) * rng.normal(size=n))
            stress = np.maximum(1 + 0.15 * rng.normal(size=n), 0)
            fails = D * stress**5 > miner * 10 ** (0.2 * (2 + rng.normal(size=n)))
            npt.assert_allclose(p.get_val("probability_tower")[0], fails.mean(), rtol=0.25)

    def testScatterOfTestsOnly(self):
        """The S-N curve itself has a probability of failure of 2.3%, and 50% two standard deviations above."""
        f = self.component({"shaft": 1}, stress_uncertainty=0.0).model.f
        scale, shape = f.distribution("shaft")
        deviation = np.sqrt((0.2 * np.log(10)) ** 2 + np.log(1.09))
        median = 10**0.4
        for z in (-2, 0):
            npt.assert_allclose(1 - np.exp(-((median * np.exp(z * deviation) / scale) ** shape)), norm.cdf(z), rtol=1e-12)

    def testPartials(self):
        p = self.component({"tower": 6, "monopile": 4, "blade": (2, 3)}, slopes={"blade": 9.0})
        rng = np.random.default_rng(0)
        for k, n in (("tower", 6), ("monopile", 4), ("blade", (2, 3))):
            p.set_val("damage_" + k, rng.uniform(0.1, 2.0, n))
        p.run_model()
        J = p.check_partials(out_stream=None, method="fd", form="central", step_calc="rel_element")
        for k, x in J["f"].items():
            npt.assert_allclose(x["J_fwd"], x["J_fd"], rtol=1e-5, atol=1e-8, err_msg=str(k))

    def testWeakPart(self):
        p = self.component({"tower": 1, "shaft": 2})
        p.set_val("damage_tower", 0.3)
        p.set_val("damage_shaft", [0.1, 50.0])
        with self.assertWarnsRegex(UserWarning, "lifetime: shaft\\."):
            p.run_model()

    def testIntactPart(self):
        """No damage gives a failure that practically never comes, and no error."""
        p = self.component({"tower": 3})
        p.set_val("tower_cost", 1e6)
        p.run_model()
        x = p.get_val("failures")["tower"]
        self.assertGreater(x["scale"], 1e6)
        self.assertLess(p.get_val("probability_tower")[0], 1e-6)
        self.assertEqual(x["materials"], 1e6)


class TestInterface(unittest.TestCase):
    def config(self, scenario, failures={}, **values):
        """Configuration of WOMBAT for some inputs."""
        p = om.Problem(reports=False)
        p.model.add_subsystem("bos", Orbit(floating=scenario == "osw-floating"))
        p.model.add_subsystem("wombat", Wombat(scenario=scenario))
        p.model.connect("bos.layout", "wombat.layout")
        p.model.connect("bos.capacity", "wombat.project_capacity")
        p.model.set_input_defaults("wombat.years", 5)
        p.setup()
        p.set_val("bos.number_of_turbines", 12)
        p.set_val("bos.turbine_rating", 15.0)
        p.set_val("wombat.turbine_capacity", 15.0, units="MW")
        p.set_val("wombat.turbine_capex_kw", 1500.0)
        p.set_val("wombat.fatigue_failures", failures)
        for k, v in values.items():
            p.set_val("wombat." + k, v)
        seen, compile_inputs = [], WombatWisdem.compile_inputs

        def keep(self, *args):
            seen.append(compile_inputs(self, *args))
            return seen[-1]

        WombatWisdem.compile_inputs = keep
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                p.run_model()
        finally:
            WombatWisdem.compile_inputs = compile_inputs
        return p, seen[0]

    def testNames(self):
        """All failures in the table exist in the data of WOMBAT, and have the kind that their name says."""
        for scenario in ("osw-fixed", "osw-floating", "lbw"):
            turbine = WombatWisdem(scenario=scenario).load_scenario_config()["turbines"]["base_turbine"]
            for subassembly, failures in FAILURES.items():
                if subassembly in turbine:
                    for name, i in failures.items():
                        x = turbine[subassembly]["failures"][i]
                        self.assertEqual(x.get("replacement", False), name == "replacement", (scenario, subassembly, name))
            for part in PARTS.values():
                self.assertIn(part.subassembly, turbine)

    def testFloating(self):
        """Turbines are towed to the port, and moorings repaired at the site."""
        p, config = self.config(
            "osw-floating", n_tugboat=3, max_port_operations=1, repair_port_distance=90.0, maintenance_start="04/01", mooring_lines_replacement_scale=3.0,
            anchor_replacement_time=100.0, mooring_lines_buoyancy_module_replacement_scale=7.0, non_operational_start="none", non_operational_end="none")  # fmt: skip
        port, turbine = config["port"], config["turbines"]["base_turbine"]
        self.assertEqual((port["tugboats"], port["max_operations"], port["site_distance"]), ([[3, "tugboat"]], 1, 90.0))
        self.assertEqual(config["maintenance_start"], "04/01/2015")
        self.assertIsNone(config["non_operational_start"])
        self.assertEqual([x["scale"] for x in turbine["mooring_lines"]["failures"]], [8.33, 66.67, 3.0, 7.0])
        self.assertEqual(turbine["anchor"]["failures"][1]["time"], 100.0)
        self.assertGreater(p.get_val("wombat.total_tows"), 0)
        self.assertGreater(p.get_val("wombat.materials_by_subassembly")["materials_cost"]["mooring lines"], 0)

    def testCrane(self):
        """On land the trucks return to the base every day, and the crane stays at the wind farm until its work is done."""
        opex = []
        for distance in (5.0, 50.0):
            p, config = self.config("lbw", equipment_dispatch_distance=distance)
            self.assertEqual(config["vessels"]["truck"]["port_distance"], distance)
            self.assertNotIn("port_distance", config)
            self.assertFalse(config["vessels"]["crawler"].get("port_distance", 0))
            opex.append(p.get_val("wombat.total_opex")[0])
        # With a crane that commutes at 1.6 km/h the costs are a multiple at 50 km
        npt.assert_allclose(opex[1], opex[0], rtol=0.15)

    def testFatigue(self):
        """Towers with a short life are replaced, and cost more."""
        before, _ = self.config("osw-fixed")
        after, config = self.config("osw-fixed", dict(tower=dict(scale=4.0, shape=2.0, materials=3e6)))
        new = config["turbines"]["base_turbine"]["supporting_structure"]["failures"][-1]
        self.assertEqual((new["scale"], new["materials"], new["service_equipment"], new["replacement"]), (4.0, 3e6, "LCN", True))
        materials = lambda p: p.get_val("wombat.total_materials")[0]
        table = after.get_val("wombat.materials_by_subassembly")["materials_cost"]
        self.assertGreater(table["supporting_structure"], 3 * 3e6)
        npt.assert_allclose(table.sum(), materials(after), rtol=1e-6)
        self.assertGreater(materials(after), materials(before) + 2 * 3e6)
        self.assertGreater(after.get_val("wombat.equipment_opex")[0], before.get_val("wombat.equipment_opex")[0])
        self.assertGreater(after.get_val("wombat.total_opex")[0], before.get_val("wombat.total_opex")[0])
        self.assertLess(after.get_val("wombat.time_availability")[0], before.get_val("wombat.time_availability")[0])

    def testAdded(self):
        """Each part gets the replacement of its subassembly, and the data of other turbines stay."""
        turbine = WombatWisdem(scenario="lbw").load_scenario_config()["turbines"]["base_turbine"]
        old = deepcopy(turbine)
        add_fatigue_failures(turbine, {k: dict(scale=50.0, shape=1.5) for k in PARTS})
        for name, part in PARTS.items():
            x = [f for f in turbine[part.subassembly]["failures"] if f["description"] == "fatigue of the " + name]
            self.assertEqual(len(x), 1)
            self.assertEqual(x[0]["time"], old[part.like]["failures"][2]["time"])
        for k in ("rotor_blades", "drive_train"):
            self.assertEqual(turbine[k]["failures"][:3], old[k]["failures"])


if __name__ == "__main__":
    unittest.main()
