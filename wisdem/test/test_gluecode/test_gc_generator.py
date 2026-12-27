import os
import tempfile
import unittest
import warnings

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.inputs
from wisdem.inputs import load_yaml, write_yaml
from wisdem.glue_code.glue_code import WindPark
from wisdem.glue_code.gc_LoadInputs import WindTurbineOntologyPython
from wisdem.glue_code.gc_WT_InitModel import yaml2openmdao
from wisdem.drivetrainse.generator import Generator

examples = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))),
    "examples",
    "02_reference_turbines",
)


def load(design, folder):
    """Turbine with a generator of the design, where every input has a value of its own."""
    turbine, options = ("nrel5mw", "nrel5") if design in ("dfig", "scig", "ms_pmsg") else ("IEA-15-240-RWT", "iea15")
    geometry = load_yaml(os.path.join(examples, turbine + ".yaml"))
    generator = geometry["components"]["drivetrain"]["generator"]
    generator.pop("tau_p", None)
    generator["type"] = design.upper()
    expected = {}
    for k, (name, (key, _, units, _)) in enumerate(Generator.file_inputs(design).items()):
        value = k % 5 + 1 if units == "discrete" else 0.5 + 0.004 * k
        value = {"slip_max": -0.25, "grid_frequency": 50.0}.get(name, value)
        generator[key] = expected[name] = value
    fname = os.path.join(folder, "geometry.yaml")
    write_yaml(geometry, fname)
    ontology = WindTurbineOntologyPython(
        fname,
        os.path.join(examples, "modeling_options_" + options + ".yaml"),
        os.path.join(examples, "analysis_options.yaml"),
    )
    return ontology, expected


class TestGenerator(unittest.TestCase):
    def testInputs(self):
        """Inputs get from the geometry file to the generator, and back into the output file."""
        for design in Generator.DESIGNS:
            with self.subTest(design=design), tempfile.TemporaryDirectory() as folder:
                ontology, expected = load(design, folder)
                wt_init, modeling_options, opt_options = ontology.get_input_data()
                self.assertTrue(modeling_options["flags"]["generator"])
                self.assertEqual(modeling_options["WISDEM"]["DriveSE"]["generator"]["type"], design)

                prob = om.Problem(WindPark(modeling_options=modeling_options, opt_options=opt_options), reports=False)
                prob.setup()
                prob = yaml2openmdao(prob, modeling_options, wt_init, opt_options)
                prob.final_setup()

                connections = prob.model._conn_global_abs_in2out
                sources = {tgt.split(".")[-1]: src for tgt, src in connections.items() if ".drivese.generator." in tgt}
                for name, value in expected.items():
                    self.assertIn("gen_indep_vars", sources[name], name)
                    npt.assert_allclose(np.ravel(prob["generator." + name])[0], value, err_msg=name)

                # Each input of the design has a source
                for name in Generator.find_design(design).INPUTS:
                    self.assertNotIn("_auto_ivc", sources[name], name)
                if design == "ms_pmsg":
                    self.assertEqual(sources["D_shaft"].split(".")[-1], "hss_diameter")

                for (name, value), (key, *_) in zip(expected.items(), Generator.file_inputs(design).values()):
                    prob["generator." + name] = 2 * value
                ontology.update_ontology(prob)
                result = ontology.wt_init["components"]["drivetrain"]["generator"]
                for name, (key, *_) in Generator.file_inputs(design).items():
                    npt.assert_allclose(result[key], 2 * expected[name], err_msg=name)

    def testSchema(self):
        """The schema describes each input as the model does, and has no other keys but those marked as no longer used."""
        schema = load_yaml(os.path.join(os.path.dirname(wisdem.inputs.__file__), "geometry_schema.yaml"))
        schema = schema["properties"]["components"]["properties"]["drivetrain"]["properties"]["generator"]["properties"]
        inputs = {}
        for design in Generator.DESIGNS:
            for key, value, units, desc in Generator.file_inputs(design).values():
                self.assertEqual(inputs.setdefault(key, (value, units, desc, []))[:3], (value, units, desc), key)
                inputs[key][3].append(design)
        for key, (value, units, desc, designs) in inputs.items():
            with self.subTest(key=key):
                entry = schema[key]
                self.assertEqual(entry["type"], "integer" if units == "discrete" else "number")
                self.assertEqual(entry.get("units"), None if units in (None, "discrete") else units.replace("**", "^"))
                self.assertTrue(entry["description"].startswith(desc + " ("), entry["description"])
                self.assertTrue(entry["description"].endswith("(all designs)") == (len(designs) == len(Generator.DESIGNS)))
                if "all designs" not in entry["description"]:
                    self.assertTrue(entry["description"].endswith("(" + ", ".join(designs) + ")"), entry["description"])
                if "default" in entry:
                    npt.assert_allclose(entry["default"], value, rtol=1e-9)
                    self.assertTrue(entry["minimum"] <= entry["default"] <= entry["maximum"])
        for key in set(schema) - set(inputs) - {"type", "generator_type"}:
            self.assertTrue(schema[key]["description"].startswith("No longer used"), key)
            self.assertNotIn("default", schema[key])

    def testOldFiles(self):
        """Keys of older files that are other parameters now."""
        old = {"type": "PMSG_Disk", "rad_ag": 3.26, "tau_p": 0.08, "p": 3.0}
        with self.assertWarns(UserWarning):
            self.assertEqual(Generator.update_file(old), "pmsg_disc")
        self.assertEqual(old, {"type": "PMSG_Disk", "rad_ag": 3.26, "p": 128.0})
        old = {"generator_type": "DFIG", "h_0": 0.1}
        with self.assertWarns(UserWarning):
            self.assertEqual(Generator.update_file(old), "dfig")
        self.assertEqual(old["h_r"], 0.1)
        for new in ({"type": "SCIG", "h_0": 0.01, "h_r": 0.1}, {"type": "PMSG_Outer", "h_0": 0.005, "p": 100}):
            before = dict(new)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Generator.update_file(new)
            self.assertEqual(new, before)


if __name__ == "__main__":
    unittest.main()
