"""
A test where we can modify different parts of the modeling_options to ensure
they work with a top-to-bottom WISDEM run.
"""

import os
import unittest

import numpy.testing as npt

import wisdem.postprocessing.wisdem_get as getter
from wisdem.glue_code.runWISDEM import run_wisdem

test_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))),
    "examples",
    "09_floating"
)
fname_analysis_options = os.path.join(test_dir, "analysis_options.yaml")
fname_modeling_options = os.path.join(test_dir, "modeling_options.yaml")


class TestRegression(unittest.TestCase):
    def test15MW(self):
        ## IEA 15MW
        fname_wt_input = os.path.join(test_dir, "IEA-15-240-RWT_VolturnUS-S.yaml")
        wt_opt, _, _ = run_wisdem(
            fname_wt_input, fname_modeling_options, fname_analysis_options
        )

        self.assertAlmostEqual(wt_opt["rotorse.rp.AEP"][0] * 1.0e-6, 77.061197, 1)
        self.assertAlmostEqual(wt_opt["rotorse.blade_mass"][0], 66921.570069244, -1)  # new value: corrections of PreComp
        self.assertAlmostEqual(wt_opt["financese.lcoe"][0] * 1.0e3, 90.611763, 1)  # with weather during the installation
        self.assertAlmostEqual(wt_opt["rotorse.rs.tip_pos.tip_deflection"][0], 23.326948, 1)

        # The frequencies are those of the tower on the platform, and not of an earlier evaluation
        self.assertEqual(wt_opt["tcons.tower_freq"][0], wt_opt["floatingse.structural_frequencies"][0])
        npt.assert_equal(getter.get_tower_freqs(wt_opt), wt_opt["floatingse.structural_frequencies"])


if __name__ == "__main__":
    unittest.main()
