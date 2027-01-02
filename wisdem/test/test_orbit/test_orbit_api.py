import io
import unittest
import contextlib

import numpy.testing as npt
import openmdao.api as om

from wisdem.orbit.orbit_api import Orbit


class TestProjectCosts(unittest.TestCase):
    def run_orbit(self, **values):
        p = om.Problem(reports=False)
        p.model.add_subsystem("bos", Orbit(floating=False), promotes=["*"])
        p.setup()
        for k, v in values.items():
            p.set_val(k, v, units="USD")
        with contextlib.redirect_stdout(io.StringIO()):
            p.run_model()
        return p

    def testDevelopment(self):
        """Every development cost increases the project cost by its amount, also the review by the agencies."""
        base = self.run_orbit()
        for k in (
            "boem_review_cost",
            "site_assessment_cost",
            "site_auction_price",
            "construction_plan_cost",
            "installation_plan_cost",
        ):
            p = self.run_orbit(**{k: base.get_val(k, units="USD")[0] + 1e7})
            change = p.get_val("project_capex", units="USD")[0] - base.get_val("project_capex", units="USD")[0]
            npt.assert_allclose(change, 1e7, rtol=1e-6, err_msg=k)


if __name__ == "__main__":
    unittest.main()
