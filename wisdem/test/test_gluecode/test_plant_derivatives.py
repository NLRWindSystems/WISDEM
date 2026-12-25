"""Derivatives of the models for the costs of a plant, which only have finite differences."""

import contextlib
import io
import unittest

import numpy.testing as npt
import openmdao.api as om

from wisdem.landbosse.landbosse_omdao.landbosse import LandBOSSE
from wisdem.orbit.orbit_api import Orbit


class TestPlantModels(unittest.TestCase):
    def check(self, group, of, inputs, step, tol):
        """Totals against central differences of the whole model, for inputs without jumps nearby."""
        p = om.Problem(reports=False)
        p.model.add_subsystem("plant", group, promotes=["*"])
        p.setup(mode="fwd")
        for k, v in inputs.items():
            p.set_val(k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            p.run_model()
            J = p.compute_totals(of=[of], wrt=list(inputs))
            for k, v in inputs.items():
                y = []
                for sign in (1.0, -1.0):
                    p.set_val(k, v * (1.0 + sign * step))
                    p.run_model()
                    y.append(p.get_val(of).item())
                p.set_val(k, v)
                slope = (y[0] - y[1]) / (2.0 * step * v)
                self.assertNotEqual(slope, 0.0)
                npt.assert_allclose(J[of, k].item(), slope, rtol=tol, err_msg=k)

    def testLandBOSSE(self):
        self.check(LandBOSSE(), "total_capex", dict(hub_mass=15.4e3, rotor_diameter_m=77.0, blade_mass=8000.0), 1e-3, 1e-2)

    def testORBIT(self):
        self.check(Orbit(), "total_capex", dict(monopile_length=100.0, monopile_cost=4e6, construction_insurance=44.0), 1e-2, 1e-2)


if __name__ == "__main__":
    unittest.main()
