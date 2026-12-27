"""Derivatives of the models for the costs of a plant, which only have finite differences."""

import contextlib
import io
import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

from wisdem.landbosse.landbosse_omdao.landbosse import LandBOSSE
from wisdem.orbit.orbit_api import Orbit
from wisdem.wombat.wombat_api import Wombat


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

    def opex(self, bos, scenario, capacity, **inputs):
        """The operating costs of a small wind farm for a few years, with its layout from the model of the other costs."""
        p = om.Problem(reports=False)
        p.model.add_subsystem("size", om.IndepVarComp("rotor_diameter", 100.0, units="m"))
        # Stands for the models of the turbine
        p.model.add_subsystem("turbine", om.ExecComp("capex = 1000.0 + 2.0 * D", D={"units": "m"}, capex={"units": "USD/kW"}))
        p.model.add_subsystem("bos", bos)
        p.model.add_subsystem("wombat", Wombat(scenario=scenario))
        p.model.connect("size.rotor_diameter", ["turbine.D", "bos." + ("rotor_diameter_m" if scenario == "lbw" else "turbine_rotor_diameter")])
        p.model.connect("turbine.capex", "wombat.turbine_capex_kw")
        p.model.connect("bos.layout", "wombat.layout")
        p.model.connect("bos.capacity", "wombat.project_capacity")
        p.model.set_input_defaults("wombat.years", 4)
        p.setup(mode="fwd")
        p.set_val("wombat.turbine_capacity", capacity, units="MW")
        for k, v in inputs.items():
            p.set_val("bos." + k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            p.run_model()
        return p

    def testWOMBAT(self):
        """Derivatives with a layout that changes with the design variable, and distances in meters."""
        land = self.opex(LandBOSSE(), "lbw", 1.5, num_turbines=12, turbine_spacing_rotor_diameters=5.0, row_spacing_rotor_diameters=7.0)
        sea = self.opex(Orbit(), "osw-fixed", 10.0, number_of_turbines=12, turbine_rating=10.0, plant_turbine_spacing=5.0, plant_row_spacing=7.0)
        for p in (land, sea):
            layout = p.get_val("wombat.layout")
            turbines = layout[layout.type == "turbine"] if "type" in layout else layout.iloc[1:]
            x, y = (np.unique(np.round(turbines[k].to_numpy(dtype=float), 6)) for k in ("longitude", "latitude"))
            npt.assert_allclose(np.diff(x), 500.0)
            npt.assert_allclose(np.diff(y), 700.0)

        cost = land.get_val("wombat.total_opex").item()
        with contextlib.redirect_stdout(io.StringIO()):
            J = land.compute_totals(of=["wombat.total_opex"], wrt=["size.rotor_diameter"])
            land.run_model()
            self.assertEqual(land.get_val("wombat.total_opex").item(), cost)  # evaluations do not change the model
            slope = land.compute_totals(of=["wombat.total_opex"], wrt=["wombat.turbine_capex_kw"])
        J, slope = J["wombat.total_opex", "size.rotor_diameter"].item(), slope["wombat.total_opex", "wombat.turbine_capex_kw"].item()
        self.assertGreater(J, 0.0)  # repairs cost more with a more expensive turbine
        npt.assert_allclose(J, 2.0 * slope, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
