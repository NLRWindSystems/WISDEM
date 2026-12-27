import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.commonse.wind_wave_drag as wwd

npts = 100
myones = np.ones((npts,))


class TestDrag(unittest.TestCase):
    def setUp(self):
        self.params = {}
        self.unknowns = {}
        self.resid = None

        # variables
        self.params["U"] = 2.0 * myones
        self.params["A"] = 4.0 * myones
        self.params["p"] = 3.0 * myones
        self.params["ca_usr"] = 1.0
        self.params["d"] = 10.0 * myones
        self.params["z"] = -100.0 * myones
        self.params["cm"] = 1.0
        self.params["rho_water"] = 0.5
        self.params["mu_water"] = 1e-3
        self.params["beta_wave"] = 0.0
        self.params["cd_usr"] = -1.0
        for k in self.params:
            self.params[k] = np.array( [self.params[k]] )

        self.wave = wwd.CylinderWaveDrag(nPoints=npts)

    def testRegular(self):
        U = 2.0
        A = 4.0
        # cm  = 1.0
        r = 5.0
        rho = 0.5
        # mu  = 1e-3

        # Re = rho*U*2*r/mu
        q = 0.5 * rho * U * U
        cd = 1.11
        area = 2 * r
        D = q * area * cd

        Fi = 2.0 * rho * A * np.pi * r * r  # inertia coefficient of 1 + ca_usr
        Fp = Fi + D

        self.wave.compute(self.params, self.unknowns)

        npt.assert_equal(self.unknowns["waveLoads_Px"], Fp)
        npt.assert_equal(self.unknowns["waveLoads_Py"], 0.0)
        npt.assert_equal(self.unknowns["waveLoads_Pz"], 0.0)
        npt.assert_equal(self.unknowns["waveLoads_qdyn"], q)
        npt.assert_equal(self.unknowns["waveLoads_pt"], q + 3.0)
        npt.assert_equal(self.unknowns["waveLoads_z"], -100.0)
        npt.assert_equal(self.unknowns["waveLoads_beta"], 0.0)

    def testCDset(self):
        self.params["cd_usr"] = np.array([ 2.0 ])
        U = 2.0
        A = 4.0
        r = 5.0

        rho = 0.5
        q = 0.5 * rho * U * U
        area = 2 * r
        D = q * area * 2.0

        Fi = 2.0 * rho * A * np.pi * r * r  # inertia coefficient of 1 + ca_usr
        Fp = Fi + D
        self.wave.compute(self.params, self.unknowns)
        npt.assert_equal(self.unknowns["waveLoads_Px"], Fp)

    def test_wave_derivs(self):
        nPoints = 5

        prob = om.Problem(reports=False)

        comp = wwd.CylinderWaveDrag(nPoints=nPoints)
        prob.model.add_subsystem("comp", comp, promotes=["*"])

        prob.setup(force_alloc_complex=True)

        # Add some arbitrary inputs
        prob.set_val("U", np.arange(nPoints), units="m/s")
        prob.set_val("A", np.ones(nPoints), units="m/s**2")
        prob.set_val("p", np.ones(nPoints) * 0.5, units="N/m**2")
        prob.set_val("z", np.linspace(0.0, 10.0, nPoints), units="m")
        prob.set_val("d", np.ones(nPoints), units="m")
        prob.set_val("beta_wave", 1.2, units="deg")
        prob.set_val("rho_water", 1.0, units="kg/m**3")
        prob.set_val("mu_water", 0.001, units="kg/(m*s)")
        prob.set_val("ca_usr", 10.0)
        prob.set_val("cd_usr", 0.01)

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True, method="fd", step=1e-4)

        assert_check_partials(check, rtol=5e-5, atol=1e-1)

    def test_wind_derivs(self):
        nPoints = 5

        prob = om.Problem(reports=False)

        comp = wwd.CylinderWindDrag(nPoints=nPoints)
        prob.model.add_subsystem("comp", comp, promotes=["*"])

        prob.setup(force_alloc_complex=True)

        # Add some arbitrary inputs
        prob.set_val("U", np.arange(nPoints), units="m/s")
        prob.set_val("z", np.linspace(0.0, 10.0, nPoints), units="m")
        prob.set_val("d", np.ones(nPoints), units="m")
        prob.set_val("beta_wind", 1.2, units="deg")
        prob.set_val("rho_air", 1.0, units="kg/m**3")
        prob.set_val("mu_air", 0.001, units="kg/(m*s)")
        prob.set_val("cd_usr", 0.01)

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True, method="fd", step=1e-4)

        assert_check_partials(check, rtol=5e-5, atol=1e-1)

    def check(self, comp, **inputs):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", comp, promotes=["*"])
        prob.setup(force_alloc_complex=True)
        for k, v in inputs.items():
            prob.set_val(k, v)
        prob.run_model()
        assert_check_partials(prob.check_partials(out_stream=None, method="cs"), atol=1e-7, rtol=1e-7)

    def test_rectangle_drag(self):
        """The interpolation goes through the data."""
        cd, _ = wwd.rectangular_cylinderDrag(np.array([0.5, 1.0, 2.0]))
        npt.assert_allclose(cd, [1.4, 2.0, 2.2])

    def test_rectangle_wave(self):
        """Turning a rectangle and the waves by 90 degrees gives the same load, and squares have an inertia coefficient of 2.19."""

        def loads(beta, a, b, **inputs):
            prob = om.Problem(reports=False)
            prob.model.add_subsystem("comp", wwd.RectangularCylinderWaveDrag(nPoints=1), promotes=["*"])
            prob.setup()
            for k, v in dict(U=3.0, rho_water=1000.0, beta_wave=beta, a=a, b=b, **inputs).items():
                prob.set_val(k, v)
            prob.run_model()
            return prob.get_val("waveLoads_Px")[0], prob.get_val("waveLoads_Py")[0]

        for user in ({}, dict(ca_usr=0.7, cay_usr=0.7, cd_usr=1.1, cdy_usr=1.1)):
            npt.assert_allclose(loads(0.0, 4.0, 9.0, A=2.0, **user)[0], loads(90.0, 9.0, 4.0, A=2.0, **user)[1])
        npt.assert_allclose(loads(90.0, 9.0, 4.0, A=0.0, cdy_usr=1.1)[1], 0.5 * 1000.0 * 3.0**2 * 1.1 * 9.0)
        square = loads(0.0, 5.0, 5.0, A=2.0)[0] - loads(0.0, 5.0, 5.0, A=0.0)[0]
        npt.assert_allclose(square / (1000.0 * 25.0 * 2.0), 2.19, atol=0.01)

    def test_drag_derivs(self):
        """Coefficients from the user and from the Reynolds number or the aspect ratio, for all components."""
        n = 6
        U, A = np.array([-3.0, 0.0, 0.5, 2.0, 11.0, 30.0]), np.linspace(-1.0, 2.0, n)
        wind = dict(U=np.abs(U), z=np.linspace(0.0, 50.0, n), beta_wind=130.0, rho_air=1.2, mu_air=1.8e-5)
        wave = dict(U=U, A=A, p=A**2, z=np.linspace(-50.0, 0.0, n), beta_wave=200.0, rho_water=1025.0, mu_water=1e-3)
        circle, rectangle = dict(d=np.linspace(6.0, 4.0, n)), dict(a=np.linspace(3.0, 8.0, n), b=np.linspace(6.0, 5.0, n))
        for user in ({}, dict(cd_usr=np.linspace(0.5, 1.0, n))):
            added = dict(ca_usr=np.linspace(0.8, 1.2, n)) if user else {}
            self.check(wwd.CylinderWindDrag(nPoints=n), **wind, **circle, **user)
            self.check(wwd.CylinderWaveDrag(nPoints=n), **wave, **circle, **user, **added)
            if user:
                user, added = dict(user, cdy_usr=np.linspace(1.5, 1.0, n)), dict(added, cay_usr=np.linspace(1.4, 1.0, n))
            self.check(wwd.RectangularCylinderWindDrag(nPoints=n), **wind, **rectangle, **user)
            self.check(wwd.RectangularCylinderWaveDrag(nPoints=n), **wave, **rectangle, **user, **added)

    def test_load_derivs(self):
        """Points between, at, and outside of the points of the loads."""
        rng = np.random.default_rng(0)
        n = 5
        z = np.linspace(-20.0, 20.0, n)
        loads = {f"{k}Loads_{v}": rng.uniform(-1e3, 1e3, n) for k in ("wind", "wave") for v in ("Px", "Py", "Pz", "qdyn")}
        for points in (z, np.array([-30.0, -12.0, 3.0, 10.0, 25.0])):
            self.check(
                wwd.AeroHydroLoads(nPoints=n), z=points, windLoads_z=z, waveLoads_z=z, windLoads_beta=20.0, waveLoads_beta=-70.0, yaw=8.0, **loads
            )  # fmt: skip


if __name__ == "__main__":
    unittest.main()
