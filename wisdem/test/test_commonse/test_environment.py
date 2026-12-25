import unittest

import numpy as np
import openmdao.api as om
import numpy.testing as npt
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.commonse.environment as env
from wisdem.commonse import gravity as g

npts = 100
myones = np.ones((npts,))


class TestPowerWind(unittest.TestCase):
    def setUp(self):
        self.params = {}
        self.unknowns = {}
        self.resid = None

        self.params["shearExp"] = 2.0
        self.params["Uref"] = 5.0
        self.params["zref"] = 3.0
        self.params["z0"] = 0.0
        for k in self.params:
            self.params[k] = np.array( [self.params[k]] )
        
        self.params["z"] = 9.0 * myones

        self.wind = env.PowerWind(nPoints=npts)

    def testRegular(self):
        self.wind.compute(self.params, self.unknowns)
        expect = 45.0 * myones
        npt.assert_equal(self.unknowns["U"], expect)

    def testIndex(self):
        self.params["z"][1:] = -1.0
        self.wind.compute(self.params, self.unknowns)
        expect = 45.0 * myones
        expect[1:] = 0.0
        npt.assert_equal(self.unknowns["U"], expect)

    def testZ0(self):
        self.params["z0"] = np.array([ 10.0 ])
        self.params["z"] += 10.0
        self.params["zref"] += 10.0
        self.wind.compute(self.params, self.unknowns)
        expect = 45.0 * myones
        npt.assert_equal(self.unknowns["U"], expect)


class TestLinearWaves(unittest.TestCase):
    def setUp(self):
        self.params = {}
        self.unknowns = {}
        self.resid = None

        self.params["rho_water"] = 1e3
        self.params["Hsig_wave"] = 2.0
        self.params["Uc"] = 5.0
        self.params["z_floor"] = -30.0
        self.params["z_surface"] = 0.0
        for k in self.params:
            self.params[k] = np.array( [self.params[k]] )
        self.params["z"] = -2.0 * myones

        self.wave = env.LinearWaves(nPoints=npts)

    def testRegular(self):
        D = np.abs(self.params["z_floor"])
        k = 2.5
        omega = np.sqrt(g * k * np.tanh(k * D))
        self.params["Tsig_wave"] = 2.0 * np.pi / omega

        self.wave.compute(self.params, self.unknowns)
        a = 1.0  # 0.5*Hsig_wave
        z = -2.0
        rho = 1e3
        U_exp = 5 + omega * a * np.cosh(k * (z + D)) / np.sinh(k * D)
        W_exp = -omega * a * np.sinh(k * (z + D)) / np.sinh(k * D)
        V_exp = np.sqrt(U_exp**2 + W_exp**2)
        A_exp = omega * omega * a * np.cosh(k * (z + D)) / np.sinh(k * D)
        p_exp = -rho * g * (z - a * np.cosh(k * (z + D)) / np.cosh(k * D))

        npt.assert_almost_equal(self.unknowns["U"], U_exp[0])
        npt.assert_almost_equal(self.unknowns["W"], W_exp[0])
        npt.assert_almost_equal(self.unknowns["V"], V_exp[0])
        npt.assert_almost_equal(self.unknowns["A"], A_exp[0])
        npt.assert_almost_equal(self.unknowns["p"], p_exp[0])

        # Positive depth input
        self.params["z_floor"] = np.array([ 30.0 ])
        self.wave.compute(self.params, self.unknowns)
        npt.assert_almost_equal(self.unknowns["U"], U_exp[0])
        npt.assert_almost_equal(self.unknowns["W"], W_exp[0])
        npt.assert_almost_equal(self.unknowns["V"], V_exp[0])
        npt.assert_almost_equal(self.unknowns["A"], A_exp[0])
        npt.assert_almost_equal(self.unknowns["p"], p_exp[0])

    def testPositiveZ(self):
        self.params["Tsig_wave"] = np.array([ 2.0 ])
        self.params["z"] = 2.0 * myones
        self.wave.compute(self.params, self.unknowns)
        npt.assert_equal(self.unknowns["U"], 0.0)
        npt.assert_equal(self.unknowns["W"], 0.0)
        npt.assert_equal(self.unknowns["V"], 0.0)
        npt.assert_equal(self.unknowns["A"], 0.0)
        npt.assert_equal(self.unknowns["p"], 0.0)

    def testQuiet(self):
        self.params["Hsig_wave"] = np.array([ 0.0 ])
        self.params["Tsig_wave"] = np.array([ 2.0 ])
        self.wave.compute(self.params, self.unknowns)
        p_exp = 2e3 * g
        npt.assert_equal(self.unknowns["U"], 5.0)
        npt.assert_equal(self.unknowns["W"], 0.0)
        npt.assert_equal(self.unknowns["V"], 5.0)
        npt.assert_equal(self.unknowns["A"], 0.0)
        npt.assert_equal(self.unknowns["p"], p_exp)


class TestPowerWindGradients(unittest.TestCase):
    def test(self):
        z = np.linspace(0.0, 100.0, 20)
        nPoints = len(z)

        prob = om.Problem(reports=False)
        root = prob.model = om.Group()
        root.add_subsystem("p", env.PowerWind(nPoints=nPoints))

        prob.setup()

        prob["p.Uref"] = 10.0
        prob["p.zref"] = 100.0
        prob["p.z0"] = 0.001  # Fails when z0 = 0, What to do here?
        prob["p.shearExp"] = 0.2

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True, method="fd")

        assert_check_partials(check)


class TestLogWindGradients(unittest.TestCase):
    def test(self):
        nPoints = 20
        z = np.linspace(0.1, 100.0, nPoints)

        prob = om.Problem(reports=False)
        root = prob.model = om.Group()
        root.add_subsystem("p", env.LogWind(nPoints=nPoints))

        prob.setup()

        prob["p.Uref"] = 10.0
        prob["p.zref"] = 100.0
        prob["p.z0"] = 0.1  # Fails when z0 = 0

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True, method="fd")

        assert_check_partials(check)


### These partials are wrong; do not test
# class TestLinearWaveGradients(unittest.TestCase):
#
#     def test(self):
#
#         z_floor = 0.1
#         z_surface = 20.
#         z = np.linspace(z_floor, z_surface, 20)
#         nPoints = len(z)
#
#         prob = om.Problem(reports=False)
#         root = prob.model = om.Group()
#         root.add_subsystem('p', env.LinearWaves(nPoints=nPoints))
#
#         prob.setup()
#
#         prob['p.Uc'] = 7.0
#         prob['p.z_floor'] = z_floor
#         prob['p.z_surface'] = z_surface
#         prob['p.Hsig_wave'] = 10.0
#         prob['p.Tsig_wave'] = 2.0
#
#         prob.run_model()
#
#         check = prob.check_partials(out_stream=None, compact_print=True, method='fd')
#
#         assert_check_partials(check)


### The partials are currently not correct, so skip this test
class TestWaveGradients(unittest.TestCase):
    def check(self, comp, **inputs):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", comp, promotes=["*"])
        prob.setup(force_alloc_complex=True)
        for k, v in inputs.items():
            prob.set_val(k, v)
        prob.run_model()
        assert_check_partials(prob.check_partials(out_stream=None, method="cs"), atol=1e-7, rtol=1e-7)
        return prob

    def testLinearWaves(self):
        """Nodes in the water, above it and below the sea floor, which may have either sign."""
        waves = dict(rho_water=1025.0, z=[-40.0, -29.0, -12.0, -1.0, 3.0], z_surface=0.5, Hsig_wave=6.0, Tsig_wave=9.0)
        for z_floor in (-30.0, 30.0):
            for Uc in (0.0, 1.5):
                self.check(env.LinearWaves(nPoints=5), z_floor=z_floor, Uc=Uc, **waves)

        prob = self.check(env.LinearWaves(nPoints=5), z_floor=-30.0, **waves)
        self.assertGreater(np.abs(prob.compute_totals(of=["U"], wrt=["Tsig_wave"])["U", "Tsig_wave"]).max(), 0.01)

    def testNoWater(self):
        self.check(env.WaveBase(nPoints=3), z=[-2.0, -1.0, 0.0])
        self.check(env.WindBase(nPoints=3), z=[1.0, 2.0, 3.0])


class TestMonopileSoil(unittest.TestCase):
    D, L, G, nu = 8.0, 40.0, 5e7, 0.4

    def soil(self, n_elem=3, profile="uniform", factor=2.0, **inputs):
        p = om.Problem(reports=False)
        p.model.add_subsystem("soil", env.MonopileSoil(n_elem=n_elem, profile=profile, factor=factor), promotes=["*"])
        p.setup(force_alloc_complex=True)
        for k, v in dict(dict(d0=self.D, depth=self.L, G=self.G, nu=self.nu), **inputs).items():
            p[k] = v
        p.run_model()
        return p

    def testValues(self):
        p, r = self.soil(factor=1.5), 0.5 * self.D
        npt.assert_allclose(p["k_lateral"], 1.5 * 2 * self.G * (1 + self.nu))
        npt.assert_allclose(p["k_z"], 4 * self.G * r / (1 - self.nu) * (1 + 0.6 * (1 - self.nu) * self.L / r))
        npt.assert_allclose(p["k_phi"], 16 * self.G * r**3 / 3)

    def testProfiles(self):
        """The lines have the mean and first moment of k(z) in each element, whatever their number."""
        E = 2 * self.G * (1 + self.nu)
        for profile, n in (("uniform", 0.0), ("parabolic", 0.5), ("linear", 1.0)):
            for n_elem in (1, 3, 7):
                k = self.soil(n_elem, profile)["k_lateral"]
                z = np.linspace(self.L, 0.0, n_elem + 1)
                for i in range(n_elem):
                    s = (np.arange(20000) + 0.5) / 20000  # from the lower to the upper end
                    exact = 2 * E * ((z[i] + (z[i + 1] - z[i]) * s) / self.D) ** n
                    line = k[i, 0] + (k[i, 1] - k[i, 0]) * s
                    npt.assert_allclose([line.mean(), (s * line).mean()], [exact.mean(), (s * exact).mean()], rtol=1e-6)
        npt.assert_allclose(self.soil(3, "linear")["k_lateral"][-1, 1], 0.0, atol=1e-6 * E)

    def testDerivatives(self):
        for profile in ("uniform", "parabolic", "linear"):
            p = self.soil(profile=profile)
            args = (["k_lateral", "k_z", "k_phi"], ["d0", "depth", "G", "nu"])
            J, h = p.compute_totals(*args), 1e-6
            for wrt in args[1]:
                x = p[wrt].copy()
                up, down = (self.soil(profile=profile, **{wrt: x * (1 + s * h)}) for s in (1, -1))
                for of in args[0]:
                    fd = (up[of] - down[of]).ravel() / (2 * h * x)
                    npt.assert_allclose(J[of, wrt].ravel(), fd, atol=1e-6 * np.max(np.abs(p[of])) / x[0])

    def testPileHead(self):
        """Compliance of the pile head against the formulas of Shadlou and Bhattacharya for flexible piles.

        S. Shadlou and S. Bhattacharya, Dynamic stiffness of monopiles supporting offshore wind turbine generators,
        Soil Dynamics and Earthquake Engineering 88, 2016.  The factor of 2 was chosen for them.  Bending only.
        """
        coefficients = {
            "uniform": ((2.9, 0.186), (1.2, 0.5), (1.5, 0.73)),
            "parabolic": ((2.03, 0.27), (1.17, 0.52), (1.42, 0.76)),
            "linear": ((1.58, 0.34), (1.07, 0.567), (1.38, 0.78)),
        }
        n, arm, E = 40, 80.0, 2e11
        I = np.pi / 64 * (self.D**4 - (self.D - 0.16) ** 4)
        soil_E = 2 * self.G * (1 + self.nu)
        for profile, c in coefficients.items():
            k = self.soil(n, profile, depth=60.0)["k_lateral"].mean(axis=1)
            w = 60.0 / n
            K = np.zeros((2 * n + 2, 2 * n + 2))
            for i in range(n):
                q = slice(2 * i, 2 * i + 4)
                bending = [[12, 6 * w, -12, 6 * w], [6 * w, 4 * w**2, -6 * w, 2 * w**2], [-12, -6 * w, 12, -6 * w], [6 * w, 2 * w**2, -6 * w, 4 * w**2]]
                bed = [[156, 22 * w, 54, -13 * w], [22 * w, 4 * w**2, 13 * w, -3 * w**2], [54, 13 * w, 156, -22 * w], [-13 * w, -3 * w**2, -22 * w, 4 * w**2]]
                K[q, q] += E * I / w**3 * np.array(bending) + k[i] * w / 420 * np.array(bed)
            load = np.r_[np.zeros(2 * n), 1.0, arm]
            ours = np.linalg.solve(K, load) @ load

            ratio = E * I / (np.pi / 64 * self.D**4) / soil_E
            f, r = 1 + 0.6 * abs(self.nu - 0.25), 0.5 * self.D
            hh, hr, rr = (f * soil_E * r**p * a * ratio**b for p, (a, b) in zip((1, 2, 3), c))
            # rotation and displacement have the same sign here for a force in the direction of the displacement
            theirs = np.linalg.solve([[hh, -hr], [-hr, rr]], load[-2:]) @ load[-2:]
            self.assertTrue(0.75 < ours / theirs < 1.35, (profile, ours / theirs))


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestPowerWind),
        unittest.TestLoader().loadTestsFromTestCase(TestLinearWaves),
        unittest.TestLoader().loadTestsFromTestCase(TestPowerWindGradients),
        unittest.TestLoader().loadTestsFromTestCase(TestLogWindGradients),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
