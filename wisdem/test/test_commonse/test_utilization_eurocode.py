"""Shell buckling from the Eurocode, for all sections at once."""

import unittest

import numpy as np
import numpy.testing as npt

import wisdem.commonse.utilization_eurocode as euro
from wisdem.commonse.utilities import CubicSplineSegment, cubic_spline_eval

LOADS = dict(sigma_z=-1.2e8, sigma_t=2e6, tau_zt=1.5e7, E=2e11, sigma_y=3.5e8)


class TestShellBuckling(unittest.TestCase):
    def testValues(self):
        """Values of the former code, which went through the sections one by one."""
        # Cylinders with lengths in each of the ranges of the buckling factors, and in the transitions between them
        L = [0.2992, 0.5087, 1.4962, 2.9925, 5.985, 14.8876, 17.9549, 72.8006, 119.6996, 193.5393, 259.0449, 448.8736]
        ref = [0.323898354059, 0.402941108463, 0.408197704155, 0.413158384254, 0.423355389113, 0.459995062255, 0.475407343865,
               0.823600340242, 1.22678827321, 1.50804595104, 1.61159945895, 1.61941804083]  # fmt: skip
        d = np.full(len(L) + 1, 6.0)
        x = {k: np.full(len(L), v) for k, v in LOADS.items()}
        npt.assert_allclose(euro.shellBucklingEurocode(d, np.full(len(L), 0.03), L_reinforced=np.array(L), **x), ref, rtol=1e-9)

        # Cones with thin to thick walls
        ref = [2.15284483025, 0.684289335361, 0.326413076122, 0.249324570128, 0.211159357442]
        for t, v in zip((0.01, 0.02, 0.05, 0.1, 0.3), ref):
            y = euro.shellBucklingEurocode(np.array([6.0, 5.8]), np.array([t]), L_reinforced=15.0, **LOADS)
            npt.assert_allclose(y, v, rtol=1e-9)

    def sections(self, n, n_dlc):
        """Diameters, thicknesses and lengths, and stresses and materials, for all kinds of shells.  Some stresses are zero."""
        rng = np.random.default_rng(0)
        t = rng.uniform(0.01, 0.1, (n, 1))
        d = np.linspace(5.0, 6.0, n + 1)[:, np.newaxis] * rng.uniform(0.99, 1.01, (n + 1, 1))
        x = {k: rng.uniform(-1.5, 1.5, (n, n_dlc)) * v for k, v in dict(sigma_z=1e8, sigma_t=2e7, tau_zt=3e7).items()}
        x["sigma_t"][::3] = 0.0
        x["tau_zt"][::4] = 0.0
        x.update(E=rng.uniform(1.8e11, 2.1e11, (n, 1)), sigma_y=rng.uniform(2.5e8, 4.5e8, (n, 1)))
        return d, t, 10 ** rng.uniform(-0.5, 2.8, (n, 1)), x

    def testLoadCases(self):
        d, t, L, x = self.sections(30, 3)
        y = euro.shellBucklingEurocode(d, t, L_reinforced=L, **x)
        self.assertEqual(y.shape, (30, 3))
        self.assertTrue(np.all(np.isfinite(y)))
        for k in range(3):
            one = {name: v[:, min(k, v.shape[1] - 1)] for name, v in x.items()}
            npt.assert_allclose(euro.shellBucklingEurocode(d[:, 0], t[:, 0], L_reinforced=L[:, 0], **one), y[:, k], rtol=1e-13)

    def testPartials(self):
        d, t, L, x = self.sections(200, 2)
        J = euro.shellBucklingEurocode_partials(d, t, L_reinforced=L, **x)
        x = dict(d_lower=d[:-1], d_upper=d[1:], t=t, **x)
        function = lambda z: euro._shell_buckling(h=L, gamma_f=1.2, gamma_b=1.1, **z)
        self.assertEqual(set(J), set(x))
        for k, v in x.items():
            self.assertTrue(np.all(np.isfinite(J[k])))
            h = 1e-6 * np.maximum(np.abs(v), 1e-3 * np.max(np.abs(v)))
            ref = (function({**x, k: v + h}) - function({**x, k: v - h})) / (2 * h)
            scale = np.abs(ref) + function(x) / np.max(np.abs(v))
            self.assertLess(np.quantile(np.abs(J[k] - ref) / scale, 0.98), 1e-4, k)  # others are next to a kink

    def testContinuous(self):
        """No jumps where the ranges of the buckling factors meet."""
        rovert = 100.0
        for function, ends in (
            (euro._cxsmooth, (1.45, 1.95, 49.0, 51.0, 649.0, 651.0)),
            (lambda x, r: euro._sigmasmooth(x, 2e11, r) / 2e11, (30.0, 243.5, 245.5)),
            (euro._tausmooth, (9.0, 11.0, 869.0, 871.0)),
        ):
            for x in ends:
                below, above = (function(np.array(x * (1 + s)), rovert) for s in (-1e-9, 1e-9))
                npt.assert_allclose(below, above, rtol=1e-6)

    def testSpline(self):
        x = np.linspace(2.0, 3.0, 7)
        for args in ((2.0, 3.0, 1.0, -1.0, 0.5, 2.0), (1.9, 3.5, 0.0, 3.0, -1.0, 0.0)):
            npt.assert_allclose(cubic_spline_eval(*args, x), CubicSplineSegment(*args).eval(x), rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
