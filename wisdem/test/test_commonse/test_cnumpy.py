import unittest

import numpy as np
import numpy.testing as npt
from scipy.interpolate import CubicSpline, PchipInterpolator

import wisdem.commonse.cnumpy as cnp

H = 1e-30


def check(f, x, dx=None, rtol=1e-6):
    """Compare the complex step with central differences along dx, and the value with that for real numbers."""
    x = np.asarray(x, dtype=float)
    dx = np.ones(x.shape) if dx is None else dx
    y = f(x + 1j * H * dx)
    npt.assert_allclose(np.real(y), f(x), rtol=1e-14, atol=1e-14)
    fd = (f(x + 1e-6 * dx) - f(x - 1e-6 * dx)) / 2e-6
    npt.assert_allclose(np.imag(y) / H, fd, rtol=rtol, atol=1e-8)


class TestCNumpy(unittest.TestCase):
    def testReal(self):
        x = np.array([-2.0, 0.0, 0.5, 3.0])
        self.assertIs(cnp.sin, np.sin)
        for name in ("abs", "sign", "radians", "degrees", "cbrt"):
            npt.assert_array_equal(getattr(cnp, name)(x), getattr(np, name)(x))
        self.assertEqual(cnp.linalg.norm(x), np.linalg.norm(x))
        self.assertEqual(cnp.zeros(3).dtype, float)

    def testFunctions(self):
        x = np.array([-2.0, -0.3, 0.5, 3.0])
        check(cnp.abs, x)
        check(lambda x: cnp.sqrt(x + 4), x)
        check(cnp.degrees, x)
        check(cnp.radians, x)
        check(lambda x: cnp.hypot(x, 2.0), x)
        check(lambda x: cnp.arctan2(x, x**2 - 1), x)
        check(lambda x: cnp.arctan2(x, -1.0), x)
        check(lambda x: cnp.linalg.norm(x), x)
        check(lambda x: cnp.minimum(x, 0.1) + cnp.maximum(x, 1.0), x)

    def testKinks(self):
        """The derivative is the mean of both sides, as with central differences."""
        x = np.array([0.0, 1.0])
        npt.assert_allclose(np.imag(cnp.abs(x + 1j * H)) / H, [0.0, 1.0])
        npt.assert_allclose(np.imag(cnp.maximum(x + 1j * H, 0.0)) / H, [0.5, 1.0])
        npt.assert_allclose(np.imag(cnp.minimum(x + 1j * H, 1.0)) / H, [1.0, 0.5])

    def testLimitIsExact(self):
        """Numbers above the limit by rounding errors, which depend on the computer, end exactly on it."""
        for k in range(1, 8):
            x = np.array([1.0, -1.0]) * (1 + k * np.finfo(float).eps) + 1j * H
            y = cnp.minimum(cnp.maximum(x, -1.0), 1.0)
            npt.assert_array_equal(y.real, [1.0, -1.0])
            self.assertTrue(np.all(np.isfinite(cnp.arccos(y))))

    def testInterp(self):
        xp, fp = np.array([0.0, 1.0, 2.5, 4.0]), np.array([1.0, 3.0, -1.0, 2.0])
        q = np.array([-1.0, 0.3, 2.0, 3.9, 5.0])
        check(lambda x: cnp.interp(x, xp, fp), q)
        check(lambda f: cnp.interp(q, xp, f), fp, np.array([1.0, -2.0, 0.5, 3.0]))
        check(lambda x: cnp.interp(q, x, fp), xp, np.array([0.0, -2.0, 0.5, 0.0]))

    def testPchip(self):
        x, q = np.array([0.0, 1.0, 2.5, 4.0, 5.0]), np.linspace(0, 5, 23)
        y, dy = np.array([1.0, 3.0, 2.0, -1.0, 2.0]), np.array([1.0, -2.0, 0.5, 3.0, 1.0])
        npt.assert_allclose(cnp.PchipInterpolator(x, y)(q), PchipInterpolator(x, y)(q), rtol=1e-14)
        check(lambda y: cnp.PchipInterpolator(x, y)(q), y, dy)
        check(lambda y: cnp.PchipInterpolator(x, y).derivative()(q), y, dy)
        check(lambda x: cnp.PchipInterpolator(x, y)(q), x, 0.1 * dy, rtol=1e-5)
        check(lambda q: cnp.PchipInterpolator(x, y)(q), q[1:-1] + 0.01)
        two = np.stack((y, y[::-1] ** 2), axis=1)
        check(lambda y: cnp.PchipInterpolator(x, y)(q), two, np.stack((dy, -dy), axis=1))

    def testPchipFlat(self):
        """Slopes of flat data have a kink.  The derivative is what central differences give."""
        x, q = np.array([0.0, 1.0, 2.5, 4.0, 5.0]), np.linspace(0, 5, 23)
        for dy in ([0.0, 0, 1, 0, 0], [1.0, 0, 0, 0, 0], [1.0, 2, 4, 3, 1]):
            check(lambda y: cnp.PchipInterpolator(x, y)(q), 6.0 * np.ones(5), np.array(dy))

    def testRealPartsDecide(self):
        x = np.array([3.0, 1.0, 2.0]) + 1j * H * np.array([5.0, 9.0, -7.0])
        self.assertEqual(cnp.argmin(x), 1)
        self.assertEqual(cnp.argmax(x), 0)
        npt.assert_array_equal(cnp.argsort(x), [1, 2, 0])
        npt.assert_array_equal(cnp.floor(x + 0.5), [3.0, 1.0, 2.0])

    def testNewArrays(self):
        with cnp.complex_step():
            for a in (cnp.zeros(2), cnp.ones(2), cnp.empty(2), cnp.eye(2), cnp.full(2, 1.0), cnp.zeros_like(np.zeros(2))):
                self.assertEqual(a.dtype, complex)
            self.assertEqual(cnp.zeros(2, dtype=int).dtype, int)
        self.assertEqual(cnp.zeros(2).dtype, float)

    def testScalar(self):
        self.assertIsInstance(cnp.scalar(np.array([[2.0]])), float)
        self.assertEqual(cnp.scalar(np.array([2.0 + 1j])), 2.0 + 1j)
        with self.assertRaises(ValueError):
            cnp.scalar(np.ones(2))

    def testLinearInY(self):
        x, q = np.linspace(0, 1, 6), np.linspace(0, 1, 11)
        check(lambda y: cnp.linear_in_y(CubicSpline)(x, y)(q), np.sin(3 * x), x**2)


if __name__ == "__main__":
    unittest.main()
