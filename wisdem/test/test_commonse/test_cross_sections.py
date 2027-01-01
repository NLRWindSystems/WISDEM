import unittest

import numpy as np
import numpy.testing as npt

from wisdem.commonse.cross_sections import IBeam, Rectangle, Square, Tube

npts = 100


class TestTube(unittest.TestCase):
    def testTubeScalar(self):
        T = Tube(2 * 5.0, 1.0)

        self.assertAlmostEqual(T.Area, np.pi * 9.0)
        self.assertAlmostEqual(T.Ixx, np.pi * 369.0 / 4.0)
        self.assertAlmostEqual(T.Iyy, np.pi * 369.0 / 4.0)
        self.assertAlmostEqual(T.J0, np.pi * 369.0 / 2.0)
        self.assertAlmostEqual(T.S, np.pi * 369.0 / 4.0 / 5.0)
        self.assertAlmostEqual(T.C, np.pi * 369.0 / 2.0 / 5.0)

    def testTubeVector(self):
        n = 5
        my1 = np.ones(n)
        T = Tube(2 * 5.0 * my1, my1)

        npt.assert_almost_equal(T.Area, np.pi * 9.0)
        npt.assert_almost_equal(T.Ixx, np.pi * 369.0 / 4.0)
        npt.assert_almost_equal(T.Iyy, np.pi * 369.0 / 4.0)
        npt.assert_almost_equal(T.J0, np.pi * 369.0 / 2.0)
        npt.assert_almost_equal(T.S, np.pi * 369.0 / 4.0 / 5.0)
        npt.assert_almost_equal(T.C, np.pi * 369.0 / 2.0 / 5.0)

class TestRectangle(unittest.TestCase):
    def testRectangleScalar(self):
        R = Rectangle(2.0, 4.0, 0.5)

        self.assertAlmostEqual(R.Area, 5.0)
        self.assertAlmostEqual(R.Ixx, 8.41666667)
        self.assertAlmostEqual(R.Iyy, 2.41666667)
        self.assertAlmostEqual(R.J0, 5.92916667)
        self.assertAlmostEqual(R.BdgMxx, 4.20833333)
        self.assertAlmostEqual(R.BdgMyy, 2.41666667)

    def testRectangleError(self):
        try:
            Rectangle(1.0, 2.0, 3.0)
        except Exception as err:
            assert isinstance(err, AssertionError)
        else:
            raise AssertionError("1, 2, 3, should not define a rectangular propertly")

    def testRectangleVector(self):
        n = 5
        my1 = np.ones(n)
        R = Rectangle(2.0 * my1, 4.0 * my1, 0.5 * my1)

        npt.assert_almost_equal(R.Area, 5.0)
        npt.assert_almost_equal(R.Ixx, 8.41666667)
        npt.assert_almost_equal(R.Iyy, 2.41666667)
        npt.assert_almost_equal(R.J0, 5.92916667)
        npt.assert_almost_equal(R.BdgMxx, 4.20833333)
        npt.assert_almost_equal(R.BdgMyy, 2.41666667)

    def testShearAreaVector(self):
        # Wide, tall, square and solid sections: arrays give the same as single values
        a = np.array([4.0, 2.0, 2.0, 2.0])
        b = np.array([2.0, 4.0, 2.0, 4.0])
        t = np.array([0.1, 0.1, 0.1, 1.0])
        R = Rectangle(a, b, t)
        single = [Rectangle(*k) for k in zip(a, b, t)]
        npt.assert_almost_equal(R.Asx, [k.Asx for k in single])
        npt.assert_almost_equal(R.Asy, [k.Asy for k in single])
        npt.assert_almost_equal(R.J0, [k.J0 for k in single])

    def testTorsionConstant(self):
        # Thin square tube: t * (a - t)^3
        npt.assert_allclose(Rectangle(2.0, 2.0, 0.01).J0, 0.01 * 1.99**3, rtol=1e-4)
        npt.assert_allclose(Square(2.0, 0.01).J0, 0.01 * 1.99**3, rtol=1e-4)
        # Solid sections, exact values 0.1406 * a^4 (square) and 0.2287 * a^3 * b (b = 2 * a)
        npt.assert_allclose(Rectangle(1.0, 1.0, 0.5).J0, 0.1406, rtol=0.05)
        npt.assert_allclose(Square(1.0, 0.5).J0, 0.1406, rtol=0.05)
        npt.assert_allclose(Rectangle(1.0, 2.0, 0.5).J0, 0.2287 * 2.0, rtol=0.05)
        # Whole millimeters must not overflow
        a = np.array([400], dtype=np.int32)
        t = np.array([100], dtype=np.int32)
        npt.assert_allclose(Square(a, t).J0, 3.1e9)
        npt.assert_allclose(Rectangle(a, a, t).J0, 3.1e9)
        # A section of zero size
        self.assertEqual(Rectangle(0.0, 0.0, 0.0).J0, 0.0)


class TestIBeam(unittest.TestCase):
    def testProperties(self):
        # Two flanges of 2.0 x 0.3 and a web of 0.1 x 1.0
        beam = IBeam(2.0, 0.3, 1.0, 0.1)
        self.assertAlmostEqual(beam.Area, 2 * 2.0 * 0.3 + 1.0 * 0.1)
        self.assertAlmostEqual(beam.Ixx, 2 * (2.0 * 0.3**3 / 12 + 2.0 * 0.3 * 0.65**2) + 0.1 * 1.0**3 / 12)
        self.assertAlmostEqual(beam.Iyy, 2 * 0.3 * 2.0**3 / 12 + 1.0 * 0.1**3 / 12)
        self.assertAlmostEqual(beam.J0, (2 * 2.0 * 0.3**3 + 1.0 * 0.1**3) / 3)
        self.assertAlmostEqual(beam.CG, 0.8)


if __name__ == "__main__":
    unittest.main()
