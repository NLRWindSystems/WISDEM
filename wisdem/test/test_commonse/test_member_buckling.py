import unittest

import numpy as np
import numpy.testing as npt

from wisdem.commonse.cross_sections import Rectangle
from wisdem.commonse.utilization_eurocode import memberBuckling


class TestMemberBuckling(unittest.TestCase):
    def member(self, L):
        s = Rectangle(8.0, 5.0, 0.03)
        return s, memberBuckling(8.0, 5.0, 0.03, L, s.Area, s.Ixx, s.Iyy, sigma_y=345e6, gamma_m=1.1)

    def testLimits(self):
        s, short = self.member(5.0)
        npt.assert_allclose(short.utilization(-s.Area * 345e6 / 1.1, 0.0, 0.0), 1.0)  # yield in compression
        npt.assert_allclose(short.utilization(0.0, 2 * s.Ixx / 5.0 * 345e6 / 1.1, 0.0), 1.0)  # and in bending
        npt.assert_allclose(short.utilization(0.0, 0.0, 2 * s.Iyy / 8.0 * 345e6 / 1.1), 1.0)
        npt.assert_allclose(short.utilization(1e6, 0.0, 0.0), 0.0)  # tension

    def testSlender(self):
        """A slender column carries less than the Euler load, and approaches it with its length."""
        s, long = self.member(3000.0)
        euler = np.pi**2 * 200e9 * s.Ixx / 1500.0**2
        capacity = 1e5 / long.utilization(-1e5, 0.0, 0.0) * 1.1
        self.assertTrue(0.9 * euler < capacity < euler)
        self.assertGreater(long.utilization(-0.5 * euler, 1e6, 0.0), long.utilization(-0.5 * euler, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
