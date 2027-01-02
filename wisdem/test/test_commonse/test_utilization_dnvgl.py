"""Buckling of cylinders after DNVGL-RP-C202, against its equations by hand."""

import unittest

import numpy as np
import numpy.testing as npt

from wisdem.commonse.utilization_dnvgl import CylinderBuckling

E, G, FY = 2.1e11, 2.1e11 / 2.6, 345e6  # Poisson ratio of 0.3
D, T, H = 8.0, 0.06, 4.0
GAMMA_F, GAMMA_M = 1.35, 1.1


def cylinder(n=3, **kwargs):
    one = np.ones(n)
    return CylinderBuckling(H * one, D * one, T * one, E=E * one, G=G * one, sigma_y=FY * one, gamma=GAMMA_F * GAMMA_M, gamma_f=GAMMA_F, **kwargs)


class TestCylinder(unittest.TestCase):
    def strengths(self):
        """Elastic buckling strength for axial stress and lateral pressure: 3.4.2 and Table 3-2"""
        r, v = D / 2, 0.3
        Z = H**2 / (r * T) * np.sqrt(1 - v**2)
        base = np.pi**2 * E / (12 * (1 - v**2)) * (T / H) ** 2
        axial = np.sqrt(1 + (0.5 * (1 + r / (150 * T)) ** -0.5 * 0.702 * Z) ** 2)
        lateral = 4 * np.sqrt(1 + (0.6 * 1.04 * np.sqrt(Z) / 4) ** 2)
        return axial * base, lateral * base

    def test_elastic(self):
        c = cylinder()
        npt.assert_allclose(c.fea, self.strengths()[0], rtol=1e-12)
        npt.assert_allclose(c.feh, self.strengths()[1], rtol=1e-12)

    def test_local_strength(self):
        """The closed form is the axial stress with which the shell buckles together with the pressure: both methods of 3.8.2 agree without bending."""
        c, hoop = cylinder(), -5e6
        f = c.unstiffened_limit(hoop)
        npt.assert_allclose(c.utilization_shell(-f, 0.0, hoop, 0.0) / c.gamma, 1.0, rtol=1e-6)
        npt.assert_allclose(c.unstiffened_limit(0.0), FY / np.sqrt(1 + (FY / c.fea) ** 2), rtol=1e-12)
        # no strength is left, and no numbers that are not real
        npt.assert_allclose(c.unstiffened_limit(-2 * FY), 0.01 * FY)

    def test_column(self):
        """Equations (3.8.2) to (3.8.7) for a short and a long column"""
        for length, slender in ((60.0, False), (250.0, True)):
            c = cylinder(length=length)
            A, I = np.pi / 4 * (D**2 - (D - 2 * T) ** 2), np.pi / 64 * (D**4 - (D - 2 * T) ** 4)
            sa, sm = 10e6, 120e6
            f = FY / np.sqrt(1 + (FY / self.strengths()[0]) ** 2)
            fE = np.pi**2 * E * I / (2 * length) ** 2 / A
            s = np.sqrt(f / fE)
            self.assertEqual(s > 1.34, slender)
            fkc = 0.9 / s**2 * f if slender else (1 - 0.28 * s**2) * f
            by_hand = GAMMA_F * sa / (fkc / GAMMA_M) + GAMMA_F * sm / (1 - GAMMA_F * sa / fE) / (f / GAMMA_M)
            y = c.run_buckling_checks(-sa * np.pi * D * T * np.ones(3), sm * I / (D / 2) * np.ones(3), np.zeros(3), np.zeros(3))
            npt.assert_allclose(y["Global"], by_hand, rtol=1e-12)
            self.assertTrue(np.all(y["Global"] < 2))

    def test_above_euler_load(self):
        """Never safe, and always worse with more load"""
        c = cylinder(length=250.0)
        load = np.linspace(0.5, 3.0, 40) * np.max(np.pi**2 * E * c.Ic / 500.0**2)
        u = [c.run_buckling_checks(-F * np.ones(3), 1e7 * np.ones(3), np.zeros(3), np.zeros(3))["Global"][0] for F in load]
        self.assertTrue(np.all(np.diff(u) > 0) and u[-1] > 1)

    def test_rings(self):
        """With rings the bending also reduces the local strength, which is the general method"""
        loads = (-1e7 * np.ones(3), 2e8 * np.ones(3), np.zeros(3), np.zeros(3))
        plain, ringed = (cylinder(length=60.0, ring_stiffeners=x).run_buckling_checks(*loads) for x in (False, True))
        npt.assert_array_equal(plain["Shell"], ringed["Shell"])
        self.assertTrue(np.all(ringed["Global"] > plain["Global"]))


if __name__ == "__main__":
    unittest.main()
