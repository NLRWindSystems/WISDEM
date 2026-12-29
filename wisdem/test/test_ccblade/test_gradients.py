"""Derivatives of CCBlade compared with the complex step method."""

import os
import unittest

import numpy as np

from wisdem.ccblade.ccblade import CCAirfoil, CCBlade
from wisdem.inputs.validation import load_geometry_yaml

STEP = 1e-30
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
VECTORS = ["r", "chord", "theta", "precurve", "presweep"]
SCALARS = {
    "precone": "precone",
    "tilt": "tilt",
    "hubHt": "hubHt",
    "Rhub": "Rhub",
    "Rtip": "Rtip",
    "precurveTip": "precurveTip",
    "presweepTip": "presweepTip",
    "yaw": "yaw",
    "shear": "shearExp",
}
CASES = ["Uinf", "Omega", "pitch"]


def airfoils():
    names = ["Cylinder1", "Cylinder2", "DU40_A17", "DU35_A17", "DU30_A17", "DU25_A17", "DU21_A17", "NACA64_A17"]
    data = load_geometry_yaml(os.path.join(ROOT, "examples", "02_reference_turbines", "nrel5mw.yaml"))["airfoils"]
    af = {}
    for a in data:
        if a["name"] in names:
            p = a["polars"][0]["re_sets"][0]
            c = [p[k]["values"] for k in ("cl", "cd", "cm")]
            af[a["name"]] = CCAirfoil(p["cl"]["grid"], [p["re"]], *c)
    return [af[names[i]] for i in [0, 0, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7]]


class TestMissingMoment(unittest.TestCase):
    def test_nan_table(self):
        alpha = np.linspace(-180.0, 180.0, 73)
        cl, cd = np.sin(np.radians(2 * alpha)), 0.01 + np.sin(np.radians(alpha)) ** 2
        ref = CCAirfoil(alpha, [1e6], cl, cd)
        af = CCAirfoil(alpha, [1e6], cl, cd, np.full(alpha.size, np.nan, dtype=object))
        np.testing.assert_allclose(af.evaluate(0.1, 1e6, return_cm=True), ref.evaluate(0.1, 1e6))
        cm = np.zeros(alpha.size)
        cm[3] = np.nan
        with self.assertRaises(ValueError):
            CCAirfoil(alpha, [1e6], cl, cd, cm)


class TestGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.af = airfoils()

    def inputs(self, **changes):
        r = np.r_[2.8667, 5.6, 8.3333, np.linspace(11.75, 52.75, 11), 56.1667, 58.9, 61.6333]
        chord = [3.542, 3.854, 4.167, 4.557, 4.652, 4.458, 4.249, 4.007, 3.748, 3.502, 3.256, 3.010, 2.764, 2.518, 2.313,
                 2.086, 1.419]  # fmt: skip
        theta = [13.308, 13.308, 13.308, 13.308, 11.480, 10.162, 9.011, 7.795, 6.544, 5.361, 4.188, 3.125, 2.319, 1.526,
                 0.863, 0.370, 0.106]  # fmt: skip
        x = dict(r=r, chord=np.array(chord), theta=np.array(theta), precurve=np.linspace(0, 4.9, 17) ** 2 / 10)
        x.update(presweep=np.linspace(0, 1.5, 17), precurveTip=2.6, presweepTip=1.6, Rhub=1.5, Rtip=63.0)
        x.update(precone=2.5, tilt=-5.0, yaw=3.0, shearExp=0.2, hubHt=80.0)
        x.update(Uinf=np.array([10.0]), Omega=np.array([11.0]), pitch=np.array([1.0]), azimuth=70.0)
        x.update(changes)
        return x

    def run_case(self, x, derivatives=False, coefficients=True):
        cases = ("Uinf", "Omega", "pitch", "azimuth")
        rotor = CCBlade(af=self.af, nSector=5, derivatives=derivatives, **{k: v for k, v in x.items() if k not in cases})
        one = [x[k][0] if np.size(x[k]) < 17 else x[k] for k in cases[:3]]
        loads, dloads = rotor.distributedAeroLoads(*one, x["azimuth"])
        if np.size(x["Uinf"]) == 17:
            return loads, dloads, {}, {}
        return (loads, dloads, *rotor.evaluate(x["Uinf"], x["Omega"], x["pitch"], coefficients=coefficients))

    def check(self, coefficients=True, **changes):
        x = self.inputs(**changes)
        loads, dloads, totals, dtotals = self.run_case(x, True, coefficients)
        names = {**{k: k for k in VECTORS + CASES}, **SCALARS, "azimuth": "azimuth"}
        for old, name in names.items():
            for j in range(np.size(x[name])):
                y = {k: np.array(v, dtype=complex) if np.ndim(v) else v for k, v in x.items()}
                if np.ndim(y[name]):
                    y[name][j] += 1j * STEP
                else:
                    y[name] = y[name] + 1j * STEP
                a, _, b, _ = self.run_case(y, False, coefficients)
                for k in ("Np", "Tp"):
                    exact = dloads["d" + k]["d" + old]
                    if old in CASES and np.size(x[name]) > 1 and exact.shape[1] == 1:
                        exact = exact if j == 0 else np.zeros_like(exact)  # loads are for the first case
                    self.compare(a[k].imag / STEP, exact[:, min(j, exact.shape[1] - 1)], loads[k], (k, old, j))
                if old != "azimuth":
                    for k in dtotals:
                        self.compare(b[k[1:]].imag / STEP, dtotals[k]["d" + old][:, j], totals[k[1:]], (k, old, j))

    def compare(self, step, exact, value, message):
        scale = max(np.max(np.abs(exact)), 1e-3 * np.max(np.abs(value)), 1e-12)
        self.assertLess(np.max(np.abs(step - exact)) / scale, 1e-8, message)

    def test_rotating(self):
        self.check(Uinf=np.array([10.0, 14.0]), Omega=np.array([11.0, 12.1]), pitch=np.array([1.0, 9.0]))

    def test_end_sections_at_hub_and_tip(self):
        r = self.inputs()["r"]
        r[0], r[-1] = 1.5, 63.0
        self.check(r=r)

    def test_no_curvature(self):
        zero = np.zeros(17)
        self.check(precurve=zero, presweep=zero, precurveTip=0.0, presweepTip=0.0, yaw=0.0)

    def test_not_rotating(self):
        self.check(coefficients=False, Omega=np.array([0.0]), pitch=np.array([80.0]))

    def test_wind_speed_per_section(self):
        self.check(Uinf=np.linspace(9.0, 11.0, 17))


if __name__ == "__main__":
    unittest.main()
