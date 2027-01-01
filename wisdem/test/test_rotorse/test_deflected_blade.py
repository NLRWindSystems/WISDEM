"""Loads on the bent and twisted blade, and the shear center and torsional stiffness that its twist needs."""

import os
import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

from wisdem.ccblade.ccblade_component import CCBladeLoads
from wisdem.commonse import gravity
from wisdem.precomp.shear_flow import shear_flow
from wisdem.rotorse.deflected_blade import Acceleration, DeflectedBladeLoads
from wisdem.test.test_ccblade.test_om_gradients import assert_partials

HERE = os.path.dirname(os.path.abspath(__file__))


def matrices(EA, edge, flap, GJ, kx, ky, tension, shear, coupling=0.0):
    """Stiffness matrices at the reference axis, with tension and shear center (x, y) and a stiffness that couples flap and torsion"""
    n = len(EA)
    K = np.zeros((n, 6, 6))
    (xt, yt), (xs, ys) = tension, shear
    K[:, 0, 0], K[:, 1, 1], K[:, 2, 2] = kx, ky, EA
    K[:, 3, 3], K[:, 4, 4], K[:, 3, 4] = edge + EA * yt**2, flap + EA * xt**2, -EA * xt * yt
    K[:, 2, 3], K[:, 2, 4] = EA * yt, -EA * xt
    K[:, 0, 5], K[:, 1, 5], K[:, 5, 5] = -kx * ys, ky * xs, GJ + kx * ys**2 + ky * xs**2
    K[:, 4, 5] = coupling
    return K + np.triu(K, 1).swapaxes(1, 2)


def inertia(mass, center, edge, flap):
    n = len(mass)
    I = np.zeros((n, 6, 6))
    x, y = center
    I[:, [0, 1, 2], [0, 1, 2]] = mass[:, None]
    I[:, 0, 5], I[:, 1, 5], I[:, 2, 3], I[:, 2, 4] = -mass * y, mass * x, mass * y, -mass * x
    I[:, 3, 3], I[:, 4, 4] = edge + mass * y**2, flap + mass * x**2
    I[:, 3, 4], I[:, 5, 5] = -mass * x * y, I[:, 3, 3] + I[:, 4, 4]
    return I + np.triu(I, 1).swapaxes(1, 2)


def problem(cls=DeflectedBladeLoads, options=None, **values):
    """A flexible blade of 70 m in a sheared and inclined wind"""
    data = np.load(os.path.join(HERE, "..", "test_ccblade", "smaller_dataset.npz"), allow_pickle=True)
    cl, cd, cm = (np.moveaxis(data[k][:, :, :, np.newaxis], 0, 1)[:, :, :, 0] for k in ("cl", "cd", "cm"))
    # more stations than in the data
    n, fine = 17, np.linspace(0.0, 1.0, 17)
    more = lambda y: np.apply_along_axis(lambda v: np.interp(fine, (data["r"] - data["r"][0]) / np.ptp(data["r"]), v), 0, y)
    cl, cd, cm, r, chord, theta = (more(y) for y in (cl, cd, cm, data["r"], data["chord"], data["theta"]))
    n_aoa, n_Re = cl.shape[1:]
    options = {"WISDEM": {"RotorSE": {"n_span": n, "n_aoa": n_aoa, "n_Re": n_Re, **(options or {})}}}
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", cls(modeling_options=options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    s = (r - r[0]) / (r[-1] - r[0])
    thin = (1.0 - 0.9 * s) ** 2
    inputs = dict(airfoils_aoa=data["aoa"], airfoils_Re=data["Re"], airfoils_cl=cl, airfoils_cd=cd, airfoils_cm=cm - 0.05 * cl)
    inputs.update(r=r, chord=chord, theta=theta, V_load=9.0, Omega_load=9.0, pitch_load=1.0, azimuth_load=30.0)
    inputs.update(Rhub=1.0, Rtip=70.0, hub_height=100.0, precone=2.0, tilt=5.0, yaw=3.0, shearExp=0.2, rho=1.225, mu=1.8e-5)
    inputs.update(precurve=-3.0 * s**2, precurveTip=-3.1, presweep=0.5 * s**2, presweepTip=0.6, nBlades=3, nSector=4)
    inputs.update(section_offset_y=(0.5 - 0.1 * s) * chord)
    inputs["K"] = matrices(1e10 * thin, 1.5e10 * thin**1.5, 3e9 * thin**2, 3e8 * thin**2, 6e8 * thin, 1.2e9 * thin, (0.05, 0.3 - 0.2 * s),
                           (0.03, -0.1), 1e7 * thin**2)  # fmt: skip
    inputs["I"] = inertia(700.0 * thin, (0.02, 0.35 - 0.2 * s), 900.0 * thin**2, 300.0 * thin**2)
    inputs.update(values)
    names = {k.split(".")[-1] for k, _ in prob.model.list_inputs(out_stream=None, prom_name=True)}
    for k in (names | set(prob.model.comp._discrete_inputs)) & set(inputs):
        prob[k] = inputs[k]
    prob.run_model()
    return prob


class TestDeflectedBlade(unittest.TestCase):
    def test_partials(self):
        prob = problem()
        self.assertGreater(np.max(np.abs(prob["dx"])), 3.0)  # large deflections
        self.assertGreater(np.max(np.abs(prob["twist_deflection"])), 0.5)
        assert_partials(prob.model.comp)

    def test_shape_and_loads_fit(self):
        """CCBlade gives the same loads for the final shape of the blade"""
        prob = problem(precone=0.0)
        p = {k: prob[k] + prob[d] for k, d in (("precurve", "dx"), ("presweep", "dy"), ("r", "dz"))}
        tips = {tip: prob[tip] + prob[d][-1] for tip, d in (("precurveTip", "dx"), ("Rtip", "dz"))}
        rigid = problem(CCBladeLoads, precone=0.0, theta=prob["theta"] + prob["twist_deflection"], precurve=p["precurve"], r=p["r"], **tips)
        # the loads are per length and in the axes of the undeformed blade: compare the total forces
        for total in (False, True):
            forces = []
            for q, f in ((prob, "undeformed"), (rigid, "deformed")):
                x, y, z = q["precurve"], q["presweep"] if q is prob else p["presweep"], q["r"]
                h = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)
                a = np.arctan2(-np.diff(x), np.diff(z))
                a = np.r_[a[0], 0.5 * (a[1:] + a[:-1]), a[-1]]
                w = np.r_[h[0], h[1:] + h[:-1], h[-1]] / 2.0
                Px, Pz = q["loads_Px"], q["loads_Pz"]
                forces.append([np.sum(w * (Px * np.cos(a) - Pz * np.sin(a))), np.sum(w * q["loads_Py"]), np.sum(w * (Px * np.sin(a) + Pz * np.cos(a)))])  # fmt: skip
        npt.assert_allclose(forces[0][:2], forces[1][:2], rtol=5e-3)
        npt.assert_allclose(forces[0][2], forces[1][2], atol=5e-3 * forces[0][0])

    def test_stiff_blade(self):
        """Without deflection the loads are those of CCBladeLoads"""
        K = 1e6 * problem()["K"]
        prob, rigid = problem(K=K, presweep=0.0, presweepTip=0.0), problem(CCBladeLoads)
        for k in ("loads_Px", "loads_Py", "loads_Pz"):
            npt.assert_allclose(prob[k], rigid[k], atol=1e-4 * np.max(rigid["loads_Px"]))
        self.assertLess(np.max(np.abs(prob["dx"])), 1e-4)

    def cantilever(self, **values):
        """Uniform straight blade that only carries its weight, across its axis, and its properties"""
        n, one = 17, np.ones(17)
        data = dict(precurve=0.0, precurveTip=0.0, presweep=0.0, presweepTip=0.0, precone=0.0, tilt=0.0, yaw=0.0, theta=0.0, pitch_load=0.0,
                    Omega_load=1e-6, V_load=1e-3, rho=1e-9, azimuth_load=90.0, r=np.linspace(1.0, 69.9, n))  # fmt: skip
        data.update(K=matrices(1e12 * one, 4e11 * one, 2e11 * one, 1e10 * one, 1e13 * one, 1e13 * one, (0.0, 0.0), (0.0, 0.0)))
        data.update(I=inertia(500.0 * one, (0.0, 0.0), 0.0 * one, 0.0 * one))
        data.update(values)
        prob = problem(**data)
        return prob, prob["r"][-1] - prob["r"][0], 500.0 * gravity

    def test_weight(self):
        prob, L, q = self.cantilever()
        npt.assert_allclose(np.abs(prob["dy"][-1]), q * L**4 / 8 / 4e11, rtol=6e-3)
        npt.assert_allclose(prob["dx"], 0.0, atol=1e-6)
        # with a pitch of 90 degrees the flapwise stiffness counts
        prob, L, q = self.cantilever(pitch_load=90.0)
        npt.assert_allclose(np.abs(prob["dy"][-1]), q * L**4 / 8 / 2e11, rtol=6e-3)

    def test_twist(self):
        """The weight beside the shear center twists the blade"""
        one, x = np.ones(17), 0.4
        straight = self.cantilever()[0]
        moved = inertia(500.0 * one, (x, 0.0), 0.0 * one, 0.0 * one)
        prob, L, q = self.cantilever(I=moved)
        angle = np.degrees(q * x * L**2 / 2 / 1e10)
        npt.assert_allclose(np.abs(prob["twist_deflection"][-1]), angle, rtol=6e-3)
        # and does not if the shear center moves too
        K = matrices(1e12 * one, 4e11 * one, 2e11 * one, 1e10 * one, 1e13 * one, 1e13 * one, (0.0, 0.0), (x, 0.0))
        npt.assert_allclose(self.cantilever(I=moved, K=K)[0]["twist_deflection"], 0.0, atol=0.01 * angle)
        npt.assert_allclose(straight["twist_deflection"], 0.0, atol=1e-9)

    def test_acceleration(self):
        """Fixed points of a linear step that would diverge without it"""
        A = np.array([[0.2, 0.9, 0.0], [-0.8, -1.4, 0.3], [0.1, 0.0, 0.5]])
        b = np.array([1.0, 2.0, 3.0]) + 1e-30j * np.array([0.5, 0.0, 1.0])
        x, steps = np.zeros(3, complex), Acceleration()
        for _ in range(20):
            x = steps(x, A @ x + b - x)
        exact = np.linalg.solve(np.eye(3) - A, np.stack((b.real, b.imag), axis=1))
        npt.assert_allclose(np.stack((x.real, x.imag), axis=1), exact, rtol=1e-8)


class TestShearFlow(unittest.TestCase):
    G, E, t, R = 5e9, 1.2e10, 0.004, 1.5

    def tube(self, web=None, half=False, n=400, shift=0.0):
        """Thin tube, or a half of it that is open toward the leading edge, with a web in its middle or across its ends"""
        # nodes from the nose to the trailing edge on the upper, then the lower surface; y points to the leading edge
        angle = np.linspace(0.5 * np.pi if half else 0.0, np.pi, n + 1)
        y, z = self.R * np.cos(angle) + shift, self.R * np.sin(angle)
        T, h = self.t, []
        for side in (-1.0, 1.0):
            Y, Z = y, -side * z
            h.append([0.5 * (Y[1:] + Y[:-1]), 0.5 * (Z[1:] + Z[:-1]), np.hypot(np.diff(Y), np.diff(Z)), np.arctan(np.diff(Z) / np.diff(Y))])
        seg = np.concatenate(h, axis=1)
        nose = [0, n + 1] if half else [0, 0]
        low = np.r_[nose[1], nose[1] + np.arange(1, n) + (0 if half else n), n]
        a, b = np.r_[np.arange(n), low[:-1]], np.r_[np.arange(1, n + 1), low[1:]]
        n_nodes = 2 * n + (1 if half else 0)
        lam = np.tile(np.array([self.E * T, 0.5 * self.E * T**2] + [0.0] * 11 + [self.G * T, T])[:, None], (1, 2 * n))
        side, shell = np.repeat([-1.0, 1.0], n), np.ones(2 * n, bool)
        if web:  # with a fraction of the stiffness of the wall
            k = 0 if half else n // 2
            seg = np.c_[seg, [y[k], 0.0, 2 * z[k], -0.5 * np.pi]]
            a, b = np.r_[a, low[k]], np.r_[b, k]
            lam = np.c_[lam, web * lam[:, 0]]
            lam[1, -1], lam[-1, -1] = 0.0, T
            side, shell = np.r_[side, 1.0], np.r_[shell, False]
        return shear_flow(*seg, lam, side, shell, np.zeros(len(a), int), np.stack((a, b)), np.array([n_nodes]))[:, 0]

    def test_tube(self):
        r = self.R - 0.5 * self.t
        GJ = 2 * np.pi * self.G * self.t * r**3
        npt.assert_allclose(self.tube()[0], GJ, rtol=2e-3)
        npt.assert_allclose(self.tube()[1:], 0.0, atol=1e-6)
        # a web in the middle has no shear flow, and the center moves with the section
        npt.assert_allclose(self.tube(web=1.0)[0], GJ, rtol=2e-3)
        npt.assert_allclose(self.tube(shift=0.7)[1:], [0.0, -0.7], atol=1e-6)

    def test_half_tube(self):
        # closed: 4 A^2 / (sum of length / stiffness)
        r = self.R - 0.5 * self.t
        GJ = 4 * (0.5 * np.pi * r**2) ** 2 * self.G * self.t / (np.pi * r + 2 * r)
        npt.assert_allclose(self.tube(web=1.0, half=True)[0], GJ, rtol=5e-3)
        # open: the shear center is outside of the arc, at 4 r / pi from the middle of the circle
        npt.assert_allclose(self.tube(web=1e-9, half=True)[2], 4 * r / np.pi, rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
