import unittest

import numpy as np
import numpy.testing as npt

import wisdem.floatingse.equilibrium as eq
from wisdem.commonse import gravity
from wisdem.floatingse.mooring import MooringSystem, symmetric_mooring
from wisdem.test.test_floatingse.partials import problem
from wisdem.test.test_floatingse.test_mooring import chain


class TestEquilibrium(unittest.TestCase):
    def setUp(self):
        """A spar like the one of OC3, whose weight and mooring pull are the same as its buoyancy."""
        self.mooring, nodes = symmetric_mooring(3, 3, 5.2, 70.0, 853.87, 320.0)
        inputs = chain(self.mooring, nodes, 902.2, depth=320.0)
        lines = dict(line_diameter=0.09, line_mass_density=77.7066, line_stiffness=384.243e6)
        self.inputs = {k: v for k, v in inputs.items() if k in MooringSystem.names}
        self.inputs.update({k: v * np.ones(3) for k, v in lines.items()})
        r, V = 3.25, 8029.0
        pull = -MooringSystem({k: np.atleast_1d(v) for k, v in self.inputs.items()}, self.mooring).move(np.zeros(6))[2]
        area, second = np.pi * r**2, np.pi / 4.0 * r**4
        self.mass = 1025.0 * V - pull / gravity
        self.inputs.update(
            system_mass=self.mass, system_center_of_mass=[0.0, 0.0, -78.0], platform_displacement=V, platform_center_of_buoyancy=[0.0, 0.0, -62.0],
            platform_waterplane=[area, 0.0, 0.0, second, second, 0.0], transition_node=[0.0, 0.0, 10.0], turbine_mass=6e5, turbine_cg=[0.0, 0.0, 74.0],
        )  # fmt: skip

    def solve(self, F, M, **change):
        F, M = np.array(F, dtype=float).T, np.array(M, dtype=float).T  # without the weight of the turbine
        weight = 6e5 * gravity
        F[2] -= weight
        opt = {"mooring": self.mooring, "WISDEM": {"n_dlc": F.shape[1]}}
        return problem(eq.PlatformEquilibrium(options=opt), {**self.inputs, "turbine_F": F, "turbine_M": M, **change})

    def forces(self, p, k):
        """Balance of forces and moments about the origin, from the outputs."""
        x = p["platform_offset"][:, k]
        R = eq.rotation(x[3:])
        points = R @ self.inputs["mooring_nodes"][:3].T + x[:3, np.newaxis]
        load = p["mooring_load"][:, :, k]
        turbine = np.array([p["turbine_F"][0, k], p["turbine_F"][1, k], p["turbine_F"][2, k] + 6e5 * gravity])
        cg, cb = (R @ self.inputs[f"{i}_center_of_{j}"] + x[:3] for i, j in (("system", "mass"), ("platform", "buoyancy")))
        r = 3.25
        # The waterplane is a disk that turns with the platform
        z = np.array([0.0, 0.0, 1.0])
        area = np.pi * r**2
        buoyancy = 1025.0 * gravity * 8029.0
        total = load.sum(axis=0) + turbine + z * (buoyancy - self.mass * gravity - 1025.0 * gravity * area * x[2])
        moment = np.cross(points.T, load).sum(axis=0) + np.cross(R @ [0.0, 0.0, 10.0] + x[:3], turbine) + p["turbine_M"][:, k]
        moment += np.cross(cg, -self.mass * gravity * z) + np.cross(cb, buoyancy * z)
        moment += np.cross(x[:3], -1025.0 * gravity * area * x[2] * z)
        moment -= 1025.0 * gravity * np.pi / 4.0 * r**4 * np.cross(R @ [R[2, 0], R[2, 1], 0.0], z)
        return total, moment

    def testNoLoad(self):
        p = self.solve([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])
        npt.assert_allclose(p["platform_offset"], 0.0, atol=1e-6)

    def testSmallLoad(self):
        """The motions follow from the stiffness of buoyancy, weight and mooring lines."""
        F, M = np.array([1e3, 4e2, 2e3]), np.array([-1e4, 5e4, 1e4])
        p = self.solve([F], [M])
        x = self.inputs
        K = eq.hydrostatic_stiffness(1025.0, 8029.0, np.array(x["platform_center_of_buoyancy"]), np.array(x["platform_waterplane"]))
        K = K + eq.weight_stiffness(self.mass, np.array(x["system_center_of_mass"]))
        K = K + MooringSystem({k: np.atleast_1d(v) for k, v in x.items()}, self.mooring).stiffness()
        expect = np.linalg.solve(K, eq.wrench(np.array([0.0, 0.0, 10.0]), F) + np.r_[np.zeros(3), M])
        npt.assert_allclose(p["platform_offset"][:, 0], expect, rtol=2e-2, atol=1e-5)

    def testLargeLoad(self):
        """Forces and moments are in balance, for a sum that is not the one of the component."""
        p = self.solve([[8e5, 0.0, 0.0], [5e5, 3e5, 1e5]], [[0.0, 6.4e7, 0.0], [-2e7, 4e7, 2e6]])
        for k in range(2):
            total, moment = self.forces(p, k)
            npt.assert_allclose(total, 0.0, atol=1.0)
            npt.assert_allclose(moment, 0.0, atol=1e3)
        surge, sway, heave, roll, pitch, yaw = p["platform_offset"][:, 0]
        npt.assert_allclose([sway, roll, yaw], 0.0, atol=1e-6)
        self.assertTrue(10.0 < surge < 60.0 and 3.0 < np.rad2deg(pitch) < 8.0)
        # The lines up-wind carry the load
        self.assertGreater(np.ptp(p["mooring_tension"][:, 0]), 1e5)

    def testDerivatives(self):
        """Totals against the equilibrium for other inputs, forward and reverse."""
        p = self.solve([[8e5, 1e5, 0.0], [5e5, 3e5, 1e5]], [[1e6, 6.4e7, 0.0], [-2e7, 4e7, 2e6]])
        of = ["platform_offset", "mooring_load", "mooring_tension"]
        wrt = ["unstretched_length", "line_mass_density", "mooring_nodes", "system_mass", "system_center_of_mass", "platform_displacement",
               "platform_waterplane", "platform_center_of_buoyancy", "turbine_F", "turbine_M", "turbine_mass", "transition_node", "water_depth"]  # fmt: skip
        J = p.compute_totals(of, wrt)
        rng = np.random.default_rng(0)
        for name in wrt:
            x = p[name].copy()
            step = 1e-4 * rng.uniform(0.5, 1.0, x.shape) * np.abs(x)
            sides = []
            for sign in (1.0, -1.0):
                p[name] = x + sign * step
                p.run_model()
                sides.append([p[k].copy() for k in of])
            p[name] = x
            for k, above, below in zip(of, *sides):
                fd = 0.5 * (above - below).ravel()
                npt.assert_allclose(J[k, name] @ step.ravel(), fd, rtol=0, atol=0.01 * np.abs(fd).max() + 1e-7 * np.abs(above).max(), err_msg=f"{k} {name}")

    def testUnstable(self):
        """A platform that would capsize gives a warning.  Without it the heel against the load could look harmless."""
        with self.assertLogs("wisdem/weis", "WARNING") as log:
            p = self.solve([[8e5, 0.0, 0.0]], [[0.0, 6.4e7, 0.0]], system_center_of_mass=[0.0, 0.0, -30.0])
        self.assertRegex(log.output[-1], "not stable")
        self.assertTrue(np.all(np.isfinite(p["platform_offset"])))
        with self.assertNoLogs("wisdem/weis", "WARNING"):
            self.solve([[8e5, 0.0, 0.0]], [[0.0, 6.4e7, 0.0]])


if __name__ == "__main__":
    unittest.main()
