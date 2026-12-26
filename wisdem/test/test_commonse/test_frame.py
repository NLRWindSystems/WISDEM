"""Frames of beam elements with the functions that the components share."""

import unittest

import numpy as np
import numpy.testing as npt

from wisdem.commonse.frame import ModeShapes, frame_model


def chain(n):
    return np.c_[np.arange(n - 1), np.arange(1, n)]


class TestFoundation(unittest.TestCase):
    """Beam on springs along its length."""

    def deflection(self, n, k, L=40.0, EI=4e7, W=1e4):
        """Displacement and rotation of the end with a force W in the x-direction.  k has the springs of each element at both ends."""
        z = np.linspace(0.0, L, n + 1)
        section = np.tile([1.0, 1.0, 1.0, 1.0, EI, EI, 1.0, 1.0, 0.0], (n, 1))
        springs = np.zeros((n, 2, 6))
        springs[:, :, :2] = k[:, :, np.newaxis]
        force = np.zeros((n + 1, 6))
        force[-1, 0] = W
        model = frame_model(np.c_[0 * z, 0 * z, z], chain(n + 1), section, {0: [2, 5]}, foundation=springs,
                            cases=[dict(node_force=force)], shear=False)  # fmt: skip
        return model.static(0).disp[-1, [0, 4]]

    def testUniform(self):
        """Long beam: Hetenyi, Beams on Elastic Foundation."""
        k, EI, W, n = 2e6, 4e7, 1e4, 60
        b = (k / (4 * EI)) ** 0.25
        npt.assert_allclose(self.deflection(n, np.full((n, 2), k)), [2 * W * b / k, 2 * W * b**2 / k], rtol=2e-3)

    def testLinear(self):
        """Few elements with linear stiffness against many with constant stiffness."""
        ends = lambda n: np.linspace(4e6, 0.0, n + 1)
        fine = ends(600)
        fine = np.repeat(0.5 * (fine[:-1] + fine[1:]), 2).reshape(-1, 2)
        coarse = np.c_[ends(10)[:-1], ends(10)[1:]]
        npt.assert_allclose(self.deflection(10, coarse), self.deflection(600, fine), rtol=5e-3)


class TestLinearization(unittest.TestCase):
    """Products with directions against the whole Jacobian."""

    def testProduct(self):
        n = 6
        rng = np.random.default_rng(0)
        z = np.linspace(0.0, 50.0, n)
        section = np.tile([0.5, 0.25, 0.25, 4.0, 2.0, 2.2, 2e11, 8e10, 7850.0], (n - 1, 1))
        springs = np.zeros((n - 1, 2, 6))
        springs[0, :, :2] = 1e7
        base = np.r_[np.zeros(3), np.diag([1e8, 1e8, 1e9, 1e10, 1e10, 1e10]).ravel(), np.zeros(36)][np.newaxis]
        cases = [dict(gravity=np.array([0.0, 0.0, -9.8]), node_force=1e4 * rng.uniform(-1, 1, (n, 6))) for _ in range(2)]
        for geometric in (False, True):
            for fixed, support in (({0: "all"}, {}), ({}, dict(matrices=([0], base), foundation=springs))):
                with self.subTest(geometric=geometric, fixed=bool(fixed)):
                    model = frame_model(np.c_[0.01 * z, 0 * z, z], chain(n), section, fixed, cases=cases, geometric=geometric,
                                        masses=([n - 1], np.r_[1e5, 1.0, 0.5, 2.0, 1e6, 2e6, 3e6, 0, 0, 0][np.newaxis]), **support)  # fmt: skip
                    for k in range(2):
                        model.static(k)
                    model.modes(6, case=1)
                    results = ("disp", "reactions", "end_forces", "section_forces", "section_disp")
                    of = ["case{}.{}".format(k, v) for k in range(2) for v in results] + ["mass", "cg", "freq", "shapes"]
                    J = model.jacobian(of)
                    dx = {k: rng.uniform(-1, 1, (J["mass", k].shape[1], 3)) * (1.0 + np.abs(model.get(k)).reshape(-1, 1)) for k in model.inputs}
                    for some in (list(dx), ["xyz", "case1.node_force"], ["section", "case0.node_disp"]):
                        for names in (of, ["freq"]):  # frequencies alone take another path
                            y = model.linearize(names, some).product({k: dx[k] for k in some}, 3)
                            for k in names:
                                terms = [J[k, w] @ dx[w] for w in some]
                                tol = 1e-8 * np.max(np.sum(np.abs(terms), axis=0)) + 1e-20
                                npt.assert_allclose(y[k], np.sum(terms, axis=0), rtol=0, atol=tol, err_msg=k)


class TestModeShapes(unittest.TestCase):
    """Uniform vertical beam of unit length and stiffness, slightly stiffer in the x-direction."""

    def modes(self, n, springs=None, mass=None):
        """springs : stiffness of the first node, with numbers of 1e30 for fixed directions"""
        z = np.linspace(0.0, 1.0, n)
        # the x-direction bends about the local y-axis of vertical elements
        section = np.tile([1e4, 1.0, 1.0, 0.01, 1.2, 1.0, 1.0, 1.0, 1e-4], (n - 1, 1))
        springs = np.full(6, 1e30) if springs is None else np.asarray(springs)
        fixed = np.flatnonzero(springs == 1e30)
        K = np.diag(np.where(springs == 1e30, 0.0, springs))
        matrices = None if len(fixed) == 6 else ([0], np.r_[np.zeros(3), K.ravel(), np.zeros(36)][np.newaxis])
        masses = None if mass is None else ([0], np.r_[mass[0], np.zeros(3), mass[1:]][np.newaxis])
        model = frame_model(np.c_[0 * z, 0 * z, z], chain(n), section, {0: fixed} if len(fixed) else {}, masses=masses,
                            matrices=matrices, cases=[{}], shear=False)  # fmt: skip
        return model.modes(12)

    @staticmethod
    def exact(mode, s):
        """Cantilever with a displacement of 1 at the tip."""
        b = [1.8751040687, 4.6940911330][mode]
        c = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
        shape = lambda s: np.cosh(b * s) - np.cos(b * s) - c * (np.sinh(b * s) - np.sin(b * s))
        return shape(s) / shape(1.0), b**2 / (2 * np.pi)

    def testCantilever(self):
        s = np.linspace(0, 1, 21)
        modes = self.modes(31)
        x, y, torsion = (ModeShapes(modes, family, 2) for family in range(3))
        for shapes, EI in ((x, 1.2), (y, 1.0)):
            for i in range(2):
                y_exact, f = self.exact(i, s)
                npt.assert_allclose(shapes.freq[i], f * np.sqrt(EI), rtol=3e-3)  # the rotary inertia is not in the exact value
                npt.assert_allclose(s[:, np.newaxis] ** np.arange(2, 7) @ shapes.coeffs[i], y_exact, atol=5e-3)
                npt.assert_allclose(shapes.coeffs[i].sum(), 1.0)
        self.assertGreater(torsion.freq[0], 0.0)

    def testMovingBase(self):
        """The motion of a soft base is taken out of the shape: the base has no displacement and no slope."""
        modes = self.modes(31, [50.0, 50.0, 1e30, 20.0, 20.0, 1e30])
        part = ModeShapes(modes, 0, 1, nodes=np.arange(10, 31))
        for first, shapes in ((0, ModeShapes(modes, 0, 2)), (10, part)):
            s = np.linspace(0, 1, 31)[first:] - first / 30
            for i, m in enumerate(shapes.mode):
                u = modes.shapes[m, first:]
                bend = u[:, 0] - u[0, 0] - u[0, 4] * s
                bend /= bend[-1]
                fit = (s[:, np.newaxis] / s[-1]) ** np.arange(2, 7) @ shapes.coeffs[i]
                npt.assert_allclose(fit, bend, atol=5e-3 * np.max(np.abs(bend)))

    def testFloating(self):
        """Rigid-body modes are left out."""
        modes = self.modes(31, 1e-3 * np.ones(6), mass=np.array([100.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0]))
        self.assertEqual(np.count_nonzero(modes.is_rigid), 6)
        x, y = (ModeShapes(modes, family, 2, supports=False) for family in range(2))
        npt.assert_array_less(5, np.r_[x.mode, y.mode])
        npt.assert_allclose(x.coeffs.sum(axis=1), 1.0)
        npt.assert_allclose(y.freq[0], self.exact(0, 1.0)[1], rtol=0.05)  # the heavy base hardly moves

    def testFew(self):
        modes = self.modes(31)
        for family in range(3):
            q = ModeShapes(modes, family, 10)
            missing = q.mode < 0
            self.assertTrue(np.any(missing) and not np.all(missing))
            npt.assert_array_equal(q.freq[missing], 0.0)
            npt.assert_array_equal(q.coeffs[missing], 0.0)
        with self.assertLogs("wisdem/weis", level="WARNING"):  # not enough nodes for a polynomial
            x = ModeShapes(self.modes(4), 0, 1)
        self.assertGreater(x.freq[0], 0.0)
        npt.assert_array_equal(x.coeffs, 0.0)


if __name__ == "__main__":
    unittest.main()
