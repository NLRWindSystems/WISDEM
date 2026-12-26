import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials

import wisdem.commonse.cnumpy as cnp
from wisdem.commonse.component import NULL, ExplicitComponent, MatrixFreeComponent
from wisdem.commonse.solvers import bracketed_newton, brentq, newton


class Example(MatrixFreeComponent):
    def setup(self):
        self.add_input("a", np.array([1.0, -2.0, 3.0]), units="m")
        self.add_input("b", 2.0)
        self.add_discrete_input("power", 2)
        self.add_output("y", np.zeros((3, 2)))
        self.add_output("z", 0.0, units="m")
        self.calls = 0

    def setup_partials(self):
        self.declare_partials("*", "*")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        self.calls += 1
        a, b = inputs["a"], cnp.scalar(inputs["b"])
        outputs["y"][:, 0] = b * cnp.abs(a) ** discrete_inputs["power"]
        outputs["y"][:, 1] = cnp.sqrt(a**2 + b)
        outputs["z"] = cnp.sum(a) / b


class ExampleFD(Example):
    derivative_method = "fd"


class ExampleForward(Example):
    derivative_method = "fd"
    fd_step = 1e-7
    fd_form = "forward"


class NotAnalytic(ExplicitComponent):
    def setup(self):
        self.add_input("a", 1.0)
        self.add_output("y", 1.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        outputs["y"] = float(inputs["a"][0]) ** 2


class NotDeclared(ExplicitComponent):
    def setup(self):
        self.add_input("a", 1.0)
        self.add_output("y", 1.0)

    def compute(self, inputs, outputs):
        outputs["y"] = 2.0 * inputs["a"]


def problem(component, mode="fwd"):
    p = om.Problem(reports=False)
    p.model.add_subsystem("c", component, promotes=["*"])
    p.setup(mode=mode)
    p.set_val("power", 3) if isinstance(component, Example) else None
    p.run_model()
    return p


def truth(a=np.array([1.0, -2.0, 3.0]), b=2.0):
    ya, yb = np.zeros((3, 2, 3)), np.zeros((3, 2, 1))
    for i in range(3):
        ya[i, 0, i], ya[i, 1, i] = 3 * b * a[i] * abs(a[i]), a[i] / np.sqrt(a[i] ** 2 + b)
    yb[:, 0, 0], yb[:, 1, 0] = abs(a) ** 3, 0.5 / np.sqrt(a**2 + b)
    return {("y", "a"): ya.reshape(6, 3), ("y", "b"): yb.reshape(6, 1), ("z", "a"): np.full((1, 3), 1 / b),
            ("z", "b"): np.array([[-np.sum(a) / b**2]])}


class TestComponent(unittest.TestCase):
    def testNoDenseStorage(self):
        """The declared partials take no memory, and check_partials finds the derivatives."""
        p = om.Problem(reports=False)
        c = p.model.add_subsystem("c", Example(), promotes=["*"])
        p.setup(force_alloc_complex=True)
        p.run_model()
        p.compute_totals(["y"], ["a"])
        self.assertEqual(len(c._subjacs_info), 4)
        self.assertTrue(all(meta["val"].strides == (0, 0) for meta in c._subjacs_info.values()))
        data = p.check_partials(out_stream=None, method="cs")
        self.assertGreater(np.abs(data["c"]["y", "a"]["J_fwd"]).max(), 1.0)
        assert_check_partials(data, atol=1e-10, rtol=1e-10)

    def testDerivatives(self):
        for cls, tol in ((Example, 1e-14), (ExampleFD, 1e-6), (ExampleForward, 1e-5)):
            for mode in ("fwd", "rev"):
                with self.subTest(cls=cls.__name__, mode=mode):
                    J = problem(cls(), mode).compute_totals(of=["y", "z"], wrt=["a", "b"])
                    for key, v in truth().items():
                        npt.assert_allclose(J[key], v, rtol=tol, atol=tol)

    def testInputsChange(self):
        """Nothing is reused when a value changes, including discrete ones."""
        p = problem(Example())
        p.compute_totals(of=["y"], wrt=["a"])
        p.set_val("a", [2.0, 1.0, -1.0])
        p.run_model()
        J = p.compute_totals(of=["y"], wrt=["a"])
        npt.assert_allclose(J["y", "a"], truth(np.array([2.0, 1.0, -1.0]))["y", "a"], atol=1e-14)
        p.set_val("power", 1)
        p.run_model()
        J = p.compute_totals(of=["y"], wrt=["a"])
        npt.assert_allclose(J["y", "a"][::2], 2.0 * np.diag([1.0, 1.0, -1.0]), atol=1e-14)

    def testOneEvaluationPerDirection(self):
        p = om.Problem(reports=False)
        p.model.add_subsystem("x", om.ExecComp("a = q * w", q=1.0, a={"shape": 3, "units": "m"}, w=np.arange(3.0)), promotes=["a", "q"])
        c = p.model.add_subsystem("c", Example(), promotes=["*"])
        p.setup(mode="fwd")
        p.run_model()
        c.calls = 0
        p.compute_totals(of=["y", "z"], wrt=["q"])
        self.assertEqual(c.calls, 1)

    def testFiller(self):
        p = problem(Example(), "rev")
        p.set_val("a", [1.0, 2.0, NULL])
        p.run_model()
        J = p.compute_totals(of=["z"], wrt=["a"])  # filler is not a variable
        npt.assert_allclose(J["z", "a"], [[0.5, 0.5, 0.0]])

    def testMessage(self):
        p = problem(NotAnalytic())
        with self.assertRaisesRegex(Exception, "does not work with complex numbers"):
            p.compute_totals(of=["y"], wrt=["a"])


    def testNotDeclared(self):
        """Derivatives that nobody declared are zero for OpenMDAO."""
        with self.assertRaisesRegex(Exception, "define setup_partials"):
            problem(NotDeclared())

    def testColumns(self):
        """Finite differences of slow models serve all design variables."""
        p = om.Problem(reports=False)
        p.model.add_subsystem("x", om.ExecComp("b = q + 2 * r + 3 * s"), promotes=["*"])
        c = p.model.add_subsystem("c", ExampleFD(), promotes=["*"])
        p.setup(mode="fwd")
        p.run_model()
        c.calls = 0
        p.compute_totals(of=["y", "z"], wrt=["q", "r", "s"])
        self.assertEqual(c.calls, 2)


class TestSolvers(unittest.TestCase):
    def testBrentq(self):
        h = 1e-30
        self.assertAlmostEqual(brentq(lambda x: x**2 - 2.0, 0.0, 2.0), np.sqrt(2.0), 10)
        x = brentq(lambda x, p: x**2 - p, 0.0, 2.0, args=(2.0 + 1j * h,))
        self.assertAlmostEqual(x.imag / h, 0.5 / np.sqrt(2.0), 8)

    def testNewton(self):
        h, p = 1e-30, np.array([2.0, 3.0, 9.0])
        npt.assert_allclose(newton(lambda x: x**2 / p - 1.0, np.ones(3)), np.sqrt(p), rtol=1e-12)
        x = newton(lambda x: x**2 / (p + 1j * h * np.arange(3)) - 1.0, np.ones(3))
        npt.assert_allclose(x.imag / h, 0.5 * np.arange(3) / np.sqrt(p), rtol=1e-8)

    def testNewtonWithoutRoot(self):
        x = newton(lambda x: np.array([x[0] ** 2 + 1.0, x[1] - 2.0]) + 1e-30j, np.array([0.5, 0.5]))
        self.assertEqual(x[0].imag, 0.0)
        npt.assert_allclose(x[1], 2.0 - 1e-30j, rtol=1e-12)

    def testBracketedNewton(self):
        p = np.array([0.5, 2.0, 7.0])
        x, ok = bracketed_newton(lambda x, i: (p[i] - x**3, -3 * x**2), np.ones(3), 0.0, 3.0, falling=True)
        self.assertTrue(np.all(ok))
        npt.assert_allclose(x, np.cbrt(p), rtol=1e-10)

        # Without a crossing in the wanted direction, x is at a bound
        x, ok = bracketed_newton(lambda x, i: (x + p[i], np.ones(len(x))), 1.0, 0.0, [3.0, 3.0, 3.0], falling=False)
        self.assertFalse(np.any(ok))
        npt.assert_allclose(x, 0.0, atol=1e-6)

        # Newton's method alone leaves the bounds here, or runs in circles
        x, ok = bracketed_newton(lambda x, _: (np.arctan(20 * x), 20 / (1 + 400 * x**2)), 3.0, -4.0, 5.0, falling=False)
        self.assertTrue(ok[0])
        npt.assert_allclose(x, 0.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
