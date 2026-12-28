import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.commonse.cnumpy as cnp
from wisdem.commonse.forward import EquationComponent, Forward

A, B = np.array([0.3, -1.2, 2.5]), np.array([1.7, 0.4, 2.5])


def seeds(*values):
    """Arrays with their derivatives in a common factor of each array."""
    n = len(values)
    return [Forward(v, np.broadcast_to(np.eye(n)[i], v.shape + (n,))) for i, v in enumerate(values)]


def both(function, *values):
    """Values and derivatives from Forward and from the complex step method."""
    y = function(*seeds(*values))
    steps = [function(*[v + (1e-30j if i == k else 0.0) for i, v in enumerate(values)]).imag / 1e-30 for k in range(len(values))]
    return y, function(*values), np.stack(steps, axis=-1)


class TestForward(unittest.TestCase):
    def testOperations(self):
        c = np.array([2.0, 3.0, -1.0])
        cases = {
            "sum": lambda a, b: 1 + a + c + b + a[0] + 2,
            "difference": lambda a, b: 1 - a - c - (c - b) - b[1],
            "product": lambda a, b: 2 * a * c * b * (-a) * b[2],
            "quotient": lambda a, b: a / b / c + 3 / b + c / b + a[1] / b,
            "power": lambda a, b: a**2 + b**-1.5 + b**2.5 + a**3,
            "exponent": lambda a, b: b**a + 2.0**a,
            "scalar": lambda a, b: a[0] * b[1] + a[1] ** 2 / b[0],
            "array times scalar": lambda a, b: c * a[0] + b[1] / c,
            "sum()": lambda a, b: sum(x * y for x, y in zip(a, b)),
            "largest": lambda a, b: cnp.abs(a * b)[np.argmax(np.abs(a.real * b.real))],
        }
        for name, f in cases.items():
            with self.subTest(name):
                y, value, d = both(lambda *x: f(*x), A, B)
                npt.assert_allclose(y.v, value, rtol=1e-14)
                npt.assert_allclose(y.d, d, rtol=1e-13, atol=1e-13)

    def testFunctions(self):
        for name in ("sin", "cos", "tan", "arctan", "sinh", "cosh", "tanh", "exp", "square", "abs", "deg2rad", "rad2deg"):
            y, value, d = both(getattr(cnp, name), A)
            npt.assert_allclose(y.v, value, err_msg=name)
            npt.assert_allclose(y.d, d, rtol=1e-12, err_msg=name)
        for name in ("log", "sqrt"):
            y, value, d = both(getattr(cnp, name), B)
            npt.assert_allclose(y.v, value, err_msg=name)
            npt.assert_allclose(y.d, d, rtol=1e-12, err_msg=name)
        for name in ("minimum", "maximum"):  # with equal values at the end
            for f in (getattr(cnp, name), lambda a, b: getattr(cnp, name)(a, 0.3) + getattr(cnp, name)(1.0, b)):
                y, value, d = both(f, A, B)
                npt.assert_allclose(y.v, value, err_msg=name)
                npt.assert_allclose(y.d, d, rtol=1e-12, err_msg=name)
        a, b = seeds(A, B)
        npt.assert_array_equal(cnp.round(a), np.round(A))
        npt.assert_array_equal(a < b, A < B)
        npt.assert_array_equal(a == 0.3, A == 0.3)
        npt.assert_array_equal(a != b, A != B)

    def testUnknown(self):
        """Functions without a rule are an error and not a wrong derivative."""
        with self.assertRaises(TypeError):
            np.arccosh(seeds(B)[0])


class Example(EquationComponent):
    INPUTS, OUTPUTS = ["size", "count", "speed"], ["area", "power", "constant"]

    def variable(self, name):
        kind = {"count": "whole", "speed": "curve", "power": "curve"}.get(name, "number")
        return 2 if kind == "whole" else 1.5, None, name, kind

    def evaluate(self, x):
        return {"area": x.count * x.size**2, "power": x.size * x.speed**3, "constant": 4.0}


class TestComponent(unittest.TestCase):
    def testPartials(self):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("c", Example(n_pc=4), promotes=["*"])
        prob.setup(force_alloc_complex=True)
        prob["speed"] = np.arange(1.0, 5.0)
        prob["count"] = 3
        prob.run_model()
        npt.assert_allclose(prob["area"], 3 * 1.5**2)
        npt.assert_allclose(prob["power"], 1.5 * np.arange(1.0, 5.0) ** 3)
        for pairs in prob.check_partials(method="cs", out_stream=None).values():
            for key, data in pairs.items():
                npt.assert_allclose(data["J_fwd"], data["J_fd"], atol=1e-12, err_msg=key)


if __name__ == "__main__":
    unittest.main()
