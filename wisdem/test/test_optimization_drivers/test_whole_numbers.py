import itertools
import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

from wisdem.optimization_drivers.whole_numbers import optimize_whole_numbers


def problem(limit=10.0):
    prob = om.Problem(reports=False)
    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-10, disp=False)
    prob.model.add_subsystem(
        "c", om.ExecComp(["f = (x - 1.3)**2 + 0.5*(n - 3.4)**2 + (k - 11.0)**2/50 + 0.3*x*n", "g = x + n + 0.1*k"]), promotes=["*"]
    )
    prob.model.add_design_var("x", lower=0.0, upper=5.0)
    prob.model.add_design_var("n", lower=1.0, upper=8.0, ref=3.0)
    prob.model.add_design_var("k", lower=0.0, upper=40.0, ref=10.0)
    prob.model.add_constraint("g", lower=limit)
    prob.model.add_objective("f")
    prob.setup()
    return prob


class TestWholeNumbers(unittest.TestCase):
    def testBest(self):
        """The design is the best one of all with whole numbers, which are in steps of 5 for one variable."""
        prob = problem(6.7)
        relaxed, best = optimize_whole_numbers(prob, {"n": 1, "k": 5})
        n, k = prob["n"][0], prob["k"][0]
        self.assertEqual(n, round(n))
        self.assertEqual(k % 5, 0)
        every = []
        for n, k in itertools.product(range(1, 9), range(0, 41, 5)):
            x = np.maximum(1.3 - 0.15 * n, 6.7 - n - 0.1 * k)  # without and with the constraint
            if 0.0 <= x <= 5.0:
                every.append((x - 1.3) ** 2 + 0.5 * (n - 3.4) ** 2 + (k - 11.0) ** 2 / 50 + 0.3 * x * n)
        npt.assert_allclose(best, min(every), rtol=1e-6)
        npt.assert_allclose(prob["f"], best, rtol=1e-6)
        self.assertLess(relaxed, best)
        npt.assert_array_less(6.7 - 1e-6, prob["g"])

    def testBounds(self):
        """No number is outside of the bounds of its variable, also if that is not a whole number."""
        prob = problem()
        prob.model.set_design_var_options("n", lower=1.0, upper=3.5)
        prob.model.set_design_var_options("k", lower=0.0, upper=33.0)
        optimize_whole_numbers(prob, {"n": 1, "k": 5})
        npt.assert_array_less([prob["n"][0], prob["k"][0]], [3.1, 30.1])

    def testNoDesign(self):
        with self.assertRaises(RuntimeError):
            optimize_whole_numbers(problem(50.0), {"n": 1})


if __name__ == "__main__":
    unittest.main()
