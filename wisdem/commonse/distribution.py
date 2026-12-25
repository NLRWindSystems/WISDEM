from scipy.special import digamma, gamma

import wisdem.commonse.cnumpy as np
from wisdem.commonse.component import ExplicitComponent
import openmdao.api as om

# ---------------------
# Map Design Variables to Discretization
# ---------------------


class CDFBase(ExplicitComponent):
    """cumulative distribution function"""

    def initialize(self):
        self.options.declare("nspline")

    def setup(self):
        nspline = self.options["nspline"]

        self.add_input("x", shape=nspline, units="m/s", desc="corresponding reference height")
        self.add_input("k", shape=1, desc="shape or form factor")

        self.add_output("F", shape=nspline, units="m/s", desc="magnitude of wind speed at each z location")

    def setup_partials(self):
        points = np.arange(self.options["nspline"])
        self.declare_partials("F", "x", rows=points, cols=points)


def _weibull_partials(x, A, k):
    """Derivatives of 1 - exp(-(x / A)**k) with respect to x, A and k."""
    r = x / A
    slope = np.exp(-(r**k)) * k * r ** (k - 1.0) / A
    dk = np.exp(-(r**k)) * r**k * np.log(np.where(r > 0.0, r, 1.0))
    return slope, -slope * r, dk


class WeibullCDF(CDFBase):
    def setup(self):
        super(WeibullCDF, self).setup()
        """Weibull cumulative distribution function"""

        self.add_input("A", shape=1, desc="scale factor")


    def compute(self, inputs, outputs):
        outputs["F"] = 1.0 - np.exp(-((inputs["x"] / inputs["A"]) ** inputs["k"]))

    def setup_partials(self):
        super().setup_partials()
        self.declare_partials("F", ["A", "k"])

    def compute_partials(self, inputs, partials):
        partials["F", "x"], partials["F", "A"], partials["F", "k"] = _weibull_partials(inputs["x"], inputs["A"], inputs["k"])


class WeibullWithMeanCDF(CDFBase):
    def setup(self):
        super(WeibullWithMeanCDF, self).setup()
        """Weibull cumulative distribution function"""

        self.add_input("xbar", shape=1, units="m/s", desc="mean value of distribution")


    def compute(self, inputs, outputs):
        A = inputs["xbar"] / gamma(1.0 + 1.0 / inputs["k"])

        outputs["F"] = 1.0 - np.exp(-((inputs["x"] / A) ** inputs["k"]))

    def setup_partials(self):
        super().setup_partials()
        self.declare_partials("F", ["xbar", "k"])

    def compute_partials(self, inputs, partials):
        k = inputs["k"]
        A = inputs["xbar"] / gamma(1.0 + 1.0 / k)
        partials["F", "x"], dF_dA, dF_dk = _weibull_partials(inputs["x"], A, k)
        partials["F", "xbar"] = dF_dA * A / inputs["xbar"]
        partials["F", "k"] = dF_dk + dF_dA * A * digamma(1.0 + 1.0 / k) / k**2


def RayleighCDF_func(x, xbar=10.0):
    return 1.0 - np.exp(-np.pi / 4.0 * (x / xbar) ** 2)


class RayleighCDF(CDFBase):
    def setup(self):
        super(RayleighCDF, self).setup()

        # variables
        self.add_input("xbar", shape=1, units="m/s", desc="reference wind speed (usually at hub height)")


    def compute(self, inputs, outputs):
        outputs["F"] = RayleighCDF_func(inputs["x"], inputs["xbar"])

    def setup_partials(self):
        super().setup_partials()
        self.declare_partials("F", "xbar")

    def compute_partials(self, inputs, partials):
        x, xbar = inputs["x"], inputs["xbar"]
        partials["F", "x"] = slope = np.pi / 2.0 * x / xbar**2 * np.exp(-np.pi / 4.0 * (x / xbar) ** 2)
        partials["F", "xbar"] = -slope * x / xbar
