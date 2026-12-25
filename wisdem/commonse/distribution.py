from scipy.special import gamma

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


class WeibullCDF(CDFBase):
    def setup(self):
        super(WeibullCDF, self).setup()
        """Weibull cumulative distribution function"""

        self.add_input("A", shape=1, desc="scale factor")


    def compute(self, inputs, outputs):
        outputs["F"] = 1.0 - np.exp(-((inputs["x"] / inputs["A"]) ** inputs["k"]))


class WeibullWithMeanCDF(CDFBase):
    def setup(self):
        super(WeibullWithMeanCDF, self).setup()
        """Weibull cumulative distribution function"""

        self.add_input("xbar", shape=1, units="m/s", desc="mean value of distribution")


    def compute(self, inputs, outputs):
        A = inputs["xbar"] / gamma(1.0 + 1.0 / inputs["k"])

        outputs["F"] = 1.0 - np.exp(-((inputs["x"] / A) ** inputs["k"]))


def RayleighCDF_func(x, xbar=10.0):
    return 1.0 - np.exp(-np.pi / 4.0 * (x / xbar) ** 2)


class RayleighCDF(CDFBase):
    def setup(self):
        super(RayleighCDF, self).setup()

        # variables
        self.add_input("xbar", shape=1, units="m/s", desc="reference wind speed (usually at hub height)")


    def compute(self, inputs, outputs):
        outputs["F"] = RayleighCDF_func(inputs["x"], inputs["xbar"])
