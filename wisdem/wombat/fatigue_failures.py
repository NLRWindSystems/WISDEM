"""Failures by fatigue for WOMBAT, from the damage that RAWT calculates."""

import warnings
from copy import deepcopy

import numpy as np

from wisdem.commonse.component import ExplicitComponent

LOWEST = 1e-9  # damage in the lifetime, below which its value does not matter
MINER = np.log(1 + 0.3**2)  # variance of the logarithm of the damage at failure: median 1.0 and coefficient of variation 0.3, DNVGL-RP-C203 section 9.1
# The Weibull distribution has the same life as the log-normal one for a probability of failure of 2.3% (two standard deviations) and of 50%
TAIL = 0.022750131948179195
SPREAD = np.log(np.log(2) / -np.log1p(-TAIL)) / 2


class Part:
    """Scatter of the fatigue life of a part of the turbine, and what its failure takes.

    scatter : standard deviation of the decimal logarithm of the cycles to failure in tests
    below : how many of these standard deviations the S-N curve is below the mean
    slope : exponent of the S-N curve for the small stress ranges that do most of the damage
    subassembly : of WOMBAT, to which the failure belongs
    like : subassembly of WOMBAT whose replacement needs the same equipment and time
    structure : the materials are those of a new structure, not those of the replacement
    """

    def __init__(self, scatter, below, slope, subassembly, like, structure=False):
        self.scatter, self.below, self.slope = scatter, below, slope
        self.subassembly, self.like, self.structure = subassembly, like, structure


# Steel: DNVGL-RP-C203, mean minus two standard deviations of 0.20.  Laminates: the strains at failure are exceeded by 95% of the specimens, with a
# coefficient of variation of the strength of 5%, which the exponent of 10 makes 0.22 in the logarithm of the cycles
PARTS = {
    "blade": Part(0.22, 1.645, 10.0, "rotor_blades", "rotor_blades"),
    "shaft": Part(0.20, 2.0, 5.0, "drive_train", "drive_train"),
    "bedplate": Part(0.20, 2.0, 5.0, "drive_train", "drive_train"),
    "tower": Part(0.20, 2.0, 5.0, "supporting_structure", "rotor_blades", structure=True),
    "monopile": Part(0.20, 2.0, 5.0, "supporting_structure", "rotor_blades", structure=True),
}


class FatigueFailures(ExplicitComponent):
    """Time to failure by fatigue of the parts of a turbine, as Weibull distributions for WOMBAT.

    The damage D after Miner says that a part with the strength of its S-N curve fails after lifetime / D.  Most parts are stronger than that, because S-N curves
    are well below the mean of tests, and the loads are uncertain too.  The logarithm of the life has a normal distribution with

    - the median ln(lifetime / D) + below * scatter * ln(10)
    - the variance (scatter * ln(10))^2 + ln(1 + 0.3^2) + (slope * stress_uncertainty)^2, for the scatter of the tests, of Miner's rule, and of the stress,

    as in section 9.1 of DNVGL-RP-C203.  WOMBAT needs a Weibull distribution.  It has the same life for probabilities of failure of 2.3% and 50%.
    Between, and for the larger damage of parts that are too weak, both are close.  Below, the Weibull distribution has up to twice the probability at 0.3%.

    The place with the most damage counts for each part.  Errors of the loads are the same at all places, so that further places add little.

    Inputs
    ------
    damage_... : numpy array
        damage in the lifetime at all places of a part, without safety factors
    lifetime : float, [yr]
    tower_cost, monopile_cost : float, [USD]
        cost of a new structure, for the materials

    Returns
    -------
    scale_... : float, [yr]
        of the Weibull distribution
    probability_... : float
        of a failure by fatigue during the lifetime
    failures : dict
        scale, shape and materials of each part, for the input `fatigue_failures` of `WombatWisdem`
    """

    def initialize(self):
        self.options.declare("shapes", desc="shape of the damage by name of the part")
        self.options.declare("stress_uncertainty", default=0.15, desc="coefficient of variation of the stress")
        self.options.declare("slopes", default={}, desc="slopes of S-N curves that are not those of PARTS")

    def setup(self):
        self.add_input("lifetime", 25.0, units="yr")
        for name, shape in self.options["shapes"].items():
            self.add_input("damage_" + name, np.zeros(shape))
            self.add_output("scale_" + name, 1.0, units="yr")
            self.add_output("probability_" + name, 0.0)
            if PARTS[name].structure:
                self.add_input(name + "_cost", 0.0, units="USD")
        self.add_discrete_output("failures", {})

    def setup_partials(self):
        for name, shape in self.options["shapes"].items():
            n = int(np.prod(shape))
            self.declare_partials("scale_" + name, "lifetime")
            self.declare_partials(["scale_" + name, "probability_" + name], "damage_" + name, rows=np.zeros(n, int), cols=np.arange(n))

    def _get_missing_partials(self, missing):
        """No derivatives pass through the failures of WOMBAT, which are random."""
        super()._get_missing_partials(missing)
        missing.setdefault(self.pathname, set()).update((f"{self.pathname}.failures", f"{self.pathname}.{k}") for k in self._var_rel_names["input"])

    def distribution(self, name):
        """Scale for a lifetime and a damage of 1, and shape."""
        part, slope = PARTS[name], self.options["slopes"].get(name, PARTS[name].slope)
        tests = part.scatter * np.log(10)
        deviation = np.sqrt(tests**2 + MINER + (slope * self.options["stress_uncertainty"]) ** 2)
        shape = SPREAD / deviation
        return np.exp(part.below * tests) * np.log(2) ** (-1 / shape), shape

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        failures = {}
        for name in self.options["shapes"]:
            scale, shape = self.distribution(name)
            D = max(np.max(inputs["damage_" + name]), LOWEST)
            outputs["scale_" + name] = inputs["lifetime"] * scale / D
            outputs["probability_" + name] = -np.expm1(-((D / scale) ** shape))
            failures[name] = dict(scale=outputs["scale_" + name].item(), shape=shape)
            if PARTS[name].structure:
                failures[name]["materials"] = inputs[name + "_cost"].item()
        weak = [k for k, x in failures.items() if x["scale"] < inputs["lifetime"].item()]
        if weak:
            warnings.warn(
                "Most turbines lose a part by fatigue during their lifetime: {}.  WOMBAT replaces it again and again, until all cranes and vessels are busy.  "
                "The operating costs only have a meaning if the design meets the limits for fatigue.".format(", ".join(weak))
            )
        if discrete_outputs is not None:
            discrete_outputs["failures"] = failures

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        for name in self.options["shapes"]:
            scale, shape = self.distribution(name)
            damage = inputs["damage_" + name].ravel()
            i = np.argmax(damage)
            D = max(damage[i], LOWEST)
            partials["scale_" + name, "lifetime"] = scale / D
            by_scale, by_probability = np.zeros(len(damage)), np.zeros(len(damage))
            if damage[i] > LOWEST:
                x = (D / scale) ** shape
                by_scale[i] = -inputs["lifetime"].item() * scale / D**2
                by_probability[i] = np.exp(-x) * shape * x / D
            partials["scale_" + name, "damage_" + name] = by_scale
            partials["probability_" + name, "damage_" + name] = by_probability


def add_fatigue_failures(turbine, failures):
    """Add failures, a dictionary from `FatigueFailures`, to the data of a turbine for WOMBAT.  The turbine stands still until the part is replaced."""
    for name, x in failures.items():
        part = PARTS[name]
        if part.subassembly not in turbine:
            raise ValueError(f"The turbine of WOMBAT has no {part.subassembly}.")
        new = deepcopy(max((f for f in turbine[part.like]["failures"] if f.get("replacement")), key=lambda f: f["level"]))
        new |= dict(scale=x["scale"], shape=x["shape"], description=f"fatigue of the {name}", operation_reduction=1.0)
        if x.get("materials", 0.0) > 0:
            new["materials"] = x["materials"]
        turbine[part.subassembly]["failures"].append(new)
