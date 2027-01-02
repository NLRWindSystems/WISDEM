"""OpenMDAO components."""

from dataclasses import replace

import numpy as np
import openmdao.api as om

from .fixed import Fixed
from .floating import Floating
from .platform import Platform

_UNITS = dict(moment="N*m", acceleration="m/s**2", frequency="Hz", tension="N")
_INPUT_UNITS = dict(ballast=None, density="kg/m", stiffness="N")  # by the last part of the name; the others are lengths


def _input_unit(name):
    return _INPUT_UNITS.get(name.split("_")[-1], "m")


class TurbineResponse(om.ExplicitComponent):
    """Response of a turbine in its load cases, as a function of tower, monopile or floating platform with its moorings, and the mass on top.

    Inputs are the outer diameter and wall thickness (m) at the positions of the tower in the turbine file, `pile_diameter` and `pile_thickness` at those
    of a monopile, and the mass, center of mass and inertia of nacelle and rotor.  Those of a floating platform are in `Floating.design`.  Outputs are results
    of `Fixed.run` or `Floating.run`, with their exact derivatives.
    The rotor, its loads and all heights are fixed.
    """

    def initialize(self):
        self.options.declare("turbine", desc="rawt.Turbine")
        self.options.declare("outputs", default=("moment_del", "moment_max", "frequency"), desc="names of results")
        self.options.declare("settings", default={}, types=dict, desc="arguments of Fixed or Floating")

    def setup(self):
        t = self.options["turbine"]
        self.analysis = a = (Floating if t.support == "floating" else Fixed)(t, **self.options["settings"])
        design = a.design
        x = design.pop("nacelle")
        self._names = list(design)
        for name, value in design.items():
            self.add_input(name, value, units=_input_unit(name))
        self.add_input("nacelle_mass", x[0], units="kg")
        self.add_input("nacelle_cg", x[1:4], units="m")
        self.add_input("nacelle_inertia", x[4:], units="kg*m**2")
        res = a.run()
        for o in self.options["outputs"]:
            self.add_output(o, res[o], units=_UNITS.get(o.split("_")[0]))
        self.declare_partials("*", "*")
        # cases do not depend on each other, but share all inputs: the partials are dense

    def _set(self, inputs):
        new = {k: inputs[k] for k in self._names}
        new["nacelle"] = np.concatenate([inputs["nacelle_" + k].ravel() for k in ("mass", "cg", "inertia")])
        if any(not np.array_equal(v, new[k]) for k, v in self.analysis.design.items()):
            self.analysis.set(**new)

    def compute(self, inputs, outputs):
        self._set(inputs)
        res = self.analysis.run()
        for o in self.options["outputs"]:
            outputs[o] = res[o]

    def compute_partials(self, inputs, partials):
        self._set(inputs)
        J = self.analysis.derivatives(self.options["outputs"])
        for o in self.options["outputs"]:
            for i in self._names:
                partials[o, i] = J[o, i].reshape(-1, J[o, i].shape[-1])
            d = J[o, "nacelle"].reshape(-1, 10)
            partials[o, "nacelle_mass"], partials[o, "nacelle_cg"], partials[o, "nacelle_inertia"] = d[:, :1], d[:, 1:4], d[:, 4:]


class RotorFatigue(om.ExplicitComponent):
    """Fatigue of blades and drivetrain in the load cases, as a function of the blades, the pitch angles and the factors from loads to stresses.

    Inputs are those of `rawt.fatigue.RotorFatigue.design`, with the factors of each `Detail` as `<name>_factors`.  Outputs are the results in the option `outputs`,
    as (name, kind) of `rawt.fatigue.RotorFatigue.run`, with the names `<name>_<kind>`, and their exact derivatives.  The tower and its response without the rotor stay as
    they are in the analysis.
    """

    def initialize(self):
        self.options.declare("fatigue", desc="rawt.fatigue.RotorFatigue")
        self.options.declare("outputs", desc="list of (name, kind)")

    def setup(self):
        a = self.options["fatigue"]
        details = {d.name for d in a.details}
        units = dict(chord="m", twist="deg", mass="kg/m", flap_stiffness="N*m**2", edge_stiffness="N*m**2", structural_twist="deg", pitch="deg")
        self._names = {k: k + "_factors" if k in details else k for k in a.x}
        for k, v in a.design.items():
            self.add_input(self._names[k], v, units=units.get(k))
        res = a.run()
        for name, kind in self.options["outputs"]:
            self.add_output(name + "_" + kind, res[name, kind])
        self.declare_partials("*", "*")

    def _set(self, inputs):
        a = self.options["fatigue"]
        new = {k: inputs[n] for k, n in self._names.items()}
        if any(not np.array_equal(v, new[k]) for k, v in a.x.items()):
            a.set(**new)

    def compute(self, inputs, outputs):
        self._set(inputs)
        res = self.options["fatigue"].run()
        for name, kind in self.options["outputs"]:
            outputs[name + "_" + kind] = res[name, kind]

    def compute_partials(self, inputs, partials):
        self._set(inputs)
        J = self.options["fatigue"].derivatives(self.options["outputs"])
        for (o, k), v in J.items():
            partials["{}_{}".format(*o), self._names[k]] = v.reshape(-1, inputs[self._names[k]].size)


class PlatformMass(om.ExplicitComponent):
    """Mass of the structure of a floating platform, without ballast, from the inputs of `TurbineResponse` for its members."""

    def initialize(self):
        self.options.declare("turbine", desc="rawt.Turbine")

    def setup(self):
        members = [replace(m, ballast=[]) for m in self.options["turbine"].part("platform")]
        self.platform = P = Platform(self.options["turbine"], members=members, check=False)
        self._parts = {m.member.name + "_" + k: slice(at.start + p.start, at.start + p.stop) for m, at in zip(P.members, P.slices)
                       for k, p in m.parts.items() if p.stop > p.start}
        for k, p in self._parts.items():
            self.add_input(k, P.x[p], units="m")
        self.add_output("platform_mass", P.mass, units="kg")
        self.declare_partials("*", "*")

    def _set(self, inputs):
        x = np.concatenate([inputs[k] for k in self._parts])
        if not np.array_equal(x, self.platform.x):
            self.platform.set(x)

    def compute(self, inputs, outputs):
        self._set(inputs)
        outputs["platform_mass"] = self.platform.mass

    def compute_partials(self, inputs, partials):
        self._set(inputs)
        e = np.zeros((4, 4))
        e[3, 3] = 1.0
        g = self.platform.reverse(moments=e).ravel()
        for k, p in self._parts.items():
            partials["platform_mass", k] = g[p]


class TubeMass(om.ExplicitComponent):
    """Mass (kg) of the tower, or of the monopile with the option part="monopile" and inputs named `pile_`."""

    def initialize(self):
        self.options.declare("turbine", desc="rawt.Turbine")
        self.options.declare("part", default="tower", values=("tower", "monopile"))

    def setup(self):
        m = getattr(self.options["turbine"], self.options["part"])
        p = "" if self.options["part"] == "tower" else "pile_"
        self._names = p + "diameter", p + "thickness", (p or "tower_") + "mass"
        self.add_input(self._names[0], m.outer, units="m")
        self.add_input(self._names[1], m.t, units="m")
        self.add_output(self._names[2], m.mass(), units="kg")
        self.declare_partials("*", "*")
        s = m.s
        mid = np.zeros((len(s) - 1, len(s)))
        i = np.arange(len(s) - 1)
        mid[i, i] = mid[i, i + 1] = 0.5
        w = np.diff(s) * m.length * (mid @ m.rho) / 6
        # Simpson's rule for the area, which is exact
        self._points = [(np.eye(len(s))[:-1], w), (np.eye(len(s))[1:], w), (mid, 4 * w)]

    def compute(self, inputs, outputs):
        D, t = inputs[self._names[0]], inputs[self._names[1]]
        outputs[self._names[2]] = sum(np.sum(w * np.pi * (P @ t) * (P @ D - P @ t)) for P, w in self._points)

    def compute_partials(self, inputs, partials):
        d, t, m = self._names
        D, t_ = inputs[d], inputs[t]
        partials[m, d] = sum((w * np.pi * (P @ t_)) @ P for P, w in self._points)
        partials[m, t] = sum((w * np.pi * (P @ D - 2 * (P @ t_))) @ P for P, w in self._points)


class TowerStress(om.ExplicitComponent):
    """Bending stress in the wall at the sections of tower and pile, from moments of `TurbineResponse`.

    - stress_max (case, height) from the largest moments fore-aft and side-side, which are taken to act together
    - stress_range (height, 2): stress range of constant amplitude with the damage of all cases together, each case weighted with the
      fraction of time given by the option `probability`
    """

    def initialize(self):
        self.options.declare("tower", desc="the TowerModel, `TurbineResponse.analysis.tower` or `Fixed.tower`")
        self.options.declare("probability", desc="fraction of time in each load case")
        self.options.declare("slope", default=4.0, desc="of the S-N curve; must be that of the damage equivalent moments")

    def setup(self):
        T, p = self.options["tower"], np.asarray(self.options["probability"], float)
        n, q = T.n, len(p)
        if q != T.n_cases:
            raise ValueError("probability must have a value for each of the {} load cases".format(T.n_cases))
        for p, at in T.parts.items():
            self.add_input(p + "diameter", T.outer[at], units="m")
            self.add_input(p + "thickness", T.t[at], units="m")
        self.add_input("moment_max", np.ones((q, n, 2)), units="N*m")
        self.add_input("moment_del", np.ones((q, n, 2)), units="N*m")
        self.add_output("stress_max", np.ones((q, n)), units="Pa")
        self.add_output("stress_range", np.ones((n, 2)), units="Pa")
        self.declare_partials("*", [p + k for p in T.parts for k in ("diameter", "thickness")])
        i = np.arange(2 * q * n)
        self.declare_partials("stress_max", "moment_max", rows=i // 2, cols=i)
        self.declare_partials("stress_range", "moment_del", rows=i % (2 * n), cols=i)

    def _modulus(self, D, t):
        d = D - 2 * t
        W = np.pi / 32 * (D**4 - d**4) / D
        return W, np.pi / 32 * (3 * D**2 + d**4 / D**2 - 4 * d**3 / D), np.pi / 4 * d**3 / D

    def _range(self, M):
        """Moment with the damage of all cases, and its derivatives with respect to those of the cases."""
        p, k = np.asarray(self.options["probability"], float)[:, None, None], self.options["slope"]
        total = np.sum(p * M**k, 0) ** (1 / k)
        return total, p * M ** (k - 1) * np.where(total > 0, total, 1.0) ** (1 - k)

    def _walls(self, inputs):
        """Section moduli at the lower ends of the elements, and their derivatives with respect to diameter and thickness there."""
        T = self.options["tower"]
        return self._modulus(*(T.P0 @ np.concatenate([inputs[p + k] for p in T.parts]) for k in ("diameter", "thickness")))

    def compute(self, inputs, outputs):
        W = self._walls(inputs)[0]
        outputs["stress_max"] = np.hypot(*np.moveaxis(inputs["moment_max"], 2, 0)) / W
        outputs["stress_range"] = self._range(inputs["moment_del"])[0] / W[:, None]

    def compute_partials(self, inputs, partials):
        T, M = self.options["tower"], inputs["moment_max"]
        W, W_D, W_t = self._walls(inputs)
        both = np.hypot(M[..., 0], M[..., 1])
        total, d = self._range(inputs["moment_del"])
        for name, slope, P in [(p + k, x, T.P0[:, at]) for p, at in T.parts.items() for k, x in (("diameter", W_D), ("thickness", W_t))]:
            S = (-slope / W**2)[:, None] * P
            partials["stress_max", name] = (both[..., None] * S).reshape(-1, P.shape[1])
            partials["stress_range", name] = (total[..., None] * S[:, None, :]).reshape(-1, P.shape[1])
        partials["stress_max", "moment_max"] = (M / (np.where(both > 0, both, 1.0) * W)[..., None]).ravel()
        partials["stress_range", "moment_del"] = (d / W[:, None]).ravel()
