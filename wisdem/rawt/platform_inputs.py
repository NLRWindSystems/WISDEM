"""Floating platform and moorings for RAWT from the variables of FloatingSE, and limits for their motions and loads.

This file belongs to WISDEM, as integration.py.
"""

import numpy as np

from wisdem.commonse.component import ExplicitComponent
from wisdem.floatingse.mooring import kinds

from .turbine import Member, Mooring


class PlatformInputs:
    """Inputs of a component for the platform and its moorings, and the objects of RAWT that they describe.

    Ends of members that lie inside other members are cut off, as in FloatingSE, where nothing of them counts.  Outfitting and stiffeners are part of the density of the wall.
    Ballast without a volume is sea water.  RAWT finds its amount, as FloatingSE does, from the weight of everything.
    """

    def __init__(self, modeling_options):
        opt = modeling_options
        self.members, self.mooring = opt["floating"]["members"], opt["mooring"]
        self.names = [f"member{k}_{name}" for k, name in enumerate(self.members["name"])]
        self.n_bodies = opt["floating"]["rigid_bodies"]["n_bodies"]
        own = opt["WISDEM"]["RAWT"]
        self.end_cd, self.end_ca, self.diffraction = own["member_end_cd"], own["member_end_ca"], own["member_diffraction"]
        if not opt["flags"]["mooring"]:
            raise ValueError("RAWT: a floating turbine needs moorings")
        fairleads, anchors, free = kinds(self.mooring)
        kind = {**{i: "vessel" for i in fairleads}, **{i: "fixed" for i in anchors}}
        if len(free) or any({kind[i] for i in ends} != {"vessel", "fixed"} for ends in self.mooring["line_ends"]):
            raise NotImplementedError("RAWT: each mooring line has to go from an anchor to the platform, without other nodes")
        self.kind = [kind[i] for i in range(len(kind))]

    def shape(self, k):
        """Names of the outer sizes and of the coefficients along and across, for a member."""
        if self.members["outer_shape"][k] == "circular":
            return ("outer_diameter",), ("cd_usr_grid",), ("ca_usr_grid",)
        return ("side_length_a", "side_length_b"), ("cd_usr_grid", "cdy_usr_grid"), ("ca_usr_grid", "cay_usr_grid")

    def member_inputs(self, k):
        """Names, shapes and units of the inputs for a member."""
        n, n_ball, n_bulk = (self.members[x][k] for x in ("n_height", "n_ballasts", "n_bulkheads"))
        sizes, drag, added = self.shape(k)
        out = [("joint1", 3, "m"), ("joint2", 3, "m"), ("s_ghost1", 1, None), ("s_ghost2", 1, None), ("s", n, None), ("wall_thickness", n - 1, "m")]
        out += [(x, n, "m") for x in sizes] + [(x, n, None) for x in drag + added]
        out += [("E", n - 1, "Pa"), ("G", n - 1, "Pa"), ("rho", n - 1, "kg/m**3"), ("shell_mass", 1, "kg"), ("stiffener_mass", 1, "kg"), ("mass_user", 1, "kg")]
        if n_ball:
            out += [("ballast_grid", (n_ball, 2), None), ("ballast_height", n_ball, None), ("ballast_volume", n_ball, "m**3"), ("ballast_density", n_ball, "kg/m**3")]
        if n_bulk:
            out += [("bulkhead_grid", n_bulk, None), ("bulkhead_thickness", n_bulk, "m")]
        return out

    LINES = (("unstretched_length", "m"), ("line_diameter", "m"), ("line_mass_density", "kg/m"), ("line_stiffness", "N"), ("line_transverse_drag", None),
             ("line_tangential_drag", None), ("line_transverse_added_mass", "kg/m"), ("line_tangential_added_mass", "kg/m"))  # fmt: skip

    def add_inputs(self, comp):
        """Add the inputs to a component.  Returns their names."""
        names = []

        def add(name, value, **more):
            comp.add_input(name, value, **more)
            names.append(name)

        for k, name in enumerate(self.names):
            for x, shape, unit in self.member_inputs(k):
                add(name + "_" + x, np.zeros(shape), units=unit)
        n_nodes, n_lines = len(self.mooring["node_type"]), len(self.mooring["line_ends"])
        add("mooring_nodes", np.zeros((n_nodes, 3)), units="m")
        for x, unit in self.LINES:
            add(x, np.zeros(n_lines), units=unit)
        for k in range(self.n_bodies):
            add(f"rigid_body_{k}_node", np.zeros(3), units="m")
            add(f"rigid_body_{k}_mass", 0.0, units="kg")
        return names

    def member(self, k, x):
        """The `rawt.Member` from the inputs."""
        name, n = self.names[k], self.members["n_height"][k]
        v = lambda key: x[name + "_" + key]
        if v("mass_user")[0] > 0:
            raise NotImplementedError("RAWT: no use of the mass that the turbine file gives for member {}".format(self.members["name"][k]))
        sizes, drag, added = self.shape(k)
        a, b = v("s_ghost1")[0], v("s_ghost2")[0]
        cut = lambda s: np.clip((s - a) / (b - a), 0.0, 1.0)  # position in what is left of the member
        start, axis = v("joint1"), v("joint2") - v("joint1")
        ends = np.array([start + a * axis, start + b * axis])
        # both ends of each section with its own wall, without sections that lie in other members
        s = v("s")
        keep = np.flatnonzero((s[1:] > a + 1e-9) & (s[:-1] < b - 1e-9))
        wall, place = np.repeat(keep, 2), np.stack((np.maximum(s[keep], a), np.minimum(s[keep + 1], b)), 1).ravel()
        along = lambda key: np.interp(place, s, v(key))
        outer = np.stack([along(key) for key in sizes], 1)
        default = lambda y, other: np.where(y >= 0, y, other)
        Cd = np.stack([default(along(key), 0.8) for key in (drag * 2)[:2]], 1)
        Ca = np.stack([default(along(key), 1.0) for key in (added * 2)[:2]], 1)
        m = len(place)
        ballast, caps = [], []
        for i in range(self.members["n_ballasts"][k]):
            low, high = (np.minimum(y + a, b) for y in v("ballast_grid")[i])  # as in FloatingSE, where the grid begins outside of the other member
            if v("ballast_volume")[i] > 0:
                ballast.append((cut(low), cut(low + v("ballast_height")[i]), v("ballast_density")[i]))
            elif high > low:
                ballast.append((cut(low), cut(high), None))
        for i in range(self.members["n_bulkheads"][k]):
            if v("bulkhead_thickness")[i] > 0:
                caps.append((cut(v("bulkhead_grid")[i]), v("bulkhead_thickness")[i], 0.0 if len(sizes) == 1 else np.zeros(2)))
        round_ = len(sizes) == 1
        out = Member(
            self.members["name"][k], "platform", ends, cut(place), outer[:, 0] if round_ else outer, v("wall_thickness")[wall], v("E")[wall], v("G")[wall],
            v("rho")[wall], Cd, Ca, np.zeros(m), np.zeros(m), np.full(m, self.end_cd), np.full(m, self.end_ca),
            rigid=True, diffraction=self.diffraction and round_, ballast=ballast, caps=caps)  # fmt: skip
        out.rho = out.rho * (v("shell_mass")[0] + v("stiffener_mass")[0]) / out.mass()
        return out

    def moorings(self, x):
        names = [str(i) for i in range(len(self.kind))]
        points = [dict(name=n, type=k, location=p) for n, k, p in zip(names, self.kind, x["mooring_nodes"])]
        lines, types = [], {}
        for i, (a, b) in enumerate(self.mooring["line_ends"]):
            lines.append(dict(name=f"line{i}", ends=(names[a], names[b]), type=f"line{i}", length=x["unstretched_length"][i]))
            values = {key: x["line_" + key][i] for key in ("diameter", "mass_density", "stiffness", "transverse_drag", "tangential_drag", "transverse_added_mass", "tangential_added_mass")}
            if values["transverse_added_mass"] <= 0:
                values["transverse_added_mass"] = 1.0
            types[f"line{i}"] = values
        return Mooring(points, lines, types)

    def masses(self, x):
        return [(x[f"rigid_body_{k}_mass"][0], x[f"rigid_body_{k}_node"]) for k in range(self.n_bodies) if x[f"rigid_body_{k}_mass"][0] > 0]


class PlatformLimits(ExplicitComponent):
    """Largest offset, heel and line tension in turbulent wind and waves, relative to their limits.

    Inputs
    ------
    platform_max : numpy array[n_case, 6]
        largest surge, sway, heave (m), roll, pitch and yaw (rad) in 10 minutes
    tension_max : numpy array[n_case, n_lines], [N]
    line_breaking_load : numpy array[n_lines], [N]
    water_depth, max_surge_fraction : [m], [-]
        the allowed offset is their product
    operational_heel, survival_heel : [rad]
        for load cases with a turning and with a parked rotor

    Returns
    -------
    platform_offset, platform_heel : numpy array[n_case], [m], [deg]
        in any horizontal direction, as if the largest values in both directions came together
    constr_platform_offset, constr_platform_heel : numpy array[n_case]
        must be below 1
    constr_mooring_tension : numpy array[n_case, n_lines]
        largest tension times the safety factor over the breaking load: must be below 1
    """

    def initialize(self):
        self.options.declare("n_lines")
        self.options.declare("parked", desc="for each load case")
        self.options.declare("gamma", desc="safety factor on the tension")

    def setup(self):
        n, m = len(self.options["parked"]), self.options["n_lines"]
        self.add_input("platform_max", np.ones((n, 6)))
        self.add_input("tension_max", np.zeros((n, m)), units="N")
        self.add_input("line_breaking_load", np.ones(m), units="N")
        self.add_input("water_depth", 1.0, units="m")
        self.add_input("max_surge_fraction", 0.1)
        self.add_input("operational_heel", 0.1, units="rad")
        self.add_input("survival_heel", 0.1, units="rad")
        self.add_output("platform_offset", np.zeros(n), units="m")
        self.add_output("platform_heel", np.zeros(n), units="deg")
        self.add_output("constr_platform_offset", np.zeros(n))
        self.add_output("constr_platform_heel", np.zeros(n))
        self.add_output("constr_mooring_tension", np.zeros((n, m)))

    def setup_partials(self):
        n, m = len(self.options["parked"]), self.options["n_lines"]
        q = np.arange(n)
        self.rows, line = np.repeat(q, 2), np.tile(np.arange(m), n)
        for i, part in ((0, "offset"), (3, "heel")):
            cols = (6 * q[:, None] + np.array([i, i + 1])).ravel()
            self.declare_partials(["platform_" + part, "constr_platform_" + part], "platform_max", rows=self.rows, cols=cols)
        self.declare_partials("constr_platform_offset", ["water_depth", "max_surge_fraction"])
        self.declare_partials("constr_platform_heel", ["operational_heel", "survival_heel"])
        self.declare_partials("constr_mooring_tension", "tension_max", rows=np.arange(n * m), cols=np.arange(n * m))
        self.declare_partials("constr_mooring_tension", "line_breaking_load", rows=np.arange(n * m), cols=line)

    def _limit(self, inputs):
        return np.where(self.options["parked"], inputs["survival_heel"][0], inputs["operational_heel"][0])

    def compute(self, inputs, outputs):
        x = inputs["platform_max"]
        offset, heel = (np.sqrt(x[:, i] ** 2 + x[:, i + 1] ** 2) for i in (0, 3))
        outputs["platform_offset"], outputs["platform_heel"] = offset, heel * 180.0 / np.pi
        outputs["constr_platform_offset"] = offset / (inputs["water_depth"] * inputs["max_surge_fraction"])
        outputs["constr_platform_heel"] = heel / self._limit(inputs)
        outputs["constr_mooring_tension"] = self.options["gamma"] * inputs["tension_max"] / inputs["line_breaking_load"]

    def compute_partials(self, inputs, partials):
        x, limit = inputs["platform_max"], self._limit(inputs)
        depth, part = inputs["water_depth"][0], inputs["max_surge_fraction"][0]
        for i, name, unit, allowed in ((0, "offset", 1.0, depth * part * np.ones(len(x))), (3, "heel", 180.0 / np.pi, limit)):
            size = np.maximum(np.hypot(x[:, i], x[:, i + 1]), 1e-30)
            d = x[:, i : i + 2] / size[:, None]
            partials["platform_" + name, "platform_max"] = (unit * d).ravel()
            partials["constr_platform_" + name, "platform_max"] = (d / allowed[:, None]).ravel()
            if i == 0:
                partials["constr_platform_offset", "water_depth"] = -size / (depth**2 * part)
                partials["constr_platform_offset", "max_surge_fraction"] = -size / (depth * part**2)
            else:
                parked = np.asarray(self.options["parked"], bool)
                partials["constr_platform_heel", "operational_heel"] = np.where(parked, 0.0, -size / limit**2)
                partials["constr_platform_heel", "survival_heel"] = np.where(parked, -size / limit**2, 0.0)
        T, strength, gamma = inputs["tension_max"], inputs["line_breaking_load"], self.options["gamma"]
        partials["constr_mooring_tension", "tension_max"] = np.broadcast_to(gamma / strength, T.shape).ravel()
        partials["constr_mooring_tension", "line_breaking_load"] = (-gamma * T / strength**2).ravel()
