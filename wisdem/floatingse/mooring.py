"""Mooring system of a floating platform, modeled with MoorPy.

The nodes and lines of the windIO file become the points and lines of one MoorPy system, without any simplification: lines can
have several segments, joined at free nodes that can carry clump weights or floats, and they do not need to be symmetric.
"""

import contextlib
import io
import logging

import numpy as np
from moorpy import System
from moorpy.helpers import loadPointProps
from moorpy.MoorProps import getAnchorCost, getAnchorMass

from wisdem.commonse.component import MatrixFreeComponent

NPTS_PLOT = 101
TOL = 1e-7  # of positions in MoorPy (m), far smaller than its default because finite differences need it

logger = logging.getLogger("wisdem/weis")

# Anchor types in windIO, with their names for sizing and for costs in MoorPy.  Plate anchors carry vertical loads.
ANCHORS = {
    "drag_embedment": ("drag-embedment", "dea"),
    "plate": ("VLA", "vla"),
    "suction": ("suction", "suction"),
    "sepla": ("SEPLA", "sepla"),
    "gravity": ("gravity", "gravity"),
}
SOILS = {"drag_embedment": ("soft clay", "medium clay", "hard clay", "sand"), "plate": ("soft clay", "medium clay"),
         "suction": ("soft clay", "medium clay"), "sepla": ("soft clay",)}  # fmt: skip


def check_anchor(kind, soil):
    """Raise an error for an anchor that MoorPy cannot size."""
    if kind == "custom":
        return
    if kind not in ANCHORS:
        raise ValueError(
            f"There is no sizing method for anchors of type '{kind}'. Use one of {sorted(ANCHORS)}, or 'custom' with "
            "the mass, cost and maximum loads of the anchor."
        )
    if soil not in SOILS.get(kind, (soil,)):
        raise ValueError(f"Anchors of type '{kind}' can only be sized for {' or '.join(SOILS[kind])}, not for {soil}.")


def size_anchor(kind, lateral, vertical, soil="medium clay"):
    """Mass (kg) and cost (USD, material) of an anchor for its loads (N).  MoorPy adds the safety factors of the standards."""
    check_anchor(kind, soil)
    sizing, price = ANCHORS[kind]
    with contextlib.redirect_stdout(io.StringIO()):  # MoorPy prints every size
        _, mass, info = getAnchorMass(uhc_mode=False, fx=lateral, fz=max(vertical, 0.0), anchor=sizing, soil_type=soil)
        cost = getAnchorCost(type=price, mass=mass, area=info.get("Area", 0.0), aprops=_anchor_props())[0]
    return mass, cost


def _anchor_props():
    global _ANCHOR_PROPS
    try:
        return _ANCHOR_PROPS
    except NameError:
        _ANCHOR_PROPS = loadPointProps(None)["AnchorProps"]
        return _ANCHOR_PROPS


def symmetric_mooring(n_attach, n_anchors, fairlead_radius, fairlead, anchor_radius, water_depth):
    """Options and nodes for equal lines at equal angles, for scripts without a windIO file.

    Returns
    -------
    options : dict, for options["mooring"], with custom lines and anchors
    nodes : array[n_attach + n_anchors, 3], the fairleads and then the anchors, for the input mooring_nodes
    """

    def ring(n, radius, z):
        angles = 2.0 * np.pi * np.arange(n) / n
        angles = angles - angles.mean()
        return np.c_[radius * np.cos(angles), radius * np.sin(angles), np.full(n, float(z))]

    if n_anchors % n_attach:
        raise ValueError("the number of anchors has to be a multiple of the number of fairleads")
    share = n_anchors // n_attach
    options = dict(
        n_attach=n_attach,
        n_anchors=n_anchors,
        n_nodes=n_attach + n_anchors,
        n_lines=n_anchors,
        node_type=["vessel"] * n_attach + ["fixed"] * n_anchors,
        line_ends=[(k // share, n_attach + k) for k in range(n_anchors)],
        line_material=["custom"] * n_anchors,
        anchors=["custom"] * n_anchors,
    )
    return options, np.concatenate((ring(n_attach, fairlead_radius, -fairlead), ring(n_anchors, anchor_radius, -water_depth)))


def kinds(options):
    """Indices of the nodes on the platform, of the anchors and of the free nodes."""
    node_type = np.array(options["node_type"])
    vessel, fixed = node_type == "vessel", (node_type == "fixed") | (node_type == "fix")
    return tuple(np.flatnonzero(k) for k in (vessel, fixed, ~vessel & ~fixed))


class MooringSystem:
    """The lines and nodes in MoorPy, with the platform as a rigid body whose motions are given.

    options has the topology: node_type, and line_ends with the indices of the two nodes of each line.
    """

    names = ["water_depth", "rho_water", "mooring_nodes", "nodes_mass", "nodes_volume", "unstretched_length", "line_diameter",
             "line_mass_density", "line_stiffness"]  # fmt: skip

    def __init__(self, inputs, options):
        depth, rho = float(inputs["water_depth"][0]), float(inputs["rho_water"][0])
        nodes = np.array(inputs["mooring_nodes"], dtype=float)
        self.fairleads, self.anchors, self.free = kinds(options)
        self.ends = options["line_ends"]
        nodes[self.anchors, 2] = -depth
        self.ms = ms = System(depth=depth, rho=rho)
        self.body = ms.addBody(-1, np.zeros(6))
        types = {**dict.fromkeys(self.fairleads, 1), **dict.fromkeys(self.anchors, 1), **dict.fromkeys(self.free, 0)}
        for i, r in enumerate(nodes):
            ms.addPoint(types[i], r, m=float(inputs["nodes_mass"][i]), v=float(inputs["nodes_volume"][i]))
        for i in self.fairleads:
            self.body.attachPoint(int(i) + 1, nodes[i])
        for i, (a, b) in enumerate(self.ends):
            d, m = float(inputs["line_diameter"][i]), float(inputs["line_mass_density"][i])
            kind = dict(name=f"line{i}", d_vol=d, m=m, w=(m - 0.25 * np.pi * d**2 * rho) * ms.g, EA=float(inputs["line_stiffness"][i]))
            for k in ("MBL", "cost", "Ca", "CaAx", "Cd", "CdAx"):
                kind[k] = 0.0  # not used in statics
            ms.addLine(float(inputs["unstretched_length"][i]), kind, nSegs=NPTS_PLOT - 1, pointA=int(a) + 1, pointB=int(b) + 1)
        ms.initialize()
        self.rest = nodes[self.free].ravel()
        self.move(np.zeros(6))

    def move(self, x):
        """Move the platform to x (translations in m, rotations in rad) and return the force and moment on it at its origin."""
        ms = self.ms
        self.body.setPosition(np.asarray(x, dtype=float))
        for line in ms.lineList:
            line.staticSolve(tol=TOL)
        if len(self.free) and not ms.solveEquilibrium(DOFtype="free", tol=1e-5, rmsTol=1e-3, no_fail=True):
            logger.warning("MoorPy did not find the equilibrium of the free nodes of the mooring lines")
        return self.body.getForces()

    def stiffness(self):
        """Stiffness (6, 6) of the lines for motions of the platform from its present position."""
        return self.ms.getCoupledStiffnessA()

    def fairlead_loads(self):
        """Forces (n, 3) on the platform."""
        return np.array([self.ms.pointList[i].getForces() for i in self.fairleads])

    def anchor_loads(self):
        """Forces (n, 3) on the anchors, positive upwards."""
        return np.array([self.ms.pointList[i].getForces() for i in self.anchors])

    def tensions(self):
        """Largest tension of each line."""
        return np.array([max(np.linalg.norm(line.fA), np.linalg.norm(line.fB)) for line in self.ms.lineList])

    def shapes(self):
        return np.array([np.stack(line.getLineCoords(0.0)[:3], axis=1) for line in self.ms.lineList])


def add_mooring_inputs(comp, options):
    """Inputs of MooringSystem for a component."""
    n_nodes, n_lines = len(options["node_type"]), len(options["line_ends"])
    comp.add_input("water_depth", 0.0, units="m")
    comp.add_input("rho_water", 1025.0, units="kg/m**3")
    comp.add_input("mooring_nodes", np.zeros((n_nodes, 3)), units="m")
    comp.add_input("nodes_mass", np.zeros(n_nodes), units="kg")
    comp.add_input("nodes_volume", np.zeros(n_nodes), units="m**3")
    comp.add_input("unstretched_length", np.zeros(n_lines), units="m")
    comp.add_input("line_diameter", np.zeros(n_lines), units="m")
    comp.add_input("line_mass_density", np.zeros(n_lines), units="kg/m")
    comp.add_input("line_stiffness", np.zeros(n_lines), units="N")


def line_paths(options, lengths):
    """The lines from each anchor to the closest fairlead along them, as [(node on the platform, list of lines)]."""
    fairleads, anchors, _ = kinds(options)
    paths = []
    for anchor in anchors:
        best = {anchor: (0.0, [])}
        todo = [anchor]
        while todo:
            node = min(todo, key=lambda i: best[i][0])
            todo.remove(node)
            length, lines = best[node]
            if node in fairleads:
                paths.append((node, lines))
                break
            for i, ends in enumerate(options["line_ends"]):
                if node in ends and i not in lines:
                    other = ends[1] if ends[0] == node else ends[0]
                    if other not in best or length + lengths[i] < best[other][0]:
                        best[other] = length + lengths[i], lines + [i]
                        todo.append(other)
        else:
            raise ValueError(f"The anchor at node {anchor} of the mooring system has no line to the platform")
    return paths


def largest(x):
    """Weights of the largest values along the first axis, with equal shares for values that are the same."""
    top = x.max(axis=0)
    ties = x >= top - 1e-5 * np.abs(top)
    return ties / ties.sum(axis=0)


class Mooring(MatrixFreeComponent):
    """
    Properties, costs and largest loads of the mooring lines and anchors, with MoorPy.

    The loads are the largest ones of two kinds of prescribed motions of the platform: the survival heel, and the largest
    allowed offset in all directions.  The motions that follow from the loads are in PlatformEquilibrium, and limits on them make
    sure that the prescribed ones are larger.

    Parameters
    ----------
    water_depth : float, [m]
        water depth
    rho_water : float, [kg/m**3]
        density of water
    mooring_nodes : numpy array[n_nodes, 3], [m]
        positions of the fairleads, anchors and free nodes (where only the first guess matters).  Anchors are on the seabed
    nodes_mass : numpy array[n_nodes], [kg]
        clump weights
    nodes_volume : numpy array[n_nodes], [m**3]
        volumes of floats
    unstretched_length : numpy array[n_lines], [m]
        unstretched lengths of the lines
    line_diameter : numpy array[n_lines], [m]
        diameters of cylinders with the same displaced water as the lines
    line_mass_density, line_stiffness, line_breaking_load, line_cost_rate : numpy array[n_lines]
        mass per length (kg/m), stiffness E*A (N), minimum breaking load (N) and cost per length (USD/m)
    anchor_mass, anchor_cost : numpy array[n_anchors], [kg], [USD]
        mass and cost of each anchor, if its type is custom.  Others are sized for their loads
    anchor_max_vertical_load, anchor_max_lateral_load : numpy array[n_anchors], [N]
        largest loads that the anchors can take.  Drag embedment anchors that are not custom take no vertical load
    max_surge_fraction : float
        largest allowed offset as a fraction of the water depth
    survival_heel : float, [rad]
        heel in survival conditions

    Returns
    -------
    line_mass, line_cost : numpy array[n_lines], [kg], [USD]
        mass and cost of the lines
    mooring_anchor_mass, mooring_anchor_cost : numpy array[n_anchors], [kg], [USD]
        mass and cost of the anchors
    mooring_mass, mooring_cost : float, [kg], [USD]
        total of lines and anchors
    mooring_stiffness : numpy array[6, 6], [N/m]
        stiffness of the mooring system for motions of the platform about the origin, without offset
    mooring_neutral_load : numpy array[n_attach, 3], [N]
        forces on the platform at the fairleads without offset
    max_surge_restoring_force : float, [N]
        smallest restoring force at the largest allowed offset
    mooring_max_tension : numpy array[n_lines], [N]
        largest tension of each line
    mooring_anchor_design_load : numpy array[n_anchors, 2], [N]
        largest lateral and vertical load of each anchor
    mooring_plot_matrix : numpy array[n_lines, NPTS_PLOT, 3], [m]
        shapes of the lines without offset, for plots
    constr_axial_load : float
        largest tension times safety factor relative to the breaking load (must be <= 1)
    constr_mooring_length : float
        largest length of the lines relative to a limit (must be <= 1).  Longer catenary lines would hang down vertically, and
        longer tendons would become slack at the survival heel
    constr_anchor_vertical, constr_anchor_lateral : numpy array[n_anchors], [N]
        largest allowed load minus load times safety factor (must be >= 0)
    """

    derivative_method = "fd"  # MoorPy only works with real numbers
    angles = np.deg2rad(np.arange(0.0, 360.0, 5.0))  # of the offsets

    def initialize(self):
        self.options.declare("options")
        self.options.declare("gamma")
        self.options.declare("soil", default="medium clay")

    def setup(self):
        opt = self.options["options"]
        fairleads, anchors, _ = kinds(opt)
        n_lines, n_anchors = len(opt["line_ends"]), len(anchors)
        for kind in opt["anchors"]:
            check_anchor(kind, self.options["soil"])

        add_mooring_inputs(self, opt)
        self.add_input("line_breaking_load", np.zeros(n_lines), units="N")
        self.add_input("line_cost_rate", np.zeros(n_lines), units="USD/m")
        self.add_input("anchor_mass", np.zeros(n_anchors), units="kg")
        self.add_input("anchor_cost", np.zeros(n_anchors), units="USD")
        self.add_input("anchor_max_vertical_load", 1e30 * np.ones(n_anchors), units="N")
        self.add_input("anchor_max_lateral_load", 1e30 * np.ones(n_anchors), units="N")
        self.add_input("max_surge_fraction", 0.1)
        self.add_input("survival_heel", 0.0, units="rad")

        self.add_output("line_mass", np.zeros(n_lines), units="kg")
        self.add_output("line_cost", np.zeros(n_lines), units="USD")
        self.add_output("mooring_anchor_mass", np.zeros(n_anchors), units="kg")
        self.add_output("mooring_anchor_cost", np.zeros(n_anchors), units="USD")
        self.add_output("mooring_mass", 0.0, units="kg")
        self.add_output("mooring_cost", 0.0, units="USD")
        self.add_output("mooring_stiffness", np.zeros((6, 6)), units="N/m")
        self.add_output("mooring_neutral_load", np.zeros((len(fairleads), 3)), units="N")
        self.add_output("max_surge_restoring_force", 0.0, units="N")
        self.add_output("mooring_max_tension", np.zeros(n_lines), units="N")
        self.add_output("mooring_anchor_design_load", np.zeros((n_anchors, 2)), units="N")
        self.add_output("mooring_plot_matrix", np.zeros((n_lines, NPTS_PLOT, 3)), units="m")

        self.add_output("constr_axial_load", 0.0)
        self.add_output("constr_mooring_length", 0.0)
        self.add_output("constr_anchor_vertical", np.zeros(n_anchors), units="N")
        self.add_output("constr_anchor_lateral", np.zeros(n_anchors), units="N")

    def cases(self, inputs):
        """Results for each line, path between anchor and platform, and position of the platform, which are smooth functions."""
        opt, gamma = self.options["options"], self.options["gamma"]
        depth, heel = float(inputs["water_depth"][0]), float(inputs["survival_heel"][0])
        length = inputs["unstretched_length"]

        # Without offset
        system = MooringSystem(inputs, opt)
        neutral = system.move(np.zeros(6))
        y = dict(stiffness=system.stiffness(), neutral=system.fairlead_loads(), shapes=system.shapes())

        # Limits on the length of the lines
        ratios, taut = [], False
        nodes = inputs["mooring_nodes"]
        for anchor, (fairlead, lines) in zip(system.anchors, line_paths(opt, length)):
            L, rise = length[lines].sum(), depth + nodes[fairlead, 2]
            if L > rise:
                ratios.append(L / (0.95 * (np.linalg.norm(nodes[anchor, :2] - nodes[fairlead, :2]) + rise)))
            else:
                taut = True
                ratios.append(L / (rise - gamma * np.linalg.norm(nodes[fairlead, :2]) * np.sin(heel)))
        y["ratios"] = np.array(ratios)

        # Loads at the survival heel, and at the largest allowed offset in all directions
        tensions, anchors = [], []

        def record():
            f = system.anchor_loads()
            tensions.append(system.tensions())
            anchors.append(np.stack((np.hypot(f[:, 0], f[:, 1]), f[:, 2]), axis=1))

        offset = float(inputs["max_surge_fraction"][0]) * depth
        system.move([0.0, 0.0, 0.0, 0.0, heel, 0.0])
        record()
        restore, heave = [], 0.0
        for a in self.angles:
            x = np.array([offset * np.cos(a), offset * np.sin(a), heave, 0.0, 0.0, 0.0])
            f = system.move(x)
            for _ in range(20 if taut else 0):  # tendons pull the platform down until the vertical force is the same again
                slope = system.stiffness()[2, 2]
                x[2] = heave = heave + np.clip((f[2] - neutral[2]) / slope, -5.0, 5.0)
                f = system.move(x)
                if abs(f[2] - neutral[2]) < 1e-8 * abs(neutral[2]):
                    break
            record()
            restore.append(-f[0] * np.cos(a) - f[1] * np.sin(a))
        y.update(tensions=np.array(tensions), anchors=np.array(anchors), restore=np.array(restore))
        return y

    def anchor_sizes(self, inputs, load):
        """Mass and cost of the anchors for their loads."""
        mass, cost = inputs["anchor_mass"].copy(), inputs["anchor_cost"].copy()
        for i, kind in enumerate(self.options["options"]["anchors"]):
            if kind != "custom":
                mass[i], cost[i] = size_anchor(kind, *load[i], self.options["soil"])
        return mass, cost

    def drag_anchors(self):
        return np.array([kind == "drag_embedment" for kind in self.options["options"]["anchors"]])

    def compute(self, inputs, outputs):
        gamma, length = self.options["gamma"], inputs["unstretched_length"]
        y = self.cases(inputs)
        outputs["mooring_stiffness"] = y["stiffness"]
        outputs["mooring_neutral_load"] = y["neutral"]
        outputs["mooring_plot_matrix"] = y["shapes"]
        outputs["constr_mooring_length"] = y["ratios"].max()
        outputs["max_surge_restoring_force"] = y["restore"].min()
        outputs["mooring_max_tension"] = T = y["tensions"].max(axis=0)
        outputs["mooring_anchor_design_load"] = load = y["anchors"].max(axis=0)
        outputs["constr_axial_load"] = gamma * np.max(T / inputs["line_breaking_load"])

        # Anchors
        vertical = np.where(self.drag_anchors(), 0.0, inputs["anchor_max_vertical_load"])
        outputs["constr_anchor_lateral"] = inputs["anchor_max_lateral_load"] - gamma * load[:, 0]
        outputs["constr_anchor_vertical"] = vertical - gamma * load[:, 1]
        mass, cost = self.anchor_sizes(inputs, load)
        outputs["mooring_anchor_mass"], outputs["mooring_anchor_cost"] = mass, cost

        # Totals
        outputs["line_mass"] = lines = inputs["line_mass_density"] * length
        outputs["mooring_mass"] = lines.sum() + mass.sum()
        outputs["line_cost"] = lines = inputs["line_cost_rate"] * length
        outputs["mooring_cost"] = lines.sum() + cost.sum()

    def directional_derivative(self, inputs, direction):
        """Finite differences of the results for each line and position, and exact derivatives of all that follows from them.

        Lines of a symmetric mooring system have the same largest load.  Finite differences of the maximum would have a kink
        there: with one line changed at a time, the sum over the lines would not be the change for all lines together.
        """
        now = self._point(inputs)
        if getattr(self, "_state", None) is None or self._state[0] != now:
            self._state = now, self.cases(inputs)
        y = self._state[1]
        change = lambda k: direction.get(k, 0.0 * inputs[k])
        size = max(np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items())
        h = self.fd_step / size
        if any(k in direction for k in MooringSystem.names + ["max_surge_fraction", "survival_heel"]):
            above, below = (self.cases({k: inputs[k] + sign * h * change(k) for k in inputs}) for sign in (1.0, -1.0))
            dy = {k: (above[k] - below[k]) / (2.0 * h) for k in y}
        else:
            dy = {k: 0.0 * v for k, v in y.items()}

        gamma, length, strength = self.options["gamma"], inputs["unstretched_length"], inputs["line_breaking_load"]
        d = dict(mooring_stiffness=dy["stiffness"], mooring_neutral_load=dy["neutral"], mooring_plot_matrix=dy["shapes"])
        d["constr_mooring_length"] = np.sum(largest(y["ratios"]) * dy["ratios"])
        d["max_surge_restoring_force"] = np.sum(largest(-y["restore"]) * dy["restore"])
        T, dT = y["tensions"].max(axis=0), np.sum(largest(y["tensions"]) * dy["tensions"], axis=0)
        d["mooring_max_tension"] = dT
        d["constr_axial_load"] = gamma * np.sum(largest(T / strength) * (dT - T / strength * change("line_breaking_load")) / strength)

        load, dload = y["anchors"].max(axis=0), np.sum(largest(y["anchors"]) * dy["anchors"], axis=0)
        d["mooring_anchor_design_load"] = dload
        vertical = np.where(self.drag_anchors(), 0.0, change("anchor_max_vertical_load"))
        d["constr_anchor_lateral"] = change("anchor_max_lateral_load") - gamma * dload[:, 0]
        d["constr_anchor_vertical"] = vertical - gamma * dload[:, 1]
        sides = []
        step = 1e-4 * np.max(np.abs(load)) / (np.max(np.abs(dload)) or 1.0)
        for sign in (1.0, -1.0):
            moved = {k: inputs[k] + sign * step * change(k) for k in ("anchor_mass", "anchor_cost")}
            sides.append(self.anchor_sizes(moved, load + sign * step * dload))
        dmass, dcost = ((a - b) / (2.0 * step) for a, b in zip(*sides))
        d["mooring_anchor_mass"], d["mooring_anchor_cost"] = dmass, dcost

        d["line_mass"] = change("line_mass_density") * length + inputs["line_mass_density"] * change("unstretched_length")
        d["mooring_mass"] = d["line_mass"].sum() + dmass.sum()
        d["line_cost"] = change("line_cost_rate") * length + inputs["line_cost_rate"] * change("unstretched_length")
        d["mooring_cost"] = d["line_cost"].sum() + dcost.sum()
        return d

    def setup_partials(self):
        opt = self.options["options"]
        custom = all(k == "custom" for k in opt["anchors"])
        sized = [] if custom else ["mooring_anchor_mass", "mooring_anchor_cost", "mooring_mass", "mooring_cost"]
        anchors = ["mooring_anchor_design_load", "constr_anchor_vertical", "constr_anchor_lateral"] + sized
        extreme = ["max_surge_restoring_force", "mooring_max_tension", "constr_axial_load"] + anchors
        neutral = ["mooring_stiffness", "mooring_neutral_load", "mooring_plot_matrix"]
        self.declare_partials(neutral + extreme, MooringSystem.names)
        self.declare_partials(extreme, "max_surge_fraction")
        self.declare_partials([k for k in extreme if k != "max_surge_restoring_force"], "survival_heel")

        self.declare_partials("constr_axial_load", "line_breaking_load")
        self.declare_partials("constr_mooring_length", ["water_depth", "mooring_nodes", "unstretched_length", "survival_heel"])
        self.declare_partials("constr_anchor_vertical", "anchor_max_vertical_load")
        self.declare_partials("constr_anchor_lateral", "anchor_max_lateral_load")
        self.declare_partials(["mooring_anchor_mass", "mooring_mass"], "anchor_mass")
        self.declare_partials(["mooring_anchor_cost", "mooring_cost"], "anchor_cost")
        self.declare_partials("line_mass", ["unstretched_length", "line_mass_density"])
        self.declare_partials("line_cost", ["unstretched_length", "line_cost_rate"])
        self.declare_partials(["mooring_mass", "mooring_cost"], "unstretched_length")
        self.declare_partials("mooring_mass", "line_mass_density")
        self.declare_partials("mooring_cost", "line_cost_rate")
