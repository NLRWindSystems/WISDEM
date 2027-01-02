"""Beam model of a tower, and the pile below it, with the mass of the nacelle and rotor on top."""

import numpy as np
from scipy.linalg import block_diag

from .aero import cross_matrix
from .soil import pile_springs

PROPERTIES = 9  # A, Asy, Asz, J, Iy, Iz, E, G, rho


def tube_section(D, t, E, G, rho):
    """Properties of thin or thick tubes in the order of gradframe.  Also for complex numbers."""
    ro, ri = D / 2, D / 2 - t
    A, I = np.pi * (ro**2 - ri**2), np.pi / 4 * (ro**4 - ri**4)
    r = ri / ro
    As = A / (0.54414 + 2.97294 * r - 1.51899 * r**2)
    one = np.ones_like(A)
    return np.stack([A, As, As, 2 * I, I, I, E * one, G * one, rho * one], axis=-1)


def interpolation(s, x):
    """Matrix of linear interpolation from positions s, which may repeat at steps, to x."""
    P = np.zeros((len(x), len(s)))
    for i, y in enumerate(x):
        j = int(np.clip(np.searchsorted(s, y, side="right") - 1, 0, len(s) - 2))
        while j > 0 and s[j + 1] == s[j]:
            j -= 1
        a = (y - s[j]) / (s[j + 1] - s[j])
        P[i, j], P[i, j + 1] = 1 - a, a
    return P


def _step(function, *values):
    """Values of a function of arrays, and its derivatives with respect to each of them, element by element."""
    out = []
    for i in range(len(values)):
        y = [np.asarray(v) + (1e-30j if i == j else 0j) for j, v in enumerate(values)]
        out.append(function(*y).imag / 1e-30)
    return function(*values), out


def steps(s, gap):
    """Positions where those closer than the gap are the same.  Files often describe a step by two positions 1 mm apart; such short elements are so stiff
    that rounding errors spoil the slow motions of a floating platform."""
    s = np.array(s, float)
    for i in range(1, len(s)):
        if s[i] - s[i - 1] < gap:
            s[i] = s[i - 1]
    if s[-1] < 1.0:  # the end stays
        s[s == s[-1]] = 1.0
    return s


class TowerModel:
    """Finite element model with one static load case for each operating condition.

    The elements go from the foot of the tower, or the tip of the pile, up to the nacelle.  Diameters and wall thicknesses are given at the
    positions of the members in the turbine: `outer` and `t` have those of the pile and then those of the tower.

    Parameters
    ----------
    turbine : rawt.Turbine
    loads : list of (6,) arrays
        mean loads at the hub in each condition
    wind : list of float
        wind speed at hub height for the drag of the tower
    n_elements : int
        of the tower, at least; there are nodes at all positions where properties are given.  The elements of a pile are 60 / n_elements m long,
        and 100 / n_elements m in the soil.  Or the `layout` of another model, to keep the number of elements when heights change.
    """

    def __init__(self, turbine, loads, wind, n_elements=20):
        from .solvers import gradframe

        if turbine.tower is None or turbine.nacelle is None or turbine.rotor is None:
            raise ValueError("the model needs a tower, a rotor and the mass of the nacelle and rotor (option rna)")
        self.turbine, site, pile = turbine, turbine.site, turbine.monopile
        self.members = [turbine.tower] if pile is None else [pile, turbine.tower]
        if pile is not None and np.linalg.norm(turbine.tower.ends[0] - pile.ends[1]) > 0.01:
            raise ValueError("the foot of the tower must be at the top of the pile")
        for m in self.members:
            if not m.circular or not np.allclose(m.ends[0, :2], m.ends[1, :2]):
                raise ValueError("member {}: only upright tubes can stand on the ground".format(m.name))
        self.soil = pile is not None and site.soil_shear_modulus is not None
        if self.soil and pile.ends[0, 2] >= -site.depth:
            raise ValueError("the pile does not reach into the soil: its tip is at {:g} m".format(pile.ends[0, 2]))
        xyz, blocks, low = [], [], []
        self.layout = []  # for each member, the elements between positions with given properties
        for k, m in enumerate(self.members):
            given = steps(m.s, 0.02 / np.linalg.norm(m.ends[1] - m.ends[0]))
            s = self._nodes(m, given, n_elements[k] if isinstance(n_elements, list) else n_elements)
            blocks.append(interpolation(given, 0.5 * (s[1:] + s[:-1])))  # from given positions to elements
            low.append(interpolation(given, s[:-1]))  # at the lower end of each element, for stresses
            xyz.append(m.ends[0] + np.outer(s, m.ends[1] - m.ends[0]))
        self.joint = len(xyz[0]) - 1
        xyz = np.vstack([xyz[0]] + [x[1:] for x in xyz[1:]])
        self.P, self.P0 = block_diag(*blocks), block_diag(*low)
        ends = np.cumsum([0] + [len(m.s) for m in self.members])
        self.parts = {"" if m.part == "tower" else "pile_": slice(a, b) for m, a, b in zip(self.members, ends[:-1], ends[1:])}
        self.n = self.P.shape[0]
        self.z, self.length = xyz[:, 2], np.diff(xyz[:, 2])
        self.given = {k: np.concatenate([getattr(m, k) for m in self.members]) for k in ("outer", "t", "E", "G", "rho")}
        self.E, self.G, self.rho = (self.P @ self.given[k] for k in ("E", "G", "rho"))
        self.Cd, self.Ca = (self.P @ np.concatenate([getattr(m, k)[:, 0] for m in self.members]) for k in ("Cd", "Ca"))
        self.ground = 0.0 if site.depth else self.z[0]  # where the wind starts
        middle = 0.5 * (self.z[1:] + self.z[:-1])
        if site.depth:
            self.dry = np.flatnonzero(middle > 0)
            self.wet = np.flatnonzero((middle < 0) & (middle > -site.depth))
            self.buried = np.flatnonzero(middle < -site.depth)
        else:
            self.dry, self.wet, self.buried = np.arange(self.n), np.arange(0), np.arange(0)
        self.flooded = pile is not None and pile.flooded
        r = turbine.rotor
        self.arm = np.array([-r.overhang if r.upwind else r.overhang, 0.0, r.hub_height - self.z[-1]])
        self.hub = np.block([[np.eye(3), np.zeros((3, 3))], [cross_matrix(self.arm), np.eye(3)]])  # loads at the hub -> at the top
        height = np.maximum(middle - self.ground, 1e-3) / (r.hub_height - self.ground)
        self.U = np.outer(np.asarray(wind, float), height**site.shear)  # (case, element)
        self.U[:, np.setdiff1d(np.arange(self.n), self.dry)] = 0.0
        f = gradframe.Frame.line(xyz)
        f.set_sections(**dict(zip(("A", "Asy", "Asz", "J", "Iy", "Iz", "E", "G", "rho"), self.section(self.given["outer"], self.given["t"]).T)))
        if self.soil:
            f.foundation = np.zeros((self.n, 2, 6))
            f.add_node_matrix(0, K=np.zeros(6))
        elif turbine.support == "floating":
            f.add_node_matrix(0, K=np.zeros(6), offset=-xyz[0])  # water and moorings, about the origin
        elif pile is None and site.foundation is not None:
            f.add_node_matrix(0, K=site.foundation)
        else:
            f.fix(0)
        if len(self.wet):
            f.added_mass = np.zeros((self.n, 3))
        a = turbine.nacelle
        f.add_mass(self.n, a.mass, a.cg, a.inertia)
        if turbine.transition_mass:
            f.add_mass(self.joint if pile is not None else 0, turbine.transition_mass)
        for mass, at in turbine.point_masses:
            node = int(np.argmin(np.abs(self.z - at[2])))
            f.add_mass(node, mass, np.asarray(at) - xyz[node])
        if turbine.support == "floating":
            f.add_mass(0, 1.0)  # the platform
        for q, load in enumerate(loads):
            c = f.add_case(gravity=(0, 0, -site.gravity), geometric=True)
            top = self.hub @ load
            c.add_node_force(self.n, top[:3], top[3:])
            for e in range(self.n):
                c.add_dist_load(e, np.zeros(3))
            if turbine.support == "floating":
                c.add_arm_force(0, -xyz[0], np.zeros(3))
        self.model = f.build(stations=(0.0,))
        self.n_cases = len(loads)
        self.more_interface = np.arange(0)  # further degrees of freedom at which motions cause forces, see `response.Response`
        self.free = np.flatnonzero(~self.model.fixed.ravel())
        self.set(self.given["outer"], self.given["t"])

    def _nodes(self, m, given, n_elements):
        """Positions of the nodes along a member."""
        s, depth = np.unique(given), self.turbine.site.depth
        if m.part == "tower":
            count = lambda a, b: (b - a) * n_elements
        else:
            z0, size = m.ends[0, 2], m.ends[1, 2] - m.ends[0, 2]
            cuts = [(z - z0) / size for z in (0.0, -depth)]
            s = np.unique(np.concatenate((s, [x for x in cuts if 0 < x < 1 and np.abs(s - x).min() > 1e-9])))
            if not self.soil:  # clamped at the sea floor
                s = s[s >= cuts[1] - 1e-9]
            count = lambda a, b: (b - a) * size * n_elements / (60.0 if 0.5 * (a + b) > cuts[1] else 100.0)
        if isinstance(n_elements, list):
            parts = list(n_elements)
            if len(parts) != len(s) - 1:
                raise ValueError("the layout of the {} has {} spans, not {}: a position with given properties passed the water line or the sea floor".format(
                    m.name, len(parts), len(s) - 1))
        else:
            parts = [max(1, int(np.ceil(count(a, b) - 1e-9))) for a, b in zip(s[:-1], s[1:])]
        self.layout.append(parts)
        return np.concatenate([np.linspace(a, b, k + 1)[:-1] for a, b, k in zip(s[:-1], s[1:], parts)] + [[s[-1]]])

    def section(self, outer, t):
        return tube_section(self.P @ outer, self.P @ t, self.E, self.G, self.rho)

    def drag(self):
        """Change of the drag of each element (N/m) per m/s of wind: (case, element)."""
        return self.turbine.site.rho_air * self.Cd * self.D * self.U

    # ---- water and soil ----
    def _water_mass(self, D, t):
        """Added mass per length of the elements in the water, and the mass of the water inside."""
        rho, wet = self.turbine.site.rho_water, self.wet
        inside = (D - 2 * t) ** 2 if self.flooded else 0.0
        return rho * np.pi / 4 * (self.Ca[wet] * D**2 + inside)

    def _uplift(self, D, t):
        """Buoyancy per length, less the weight of the water inside."""
        s = self.turbine.site
        return s.rho_water * s.gravity * (np.pi * t * (D - t) if self.flooded else np.pi / 4 * D**2)

    def _springs(self, D):
        """Stiffness of the soil for a diameter at the tip: along the pile, vertical and against twist."""
        s = self.turbine.site
        depths = -s.depth - self.z[: len(self.buried) + 1]
        depths[-1] = 0.0
        return pile_springs(D, depths, s.soil_shear_modulus, s.soil_poisson, s.soil_profile, s.soil_factor)

    def soil_nodes(self, derivative=False):
        """Sideways stiffness of the soil, summed at the nodes (N/m), for its damping."""
        D = self.outer[0] + (1e-30j if derivative else 0.0)
        out = np.zeros(self.n + 1, complex if derivative else float)
        if self.soil:
            k, L = self._springs(D)[0], self.length[self.buried]
            out[self.buried] += L * (2 * k[:, 0] + k[:, 1]) / 6
            out[self.buried + 1] += L * (k[:, 0] + 2 * k[:, 1]) / 6
        return out.imag / 1e-30 if derivative else out

    # ---- design ----
    def set(self, outer, t, nacelle=None):
        """Change the design: diameter and wall thickness at the positions of the members, and the 10 values of the nacelle."""
        self.outer, self.t = np.array(outer, float), np.array(t, float)
        self.D = self.P @ self.outer
        self.model.set("section", self.section(self.outer, self.t))
        if nacelle is not None:
            x = self.model.get("point_mass")
            x[0] = np.ravel(nacelle)
            self.model.set("point_mass", x)
        wet = self.wet
        D, wall = self.D[wet], (self.P @ self.t)[wet]
        if len(wet):
            x = np.zeros((self.n, 3))
            x[wet, 1:] = self._water_mass(D, wall)[:, None]
            self.model.set("added_mass", x)
        if self.soil:
            k, k_z, k_phi = self._springs(self.outer[0])
            x = np.zeros((self.n, 2, 6))
            x[self.buried, :, :2] = k[:, :, None]
            self.model.set("foundation", x)
            x = self.model.get("node_matrix")
            x[0, 3 + 14], x[0, 3 + 35] = k_z, k_phi
            self.model.set("node_matrix", x)
        d = self.drag()
        for q in range(self.n_cases):
            w = self.model.get("case{}.dist_load".format(q))
            w[:, 2] = w[:, 5] = 0.5 * d[q] * self.U[q]
            if len(wet):
                w[wet, 4] = w[wet, 7] = self._uplift(D, wall)
            self.model.set("case{}.dist_load".format(q), w)

    @property
    def nacelle(self):
        return self.model.get("point_mass")[0]

    def split(self, x):
        """A design, or derivatives with respect to it in the last axis, by the names of the inputs."""
        n = len(self.outer)
        out = {p + name: x[..., slice(at + c.start, at + c.stop)] for p, c in self.parts.items() for name, at in (("diameter", 0), ("thickness", n))}
        return out | {"nacelle": x[..., 2 * n:]}

    def mean_moments(self, case):
        """Static bending moments (Nm) about y and x at the lower end of each element: (element, 2)."""
        f = self.model.static(case).section_forces[:, 0]
        return np.stack((f[:, 4], -f[:, 5]), axis=1)

    def mean_axial(self, case):
        """Static axial force (N) at the lower end of each element, positive for tension."""
        return self.model.static(case).section_forces[:, 0, 0].copy()

    def frequencies(self, n=6, case=0):
        return self.model.modes(n, case=case)

    def reverse(self, items, more=()):
        """Derivatives with respect to diameters, thicknesses and the 10 values of the nacelle, one after the other (see `split`): a row for each item.

        Items are pairs of weights of results of gradframe, and of a dictionary for effects outside of it: drag, (case, element) weights of `drag()`; by_D, derivatives with
        respect to the diameters of the elements; and by_tip, to the diameter at the tip of the pile.
        With names of further inputs of gradframe in `more`, also a dictionary with the derivatives with respect to these.
        """
        loads = ["case{}.dist_load".format(q) for q in range(self.n_cases)]
        names = ["section", "point_mass"] + loads + (["added_mass"] if len(self.wet) else []) + (["foundation", "node_matrix"] if self.soil else [])
        g = self.model.reverse([weights for weights, _ in items], names + [x for x in more if x not in names])
        D, t = self.D, self.P @ self.t
        slopes = _step(lambda D, t: tube_section(D, t, self.E, self.G, self.rho).T, D, t)[1]
        dD, dt = (np.sum(g["section"] * x.T, axis=2) for x in slopes)  # (item, element)
        slope = self.turbine.site.rho_air * self.Cd * self.U  # of drag() with diameter
        for q, name in enumerate(loads):
            dD = dD + (g[name][:, :, 2] + g[name][:, :, 5]) * 0.5 * slope[q] * self.U[q]
        for i, (_, other) in enumerate(items):
            if "drag" in other:
                dD[i] += np.sum(other["drag"] * slope, axis=0)
            if "by_D" in other:
                dD[i] += other["by_D"]
        wet = self.wet
        if len(wet):
            up = sum(g[x][:, wet, 4] + g[x][:, wet, 7] for x in loads)
            for function, w in ((self._water_mass, g["added_mass"][:, wet, 1:].sum(axis=2)), (self._uplift, up)):
                a, b = _step(function, D[wet], t[wet])[1]
                dD[:, wet] += w * a
                dt[:, wet] += w * b
        outer = dD @ self.P
        outer[:, 0] += [other.get("by_tip", 0.0) for _, other in items]
        if self.soil:
            k, k_z, k_phi = self._springs(self.outer[0] + 1e-30j)
            w = g["foundation"][:, self.buried, :, :2].sum(axis=3)
            outer[:, 0] += (np.sum(w * np.imag(k), axis=(1, 2)) + g["node_matrix"][:, 0, 17] * k_z.imag + g["node_matrix"][:, 0, 38] * k_phi.imag) / 1e-30
        rows = np.concatenate((outer, dt @ self.P, g["point_mass"][:, 0]), axis=1)
        return (rows, {k: g[k] for k in more}) if more else rows
