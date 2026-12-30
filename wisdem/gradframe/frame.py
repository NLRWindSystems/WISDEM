"""Model definition, analysis and total derivatives.

Units are any consistent set.  Nodes and elements are numbered from zero.
DOF order at a node is x, y, z, rx, ry, rz.  Section order is
[extension, shear-y, shear-z, twist, bend-y, bend-z] with x along the element.
"""
from __future__ import annotations

import copy

import numpy as np

from . import _core
from .modes import Modes

ISO = ("A", "Asy", "Asz", "J", "Iy", "Iz", "E", "G", "rho")
_IU = np.triu_indices(6)
_DOF = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}


def tube(D, t, E, G, rho):
    """Isotropic circular-tube section properties as keyword arguments for set_sections."""
    D, t = np.asarray(D, float), np.asarray(t, float)
    ro, ri = D / 2, D / 2 - t
    A = np.pi * (ro**2 - ri**2)
    inertia = np.pi / 4 * (ro**4 - ri**4)
    r = ri / ro
    As = A / (0.54414 + 2.97294 * r - 1.51899 * r**2)
    return dict(A=A, Asy=As, Asz=As, J=2 * inertia, Iy=inertia, Iz=inertia, E=E, G=G, rho=rho)


def isotropic_section_matrices(A, Asy, Asz, J, Iy, Iz, E, G, rho):
    """6x6 stiffness and mass matrices equivalent to an isotropic section."""
    K = np.diag([E * A, G * Asy, G * Asz, G * J, E * Iy, E * Iz])
    M = rho * np.diag([A, A, A, Iy + Iz, Iy, Iz])
    return K, M


def _beam_ends(xyz, conn, offset, radius):
    a, b = xyz[conn[:, 0]], xyz[conn[:, 1]]
    if offset is None:
        return a, b
    a, b = a + offset[:, :3], b + offset[:, 3:]
    length = np.linalg.norm(b - a, axis=1)
    bad = np.flatnonzero(length - radius.sum(1) <= 1e-9 * length.max())
    if len(bad):
        raise ValueError(f"rigid end offsets leave no flexible length in elements {bad.tolist()}; "
                         "for a member of several elements see Frame.space_nodes")
    e = (b - a) / length[:, None]
    return a + e * radius[:, :1], b - e * radius[:, 1:]


class LoadCase:
    """Loads for one static case.  Created by Frame.add_case."""

    def __init__(self, frame, gravity, omega, origin, geometric):
        nN, nE = len(frame.xyz), len(frame.conn)
        self.gravity = np.asarray(gravity, float)
        self.rotating = omega is not None
        self.omega = np.zeros(3) if omega is None else np.asarray(omega, float)
        self.origin = np.asarray(origin, float)
        self.geometric = bool(geometric)
        self.node_force = np.zeros((nN, 6))
        self.node_disp = np.zeros((nN, 6))
        self.strain0 = np.zeros((nE, 6))
        self._frame = frame
        self._dist, self._point, self._arm = [], [], []

    def add_node_force(self, node, force, moment=(0, 0, 0)):
        self.node_force[node] += np.r_[force, moment]
        return self

    def add_arm_force(self, node, offset, force):
        """Force of fixed direction acting at node + offset, rigidly attached to the node.

        With geometric=True the force keeps acting at the moved point, which adds the
        rotational stiffness that node_force with an equivalent moment would miss.
        """
        self._arm.append((int(node), np.r_[offset, force].astype(float)))
        return self

    def add_dist_load(self, elem, w1, w2=None, xi1=0.0, xi2=1.0, frame="global"):
        """Force per length varying linearly from w1 at xi1 to w2 at xi2 (fractions of length)."""
        if not 0 <= xi1 < xi2 <= 1:
            raise ValueError("need 0 <= xi1 < xi2 <= 1")
        w2 = w1 if w2 is None else w2
        self._dist.append((int(elem), _is_global(frame), np.r_[xi1, xi2, w1, w2].astype(float)))
        return self

    def add_point_load(self, elem, xi, force, moment=(0, 0, 0), frame="global"):
        if not 0 <= xi <= 1:
            raise ValueError("need 0 <= xi <= 1")
        self._point.append((int(elem), _is_global(frame), np.r_[xi, force, moment].astype(float)))
        return self

    def add_temperature(self, elem, alpha, dT=0.0, dTy=0.0, dTz=0.0, hy=1.0, hz=1.0):
        """Mean temperature rise dT and face-to-face differences dTy, dTz (+face minus -face)."""
        self.strain0[elem, 0] += alpha * dT
        self.strain0[elem, 5] -= alpha * dTy / hy
        self.strain0[elem, 4] += alpha * dTz / hz
        return self

    def prescribe(self, node, dof, value):
        i = _DOF.get(dof, dof)
        if not self._frame.fixed[node, i]:
            raise ValueError("displacements can only be prescribed at fixed degrees of freedom")
        self.node_disp[node, i] = value
        return self


def _is_global(frame):
    if frame not in ("global", "local"):
        raise ValueError("frame must be 'global' or 'local'")
    return int(frame == "global")


class Frame:
    """Builder for a frame model.  Call build() to get an analysable Model."""

    def __init__(self, xyz, conn, *, shear=True, lumped_mass=False, load_stiffness=True, wagner=True):
        self.xyz = np.array(xyz, float).reshape(-1, 3)
        self.conn = np.array(conn, int).reshape(-1, 2)
        nN, nE = len(self.xyz), len(self.conn)
        if nE == 0 or self.conn.min() < 0 or self.conn.max() >= nN:
            raise ValueError("element connectivity refers to nodes that do not exist")
        d = self.xyz[self.conn[:, 1]] - self.xyz[self.conn[:, 0]]
        length = np.linalg.norm(d, axis=1)
        if np.any(length == 0):
            raise ValueError(f"elements with zero length: {np.flatnonzero(length == 0).tolist()}")
        self.fixed = np.zeros((nN, 6), bool)
        self.roll = np.zeros(nE)
        self.opts = dict(shear=shear, lumped=lumped_mass, load_stiffness=load_stiffness, wagner=wagner)
        # local y = ref x (element axis).  Default: local y horizontal; global Y for vertical members.
        ex = d / length[:, None]
        self.ref = np.tile([0.0, 0.0, 1.0], (nE, 1))
        vert = np.hypot(ex[:, 0], ex[:, 1]) < 1e-6
        self.ref[vert] = np.c_[-np.sign(ex[vert, 2]), np.zeros(vert.sum()), np.zeros(vert.sum())]
        self.section = None
        self.general = False
        self.foundation = None  # springs per length in global axes: (elements, 6), or (elements, 2, 6) for values at both ends
        self.added_mass = None
        self._mass, self._matrix, self.cases = [], [], []
        self._platforms, self._elem_mass = [], []
        self.end_offset = self.end_radius = None

    @classmethod
    def line(cls, points, **kw):
        """A chain of elements through consecutive points."""
        n = len(points)
        return cls(points, np.c_[np.arange(n - 1), np.arange(1, n)], **kw)

    def fix(self, node, dofs="all"):
        self.fixed[node, slice(None) if isinstance(dofs, str) and dofs == "all"
                   else [_DOF.get(d, d) for d in dofs]] = True
        return self

    def set_sections(self, *, roll=None, **props):
        """Isotropic properties A, Asy, Asz, J, Iy, Iz, E, G, rho (scalars or one per element)."""
        missing = set(ISO) - set(props)
        if set(props) - set(ISO) or (missing - {"Asy", "Asz"}) or (missing and self.opts["shear"]):
            raise ValueError(f"expected section properties {ISO}; missing {sorted(missing)}")
        for k in missing:
            props[k] = props["A"]
        s = np.stack([np.broadcast_to(np.asarray(props[k], float), len(self.conn)) for k in ISO], 1)
        if np.any(s[:, :8] <= 0) or np.any(s[:, 8] < 0):
            raise ValueError("section properties must be positive (density may be zero)")
        self.section, self.general = s.copy(), False
        return self._set_roll(roll)

    def set_section_matrices(self, K, M, *, roll=None):
        """Full symmetric 6x6 section stiffness and mass per unit length in element axes."""
        nE = len(self.conn)
        K, M = (np.broadcast_to(np.asarray(a, float), (nE, 6, 6)) for a in (K, M))
        for a, name in ((K, "stiffness"), (M, "mass")):
            if not np.allclose(a, np.swapaxes(a, 1, 2), rtol=1e-9, atol=1e-12 * np.abs(a).max()):
                raise ValueError(f"section {name} matrices must be symmetric")
        if np.any(np.linalg.eigvalsh(K)[:, 0] <= 0):
            raise ValueError("section stiffness matrices must be positive definite")
        self.section = np.concatenate([K[:, _IU[0], _IU[1]], M[:, _IU[0], _IU[1]]], 1)
        self.general = True
        return self._set_roll(roll)

    def set_end_offset(self, elems, start=None, end=None):
        """Rigid links, as global vectors from the first and last node of elements to the beam ends.

        For a member of several elements only its outer elements need offsets.  Forces and
        stations of an element, and positions of loads and masses on it, refer to the beam
        between the links.  The links themselves have no mass.
        """
        self._use_offsets()
        for v, at in ((start, 0), (end, 3)):
            if v is not None:
                self.end_offset[np.atleast_1d(elems), at:at + 3] = v
        return self

    def set_end_radius(self, elems, start=None, end=None):
        """Lengths at the two ends of elements that are rigid, measured along the member.

        Adds to set_end_offset, and stays aligned with the member when nodes move.
        """
        self._use_offsets()
        for v, at in ((start, 0), (end, 1)):
            if v is not None:
                if np.any(np.asarray(v) < 0):
                    raise ValueError("radii cannot be negative")
                self.end_radius[np.atleast_1d(elems), at] = v
        return self

    def set_node_radius(self, node, radius, elems=None):
        """Rigid sphere at a node: shortens every attached element, or only those listed.

        Where a brace or pontoon meets a wide column, list the brace and leave out the column.
        """
        at = np.arange(len(self.conn)) if elems is None else np.atleast_1d(np.asarray(elems, int))
        hit = self.conn[at] == node
        if not hit.any():
            raise ValueError(f"none of these elements is attached to node {node}")
        self.set_end_radius(at[hit[:, 0]], start=radius)
        return self.set_end_radius(at[hit[:, 1]], end=radius)

    def space_nodes(self, elems):
        """Move the inner nodes of a straight member so its elements share the flexible length equally.

        Useful after giving a member rigid ends that are longer than its first or last element.
        elems are the elements of the member in order, each starting where the last one ended.
        """
        elems = np.atleast_1d(np.asarray(elems, int))
        c = self.conn[elems]
        if np.any(c[1:, 0] != c[:-1, 1]):
            raise ValueError("the elements must follow one another")
        if self.end_offset is None:
            o, r = np.zeros(6), np.zeros(2)
        else:
            o = np.r_[self.end_offset[elems[0], :3], self.end_offset[elems[-1], 3:]]
            r = np.array([self.end_radius[elems[0], 0], self.end_radius[elems[-1], 1]])
        (a,), (b,) = _beam_ends(self.xyz, np.array([[c[0, 0], c[-1, 1]]]), o[None], r[None])
        s = np.arange(1, len(elems))[:, None] / len(elems)
        self.xyz[c[1:, 0]] = a + (b - a) * s
        return self

    def _use_offsets(self):
        if self.end_offset is None:
            self.end_offset, self.end_radius = np.zeros((len(self.conn), 6)), np.zeros((len(self.conn), 2))

    def beam_ends(self, elems=None):
        """End points of the flexible part of elements, between any rigid links."""
        elems = np.arange(len(self.conn)) if elems is None else np.atleast_1d(np.asarray(elems, int))
        return _beam_ends(self.xyz, self.conn[elems], *((None, None) if self.end_offset is None else
                                                        (self.end_offset[elems], self.end_radius[elems])))

    def set_section(self, section, elems=None, *, roll=None):
        """Assign a gradframe.sections.Section to elements (all by default).

        May be called repeatedly for different members, also after set_sections.
        """
        nE = len(self.conn)
        elems = np.arange(nE) if elems is None else np.atleast_1d(np.asarray(elems, int))
        if self.section is None:
            new = np.full((nE, 42), np.nan)
        elif self.general:
            new = self.section.copy()
        else:
            KM = [isotropic_section_matrices(*s) for s in self.section]
            new = np.array([np.r_[K[_IU], M[_IU]] for K, M in KM])
        new[elems] = section.values
        self.section, self.general = new, True
        if roll is not None:
            self.roll[elems] = roll
        return self

    def orient(self, direction, elems=None):
        """Point the local y axis (section width) of elements as near as possible to a direction."""
        elems = np.arange(len(self.conn)) if elems is None else np.atleast_1d(np.asarray(elems, int))
        ex = np.subtract(*self.beam_ends(elems)[::-1])
        ref = np.cross(ex / np.linalg.norm(ex, axis=1)[:, None], np.asarray(direction, float) / np.linalg.norm(direction))
        size = np.linalg.norm(ref, axis=1)
        if np.any(size < 1e-6):
            raise ValueError("the direction is parallel to an element")
        self.ref[elems] = ref / size[:, None]
        return self

    def _set_roll(self, roll):
        if roll is not None:
            self.roll = np.broadcast_to(np.asarray(roll, float), len(self.conn)).copy()
        return self

    def add_mass(self, node, mass, cg=(0, 0, 0), inertia=(0, 0, 0, 0, 0, 0), about="cg"):
        """Rigid mass on a node.  inertia holds tensor components xx, yy, zz, xy, xz, yz."""
        cg, inertia = np.asarray(cg, float), np.array(inertia, float)
        if inertia.size == 3:
            inertia = np.r_[inertia, 0, 0, 0]
        if about == "node":
            c = mass * (cg @ cg * np.eye(3) - np.outer(cg, cg))
            inertia -= c[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        elif about != "cg":
            raise ValueError("about must be 'cg' or 'node'")
        self._mass.append((int(node), np.r_[mass, cg, inertia]))
        return self

    def add_element_mass(self, elem, xi, mass, cg=(0, 0, 0), inertia=(0, 0, 0, 0, 0, 0)):
        """Rigid mass inside an element, at the fraction xi of its length.  No node is needed.

        Use it for transverse bulkheads, ring frames and equipment.  cg and inertia (about the
        cg: xx, yy, zz, xy, xz, yz) are in element axes, x along the element.

        Linear static results are exact.  Modes are slightly too stiff, because the element
        cannot kink at the mass: below 0.1 % for a mass of 3 % of the beam, but use a node
        and add_mass for items that are heavy compared with the element.
        """
        if not 0 <= xi <= 1:
            raise ValueError("need 0 <= xi <= 1")
        inertia = np.array(inertia, float)
        if inertia.size == 3:
            inertia = np.r_[inertia, 0, 0, 0]
        self._elem_mass.append((int(elem), np.r_[xi, mass, cg, inertia].astype(float)))
        return self

    def locate(self, elems, fraction):
        """(element, xi) at a fraction of the length of a member made of these elements in order.

        Rigid links are not counted, so call this after setting offsets.
        """
        elems = np.atleast_1d(elems)
        d = np.subtract(*self.beam_ends(elems)[::-1])
        s = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))]
        if not 0 <= fraction <= 1:
            raise ValueError("need 0 <= fraction <= 1")
        i = min(np.searchsorted(s, fraction * s[-1], side="right") - 1, len(elems) - 1)
        return int(elems[i]), float(np.clip((fraction * s[-1] - s[i]) / (s[i + 1] - s[i]), 0, 1))

    def add_node_matrix(self, node, K=None, M=None, offset=(0, 0, 0)):
        """6x6 support stiffness and/or added mass acting at node + offset.  K may be non-symmetric."""
        K = np.zeros((6, 6)) if K is None else np.asarray(K, float)
        M = np.zeros((6, 6)) if M is None else np.asarray(M, float)
        K, M = (np.diag(a) if a.ndim == 1 else a for a in (K, M))
        self._matrix.append((int(node), np.r_[np.asarray(offset, float), K.ravel(), M.ravel()]))
        return self

    def add_platform(self, node=0, *, mass=0.0, cg=(0, 0, 0), inertia=(0, 0, 0), K=None, M=None,
                     ref=(0, 0, 0), buoyancy=None):
        """Rigid floating platform attached to a node.  Points are in global coordinates.

        mass, cg, inertia   platform body, inertia about its own mass centre
        K, M                hydrostatic + mooring stiffness and hydrodynamic added mass
                            about ref, in surge, sway, heave, roll, pitch, yaw order
        buoyancy            net upward force of water and moorings, acting at ref.  By default
                            it balances the weight of the whole model when build() is called;
                            it is then a fixed input ('caseN.arm_force'), not a function of mass.

        K must follow the WAMIT convention: buoyancy included, weight left out.  The weight
        terms come from gravity, so use add_case(gravity=..., geometric=True).  If K already
        contains the weight terms, as in BModes decks, leave gravity out.
        """
        at = self.xyz[node]
        if mass:
            self.add_mass(node, mass, cg=np.asarray(cg, float) - at, inertia=inertia)
        ref = np.asarray(ref, float) - at
        self.add_node_matrix(node, K=K, M=M, offset=ref)
        self._platforms.append((int(node), ref, buoyancy))
        return self

    def clamped(self, *nodes):
        """Copy of this frame with the given nodes fully fixed.

        ElastoDyn needs tower modes with a clamped base, also for floating turbines.
        """
        f = copy.deepcopy(self)
        for n in nodes:
            f.fix(n)
        return f

    def add_case(self, gravity=(0, 0, 0), omega=None, origin=(0, 0, 0), geometric=False):
        """Static load case.  omega rotates the structure about origin (centrifugal loading)."""
        self.cases.append(LoadCase(self, gravity, omega, origin, geometric))
        return self.cases[-1]

    def build(self, stations=(0.0, 1.0)):
        if self.section is None:
            raise ValueError("section properties have not been set")
        if np.isnan(self.section).any():
            bad = np.flatnonzero(np.isnan(self.section).any(1)).tolist()
            raise ValueError(f"section properties have not been set for elements {bad}")
        if not self.cases:
            self.add_case()
        return Model(self.resolved(), stations)

    def resolved(self):
        """This frame with the buoyancy of its platforms written out as arm forces."""
        f = self
        if self._platforms and any(c.gravity.any() for c in self.cases):
            f = copy.deepcopy(self)  # build() may be called again after changes
            free = [p for p in self._platforms if p[2] is None]
            fixed = sum(p[2] for p in self._platforms if p[2] is not None)
            mass = Model(self, (0.0, 1.0)).mass if free else 0.0
            for c in f.cases:
                g = np.linalg.norm(c.gravity)
                if g == 0:
                    continue
                for node, ref, b in self._platforms:
                    b = (mass * g - fixed) / len(free) if b is None else b
                    c.add_arm_force(node, ref, -c.gravity / g * b)
            f._platforms = []
        return f


# names of results in the core
CORE_NAMES = {"disp": "u", "reactions": "reactions", "end_forces": "end_forces",
              "section_forces": "section_forces", "section_disp": "section_disp"}


class Model:
    """Analysable model.  Continuous inputs can be changed with set(); topology is frozen."""

    def __init__(self, f: Frame, stations):
        d = _core.ModelDef()
        d.n_nodes, d.conn = len(f.xyz), [tuple(map(int, c)) for c in f.conn]
        for k, v in f.opts.items():
            setattr(d, k, v)
        d.set_general_section(f.general)
        d.set_ref(np.asfortranarray(f.ref))
        d.set_fixed(f.fixed.ravel().astype(int).tolist())
        d.use_foundation, d.use_added_mass = f.foundation is not None, f.added_mass is not None
        d.linear_foundation = np.ndim(f.foundation) == 3
        d.use_offsets = f.end_offset is not None
        if d.use_offsets:
            f.beam_ends()  # checks the lengths
        d.elem_mass = [e for e, _ in f._elem_mass]
        d.mass_node, d.matrix_node = [n for n, _ in f._mass], [n for n, _ in f._matrix]
        d.stations = [float(s) for s in stations]
        cases = []
        for c in f.cases:
            lc = _core.LoadCaseDef()
            lc.geometric, lc.rotating = c.geometric, c.rotating
            lc.arm_node = [n for n, _ in c._arm]
            lc.dist_elem, lc.point_elem = [e for e, _, _ in c._dist], [e for e, _, _ in c._point]
            lc.set_frames([g for _, g, _ in c._dist], [g for _, g, _ in c._point])
            cases.append(lc)
        d.cases = cases
        self._m = _core.Model(d)
        self.n_nodes, self.n_elem, self.n_cases = len(f.xyz), len(f.conn), len(f.cases)
        self._geometric = [c.geometric for c in f.cases]
        self.stations = np.asarray(d.stations)
        self.fixed, self.conn, self.general = f.fixed.copy(), f.conn.copy(), f.general
        nN, nE = self.n_nodes, self.n_elem
        val = {"xyz": f.xyz, "roll": f.roll, "section": f.section,
               "point_mass": np.array([p for _, p in f._mass]).reshape(-1, 10),
               "element_mass": np.array([p for _, p in f._elem_mass]).reshape(-1, 11),
               "node_matrix": np.array([p for _, p in f._matrix]).reshape(-1, 75)}
        if d.use_offsets:
            val |= {"end_offset": f.end_offset, "end_radius": f.end_radius}
        if d.use_foundation:
            val["foundation"] = np.broadcast_to(np.asarray(f.foundation, float), (nE, 2, 6) if d.linear_foundation else (nE, 6))
        if d.use_added_mass:
            val["added_mass"] = np.broadcast_to(np.asarray(f.added_mass, float), (nE, 3))
        for i, c in enumerate(f.cases):
            s = f"case{i}."
            val |= {s + "gravity": c.gravity, s + "node_force": c.node_force, s + "node_disp": c.node_disp,
                    s + "strain0": c.strain0,
                    s + "dist_load": np.array([p for *_, p in c._dist]).reshape(-1, 8),
                    s + "point_load": np.array([p for *_, p in c._point]).reshape(-1, 7),
                    s + "arm_force": np.array([p for _, p in c._arm]).reshape(-1, 6)}
            if c.rotating:
                val |= {s + "omega": c.omega, s + "origin": c.origin}
        self._range = {n: self._m.range(n) for n in self._m.names()}
        self._shape = {n: np.shape(val[n]) for n in self._range}
        self._p, self._pi = np.zeros(self._m.n_params()), None  # values and imaginary parts
        for n, (at, size) in self._range.items():
            self._p[at:at + size] = np.ravel(val[n])
        self.dir1, self.axis, self._synced = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), None
        self._sync()

    # -- inputs --------------------------------------------------------------
    @property
    def inputs(self):
        """Names and shapes of every continuous input."""
        return {n: s for n, s in self._shape.items() if np.prod(s) > 0}

    def get(self, name):
        at, size = self._range[name]
        return self._values[at:at + size].reshape(self._shape[name]).copy()

    @property
    def _values(self):
        return self._p if self._pi is None else self._p + 1j * self._pi

    def _complex_input(self):
        """Inputs as complex numbers if one of them has an imaginary part, else None."""
        return None if self._pi is None else self._p + 1j * self._pi

    def set(self, name, value):
        """Change an input.  Tiny imaginary parts give derivatives with the complex step method: results of static(),
        modes() and buckling(), mass and cg are then complex, and jacobian() uses the real parts."""
        at, size = self._range[name]
        value = np.broadcast_to(np.asarray(value), self._shape[name]).ravel()
        old, old_imaginary = self._p[at:at + size].copy(), None if self._pi is None else self._pi.copy()
        self._p[at:at + size] = value.real
        if np.iscomplexobj(value) and np.any(value.imag) or self._pi is not None:
            self._pi = np.zeros_like(self._p) if self._pi is None else self._pi
            self._pi[at:at + size] = value.imag
            self._pi = self._pi if np.any(self._pi) else None
        if "end_radius" in self._shape and name in ("xyz", "end_offset", "end_radius"):
            try:
                _beam_ends(*(np.real(self.get(k)) if k else self.conn for k in ("xyz", None, "end_offset", "end_radius")))
            except ValueError:
                self._p[at:at + size], self._pi = old, old_imaginary
                raise
        self._sync()
        return self

    def _sync(self):
        now = np.concatenate((self._p, self.dir1, self.axis))
        if self._synced is None or not np.array_equal(now, self._synced):  # solutions stay valid if only imaginary parts change
            self._synced = now
            self._m.set_params(self._p)
            self._m.set_axes(self.dir1, self.axis)
        self._modal = self._buck = None

    def set_mode_axes(self, dir1=(1, 0, 0), axis=(0, 0, 1)):
        """Directions used to name and align modes: dir1 = fore-aft or flap, axis = span."""
        self.dir1, self.axis = np.asarray(dir1, float), np.asarray(axis, float)
        self._sync()
        return self

    # -- analyses ------------------------------------------------------------
    def static(self, case=0, tol=1e-11, max_iter=60, check=True):
        s = self._m.solve_static(case, tol, max_iter)
        if check and not s.converged:
            raise RuntimeError(f"load case {case} did not converge (relative residual {s.residual:.1e}); "
                               "the structure may be buckled or insufficiently supported")
        nS, flags = len(self.stations), (s.converged, s.stable, s.iterations)
        p = self._complex_input()
        if p is not None and s.converged:
            s = self._m.complex_static(case, p)
        return StaticResult(s.u.reshape(-1, 6), s.reactions.reshape(-1, 6), np.array(s.end_forces),
                            s.section_forces.reshape(self.n_elem, nS, 6), s.section_disp.reshape(self.n_elem, nS, 6),
                            *flags)

    def modes(self, n_modes=10, case=0, group_rtol=1e-6) -> Modes:
        self.static(case, check=self._geometric[case])  # otherwise the loads have no effect on the modes
        st = self._m.solve_modes(case, n_modes, group_rtol)
        self._modal = (case, st)
        q = Modes(self, case, st, self._m.modal_info())
        p = self._complex_input()
        if p is not None:
            c = self._m.complex_modes(p, False)
            big, lam = np.abs(q.eigenvalues).max(), np.array(c.lam)
            with np.errstate(divide="ignore"):  # as in jacobian(): no derivative of zero frequencies
                slope = np.where(np.abs(q.eigenvalues) < 1e-8 * big, 0.0, 1 / (8 * np.pi**2 * np.abs(q.freq)))
            q.eigenvalues, q.freq = lam, q.freq + 1j * slope * lam.imag
            q.shapes = np.array(c.phi).T.reshape(q.shapes.shape)
        return q

    def buckling(self, n_modes=1, case=0):
        """Load multipliers of a non-geometric load case at which it buckles."""
        self.static(case)
        st = self._m.solve_buckling(case, n_modes)
        self._buck = (case, st)
        k, p = st.n_requested, self._complex_input()
        c = st if p is None else self._m.complex_modes(p, True)
        return np.array(c.lam[:k]), np.array(c.phi[:, :k]).T.reshape(k, -1, 6)

    @property
    def mass(self):
        return self._mass_properties()[0].item()

    def _mass_properties(self):
        p = self._complex_input()
        return np.array(self._m.mass_properties() if p is None else self._m.complex_mass(p))

    @property
    def cg(self):
        v = self._mass_properties()
        return v[1:] / v[0]

    def matrices(self, case=0):
        """Stiffness and mass matrices at the solution of a load case, for example for dynamic analyses.

        They have all degrees of freedom, six for each node, also fixed ones.  The stiffness of the loads is included if the
        case is geometric.  Those of the elements, of shape (elements, 12, 12), are in global axes and leave out masses and
        springs at nodes.
        """
        self.static(case)
        p = self._complex_input()
        m = self._m.matrices(case) if p is None else self._m.complex_matrices(case, p)
        return Matrices(np.array(m.K), np.array(m.M), *(np.array(x).reshape(-1, 12, 12) for x in (m.element_K, m.element_M)))

    # -- derivatives ---------------------------------------------------------
    def reverse(self, weights, wrt=None):
        """Derivatives of the sum of weights times outputs, {input: array of its shape}.

        weights: {output: array of its shape}.  Outputs are those of jacobian() except 'shapes' and 'buckling', and the fields
        of matrices(): 'caseN.stiffness', 'caseN.mass_matrix', 'caseN.element_stiffness', 'caseN.element_mass_matrix'.
        The cost hardly depends on the number of inputs and outputs: use it if there are more inputs than quantities to
        differentiate.  With adjoint vectors y and responses x of a dynamic system, the weights of a matrix are the sum of
        y x^T over all frequencies.

        A list of such dictionaries gives arrays with a first axis for its items.  This takes much less time than a call for
        each of them, because the elements are evaluated only once.
        """
        wrt = list(self.inputs) if wrt is None else [wrt] if isinstance(wrt, str) else list(wrt)
        several = not isinstance(weights, dict)
        sets = {}  # load case: [(row, its weights by the names of the core)]
        for i, item in enumerate(weights if several else [weights]):
            for case, w in self._core_weights(item).items():
                sets.setdefault(case, []).append((i, w))
        cols = self._columns(wrt)
        g = np.zeros((len(weights) if several else 1, len(self._p)))
        for case, items in sets.items():
            g[[i for i, _ in items]] += self._m.reverse(case, [w for _, w in items], cols).T
        out = {w: g[:, slice(*np.cumsum(self._range[w]))].reshape((len(g),) + tuple(self._shape[w])) for w in wrt}
        return out if several else {k: x[0] for k, x in out.items()}

    def _core_weights(self, weights):
        """The weights of reverse() for each load case, with the names and shapes of the core."""
        parts = {}

        def add(case, name, w, shape):
            w = np.asarray(w, float).reshape(shape)
            p = parts.setdefault(case, {})
            p[name] = p[name] + w if name in p else w

        n = 6 * self.n_nodes
        shapes = {"u": (n, 1), "reactions": (n, 1), "end_forces": (-1, 12), "section_forces": (-1, 6), "section_disp": (-1, 6),
                  "stiffness": (n, n), "mass_matrix": (n, n), "element_stiffness": (-1, 144), "element_mass_matrix": (-1, 144)}
        for o, w in weights.items():
            if o == "mass":
                add(0, "mass", [np.sum(w), 0, 0, 0], (4, 1))
            elif o == "cg":
                v, w = self._m.mass_properties(), np.ravel(w)
                add(0, "mass", np.append(-w @ v[1:] / v[0], w) / v[0], (4, 1))
            elif o == "freq":
                if self._modal is None:
                    raise RuntimeError("call modes() before asking for modal derivatives")
                case, st = self._modal
                lam, k = st.lam, len(np.ravel(w))
                rigid = np.abs(lam[:k]) < 1e-8 * np.abs(lam).max()  # as in jacobian()
                f = np.where(rigid, 0.0, np.ravel(w) / (4 * np.pi * np.sqrt(np.where(rigid, 1.0, np.abs(lam[:k])))))
                add(case, "stiffness", (st.psi[:, :k] * f) @ st.phi[:, :k].T, (n, n))
                add(case, "mass_matrix", -(st.psi[:, :k] * f * lam[:k]) @ st.phi[:, :k].T, (n, n))
            else:
                c, _, name = o.partition(".")
                name = CORE_NAMES.get(name, name)
                if not c.startswith("case") or name not in shapes:
                    raise KeyError(f"unknown output {o!r}")
                add(int(c[4:]), name, w, shapes[name])
        return parts

    def jacobian(self, of, wrt=None):
        """Total derivatives as {(of, wrt): array of shape (of.size, wrt.size)}.

        of: 'caseN.disp', 'caseN.reactions', 'caseN.end_forces', 'caseN.section_forces',
        'caseN.section_disp', 'mass', 'cg', and after modes(): 'freq', 'shapes',
        after buckling(): 'buckling'.  wrt: input names (all by default).
        """
        wrt = list(self.inputs) if wrt is None else [wrt] if isinstance(wrt, str) else list(wrt)
        split = np.cumsum([self._range[w][1] for w in wrt])[:-1]
        cols = self._columns(wrt)
        of, todo = self._sort_outputs(of)
        raw = {(*k, name): J for k, outs in todo.items() for name, J in self._m.jacobian(outs, k[1], cols).items()}
        res = {}
        for o in of:
            for w, block in zip(wrt, np.split(self._output_jacobian(o, raw), split, axis=1)):
                res[o, w] = block
        return res

    def linearize(self, of, wrt=None):
        """The derivatives of jacobian() in factored form, for products with a few directions: see Linearization."""
        wrt = list(self.inputs) if wrt is None else [wrt] if isinstance(wrt, str) else list(wrt)
        return Linearization(self, of, wrt)

    def _columns(self, wrt):
        return np.concatenate([np.arange(*np.cumsum(self._range[w])) for w in wrt]).astype(int).tolist()

    def _sort_outputs(self, of):
        """Outputs as a list, and the results of the core that they need, {(kind, case): names}."""
        of = [of] if isinstance(of, str) else list(of)
        todo = {}
        for o in of:
            if o in ("mass", "cg"):
                todo.setdefault(("static", 0), set()).add("mass")
            elif o in ("freq", "shapes"):
                if self._modal is None:
                    raise RuntimeError("call modes() before asking for modal derivatives")
                todo.setdefault(("static", self._modal[0]), set()).add("lam" if o == "freq" else "phi")
            elif o == "buckling":
                if self._buck is None:
                    raise RuntimeError("call buckling() before asking for its derivatives")
                todo.setdefault(("buckling", self._buck[0]), set()).add("lam_buckling")
            else:
                c, _, name = o.partition(".")
                if not c.startswith("case") or name not in CORE_NAMES:
                    raise KeyError(f"unknown output {o!r}")
                todo.setdefault(("static", int(c[4:])), set()).add(CORE_NAMES[name])
        return of, {k: sorted(v) for k, v in todo.items()}

    def _output_jacobian(self, o, raw):
        """Derivatives of one output from those of the core."""
        if o in ("mass", "cg"):
            J = raw["static", 0, "mass"]
            if o == "mass":
                return J[:1]
            v = self._m.mass_properties()
            return (J[1:] - np.outer(v[1:] / v[0], J[0])) / v[0]
        if o == "freq":
            J = raw["static", self._modal[0], "lam"]
            lam = self._modal[1].lam[:len(J)]
            big = np.abs(self._modal[1].lam).max()
            rigid = np.abs(lam) < 1e-8 * big  # zero-frequency modes: sqrt is not differentiable
            w = np.where(rigid, np.inf, np.sqrt(np.abs(lam)))
            return J / (4 * np.pi * w[:, None])
        if o == "shapes":
            return raw["static", self._modal[0], "phi"]
        if o == "buckling":
            return raw["buckling", self._buck[0], "lam_buckling"]
        c, _, name = o.partition(".")
        return raw["static", int(c[4:]), CORE_NAMES[name]]

    def mode_coupling(self, wrt=None):
        """|phi_b' (dK - lam dM) phi_a| for modes sharing a repeated eigenvalue.

        Non-zero entries mark inputs that mix a repeated pair; individual mode
        shapes have no unique derivative with respect to those inputs.
        """
        wrt = list(self.inputs) if wrt is None else [wrt] if isinstance(wrt, str) else list(wrt)
        out = {}
        for w in wrt:
            at, size = self._range[w]
            out[w] = self._m.jacobian(["mode_coupling"], self._modal[0], list(range(at, at + size)))["mode_coupling"]
        return out


class Linearization:
    """Derivatives of a model at its solution, as products with directions.

    The derivatives of all elements and the factors of the linear equations are kept, so that a product only costs the
    solution of the equations for each direction.  This is much faster than Model.jacobian if there are fewer directions
    than parameters.  Changes of the model after linearize() have no effect, but do not solve for other modes before the
    last product.
    """

    def __init__(self, model, of, wrt):
        self.model = model
        self.of, todo = model._sort_outputs(of)
        cols = model._columns(wrt)
        self._at, at = {}, 0
        for w in wrt:
            size = model._range[w][1]
            self._at[w] = slice(at, at + size)
            at += size
        self._size = at
        self._parts = {k: model._m.linearize(outs, k[1], cols) for k, outs in todo.items()}

    def product(self, direction, k=1):
        """{of: array (of.size, k)} for k changes {input: array (input.size, k)} of some of the inputs."""
        seed = np.zeros((self._size, k), order="F")
        for w, v in direction.items():
            seed[self._at[w]] = v
        raw = {(*key, name): J for key, part in self._parts.items() for name, J in part.product(seed).items()}
        return {o: self.model._output_jacobian(o, raw) for o in self.of}


class Matrices:
    """Stiffness and mass matrices of all degrees of freedom, and of the elements in global axes."""

    def __init__(self, stiffness, mass_matrix, element_stiffness, element_mass_matrix):
        self.stiffness, self.mass_matrix = stiffness, mass_matrix
        self.element_stiffness, self.element_mass_matrix = element_stiffness, element_mass_matrix


class StaticResult:
    def __init__(self, disp, reactions, end_forces, section_forces, section_disp, converged, stable, iterations):
        self.disp, self.reactions, self.end_forces = np.array(disp), np.array(reactions), end_forces
        self.section_forces, self.section_disp = np.array(section_forces), np.array(section_disp)
        self.converged, self.stable, self.iterations = converged, stable, iterations
