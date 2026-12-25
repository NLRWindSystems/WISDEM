"""Cross-sections: rectangular and cylindrical shells with internal stiffening.

Parts that run along the member (walls, stringers, longitudinal bulkheads) carry load and
belong to the section.  Parts that run across it (ring frames, transverse bulkheads) add
mass but hardly any beam stiffness; they are smeared over their spacing or attached inside
an element with Frame.add_element_mass, so neither kind needs extra nodes.

Section axes are the element axes: y along the width, z along the depth, x along the
member.  The reference line passes through the middle of the box or cylinder.

thin_wall() solves any connected layout of flat plates:
  - extension and bending from the plate areas, including their own thickness;
  - torsion and shear from the warping of the wall midline.  For shear-flow problems on
    straight plates linear elements are exact at the nodes, so multi-cell torsion, shear
    stiffness and shear-centre offsets need no refinement.
Walls are assumed thin, sections keep their shape, and local plate buckling, shear lag and
warping restraint are not modelled.

Properties of element i depend only on the dimensions of element i, and all formulas accept
complex numbers, so derivatives come from the complex step and are exact to round-off.
"""
from __future__ import annotations

import numpy as np

_IU = np.triu_indices(6)
_H = 1e-30


def rectangle(width, depth, E, G, rho):
    """Solid rectangular section as keyword arguments for Frame.set_sections."""
    b, d = np.broadcast_arrays(np.asarray(width, float), np.asarray(depth, float))
    A, lo, hi = b * d, np.minimum(b, d), np.maximum(b, d)
    k = np.arange(1, 40, 2).reshape(-1, *[1] * A.ndim)
    J = hi * lo**3 / 3 * (1 - 192 * lo / (np.pi**5 * hi) * (np.tanh(k * np.pi * hi / (2 * lo)) / k**5).sum(0))
    return dict(A=A, Asy=5 * A / 6, Asz=5 * A / 6, J=J, Iy=b * d**3 / 12, Iz=d * b**3 / 12, E=E, G=G, rho=rho)


def thin_wall(y, z, conn, t, E, G, rho):
    """6x6 stiffness and mass per length of plates joining the points (y, z).

    y, z (n, points); conn (plates, 2); t, E, G, rho broadcast to (n, plates).
    """
    a, b = np.asarray(conn, int).T
    y1, y2, z1, z2 = y[:, a], y[:, b], z[:, a], z[:, b]
    t, E, G, rho = (np.broadcast_to(v, y1.shape) for v in (t, E, G, rho))
    n, nN = y.shape
    ln = np.sqrt((y2 - y1) ** 2 + (z2 - z1) ** 2)
    ty, tz = (y2 - y1) / ln, (z2 - z1) / ln

    # integrals over each plate of 1, y, z, yy, zz, yz; the last three also with own thickness
    s0, sy, sz = ln * t, ln * t * (y1 + y2) / 2, ln * t * (z1 + z2) / 2
    syy = ln * t * (y1 * y1 + y1 * y2 + y2 * y2) / 3
    szz = ln * t * (z1 * z1 + z1 * z2 + z2 * z2) / 3
    syz = ln * t * (2 * y1 * z1 + 2 * y2 * z2 + y1 * z2 + y2 * z1) / 6
    own = ln * t**3 / 12
    tyy, tzz, tyz = syy + own * tz * tz, szz + own * ty * ty, syz - own * ty * tz

    def axial(w, yy, zz, yz):  # strain = e + z ky - y kz
        S, Sy, Sz, Yy, Zz, Yz = ((w * v).sum(1) for v in (s0, sy, sz, yy, zz, yz))
        return np.array([[S, Sz, -Sy], [Sz, Zz, -Yz], [-Sy, -Yz, Yy]]).transpose(2, 0, 1)

    dtype = np.result_type(y, z, t, E, G, rho, float)
    # shear flow q = G t (w' + r k) for unit Vy, Vz and T.  Bending moments that vary along
    # the member need dn/dx = E t (e' + z ky' - y kz') from the wall.
    grad = np.zeros((n, 3, 3), dtype)
    grad[:, 1, 1], grad[:, 2, 0] = 1, -1  # My' = Vz, Mz' = -Vy
    rate = np.linalg.solve(axial(E, syy, szz, syz), grad)
    n1 = (E * t)[..., None] * (rate[:, None, 0] + z1[..., None] * rate[:, None, 1] - y1[..., None] * rate[:, None, 2])
    n2 = (E * t)[..., None] * (rate[:, None, 0] + z2[..., None] * rate[:, None, 1] - y2[..., None] * rate[:, None, 2])
    r = y1 * tz - z1 * ty
    Gt = G * t
    k = Gt / ln
    A, f = np.zeros((n, nN + 1, nN + 1), dtype), np.zeros((n, nN + 1, 3), dtype)
    rows = np.arange(n)[:, None]
    for i, j, v in ((a, a, k), (b, b, k), (a, b, -k), (b, a, -k), (a, nN, -Gt * r), (nN, a, -Gt * r),
                    (b, nN, Gt * r), (nN, b, Gt * r), (nN, nN, Gt * r * r * ln + G * t**3 * ln / 3)):
        np.add.at(A, (rows, np.broadcast_to(i, a.shape), np.broadcast_to(j, a.shape)), v)
    np.add.at(f, (rows, a), ln[..., None] * (n1 / 3 + n2 / 6))
    np.add.at(f, (rows, b), ln[..., None] * (n1 / 6 + n2 / 3))
    f[:, nN, 2] += 1
    w = np.zeros_like(f)
    w[:, 1:] = np.linalg.solve(A[:, 1:, 1:], f[:, 1:])  # one point fixed: warping is relative
    twist = w[:, nN]
    q = k[..., None] * (w[:, b] - w[:, a]) + (Gt * r)[..., None] * twist[:, None]  # mean flow
    mean, half = (n1 + n2) / 2, (n2 - n1) / 2
    C = (np.einsum("ep,epi,epj->eij", ln / Gt, q, q) + np.einsum("ep,epi,epj->eij", ln**3 / Gt / 12, mean, mean)
         + np.einsum("ep,epi,epj->eij", ln**3 / Gt / 180, half, half)
         + np.einsum("e,ei,ej->eij", (G * t**3 * ln / 3).sum(1), twist, twist))

    K, M = np.zeros((n, 6, 6), dtype), np.zeros((n, 6, 6), dtype)
    i, j = np.array([0, 4, 5]), np.array([1, 2, 3])
    K[:, i[:, None], i] = axial(E, tyy, tzz, tyz)
    K[:, j[:, None], j] = np.linalg.inv(C)
    M[:, i[:, None], i] = axial(rho, tyy, tzz, tyz)
    M[:, 1, 1] = M[:, 2, 2] = M[:, 0, 0]
    M[:, 1, 3] = M[:, 3, 1] = -M[:, 0, 4]
    M[:, 2, 3] = M[:, 3, 2] = -M[:, 0, 5]
    M[:, 3, 3] = M[:, 4, 4] + M[:, 5, 5]
    return K, M


class _Plates:
    """Collects points and plates whose coordinates are arrays over the elements."""

    def __init__(self):
        self.y, self.z, self.conn, self.t = [], [], [], []

    def point(self, y, z):
        self.y.append(y)
        self.z.append(z)
        return len(self.y) - 1

    def plate(self, a, b, t):
        self.conn.append((a, b))
        self.t.append(t)

    def stringer(self, at, inward, wall, p):
        """Flat bar or T on the inside of a wall.  inward: unit vector."""
        h, tw = p["stringer_h"], p["stringer_tw"]
        flange = "stringer_bf" in p
        top = wall / 2 + h + (p["stringer_tf"] / 2 if flange else 0)
        y, z = self.y[at] + inward[0] * top, self.z[at] + inward[1] * top
        tip = self.point(y, z)
        self.plate(at, tip, tw * h / top)  # keeps the true area although drawn from the midline
        if flange:
            for s in (-0.5, 0.5):
                e = self.point(y - inward[1] * s * p["stringer_bf"], z + inward[0] * s * p["stringer_bf"])
                self.plate(tip, e, p["stringer_tf"])

    def solve(self, p):
        n = len(p["E"])
        y, z = (np.stack([np.broadcast_to(v, n) for v in c], 1) for c in (self.y, self.z))
        t = np.stack([np.broadcast_to(v, n) for v in self.t], 1)
        return thin_wall(y, z, self.conn, t, *(p[k][:, None] for k in ("E", "G", "rho")))


class Lump:
    """Mass properties of one transverse part, with derivatives.

    values: mass, cg (3), inertia (xx, yy, zz, xy, xz, yz).  Use as
    frame.add_element_mass(elem, xi, **lump.args).
    """

    def __init__(self, values, d):
        self.values, self.d = values, d

    @property
    def mass(self):
        return self.values[0]

    @property
    def args(self):
        return dict(mass=self.values[0], cg=self.values[1:4], inertia=self.values[4:])

    def chain(self, J, i):
        """d(output)/d(dimension) from J = d(output)/d(element_mass), for the i-th element mass."""
        return {k: J[:, 11 * i + 1:11 * i + 11] @ v for k, v in self.d.items()}


class Section:
    """Section properties of n elements as functions of their dimensions.  See box, cylinder."""

    def __init__(self, shape, params, options):
        params = {k: np.asarray(v, complex if np.iscomplexobj(v) else float) for k, v in params.items() if v is not None}
        n = max(v.size for v in params.values())
        self.params = {k: np.broadcast_to(v.ravel() if v.ndim else v, n).copy() for k, v in params.items()}
        bad = [k for k, v in self.params.items() if np.any(~(v.real > 0))]
        if bad:
            raise ValueError(f"these dimensions must be positive: {bad}")
        self.shape, self.options, self.n = shape, options, n
        if np.any(np.real(shape.clear(self.params)) <= 0):
            raise ValueError("walls or stiffeners do not fit inside the section")
        self.values = self._pack(self.params)

    def _pack(self, p):
        K, M = self.shape.solve(p, **self.options)
        if "ring_spacing" in p:
            m, _, _, _, xx, yy, zz, *_ = (self._ring(p) / p["ring_spacing"][:, None]).T
            M = M + np.eye(6) * np.stack([m, m, m, xx, yy, zz], 1)[:, None]
        return np.concatenate([K[:, _IU[0], _IU[1]], M[:, _IU[0], _IU[1]]], 1)

    def update(self, **params):
        """The same layout with some dimensions changed."""
        unknown = set(params) - set(self.params)
        if unknown:
            raise ValueError(f"not dimensions of this section: {sorted(unknown)}")
        return Section(self.shape, {**self.params, **params}, self.options)

    def _matrices(self, at):
        S = np.zeros((self.n, 6, 6), self.values.dtype)
        S[:, _IU[0], _IU[1]] = self.values[:, at:at + 21]
        return S + np.triu(S, 1).transpose(0, 2, 1)

    @property
    def K(self):
        return self._matrices(0)

    @property
    def M(self):
        return self._matrices(21)

    # -- derivatives -----------------------------------------------------------
    def _complex_step(self, fun, params):
        out = {}
        for k in params:
            p = {j: v.astype(complex) if j == k else v for j, v in params.items()}
            p[k] = p[k] + 1j * _H
            out[k] = np.imag(fun(p)) / _H
        return out

    def jacobian(self):
        """{dimension: d(values)/d(dimension), shape (n, 42)}, element by element."""
        return self._complex_step(self._pack, {k: v.real for k, v in self.params.items()})

    def chain(self, J, elems=None):
        """d(output)/d(dimension) from J = d(output)/d(section) of a model.

        elems: the elements this section was assigned to.  Returns {dimension: (outputs, n)}.
        """
        J = J.reshape(len(J), -1, 42)
        J = J if elems is None else J[:, np.atleast_1d(elems)]
        return {k: np.einsum("oei,ei->oe", J, np.broadcast_to(d, J.shape[1:])) for k, d in self.jacobian().items()}

    # -- transverse parts --------------------------------------------------------
    def _lamina(self, p, inset, thickness):
        """Mass properties of a plate filling the section inside `inset` from the inner wall."""
        A, Iy, Iz = self.shape.lamina(p, inset)
        m, o = p["rho"] * thickness, np.zeros_like(A)
        return np.stack([m * A, o, o, o, m * (Iy + Iz), m * Iy, m * Iz, o, o, o], 1)

    def _ring(self, p):
        h, o = p["ring_h"], np.zeros_like(p["ring_h"])
        ring = self._lamina(p, o, p["ring_tw"]) - self._lamina(p, h, p["ring_tw"])
        if "ring_bf" in p:
            ring = ring + self._lamina(p, h, p["ring_bf"]) - self._lamina(p, h + p["ring_tf"], p["ring_bf"])
        return ring

    def _lump(self, fun, params, i):
        return Lump(fun(params)[i], {k: v[i] for k, v in self._complex_step(fun, params).items()})

    def bulkhead(self, thickness, i=0):
        """Transverse bulkhead closing the section of element i.  Its derivatives include 'thickness'."""
        p = {**self.params, "thickness": np.full(self.n, float(thickness))}
        return self._lump(lambda q: self._lamina(q, 0 * q["thickness"], q["thickness"]), p, i)

    def ring(self, i=0):
        """One ring frame, for placing rings individually (leave ring_spacing out)."""
        if "ring_h" not in self.params:
            raise ValueError("this section has no ring dimensions")
        return self._lump(self._ring, self.params, i)


class _Box:
    @staticmethod
    def clear(p):
        inset = p.get("ring_h", 0) + p.get("ring_tf", 0)
        inset = np.maximum(inset, p.get("stringer_h", 0) + p.get("stringer_tf", 0))
        return np.minimum(p["width"] - 2 * p["t_side"], p["depth"] - 2 * p["t"]) - 2 * inset

    @staticmethod
    def lamina(p, inset):
        b, d = p["width"] - 2 * p["t_side"] - 2 * inset, p["depth"] - 2 * p["t"] - 2 * inset
        return b * d, b * d**3 / 12, d * b**3 / 12

    @staticmethod
    def solve(p, stringers, webs):
        g, b, d = _Plates(), p["width"] - p["t_side"], p["depth"] - p["t"]
        grid = {}

        def corner(i, j):  # crossing of web lines i (across the width) and j (up the depth)
            if (i, j) not in grid:
                grid[i, j] = g.point(b * (i / (webs[0] + 1) - 0.5), d * (j / (webs[1] + 1) - 0.5))
            return grid[i, j]

        def wall(p1, p2, count, t, inward):
            last = p1
            for k in range(1, count + 1):
                s = k / (count + 1)
                q = g.point(g.y[p1] * (1 - s) + g.y[p2] * s, g.z[p1] * (1 - s) + g.z[p2] * s)
                g.plate(last, q, t)
                g.stringer(q, inward, t, p)
                last = q
            g.plate(last, p2, t)

        nw, nd = webs[0] + 1, webs[1] + 1
        for i in range(nw):
            wall(corner(i, 0), corner(i + 1, 0), stringers[0], p["t"], (0, 1))
            wall(corner(i, nd), corner(i + 1, nd), stringers[0], p["t"], (0, -1))
        for j in range(nd):
            wall(corner(0, j), corner(0, j + 1), stringers[1], p["t_side"], (1, 0))
            wall(corner(nw, j), corner(nw, j + 1), stringers[1], p["t_side"], (-1, 0))
        for i in range(1, nw):  # the web runs between the wall faces, so keep its true area
            for j in range(nd):
                g.plate(corner(i, j), corner(i, j + 1), p["t_web"] * (p["depth"] - 2 * p["t"]) / d)
        for j in range(1, nd):
            for i in range(nw):
                g.plate(corner(i, j), corner(i + 1, j), p["t_web"] * (p["width"] - 2 * p["t_side"]) / b)
        return g.solve(p)


class _Cylinder:
    @staticmethod
    def clear(p):
        inset = np.maximum(p.get("ring_h", 0) + p.get("ring_tf", 0), p.get("stringer_h", 0) + p.get("stringer_tf", 0))
        return p["D"] - 2 * p["t"] - 2 * inset

    @staticmethod
    def lamina(p, inset):
        r = p["D"] / 2 - p["t"] - inset
        return np.pi * r**2, np.pi * r**4 / 4, np.pi * r**4 / 4

    @staticmethod
    def solve(p, stringers):
        g = _Plates()
        m = 120 if not stringers else stringers * max(1, -(-120 // stringers))
        R = (p["D"] - p["t"]) / 2 * (np.pi / m) / np.sin(np.pi / m)  # polygon with the true perimeter
        ang = 2 * np.pi * np.arange(m) / m
        ids = [g.point(R * np.cos(a), R * np.sin(a)) for a in ang]
        for k in range(m):
            g.plate(ids[k], ids[(k + 1) % m], p["t"])
        for k in range(0, m, m // stringers) if stringers else ():
            g.stringer(ids[k], (-np.cos(ang[k]), -np.sin(ang[k])), p["t"], p)
        return g.solve(p)


def _stiffeners(kw, stringers):
    """Check that dimensions are given for exactly the parts that exist."""
    def pair(prefix, wanted):
        have = {k for k in kw if k.startswith(prefix) and k != "ring_spacing" and kw[k] is not None}
        need = {prefix + "h", prefix + "tw"}
        if wanted and not need <= have or have and not need <= have or (prefix + "bf" in have) != (prefix + "tf" in have):
            raise ValueError(f"{prefix}h and {prefix}tw are both needed, and {prefix}bf only together with {prefix}tf")
        if have and not wanted:
            raise ValueError(f"{prefix}* dimensions given, but there are none of these parts")
    pair("stringer_", stringers)
    pair("ring_", kw["ring_h"] is not None or kw["ring_spacing"] is not None)
    return kw


def box(width, depth, t, E, G, rho, *, t_side=None, stringers=(0, 0), webs=(0, 0), t_web=None,
        stringer_h=None, stringer_tw=None, stringer_bf=None, stringer_tf=None,
        ring_h=None, ring_tw=None, ring_bf=None, ring_tf=None, ring_spacing=None):
    """Rectangular tube with outside dimensions width (local y) and depth (local z).

    t            thickness of the two walls parallel to the width; t_side of the other two
    webs         number of longitudinal bulkheads (parallel to the depth, parallel to the
                 width), evenly spaced, of thickness t_web
    stringers    stiffeners per bay between webs, on each wall parallel to (width, depth)
    stringer_*   height, web thickness and, for T sections, flange width and thickness
    ring_*       the same for ring frames.  With ring_spacing their mass is smeared along the
                 member; without it use Section.ring() to place them one by one.

    Dimensions are numbers or arrays with one value per element.
    """
    webs, stringers = tuple(webs), tuple(stringers)
    if (sum(webs) > 0) != (t_web is not None):
        raise ValueError("give webs and t_web together")
    kw = _stiffeners(dict(stringer_h=stringer_h, stringer_tw=stringer_tw, stringer_bf=stringer_bf, stringer_tf=stringer_tf,
                          ring_h=ring_h, ring_tw=ring_tw, ring_bf=ring_bf, ring_tf=ring_tf, ring_spacing=ring_spacing),
                     sum(stringers) > 0)
    return Section(_Box, dict(width=width, depth=depth, t=t, t_side=t if t_side is None else t_side, t_web=t_web,
                              E=E, G=G, rho=rho, **kw), dict(stringers=stringers, webs=webs))


def cylinder(D, t, E, G, rho, *, stringers=0, stringer_h=None, stringer_tw=None, stringer_bf=None, stringer_tf=None,
             ring_h=None, ring_tw=None, ring_bf=None, ring_tf=None, ring_spacing=None):
    """Circular tube of outside diameter D with evenly spaced stringers and ring frames, as in box."""
    kw = _stiffeners(dict(stringer_h=stringer_h, stringer_tw=stringer_tw, stringer_bf=stringer_bf, stringer_tf=stringer_tf,
                          ring_h=ring_h, ring_tw=ring_tw, ring_bf=ring_bf, ring_tf=ring_tf, ring_spacing=ring_spacing),
                     stringers > 0)
    return Section(_Cylinder, dict(D=D, t=t, E=E, G=G, rho=rho, **kw), dict(stringers=int(stringers)))
