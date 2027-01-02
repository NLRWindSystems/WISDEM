"""Loads in the blades and at the hub of a turning rotor, with rigid or flexible blades, for fatigue.

The blades of a rotor with three of them are described by the mean of all blades and by parts that follow the cosine and the sine of the azimuth
(multi-blade coordinates).  The equations then have constant coefficients.  A load in a blade is y = y0 + yc cos(azimuth) + ys sin(azimuth), so that what
is slow in the fixed frame turns up at the speed of the rotor in the blade.

Each blade bends in a few fixed shapes.  Forces are those of the air, of the masses and of gravity, and moments in the blade come from the sum of
the forces beyond a section, not from the curvature of the shapes, which needs fewer of them.  Twisting is neglected, and the air follows without delay.

Vectors that turn with the rotor have the components: along the shaft (downwind), outward, and in the direction of motion of the blade.  Vectors in a blade
have: x downwind, y toward the trailing edge, z to the tip.  x and y turn with the pitch angle.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from . import statistics, tape, wind
from .aero import DEG, RPM, cross_matrix
from .control import Controller
from .tape import Var, einsum, value

GRID = 60  # masses along the blade


def _overlap(grid, edges):
    """Matrix from values at the positions of the grid, linear in between, to their means over the cells between the edges."""
    x = np.concatenate([a + (b - a) * (np.arange(20) + 0.5) / 20 for a, b in zip(edges[:-1], edges[1:])])
    P = np.array([np.interp(x, grid, e) for e in np.eye(len(grid))]).T
    return P.reshape(len(edges) - 1, 20, -1).mean(axis=1)


class Shapes:
    """Shapes in which a blade bends: vibration modes of the clamped blade that does not turn.

    r (n,), width: middle of the cells of the blade and their length (m)
    u, slope (shape, n, 2): displacement in x and y and its derivative along the blade
    stiffness (shape, shape, n, 3): for a bending stiffness xx, yy, xy of 1 in each cell
    tension (shape, shape, n): for an outward force of 1 at each cell
    frequencies: Hz
    """

    def __init__(self, Rhub, Rtip, mass, EI, count):
        n = len(mass)
        edges = np.linspace(Rhub, Rtip, n + 1)
        self.width = h = edges[1] - edges[0]
        self.r, self.edges = 0.5 * (edges[1:] + edges[:-1]), edges
        k = np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]]) / h**3
        mid, turn = np.array([0.5, h / 8, 0.5, -h / 8]), np.array([-1.5 / h, -0.25, 1.5 / h, -0.25])
        N = 4 * (n + 1)  # displacement and slope of x, then of y, at each edge
        at = [4 * np.arange(n)[:, None] + np.array(x) for x in ([0, 1, 4, 5], [2, 3, 6, 7])]
        K, M = np.zeros((N, N)), np.zeros((N, N))
        for e in range(n):
            for a in range(2):
                M[np.ix_(at[a][e], at[a][e])] += mass[e] * np.outer(mid, mid)
                for b in range(2):
                    K[np.ix_(at[a][e], at[b][e])] += EI[e, a if a == b else 2] * k
        w, v = eigh(M[4:, 4:], K[4:, 4:])
        w, v = w[::-1][:count], v[:, ::-1][:, :count]
        self.frequencies = 1 / np.sqrt(w) / (2 * np.pi)
        v = np.vstack((np.zeros((4, count)), v / np.sqrt(w)))  # modal mass 1
        parts = [v[at[a]] for a in range(2)]  # (cell, 4, shape)
        self._parts = parts
        self.u = np.stack([np.einsum("eik,i->ke", x, mid) for x in parts], axis=2)
        self.slope = np.stack([np.einsum("eik,i->ke", x, turn) for x in parts], axis=2)
        x, y = parts
        S = lambda p, q: np.einsum("eik,ij,ejl->kle", p, k, q)
        self.stiffness = np.stack((S(x, x), S(y, y), S(x, y) + S(y, x)), axis=3)
        s = np.einsum("kea,lea->kle", self.slope, self.slope) * h
        self.tension = np.cumsum(s, axis=2) - 0.5 * s

    def at(self, r):
        """Displacement (shape, len(r), 2) at other positions."""
        r, h = np.clip(np.asarray(r, float), self.edges[0], self.edges[-1]), self.width
        e = np.minimum(((r - self.edges[0]) / h).astype(int), len(self.r) - 1)
        t = (r - self.edges[e]) / h
        H = np.array([1 - 3 * t**2 + 2 * t**3, h * (t - 2 * t**2 + t**3), 3 * t**2 - 2 * t**3, h * (t**3 - t**2)])
        return np.stack([np.einsum("ir,rik->kr", H, x[e]) for x in self._parts], axis=2)


# Averages over the azimuth of the products of 1, cos, sin with each other, and with their first and second derivatives
_MEAN = np.diag([1.0, 0.5, 0.5])
_FIRST = np.array([[0, 0, 0], [0, 0, 0.5], [0, -0.5, 0]])
_SECOND = np.diag([0.0, -0.5, -0.5])
_ROW = np.array([1.0, 2.0, 2.0])  # weights for the three parts of a load of the blades
_T3 = np.zeros((3, 3, 3))  # of the products of three of them
for _i in range(3):
    _T3[0, _i, _i] = _T3[_i, 0, _i] = _T3[_i, _i, 0] = _MEAN[_i, _i]
AXIS = np.array([1.0, 0.0, 0.0])
_TURN = cross_matrix(AXIS)  # AXIS x v
_LEVI = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _LEVI[_i, _j, _k], _LEVI[_i, _k, _j] = 1.0, -1.0


@dataclass
class Linear:
    """Loads of the rotor as a linear function of motions, with rows for loads and columns for motions.

    load = load by the wind + (order[0] + s order[1] + s^2 order[2]) motion, with s = i times the angular frequency.

    Rows: loads at the hub (6; x downwind, y to the left, z up) without the masses, which belong to the tower model; loads on the shapes, for the three
    parts of each (3 m); then results: loads at the hub with all masses in the axes of the shaft, which turn with the nacelle (6); moments about x and y and
    force along z at the sections of the blade, for the three parts of each; displacement of the tip in x and y of the blade without pitch, in the same way.
    Columns: displacement and rotation of the hub (6), change of the speed of the rotor (rad/s), pitch (rad), shapes for the three parts of each (3 m).
    """

    order: list
    stiffness: Var  # of the shapes, in the rotating frame: resisting force (3 m, 3 m) by displacement, and by velocity
    damping: np.ndarray
    gains: Var  # complex (5, row, station): load for a wind of 1 m/s at each station as a sum over j = -2 ... 2 of exp(i j azimuth)
    lines: Var  # complex (row, n): mean load, and amplitudes at multiples of the blade passing frequency


class BladeModel:
    """Rotor with three blades, with their masses and stiffness.

    Parameters
    ----------
    rotor : aero.RotorModel
    sections : array_like
        positions for loads in the blade, as a fraction of its length from the root
    n_shapes : int
        0: the blades are rigid
    axes : str
        x and y of the loads in the blade: "blade" turn with the pitch angle, "section" also with the twist of the structure
    """

    names = ("chord", "twist", "mass", "flap_stiffness", "edge_stiffness", "structural_twist")

    def __init__(self, rotor, sections=(0.0,), n_shapes=4, axes="blade"):
        t = rotor.turbine
        b, s = t.rotor.blade, t.rotor.blade.structure
        if t.rotor.n_blades != 3:
            raise ValueError("loads in the blades need a rotor with three blades")
        if s is None:
            raise ValueError("loads in the blades need the masses and stiffness of the blades: option blade")
        if axes not in ("blade", "section"):
            raise ValueError("axes must be blade or section")
        self.rotor, self.structure, self.m, self.sections = rotor, s, n_shapes, np.asarray(sections, float)
        edges = np.linspace(0, 1, GRID + 1)
        self.length = L = b.Rtip - b.Rhub
        self._cells = _overlap(s.grid, edges)
        self.design = dict(chord=b.chord, twist=b.twist, mass=s.mass, flap_stiffness=s.flap_stiffness, edge_stiffness=s.edge_stiffness, structural_twist=s.twist)
        self.design = {k: np.array(v, float) for k, v in self.design.items()}
        x = {k: Var(v) for k, v in self.design.items()}
        self.shapes = g = Shapes(b.Rhub, b.Rtip, self._masses(x).value, self._bending(x).value, max(n_shapes, 1))
        self.rows = 6 + 3 * n_shapes  # loads that move the turbine
        self.frequencies = g.frequencies[:n_shapes]
        self._damping = np.diag(2 * s.damping * 2 * np.pi * self.frequencies)
        # positions, in the axes of the blade
        r = np.concatenate(([b.Rhub], b.r, [b.Rtip]))
        curve, sweep = np.concatenate(([0.0], b.precurve, [b.precurve_tip])), np.concatenate(([0.0], b.presweep, [b.presweep_tip]))
        bend = lambda z: np.stack((np.interp(z, r, curve), np.interp(z, r, sweep), z), axis=1)
        self.points, self.stations = bend(g.r), bend(b.r)
        ends = np.concatenate(([b.Rhub], 0.5 * (b.r[1:] + b.r[:-1]), [b.Rtip]))
        angle = np.interp(self.sections, s.grid, s.twist) * DEG * (self.sections > 0) if axes == "section" else 0 * self.sections
        self._section_rows(b.Rhub + self.sections * L, bend, ((g.edges[:-1], g.edges[1:]), (ends[:-1], ends[1:])), angle)
        self._directions(t.rotor)
        x = {k: Var(v) for k, v in self.design.items()}
        given = rotor.rotor.inertia
        self.hub_inertia = given - float(value(self._own_inertia(x))) if given else 0.0  # about the shaft

    def _directions(self, r):
        """Fixed directions as seen from the blades, e = e0 + e1 cos(azimuth) + e2 sin(azimuth): (part, direction, component)."""
        a = np.zeros((3, 3, 3))
        a[0, 0, 0] = 1  # the shaft, downwind
        a[1, 2, 1], a[2, 2, 2] = 1, -1  # up
        a[2, 1, 1], a[1, 1, 2] = -1, -1  # left: a blade that points up moves to the right
        c, s = np.cos(r.tilt * DEG), np.sin(r.tilt * DEG)
        self.shaft = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])  # axes of the shaft in those of the turbine
        self.by_shaft, self.by_turbine = a, np.einsum("ij,kix->kjx", self.shaft, a)
        # axes of the blade without pitch
        c, s = np.cos(r.precone * DEG), np.sin(r.precone * DEG)
        x, y, z, o = np.array([c, s, 0]), np.array([0, 0, -1.0]), np.array([-s, c, 0]), np.zeros(3)
        self.blade_axes = np.array([x, y, z])
        self._pitched = np.array([[x, y, o], [-y, x, o], [o, o, z]])  # axes of the blade: parts with the cosine and sine of the pitch, and without

    def _section_rows(self, r0, bend, cells, angle):
        """Loads at the sections from forces at the points and stations beyond, in the axes of the blade."""
        p0, z = bend(r0), np.array([0, 0, 1.0])
        self.section_axes = axes = np.zeros((len(r0), 3, 3))
        c, s = np.cos(angle), np.sin(angle)
        axes[:, 0, 0], axes[:, 0, 1], axes[:, 1, 0], axes[:, 1, 1], axes[:, 2, 2] = c, -s, s, c, 1.0
        self._rows, self._share, self._shift = [], [], []
        still = self.shapes.at(r0)[: self.m]
        for (low, high), points in zip(cells, (self.points, self.stations)):
            share = np.clip((high - r0[:, None]) / (high - low), 0, 1)  # part of a cell beyond the section, and its middle
            arm = points - p0[:, None] + 0.5 * np.where(share > 0, np.maximum(low, r0[:, None]) - low, 0)[..., None] * z
            rows = np.zeros((len(r0), 3, len(points), 3))
            for i in range(2):
                rows[:, i] = np.cross(axes[:, None, i], arm) * share[..., None]
            rows[:, 2] = z * share[..., None]
            self._rows.append(rows.reshape(-1, len(points), 3))
            self._share.append(share)
            d = np.zeros((self.m, len(r0), len(points), 3))  # displacement relative to the section
            d[..., :2] = self.shapes.at(points[:, 2])[: self.m, None] - still[:, :, None]
            self._shift.append(d)

    # ---- structure ----
    def _masses(self, x):
        """Mass (kg) of the cells."""
        return einsum("ps,s->p", self._cells * self.length / GRID, x["mass"])

    def _bending(self, x):
        """Bending stiffness of the cells in the axes of the blade: xx, yy, xy."""
        a = einsum("ps,s->p", self._cells * 2 * DEG, x["structural_twist"])
        f, e = (einsum("ps,s->p", self._cells, x[k]) for k in ("flap_stiffness", "edge_stiffness"))
        g = self._cells @ self.structure.cross_stiffness
        c, s = tape.cos(a), tape.sin(a)
        d = einsum("p,p->p", f - e, c) * 0.5 + s * g
        o = einsum("p,p->p", e - f, s) * 0.5 + c * g
        return tape.stack(((f + e) * 0.5 + d, (f + e) * 0.5 - d, o), 1)

    def _own_inertia(self, x):
        """Of the three blades about the shaft."""
        r = self.rotor.rotor
        return einsum("p,p->", self._masses(x), 3 * (self.points[:, 2] * np.cos(r.precone * DEG)) ** 2)

    # ---- loads ----
    def linear(self, op, x, pitch, n_lines=3, derivatives=False):
        """`Linear` for an operating point, with the design x and the pitch angle (rad) as `Var`."""
        R, m, W3 = self.rotor, self.m, np.array([1.0, 0, 0])
        speed = op.Omega * RPM
        mass = self._masses(x)
        turn = einsum("k,kbx->bx", tape.concatenate((tape.stack((tape.cos(pitch), tape.sin(pitch)), 0), Var(np.ones(1))), 0), self._pitched)
        to_rotor = lambda v: einsum("ipb,bx->ipx", v, turn)
        points = einsum("pb,bx->px", self.points, turn)
        stations = Var(np.stack((R.X, R.Z, -R.sweep), axis=1))  # as in CCBlade, where a curved blade does not turn with the pitch
        shapes = []
        for y in (self.points, self.stations):
            u = np.zeros((m, len(y), 3))
            u[..., :2] = self.shapes.at(y[:, 2])[:m]
            shapes.append(to_rotor(u))

        flat = lambda v: tape.reshape(v, (v.shape[0] * 3,) + v.shape[2:])
        parts = lambda v, weight: flat(einsum("ipx,cd->icdpx", v, np.diag(weight)))

        def hub(directions, p, factor=1.0):
            """Displacement of points by motions of the hub, and also the rows of loads at the hub from forces at points: (6, part, point, component)."""
            e = np.moveaxis(directions, 0, 1) * factor
            return tape.concatenate((Var(np.repeat(e[:, :, None], p.shape[0], axis=2)), einsum("iky,xyz,pz->ikpx", e, _LEVI, p)), 0)

        def rows(p, u, section):
            all_ = [hub(self.by_turbine, p, 3.0), parts(u, _ROW), hub(self.by_shaft, p, 3.0), parts(to_rotor(section), _ROW)]
            return tape.concatenate([y for y in all_ if y.shape[0]], 0)

        row_m, row_a = rows(points, shapes[0], self._rows[0]), rows(stations, shapes[1], self._rows[1])
        n = row_m.shape[0]
        own = np.ones(n)
        own[:6] = 0.0  # rows with the masses
        spin = lambda v: einsum("ikpx,yx->ikpy", v, _TURN)
        only = lambda v, part=W3: einsum("px,ik->ikpx", v, part[None])
        hub_m, hub_a = hub(self.by_turbine, points), hub(self.by_turbine, stations)
        flex_m, flex_a = (parts(u, np.ones(3)) for u in shapes)

        # masses: forces against the acceleration.  A constant displacement or rotation of the hub does not change the loads, except by the weight
        work = lambda u, H, by=-own: einsum("r,rkpx,jlpx,kl,p->rj", by, row_m, u, H, mass)
        first = lambda u, *by: (work(spin(u), _MEAN, *by) + work(u, _FIRST, *by)) * (2 * speed)
        forward = only(einsum("px,yx->py", points, _TURN))
        Q = [[None] * 4 for _ in range(3)]
        Q[1][0], Q[2][0] = first(hub_m), work(hub_m, _MEAN)
        Q[0][1], Q[1][1] = work(spin(forward), _MEAN) * (2 * speed), work(forward, _MEAN)
        if m:
            every = -np.ones(n)  # the tower model does not have the bending of the blades
            Q[0][3] = (work(spin(spin(flex_m)), _MEAN, every) + work(spin(flex_m), _FIRST, every) * 2.0 + work(flex_m, _SECOND, every)) * speed**2
            Q[1][3], Q[2][3] = first(flex_m, every), work(flex_m, _MEAN, every)
        g = np.array([0, 0, -R.site.gravity])
        turned = np.concatenate((np.zeros((3, 3, 3)), np.einsum("ij,kix->jkx", cross_matrix(g), self.by_turbine)))  # g x rotation
        Q[0][0] = einsum("r,rkpx,ikx,p,k->ri", own, row_m, turned, mass, np.diag(_MEAN))

        # air
        az = 2 * np.pi * np.arange(R.n_azimuth) / R.n_azimuth
        F, J, by_pitch, shadowed = self._air(op, x, pitch, az, derivatives)
        W, dW = np.stack((np.ones(len(az)), np.cos(az), np.sin(az))), np.stack((np.zeros(len(az)), -np.sin(az), np.cos(az)))
        normal, tangent = np.stack((np.cos(R.cone), np.sin(R.cone), 0 * R.cone), axis=1), np.broadcast_to([0, 0, 1.0], (len(R.cone), 3))
        velocity = np.stack((normal, -tangent))  # of the air, to Vx and Vy
        row_f = einsum("rkqx,fqx->rkqf", row_a, np.stack((normal, tangent)) * R.weights[:, None])
        J0, J1 = (einsum("la,ka,aqfv->klqfv", Y / len(az), W, J) for Y in (W, dW))
        air = lambda u, H: einsum("rkqf,klqfv,jlqx,vqx->rj", row_f, H, u, velocity)
        blow = np.zeros((6, 3, len(normal), 3))  # another direction of the wind: V x rotation
        blow[3:] = np.einsum("ij,kix->jkx", cross_matrix([op.U, 0, 0]), self.by_turbine)[:, :, None]
        Q[0][0] = Q[0][0] + air(blow, J0)
        Q[1][0] = Q[1][0] - air(hub_a, J0)
        Q[0][1] = Q[0][1] - air(only(einsum("px,yx->py", stations, _TURN)), J0)
        Q[0][2] = einsum("rkqf,ka,aqf,i->ri", row_f, W / len(az), by_pitch, np.ones(1))
        if m:
            Q[0][3] = Q[0][3] - (air(spin(flex_a), J0) + air(flex_a, J1)) * speed
            Q[1][3] = Q[1][3] - air(flex_a, J0)

        # forces at rest: centrifugal force, weight, and that of the air
        out = einsum("px,x->px", points, np.array([0, speed**2, speed**2]))
        fall = np.einsum("i,kix->kx", g, self.by_turbine)
        rest_m = tape.concatenate((tape.reshape(out + fall[0], (1,) + out.shape), Var(np.repeat(fall[1:, None], len(self.points), axis=1))), 0)
        rest_m = einsum("kpx,p->kpx", rest_m, mass)
        rest_a = einsum("a,aqf,fqx,k->kqx", np.ones(len(az)) / len(az), F, np.stack((normal, tangent)) * R.weights[:, None], W3)
        if m:
            Q[0][3] = Q[0][3] + self._levers(to_rotor, turn, shapes, (rest_m, rest_a))

        order = [tape.concatenate([Var(np.zeros((n, k))) if y is None else y for k, y in zip((6, 1, 1, 3 * m), q) if k], 1) for q in Q]
        # turbulence: only the component along x of the turbine
        along = np.einsum("kx,vqx->kvq", self.by_turbine[:, 0], velocity)
        shifts = lambda j: np.exp(-1j * np.outer(j, az)) / len(az)
        gains = einsum("rkqf,ka,aqfv,lvq,la,ja->jrq", row_f, W, J, along, W, shifts(np.arange(-2, 3))) * (1 / 3)
        repeat = np.arange(n_lines)
        lines = einsum("rkqf,ka,aqf,na->rn", row_f, W, shadowed, shifts(3 * repeat) * np.where(repeat == 0, 1.0, 2.0)[:, None])
        lines = lines + einsum("r,rkpx,kpx,k,n->rn", own, row_m, rest_m, np.diag(_MEAN), np.eye(n_lines)[0])

        # mass of the hub
        M, a = R.rotor.hub_mass, slice(self.rows, self.rows + 3)
        add0, add2, add = np.zeros(order[0].shape), np.zeros(order[0].shape), np.zeros(lines.shape)
        add0[a, 3:6], add2[a, :3], add[a, 0] = M * self.shaft @ cross_matrix(g), -M * self.shaft, M * self.shaft @ g
        # what the blades do not have of the inertia of the rotor belongs to the hub: torque by changes of the speed, and gyroscopic moment
        axis, b, inertia, add1 = self.shaft[0], slice(self.rows + 3, self.rows + 6), self.hub_inertia, np.zeros(order[0].shape)
        add1[self.rows + 3, 6], add2[self.rows + 3, 3:6] = -inertia, -inertia * axis
        add1[b, 3:6] = inertia * speed * self.shaft @ cross_matrix(axis)
        order, lines = [order[0] + add0, order[1] + add1, order[2] + add2], lines + add

        # tip
        u = np.zeros((m, 1, 3))
        u[:, 0, :2] = self.shapes.at([self.shapes.edges[-1]])[:m, 0]
        tip = np.zeros((6, order[0].shape[1]))
        if m:
            t = einsum("jpx,ix,cd,p->icjd", to_rotor(u), self.blade_axes[:2], np.eye(3), np.ones(1))
            tip = tape.concatenate((Var(np.zeros((6, 8))), tape.reshape(t, (6, 3 * m))), 1)
        order = [tape.concatenate((order[0], tip if m else Var(tip)), 0)] + [tape.concatenate((y, Var(np.zeros((6, y.shape[1])))), 0) for y in order[1:]]
        gains = tape.concatenate((gains, Var(np.zeros((5, 6, gains.shape[2])))), 1)
        lines = tape.concatenate((lines, Var(np.zeros((6, n_lines)))), 0)

        # stiffness and damping of the shapes
        K, C = Var(np.zeros((0, 0))), np.zeros((0, 0))
        if m:
            K = einsum("klps,ps->kl", self.shapes.stiffness[:m, :m], self._bending(x))
            K = K + einsum("klp,p,p->kl", self.shapes.tension[:m, :m], mass, self.points[:, 2] * np.cos(R.rotor.precone * DEG) ** 2 * speed**2)
            both = lambda a, b: np.einsum("kl,cd->kcld", a, b).reshape(3 * m, 3 * m)
            K = tape.reshape(einsum("kl,cd->kcld", K, np.eye(3)), (3 * m, 3 * m)) + both(self._damping, _ROW[:, None] * _FIRST * speed)
            C = both(self._damping, np.eye(3))
        return Linear(order, K, C, gains, lines)

    def _levers(self, to_rotor, turn, shapes, rest):
        """Moments of the forces at rest, because the shapes move the points where they act: (row, 3 m)."""
        m, total = self.m, []
        for directions in (self.by_turbine, None, self.by_shaft):
            if directions is None:
                total.append(Var(np.zeros((3 * m, 3 * m))))
                continue
            y = Var(np.zeros((3, m, 3)))
            for u, f in zip(shapes, rest):  # e . (u x f)
                y = y + einsum("cix,xyz,jpy,dpz,ced->ije", 3 * directions, _LEVI, u, f, _T3)
            total += [Var(np.zeros((3, 3 * m))), tape.reshape(y, (3, 3 * m))]
        axes = einsum("sib,bx->six", self.section_axes * np.array([1.0, 1.0, 0.0])[:, None], turn)
        n = len(self.sections)
        y = Var(np.zeros((n, 3, 3, m, 3)))
        for d, share, f in zip(self._shift, self._share, rest):
            u = tape.reshape(to_rotor(d.reshape(m, -1, 3)), d.shape)
            y = y + einsum("six,xyz,jspy,sp,dpz,ced->sicje", axes, _LEVI, u, share, f, _T3 * _ROW[:, None, None])
        return tape.concatenate(total + [tape.reshape(y, (9 * n, 3 * m))], 0)

    def _air(self, op, x, pitch, az, derivatives):
        """Forces Np, Tp (N/m) at the stations as `Var`: (azimuth, station, force), changes with Vx and Vy (.., velocity) and pitch, and forces with the tower."""
        R, n = self.rotor, len(az)
        names = ("Np", "Tp", "dNp_dVx", "dNp_dVy", "dTp_dVx", "dTp_dVy", "dNp_dpitch", "dTp_dpitch")
        unit = np.array([1.0] * 6 + [1 / DEG] * 2)
        R.model.chord, R.model.theta = x["chord"].value, x["twist"].value
        back, values = [], 0.0
        jacobians = [0.0, 0.0, 0.0]
        for g, U, Omega, angle in op.states:
            s = R.model.sensitivities(np.full(n, U), Omega, float(pitch.value) / DEG + angle - op.pitch, az / DEG, derivatives=derivatives)
            values = values + g * np.stack([s[k] for k in names], axis=2)
            if derivatives:
                for i, wrt in enumerate(("chord", "theta", "pitch")):
                    jacobians[i] = jacobians[i] + g * np.stack([s.d[k, wrt] for k in names], axis=2)
        if derivatives:
            for var, D, factor in zip((x["chord"], x["twist"], pitch), jacobians, (1.0, 1.0, 1 / DEG)):
                D = D * factor
                D = D * unit.reshape((1, 1, 8) + (1,) * (D.ndim - 3))
                back.append((var, lambda g, D=D: np.tensordot(g, D, axes=([1, 2, 3], [0, 1, 2]))))
        y = Var(values * unit, back)
        F, J = y[:, :, :2], tape.reshape(y[:, :, 2:6], y.shape[:2] + (2, 2))
        p, normal, tangent = R._vectors(az)
        shadow = R._shadow(p, op.U)[..., None] * np.stack((normal[..., 0], -tangent[..., 0]), axis=2)
        return F, J, y[:, :, 6:], F + einsum("aqfv,aqv->aqf", J, shadow)


class Bending:
    """What flexible blades add to the loads at the hub, for `response.RotorDynamics`: at frequencies w (rad/s), the loads at the hub (w, 6, 8) by the motions of
    `Linear` that are not of the blades, and those by loads on the shapes (w, 6, 3 m)."""

    def __init__(self, linear, rows):
        self.Q, self.K, self.C, self.k = [value(q) for q in linear.order], value(linear.stiffness), linear.damping, rows

    def __call__(self, w):
        s, k = 1j * w[:, None, None], self.k
        Q = self.Q[0] + s * self.Q[1] + s * s * self.Q[2]
        Z = self.K + s * self.C - Q[:, 6:k, 8:]
        bend = np.swapaxes(np.linalg.solve(np.swapaxes(Z, 1, 2), np.swapaxes(Q[:, :6, 8:], 1, 2)), 1, 2)
        return bend @ Q[:, 6:k, :8], bend


class Coupled:
    """Motions of rotor, blades and tower together, and the loads they cause, for one load case.

    Parameters
    ----------
    model : BladeModel
    response : response.Response
        of the tower with the same rotor
    hub_loads : aero.HubLoads
    sigma : float
        standard deviation of the wind
    combine : list of (order, matrix)
        results as sums of the rows of `Linear` after the first `model.rows`: complex matrix (result, row) as `Var`, and the number of times the speed of the rotor
        that is added to the frequency.  See `fixed_loads` and `turning_loads`
    x, pitch : design and pitch angle (rad) as `Var`
    factor : on the spectrum of the wind at the first frequencies of the response, see `fixed.Fixed._split_case`
    """

    def __init__(self, model, response, hub_loads, sigma, combine, x, pitch, multiples=3, derivatives=False, factor=None):
        turbine, op = model.rotor.turbine, hub_loads.operation
        r, m, k = turbine.rotor, model.m, model.rows
        self.model, self.op, self.torque_share = model, op, hub_loads.torque_share
        lin = self.linear = model.linear(op, x, pitch, derivatives=derivatives)
        f, speed = response.f, op.Omega * RPM
        n = int(np.argmax(np.diff(f) <= 0)) + 1 if np.any(np.diff(f) <= 0) else len(f)  # the frequencies after those are of periodic loads
        turns = 3 * op.Omega / 60
        n_lines = lin.lines.shape[1]
        f = np.concatenate((f[:n], turns * np.arange(1, n_lines))) if turns > 0 else f[:n]
        self.f, self.weight = f[:n], response.weight[:n]
        s = 2j * np.pi * f
        receptance, free = response.receptance(2 * np.pi * f)
        self._free = (receptance, free, response.S[:n, response.nh:, response.nh:])

        # motions: top of the tower (6), change of the rotor speed, shapes
        hub = response.tower.hub
        axis = hub_loads.axis
        pick = [i for i in range(8 + 3 * m) if i != 7]
        N = len(pick)
        to_hub = np.eye(N)
        to_hub[:6, :6] = hub.T
        q = np.concatenate((np.zeros(3), axis))
        free_speed = speed > 0
        J = einsum(",->", model._own_inertia(x), np.ones(())) + model.hub_inertia
        steady = lin.lines[:6, 0]
        steady = tape.real(steady)
        pitching, torque = self._control(turbine, op, pitch, einsum("i,i->", steady, q), s)
        change = tape.stack([y[:, pick] for y in lin.order], 0)  # (order, row, motion)
        by_pitch = lin.order[0][:, 7]
        S = np.stack((np.ones(len(s)), s, s**2))
        rows = einsum("pw,prj,ji->wri", S, change, to_hub) + einsum("r,wi->wri", by_pitch, pitching)

        # the balance of all forces: A motion = B load
        F = rows[:, :k]
        gyro = np.zeros((N, N))
        gyro[3:6, 3:6] = cross_matrix(axis)
        extra = einsum(",ij,w->wij", J, gyro * speed, s)  # gyroscopic moment, and torque by a change of the speed
        wheel = np.zeros((N, N))
        wheel[3:6, 6] = -axis
        extra = extra + einsum(",ij,w->wij", J, wheel, s)
        turn = np.zeros((3, N, N))  # the mean force turns with the nacelle
        for a in range(3):
            turn[a][:3, 3:6] = -cross_matrix(np.eye(3)[a])
        extra = extra + einsum("a,aij,w->wij", steady[:3], turn, np.ones(len(s)))
        gather = np.zeros((N, k))  # from loads to balances, apart from the receptance
        gather[:6, :6] = hub
        if free_speed:
            gather[6, :6] = q
        gather[7:, 6:] = np.eye(3 * m)
        soft = np.zeros((len(s), N, N), complex) + np.eye(N)
        soft[:, :6, :6] = receptance
        P = np.zeros((len(s), N, k), complex) + gather
        P[:, :6] = receptance @ gather[:6]
        A = (einsum("wij,wjl->wil", soft, extra) + einsum("wij,wjl->wil", P, F)) * -1.0
        own = np.zeros((len(s), N, N), complex)
        own[:, np.arange(6), np.arange(6)] = 1.0
        own[:, 6, 6] = s * r.generator_inertia if free_speed else 1.0
        A = A + own + einsum("w,ij->wij", torque, np.outer(np.eye(N)[6], np.eye(N)[6]))
        if free_speed:  # the inertia of the rotor in the balance of torque, also for rotations of the nacelle
            by_speed, by_turn = np.zeros((N, N)), np.zeros((N, N))
            by_speed[6, 6], by_turn[6, 3:6] = 1.0, axis
            A = A + einsum(",ij,w->wij", J, by_speed, s) + einsum(",ij,w->wij", J, by_turn, s**2)
        if m:
            place = np.zeros((N, 3 * m))
            place[7:] = np.eye(3 * m)
            A = A + einsum("ij,jl,kl,w->wik", place, lin.stiffness, place, np.ones(len(s))) + np.einsum("ij,jl,kl,w->wik", place, lin.damping, place, s)
        inverse = tape.matrix_inverse(A)
        self.motion = einsum("wij,wjl->wil", inverse, P)  # motions for loads
        self.motion_free = einsum("wij,wjl->wil", inverse[:, :, :6], free) if free.shape[2] else None

        # results
        C = tape.concatenate([c for _, c in combine], 0)
        self.shift = np.concatenate([np.full(c.shape[0], o) for o, c in combine]) * speed / (2 * np.pi)
        beyond = rows[:, k:]
        self.by_motion = einsum("or,wri->woi", C, beyond)
        h = einsum("woi,wil->wol", self.by_motion, self.motion)
        self.h = h[:n]
        self.h_free = einsum("woi,wil->wol", self.by_motion, self.motion_free)[:n] if free.shape[2] else None
        gains = einsum("or,jrq->joq", C, lin.gains[:, k:])
        self.spectrum = self._turbulence(lin.gains[:, :k], gains, sigma, multiples) if sigma > 0 else Var(np.zeros((n, C.shape[0])))
        if factor is not None:
            self.spectrum = einsum("wo,w->wo", self.spectrum, factor[:n])
        if self.h_free is not None:
            S_free = self._free[2]
            v = einsum("wab,wob->wao", S_free, tape.conj(self.h_free))
            self.spectrum = self.spectrum + tape.real(einsum("woa,wao->wo", self.h_free, v))

        # loads that repeat, and the mean
        own_lines = einsum("or,rn->on", C, lin.lines[k:])
        y0 = own_lines[:, 0]
        if m:
            pull = lin.stiffness - lin.order[0][6:k, 8:]
            bent = einsum("ij,j->i", tape.matrix_inverse(pull), lin.lines[6:k, 0])
            self.bent = tape.real(bent)
            y0 = y0 + einsum("oi,i->o", einsum("or,ri->oi", C, lin.order[0][k:, 8:]), bent)
        lines = [tape.reshape(y0, y0.shape + (1,))]
        if turns > 0:
            z = einsum("wol,lw->ow", h[n:], lin.lines[:k, 1:])
            lines.append(own_lines[:, 1:] + z)
            self.motion_lines = einsum("wil,lw->iw", self.motion[n:], lin.lines[:k, 1:])
        self.lines = tape.concatenate(lines, 1) if len(lines) > 1 else lines[0]
        self.turns = turns

    def _control(self, turbine, op, pitch, torque, s):
        """Pitch per motion (w, motion), and torque of the generator per change of the speed (w)."""
        n, w = 7 + 3 * self.model.m, s.imag
        at_speed, at_turn = np.eye(n)[6], np.eye(n)[4]
        if not op.Omega > 0:
            return Var(np.zeros((len(w), n), complex)), Var(np.zeros(len(w), complex))
        make = lambda p, q: Controller(turbine.control, turbine.rotor, op.Omega * RPM, p, q, op.full_load, self.torque_share)
        c = make(float(pitch.value), float(torque.value))
        by_speed, _, by_turn = c(w)
        d = 1e-7  # the gains are linear between given angles
        a, b = (make(float(pitch.value) + e, float(torque.value))(w)[0] for e in (-d, d))
        slope = (b - a) / (2 * d)
        g = Var(by_speed, ((pitch, lambda x: np.tensordot(x, slope, axes=([1], [0]))),))
        fixed = make(float(pitch.value), 0.0)(w)[1]  # the part that does not depend on the torque
        unit = make(float(pitch.value), 1.0)(w)[1] - fixed
        a, b = (make(float(pitch.value) + e, 0.0)(w)[1] for e in (-d, d))
        by_pitch = (b - a) / (2 * d)
        fixed = Var(fixed, ((pitch, lambda x: np.tensordot(x, by_pitch, axes=([1], [0]))),))
        return einsum("w,i->wi", g, at_speed) + np.outer(by_turn, at_turn), einsum(",w->w", torque, unit) + fixed

    def _turbulence(self, loads, results, sigma, multiples):
        """Spectra (w, result) of the results by the turbulent wind."""
        R, op = self.model.rotor, self.op
        total = 0.0
        height, r = R.rotor.hub_height, np.hypot(R.Z, R.sweep)
        fc, C, bases = wind.ring_coherence(self.f, r, 3, op.Omega / 60, op.U, sigma, height, multiples)
        h, hc = self.h, tape.conj(self.h)
        for c, basis in zip(C, bases):  # shifts of the frequency; c: (part of the gains, f, r, r)
            left = lambda g: einsum("jar,jfrs->jfas", g, c)
            conj = tape.conj
            LL = einsum("jfas,jbs->fab", x := left(loads), conj(loads))
            LR = einsum("jfas,jos->fao", x, conj(results))
            RR = einsum("jfos,jos->fo", left(results), conj(results))
            wide = lambda y, rule: einsum(rule, basis, y)
            LL, LR, RR = wide(LL, "wf,fab->wab"), wide(LR, "wf,fao->wao"), wide(RR, "wf,fo->wo")
            a = einsum("woa,wao->wo", h, einsum("wab,wob->wao", LL, hc) + LR * 2.0)
            total = tape.real(a + RR) + total
        return total

    def moments(self):
        """Spectral moments (4, result) of the random part, and of the part that repeats, and the mean (result)."""
        orders = np.array(statistics.ORDERS)
        f = np.abs(self.f[:, None] + self.shift)  # (w, result)
        random = einsum("wo,kwo->ko", self.spectrum, self.weight[:, None] * f ** orders[:, None, None])
        at = np.abs(self.turns * np.arange(self.lines.shape[1]) + self.shift[:, None])  # (result, n)
        weight = 0.5 * at ** orders[:, None, None]
        # mean values of loads that turn: a cos + b sin is given as (a - i b) / 2 and (a + i b) / 2, which are two halves of one line
        weight[:, :, 0] *= np.where(self.shift == 0, 0.0, 2.0)
        power = tape.real(einsum("on,on->on", self.lines, tape.conj(self.lines)))
        return random, einsum("on,kon->ko", power, weight), tape.real(self.lines[:, 0])


def _rows(model):
    """Number of loads: at the hub, in the blade and for the tip; and all."""
    n = 9 * len(model.sections)
    return 6, n, 12 + n


def _turning(mean, cos, sin):
    return [(0, mean * (1 + 0j)), (1, cos * 0.5 + sin * -0.5j), (-1, cos * 0.5 + sin * 0.5j)]


def _combine(matrix, first, count, step, model):
    """Rows of `Linear` from first with a step, times the matrix (result, count)."""
    pick = np.zeros((count, _rows(model)[2]))
    pick[np.arange(count), first + step * np.arange(count)] = 1.0
    return einsum("oc,cr->or", matrix, pick)


def fixed_loads(model, matrix):
    """`combine` of `Coupled` for sums of the loads at the hub in the axes of the shaft that do not turn: (result, 6)."""
    return [(0, _combine(matrix, 0, 6, 1, model) * (1 + 0j))]


def turning_loads(model, steady, cos, sin):
    """The same for loads that turn with the shaft: steady + cos cos(azimuth) + sin sin(azimuth), each a sum (result, 6) of the loads at the hub."""
    return _turning(*(_combine(x, 0, 6, 1, model) for x in (steady, cos, sin)))


def blade_loads(model, matrix):
    """The same for sums of the loads in the blade: (result, 3 * number of sections), with x, y moments and z force of each section in turn."""
    return _turning(*(_combine(matrix, 6 + i, 3 * len(model.sections), 3, model) for i in range(3)))


def tip_motion(model, matrix=np.eye(2)):
    """The same for the displacement of the tip (m) in x and y of the blade without pitch: (result, 2)."""
    return _turning(*(_combine(matrix, 6 + _rows(model)[1] + i, 2, 3, model) for i in range(3)))
