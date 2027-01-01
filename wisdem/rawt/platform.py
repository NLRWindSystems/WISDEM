"""Rigid floating platform: mass, hydrostatics and strip theory of its members.

All moments are about the origin, at the still water line.  The functions of a member work with complex numbers, and its derivatives come from the
complex step method, which is exact to rounding.
"""

import warnings

import numpy as np

from .aero import cross_matrix

GAUSS = np.polynomial.legendre.leggauss(5)
HALF, WEIGHT = 0.5 * (GAUSS[0] + 1), 0.5 * GAUSS[1]
STEP = 1e-30
PAIRS = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]])  # order of the components of symmetric tensors


def section(size, round_):
    """Area and second moments along both transverse directions of a filled section: size (..., 1 or 2)."""
    if round_:
        D = size[..., 0]
        return np.pi / 4 * D**2, np.pi / 64 * D**4, np.pi / 64 * D**4
    a, b = size[..., 0], size[..., 1]
    return a * b, a**3 * b / 12, a * b**3 / 12


def rigid_mass(J):
    """Mass matrix (6, 6) about the origin from the moments (4, 4) of the mass: second, first and zeroth."""
    P, S, m = J[:3, :3], J[:3, 3], J[3, 3]
    c = cross_matrix(S)
    return np.block([[m * np.eye(3), -c], [c, np.trace(P) * np.eye(3) - P]])


def point_mass(J):
    """The 10 values of a mass at a point in gradframe, without the shift to a node: mass, center, inertia about the center."""
    m, cg = J[3, 3], J[:3, 3] / J[3, 3]
    P = J[:3, :3] - m * np.outer(cg, cg)
    inertia = np.trace(P) * np.eye(3) - P
    return np.concatenate(([m], cg, inertia[PAIRS[:, 0], PAIRS[:, 1]]))


def cross_matrix_of(r):
    """Cross product matrices of many vectors: (..., 3, 3)."""
    out = np.zeros(r.shape + (3,), r.dtype)
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -r[..., 2], r[..., 1], -r[..., 0]
    return out - np.swapaxes(out, -1, -2)


def tensor(a):
    return a[..., :, None] * a[..., None, :]


class Strips:
    """Parts of the members in the water, each with one position.  Arrays have a row for each strip.

    r : position
    sides, ends : (n, 3, 3) mass that turns the acceleration of the undisturbed water into force: across the member, and on its ends
    added : (n, 3, 3) added mass
    face : (n, 3) area on which the pressure of the wave acts, as a vector in the direction of the force
    radius : (n,) for the diffraction
    axes : (n, 3, 3) directions of drag: both transverse ones, and the axis
    drag : (n, 3) density * drag coefficient * area / 2 for each of these directions
    """

    fields = dict(r=(3,), sides=(3, 3), ends=(3, 3), added=(3, 3), face=(3,), radius=(), axes=(3, 3), drag=(3,))

    def __init__(self, **values):
        self.__dict__.update(values)

    def __len__(self):
        return len(self.r)

    @classmethod
    def join(cls, parts):
        return cls(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in cls.fields})

    def pack(self):
        """All values in one array (strip, value)."""
        return np.concatenate([getattr(self, k).reshape(len(self), int(np.prod(shape))) for k, shape in self.fields.items()], axis=1)

    @classmethod
    def unpack(cls, x):
        """The fields from an array (..., strip, value)."""
        out, at = {}, 0
        for k, shape in cls.fields.items():
            size = int(np.prod(shape))
            out[k] = x[..., at:at + size].reshape(x.shape[:-1] + shape)
            at += size
        return out


class PlatformMember:
    """One member as a rigid body in the water.

    The design vector has the two ends (6), outer sizes (n or 2 n), wall thicknesses (n), and for each ballast its height as a fraction of the length
    of the member, and its density.
    """

    def __init__(self, member, site, spacing=2.5, check=True):
        self.member, self.site = member, site
        self.only_drag = False  # the other loads of the water come from the panel method
        self.covered = [False, False]  # ends that lie on or in another member have no added mass and drag of their own
        m = member
        self.s, self.n = np.asarray(m.s, float), len(m.s)
        self.width = 1 if m.circular else 2
        self.ballast = [(a, b - a, d) for a, b, d in m.ballast]
        if check and any(d is None for *_, d in self.ballast):
            raise ValueError("member {}: the density of its ballast is needed".format(m.name))
        self.ballast = [b for b in self.ballast if b[2] is not None]
        self.x = np.concatenate((m.ends.ravel(), m.outer.ravel(), m.t, np.ravel([(h, d) for _, h, d in self.ballast])))
        n = self.n
        sizes = np.cumsum([0, 6, n * self.width, n, 2 * len(self.ballast)])
        self.parts = dict(zip(("ends", "outer", "t", "ballast"), (slice(a, b) for a, b in zip(sizes[:-1], sizes[1:]))))
        # a direction across the member, which follows its axis: in the vertical plane, or along x for upright members
        q = (m.ends[1] - m.ends[0]) / m.length
        flat = np.hypot(q[0], q[1])
        side = np.array([q[2] * q[0] / flat, q[2] * q[1] / flat, -flat]) if flat > 1e-9 else np.array([1.0, 0, 0])
        g = np.radians(m.gamma)
        self.side = np.cos(g) * side + np.sin(g) * np.cross(q, side)
        self.intervals = [i for i in range(n - 1) if self.s[i + 1] > self.s[i]]
        z = m.ends[0, 2] + self.s * (m.ends[1, 2] - m.ends[0, 2])
        for i in range(n):
            if z[i] == 0 and 0 < i < n - 1:
                z[i] = -1e-9
        self.z = z
        self.wet = z < 0
        self.crossing = next((i for i in self.intervals if self.wet[i] != self.wet[i + 1]), None)
        if self.crossing is None and abs(q[2]) < 0.1 and np.min(np.abs(z)) < 0.5 * m.outer.max():
            warnings.warn("the water surface cuts member {} lengthwise; its axis decides if it counts as submerged".format(m.name))
        self.counts = {}
        for i in self.intervals:
            if self.wet[i] or self.wet[i + 1]:
                part = 1.0 if self.wet[i] and self.wet[i + 1] else -min(z[i], z[i + 1]) / abs(z[i + 1] - z[i])
                self.counts[i] = max(1, int(np.ceil(part * (self.s[i + 1] - self.s[i]) * m.length / spacing)))

    def contains(self, point, part=1.01):
        """If a point is in this member or on its surface.  `part` scales the cross section."""
        m = self.member
        start, q, p1, p2, L, outer, *_ = self._read(self.x)
        d = point - start
        s = d @ q / L
        if not -1e-6 < s < 1 + 1e-6:
            return False
        half = np.array([np.interp(s, self.s, y) for y in outer.T]) / 2 * part
        a, b = d @ p1, d @ p2
        return bool(np.hypot(a, b) < half[0]) if m.circular else bool(abs(a) < half[0] and abs(b) < half[1])

    # ---- geometry ----
    def _read(self, x):
        p = self.parts
        ends, outer = x[p["ends"]].reshape(2, 3), x[p["outer"]].reshape(self.n, self.width)
        axis = ends[1] - ends[0]
        L = np.sqrt(np.sum(axis**2))
        q = axis / L
        p1 = self.side - (self.side @ q) * q
        p1 = p1 / np.sqrt(np.sum(p1**2))
        return ends[0], q, p1, np.cross(q, p1), L, outer, x[p["t"]], x[p["ballast"]].reshape(-1, 2)

    def _at(self, i, s, *values):
        """Values at positions s in interval i."""
        a = (s - self.s[i]) / (self.s[i + 1] - self.s[i])
        a = np.asarray(a)
        return [v[i] + a.reshape(a.shape + (1,) * (np.ndim(v) - 1)) * (v[i + 1] - v[i]) for v in values]

    def mass_moments(self, x):
        """Second, first and zeroth moments of the mass: (4, 4)."""
        m, round_ = self.member, self.member.circular
        start, q, p1, p2, L, outer, t, ballast = self._read(x)
        J = np.zeros((4, 4), x.dtype)

        def add(s, w, A, I1, I2):  # w: mass per area of the section
            r = np.concatenate((start + np.multiply.outer(s, L * q), np.ones((len(s), 1))), axis=1)
            J[...] += np.einsum("i,ia,ib->ab", w * A, r, r)
            J[:3, :3] += np.sum(w * I1) * np.outer(p1, p1) + np.sum(w * I2) * np.outer(p2, p2)

        inner = outer - 2 * t[:, None]
        for i in self.intervals:
            d = self.s[i + 1] - self.s[i]
            s = self.s[i] + d * HALF
            a, b, rho = self._at(i, s, outer, inner, m.rho)
            add(s, rho * WEIGHT * d * L, *(o - k for o, k in zip(section(a, round_), section(b, round_))))
        for (low, *_), (height, rho) in zip(self.ballast, ballast):
            high = low + height
            for i in self.intervals:
                a, b = max(low, self.s[i]), high if np.real(high) <= self.s[i + 1] else self.s[i + 1]
                if np.real(b) > np.real(a):
                    s = a + (b - a) * HALF
                    add(s, rho * WEIGHT * (b - a) * L, *section(self._at(i, s, inner)[0], round_))
        for s, thick, hole in m.caps:
            i = max([j for j in self.intervals if self.s[j] <= s], default=self.intervals[0])
            at = np.array([s + 0j if np.iscomplexobj(x) else s])
            size, rho = self._at(i, at, inner, m.rho)
            shift = 0.5 * thick / L * ((s <= self.s[0]) * 1.0 - (s >= self.s[-1]) * 1.0)  # end caps lie inside
            full, empty = section(size, round_), section(np.broadcast_to(np.atleast_1d(hole).astype(float), (1, self.width)), round_)
            add(at + shift, rho * thick, *(a - b for a, b in zip(full, empty)))
            J[:3, :3] += np.sum(rho * thick**3 / 12 * (full[0] - empty[0])) * np.outer(q, q)
        return J

    def mass(self):
        return self.mass_moments(self.x)[3, 3]

    def buoyancy(self, x):
        """Displaced volume with its first moments (4,), and area, first and second moments of the water plane: (1, x, y, xx, yy, xy)."""
        round_ = self.member.circular
        start, q, p1, p2, L, outer, *_ = self._read(x)
        volume, plane = np.zeros(4, x.dtype), np.zeros(6, x.dtype)
        for i in self.counts:
            a, b = self._wet_part(i, start, q, L)
            s = a + (b - a) * HALF
            A = section(self._at(i, s, outer)[0], round_)[0] * WEIGHT * (b - a) * L
            volume[0] += np.sum(A)
            volume[1:] += np.sum(A) * start + np.sum(A * s) * L * q
        if self.crossing is not None:
            s = -start[2] / (L * q[2])
            A, I1, I2 = section(self._at(self.crossing, s, outer)[0], round_)
            up = q if q[2].real > 0 else -q
            at = start + s * L * q
            # the surface cuts the section at an angle
            volume[1:] += -(I1 * p1[2] * p1 + I2 * p2[2] * p2) / up[2] + 0.5 * (I1 * p1[2] ** 2 + I2 * p2[2] ** 2) / up[2] ** 2 * up
            h1, h2 = p1 - up * p1[2] / up[2], p2 - up * p2[2] / up[2]
            xy = ((0, 0), (1, 1), (0, 1))
            plane += np.array([A, A * at[0], A * at[1]] + [A * at[k] * at[j] + I1 * h1[k] * h1[j] + I2 * h2[k] * h2[j] for k, j in xy]) / up[2]
        return volume, plane

    def _wet_part(self, i, start, q, L):
        """Positions between which interval i is in the water."""
        if i != self.crossing:
            return self.s[i], self.s[i + 1]
        s = -start[2] / (L * q[2])
        return (self.s[i], s) if self.wet[i] else (s, self.s[i + 1])

    def strips(self, x):
        m, rho, round_ = self.member, self.site.rho_water, self.member.circular
        start, q, p1, p2, L, outer, *_ = self._read(x)
        out = {k: [] for k in Strips.fields}
        directions = np.stack((p1, p2, q))
        T1, T2, Tq = np.outer(p1, p1), np.outer(p2, p2), np.outer(q, q)
        zero = lambda y: np.zeros(self.n) if y is None else y

        def ball(size):  # half of a sphere
            d = np.mean(size, axis=-1)
            return np.pi / 12 * d**3

        def add(s, length, size, Ca, Cd, Ca_end, Cd_end, step, face, grow):
            """step: change of the area over the strip along the axis; face: its size; grow: volume of water that moves with this face."""
            k = len(s)
            A = section(size, round_)[0]
            side = rho * A * length
            end = rho * grow * Ca_end
            across = size[:, [0, 0]] if round_ else size[:, [1, 0]]  # the width that faces the flow
            around = np.pi * size[:, 0] if round_ else 2 * np.sum(size, axis=1)
            out["r"].append(start + np.multiply.outer(s, L * q))
            sides = [np.multiply.outer(side * (e + Ca[:, 0]), T1) + np.multiply.outer(side * (e + Ca[:, 1]), T2) for e in (1.0, 0.0)]
            tip = np.multiply.outer(end, Tq)
            along = np.multiply.outer(side * Ca[:, 2], Tq)
            for key, y in (("sides", sides[0]), ("ends", tip + along), ("added", sides[1] + tip + along), ("face", np.multiply.outer(step, q)),
                           ("radius", 0.5 * size[:, 0] if round_ else np.zeros(k, x.dtype)), ("axes", np.broadcast_to(directions, (k, 3, 3)))):
                out[key].append(y)
            out["drag"].append(0.5 * rho * np.stack((Cd[:, 0] * across[:, 0] * length, Cd[:, 1] * across[:, 1] * length, Cd[:, 2] * around * length + Cd_end * face), axis=1))

        Ca = np.column_stack((m.Ca, zero(m.Ca_axial)))
        Cd = np.column_stack((m.Cd, zero(m.Cd_axial)))
        Ca_end, Cd_end = zero(m.Ca_end), zero(m.Cd_end)

        def size_of(y, scale=0.0):
            """|y|, without a kink at 0 if a scale is given: members of constant size have derivatives."""
            if np.ndim(scale) == 0:
                return np.where(np.real(y) < 0, -y, y)
            e = 0.001 * scale
            return np.sqrt(y**2 + e**2) - e

        for i, k in self.counts.items():
            a, b = self._wet_part(i, start, q, L)
            edge = a + (b - a) * np.arange(k + 1) / k
            s = 0.5 * (edge[1:] + edge[:-1])
            size, ca, cd, ce, de = self._at(i, s, outer, Ca, Cd, Ca_end, Cd_end)
            rim = self._at(i, edge, outer)[0]
            A, V = section(rim, round_)[0], ball(rim)
            step = A[1:] - A[:-1]
            add(s, (edge[1:] - edge[:-1]) * L, size, ca, cd, ce, de, step, size_of(step, A[1:]), size_of(V[1:] - V[:-1], V[1:]))
        # ends of the member, and steps of its size
        none = np.zeros((1, 3))
        for i in range(self.n):
            if not self.wet[i]:
                continue
            before = i > 0 and self.s[i - 1] == self.s[i]
            after = i < self.n - 1 and self.s[i + 1] == self.s[i]
            if after or not (before or i in (0, self.n - 1)):
                continue
            low = outer[i - 1] if before else outer[i] * (0.0 if i == 0 else 1.0)
            high = outer[i] * (0.0 if i == self.n - 1 and not before else 1.0)
            if np.all(np.real(low) == np.real(high)) and before:
                continue
            open_end = 0.0 if i == 0 and self.covered[0] or i == self.n - 1 and self.covered[1] else 1.0
            step = np.array([section(high, round_)[0] - section(low, round_)[0]])
            add(np.array([self.s[i]]), np.zeros(1), outer[i][None], none, none, open_end * Ca_end[i:i + 1], open_end * Cd_end[i:i + 1], step, size_of(step),
                size_of(np.array([ball(high) - ball(low)])))
        if not out["r"]:
            return Strips(**{k: np.zeros((0,) + shape, x.dtype) for k, shape in Strips.fields.items()})
        out = {k: np.concatenate([np.asarray(y, x.dtype) for y in v]) for k, v in out.items()}
        if self.only_drag:
            for k in ("sides", "ends", "added", "face", "radius"):
                out[k] = np.zeros_like(out[k])
        return Strips(**out)


def added_mass(strips):
    """Added mass (6, 6) of strips about the origin."""
    c = cross_matrix_of(strips.r)
    A = strips.added
    upper = -np.einsum("nij,njk->ik", A, c)
    lower = np.einsum("nij,njk->ik", c, A)
    return np.block([[A.sum(axis=0), upper], [lower, -np.einsum("nij,njk,nkl->il", c, A, c)]])


class Platform:
    """All members of the platform together.

    Attributes
    ----------
    moments : (4, 4) of the mass, see `rigid_mass`
    volume : (4,) displaced volume and its first moments
    plane : (6,) of the water plane: area, moments x, y, xx, yy, xy
    strips : Strips
    added_mass : (6, 6)
    """

    def __init__(self, turbine, spacing=2.5, members=None, check=True, only_drag=()):
        members = turbine.part("platform") if members is None else members
        if not members:
            raise ValueError("the turbine has no platform")
        self.turbine, self.site = turbine, turbine.site
        self.members = [PlatformMember(m, turbine.site, spacing, check) for m in members]
        for i in only_drag:
            self.members[i].only_drag = True
        inside = []
        for a in self.members:
            for k in (0, 1):
                a.covered[k] = any(b is not a and b.contains(a.member.ends[k]) for b in self.members)
                if any(b is not a and b.contains(a.member.ends[k], 0.9) for b in self.members):
                    inside.append(a.member.name)
        if inside and check:
            warnings.warn("members end inside of others, and the common volume and mass count twice: " + ", ".join(dict.fromkeys(inside)))
        ends = np.cumsum([0] + [len(m.x) for m in self.members])
        self.slices = [slice(a, b) for a, b in zip(ends[:-1], ends[1:])]
        self.set(np.concatenate([m.x for m in self.members]))

    def _results(self, i, x):
        """Results of a member as one array."""
        m = self.members[i]
        s = m.strips(x)
        volume, plane = m.buoyancy(x)
        return np.concatenate((m.mass_moments(x).ravel(), volume, plane, added_mass(s).ravel(), s.pack().ravel()))

    def set(self, x):
        """Change the design, an array with the values of `PlatformMember.x` for one member after the other."""
        self.x = np.array(x, float)
        out = [self._results(i, self.x[at]) for i, at in enumerate(self.slices)]
        total = sum(y[:62] for y in out)
        self.moments, self.volume, self.plane, self.added_mass = total[:16].reshape(4, 4), total[16:20], total[20:26], total[26:62].reshape(6, 6)
        width = sum(int(np.prod(s)) for s in Strips.fields.values())
        self.counts = [(len(y) - 62) // width for y in out]
        self.strips = Strips(**Strips.unpack(np.concatenate([y[62:].reshape(-1, width) for y in out])))
        self._jacobians = None

    def _water_line(self, i, x):
        """Position of the water line on the axis of a member (3), and mass per height of the displaced water and of the added mass across the member, (3, 3) each."""
        a = self.members[i]
        start, q, p1, p2, L, outer, *_ = a._read(x)
        s = -start[2] / (L * q[2])
        size, Ca = a._at(a.crossing, s, outer, a.member.Ca)
        m = self.site.rho_water * section(size, a.member.circular)[0] / (q[2] if q[2].real > 0 else -q[2])
        T1, T2 = np.outer(p1, p1), np.outer(p2, p2)
        return np.concatenate((start + s * L * q, (m * (T1 + T2)).ravel(), (m * (Ca[0] * T1 + Ca[1] * T2)).ravel()))

    def water_lines(self):
        """Values of `_water_line` for all members that cross the water surface: (members, 21)."""
        return np.array([self._water_line(i, self.x[at]) for i, at in enumerate(self.slices) if self.members[i].crossing is not None]).reshape(-1, 21)

    def reverse_water_lines(self, weights):
        """Derivatives with respect to the design for weights (count, members, 21) of the water lines."""
        out, k = np.zeros((len(weights), len(self.x))), 0
        for i, at in enumerate(self.slices):
            if self.members[i].crossing is not None:
                x = self.x[at]
                out[:, at] = weights[:, k] @ np.array([self._water_line(i, x + 1j * STEP * e).imag / STEP for e in np.eye(len(x))]).T
                k += 1
        return out

    def _jacobian(self):
        if self._jacobians is None:
            self._jacobians = []
            for i, at in enumerate(self.slices):
                x = self.x[at]
                self._jacobians.append(np.array([self._results(i, x + 1j * STEP * e).imag / STEP for e in np.eye(len(x))]))
        return self._jacobians

    def reverse(self, moments=None, volume=None, plane=None, added_mass=None, strips=None):
        """Derivatives with respect to the design of the sum of weights times results.

        The weights have the shapes of the results, with any number of leading axes; those of the strips are a dictionary with names of `Strips.fields`.
        """
        given = [(w, k) for w, k in ((moments, 2), (volume, 1), (plane, 1), (added_mass, 2)) if w is not None]
        lead = next((np.shape(w)[:np.ndim(w) - k] for w, k in given), None)
        if lead is None:
            key = next(iter(strips))
            lead = np.shape(strips[key])[:np.ndim(strips[key]) - 1 - len(Strips.fields[key])]
        flat = lambda w, size: np.zeros(lead + (size,)) if w is None else np.reshape(w, lead + (size,))
        common = np.concatenate((flat(moments, 16), flat(volume, 4), flat(plane, 6), flat(added_mass, 36)), axis=-1)
        n = len(self.strips)
        rows = np.concatenate([flat((strips or {}).get(k), n * int(np.prod(s))).reshape(lead + (n, -1)) for k, s in Strips.fields.items()], axis=-1)
        out, at = [], 0
        for J, k in zip(self._jacobian(), self.counts):
            w = np.concatenate((common, rows[..., at:at + k, :].reshape(lead + (-1,))), axis=-1)
            out.append(w @ J.T)
            at += k
        return np.concatenate(out, axis=-1)

    @property
    def mass(self):
        return self.moments[3, 3]

    @property
    def cg(self):
        return self.moments[:3, 3] / self.mass

    @property
    def mass_matrix(self):
        return rigid_mass(self.moments)

    def buoyancy_stiffness(self):
        """Stiffness (6, 6) of the water about the origin: with the moments of the buoyancy, without the weight."""
        return buoyancy_stiffness(self.volume, self.plane, self.site)


def buoyancy_stiffness(volume, plane, site):
    V, (A, x, y, xx, yy, xy) = volume, plane
    K = np.zeros((6, 6), np.result_type(volume, plane))
    K[2, 2], K[2, 3], K[2, 4] = A, y, -x
    K[3, 2], K[3, 3], K[3, 4], K[3, 5] = y, yy + V[3], -xy, -V[1]
    K[4, 2], K[4, 3], K[4, 4], K[4, 5] = -x, -xy, xx + V[3], -V[2]
    return site.rho_water * site.gravity * K
