"""Fatigue of blades, shaft, bedplate, bearings and gearbox from the loads of a turning rotor, with derivatives with respect to the blades.

The parts of the structure are described by `Detail`: stresses (or loads) that are sums of the loads at the hub or in the blade.  The factors come from a model
of the part, such as WISDEM's.  Loads at the hub have the axes of the shaft: x along it, downwind, y to the left seen from upwind, and z up.
"""

from dataclasses import dataclass, field

import numpy as np

from . import blades, statistics, tape
from .tape import Var, einsum, value


@dataclass
class Detail:
    """Places with a stress, or loads, that are sums of other loads.

    name : str
    kind : "hub" for parts that do not turn, "shaft" for those that turn with the rotor, "blade", or "tip" for the displacement of the tip (m)
    factors : array
        hub (place, 6): times forces and moments at the hub.  Shaft (3, place, 6): the same for the parts that are constant, and that follow cosine and sine
        of the azimuth, see `shaft_factors`.  Blade (place, section, 3): times moments about x and y and force along z.  Tip (place, 2): x and y
    slope : float
        exponent of the S-N curve
    offset : (place,) or None
        constant to be added, in the same units.  With kind "shaft": (3, place)
    strength : (tension, compression) or None
        Strengths of a laminate, both positive, already divided by the safety factors.  The cycles to failure follow from
        the range R and mean M of the stress with the linear Goodman relation of the guideline of Germanischer Lloyd, ((T + C - |2 M - T + C|) / R)^slope.
    resistance : float or None
        Without `strength`: the range that causes failure after one cycle, (resistance / R)^slope
    mean_factor : float
        on the mean M, for a guideline with a larger safety factor on the mean than on the range
    """

    name: str
    kind: str
    factors: np.ndarray
    slope: float = 4.0
    offset: np.ndarray | None = None
    strength: tuple | None = None
    resistance: float | None = None
    mean_factor: float = 1.0

    def __post_init__(self):
        shape = {"hub": 2, "shaft": 3, "blade": 3, "tip": 2}
        if self.kind not in shape:
            raise ValueError("{}: the kind must be one of {}".format(self.name, ", ".join(shape)))
        self.factors = np.array(self.factors, float)
        if self.factors.ndim != shape[self.kind]:
            raise ValueError("{}: the factors must have {} axes".format(self.name, shape[self.kind]))

    @property
    def count(self):
        return self.factors.shape[1 if self.kind == "shaft" else 0]


def shaft_factors(distance, area=None, modulus=None, angles=(0.0,)):
    """Factors of a `Detail` of kind "shaft" for the axial stress in the shaft at a distance (m) downwind of the hub, not beyond the first bearing.

    With the area (m^2) and section modulus (m^3), at the given angles (rad) around the shaft.  Without them: the bending moment.
    A shaft whose second bearing takes no radial load has the moment of the first bearing also beyond it.
    """
    moment = moment_factors(distance)
    f = np.zeros((3, len(angles), 6))
    for i, a in enumerate(angles):
        c, s = np.cos(a), np.sin(a)
        f[1, i], f[2, i] = c * moment[1] + s * moment[2], s * moment[1] - c * moment[2]
    if area is None:
        return f
    f /= modulus
    f[0, :, 0] = 1 / area
    return f


def moment_factors(distance):
    """Moments (3, 6) about the axes of the shaft at a distance (m) downwind of the hub, from the loads at the hub: M - (distance, 0, 0) x F."""
    f = np.zeros((3, 6))
    f[:, 3:] = np.eye(3)
    f[1, 2], f[2, 1] = distance, -distance
    return f


@dataclass
class Bearing:
    """A main bearing, for its life after ISO 281.

    factors : (3, 6)
        axial force and radial forces in y and z from the loads at the hub, see `two_bearings`
    offset : (3,)
        constant forces (N), such as the weight of the shaft
    rating : float
        dynamic load rating C (N)
    radial, axial : float
        the equivalent load is radial * radial force + axial * size of the axial force
    exponent : float
        10/3 for rollers, 3 for balls
    """

    name: str
    factors: np.ndarray
    rating: float
    radial: float = 1.0
    axial: float = 1.0
    exponent: float = 10 / 3
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))


def two_bearings(first, second, locating=1):
    """Factors of the `Bearing` closest to the hub and of the other one, at the given distances (m) downwind of the hub, if both carry only forces.

    locating: number of the bearing, 1 or 2, that takes the axial force.
    """
    L = second - first
    moment = moment_factors(first)
    b = np.zeros((3, 6))  # force of the shaft on the second bearing, from the moments about the first
    b[1], b[2] = moment[2] / L, -moment[1] / L
    a = np.zeros((3, 6))
    a[1, 1], a[2, 2] = 1.0, 1.0
    a[1:] -= b[1:]
    (a if locating == 1 else b)[0, 0] = 1.0
    return a, b


@dataclass
class Gearbox:
    """Fatigue of teeth after ISO 6336: an equivalent torque.  Every turn of the shaft is a cycle from zero to the torque."""

    exponent: float = 6.6
    name: str = "gearbox"


def _norm(x, y):
    """sqrt(x^2 + y^2) of two `Var`."""
    v = np.hypot(x.value, y.value)
    v0 = np.where(v > 0, v, 1.0)
    return Var(v, ((x, lambda g: g * x.value / v0), (y, lambda g: g * y.value / v0)))


def _size(x):
    return Var(np.abs(x.value), ((x, lambda g: g * np.sign(x.value)),))


def _power(x, p):
    v0 = np.where(x.value > 0, x.value, 1.0)
    y = np.where(x.value > 0, v0**p, 0.0)
    return Var(y, ((x, lambda g: g * p * y / v0),))


@dataclass
class _Places:
    """Stresses at many places as sums of the six loads at the hub: their moments and means from those of the loads."""

    factors: Var
    square: Var  # (place, pair)
    numbers: np.ndarray  # of the pairs in all results

    def moments(self, y):
        return einsum("kq,pq->kp", y[:, self.numbers], self.square)

    def mean(self, y):
        return einsum("pi,i->p", self.factors, y[self.numbers[:6]])


class RotorFatigue:
    """Fatigue of blades and drivetrain in the load cases of an analysis.

    Parameters
    ----------
    analysis : Fixed or Floating
        its tower, and the motions of the tower without the rotor, stay as they are when the blades change
    details : list of Detail
    bearings : list of Bearing
    gearbox : Gearbox, optional
    sections : positions in the blade as fractions of its length from the root, for details of the blade
    axes : see `blades.BladeModel`
    n_shapes : int
        shapes in which a blade bends, by default as in the analysis, or 4 if its blades are rigid
    lifetime : float
        seconds, for the damage and life of parts.  The load cases count with their `probability`, times an availability if their sum is less than 1

    Loads in the blades and the shaft have large regular parts: the weight of the blades, and the change of the wind with height.  For these
    see `statistics.damage_equivalent_mixed`.  Changes of the speed of the rotor do not spread the loads that repeat here.
    """

    def __init__(self, analysis, details, bearings=(), gearbox=None, sections=(0.0,), axes="blade", n_shapes=None, lifetime=20 * 365.25 * 86400):
        self.analysis, self.details, self.bearings, self.gearbox, self.lifetime = analysis, list(details), list(bearings), gearbox, lifetime
        if n_shapes is None:
            n_shapes = analysis.blades.m if analysis.blades else 4
        self.model = m = blades.BladeModel(analysis.rotor, sections, n_shapes, axes)
        names = [d.name for d in self.details] + [b.name for b in self.bearings] + ([gearbox.name] if gearbox else [])
        if len(set(names)) < len(names):
            raise ValueError("the names of the parts must differ")
        for d in self.details:
            if d.kind == "blade" and d.factors.shape[1:] != (len(m.sections), 3):
                raise ValueError("{}: the factors must have the shape (place, section, 3)".format(d.name))
        self.states = [q for q, op in enumerate(analysis.operations) if op.Omega > 0]  # those with a turning rotor
        self.cases = list(dict.fromkeys(analysis.mixture[q][0] for q in self.states))  # their load cases
        if not self.cases:
            raise ValueError("there is no load case with a turning rotor")
        self.probability = np.array([analysis.turbine.cases[q].probability for q in self.cases])
        if len(self.probability) > 1 and np.all(self.probability == 1):
            self.probability = np.full(len(self.probability), 1 / len(self.probability))  # not given
        self.many = sum(d.count for d in self.details if d.kind == "hub") > len(_ALL_PAIRS)  # places: take the spectra of all loads and not of all stresses
        self.x = {k: v.copy() for k, v in m.design.items()}
        self.x["pitch"] = np.array([analysis.operations[q].pitch for q in self.states])  # deg
        self.x |= {d.name: d.factors.copy() for d in self.details}
        self._result = None

    @property
    def design(self):
        """Inputs by name: chord (m) and twist (deg) at the sections of the blade; mass (kg/m), flap_stiffness, edge_stiffness (N m^2) and structural_twist (deg)
        at the grid of its structure; pitch (deg) in the load cases with a turning rotor, twice for those with two states, see `fixed.Fixed`; and the factors of each detail by its name."""
        return {k: v.copy() for k, v in self.x.items()}

    def set(self, **values):
        unknown = set(values) - set(self.x)
        if unknown:
            raise ValueError("unknown inputs: {}".format(", ".join(sorted(unknown))))
        for k, v in values.items():
            self.x[k] = np.broadcast_to(np.asarray(v, float), self.x[k].shape).copy()
        self._result = None

    # ---- calculation ----
    def _requests(self, x):
        """`combine` of `blades.Coupled`, and for each part the numbers of its results in it."""
        combine, at, n = [], {}, 0

        def add(name, items):
            nonlocal n
            place = []
            for order, c in items:
                combine.append((order, c))
                place.append(np.arange(n, n + c.shape[0]))
                n += c.shape[0]
            at[name] = np.array(place)

        M = self.model
        if self.many:
            add(_ALL, blades.fixed_loads(M, _ALL_PAIRS))
        for d in self.details:
            f = x[d.name]
            if d.kind == "hub" and self.many:
                continue
            if d.kind == "hub":
                add(d.name, blades.fixed_loads(M, f))
            elif d.kind == "shaft":
                add(d.name, blades.turning_loads(M, f[0], f[1], f[2]))
            elif d.kind == "blade":
                add(d.name, blades.blade_loads(M, tape.reshape(f, (d.count, 3 * len(M.sections)))))
            else:
                add(d.name, blades.tip_motion(M, f))
        for b in self.bearings:  # variances of sums give the covariances
            add(b.name, blades.fixed_loads(M, _PAIRS @ np.asarray(b.factors, float)))
        if self.gearbox:
            add(self.gearbox.name, blades.fixed_loads(M, np.eye(6)[3:4]))
        return combine, at

    def _case(self, i, derivatives):
        """Results of a load case as `Var`, by name, and the inputs.  The last input is the pitch angle in each of its states."""
        a = self.analysis
        x = {k: Var(v) for k, v in self.x.items() if k != "pitch"}
        places = [k for k, q in enumerate(self.states) if a.mixture[q][0] == self.cases[i]]
        pitch = Var(np.radians(self.x["pitch"][places]))
        combine, at = self._requests(x)
        parts = []
        for k, place in enumerate(places):
            q = self.states[place]
            c = self._last = blades.Coupled(self.model, a.responses[q] if a.responses else a._case(q), a.hub_loads[q], a.sigma[q], combine, x, pitch[k], a.multiples, derivatives, a.remaining[q])
            parts.append((a.mixture[q][1], a.operations[q].Omega / 60 * self.lifetime * self.probability[i], c, c.moments()))

        def average(make):
            """Of results in each state, over the time."""
            total = make(*parts[0][1:]) * parts[0][0]
            for p in parts[1:]:
                total = total + make(*p[1:]) * p[0]
            return total

        if self.many:  # quadratic in the six loads at the hub
            for d in self.details:
                if d.kind == "hub":
                    f = x[d.name]
                    square = einsum("pi,pj,ijk->pk", f, f, _FROM_PAIRS)
                    at[d.name] = [_Places(f, square, at[_ALL][0])]
        out = {}
        for d in self.details:
            place = at[d.name]
            pick = lambda y: y[place[0]] if not isinstance(place[0], _Places) else place[0].mean(y)
            if isinstance(place[0], _Places):
                sums = place[0].moments
            else:
                sums = lambda y, place=place: sum((y[:, p] for p in place[1:]), y[:, place[0]])
            offset = np.zeros((3, d.count) if d.kind == "shaft" else d.count) if d.offset is None else np.asarray(d.offset, float)
            repeats = (lambda turns, c, y: self._shaft_offset(c, place, sums(y[1]), offset)) if d.kind == "shaft" and d.offset is not None else (lambda turns, c, y: sums(y[1]))
            m, r = average(lambda turns, c, y: sums(y[0])), average(repeats)
            middle = average(lambda turns, c, y: pick(y[2])) + (offset[0] if d.kind == "shaft" else offset)
            if len(parts) == 2:  # the swings between the states
                change = pick(parts[0][3][2]) - pick(parts[1][3][2])
                m = m + einsum("i,i,k->ki", change, change, parts[0][0] * parts[1][0] * a.swings[self.cases[i]])
            D, by_m, by_r = statistics.damage_equivalent_mixed(m.value, r.value, d.slope, derivatives=True)
            D = Var(D, ((m, lambda g, J=by_m: g[:, None] * J), (r, lambda g, J=by_r: g[:, None] * J)))
            out[d.name, "mean"], out[d.name, "del"] = middle, D
            out[d.name, "std"] = _power(m[0] + r[0], 0.5)
            largest = [self._largest(pick(y[2]), sums(y[0]), repeats(turns, c, y), offset[0] if d.kind == "shaft" else offset) for _, turns, c, y in parts]
            if len(parts) == 2:
                first = largest[0].value >= largest[1].value
                largest = [largest[0] * first + largest[1] * ~first]
            out[d.name, "max"] = largest[0]
            if d.strength is not None or d.resistance is not None:
                if d.strength is not None:
                    T, C = d.strength
                    capacity = _size(middle * (2.0 * d.mean_factor) + (C - T)) * -1.0 + (T + C)
                    if np.any(capacity.value <= 0):
                        raise ValueError("{}: the mean stress is beyond the strength".format(d.name))
                else:
                    capacity = Var(np.full(d.count, float(d.resistance)))
                out[d.name, "damage"] = _power(einsum("i,i->i", D, tape.inverse(capacity)), d.slope) * (self.lifetime * self.probability[i])
        for b in self.bearings:
            p, offset = at[b.name][0], np.asarray(b.offset, float)
            power = lambda turns, c, y: self._bearing(b, y[2][p][:3] + offset, (y[0][0] + y[1][0])[p])
            out[b.name, "load"] = _power(average(power), 1 / b.exponent)
            out[b.name, "damage"] = average(lambda turns, c, y: power(turns, c, y) * (turns / 1e6 / b.rating**b.exponent))  # L10 in million turns
        if self.gearbox:
            p, g = at[self.gearbox.name][0], self.gearbox
            e, w = _NORMAL

            def torque(turns, c, y):
                T = _size(einsum("i,g->ig", y[2][p], np.ones(len(e))) + einsum("i,g->ig", _power((y[0][0] + y[1][0])[p], 0.5), e))
                return einsum("ig,g->i", _power(T, g.exponent), w)

            out[g.name, "load"] = _power(average(torque), 1 / g.exponent)
        return out, x, pitch

    @staticmethod
    def _shaft_offset(c, place, regular, offset):
        """The moments of the part that repeats, with a constant load that does not turn: only the line at the speed of the rotor changes."""
        steady = np.array([0.5 * (offset[1] - 1j * offset[2]), 0.5 * (offset[1] + 1j * offset[2])])
        f = np.abs(c.shift[place[1]])
        weight = f ** np.array(statistics.ORDERS)[:, None]
        more = 0.0
        for p, s in zip(place[1:], steady):  # |line + s|^2 - |line|^2
            line = c.lines[p][:, 0]
            more = tape.real(einsum("i,i->i", line, 2 * s.conj())) + np.abs(s) ** 2 + more
        return regular + einsum("ki,i->ki", weight, more)

    def _largest(self, mean, random, regular, offset):
        """The expected largest value, with the sign of the load, during the `duration` of the analysis: as if the largest values of the random part and of the part
        that repeats came together."""
        g, by_m = statistics.peak_factor(random.value, self.analysis.duration, derivatives=True)
        g = Var(g, ((random, lambda y: y[:, None] * by_m),))
        return mean + offset + einsum("i,i->i", _power(random[0], 0.5), g) + _power(regular[0] * 2.0, 0.5)

    @staticmethod
    def _bearing(b, mean, variance):
        """Mean of the equivalent load to the power of the exponent, for normally distributed forces."""
        cov = variance[:3], [variance[3 + k : 4 + k] * 0.5 - variance[i : i + 1] * 0.5 - variance[j : j + 1] * 0.5 for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)))]
        v, (ay, az, yz) = cov
        # triangular factor of the covariance matrix
        small = 1e-12 * float(np.max(v.value)) + 1e-30
        times = lambda p, q: einsum("i,i->i", p, q)
        L00 = _power(v[0:1] + small, 0.5)
        L10, L20 = times(ay, tape.inverse(L00)), times(az, tape.inverse(L00))
        L11 = _power(v[1:2] + small - times(L10, L10), 0.5)
        L21 = times(yz - times(L10, L20), tape.inverse(L11))
        L22 = _power(v[2:3] + 2 * small - times(L20, L20) - times(L21, L21), 0.5)
        y, w = _NORMAL
        n = len(y)
        Y = np.array(np.meshgrid(y, y, y, indexing="ij")).reshape(3, -1)
        W = np.einsum("i,j,k->ijk", w, w, w).ravel()
        one = np.ones(n**3)
        at = lambda m, *terms: sum((einsum("i,g->g", L, Y[k]) for L, k in terms), einsum("i,g->g", m, one))
        axial = at(mean[0:1], (L00, 0))
        side, up = at(mean[1:2], (L10, 0), (L11, 1)), at(mean[2:3], (L20, 0), (L21, 1), (L22, 2))
        P = _norm(side, up) * b.radial + _size(axial) * b.axial
        return einsum("g,g,i->i", _power(P, b.exponent), W, np.ones(1))

    def run(self):
        """Results {(name, kind): array}.

        For details, with a row for each load case with a turning rotor: "mean", "std" (with the parts that repeat), "max": see `_largest`, "del": range of a load with one cycle per second
        and the same damage; and "damage" during the lifetime in all load cases, 1 at failure, if the detail has a strength or resistance.  For loads that turn, the mean
        is that of one revolution.  For bearings: "load": equivalent load (N) in each load case, "damage", and "life": years until 10% of the bearings fail.  For the
        gearbox: "load": the equivalent torque (Nm) at the rotor, in each load case, and "equivalent": for the number of turns in all of them.
        """
        if self._result is None:
            self.analysis.run()
            with tape.values_only():
                self._result = self._total(self.analysis._each(lambda i: {k: value(v) for k, v in self._case(i, False)[0].items()}, range(len(self.cases))))
        return self._result

    def _turns(self):
        a = self.analysis
        speed = np.zeros(len(a.turbine.cases))
        for q in self.states:
            speed[a.mixture[q][0]] += a.mixture[q][1] * a.operations[q].Omega
        t = speed[self.cases] * self.probability
        return t / t.sum()

    def _total(self, cases):
        out = {}
        for k in cases[0]:
            y = np.array([c[k] for c in cases])
            out[k] = y.sum(axis=0) if k[1] == "damage" else y
        for b in self.bearings:
            out[b.name, "life"] = self.lifetime / (365.25 * 86400) / out[b.name, "damage"]
        if self.gearbox:
            g = self.gearbox
            out[g.name, "equivalent"] = (self._turns() @ out[g.name, "load"] ** g.exponent) ** (1 / g.exponent)
        return out

    def derivatives(self, of, together=8):
        """Exact derivatives {(result, input): array (*result, *input)} of results of `run`, given as (name, kind), with the inputs of `design`."""
        res, J = self.run(), {}
        kinds = {"life": "damage", "equivalent": "load"}
        for o in of:
            for k, v in self.x.items():
                J[o, k] = np.zeros(res[o].shape + v.shape)
        wanted = list(dict.fromkeys((o[0], kinds.get(o[1], o[1])) for o in of))

        def case(i):
            out, x, pitch = self._case(i, True)
            inputs = list(x.values()) + [pitch]
            total = tape.concatenate([out[o] for o in wanted], 0)
            n = total.shape[0]
            rows = [tape.reverse(total, np.eye(n)[j : j + together], inputs) for j in range(0, n, together)]
            return [np.concatenate(r) for r in zip(*rows)], np.cumsum([0] + [out[o].shape[0] for o in wanted])

        for i, (rows, ends) in enumerate(self.analysis._each(case, range(len(self.cases)))):
            for o in of:
                w = wanted.index((o[0], kinds.get(o[1], o[1])))
                part = slice(ends[w], ends[w + 1])
                for k, r in zip([k for k in self.x if k != "pitch"] + ["pitch"], rows):
                    d = r[part]
                    if o[1] == "life":
                        d = d * -(res[o] / res[o[0], "damage"])[(...,) + (None,) * (d.ndim - 1)]
                    elif o[1] == "equivalent":
                        p = self.gearbox.exponent
                        d = d * (self._turns()[i] * (res[o[0], "load"][i] / res[o]) ** (p - 1))[(...,) + (None,) * (d.ndim - 1)]
                    target = J[o, k] if o[1] in ("damage", "life", "equivalent") else J[o, k][i]
                    if k == "pitch":
                        target[..., [k for k, q in enumerate(self.states) if self.analysis.mixture[q][0] == self.cases[i]]] += np.radians(d)
                    else:
                        target += d
        return J


_ALL = "all loads at the hub"
_PAIR_NUMBERS = [(i, j) for i in range(6) for j in range(i + 1, 6)]
# sums of the six loads at the hub whose variances give all covariances, and the covariance (i, j) as a sum of these variances
_ALL_PAIRS = np.concatenate((np.eye(6), [np.eye(6)[i] + np.eye(6)[j] for i, j in _PAIR_NUMBERS]))
_FROM_PAIRS = np.zeros((6, 6, len(_ALL_PAIRS)))
_FROM_PAIRS[range(6), range(6), range(6)] = 1.0
for _k, (_i, _j) in enumerate(_PAIR_NUMBERS):
    for _a, _b in ((_i, _j), (_j, _i)):
        _FROM_PAIRS[_a, _b, [_i, _j, 6 + _k]] = -0.5, -0.5, 0.5
# sums of three loads whose variances give all covariances
_PAIRS = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
_y, _w = np.polynomial.hermite_e.hermegauss(12)
_NORMAL = _y, _w / _w.sum()
