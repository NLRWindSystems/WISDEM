"""Performance of a rotor whose blades are bent and twisted by their loads, for the power curve and the loads of the hub.

`DeflectedRotor` replaces the Rotor of CCBlade: it has the same results, but at each operating point the blade is in balance with
the mean loads over one revolution, its mean weight, and the centrifugal forces.  See `deflected_blade` for the beam model.
"""

import copy
from types import SimpleNamespace

import scipy.linalg
import scipy.sparse as sparse

import wisdem.commonse.cnumpy as np
from wisdem.ccblade.ccblade_component import CCBladeEvaluate, make_rotor
from wisdem.ccblade.derivatives import Dual, Inputs, RotorDerivatives, concatenate
from wisdem.ccblade.rotor import Results
from wisdem.commonse.component import STEP
from wisdem.rotorse.deflected_blade import (
    MOVED,
    Acceleration,
    BladeShape,
    balance,
    bent_inputs,
    parameters,
    split_shape,
)

FORCES = ("Np", "Tp", "Mp")
CASES = ("U", "Omega", "pitch")
COEFFICIENTS = dict(T="CT", Y="CY", Z="CZ", Q="CQ", My="CMy", Mz="CMz", Mb="CMb", P="CP")
BEAM_INPUTS = ["section_offset_y", "K", "I"]


def add_beam_inputs(component, n):
    component.add_input("section_offset_y", val=np.zeros(n), units="m", desc="distance from the leading edge to the reference axis")
    component.add_input("K", val=np.zeros((n, 6, 6)), desc="stiffness matrices of the sections at the reference axis")
    component.add_input("I", val=np.zeros((n, 6, 6)), desc="inertia matrices of the sections at the reference axis")


def _real_if_possible(x):
    """During complex steps, cnumpy makes complex arrays without imaginary parts, and the derivatives of CCBlade need real ones"""
    return np.array(x if np.any(np.imag(x)) else np.real(x))


class DeflectedRotor:
    """Rotor of CCBlade with blades that are in balance with their loads at each operating point.

    Parameters
    ----------
    rotor : Rotor
        with the blades without loads
    v : dict
        parameters of the beam model, see `parameters` of deflected_blade.  Those for pitch and rotor speed have no effect
    """

    TIPS = dict(r="Rtip", precurve="precurve_tip", presweep="presweep_tip")

    def __init__(self, rotor, v):
        self.rotor, self.v, self.n = rotor, v, len(rotor.r)
        self.r, self.sectors = rotor.r, rotor.sectors
        self.shape = BladeShape(self.n, revolution=True)
        self.size = np.max(np.abs(np.real(rotor.r)))
        self.solved = None  # operating points with their shapes, to start from

    def bent(self, x):
        """Rotor with the shape x of the blades"""
        out = copy.copy(self.rotor)
        p = x[: 3 * self.n].reshape(self.n, 3)
        for k, j in MOVED.items():
            setattr(out, k, p[:, j])
            setattr(out, self.TIPS[k], getattr(self.rotor, self.TIPS[k]) + (p[-1, j] - getattr(self.rotor, k)[-1]))
        out.theta = self.rotor.theta + x[3 * self.n :]
        return out

    def mean_loads(self, x, U, Omega, pitch, derivatives=False):
        """Loads Np, Tp and Mp along the blade, as mean over one revolution"""
        az = self.sectors()
        return self.bent(x).loads(*(np.repeat(y, len(az)) for y in (U, Omega, pitch)), az, derivatives=derivatives)

    def beam(self, Omega, pitch):
        m = len(Omega)
        v = {**self.v, "Omega_load": Omega[:, None], "pitch_load": pitch[:, None], "azimuth_load": np.zeros((m, 1))}
        return {k: np.broadcast_to(u, (m, u.shape[1])) for k, u in v.items()}

    def shapes(self, U, Omega, pitch):
        """Shapes of the blade (cases, 4 n) at operating points"""
        point = np.stack([np.real(y) for y in (U, Omega, pitch)], axis=1)
        if self.solved is None:
            x = np.repeat(np.real(self.shape.start(self.v)), len(U), axis=0)
            points = np.zeros((0, 3))
        else:
            points, known = self.solved
            x = known[np.argmin(np.sum((points[None, :] - point[:, None]) ** 2, axis=2), axis=1)]

        def air(x, active):
            res = [self.mean_loads(y, U[i], Omega[i], pitch[i]) for y, i in zip(x, active)]
            return np.stack([np.concatenate([np.mean(r[k], axis=0) for k in FORCES]) for r in res])

        x, self.rounds = balance(self.shape, x, air, self.beam(Omega, pitch), self.size, max_iterations=50)
        known = np.real(x) if self.solved is None else np.concatenate((self.solved[1], np.real(x)))
        self.solved = np.concatenate((points, point)), known
        return _real_if_possible(x)

    @staticmethod
    def _cases(*values):
        return [_real_if_possible(v).ravel() for v in np.broadcast_arrays(*(np.atleast_1d(v) for v in values))]

    def loads(self, U, Omega, pitch=0.0, azimuth=0.0):
        """Rotor.loads, with the shape of the blades for the mean loads"""
        U, Omega, pitch, azimuth = self._cases(U, Omega, pitch, azimuth)
        x = self.shapes(U, Omega, pitch)
        res = [self.bent(x[i]).loads(U[i], Omega[i], pitch[i], azimuth[i]) for i in range(len(U))]
        return Results({k: np.stack([r[k] for r in res]) for k in res[0]})

    def evaluate(self, U, Omega, pitch=0.0, coefficients=False, derivatives=False):
        """Rotor.evaluate.  The derivatives are those in U, Omega and pitch, with the change of the shape.  Coefficients relate to
        the blade without loads."""
        U, Omega, pitch = self._cases(U, Omega, pitch)
        x = self.shapes(U, Omega, pitch)
        res = [self.bent(x[i]).evaluate(U[i], Omega[i], pitch[i], derivatives=derivatives) for i in range(len(U))]
        out = Results({k: np.stack([r[k] for r in res]) for k in res[0]})
        if derivatives:
            change = self._tangent(x, U, Omega, pitch)
            out.d = {}
            for k in out:
                by_shape = np.stack([self._by_shape(r.d, k) for r in res])
                total = np.einsum("cs,cjs->cj", by_shape, change)
                for j, wrt in enumerate(CASES):
                    out.d[k, wrt] = np.array([r.d[k, wrt] for r in res]) + total[:, j]
        if coefficients:
            self.rotor._coefficients("turbine", out, None, U, Omega)
        return out

    def _by_shape(self, d, of):
        """Derivatives of a result in the shape of the blade"""
        n = self.n
        out = np.zeros(np.shape(d[of, "theta"])[:-1] + (4 * n,))
        for k, j in MOVED.items():
            out[..., j : 3 * n : 3] = d[of, k]
            out[..., 3 * n - 3 + j] += d[of, self.TIPS[k]]
        out[..., 3 * n :] = d[of, "theta"]
        return out

    def _tangent(self, x, U, Omega, pitch):
        """Derivatives of the shapes in U, Omega and pitch (cases, 3, 4 n)"""
        n, m = self.n, len(U)
        loads, by_shape, by_case = np.zeros((m, 3 * n)), np.zeros((m, 3 * n, 4 * n)), np.zeros((m, 3 * n, 3))
        for i in range(m):
            res = self.mean_loads(x[i], U[i], Omega[i], pitch[i], derivatives=True)
            loads[i] = np.concatenate([np.mean(res[k], axis=0) for k in FORCES])
            by_shape[i] = np.concatenate([np.mean(self._by_shape(res.d, k), axis=0) for k in FORCES])
            by_case[i] = np.concatenate([np.stack([np.mean(res.d[k, wrt], axis=0) for wrt in CASES], axis=1) for k in FORCES])
        # The change y of the shape fulfils y = G'(y), with the linear step G' for the direction U, Omega or pitch
        h = 1j * STEP
        three = lambda u: np.repeat(u, 3, axis=0)
        direction = np.tile(np.eye(3), (m, 1))
        v = self.beam(three(Omega) + h * direction[:, 1], three(pitch) + h * direction[:, 2])
        x, loads, y = three(x), three(loads), np.zeros((m, 3, 4 * n))
        steps, active = [Acceleration() for _ in range(m)], np.arange(m)
        for _ in range(100):
            by_air = np.swapaxes(by_shape[active] @ np.swapaxes(y[active], 1, 2) + by_case[active], 1, 2)
            rows = (3 * active[:, None] + np.arange(3)).ravel()
            moved = x[rows] + h * y[active].reshape(-1, 4 * n), loads[rows] + h * by_air.reshape(-1, 3 * n)
            change = self.shape.step(*moved, {k: u[rows] for k, u in v.items()}).imag.reshape(-1, 3, 4 * n) / STEP - y[active]
            for i, dy in zip(active, change):
                y[i] = steps[i](y[i].ravel(), dy.ravel()).reshape(3, -1)
            size = np.max(np.abs(y[active]), axis=(1, 2))
            active = active[np.max(np.abs(change), axis=(1, 2)) > 1e-9 * size]
            if len(active) == 0:
                break
        return np.real(y)


def deflected_rotor(inputs, discrete_inputs, airfoils=None):
    """DeflectedRotor from the inputs of an OpenMDAO component, as attribute `rotor` like that of CCBlade"""
    rotor = make_rotor(inputs, discrete_inputs, airfoils=airfoils).rotor
    none = dict.fromkeys(("pitch_load", "Omega_load", "azimuth_load"), 0.0)
    return SimpleNamespace(rotor=DeflectedRotor(rotor, parameters(inputs, **none)))


class DeflectedRotorDerivatives:
    """RotorDerivatives for a DeflectedRotor.

    With the step x = G(x, L(x, u), u) from one shape x to the next, and the loads L, the implicit function theorem gives
    (1 - G_x - G_L L_x) dx = (G_L L_u + G_u) du.

    Parameters
    ----------
    ccblade : result of deflected_rotor
    x : Inputs
        of the component
    discrete_inputs : dict
    """

    def __init__(self, ccblade, x, discrete_inputs):
        self.deflected, self.x, self.discrete = ccblade.rotor, x, discrete_inputs
        self.airfoils = make_rotor(x.values, discrete_inputs).af
        self.points = {}

    def _point(self, U, Omega, pitch):
        """The step and its derivatives at an operating point"""
        key = U, Omega, pitch
        if key in self.points:
            return self.points[key]
        rotor, n = self.deflected, self.deflected.n
        one = [np.array([u]) for u in key]
        x = rotor.shapes(*one)
        cases = dict(zip(("case_U", "case_Omega", "case_pitch"), one))
        y = Inputs({**bent_inputs(self.x.values, x[0]), **cases})  # the operating point has the last columns
        ccblade = RotorDerivatives(make_rotor(y.values, self.discrete, airfoils=self.airfoils), y)
        az = rotor.sectors()
        res = ccblade.loads(*self._operation(y, len(az)), y["case_U"].constant(az), list(FORCES))
        mean = sparse.kron(np.ones((1, len(az))) / len(az), sparse.eye(n))
        air = concatenate([res[k].apply(mean) for k in FORCES])
        L_x, L = split_shape(y, air, n)
        G = rotor.shape.slopes(x, air.v[None, :], rotor.beam(*one[1:]))
        factors = scipy.linalg.lu_factor((np.eye(4 * n) - G["shape"] - G["loads"] @ L_x).T)
        self.points[key] = SimpleNamespace(y=y, ccblade=ccblade, L=L, G=G, factors=factors)
        return self.points[key]

    @staticmethod
    def _operation(y, m=1):
        return [y[k][np.zeros(m, dtype=int)] for k in ("case_U", "case_Omega", "case_pitch")]

    # names of the parameters of the beam model in the inputs
    NAMES = dict(offset="section_offset_y", Omega_load="case_Omega", pitch_load="case_pitch")

    def _total(self, point, out, U, Omega, pitch):
        """A result of CCBlade with the derivatives that include the change of the shape and those of the operating point"""
        y, n = point.y, self.deflected.n
        by_shape, J = split_shape(y, out, n)
        adjoint = scipy.linalg.lu_solve(point.factors, by_shape.T).T
        J = J + sparse.csr_matrix(adjoint @ point.G["loads"]) @ point.L
        names = [k for k in point.G if k not in ("shape", "loads")]
        for k in names:
            J = J + y.matrix(adjoint @ point.G[k], self.NAMES.get(k, k))
        J = J.tocsr()
        first = self.x.n
        case = sparse.vstack([U.d, Omega.d, pitch.d], format="csr")
        J = J[:, :first] + J[:, first:] @ case
        J.sort_indices()
        return Dual(out.v, J)

    def _collect(self, U, Omega, pitch, results):
        """Results of all operating points, one after the other"""
        parts = []
        for i in range(len(U)):
            point = self._point(U.v[i], Omega.v[i], pitch.v[i])
            res = results(point)
            together = self._total(point, concatenate(list(res.values())), U[i], Omega[i], pitch[i])
            ends = np.cumsum([0] + [len(r) for r in res.values()])
            parts.append({k: together[a:b] for k, a, b in zip(res, ends[:-1], ends[1:])})
        return {k: concatenate([p[k] for p in parts]) for k in parts[0]}

    def evaluate(self, U, Omega, pitch, of, coefficients=False):
        """RotorDerivatives.evaluate"""
        names = {c: k for k, c in COEFFICIENTS.items()}
        plain = list(dict.fromkeys(names.get(k, k) for k in of))
        out = self._collect(U, Omega, pitch, lambda p: p.ccblade.evaluate(*self._operation(p.y), plain))
        if any(k in names for k in of):
            x, cone = self.x, self.x["precone"]
            deg = np.pi / 180.0
            R = x["Rtip"] * cone.map(np.cos(cone.v * deg), -np.sin(cone.v * deg) * deg)
            force = 0.5 * np.pi * x["rho"] * R * R * U * U
            for c in of:
                if c in names:
                    unit = force * U if c == "CP" else force if c in ("CT", "CY", "CZ") else force * R
                    out[c] = out[names[c]] / unit
        return {k: out[k] for k in of}

    def loads(self, U, Omega, pitch, azimuth, of):
        """RotorDerivatives.loads, for a constant azimuth"""
        at = azimuth.v
        return self._collect(U, Omega, pitch, lambda p: p.ccblade.loads(*self._operation(p.y), p.y["case_U"].constant(at), of))


class DeflectedHubLoads(CCBladeEvaluate):
    """CCBladeEvaluate with blades that are bent and twisted by their mean loads over one revolution."""

    def setup(self):
        super().setup()
        add_beam_inputs(self, self.n_span)

    def make_rotor(self, inputs, discrete_inputs):
        return deflected_rotor(inputs, discrete_inputs)

    def make_derivatives(self, x, inputs, discrete_inputs):
        return DeflectedRotorDerivatives(self.make_rotor(inputs, discrete_inputs), x, discrete_inputs)

    def setup_partials(self):
        super().setup_partials()
        self.declare_partials("*", ["airfoils_cm"] + BEAM_INPUTS)
