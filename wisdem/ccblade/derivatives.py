"""Analytic derivatives of rotor analyses with respect to all inputs of an OpenMDAO component.

CCBlade gives the derivatives of loads and rotor forces for the geometry, the operating point and the lift and drag
coefficients at the sections.  A coefficient depends on some 16 entries of the airfoil tables, those around the angle of
attack and the Reynolds number, so that the Jacobian for tables with 1e5 entries is small as a sparse matrix.

`Dual` is an array with such a Jacobian, which makes chains of formulas easy to follow.
"""

import numpy as np
import scipy.sparse as sp

from wisdem.ccblade.rotor import _OUT, _OUT_UNIT, Rotor
from wisdem.commonse import cnumpy
from wisdem.commonse.component import STEP, ExplicitComponent

# names of the inputs of components and of Rotor, in the same units
_NAMES = dict(r="r", chord="chord", theta="theta", precurve="precurve", presweep="presweep", Rhub="Rhub", Rtip="Rtip",
              precone="precone", tilt="tilt", yaw="yaw", hub_height="hub_height", shearExp="shear", precurveTip="precurve_tip",
              presweepTip="presweep_tip", rho="rho", mu="mu")  # fmt: skip
TABLES = ("cl", "cd")  # the moment coefficients only have an influence on the pitching moment Mp


# ---- arrays with derivatives -------------------------------------------------------------
def _scale(w, d):
    """Rows of the sparse matrix d times w."""
    return sp.csr_matrix((d.data * np.repeat(w, np.diff(d.indptr)), d.indices, d.indptr), shape=d.shape)


class Dual:
    """One-dimensional array v with a sparse matrix d of its derivatives, one row per value and one column per input."""

    __array_ufunc__ = None  # array * Dual calls __rmul__

    def __init__(self, v, d):
        self.v, self.d = np.atleast_1d(v), d

    def __len__(self):
        return len(self.v)

    def _pair(self, other):
        """Both with the same length."""
        n = np.size(other.v if isinstance(other, Dual) else other)
        n = len(self) if n == 1 else n
        fit = lambda x: x if len(x) == n else x[np.zeros(n, dtype=int)]
        return fit(self), fit(other) if isinstance(other, Dual) else other

    def __getitem__(self, i):
        i = np.atleast_1d(np.arange(len(self))[i])
        return Dual(self.v[i], self.d[i])

    def __add__(self, other):
        a, b = self._pair(other)
        return Dual(a.v + b.v, a.d + b.d) if isinstance(b, Dual) else Dual(a.v + b, a.d)

    def __mul__(self, other):
        a, b = self._pair(other)
        if isinstance(b, Dual):
            return Dual(a.v * b.v, _scale(b.v, a.d) + _scale(a.v, b.d))
        return Dual(a.v * b, _scale(np.broadcast_to(b, a.v.shape), a.d))

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        return self * (other.map(1 / other.v, -1 / other.v**2) if isinstance(other, Dual) else 1 / other)

    def __rtruediv__(self, other):
        return self.map(1 / self.v, -1 / self.v**2) * other

    def map(self, f, slope):
        """A function of each value, from its values f and derivatives."""
        return Dual(f, _scale(slope, self.d))

    def apply(self, M):
        """Matrix M times this array."""
        M = sp.csr_matrix(M)
        d = M @ self.d
        d.sort_indices()
        return Dual(M @ self.v, d)

    def constant(self, v):
        """An array without derivatives that fits to this one."""
        v = np.atleast_1d(v).astype(float)
        return Dual(v, sp.csr_matrix((len(v), self.d.shape[1])))


def concatenate(parts):
    return Dual(np.concatenate([p.v for p in parts]), sp.vstack([p.d for p in parts], format="csr"))


def choose(which, a, b):
    """a where `which` is true, b elsewhere."""
    n = len(which)
    a, b = (x if len(x) == n else x[np.zeros(n, dtype=int)] for x in (a, b))
    return concatenate((a, b))[np.where(which, np.arange(n), n + np.arange(n))]


def minimum(a, b):
    """Smaller values, with the mean of both derivatives where they are equal, as in cnumpy."""
    a, b = a._pair(b)
    tie = np.abs(a.v - b.v) <= 1e-14 * np.minimum(np.abs(a.v), np.abs(b.v))
    out = choose(a.v < b.v, a, b)
    return choose(tie, 0.5 * (a + b), out) if np.any(tie) else out


def maximum(a, b):
    return -minimum(-a, -b)


def interp(x, xp, fp):
    """np.interp for arrays with derivatives."""
    k = np.clip(np.searchsorted(xp.v, x.v, side="right") - 1, 0, len(xp) - 2)
    left, h = xp[k], xp[k + 1] - xp[k]
    h.v = np.where(h.v == 0, 1.0, h.v)
    y = fp[k] + (fp[k + 1] - fp[k]) * (x - left) / h
    first, last = np.zeros(len(x), dtype=int), np.full(len(x), len(xp) - 1)
    return choose(x.v < xp.v[0], fp[first], choose(x.v > xp.v[-1], fp[last], y))


def pchip_jacobian(x, y, q):
    """Values at q of PCHIP splines through (x, y), and the derivatives in x, y and q.

    y may have several columns, for splines with the same x.  The shapes are (q, columns), (q, columns, x), (q, columns, x)
    and (q, columns).  The complex step method gives them, because the rules for the slopes at the data points have several
    branches.

    The splines have kinks where the data is flat, such as a power curve above rated wind speed, so that the effects of
    single data points do not add up.  Here the slope of one interval changes at a time, by moving all points after it.
    The derivatives are then exact for all changes that keep the flat parts flat, such as another rated power.
    """
    y = np.reshape(y, (len(x), -1))
    n, m = y.shape
    evaluate = lambda x, y, q: cnumpy.PchipInterpolator(x, y)(q)
    one = 1j * STEP * np.eye(n)
    dx = np.stack([evaluate(x + one[i], y, q).imag for i in range(n)], axis=2) / STEP
    after = 1j * STEP * np.tri(n)  # column j moves the points from j on
    columns = (y[:, :, None] + after[:, None, :]).reshape(n, -1)
    dy = evaluate(x, columns, q).imag.reshape(len(q), m, n) / STEP
    dy[:, :, :-1] -= dy[:, :, 1:].copy()
    f = evaluate(x, y, q + 1j * STEP)
    return f.real, dx, dy, f.imag / STEP


def pchip(x, y, q):
    f, dx, dy, dq = pchip_jacobian(x.v, y.v, q.v)
    return Dual(f[:, 0], x.apply(dx[:, 0]).d + y.apply(dy[:, 0]).d + _scale(dq[:, 0], q.d))


class Inputs:
    """The inputs of a component as arrays with derivatives, with one column per entry of any input."""

    def __init__(self, inputs):
        self.values = {k: np.array(inputs[k]) for k in inputs}
        ends = np.cumsum([0] + [v.size for v in self.values.values()])
        self.columns = {k: slice(a, b) for k, a, b in zip(self.values, ends[:-1], ends[1:])}
        self.n = int(ends[-1])

    def __contains__(self, name):
        return name in self.values

    def __getitem__(self, name):
        v = self.values[name].ravel()
        return Dual(v, self.matrix(np.eye(len(v)), name))

    def block(self, y, name):
        """Sparse derivatives of y with respect to one input."""
        return y.d[:, self.columns[name]]

    def matrix(self, dense, *names):
        """Sparse matrix from derivatives with respect to some of the inputs."""
        d = sp.csr_matrix(dense)
        columns = np.concatenate([np.arange(self.n)[self.columns[k]] for k in names])
        d = sp.csr_matrix((d.data, columns[d.indices], d.indptr), shape=(d.shape[0], self.n))
        d.sort_indices()
        return d


# ---- rotor -------------------------------------------------------------------------------
class _Sections(Rotor):
    """Rotor with derivatives for the coefficients at the sections in place of the airfoil tables.

    The last axis of d[of, "cl"] is then the position of the blade.  `weights` leads from there to the entries of the tables.
    """

    def __init__(self, rotor):
        self.__dict__.update(rotor.__dict__)
        self.positions = 1

    def _run(self, *args, **kwargs):
        run = super()._run(*args, **kwargs)
        self.weights = self._sparse_weights(run[4], run[6])
        return run

    def _sparse_weights(self, V, out):
        """Derivatives of a coefficient in its table: a row per case and station, a column per entry of the table."""
        W = np.hypot(V[..., 0], V[..., 1])
        Re, Mach, alpha = self.rho * W * self.chord / self.mu, W / self.sound, out[..., _OUT["alpha"]]
        rows, columns, data, n = [], [], [], len(self.r)
        for i, a in enumerate(self.airfoils):
            w = a.table_weights(alpha[:, i], Re[:, i], Mach[:, i]).reshape(len(W), -1)
            case, entry = np.nonzero(w)
            rows.append(case * n + i)
            columns.append(entry + i * w.shape[1])
            data.append(w[case, entry])
        rows, columns, data = map(np.concatenate, (rows, columns, data))
        return sp.csr_matrix((data, (rows, columns)), shape=(W.size, n * w.shape[1]))

    def _table_weights(self, V, out):
        """Ones that keep the positions of the blade apart."""
        m, n = V.shape[:2]
        w = np.zeros((m, n, self.positions, 1, 1))
        w[np.arange(m), :, np.arange(m) % self.positions] = 1.0
        return w

    def _section_derivatives(self, names, chain, JV, J, per_station, design=False):
        d = super()._section_derivatives(names, chain, JV, J, per_station, design)
        if design:  # design_twist takes the mean over the cases, which are the positions of the blade
            local, m, n = self._local(J, JV, [_OUT["twist"]]), *J.shape[:2]
            for t in TABLES:
                x = np.zeros((m, n, m))
                x[np.arange(m), :, np.arange(m)] = local["d" + t][:, :, 0] * _OUT_UNIT["twist"]
                d["twist", t] = x
        return d


class RotorDerivatives:
    """Results of a CCBlade object with the derivatives for the inputs of a component.

    Parameters
    ----------
    ccblade : CCBlade
    x : Inputs
    theta : Dual, optional
        twist (deg), if it is not the input of the component with that name
    """

    def __init__(self, ccblade, x, theta=None):
        self.rotor, self.x = _Sections(ccblade.rotor), x
        self.theta = x["theta"] if theta is None and "theta" in x else theta
        self.names = [k for k in _NAMES if k in x and k != "theta"]

    def _collect(self, d, of, rows, cases, tables):
        """Jacobian from the derivatives d of the core for the results `of`, with `rows` values each.

        cases are the operating conditions by name, and tables a function for the sensitivity to section coefficients.
        """
        stack = lambda wrt: np.concatenate([np.reshape(d[k, wrt], (rows, -1)) for k in of])
        J = self.x.matrix(np.hstack([stack(_NAMES[k]) for k in self.names]), *self.names)
        if self.theta is not None and (of[0], "theta") in d:
            J = J + self.theta.apply(stack("theta")).d
        for wrt, value in cases.items():
            repeated = value.d[np.tile(np.repeat(np.arange(len(value)), rows // len(value)), len(of))]
            J = J + _scale(stack(wrt).ravel(), repeated)
        for t in TABLES + (("cm",) if "Mp" in of else ()):
            S = sp.vstack([tables(d[k, t]) for k in of], format="csr") @ self.rotor.weights
            first = self.x.columns["airfoils_" + t].start
            S = sp.csr_matrix((S.data, S.indices + first, S.indptr), shape=(S.shape[0], self.x.n))
            S.sort_indices()
            J = J + S
        return J

    def _split(self, res, of, rows, J):
        return {k: Dual(np.ravel(res[k]), J[i * rows : (i + 1) * rows]) for i, k in enumerate(of)}

    def evaluate(self, U, Omega, pitch, of, coefficients=False):
        """Rotor.evaluate for the results `of`.  U, Omega and pitch have the same length."""
        rotor, m, n = self.rotor, len(U), len(self.rotor.r)
        ns = rotor.positions = len(rotor.sectors())
        res = rotor.evaluate(U.v, Omega.v, pitch.v, coefficients=coefficients, derivatives=True, table_derivatives=True)

        def tables(S):  # (cases, stations, positions)
            S = np.reshape(S, (m, n, ns)).transpose(0, 2, 1).ravel()
            return sp.csr_matrix((S, np.arange(S.size), np.arange(0, S.size + 1, ns * n)), shape=(m, S.size))

        J = self._collect(res.d, of, m, dict(U=U, Omega=Omega, pitch=pitch), tables)
        return self._split(res, of, m, J)

    def loads(self, U, Omega, pitch, azimuth, of):
        """Rotor.loads for the results `of`, with the values of all stations for the first case, the second, ..."""
        rotor, m, n = self.rotor, len(U), len(self.rotor.r)
        rotor.positions = 1
        res = rotor.loads(U.v, Omega.v, pitch.v, np.full(m, azimuth.v), derivatives=True, table_derivatives=True)
        tables = lambda S: sp.diags(np.einsum("cii->ci", np.reshape(S, (m, n, n))).ravel())
        J = self._collect(res.d, of, m * n, dict(U=U, Omega=Omega, pitch=pitch, azimuth=azimuth), tables)
        return self._split(res, of, m * n, J)

    def design_twist(self, U, Omega, pitch, alpha, max_twist):
        """Rotor.design_twist for angles of attack alpha (deg)."""
        rotor, n = self.rotor, len(self.rotor.r)
        res = rotor.design_twist(U.v[0], Omega.v[0], pitch.v[0], alpha=alpha.v, max_twist=max_twist, derivatives=True)

        def tables(S):  # (stations, positions)
            m = S.shape[1]
            columns = np.arange(m) * n + np.arange(n)[:, None]
            return sp.csr_matrix((S.ravel(), columns.ravel(), np.arange(0, m * n + 1, m)), shape=(n, m * n))

        J = self._collect(res.d, ["theta"], n, dict(U=U, Omega=Omega, pitch=pitch), tables)
        return Dual(res.theta, J + alpha.apply(res.d["theta", "alpha"]).d)


# ---- components --------------------------------------------------------------------------
class SparseJacobianComponent(ExplicitComponent):
    """Component with an analytic Jacobian that is kept as a sparse matrix and only used in products with vectors.

    This is for components with airfoil tables, where most derivatives are zero but the others are at places that change
    with the operating point.  The fixed patterns of declare_partials would need all entries of the tables for every
    output.  The Jacobian is made once for every set of inputs, and then forward and reverse products are cheap.
    """

    def derivatives(self, inputs, discrete_inputs):
        """The outputs as a dictionary of `Dual`, for `Inputs`(inputs).  Outputs that are left out have no derivatives."""
        raise NotImplementedError

    def _sparse_jacobian(self, inputs, discrete_inputs):
        point = np.concatenate([inputs[k].ravel() for k in inputs])
        discrete = repr(sorted(dict(discrete_inputs or {}).items()))
        kept = getattr(self, "_kept", None)
        if kept is None or kept[0] != discrete or not np.array_equal(kept[1], point):
            results = self.derivatives(inputs, discrete_inputs)
            J = sp.vstack([y.d for y in results.values()], format="csr")
            ends = np.cumsum([0] + [len(y) for y in results.values()])
            rows = {k: slice(a, b) for k, a, b in zip(results, ends[:-1], ends[1:])}
            kept = self._kept = discrete, point, J, rows, Inputs(inputs).columns
        return kept[2:]

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode, discrete_inputs=None):
        J, rows, columns = self._sparse_jacobian(inputs, discrete_inputs)
        if mode == "fwd":
            v = np.zeros(J.shape[1])
            for k in d_inputs:
                v[columns[k]] = d_inputs[k].ravel()
            y = J @ v
            for k in d_outputs:
                if k in rows:
                    d_outputs[k] += y[rows[k]].reshape(d_outputs[k].shape)
        else:
            y = np.zeros(J.shape[0])
            for k in d_outputs:
                if k in rows:
                    y[rows[k]] = d_outputs[k].ravel()
            v = y @ J
            for k in d_inputs:
                d_inputs[k] += v[columns[k]].reshape(d_inputs[k].shape)
