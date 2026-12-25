"""Smooth airfoil data for the rotor analysis."""

import numpy as np
from scipy.interpolate import Akima1DInterpolator, RectBivariateSpline

from . import _core
from .Polar import Polar, PolarSet, unsteady_coefficients

SMOOTHING = (0.01, 0.001, 0.0001)  # cl, cd, cm


def _array(x):
    """Contiguous array of doubles, or of complex numbers for derivatives by complex step."""
    return np.ascontiguousarray(x, dtype=complex if np.iscomplexobj(x) else float)


def _slope_matrix(x):
    """Node slopes of the parabola through three neighbours, as a matrix on the node values."""
    n = len(x)
    S = np.zeros((n, n))
    if n == 2:
        S[:] = np.array([-1.0, 1.0]) / (x[1] - x[0])
        return S
    for k in range(n):
        i = np.arange(3) + min(max(k - 1, 0), n - 3)
        a, b, c = x[i]
        S[k, i] = ((2 * x[k] - b - c) / ((a - b) * (a - c)), (2 * x[k] - a - c) / ((b - a) * (b - c)),
                   (2 * x[k] - a - b) / ((c - a) * (c - b)))
    return S


class Airfoil:
    """cl, cd and cm as smooth functions of angle of attack, Reynolds number and Mach number.

    Parameters
    ----------
    alpha : array_like (deg)
        increasing angles of attack.  Outside of them the end values are used, so the data should cover -180 to 180.
    cl, cd, cm : array_like
        tables of shape (alpha,), (alpha, Re) or (alpha, Re, Mach).  cm is optional.
    Re, Mach : array_like, optional
        Reynolds and Mach numbers of the tables
    fit : str
        how curves over the angle of attack are made:

        - "smooth": cubic spline with a small amount of smoothing, which avoids several solutions of the
          momentum equations.  Same as WISDEM.
        - "akima": through all points, as CCBlade.jl
        - "local": through all points, with node slopes from three neighbours.  Linear in the data, and the
          only choice with derivatives with respect to the tables.
    smoothing : tuple
        allowed sums of squared differences in cl, cd and cm for fit="smooth"
    log_Re : bool
        interpolate over the logarithm of the Reynolds number
    radians : bool
        unit of alpha

    Between Reynolds and Mach numbers a local cubic is used, and the nearest table outside of them.
    """

    def __init__(self, alpha, cl, cd, cm=None, Re=None, Mach=None, fit="smooth", smoothing=SMOOTHING, log_Re=True, radians=False):
        a = _array(alpha).ravel()
        self.alpha = a.copy() if radians else np.radians(a)
        self.Re = np.array([1e6]) if Re is None or np.size(Re) == 0 else _array(Re).ravel()
        self.Mach = np.array([0.0]) if Mach is None or np.size(Mach) == 0 else _array(Mach).ravel()
        if len(self.alpha) < 2:
            raise ValueError("at least two angles of attack are needed")
        for name, x in (("alpha", self.alpha), ("Re", self.Re), ("Mach", self.Mach)):
            if not np.all(np.diff(x) > 0):
                raise ValueError("{} must be increasing without repeated values".format(name))
        shape = (len(self.alpha), len(self.Re), len(self.Mach))
        self.has_cm = cm is not None and np.size(cm) > 0
        self.cl, self.cd, self.cm = (_array(y).reshape(shape) for y in (cl, cd, cm if self.has_cm else np.zeros(shape)))
        if not all(np.all(np.isfinite(y)) for y in (self.cl, self.cd, self.cm)):
            raise ValueError("the tables contain values that are not finite")
        self.fit, self.smoothing, self.log_Re = fit, tuple(smoothing), log_Re
        # imaginary parts come from complex step; the smoothing and Akima fits are not analytic functions of the data
        imaginary = [y.imag for y in (self.cl, self.cd, self.cm)] if any(map(np.iscomplexobj, (self.cl, self.cd, self.cm))) else []
        self.cl, self.cd, self.cm = self.cl.real.copy(), self.cd.real.copy(), self.cm.real.copy()
        if not any(np.any(y) for y in imaginary):
            imaginary = []
        elif fit != "local":
            raise ValueError("complex step through airfoil tables needs fit='local'")

        tables = (self.cl, self.cd, self.cm)
        if fit == "local":
            nodes, self._slopes = [self.alpha] * 3, _slope_matrix(self.alpha)
            values = tables
            slopes = [np.tensordot(self._slopes, y, 1) for y in tables]
        elif fit == "akima":
            nodes, values = [self.alpha] * 3, tables
            slopes = [Akima1DInterpolator(self.alpha, y, axis=0).derivative()(self.alpha) if len(self.alpha) > 2
                      else np.tensordot(_slope_matrix(self.alpha), y, 1) for y in tables]
            slopes = [np.nan_to_num(s) for s in slopes]
        elif fit == "smooth":
            nodes, values, slopes = zip(*[self._smooth(y, s) for y, s in zip(tables, self.smoothing)])
        else:
            raise ValueError("fit must be 'smooth', 'akima' or 'local'")
        # a cubic spline is the same curve on a finer set of nodes, so the three tables can share one
        self._nodes = nodes[0] if fit != "smooth" else np.unique(np.concatenate(nodes))
        if fit == "smooth":
            values, slopes = zip(*[self._smooth(y, s, self._nodes)[1:] for y, s in zip(tables, self.smoothing)])
        flat = [_array(np.moveaxis(v, 0, -1)).ravel() for v in (*values, *slopes)]
        self._lift_alpha = np.radians(np.linspace(-2.0, 5.0, 20))
        self._core_args = (_array(self._nodes), self.Re, self.Mach, log_Re, flat[:3], flat[3:])
        self._core = _core.AirfoilData(*self._core_args, 0.0, 0.0)
        # straight line through the lift curve near zero angle of attack
        x = self._lift_alpha
        self._lift_line = np.linalg.pinv(np.column_stack((x, np.ones_like(x))))
        slope, c0 = self._lift_line @ self.evaluate(x, *self._reference())[0]
        self.lift_slope, self.alpha0 = float(slope), float(-c0 / slope) if abs(slope) > 1e-6 else 0.0
        self._core = _core.AirfoilData(*self._core_args, self.lift_slope, self.alpha0)
        if imaginary:
            flat = lambda y: _array(np.moveaxis(y, 0, -1)).ravel()
            values, slopes = [flat(y) for y in imaginary], [flat(np.tensordot(self._slopes, y, 1)) for y in imaginary]
            self._core.set_imaginary(values, slopes, 0.0, 0.0)
            slope, c0 = self._lift_line @ self.evaluate(x + 0j, *self._reference())[0]
            if self.alpha0 or abs(self.lift_slope) > 1e-6:
                self._core.set_imaginary(values, slopes, slope.imag, (-c0 / slope).imag)

    def _reference(self):
        return self.Re[len(self.Re) // 2], self.Mach[0]

    def _smooth(self, y, s, nodes=None):
        """Nodes, values and slopes of the smoothing spline."""
        if len(self.alpha) == 2:  # straight lines
            return self.alpha, y, np.tensordot(_slope_matrix(self.alpha), y, 1)
        Re = self.Re if len(self.Re) > 1 else np.array([1e1, 1e15])
        out = []
        for j in range(y.shape[2]):
            z = y[:, :, j] if len(self.Re) > 1 else np.repeat(y[:, :, j], 2, axis=1)
            f = RectBivariateSpline(self.alpha, Re, z, kx=min(len(self.alpha) - 1, 3), ky=min(len(Re) - 1, 3), s=s)
            out.append((f, np.unique(f.get_knots()[0])))
        if nodes is None:
            nodes = np.unique(np.concatenate([k for _, k in out]))
        v = np.stack([f(nodes, self.Re) for f, _ in out], axis=2)
        d = np.stack([f(nodes, self.Re, dx=1) for f, _ in out], axis=2)
        return nodes, v, d

    def __reduce__(self):
        return _rebuild, (self.alpha, self.cl, self.cd, self.cm if self.has_cm else None, self.Re, self.Mach, self.fit,
                          self.smoothing, self.log_Re)

    def __repr__(self):
        return "<Airfoil: {} angles of attack, {} Reynolds numbers, {} Mach numbers, fit={!r}>".format(*self.cl.shape, self.fit)

    # ---- other ways to make one ------------------------------------------------
    @classmethod
    def from_polar(cls, polar, **options):
        """From a `Polar`, a `PolarSet` or a list of polars at different Reynolds numbers."""
        polars = polar if isinstance(polar, PolarSet) else PolarSet([polar] if isinstance(polar, Polar) else polar)
        alpha, Re, cl, cd, cm = polars.grid()
        known = polars[0].Re is not None and not np.isnan(polars[0].Re)
        if len(polars) > 1 and not known:
            raise ValueError("several polars need Reynolds numbers")
        return cls(alpha, cl, cd, cm, Re=Re if known else None, radians=polars[0]._radians, **options)

    @classmethod
    def from_file(cls, *filenames, Mach=None, **options):
        """From polar files, see `read_polar`.

        Several files are tables at different Reynolds numbers, or, with `Mach` as a list of numbers, a list of
        files for every Mach number.
        """
        if Mach is not None:
            groups = [[names] if isinstance(names, str) else list(names) for names in filenames]
            parts = [cls.from_file(*names, **options) for names in groups]
            if any(p.cl.shape != parts[0].cl.shape or not np.allclose(p.alpha, parts[0].alpha) for p in parts):
                raise ValueError("all Mach numbers need the same angles of attack and Reynolds numbers")
            cl, cd, cm = (np.concatenate([getattr(p, n) for p in parts], axis=2) for n in ("cl", "cd", "cm"))
            return cls(parts[0].alpha, cl, cd, cm if parts[0].has_cm else None, Re=parts[0].Re, Mach=Mach,
                       radians=True, **options)
        try:
            polars = PolarSet.from_aerodyn(filenames[0]).polars if len(filenames) == 1 else None
        except (ValueError, IndexError):
            polars = None
        if polars is None:
            polars = [Polar(name) for name in filenames]
        return cls.from_polar(polars if len(polars) > 1 else polars[0], **options)

    @classmethod
    def from_function(cls, function, alpha=None, Re=None, Mach=None, fit="local", **options):
        """Sample `function(alpha, Re, Mach) -> cl, cd[, cm]` with alpha in radians.

        alpha : array_like (deg), by default every degree from -180 to 180
        """
        alpha = np.linspace(-180.0, 180.0, 361) if alpha is None else np.asarray(alpha, dtype=float)
        Res, Machs = [1e6] if Re is None else Re, [0.0] if Mach is None else Mach
        y = np.array([[[function(a, R, M) for M in Machs] for R in Res] for a in np.radians(alpha)], dtype=float)
        return cls(alpha, y[..., 0], y[..., 1], y[..., 2] if y.shape[3] > 2 else None, Re=Re, Mach=Mach, fit=fit, **options)

    @classmethod
    def simple(cls, lift_slope, alpha0, cl_max, cl_min, cd0, cd2, **options):
        """cl = lift_slope (alpha - alpha0) between cl_min and cl_max; cd = cd0 + cd2 cl^2.  Units are 1/rad and rad."""
        def f(a, Re, Mach):
            cl = min(max(lift_slope * (a - alpha0), cl_min), cl_max)
            return cl, cd0 + cd2 * cl * cl
        return cls.from_function(f, alpha=np.linspace(-180.0, 180.0, 1441), **options)

    @classmethod
    def constant(cls, cl, cd, cm=0.0):
        """The same coefficients at all angles, such as a cylinder."""
        return cls([-180.0, 180.0], [cl] * 2, [cd] * 2, [cm] * 2)

    # ---- values ------------------------------------------------------------------
    def evaluate(self, alpha, Re=1e6, Mach=0.0, derivatives=False):
        """cl, cd, cm at angles of attack in radians.

        Returns an array of shape (3, ...).  With derivatives also an array of shape (3, 3, ...) with the
        derivatives of cl, cd, cm (first axis) with respect to alpha, Re, Mach (second axis).
        """
        a, R, M = np.broadcast_arrays(alpha, Re, Mach)
        if any(map(np.iscomplexobj, (a, R, M))):
            if derivatives:
                raise ValueError("no derivatives for complex input")
            v = self._core.evaluate_complex(*(np.ascontiguousarray(x, dtype=complex).ravel() for x in (a, R, M)))
            return v.T.reshape((3,) + a.shape)
        v, d = self._core.evaluate(_array(a).ravel(), _array(R).ravel(), _array(M).ravel())
        v = v.T.reshape((3,) + a.shape)
        return (v, np.moveaxis(d, 0, -1).reshape((3, 3) + a.shape)) if derivatives else v

    def table_weights(self, alpha, Re, Mach):
        """Derivatives of a coefficient with respect to its own table, shape (points, alpha, Re, Mach)."""
        if self.fit != "local":
            raise ValueError("derivatives with respect to airfoil tables need Airfoil(..., fit='local')")
        a, R, M = (_array(x).ravel() for x in np.broadcast_arrays(alpha, Re, Mach))
        x, n = self.alpha, len(self.alpha)
        a = np.clip(a - 2 * np.pi * np.round(a / (2 * np.pi)), x[0], x[-1])
        i = np.clip(np.searchsorted(x, a, side="right") - 1, 0, n - 2)
        h = x[i + 1] - x[i]
        t = (a - x[i]) / h
        w = ((h * t * (1 - t) ** 2)[:, None] * self._slopes[i] + (h * t * t * (t - 1))[:, None] * self._slopes[i + 1])
        at = np.arange(len(a))
        w[at, i] += (1 + 2 * t) * (1 - t) ** 2
        w[at, i + 1] += t * t * (3 - 2 * t)
        u, v = self._core.axis_weights(R, M)
        return np.einsum("pa,pr,pm->parm", w, u, v)

    def _lift_line_weights(self):
        """Derivatives of lift_slope and alpha0 with respect to the cl table."""
        w = np.tensordot(self._lift_line, self.table_weights(self._lift_alpha, *self._reference()), 1)
        m = self.lift_slope
        return (w[0], -w[1] / m - self.alpha0 / m * w[0]) if abs(m) > 1e-6 else (w[0], 0 * w[0])

    # ---- design points -------------------------------------------------------------
    def _range(self, Re, Mach):
        alpha = np.radians(np.linspace(-20.0, 40.0, 201))
        return (alpha, *self.evaluate(alpha, Re, Mach)[:2])

    def max_efficiency(self, Re=1e6, Mach=0.0):
        """Largest cl / cd between -20 and 40 deg: efficiency, alpha (rad), cl, cd.  alpha is 0 for sections without lift."""
        alpha, cl, cd = self._range(Re, Mach)
        if np.max(cl) < 1e-3:
            i, alpha, (cl, cd) = 0, np.zeros(1), self.evaluate(np.zeros(1), Re, Mach)[:2]
        else:
            i = int(np.argmax(cl / cd))
        return cl[i] / cd[i], alpha[i], cl[i], cd[i]

    def away_from_stall(self, margin, Re=1e6, Mach=0.0):
        """Point `margin` degrees below maximum lift: efficiency, alpha (rad), cl, cd."""
        alpha, cl, _ = self._range(Re, Mach)
        a = 0.0 if np.max(cl) < 1e-3 else alpha[int(np.argmax(cl))] - np.radians(margin)
        cl, cd = self.evaluate(a, Re, Mach)[:2]
        return float(cl / cd), a, float(cl), float(cd)

    def separation_angle(self):
        """Angle of attack (rad) at which trailing edge separation begins, estimated from the drag curve."""
        u = unsteady_coefficients(np.degrees(self.alpha), self.cl[:, 0, 0], self.cd[:, 0, 0], self.cm[:, 0, 0])
        return float(np.radians(u["alpha1"]))


def _rebuild(alpha, cl, cd, cm, Re, Mach, fit, smoothing, log_Re):
    return Airfoil(alpha, cl, cd, cm, Re=Re, Mach=Mach, fit=fit, smoothing=smoothing, log_Re=log_Re, radians=True)
