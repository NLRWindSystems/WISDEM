"""NumPy for code that has to work with the complex step method.

Use it as ``import wisdem.commonse.cnumpy as np``.  It is NumPy, except that

- functions that NumPy only has for real numbers (interp, radians, arctan2, ...) also take complex ones,
- functions that are not analytic in NumPy (abs, linalg.norm, sqrt of negative numbers, ...) are continued from the real
  axis: abs(-1 + 1e-30j) is 1 - 1e-30j and not 1,
- where abs, minimum and maximum have a kink, the derivative is the mean of both sides, as in central differences,
- rounding functions return real numbers, because their derivative is zero,
- argmin, argmax, argsort, searchsorted and unique only look at the real parts,
- while derivatives are computed (see complex_step), arrays made by zeros, ones, empty, eye and full are complex, so that
  complex numbers can be stored in them.

With real numbers all functions give exactly what NumPy gives.  Operators and methods of arrays are not affected:
``x.max()``, ``x < y`` and ``np.maximum`` go by the real parts, but the built-in functions ``abs``, ``float`` and
``math.*`` must not be used.
"""

import contextlib

import numpy as _np
import scipy.interpolate as _interpolate
from numpy import *  # noqa: F401,F403

_iscomplex = _np.iscomplexobj
_active = [False]


def __getattr__(name):  # everything that is not defined here
    return getattr(_np, name)


@contextlib.contextmanager
def complex_step():
    """New arrays are complex inside of this context."""
    before, _active[0] = _active[0], True
    try:
        yield
    finally:
        _active[0] = before


# ---- new arrays --------------------------------------------------------------------------
def _dtype(dtype):
    return complex if _active[0] and dtype in (None, float, _np.float64) else dtype


def zeros(shape, dtype=float, **kwargs):
    return _np.zeros(shape, _dtype(dtype), **kwargs)


def ones(shape, dtype=float, **kwargs):
    return _np.ones(shape, _dtype(dtype), **kwargs)


def empty(shape, dtype=float, **kwargs):
    return _np.empty(shape, _dtype(dtype), **kwargs)


def eye(N, M=None, k=0, dtype=float, **kwargs):
    return _np.eye(N, M, k, _dtype(dtype), **kwargs)


def full(shape, fill_value, dtype=None, **kwargs):
    dtype = _np.asarray(fill_value).dtype if dtype is None else dtype
    return _np.full(shape, fill_value, _dtype(dtype), **kwargs)


def _like(function):
    def like(a, *args, dtype=None, **kwargs):
        dtype = _np.asarray(a).dtype if dtype is None else dtype
        return function(a, *args, dtype=_dtype(dtype), **kwargs)

    return like


zeros_like, ones_like, empty_like, full_like = map(_like, (_np.zeros_like, _np.ones_like, _np.empty_like, _np.full_like))


# ---- continued from the real axis ------------------------------------------------------------
def absolute(x, *args, **kwargs):
    if not _iscomplex(x):
        return _np.abs(x, *args, **kwargs)
    x = _np.asarray(x)
    return _np.where(x.real < 0, -x, _np.where(x.real > 0, x, 0.0))[()]


abs = fabs = absolute


def sign(x):
    return _np.sign(_np.real(x))


def _tie(function):
    def f(x, y):
        z = function(x, y)
        if not _iscomplex(z):
            return z
        x, y = _np.asarray(x), _np.asarray(y)
        tie = _np.abs(x.real - y.real) <= 1e-14 * _np.minimum(_np.abs(x.real), _np.abs(y.real))  # equal except for rounding
        # the real part stays exactly within the limit, so that arccos(minimum(x, 1)) is never outside of its domain
        return _np.where(tie, z.real + 0.5j * (x.imag + y.imag), z)[()]

    return f


minimum, maximum = _tie(_np.minimum), _tie(_np.maximum)


def _rounding(function):
    return lambda x, *args, **kwargs: function(_np.real(x), *args, **kwargs)


def searchsorted(a, v, *args, **kwargs):
    return _np.searchsorted(_np.real(a), _np.real(v), *args, **kwargs)


# positions must not depend on the imaginary parts when values are equal
argmin, argmax, argsort = (_rounding(f) for f in (_np.argmin, _np.argmax, _np.argsort))


def unique(x, return_index=False, return_inverse=False, return_counts=False, axis=None):
    options = dict(return_inverse=return_inverse, return_counts=return_counts, axis=axis)
    if not _iscomplex(x):
        return _np.unique(x, return_index=return_index, **options)
    if axis not in (None, 0):
        raise NotImplementedError("unique of complex numbers with axis={}".format(axis))
    x = _np.ravel(x) if axis is None else _np.asarray(x)
    _, index, *more = _np.unique(x.real, return_index=True, **options)
    out = [x[index]] + ([index] if return_index else []) + more
    return tuple(out) if len(out) > 1 else out[0]


def _domain(function, valid):
    def f(x, *args, **kwargs):
        if not _iscomplex(x):
            return function(x, *args, **kwargs)
        x = _np.asarray(x)
        return _np.where(valid(x.real), function(x, *args, **kwargs), _np.nan)[()]

    return f


log, log10, log2 = (_domain(f, lambda r: r >= 0) for f in (_np.log, _np.log10, _np.log2))
arcsin, arccos = (_domain(f, lambda r: _np.abs(r) <= 1) for f in (_np.arcsin, _np.arccos))


def sqrt(x, *args, **kwargs):
    if not _iscomplex(x):
        return _np.sqrt(x, *args, **kwargs)
    x = _np.asarray(x)
    r = x.real
    r = _np.where((r < 0) & (r > -1e-30), 0.0, r)  # squares of the step are left of a sum of squares that is zero
    root = _np.sqrt(r)  # nan for negative numbers
    slope = _np.where(x.imag == 0, 0.0, x.imag / (2 * _np.where(r > 0, root, _np.nan)))  # no derivative at zero
    return (root + 1j * slope)[()]


def hypot(x, y):
    return sqrt(x * x + y * y) if _iscomplex(x) or _iscomplex(y) else _np.hypot(x, y)


def cbrt(x):
    if not _iscomplex(x):
        return _np.cbrt(x)
    root = _np.cbrt(_np.real(x))
    return root + 1j * _np.imag(x) / (3 * root**2)


def arctan2(y, x, *args, **kwargs):
    if not (_iscomplex(x) or _iscomplex(y)):
        return _np.arctan2(y, x, *args, **kwargs)
    a, b, p, q = _np.real(y), _np.imag(y), _np.real(x), _np.imag(x)
    r2 = a * a + p * p
    return _np.arctan2(a, p) + 1j * (p * b - a * q) / _np.where(r2 == 0, 1.0, r2)


def _scaled(function, factor):
    return lambda x, *args, **kwargs: _np.asarray(x)[()] * factor if _iscomplex(x) else function(x, *args, **kwargs)


radians, deg2rad = _scaled(_np.radians, _np.pi / 180), _scaled(_np.deg2rad, _np.pi / 180)
degrees, rad2deg = _scaled(_np.degrees, 180 / _np.pi), _scaled(_np.rad2deg, 180 / _np.pi)



ceil, floor, rint, trunc, fix, round, around = map(
    _rounding, (_np.ceil, _np.floor, _np.rint, _np.trunc, _np.fix, _np.round, _np.around)
)


def interp(x, xp, fp, left=None, right=None, period=None):
    if not (_iscomplex(x) or _iscomplex(xp) or _iscomplex(fp)):
        return _np.interp(x, xp, fp, left, right, period)
    if period is not None:
        raise NotImplementedError("interp with a period and complex numbers")
    x, xp, fp = _np.asarray(x), _np.asarray(xp), _np.asarray(fp)
    if len(xp) == 1:
        return _np.full(x.shape, fp[0])[()]
    k = _np.clip(_np.searchsorted(xp.real, x.real, side="right") - 1, 0, len(xp) - 2)
    dx = xp[k + 1] - xp[k]
    y = fp[k] + (fp[k + 1] - fp[k]) * (x - xp[k]) / _np.where(dx == 0, 1.0, dx)
    y = _np.where(x.real < xp[0].real, fp[0] if left is None else left, y)
    return _np.where(x.real > xp[-1].real, fp[-1] if right is None else right, y)[()]


def scalar(x):
    """The number in an array with one element; replaces float(x)."""
    x = _np.asarray(x).ravel()
    if x.size != 1:
        raise ValueError("one number expected, got {}".format(x.size))
    return x[0] if _iscomplex(x) else float(x[0])


class _LinAlg:
    def __getattr__(self, name):
        return getattr(_np.linalg, name)

    @staticmethod
    def norm(x, ord=None, axis=None, keepdims=False):
        if not _iscomplex(x):
            return _np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)
        if ord not in (None, 2):
            raise NotImplementedError("norm of complex numbers with ord={}".format(ord))
        return sqrt(_np.sum(_np.asarray(x) ** 2, axis=axis, keepdims=keepdims))


linalg = _LinAlg()


# ---- SciPy -------------------------------------------------------------------------------
class PchipInterpolator:
    """scipy.interpolate.PchipInterpolator that takes complex numbers, along the first axis."""

    def __init__(self, x, y, axis=0, extrapolate=None):
        self.complex = _iscomplex(x) or _iscomplex(y)
        self.x, self.y = _np.asarray(x), _np.asarray(y)
        self.extrapolate = extrapolate is not False
        self._real = _interpolate.PchipInterpolator(self.x.real, self.y.real, axis=axis, extrapolate=extrapolate)
        if self.complex:
            if axis != 0:
                raise NotImplementedError("complex numbers with axis != 0")
            self.slope = self._slopes()

    def _slopes(self):
        """Slopes at the data points.

        They have kinks where the data is flat, which is common for constant initial designs.  The derivative is the mean
        of those in the direction of the complex step and against it.
        """
        ahead, back = self._rules(self.x, self.y), self._rules(_np.conj(self.x), _np.conj(self.y))
        return 0.5 * (ahead + _np.conj(back))

    @staticmethod
    def _rules(x, y):
        """Slopes by the rules of SciPy, applied to the imaginary parts where the data is flat."""
        h = _np.diff(x).reshape((-1,) + (1,) * (y.ndim - 1))
        m = _np.diff(y, axis=0) / h
        if len(x) == 2:
            return _np.concatenate((m, m))
        noise = 1e-14 * _np.max(_np.abs(y.real), axis=0) / h.real
        m = _np.where(_np.abs(m.real) <= noise, 1j * m.imag, m)
        flat = lambda z: _np.abs(z.real) <= _np.abs(z.imag)  # only products of imaginary parts are left in the real part
        first = lambda z: _np.where(flat(z), z.imag, z.real)
        d = _np.zeros(y.shape, dtype=complex)
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = _np.sign(first(m[:-1])) * _np.sign(first(m[1:])) > 0
        with _np.errstate(divide="ignore", invalid="ignore"):
            d[1:-1] = _np.where(same, (w1 + w2) / (w1 / m[:-1] + w2 / m[1:]), 0.0)

        def end(h0, h1, m0, m1):
            s = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
            large = _np.where(flat(s) & flat(m0), _np.abs(s.imag) > 3 * _np.abs(m0.imag), _np.abs(s.real) > 3 * _np.abs(m0.real))
            steep = (_np.sign(first(m0)) != _np.sign(first(m1))) & large
            return _np.where(_np.sign(first(s)) != _np.sign(first(m0)), 0.0, _np.where(steep, 3 * m0, s))

        d[0], d[-1] = end(h[0], h[1], m[0], m[1]), end(h[-1], h[-2], m[-1], m[-2])
        return d

    def _evaluate(self, x, order):
        x = _np.asarray(x)
        if not self.complex:
            f = self._real if order == 0 else self._real.derivative(order)
            if not _iscomplex(x):
                return f(x)
            slope = self._real.derivative(order + 1)(x.real)
            return f(x.real) + 1j * x.imag.reshape(x.shape + (1,) * (slope.ndim - x.ndim)) * slope
        k = _np.clip(_np.searchsorted(self.x.real, x.real, side="right") - 1, 0, len(self.x) - 2)
        shape = x.shape + (1,) * (self.y.ndim - 1)
        h, s = (self.x[k + 1] - self.x[k]).reshape(shape), (x - self.x[k]).reshape(shape)
        a, b, y = self.slope[k], self.slope[k + 1], self.y[k]
        m = (self.y[k + 1] - y) / h
        c2, c3 = (3 * m - 2 * a - b) / h, (a + b - 2 * m) / h**2
        if order == 0:
            out = y + s * (a + s * (c2 + s * c3))
        elif order == 1:
            out = a + s * (2 * c2 + 3 * s * c3)
        else:
            raise NotImplementedError("second derivatives with complex numbers")
        if not self.extrapolate:
            outside = (x.real < self.x[0].real) | (x.real > self.x[-1].real)
            out = _np.where(outside.reshape(shape), _np.nan, out)
        return out[()]

    def __call__(self, x):
        return self._evaluate(x, 0)

    def derivative(self):
        return lambda x: self._evaluate(x, 1)


def linear_in_y(make):
    """Interpolants that are linear in the data y, such as splines, for complex y: call as linear_in_y(CubicSpline)(x, y)."""

    def build(x, y, *args, **kwargs):
        x, y = _np.asarray(x), _np.asarray(y)
        if _iscomplex(x) and _np.any(x.imag):
            raise NotImplementedError("complex coordinates of the data points")
        re = make(x.real, y.real, *args, **kwargs)
        im = make(x.real, y.imag, *args, **kwargs) if _iscomplex(y) else None

        def f(q):
            if _iscomplex(q) and _np.any(_np.imag(q)):
                raise NotImplementedError("complex points of evaluation")
            q = _np.real(q)
            return re(q) if im is None else re(q) + 1j * im(q)

        return f

    return build
