"""Roots and minima that carry the imaginary parts of the complex step method.

The solvers of SciPy only take real numbers.  Here the equation is solved with the real parts, and the derivative of the
solution follows from the implicit function theorem: if f(x, p) = 0, then dx = -(df/dp dp) / (df/dx).  With complex
parameters inside of f, df/dp dp is the imaginary part of f at the solution.
"""

import numpy as np
import scipy.optimize as _optimize


def _slope(f, x, h):
    """df/dx of the real part of f, element by element."""
    return (np.real(f(x + h)) - np.real(f(x - h))) / (2 * h)


def _add_derivative(f, x, h):
    """The solution x with the imaginary part that keeps f at zero."""
    y = f(x)
    if not np.iscomplexobj(y) or not np.any(np.imag(y)):
        return x
    slope = _slope(f, x, h)
    return x - 1j * np.imag(y) / np.where(slope == 0, np.inf, slope)


def brentq(f, a, b, args=(), **kwargs):
    """scipy.optimize.brentq for a function with complex values."""
    a, b = np.real(a), np.real(b)
    g = (lambda x: f(x, *args)) if args else f
    x = _optimize.brentq(lambda x: float(np.real(np.asarray(g(x)).item())), a, b, **kwargs)
    x = _add_derivative(lambda q: np.asarray(g(q)).item(), x, 1e-6 * max(abs(x), 1e-3 * abs(b - a)))
    return np.complex128(x) if np.iscomplexobj(x) else float(x)


def newton(f, x0, iterations=30, tol=1e-12):
    """Roots of independent equations, one per element of the array x, by Newton's method with step halving.

    f should be of the order of one.  Elements without a root keep the best value that was found, with a derivative of zero.
    """
    x = np.array(np.real(x0), dtype=float)
    scale = np.maximum(np.abs(x), 1e-12 * max(np.max(np.abs(x)), 1.0))
    y = np.real(f(x))
    for _ in range(iterations):
        slope = _slope(f, x, 1e-6 * scale)
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = np.where(np.isfinite(slope) & (slope != 0), -y / slope, 0.0)
        for _ in range(20):
            new = np.real(f(x + dx))
            worse = ~(np.abs(new) <= np.abs(y))
            if not np.any(worse):
                break
            dx = np.where(worse, 0.5 * dx, dx)
        dx = np.where(worse, 0.0, dx)
        x = x + dx
        y = np.real(f(x))
        if np.all(np.abs(dx) <= tol * scale):
            break
    solved = _add_derivative(f, x, 1e-6 * scale)
    return np.where(np.abs(y) < 1e-6, solved, x)
