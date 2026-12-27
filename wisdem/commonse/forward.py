"""Exact derivatives of formulas in compute_partials without writing the formulas twice.

A `Forward` number carries its value and its derivatives with respect to a set of inputs.  Every operation applies the chain
rule, so that a function that gets `Forward` numbers in place of arrays returns its results together with their derivatives.
There is no step size and no error but rounding.  The function has to use NumPy or ``wisdem.commonse.cnumpy``, and only the
operations below:

- ``+ - * / **``, comparisons, indices, ``sum(...)`` of Python and the functions in `Forward.FUNCTIONS`, ``abs``, ``minimum``
  and ``maximum``
- ``round``, ``argmin``, ``argmax`` and the other functions of cnumpy that go by the real part, without derivatives

`EquationComponent` uses it to give components with many formulas both compute and compute_partials.
"""

from types import SimpleNamespace

import numpy as np

from wisdem.commonse.component import ExplicitComponent


class Forward:
    """An array v of any shape, and its derivatives d with one more axis at the end, for the inputs."""

    __slots__ = ("v", "d")

    # Derivatives of functions with one argument x, whose value is f
    FUNCTIONS = {
        np.negative: lambda x, f: -1.0,
        np.positive: lambda x, f: 1.0,
        np.sin: lambda x, f: np.cos(x),
        np.cos: lambda x, f: -np.sin(x),
        np.tan: lambda x, f: 1 + f**2,
        np.arctan: lambda x, f: 1 / (1 + x**2),
        np.sinh: lambda x, f: np.cosh(x),
        np.cosh: lambda x, f: np.sinh(x),
        np.tanh: lambda x, f: 1 - f**2,
        np.exp: lambda x, f: f,
        np.log: lambda x, f: 1 / x,
        np.sqrt: lambda x, f: np.where(f == 0, 0.0, 0.5 / np.where(f == 0, 1.0, f)),  # as in cnumpy
        np.square: lambda x, f: 2 * x,
        np.absolute: lambda x, f: np.sign(x),
        np.deg2rad: lambda x, f: np.pi / 180,
        np.rad2deg: lambda x, f: 180 / np.pi,
    }

    def __init__(self, v, d):
        self.v, self.d = v, d

    @classmethod
    def _make(cls, v, d):
        """Result of an operation; the derivatives may lack axes of the value because of broadcasting."""
        shape = np.shape(v) + d.shape[-1:]
        return cls(v, d if d.shape == shape else np.broadcast_to(d, shape))

    # ---- like an array of real numbers
    dtype = np.dtype(float)
    real = property(lambda self: self.v)
    shape = property(lambda self: np.shape(self.v))
    size = property(lambda self: np.size(self.v))
    ndim = property(lambda self: np.ndim(self.v))

    def __len__(self):
        return len(self.v)

    def __repr__(self):
        return "Forward({!r}, {} inputs)".format(self.v, self.d.shape[-1])

    def __getitem__(self, i):
        return Forward(self.v[i], self.d[i])

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc in self.FUNCTIONS:
            v = ufunc(self.v)
            return self._make(v, np.asarray(self.FUNCTIONS[ufunc](self.v, v))[..., None] * self.d)
        if ufunc in self.OPERATORS:
            return self.OPERATORS[ufunc](*args)
        if ufunc in self.COMPARISONS:
            return ufunc(*(a.v if isinstance(a, Forward) else a for a in args))
        return NotImplemented

    # ---- operators
    def _add(a, b):
        if not isinstance(b, Forward):
            return Forward._make(a.v + b, a.d)
        if not isinstance(a, Forward):
            return Forward._make(a + b.v, b.d)
        return Forward._make(a.v + b.v, a.d + b.d)

    def _subtract(a, b):
        if not isinstance(b, Forward):
            return Forward._make(a.v - b, a.d)
        if not isinstance(a, Forward):
            return Forward._make(a - b.v, -b.d)
        return Forward._make(a.v - b.v, a.d - b.d)

    def _multiply(a, b):
        if not isinstance(b, Forward):
            return Forward._make(a.v * b, a.d * np.asarray(b)[..., None])
        if not isinstance(a, Forward):
            return Forward._make(a * b.v, np.asarray(a)[..., None] * b.d)
        return Forward._make(a.v * b.v, a.d * np.asarray(b.v)[..., None] + np.asarray(a.v)[..., None] * b.d)

    def _divide(a, b):
        if not isinstance(b, Forward):
            return Forward._make(a.v / b, a.d / np.asarray(b)[..., None])
        f = (a.v if isinstance(a, Forward) else a) / b.v
        d = -np.asarray(f)[..., None] * b.d
        return Forward._make(f, (d + a.d if isinstance(a, Forward) else d) / np.asarray(b.v)[..., None])

    def _power(a, b):
        if isinstance(b, Forward):
            base = a if isinstance(a, Forward) else np.asarray(a, dtype=float)
            return np.exp(b * np.log(base))
        return Forward._make(a.v**b, np.asarray(b * a.v ** (b - 1))[..., None] * a.d)

    def _smaller(a, b, sign=1.0):
        """minimum, or maximum with sign=-1; the mean of both derivatives where they are equal, as in cnumpy."""
        x, y = (z.v if isinstance(z, Forward) else np.asarray(z, dtype=float) for z in (a, b))
        weight = np.asarray(0.5 * (1 + np.sign(sign * (y - x))))[..., None]
        d = sum(w * z.d for w, z in ((weight, a), (1 - weight, b)) if isinstance(z, Forward))
        return Forward._make(np.minimum(x, y) if sign > 0 else np.maximum(x, y), d)

    OPERATORS = {
        np.add: _add,
        np.subtract: _subtract,
        np.multiply: _multiply,
        np.divide: _divide,
        np.power: _power,
        np.minimum: _smaller,
        np.maximum: lambda a, b: Forward._smaller(a, b, -1.0),
    }
    COMPARISONS = {np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal}

    __add__ = __radd__ = _add
    __mul__ = __rmul__ = _multiply
    __sub__, __truediv__, __pow__ = _subtract, _divide, _power
    __rsub__ = lambda self, other: Forward._subtract(other, self)
    __rtruediv__ = lambda self, other: Forward._divide(other, self)
    __rpow__ = lambda self, other: Forward._power(other, self)
    __neg__ = lambda self: Forward(-self.v, -self.d)
    __pos__ = lambda self: self
    __abs__ = lambda self: np.absolute(self)
    __lt__ = lambda self, other: np.less(self, other)
    __le__ = lambda self, other: np.less_equal(self, other)
    __gt__ = lambda self, other: np.greater(self, other)
    __ge__ = lambda self, other: np.greater_equal(self, other)
    __eq__ = lambda self, other: np.equal(self, other)
    __ne__ = lambda self, other: np.not_equal(self, other)
    __hash__ = None


class EquationComponent(ExplicitComponent):
    """Component whose formulas are in one function, with exact derivatives by `Forward`.

    A subclass lists the names of its variables in INPUTS and OUTPUTS and defines ``evaluate(x)``, which gets the inputs as
    attributes of x and returns a dictionary with the outputs.  ``variable(name)`` gives the properties of a variable.

    Variables are numbers, whole numbers (inputs without derivatives), or curves with n_pc points.  Each point of a curve may
    only depend on the same point of the others.
    """

    INPUTS = []
    OUTPUTS = []

    def initialize(self):
        self.options.declare("n_pc", default=20, desc="Number of points of the curves")

    def variable(self, name):
        """Default value, units, description, and one of the kinds "number", "whole" and "curve"."""
        raise NotImplementedError

    def evaluate(self, x):
        raise NotImplementedError

    def setup(self):
        ones = np.ones(self.options["n_pc"])
        self._kinds = {}
        for name in self.INPUTS + self.OUTPUTS:
            value, units, desc, kind = self.variable(name)
            self._kinds[name] = kind
            if kind == "whole":
                self.add_discrete_input(name, val=value, desc=desc)
            else:
                add = self.add_input if name in self.INPUTS else self.add_output
                add(name, val=value * ones if kind == "curve" else value, units=units, desc=desc)

    def setup_partials(self):
        i = np.arange(self.options["n_pc"])
        inputs = {k: [x for x in self.INPUTS if self._kinds[x] == k] for k in ("number", "curve")}
        outputs = {k: [y for y in self.OUTPUTS if self._kinds[y] == k] for k in ("number", "curve")}
        if inputs["number"]:
            self.declare_partials(self.OUTPUTS, inputs["number"])
        if inputs["curve"] and outputs["curve"]:
            self.declare_partials(outputs["curve"], inputs["curve"], rows=i, cols=i)

    def _values(self, inputs, discrete_inputs):
        for name in self.INPUTS:
            kind = self._kinds[name]
            yield name, int(discrete_inputs[name]) if kind == "whole" else inputs[name][0] if kind == "number" else inputs[name]

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        x = SimpleNamespace(**dict(self._values(inputs, discrete_inputs)))
        for name, value in self.evaluate(x).items():
            outputs[name] = value

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        columns = [k for k in self.INPUTS if self._kinds[k] != "whole"]
        unit, x = np.eye(len(columns)), SimpleNamespace()
        for name, value in self._values(inputs, discrete_inputs):
            if name in columns:
                value = np.array(value, dtype=float)
                value = Forward(value[()], np.broadcast_to(unit[columns.index(name)], value.shape + (len(columns),)))
            setattr(x, name, value)
        n = self.options["n_pc"]
        for of, value in self.evaluate(x).items():
            shape = (n if self._kinds[of] == "curve" else 1, len(columns))
            d = np.broadcast_to(value.d, shape) if isinstance(value, Forward) else np.zeros(shape)
            for i, wrt in enumerate(columns):
                if self._kinds[of] == "curve" or self._kinds[wrt] == "number":
                    partials[of, wrt] = d[:, i]
