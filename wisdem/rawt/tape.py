"""A small tool for derivatives in reverse: it records a calculation with NumPy arrays, and goes back through it.

Arrays may be complex.  The weight g of an array y in a real result J means dJ = Re sum(g dy), without a conjugate, and has a first axis for several results
at once.  Weights of real arrays are real.
"""

from contextlib import contextmanager

import numpy as np


@contextmanager
def values_only():
    """Calculations in this context are not recorded, so that arrays in between need no memory."""
    before, Var.recording = Var.recording, False
    try:
        yield
    finally:
        Var.recording = before


class Var:
    """An array whose derivatives are wanted, or a result that depends on one."""

    __array_priority__ = 100
    recording = True  # see `values_only`

    def __init__(self, value, back=()):
        self.value, self.back = np.asarray(value), back if Var.recording else ()  # back: pairs of input and function that turns weights of this into those of the input

    @property
    def shape(self):
        return self.value.shape

    def __add__(self, other):
        return add(self, other)

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return add(self, -other)

    def __rsub__(self, other):
        return add(-self, other)

    def __mul__(self, c):
        """Times a constant, which must not make the array larger."""
        assert not isinstance(c, Var)
        value = self.value * c
        assert value.shape == self.value.shape
        return Var(value, ((self, lambda g: g * c),))

    __rmul__ = __mul__

    def __getitem__(self, key):
        def back(g):
            out = np.zeros((len(g),) + self.shape, g.dtype)
            out[(slice(None),) + (key if isinstance(key, tuple) else (key,))] = g
            return out

        return Var(self.value[key], ((self, back),))


def value(x):
    return x.value if isinstance(x, Var) else np.asarray(x)


def add(a, b):
    """Constants may be broadcast, others not."""
    y = value(a) + value(b)
    assert all(x.shape == y.shape for x in (a, b) if isinstance(x, Var))
    return Var(y, [(x, lambda g: g) for x in (a, b) if isinstance(x, Var)])


def conj(x):
    return Var(x.value.conj(), ((x, np.conj),))


def real(x):
    return Var(x.value.real, ((x, lambda g: g),))


def exp(x):
    y = np.exp(x.value)
    return Var(y, ((x, lambda g: g * y),))


def sqrt(x):
    y = np.sqrt(x.value)
    return Var(y, ((x, lambda g: g * 0.5 / y),))


def cos(x):
    return Var(np.cos(x.value), ((x, lambda g: -g * np.sin(x.value)),))


def sin(x):
    return Var(np.sin(x.value), ((x, lambda g: g * np.cos(x.value)),))


def reshape(x, shape):
    return Var(x.value.reshape(shape), ((x, lambda g: g.reshape((len(g),) + x.shape)),))


def stack(parts, axis):
    """Of `Var` with the same shape."""
    pick = lambda i: lambda g: np.take(g, i, axis + 1)
    return Var(np.stack([x.value for x in parts], axis), [(x, pick(i)) for i, x in enumerate(parts)])


def matrix_inverse(x):
    """Of the matrices in the last two axes."""
    y = np.linalg.inv(x.value)
    t = np.swapaxes(y, -1, -2)
    return Var(y, ((x, lambda g: -(t @ g @ t)),))


def inverse(x):
    y = 1 / x.value
    return Var(y, ((x, lambda g: -g * y * y),))


def concatenate(parts, axis=0):
    """Along an axis >= 0."""
    ends = np.cumsum([0] + [value(x).shape[axis] for x in parts])
    pick = lambda a, b: lambda g: g[(slice(None),) * (axis + 1) + (slice(a, b),)]
    return Var(np.concatenate([value(x) for x in parts], axis), [(x, pick(a, b)) for x, a, b in zip(parts, ends[:-1], ends[1:]) if isinstance(x, Var)])


def einsum(rule, *parts):
    """As `numpy.einsum`, with letters for all axes, each once in a factor.  Not the letter Z."""
    inputs, out = rule.split("->")
    inputs, values = inputs.split(","), [value(x) for x in parts]

    def back(k):
        others = [i for i in range(len(parts)) if i != k]
        seen = set(out).union(*(inputs[i] for i in others))
        single = [j for j, letter in enumerate(inputs[k]) if letter not in seen]  # summed, and in no other factor
        more = [np.ones(values[k].shape[j]) for j in single]
        reverse = ",".join(["Z" + out] + [inputs[i] for i in others] + [inputs[k][j] for j in single]) + "->Z" + inputs[k]
        return lambda g: np.einsum(reverse, g, *(values[i] for i in others), *more, optimize=True)

    return Var(np.einsum(rule, *values, optimize=True), [(x, back(k)) for k, x in enumerate(parts) if isinstance(x, Var)])


def reverse(result, weights, inputs):
    """Weights of the `inputs` for weights (count, ...) of the result."""
    order, seen, stack = [], set(), [(result, False)]  # order: inputs before results
    while stack:
        y, done = stack.pop()
        if done:
            order.append(y)
        elif id(y) not in seen:
            seen.add(id(y))
            stack.append((y, True))
            stack.extend((x, False) for x, _ in y.back)
    total = {id(result): np.asarray(weights)}
    for y in reversed(order):
        g = total.get(id(y))
        if g is None:
            continue
        if y.back:
            del total[id(y)]
        for x, back in y.back:
            h = back(g)
            if np.iscomplexobj(h) and not np.iscomplexobj(x.value):
                h = h.real
            total[id(x)] = total[id(x)] + h if id(x) in total else h
    return [total.get(id(x), np.zeros((len(weights),) + x.shape)) for x in inputs]
