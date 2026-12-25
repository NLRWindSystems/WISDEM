"""Explicit component whose derivatives come from its own compute method."""

import warnings

import numpy as np
import openmdao.api as om

from wisdem.commonse import cnumpy

NULL = -9999  # fills the unused ends of arrays in WISDEM
STEP = 1e-30  # any tiny number: the complex step method has no subtraction and so no rounding error

try:
    from numpy.exceptions import ComplexWarning
except ImportError:  # NumPy 1
    ComplexWarning = np.ComplexWarning


class _Vector(dict):
    """Arrays by name that keep their shape when assigned to, like the vectors of OpenMDAO."""

    def __setitem__(self, name, value):
        value = np.asarray(value)
        old = self[name]
        old[...] = value if value.shape == old.shape or value.size == 1 else value.reshape(old.shape)

    def set_val(self, value):
        for name in self:
            self[name] = value


class ExplicitComponent(om.ExplicitComponent):
    """Component with exact derivatives by the complex step method, along the directions that OpenMDAO asks for.

    One evaluation of compute with complex numbers gives the derivatives of all outputs along one direction in the space
    of all inputs, so a design variable costs one evaluation of each component that depends on it, however many inputs
    the component has.  The derivatives are exact as long as compute is written with analytic operations: use
    ``import wisdem.commonse.cnumpy as np`` in place of NumPy, and none of abs(), float() and math.

    Components that cannot work with complex numbers set ``derivative_method = "fd"`` and get finite differences along
    the same directions, with a step relative to the size of the inputs of ``fd_step``.  Set ``fd_form = "forward"`` if
    one evaluation takes long.

    Components with handwritten derivatives should derive from om.ExplicitComponent.
    """

    derivative_method = "cs"
    fd_step = 1e-4
    fd_form = "central"

    def _evaluate(self, inputs, step):
        """Outputs, as a dictionary, for the inputs moved by step."""
        kind = complex if self.derivative_method == "cs" else float
        x = _Vector()
        for name in inputs:
            dict.__setitem__(x, name, inputs[name].astype(kind) + step.get(name, 0.0))
        y = _Vector()
        for name, meta in self._var_rel2meta.items():
            if name in self._var_rel_names["output"]:
                dict.__setitem__(y, name, np.zeros(meta["shape"], dtype=kind))
        args = [x, y]
        if self._discrete_inputs or self._discrete_outputs:
            args += [dict(self._discrete_inputs), dict(self._discrete_outputs)]
        if kind is float:
            self.compute(*args)
            return y
        with warnings.catch_warnings(), cnumpy.complex_step():
            warnings.simplefilter("error", ComplexWarning)
            try:
                self.compute(*args)
            except (TypeError, ComplexWarning) as error:
                raise RuntimeError(
                    "{}: compute() does not work with complex numbers, which are needed for derivatives: {}".format(
                        self.msginfo, error
                    )
                ) from error
        return y

    def directional_derivative(self, inputs, direction):
        """Derivatives of all outputs along a direction, a dictionary with a change for some of the inputs."""
        if self.derivative_method == "cs":
            y = self._evaluate(inputs, {k: 1j * STEP * v for k, v in direction.items()})
            return {k: v.imag / STEP for k, v in y.items()}
        # the largest relative change of an input is the step
        size = max(np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items())
        h = self.fd_step / size
        above = self._evaluate(inputs, {k: h * v for k, v in direction.items()})
        if self.fd_form == "central":
            below = self._evaluate(inputs, {k: -h * v for k, v in direction.items()})
            return {k: (above[k] - below[k]) / (2 * h) for k in above}
        now = self._point(inputs)
        if getattr(self, "_base", None) is None or now != self._base[0]:
            self._base = now, self._evaluate(inputs, {})
        return {k: (above[k] - self._base[1][k]) / h for k in above}

    def _point(self, inputs):
        """All inputs in a form that can be compared."""
        simple = (bool, int, float, str, list, tuple)  # others, such as tables, by identity
        discrete = [repr(v) if isinstance(v, simple) else id(v) for v in dict(self._discrete_inputs).values()]
        return discrete, tuple(inputs[k].tobytes() for k in inputs)

    def _columns(self, inputs, name, entries):
        """Derivatives with respect to entries of one input, kept until the inputs change."""
        now = self._point(inputs)
        kept = getattr(self, "_kept", None)
        if kept is None or now != kept[0]:
            kept = self._kept = now, {}
        columns = []
        for i in entries:
            if (name, i) not in kept[1]:
                e = np.zeros(inputs[name].size)
                e[i] = 1.0
                kept[1][name, i] = self.directional_derivative(inputs, {name: e.reshape(inputs[name].shape)})
            columns.append(kept[1][name, i])
        return columns

    def _forward(self, inputs, direction):
        """directional_derivative without repeated work."""
        if self.derivative_method == "fd" and sum(np.count_nonzero(v) for v in direction.values()) <= 12:
            # evaluations are expensive in these components, and the columns serve all design variables
            dy = {}
            for name, v in direction.items():
                entries = np.flatnonzero(v)
                for i, column in zip(entries, self._columns(inputs, name, entries)):
                    for of in column:
                        dy[of] = dy.get(of, 0.0) + v.ravel()[i] * column[of]
            return dy
        # linear solvers of groups with feedback ask several times for the same direction
        key = self._point(inputs), tuple((k, v.tobytes()) for k, v in direction.items())
        last = getattr(self, "_last", None)
        if last is None or key != last[0]:
            last = self._last = key, self.directional_derivative(inputs, direction)
        return last[1]

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode, discrete_inputs=None):
        if mode == "fwd":
            direction = {k: d_inputs[k].copy() for k in d_inputs if np.any(d_inputs[k])}
            if direction:
                dy = self._forward(inputs, direction)
                for k in d_outputs:
                    d_outputs[k] += dy[k]
            return
        # Reverse derivatives need one evaluation per input, so that the forward mode is usually faster
        for k in d_inputs:
            entries = np.flatnonzero(inputs[k] != NULL)
            for i, column in zip(entries, self._columns(inputs, k, entries)):
                d_inputs[k].flat[i] += sum(np.sum(d_outputs[of] * column[of]) for of in d_outputs)
