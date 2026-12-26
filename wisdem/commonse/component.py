"""Base classes of the components in WISDEM, for derivatives with the complex step method."""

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
    """Component whose compute method also works with complex numbers.

    Every component has a setup_partials method that declares which outputs depend on which inputs, and one of these:

    - compute_partials with analytic derivatives,
    - ``self.declare_partials(of, wrt, method="cs")`` for derivatives with the complex step method, which are exact too,
    - ``method="fd"`` for models that cannot work with complex numbers, such as those that call other codes.

    For the complex step method compute has to be written with analytic operations: use
    ``import wisdem.commonse.cnumpy as np`` in place of NumPy, and none of abs(), float() and math.  Losing an imaginary
    part is an error.
    """

    derivative_method = "cs"  # of directional_derivative; "fd" if compute only takes real numbers
    fd_step = 1e-4  # relative to the size of the inputs
    fd_steps = {}  # other steps for single inputs, by name
    fd_form = "central"  # or "forward", for models with jumps or if one evaluation takes long

    def setup_partials(self):
        """Without declarations OpenMDAO takes all derivatives as zero, and optimizations go wrong without a message."""
        kinds = [self._var_rel_names[k] for k in ("input", "output")]
        if all(kinds):
            raise NotImplementedError("{}: define setup_partials to declare the derivatives".format(self.msginfo))

    def _compute_wrapper(self):
        if not self.under_complex_step:
            return super()._compute_wrapper()
        with warnings.catch_warnings(), cnumpy.complex_step():
            warnings.simplefilter("error", ComplexWarning)
            try:
                super()._compute_wrapper()
            except (TypeError, ComplexWarning) as error:
                self._not_analytic(error)

    def _not_analytic(self, error):
        raise RuntimeError(
            "{}: compute() does not work with complex numbers, which are needed for derivatives: {}".format(self.msginfo, error)
        ) from error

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
                self._not_analytic(error)
        return y

    def directional_derivative(self, inputs, direction):
        """Derivatives of all outputs along a direction, a dictionary with a change for some of the inputs.

        One evaluation of compute gives them all, so that compute_partials can use it for inputs that act on separate
        outputs, for example at different stations of a blade.  The tests compare compute_partials with it.
        """
        if self.derivative_method == "cs":
            y = self._evaluate(inputs, {k: 1j * STEP * v for k, v in direction.items()})
            return {k: v.imag / STEP for k, v in y.items()}
        size = max(np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items())
        h = max(self.fd_steps.get(k, self.fd_step) for k in direction) / size
        above = self._evaluate(inputs, {k: h * v for k, v in direction.items()})
        if self.fd_form == "forward":
            now = self._evaluate(inputs, {})
            return {k: (above[k] - now[k]) / h for k in above}
        below = self._evaluate(inputs, {k: -h * v for k, v in direction.items()})
        return {k: (above[k] - below[k]) / (2 * h) for k in above}


class MatrixFreeComponent(ExplicitComponent):
    """Component with products of its Jacobian with a vector, for inputs so large that the Jacobian itself is a burden.

    This is for tables, such as the airfoil data at all stations of a blade.  A design variable costs one evaluation of
    compute with complex numbers, however many inputs the component has.  setup_partials still declares the dependencies.

    It is also for slow models that only work with real numbers (``derivative_method = "fd"``), such as those of the costs
    of a plant.  They are evaluated for the inputs that change with the design variables, and not for all of their inputs.

    setup_partials calls declare_partials without a method, so that OpenMDAO does not find the derivatives by itself.
    """

    def declare_partials(self, of, wrt, **kwargs):
        """Declare the dependencies without entries, because OpenMDAO would reserve memory for dense matrices that are never
        used: for the tables of airfoils of a 22 MW turbine they have 65 GB, more than Windows and small computers allow."""
        if "method" not in kwargs and kwargs.get("rows") is None:
            kwargs.update(rows=np.zeros(0, dtype=int), cols=np.zeros(0, dtype=int))
        return super().declare_partials(of, wrt, **kwargs)

    def _setup_partials(self):
        """Describe the partials as dense again, which check_partials needs, with zeros that take no memory."""
        super()._setup_partials()
        for meta in self._subjacs_info.values():
            if meta["rows"] is not None and len(meta["rows"]) == 0:
                meta.update(rows=None, cols=None, val=np.broadcast_to(0.0, meta["shape"]))

    few = 12  # inputs up to which finite differences are kept for each input, because they serve all design variables

    def _point(self, inputs):
        """All inputs in a form that can be compared."""
        simple = (bool, int, float, str, list, tuple)  # others, such as tables, by identity
        discrete = [repr(v) if isinstance(v, simple) else id(v) for v in dict(self._discrete_inputs).values()]
        return discrete, tuple(inputs[k].tobytes() for k in inputs)

    def _columns(self, inputs, name, entries):
        """Derivatives with respect to entries of one input, kept until the inputs change."""
        now = self._point(inputs)
        kept = getattr(self, "_kept_columns", None)
        if kept is None or now != kept[0]:
            kept = self._kept_columns = now, {}
        for i in entries:
            if (name, i) not in kept[1]:
                e = np.zeros(inputs[name].size)
                e[i] = 1.0
                kept[1][name, i] = self.directional_derivative(inputs, {name: e.reshape(inputs[name].shape)})
        return [kept[1][name, i] for i in entries]

    def _forward(self, inputs, direction):
        """directional_derivative, kept because linear solvers ask several times for the same direction."""
        if self.derivative_method == "fd" and sum(np.count_nonzero(v) for v in direction.values()) <= self.few:
            dy = {}
            for name, v in direction.items():
                entries = np.flatnonzero(v)
                for i, column in zip(entries, self._columns(inputs, name, entries)):
                    for of in column:
                        dy[of] = dy.get(of, 0.0) + v.ravel()[i] * column[of]
            return dy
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
            for i, dy in zip(entries, self._columns(inputs, k, entries)):
                d_inputs[k].flat[i] += sum(np.sum(d_outputs[of] * dy[of]) for of in d_outputs)
