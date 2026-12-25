.. _derivatives:

Derivatives for optimization
============================

Gradient-based optimizations use the derivatives of all components, which OpenMDAO combines to the derivatives of the whole model.  The option ``derivatives`` in the optimization section of the analysis options selects how gradients are found:

.. code-block:: yaml

    driver:
        optimization:
            flag: True
            solver: SLSQP
            derivatives: auto

- ``partials`` uses the derivatives of the components.  They are exact, need no step size, and one design variable costs about as much as one evaluation of the components that depend on it.
- ``finite_difference`` runs the whole model again for every design variable, with the options ``step_size``, ``form`` and ``step_calc``.  With MPI these runs are done in parallel.
- ``auto``, the default, is ``partials`` in WISDEM.  Tools that derive their own classes from those of WISDEM, such as WEIS, get ``finite_difference`` unless they ask for ``partials``.

The options ``step_size``, ``form`` and ``step_calc`` have no effect on ``partials``.

The step size study (``step_size_study``) also stores the exact derivatives, under the key ``partials``, to compare the finite differences with.

Writing components
------------------

Components derive from ``wisdem.commonse.component.ExplicitComponent``, which computes derivatives with the complex step method from ``compute`` itself:

.. code-block:: python

    import wisdem.commonse.cnumpy as np
    from wisdem.commonse.component import ExplicitComponent


    class Tube(ExplicitComponent):
        def setup(self):
            self.add_input("d", 1.0, units="m")
            self.add_input("t", 0.01, units="m")
            self.add_output("A", 0.0, units="m**2")

        def compute(self, inputs, outputs):
            outputs["A"] = np.pi * inputs["t"] * (inputs["d"] - inputs["t"])

Nothing else has to be declared.  ``compute`` must work with complex numbers:

- Use ``wisdem.commonse.cnumpy`` in place of NumPy.  It has versions of ``abs``, ``sqrt``, ``interp``, ``arctan2``, ``linalg.norm`` and others that keep derivatives.
- Do not use ``abs``, ``float``, ``min`` and ``max`` of Python, or the module ``math``.  ``np.scalar(x)`` replaces ``float(x)``.
- Use ``brentq`` and ``newton`` from ``wisdem.commonse.solvers`` for roots of equations.
- Do not change arrays of ``inputs``; work on copies.

Components that call other codes set ``derivative_method = "fd"`` and get finite differences.  Components with handwritten derivatives derive from ``openmdao.api.ExplicitComponent``.
