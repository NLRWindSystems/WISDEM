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

Scripts that build an OpenMDAO problem from WISDEM's groups get the derivatives of the components without further options.  They should not call ``prob.model.approx_totals()``, which replaces them with finite differences of the whole model.  Most models have fewer design variables than constraints, for which the forward mode is faster: ``prob.setup(mode="fwd")``.  WISDEM itself uses it.

The step size study (``step_size_study``) also stores the exact derivatives, under the key ``partials``, to compare the finite differences with.

Writing components
------------------

Components derive from ``wisdem.commonse.component.ExplicitComponent``.  Each has a method ``setup_partials`` that declares which outputs depend on which inputs, and how the derivatives are found.  The simplest way is the complex step method, which evaluates ``compute`` itself with complex numbers and is as exact as formulas:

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

        def setup_partials(self):
            self.declare_partials("A", ["d", "t"], method="cs")

A component without ``setup_partials`` stops with an error, because OpenMDAO would take its derivatives as zero.  Declare only the dependencies that exist, with ``rows`` and ``cols`` if an output only depends on some entries of an input.  For the complex step method ``compute`` must work with complex numbers:

- Use ``wisdem.commonse.cnumpy`` in place of NumPy.  It has versions of ``abs``, ``sqrt``, ``interp``, ``arctan2``, ``linalg.norm`` and others that keep derivatives.
- Do not use ``abs``, ``float``, ``min`` and ``max`` of Python, or the module ``math``.  ``np.scalar(x)`` replaces ``float(x)``.
- Use ``brentq`` and ``newton`` from ``wisdem.commonse.solvers`` for roots of equations.
- Do not change arrays of ``inputs``; work on copies.

Analytic derivatives
^^^^^^^^^^^^^^^^^^^^

The complex step method evaluates ``compute`` once for every entry of the inputs.  Components that are slow or have large inputs have a method ``compute_partials`` instead, and ``setup_partials`` declares their dependencies without a ``method``:

.. code-block:: python

        def setup_partials(self):
            self.declare_partials("A", ["d", "t"])

        def compute_partials(self, inputs, partials):
            partials["A", "d"] = np.pi * inputs["t"]
            partials["A", "t"] = np.pi * (inputs["d"] - 2 * inputs["t"])

``self.directional_derivative(inputs, {"d": change})`` returns the derivatives of all outputs along a change of some of the inputs, from one evaluation of ``compute`` with complex numbers.  It is useful within ``compute_partials`` for inputs that act on separate outputs, such as those at the stations of a blade.

Other base classes
^^^^^^^^^^^^^^^^^^

- ``wisdem.commonse.component.MatrixFreeComponent`` gives products of the derivatives with a change of the inputs, and never builds the whole matrix.  It is for components with very large inputs, such as the airfoil tables of all blade stations, and for slow models of which only a few inputs change in an optimization.  ``setup_partials`` declares the dependencies without a ``method``; ``compute_partials`` is not needed.
- ``wisdem.commonse.forward.EquationComponent`` is for components with many formulas, such as those of the generators.  A method ``evaluate`` has the formulas, and ``compute_partials`` runs it with ``Forward`` numbers, which carry their derivatives and apply the chain rule in each operation.  The derivatives are exact and take about as long as a few evaluations, however many inputs there are.
- ``wisdem.commonse.frame.FrameComponent`` is a ``MatrixFreeComponent`` for one frame of gradframe, whose equations are factored once per design and then serve all design variables.
- ``wisdem.ccblade.derivatives.SparseJacobianComponent`` is for analyses of the rotor with CCBlade, whose derivatives are sparse.

Models that only work with real numbers, such as those that call other codes, need finite differences.  An ``ExplicitComponent`` declares them with ``method="fd"``.  A ``MatrixFreeComponent`` sets ``derivative_method = "fd"``, and can choose the relative step ``fd_step``, other steps for single inputs in the dictionary ``fd_steps``, and ``fd_form``, which is ``"central"`` or ``"forward"``.

Checking derivatives
^^^^^^^^^^^^^^^^^^^^

Every component needs a test that compares its derivatives with those of ``compute``.  This also finds dependencies that were not declared:

.. code-block:: python

    import openmdao.api as om

    prob = om.Problem()
    prob.model.add_subsystem("tube", Tube(), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    prob.set_val("d", 6.0)
    prob.run_model()
    prob.check_partials(method="cs", compact_print=True)

Use ``method="fd"`` for components that only work with real numbers.
