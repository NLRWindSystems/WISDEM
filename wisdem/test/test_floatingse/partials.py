"""Partial derivatives of components against derivatives of compute along random directions."""

import numpy as np
import openmdao.api as om
import numpy.testing as npt

from wisdem.commonse.cylinder_member import NULL


def problem(comp, inputs, discrete=None):
    """The component alone in a problem, with those of the inputs that it has."""
    p = om.Problem(reports=False)
    p.model.add_subsystem("comp", comp, promotes=["*"])
    p.setup()
    set_inputs(p, inputs)
    for k, v in (discrete or {}).items():
        p[k] = v
    p.run_model()
    return p


def set_inputs(p, inputs):
    names = p.model.comp._var_rel_names["input"]
    for k, v in inputs.items():
        if k in names:
            p[k] = np.reshape(v, p[k].shape)


def assert_partials(p, rtol=1e-7, atol=1e-7, skip=()):
    """All partials, also those that were not declared.

    rtol is relative to the derivatives and atol to the outputs, for a change of the inputs by about their size.
    """
    comp = p.model.comp
    p.run_model()
    comp.run_linearize()
    rng = np.random.default_rng(0)
    inputs = {k: comp._inputs[k].copy() for k in comp._inputs}
    for wrt, x in inputs.items():
        used = x != NULL
        if not used.any():
            continue
        step = np.where(used, rng.uniform(-1, 1, x.shape) * np.maximum(np.abs(x), 1e-3 * np.abs(x[used]).max() + 1e-6), 0.0)
        reference = comp.directional_derivative(inputs, {wrt: step})
        for vector in (comp._dinputs, comp._doutputs, comp._dresiduals):
            vector.set_val(0.0)
        comp._dinputs[wrt] = step
        comp.run_apply_linear("fwd")
        for of, expect in reference.items():
            if of in skip:
                continue
            y = comp._outputs[of]
            size = np.max(np.abs(y[y != NULL]), initial=0.0)
            tol = atol * size + 1e-14
            npt.assert_allclose(comp._dresiduals[of], expect, rtol=0, atol=tol + rtol * np.abs(expect).max(), err_msg=f"{of} {wrt}")
