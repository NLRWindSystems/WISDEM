"""Gradient-based optimization with design variables that have to be whole numbers in the end."""

import numpy as np


def optimize_whole_numbers(prob, steps):
    """Optimize with fractions first, and then make one design variable after the other whole.

    Each variable is fixed at the whole numbers below and above its optimum, the others are optimized again for both, and the
    better design stays.  The bounds of the variables still apply.  This takes about two short optimizations for each variable, and all of them use gradients.  The
    result is close to the best design with whole numbers if the objective does not change much from one number to the next,
    as for numbers of poles or turns.  Choices without a meaning in between, such as the type of a winding, need one
    optimization each.

    Parameters
    ----------
    prob : om.Problem
        Problem after setup, with a driver for gradients and with all variables of steps among its design variables
    steps : dict
        Names of the variables in the order in which they become whole, each with the step between permitted values, usually 1

    Returns
    -------
    relaxed : float
        Objective with fractions, which no design with whole numbers can be better than
    best : float
        Objective of the final design, at which the problem stays
    """
    model, driver = prob.model, prob.driver

    def optimize():
        prob.run_driver()
        return driver.result.success, float(np.ravel(list(driver.get_objective_values().values())[0])[0])

    def save():
        return {meta["name"]: np.array(prob.get_val(meta["name"], units=meta["units"])) for meta in variables.values()}

    def restore(values):
        for meta in variables.values():
            prob.set_val(meta["name"], values[meta["name"]], units=meta["units"])

    prob.final_setup()
    variables = model.get_design_vars(recurse=True, use_prom_ivc=True)
    bounds = {meta["name"]: [float(np.ravel(meta[k])[0]) for k in ("lower", "upper")] for meta in variables.values()}
    success, relaxed = optimize()
    if not success:
        raise RuntimeError("The optimization with fractions did not converge")
    best, design, whole = relaxed, save(), {}

    for name, step in steps.items():
        x = float(np.ravel(design[name])[0]) / step
        candidates = {np.round(x)} if abs(x - np.round(x)) < 1e-6 else {np.floor(x), np.ceil(x)}
        lower, upper = bounds[name]
        candidates = {c for c in candidates if lower - 1e-6 <= c * step <= upper + 1e-6}
        results = []
        for value in sorted(candidates):
            restore(design)
            prob.set_val(name, value * step)
            model.set_design_var_options(name, lower=value * step, upper=value * step)
            success, objective = optimize()
            if success:
                results.append((objective, value * step, save()))
        if not results:
            raise RuntimeError("No design with a whole number for {} fulfills the constraints".format(name))
        best, value, design = min(results, key=lambda r: r[0])
        model.set_design_var_options(name, lower=value, upper=value)
        whole[name] = value
    restore(design)
    for name, value in whole.items():  # without the rounding by the scaling of the driver
        prob.set_val(name, value)
    prob.run_model()
    return relaxed, best
