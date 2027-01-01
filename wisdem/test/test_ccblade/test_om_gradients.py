import os
import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials

from wisdem.ccblade.ccblade_component import CCBladeLoads, CCBladeTwist, CCBladeEvaluate

np.random.seed(314)


def assert_partials(comp, directions=None, tol=1e-6, floor=1e-6):
    """Compare the partial derivatives of a component with complex steps of compute, and its reverse with its forward mode.

    directions : dictionaries of input changes; by default a random change of every input, one at a time
    floor : the changes of outputs are compared relative to the largest one, or to this part of the output if that is larger
    """
    rng = np.random.default_rng(0)
    x = {k: comp._inputs[k].copy() for k in comp._inputs}
    if directions is None:
        directions = [{k: rng.uniform(-1, 1, v.shape) * np.maximum(np.abs(v), 1e-3)} for k, v in x.items()]
    comp.run_linearize()

    def product(vector, values, mode):
        for v in (comp._dinputs, comp._doutputs, comp._dresiduals):
            v.set_val(0.0)
        for k, v in values.items():
            vector[k] = v
        comp.run_apply_linear(mode)
        result = comp._dresiduals if mode == "fwd" else comp._dinputs
        return {k: result[k].copy() for k in result}

    for direction in directions:
        expected = comp.directional_derivative(x, direction)
        forward = product(comp._dinputs, direction, "fwd")
        for k, y in expected.items():
            scale = max(np.max(np.abs(y)), floor * np.max(np.abs(comp._outputs[k])), 1e-14)
            np.testing.assert_allclose(forward[k] / scale, y / scale, atol=tol, err_msg="{} wrt {}".format(k, list(direction)))
        weights = {k: rng.uniform(-1, 1, v.shape) / max(np.max(np.abs(v)), 1e-14) for k, v in forward.items()}
        reverse = product(comp._dresiduals, weights, "rev")
        a = sum(np.sum(weights[k] * forward[k]) for k in forward)
        b = sum(np.sum(reverse[k] * v) for k, v in direction.items())
        np.testing.assert_allclose(a, b, atol=1e-9)


def rotor_component(name, **twist):
    """One of the components with the blade of the other tests, bent and in a sheared and inclined wind."""
    data = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "smaller_dataset.npz"), allow_pickle=True)
    cl, cd, cm = (np.moveaxis(data[k][:, :, :, np.newaxis], 0, 1)[:, :, :, 0] for k in ("cl", "cd", "cm"))
    n_span, n_aoa, n_Re = cl.shape
    options = {"modeling_options": {"WISDEM": {"RotorSE": {"n_span": n_span, "n_aoa": n_aoa, "n_Re": n_Re}}}}
    if name is CCBladeTwist:
        shape = {"chord": {"n_opt": 8}, "twist": {"n_opt": 8, "flag": False, "inverse": False, **twist}}
        options["opt_options"] = {
            "design_variables": {"blade": {"aero_shape": shape}},
            "constraints": {"blade": {"stall": {"margin": 3.0}}},
        }
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", name(**options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    s = np.linspace(0.0, 1.0, n_span)
    values = dict(airfoils_aoa=data["aoa"], airfoils_Re=data["Re"], airfoils_cl=cl, airfoils_cd=cd, airfoils_cm=cm)
    values.update({k: data[k] for k in ("r", "chord")}, theta=data["theta"], theta_in=np.deg2rad(data["theta"]))
    values.update(V_load=9.0, Omega_load=9.0, pitch_load=1.0, azimuth_load=30.0, Uhub=9.0, tsr=8.0, pitch=1.0)
    values.update(Rhub=1.0, Rtip=70.0, hub_height=100.0, precone=2.0, tilt=5.0, yaw=3.0, shearExp=0.2, rho=1.225, mu=1.8e-5)
    values.update(precurve=-3.0 * s**2, precurveTip=-3.1, presweep=0.5 * s**2, presweepTip=0.6, nBlades=3, nSector=4)
    values.update(rthick=100.0 - 80.0 * s, s_opt_theta=np.linspace(0.0, 1.0, 8), aoa_op=np.deg2rad(8.0 - 3.0 * s))
    values["aoa_op"][-3:] = np.pi  # not given
    names = {k.split(".")[-1] for k, _ in prob.model.list_inputs(out_stream=None, prom_name=True)}
    names |= set(prob.model.comp._discrete_inputs)
    for k in names & set(values):
        prob[k] = values[k]
    prob.run_model()
    return prob.model.comp


class TestPartials(unittest.TestCase):
    """Derivatives with respect to all inputs, including the airfoil tables."""

    def test_loads(self):
        assert_partials(rotor_component(CCBladeLoads))

    def test_evaluate(self):
        assert_partials(rotor_component(CCBladeEvaluate))

    def test_twist(self):
        assert_partials(rotor_component(CCBladeTwist))

    def test_inverse_twist(self):
        for target in ("max_efficiency", "stall_margin"):
            with self.subTest(target=target):
                assert_partials(rotor_component(CCBladeTwist, inverse=True, inverse_target=target, cap_twist_root=20.0))


class Test(unittest.TestCase):
    def test_ccblade_loads(self):
        prob = om.Problem(reports=False)

        # Load in airfoil and blade shape inputs for NREL 5MW
        npzfile = np.load(
            os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "smaller_dataset.npz", allow_pickle=True
        )

        n_span = npzfile["r"].size
        n_aoa = npzfile["aoa"].size
        n_Re = npzfile["Re"].size

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["n_tab"] = 1

        n_span, n_aoa, n_Re, n_tab = np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1).shape
        modeling_options["airfoils"] = {}
        modeling_options["airfoils"]["n_aoa"] = n_aoa
        modeling_options["airfoils"]["n_Re"] = n_Re
        modeling_options["airfoils"]["n_tab"] = n_tab

        comp = CCBladeLoads(modeling_options=modeling_options)
        prob.model.add_subsystem("comp", comp, promotes=["*"])

        prob.setup(force_alloc_complex=True)

        # Add some arbitrary inputs
        prob.set_val("airfoils_aoa", npzfile["aoa"], units="deg")
        prob.set_val("airfoils_Re", npzfile["Re"])
        prob.set_val("airfoils_cl", np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cd", np.moveaxis(npzfile["cd"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cm", np.moveaxis(npzfile["cm"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("r", npzfile["r"], units="m")
        prob.set_val("chord", npzfile["chord"], units="m")
        prob.set_val("theta", npzfile["theta"], units="deg")

        # parameters
        prob.set_val("V_load", 12.0, units="m/s")
        prob.set_val("Omega_load", 7.0, units="rpm")
        prob.set_val("pitch_load", 2.0, units="deg")
        prob.set_val("azimuth_load", 3.0, units="deg")

        prob.set_val("Rhub", 1.0, units="m")
        prob.set_val("Rtip", 70.0, units="m")
        prob.set_val("hub_height", 100.0, units="m")
        prob.set_val("precone", 0.0, units="deg")
        prob.set_val("tilt", 0.0, units="deg")
        prob.set_val("yaw", 0.0, units="deg")
        prob.set_val("precurve", np.zeros(n_span), units="m")
        prob.set_val("precurveTip", 0.0, units="m")

        prob.set_val("rho", 1.225, units="kg/m**3")
        prob.set_val("mu", 1.81206e-5, units="kg/(m*s)")
        prob.set_val("shearExp", 0.25)
        prob.set_val("nBlades", 3)
        prob.set_val("nSector", 4)
        prob.set_val("tiploss", True)
        prob.set_val("hubloss", True)
        prob.set_val("wakerotation", True)
        prob.set_val("usecd", True)

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True)

        # Manually filter some entries out of the assert_check_partials call.
        # Will want to add this functionality to OpenMDAO itself at some point.
        new_check = {}
        for comp_name in check:
            new_check[comp_name] = {}
            for output_name, input_name in check[comp_name]:
                if "airfoil" not in input_name and "rho" not in input_name and "mu" not in input_name:
                    new_check[comp_name][(output_name, input_name)] = check[comp_name][(output_name, input_name)]

        assert_check_partials(new_check, rtol=5e-5, atol=10.0)

    @unittest.skip("Not useful and now OpenMDAO complains")
    def test_ccblade_twist(self):
        """
        Right now this just compares fd to fd so it is not a meaningful test.
        However, it ensures that we have the derivatives set up in the component
        to actually be finite differenced.
        """
        prob = om.Problem(reports=False)

        # Add some arbitrary inputs
        # Load in airfoil and blade shape inputs for NREL 5MW
        npzfile = np.load(
            os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "smaller_dataset.npz", allow_pickle=True
        )
        n_span = npzfile["r"].size
        n_aoa = npzfile["aoa"].size
        n_Re = npzfile["Re"].size

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["n_tab"] = 1

        modeling_options["assembly"] = {}
        modeling_options["assembly"]["number_of_blades"] = 3

        n_span, n_aoa, n_Re, n_tab = np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1).shape
        modeling_options["airfoils"] = {}
        modeling_options["airfoils"]["n_aoa"] = n_aoa
        modeling_options["airfoils"]["n_Re"] = n_Re
        modeling_options["airfoils"]["n_tab"] = n_tab

        opt_options = {}
        opt_options["design_variables"] = {}
        opt_options["design_variables"]["blade"] = {}
        opt_options["design_variables"]["blade"]["aero_shape"] = {}
        opt_options["design_variables"]["blade"]["aero_shape"]["chord"] = {}
        opt_options["design_variables"]["blade"]["aero_shape"]["chord"]["n_opt"] = 8
        opt_options["design_variables"]["blade"]["aero_shape"]["twist"] = {}
        opt_options["design_variables"]["blade"]["aero_shape"]["twist"]["n_opt"] = 8
        opt_options["design_variables"]["blade"]["aero_shape"]["twist"]["inverse"] = False
        opt_options["constraints"] = {}
        opt_options["constraints"]["blade"] = {}
        opt_options["constraints"]["blade"]["stall"] = {}
        opt_options["constraints"]["blade"]["stall"]["margin"] = 0.05233

        comp = CCBladeTwist(modeling_options=modeling_options, opt_options=opt_options)
        prob.model.add_subsystem("comp", comp, promotes=["*"])

        prob.setup(force_alloc_complex=True)

        prob.set_val("airfoils_aoa", npzfile["aoa"], units="deg")
        prob.set_val("airfoils_Re", npzfile["Re"])
        prob.set_val("airfoils_cl", np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cd", np.moveaxis(npzfile["cd"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cm", np.moveaxis(npzfile["cm"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("r", npzfile["r"], units="m")
        prob.set_val("chord", npzfile["chord"], units="m")

        prob.set_val("Rhub", 1.0, units="m")
        prob.set_val("Rtip", 70.0, units="m")
        prob.set_val("hub_height", 100.0, units="m")
        prob.set_val("precone", 0.0, units="deg")
        prob.set_val("tilt", 0.0, units="deg")
        prob.set_val("yaw", 0.0, units="deg")
        prob.set_val("precurve", np.zeros(n_span), units="m")
        prob.set_val("precurveTip", 0.0, units="m")

        prob.set_val("rho", 1.225, units="kg/m**3")
        prob.set_val("mu", 1.81206e-5, units="kg/(m*s)")
        prob.set_val("shearExp", 0.25)
        prob.set_val("nBlades", 3)
        prob.set_val("nSector", 4)
        prob.set_val("tiploss", True)
        prob.set_val("hubloss", True)
        prob.set_val("wakerotation", True)
        prob.set_val("usecd", True)

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True, step=1e-7)

        # Manually filter some entries out of the assert_check_partials call.
        # Will want to add this functionality to OpenMDAO itself at some point.
        new_check = {}
        for comp_name in check:
            new_check[comp_name] = {}
            for output_name, input_name in check[comp_name]:
                if not input_name in ["airfoil", "rho", "mu"]:
                    new_check[comp_name][(output_name, input_name)] = check[comp_name][(output_name, input_name)]

        assert_check_partials(new_check)  # , rtol=5e-5, atol=1e-4)

    def test_ccblade_standalone(self):
        """"""
        prob = om.Problem(reports=False)

        # Add some arbitrary inputs
        # Load in airfoil and blade shape inputs for NREL 5MW
        npzfile = np.load(
            os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "smaller_dataset.npz", allow_pickle=True
        )
        n_span = npzfile["r"].size
        n_aoa = npzfile["aoa"].size
        n_Re = npzfile["Re"].size

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["n_tab"] = 1

        modeling_options["assembly"] = {}
        modeling_options["assembly"]["number_of_blades"] = 3

        n_span, n_aoa, n_Re, n_tab = np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1).shape
        modeling_options["airfoils"] = {}
        modeling_options["airfoils"]["n_aoa"] = n_aoa
        modeling_options["airfoils"]["n_Re"] = n_Re
        modeling_options["airfoils"]["n_tab"] = n_tab

        comp = CCBladeEvaluate(modeling_options=modeling_options)
        prob.model.add_subsystem("comp", comp, promotes=["*"])

        prob.setup(force_alloc_complex=True)

        prob.set_val("airfoils_aoa", npzfile["aoa"], units="deg")
        prob.set_val("airfoils_Re", npzfile["Re"])
        prob.set_val("airfoils_cl", np.moveaxis(npzfile["cl"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cd", np.moveaxis(npzfile["cd"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("airfoils_cm", np.moveaxis(npzfile["cm"][:, :, :, np.newaxis], 0, 1))
        prob.set_val("r", npzfile["r"], units="m")
        prob.set_val("chord", npzfile["chord"], units="m")
        prob.set_val("theta", npzfile["theta"], units="deg")

        # parameters
        prob.set_val("V_load", 12.0, units="m/s")
        prob.set_val("Omega_load", 7.0, units="rpm")
        prob.set_val("pitch_load", 0.5, units="deg")

        prob.set_val("Rhub", 1.0, units="m")
        prob.set_val("Rtip", 70.0, units="m")
        prob.set_val("hub_height", 100.0, units="m")
        prob.set_val("precone", 0.1, units="deg")
        prob.set_val("tilt", 0.2, units="deg")
        prob.set_val("yaw", 0.2, units="deg")
        prob.set_val("precurve", np.linspace(0.0, 0.9, n_span), units="m")
        prob.set_val("precurveTip", 0.1, units="m")
        prob.set_val("presweep", np.linspace(0.0, 0.4, n_span), units="m")
        prob.set_val("presweepTip", 0.5, units="m")

        prob.set_val("rho", 1.225, units="kg/m**3")
        prob.set_val("mu", 1.81206e-5, units="kg/(m*s)")
        prob.set_val("shearExp", 0.25)
        prob.set_val("nBlades", 3)
        prob.set_val("nSector", 4)
        prob.set_val("tiploss", True)
        prob.set_val("hubloss", True)
        prob.set_val("wakerotation", True)
        prob.set_val("usecd", True)

        prob.run_model()

        check = prob.check_partials(out_stream=None, compact_print=True)

        # Manually filter some entries out of the assert_check_partials call.
        # Will want to add this functionality to OpenMDAO itself at some point.
        new_check = {}
        for comp_name in check:
            new_check[comp_name] = {}
            for output_name, input_name in check[comp_name]:
                if "airfoil" not in input_name and "rho" not in input_name and "mu" not in input_name:
                    new_check[comp_name][(output_name, input_name)] = check[comp_name][(output_name, input_name)]

        assert_check_partials(new_check, rtol=5e-4, atol=50.0)


if __name__ == "__main__":
    unittest.main()
