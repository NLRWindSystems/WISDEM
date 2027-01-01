"""Power curve and hub loads of a rotor whose blades are bent and twisted by their loads."""

import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

from wisdem.ccblade.ccblade_component import CCBladeEvaluate
from wisdem.rotorse.deflected_rotor import DeflectedHubLoads
from wisdem.rotorse.rotor_power import ComputePowerCurve
from wisdem.test.test_ccblade.test_om_gradients import assert_partials
from wisdem.test.test_rotorse.test_deflected_blade import inertia, matrices, problem
from wisdem.test.test_rotorse.test_rotor_power import NPZFILE, fillprob


def powercurve(cls=ComputePowerCurve, deflected=True, region3=True, stiffness=1.0, **values):
    """The rotor of the tests of the power curve, with flexible blades"""
    n_span, n_aoa, n_Re = NPZFILE["airfoils_cl"].shape
    options = dict(n_span=n_span, n_aoa=n_aoa, n_Re=n_Re, regulation_reg_III=region3, fix_pitch_regI12=False, n_pc=10, n_pc_spline=10)
    options["aeroelastic_performance"] = deflected
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", cls(modeling_options={"WISDEM": {"RotorSE": options}}), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    r, chord = NPZFILE["r"], NPZFILE["chord"]
    s = (r - r[0]) / (r[-1] - r[0])
    thin = (1.0 - 0.9 * s) ** 2
    inputs = dict(omega_min=8.0, max_allowable_blade_tip_speed=80.0, tsr_operational=8.0, section_offset_y=(0.45 - 0.1 * s) * chord)
    inputs["K"] = stiffness * matrices(1e10 * thin, 1.5e10 * thin**1.5, 1e10 * thin**2, 3e8 * thin**2, 6e8 * thin, 1.2e9 * thin,
                                       (0.05, 0.3 - 0.2 * s), (0.03, -0.1), 1e7 * thin**2)  # fmt: skip
    inputs["I"] = inertia(700.0 * thin, (0.02, 0.35 - 0.2 * s), 900.0 * thin**2, 300.0 * thin**2)
    inputs.update(values)
    if cls is ComputePowerCurve:
        fillprob(prob, 10, n_span)
    else:
        names = {k.split(".")[-1] for k, _ in prob.model.list_inputs(out_stream=None, prom_name=True)}
        rotor = powercurve()
        for k in names | set(prob.model.comp._discrete_inputs):
            if k not in inputs:
                prob[k] = rotor[k]
    for k, v in inputs.items():
        try:
            prob[k] = v
        except KeyError:
            pass
    prob.run_model()
    return prob


def at(prob, i, pitch=0.0, **values):
    """Hub loads at a point of a power curve"""
    load = dict(V_load=prob["V"][i], Omega_load=prob["Omega"][i], pitch_load=prob["pitch"][i] + pitch)
    return powercurve(DeflectedHubLoads, **load, **values)


class TestHubLoads(unittest.TestCase):
    def test_partials(self):
        prob = problem(DeflectedHubLoads)
        rigid = problem(CCBladeEvaluate)
        self.assertGreater(abs(prob["Fhub"][0] / rigid["Fhub"][0] - 1), 0.02)  # the deflection has an effect
        assert_partials(prob.model.comp)

    def test_stiff_blade(self):
        prob = problem(DeflectedHubLoads, K=1e6 * problem()["K"])
        rigid = problem(CCBladeEvaluate)
        for k in ("P", "Mb", "Fhub", "Mhub", "CP", "CMb", "CFhub", "CMhub"):
            npt.assert_allclose(prob[k], rigid[k], atol=1e-4 * np.max(np.abs(rigid[k])), err_msg=k)

    def test_same_shape(self):
        """In a uniform wind without weight, the shape is that of the loads along the blade at any azimuth"""
        steady = dict(tilt=0.0, yaw=0.0, shearExp=0.0)
        blade = problem(**steady)
        light = blade["I"] * 1e-6
        blade = problem(I=light, azimuth_load=70.0, **steady)
        prob = problem(DeflectedHubLoads, I=light, **steady)
        rotor = prob.model.comp.make_rotor(prob.model.comp._inputs, dict(prob.model.comp._discrete_inputs.items())).rotor
        x = rotor.shapes(*(np.array([v]) for v in (9.0, 9.0, 1.0)))[0]
        npt.assert_allclose(x[3 * rotor.n :], blade["twist_deflection"], atol=1e-4)


class TestPowerCurve(unittest.TestCase):
    def test_operating_points(self):
        """Every point fulfils the equation that defines it, with the shape of the blades at that point"""
        prob = powercurve(peak_thrust_shaving=0.9)
        points = prob.model.comp._solution[1]
        V, pitch, kind = prob["V"], prob["pitch"], points["kind"]
        npt.assert_allclose(prob["P"][V >= prob["rated_V"]], prob["rated_power"][0], rtol=1e-7)
        self.assertTrue({"fixed", "thrust", "power"} <= set(kind))
        npt.assert_allclose(prob["T"][kind == "thrust"], points["max_T"][0], rtol=1e-7)
        for i in (2, len(V) - 1):
            alone = at(prob, i)
            npt.assert_allclose(prob["P_aero"][i], alone["P"][0], rtol=1e-7)
            npt.assert_allclose(prob["T"][i], alone["Fhub"][0], rtol=1e-7)
            npt.assert_allclose(prob["Ct_aero"][i], alone["CFhub"][0], rtol=1e-7)
        rigid = powercurve(deflected=False, peak_thrust_shaving=0.9)
        self.assertGreater(np.max(np.abs(rigid["pitch"] - pitch)), 0.3)

    def test_best_pitch(self):
        """The largest power counts the change of the shape with the pitch angle"""
        prob = powercurve(control_pitch=5.0, min_pitch_limit=-6.0)
        i = np.flatnonzero(prob.model.comp._solution[1]["kind"] == "best")
        self.assertGreater(len(i), 0)
        i = i[0]
        P = [at(prob, i, d)["P"][0] for d in (-0.01, 0.0, 0.01)]
        self.assertGreater(P[1], max(P[0], P[2]))
        top = 0.01 * (P[0] - P[2]) / (2.0 * (P[0] + P[2] - 2.0 * P[1]))  # of a parabola
        self.assertLess(abs(top), 1e-4)

    def test_stiff_blade(self):
        prob, rigid = powercurve(stiffness=1e6), powercurve(deflected=False)
        for k in ("P", "T", "Q", "M", "Cp", "Ct_aero", "rated_V", "aoa_regII", "ax_induct_rotor"):
            npt.assert_allclose(prob[k], rigid[k], atol=2e-4 * np.max(np.abs(rigid[k])), err_msg=k)
        npt.assert_allclose(prob["pitch"], rigid["pitch"], atol=2e-3)

    def test_partials(self):
        for values in (
            dict(peak_thrust_shaving=0.9),
            dict(control_pitch=5.0, min_pitch_limit=-6.0),
            dict(region3=False),
        ):
            with self.subTest(**values):
                # the pitch angles of largest power come from second derivatives, which show the tolerance of the shape
                assert_partials(powercurve(**values).model.comp, tol=5e-5, floor=1e-4)


if __name__ == "__main__":
    unittest.main()
