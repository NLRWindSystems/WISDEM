import os
import unittest
import warnings

import numpy as np
import openmdao.api as om
import numpy.testing as npt

import wisdem.rotorse.rotor_power as rp
from wisdem.test.test_ccblade.test_om_gradients import assert_partials

# Load in airfoil and blade shape inputs for NREL 5MW
ARCHIVE = os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "debug.npz"
NPZFILE = np.load(ARCHIVE)


def fillprob(prob, n_pc, n_span):
    prob.setup()
    for k in NPZFILE.files:
        if k in ["generator_efficiency","lss_rpm"]:
            continue
        prob[k] = NPZFILE[k]

    prob.set_val("v_min", 4.0, units="m/s")
    prob.set_val("v_max", 25.0, units="m/s")
    prob.set_val("rated_power", 5e6, units="W")
    prob.set_val("omega_min", 0.0, units="rpm")
    prob.set_val("omega_max", 100.0, units="rpm")
    prob.set_val("max_allowable_blade_tip_speed", 90.0, units="m/s")
    prob.set_val("tsr_operational", 10.0)
    prob.set_val("control_pitch", 0.0, units="deg")
    prob.set_val("gearbox_efficiency", 0.975)
    prob.set_val("generator_efficiency", 0.975 * np.ones(n_pc))
    prob.set_val("lss_rpm", np.linspace(0.1, 100, n_pc))
    prob.set_val("drivetrainType", "GEARED")

    prob.set_val("Rhub", 1.0, units="m")
    prob.set_val("Rtip", 70.0, units="m")
    prob.set_val("hub_height", 100.0, units="m")
    prob.set_val("precone", 0.0, units="deg")
    prob.set_val("tilt", 0.0, units="deg")
    prob.set_val("yaw", 0.0, units="deg")
    prob.set_val("precurve", np.zeros(n_span), units="m")
    prob.set_val("precurveTip", 0.0, units="m")
    prob.set_val("presweep", np.zeros(n_span), units="m")
    prob.set_val("presweepTip", 0.0, units="m")

    prob.set_val("shearExp", 0.25)
    prob.set_val("nSector", 4)
    prob.set_val("tiploss", True)
    prob.set_val("hubloss", True)
    prob.set_val("wakerotation", True)
    prob.set_val("usecd", True)

    return prob


class TestServo(unittest.TestCase):
    def testGust(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}

        myobj = rp.GustETM(std=2.5)

        inputs["V_mean"] = 10.0 * np.ones(1)
        inputs["V_hub"] = 15.0 * np.ones(1)
        discrete_inputs["turbulence_class"] = "A"
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        sigma = 0.32 * (0.072 * 8.0 * 3.5 + 10.0)
        expect = 15.0 + 2.5 * sigma
        self.assertEqual(outputs["V_gust"], expect)

        # Test lower case
        discrete_inputs["turbulence_class"] = "c"
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        sigma = 0.24 * (0.072 * 8.0 * 3.5 + 10.0)
        expect = 15.0 + 2.5 * sigma
        self.assertEqual(outputs["V_gust"], expect)

        # Test bad class
        discrete_inputs["turbulence_class"] = "d"
        try:
            myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        except ValueError:
            self.assertTrue(True)

    def testStall(self):
        inputs = {}
        outputs = {}

        myobj = rp.NoStallConstraint()

        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape

        inputs["airfoils_cl"] = NPZFILE["airfoils_cl"]
        inputs["airfoils_cd"] = NPZFILE["airfoils_cd"]
        inputs["airfoils_cm"] = NPZFILE["airfoils_cm"]
        inputs["airfoils_aoa"] = NPZFILE["airfoils_aoa"]
        inputs["min_s"] = 0.25
        r = NPZFILE["r"]
        r_hub = NPZFILE["r"][0]
        r_tip = NPZFILE["r"][-1]
        inputs["s"] = (r - r_hub) / (r_tip - r_hub)
        inputs["aoa_along_span"] = 7. * np.ones(len(r))
        inputs["stall_margin"] = np.array([ 3. ])

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re

        outputs["stall_angle_along_span"] = np.zeros(len(r))
        outputs["no_stall_constraint"] = np.zeros(len(r))

        myobj.compute(inputs, outputs)

        ref_no_stall_constraint = np.array([0.        , 0.        , 0.        , 0.        , 0.        ,
            0.        , 0.        , 0.70033738, 0.75218097, 0.79315049,
            0.82765667, 0.86538097, 0.95065128, 1.04466023, 1.09225808,
            1.11726308, 1.13587504, 1.13809885, 1.13778982, 1.12488231,
            1.07696038, 1.07288003, 1.07288003, 1.07288003, 1.07288003,
            1.07288003, 1.07288003, 1.07288003, 1.07288003, 1.07288003])
        
        ref_stall_angle_along_span = np.array([1.00000000e-06, 6.20764268e+01, 3.05626324e+00, 3.71512410e+01,
            2.65640306e+01, 2.13870345e+01, 1.55639231e+01, 1.42788322e+01,
            1.32946730e+01, 1.26079478e+01, 1.20823046e+01, 1.15556042e+01,
            1.05191044e+01, 9.57249039e+00, 9.15534539e+00, 8.95044341e+00,
            8.80378528e+00, 8.78658297e+00, 8.78896951e+00, 8.88981886e+00,
            9.28539266e+00, 9.32070663e+00, 9.32070663e+00, 9.32070663e+00,
            9.32070663e+00, 9.32070663e+00, 9.32070663e+00, 9.32070663e+00,
            9.32070663e+00, 9.32070663e+00])
        
        npt.assert_almost_equal(outputs["no_stall_constraint"], ref_no_stall_constraint)
        npt.assert_almost_equal(outputs["stall_angle_along_span"], ref_stall_angle_along_span)

    def testRegulationTrajectory(self):
        prob = om.Problem(reports=False)

        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        n_pc = 22

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"] = True
        modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"] = False
        modeling_options["WISDEM"]["RotorSE"]["n_pc"] = n_pc
        modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"] = n_pc

        prob.model.add_subsystem(
            "powercurve", rp.RegulatedPowerCurve(modeling_options=modeling_options), promotes=["*"]
        )
        prob = fillprob(prob, n_pc, n_span)

        # All reg 2: no maxTS, no max rpm, no power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob.run_model()

        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, n_pc)))))
        grid1 = (grid0 - grid0[0]) / (grid0[-1] - grid0[0])
        V_expect0 = grid1 * (prob["v_max"] - prob["v_min"]) + prob["v_min"]
        V_spline = np.linspace(prob["v_min"], prob["v_max"], n_pc)
        irated = 12

        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        npt.assert_equal(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_tsr)
        npt.assert_equal(prob["pitch"], np.zeros(n_pc))
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_allclose(prob["Cp"], prob["Cp"][0])
        npt.assert_allclose(prob["Cp_aero"], prob["Cp_aero"][0])
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp, myCp[0], rtol=1e-6)
        self.assertGreater(myCp[0], 0.4)
        self.assertGreater(0.5, myCp[0])
        npt.assert_allclose(myCp, prob["Cp"], rtol=1e-6)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_tsr[-1], 5)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)

        # Test no maxTS, max rpm, no power limit
        prob["omega_max"] = 15.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, 15.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][(irated + 1) :])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertAlmostEqual(prob["rated_V"], V_expect1[-1], 3)
        self.assertAlmostEqual(prob["rated_Omega"][0], 15.0)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1])  # the last point, because rated power is not reached
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

        # Test maxTS, no max rpm, no power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 105.0
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 105./10.
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, 105.0 / 70.0 / 2 / np.pi * 60)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][irated:])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_expect[-1])
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

        # Test no maxTS, no max rpm, power limit, no peak shaving
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e4
        prob["rated_power"] = 5e6
        prob["peak_thrust_shaving"] = 1.0
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, prob["rated_Omega"])
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][(irated + 1) :])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:irated], prob["P"][1 : (irated + 1)])
        npt.assert_allclose(prob["P"][irated:], 5e6, rtol=1e-4, atol=0)
        # npt.assert_array_less(prob['Q'], prob['Q'][1:])
        npt.assert_array_less(prob["T"], prob["T"][irated] + 1e-1)
        # print('RATED T',prob["T"][irated])
        # self.assertEqual(prob['rated_V'], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_expect[-1])
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

        # Test min & max rpm, no power limit
        prob["omega_min"] = 7.0
        prob["omega_max"] = 15.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 15.*70*2*np.pi/(10.*60.)
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.maximum(np.minimum(Omega_tsr, 15.0), 7.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_array_less(-1e-12, prob["pitch"][Omega_expect != Omega_tsr])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], 15.0)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr], myCp[6])
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr], prob["Cp"][Omega_expect == Omega_tsr])

        # Test min & max rpm, normal power
        prob["omega_min"] = 7.0
        prob["omega_max"] = 14.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 5e6
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 14.*70*2*np.pi/(10.*60.)
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.maximum(np.minimum(Omega_tsr, 14.0), 7.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_array_less(-1e-12, prob["pitch"][Omega_expect != Omega_tsr])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:irated], prob["P"][1 : (irated + 1)])
        npt.assert_allclose(prob["P"][irated:], 5e6, rtol=1e-4, atol=0)
        npt.assert_array_less(prob["T"], prob["T"][irated] + 1e-1)
        self.assertAlmostEqual(prob["rated_Omega"][0], 14.0)
        self.assertLess(0.0, prob["rated_pitch"])
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr][:-1], myCp[6])
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr][:-1], prob["Cp"][Omega_expect == Omega_tsr][:-1])

        # Test fixed pitch
        prob["omega_min"] = 0.0
        prob["omega_max"] = 15.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob["control_pitch"] = 5.0
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 15.*70*2*np.pi/(10.*60.)
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, 15.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 5.0)
        npt.assert_array_less(-1e-12, prob["pitch"][irated:])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertAlmostEqual(prob["rated_V"], V_expect1[-1], 3)
        self.assertAlmostEqual(prob["rated_Omega"][0], 15.0)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1])  # the last point, because rated power is not reached
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

    def testRegulationTrajectoryNoRegion3(self):
        prob = om.Problem(reports=False)

        # Load in airfoil and blade shape inputs for NREL 5MW
        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        n_pc = 22

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"] = False
        modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"] = False
        modeling_options["WISDEM"]["RotorSE"]["n_pc"] = n_pc
        modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"] = n_pc

        prob.model.add_subsystem(
            "powercurve", rp.RegulatedPowerCurve(modeling_options=modeling_options), promotes=["*"]
        )
        prob = fillprob(prob, n_pc, n_span)

        # All reg 2: no maxTS, no max rpm, no power limit, no peak shaving
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob["peak_thrust_shaving"] = 1.0
        prob.run_model()

        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, n_pc)))))
        grid1 = (grid0 - grid0[0]) / (grid0[-1] - grid0[0])
        V_expect0 = grid1 * (prob["v_max"] - prob["v_min"]) + prob["v_min"]
        V_spline = np.linspace(prob["v_min"], prob["v_max"], n_pc)
        irated = 12

        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        npt.assert_equal(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_tsr)
        npt.assert_equal(prob["pitch"], np.zeros(n_pc))
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_allclose(prob["Cp"], prob["Cp"][0], rtol=1e-6)
        npt.assert_allclose(prob["Cp_aero"], prob["Cp_aero"][0])
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp, myCp[0], rtol=1e-6)
        self.assertGreater(myCp[0], 0.4)
        self.assertGreater(0.5, myCp[0])
        npt.assert_allclose(myCp, prob["Cp"], rtol=1e-6)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_tsr[-1], 5)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)

        # Test no maxTS, no max rpm, power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e4
        prob["rated_power"] = 5e6
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, prob["rated_Omega"])
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"], 0.0)
        # npt.assert_array_less(0.0, np.abs(prob['pitch'][(irated+1):]))
        npt.assert_allclose(prob["Cp"][: (irated + 1)], prob["Cp_aero"][: (irated + 1)] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:irated], prob["P"][1 : (irated + 1)])
        npt.assert_allclose(prob["P"][irated:], 5e6, rtol=1e-6, atol=0)
        # npt.assert_equal(prob['Q'][(irated+1):], prob['Q'][irated])
        npt.assert_equal(prob["T"][(irated + 1) :], 0.0)
        npt.assert_array_less(prob["T"], prob["T"][irated] + 1e-1)
        # self.assertEqual(prob['rated_V'], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_expect[-1])
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

    def testRegulationTrajectory_PeakShaving(self):
        prob = om.Problem(reports=False)

        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        n_pc = 22

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"] = True
        modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"] = False
        modeling_options["WISDEM"]["RotorSE"]["n_pc"] = n_pc
        modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"] = n_pc

        prob.model.add_subsystem(
            "powercurve", rp.RegulatedPowerCurve(modeling_options=modeling_options), promotes=["*"]
        )
        prob = fillprob(prob, n_pc, n_span)

        # All reg 2: no maxTS, no max rpm, no power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob["peak_thrust_shaving"] = 0.8
        prob.run_model()

        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, n_pc)))))
        grid1 = (grid0 - grid0[0]) / (grid0[-1] - grid0[0])
        V_expect0 = grid1 * (prob["v_max"] - prob["v_min"]) + prob["v_min"]
        V_spline = np.linspace(prob["v_min"], prob["v_max"], n_pc)
        irated = 12

        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        npt.assert_equal(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_tsr)
        npt.assert_equal(prob["pitch"], np.zeros(n_pc))
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_allclose(prob["Cp"], prob["Cp"][0], rtol=1e-6)
        npt.assert_allclose(prob["Cp_aero"], prob["Cp_aero"][0])
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp, myCp[0], rtol=1e-6)
        self.assertGreater(myCp[0], 0.4)
        self.assertGreater(0.5, myCp[0])
        npt.assert_allclose(myCp, prob["Cp"], rtol=1e-6)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_tsr[-1], 5)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)

        # Test no maxTS, max rpm, no power limit
        prob["omega_max"] = 15.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, 15.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][(irated + 1) :])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertAlmostEqual(prob["rated_V"], V_expect1[-1], 3)
        self.assertAlmostEqual(prob["rated_Omega"][0], 15.0)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1])  # the last point, because rated power is not reached
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

        # Test maxTS, no max rpm, no power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 105.0
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 105./10.
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, 105.0 / 70.0 / 2 / np.pi * 60)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_equal(prob["pitch"][:irated], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][irated:])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_expect[-1])
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[:irated], myCp[0])
        npt.assert_allclose(myCp[:irated], prob["Cp"][:irated])

        # Test no maxTS, no max rpm, power limit
        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 1e4
        prob["rated_power"] = 5e6
        prob["peak_thrust_shaving"] = 1.0
        prob.run_model()
        T_peak = max(prob["T"])
        prob["peak_thrust_shaving"] = 0.8
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.minimum(Omega_tsr, prob["rated_Omega"])
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"][:irated], Omega_expect[:irated])
        npt.assert_equal(prob["pitch"][: (irated - 1)], 0.0)
        npt.assert_array_less(-1e-12, prob["pitch"][irated:])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:irated], prob["P"][1 : (irated + 1)])
        npt.assert_allclose(prob["P"][irated:], 5e6, rtol=1e-4, atol=0)
        npt.assert_array_less(prob["T"], 1.01 * prob["peak_thrust_shaving"][0] * T_peak) # within 1%
        self.assertAlmostEqual(prob["rated_Omega"][0], Omega_expect[-1])
        self.assertGreater(prob["rated_pitch"], 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[: (irated - 1)], myCp[0])
        npt.assert_allclose(myCp[: (irated - 1)], prob["Cp"][: (irated - 1)])

        # Test min & max rpm, no power limit
        prob["omega_min"] = 7.0
        prob["omega_max"] = 15.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 1e16
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 15.*70*2*np.pi/(10.*60.)
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.maximum(np.minimum(Omega_tsr, 15.0), 7.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_array_less(-1e-12, prob["pitch"][Omega_expect != Omega_tsr])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:-2], prob["P"][1:-1])
        npt.assert_array_less(prob["Q"][:-2], prob["Q"][1:-1])
        npt.assert_array_less(prob["T"][:-2], prob["T"][1:-1])
        self.assertEqual(prob["rated_V"], V_expect1[-1])
        self.assertAlmostEqual(prob["rated_Omega"][0], 15.0)
        self.assertEqual(prob["rated_pitch"], prob["pitch"][-1] if prob["rated_power"] > 1e10 else 0.0)
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr], myCp[6])
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr], prob["Cp"][Omega_expect == Omega_tsr])

        # Test min & max rpm, normal power
        prob["omega_min"] = 7.0
        prob["omega_max"] = 14.0
        prob["max_allowable_blade_tip_speed"] = 1e5
        prob["rated_power"] = 5e6
        prob.run_model()
        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        # V_expect1[irated] = 14.*70*2*np.pi/(10.*60.)
        Omega_tsr = V_expect1 * 10 * 60 / 70.0 / 2.0 / np.pi
        Omega_expect = np.maximum(np.minimum(Omega_tsr, 14.0), 7.0)
        npt.assert_allclose(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())
        npt.assert_allclose(prob["Omega"], Omega_expect)
        npt.assert_array_less(-1e-12, prob["pitch"][Omega_expect != Omega_tsr])
        npt.assert_array_almost_equal(prob["Cp"], prob["Cp_aero"] * 0.975 * 0.975)
        npt.assert_array_less(prob["P"][:irated], prob["P"][1 : (irated + 1)])
        npt.assert_allclose(prob["P"][irated:], 5e6, rtol=1e-4, atol=0)
        npt.assert_array_less(prob["T"], 0.8 * 880899)  # From print out in first test
        self.assertAlmostEqual(prob["rated_Omega"][0], 14.0)
        self.assertLess(0.0, prob["rated_pitch"])
        myCp = prob["P"] / (0.5 * 1.225 * V_expect1**3.0 * np.pi * 70**2)
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr][:-1], myCp[6])
        npt.assert_allclose(myCp[Omega_expect == Omega_tsr][:-1], prob["Cp"][Omega_expect == Omega_tsr][:-1])

    def testRegulationTrajectory_PeakShavingRegion3(self):
        # Points above the thrust limit are solved with a thrust constraint.
        prob = om.Problem(reports=False)

        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        n_pc = 20

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"] = True
        modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"] = False
        modeling_options["WISDEM"]["RotorSE"]["n_pc"] = n_pc
        modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"] = n_pc

        prob.model.add_subsystem(
            "powercurve", rp.RegulatedPowerCurve(modeling_options=modeling_options), promotes=["*"]
        )
        prob = fillprob(prob, n_pc, n_span)

        prob["omega_max"] = 1e3
        prob["max_allowable_blade_tip_speed"] = 80.0
        prob["rated_power"] = 5e6
        prob["peak_thrust_shaving"] = 1.0
        prob.run_model()
        T_peak = max(prob["T"])

        prob["peak_thrust_shaving"] = 0.5
        with warnings.catch_warnings():
            # Surface the numpy >= 2.5 error as a failure on older numpy too
            warnings.filterwarnings("error", message=".*ndim > 0.*", category=DeprecationWarning)
            prob.run_model()

        # Rated power is reached at the thrust limit, so that all region 3 points can have rated power below the limit
        reg3 = prob["V"] > prob["rated_V"]
        npt.assert_allclose(prob["P"][reg3], 5e6, rtol=1e-8)
        npt.assert_allclose(prob["rated_T"], 0.5 * T_peak, rtol=1e-8)
        npt.assert_array_less(prob["T"], (1 + 1e-8) * 0.5 * T_peak)

    def powercurve(self, region3=True, loss=None, **values):
        """With loss, a factor on losses that depend on speed and power, the efficiency is given for both."""
        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        options = dict(n_span=n_span, n_aoa=n_aoa, n_Re=n_Re, regulation_reg_III=region3, fix_pitch_regI12=False, n_pc=20, n_pc_spline=20)
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("c", rp.ComputePowerCurve(modeling_options={"WISDEM": {"RotorSE": options}, "flags": {"generator": loss is not None}}), promotes=["*"])
        prob = fillprob(prob, 20, n_span)
        if loss is not None:
            prob["lss_rpm"] = np.linspace(8.0, 80.0 / prob["Rtip"][0] * 30.0 / np.pi, 20)  # up to the rated speed
            x, n = prob["lss_rpm"] / prob["lss_rpm"][-1], len(prob["map_load"])
            prob["map_load"] = load = (np.arange(1, n + 1) / n) ** 2
            prob["generator_efficiency_map"] = np.ravel([0.94 - loss * (0.005 * s**2 / load + 0.03 * load / s**2) for s in x])
        prob["omega_min"], prob["max_allowable_blade_tip_speed"], prob["tsr_operational"] = 8.0, 80.0, 8.0
        for k, v in values.items():
            prob[k] = v
        prob.run_model()
        return prob

    def testOperatingPoints(self):
        """Every point fulfils the equation that defines it."""
        for shaving in (1.0, 0.8):
            for pitch in (0.0, -6.0):
                with self.subTest(shaving=shaving, pitch=pitch):
                    prob = self.powercurve(peak_thrust_shaving=shaving, control_pitch=pitch)
                    points, curve = prob.model.c._solution[1:]
                    V, rpm, x, kind = prob["V"], prob["Omega"], prob["pitch"], points["kind"]
                    P, T = prob["P"] / prob["rated_power"], prob["T"]
                    self.assertTrue({"best", "power"} <= set(kind))
                    npt.assert_allclose(P[V >= prob["rated_V"]], 1.0, rtol=1e-8)
                    npt.assert_array_less(P[V < prob["rated_V"]], 1.0)
                    if shaving < 1.0:
                        self.assertIn("thrust", kind)
                        npt.assert_allclose(T[kind == "thrust"], points["max_T"], rtol=1e-8)
                        npt.assert_array_less(T, points["max_T"] * (1 + 1e-8))
                    for i in np.flatnonzero(kind == "best"):  # no pitch angle gives more power
                        grid = np.arange(pitch, pitch + 20.0, 0.02)
                        most = curve.run(np.full(len(grid), V[i]), np.full(len(grid), rpm[i]), grid).P.max()
                        self.assertGreater(P[i], most * (1 - 1e-6))
                        self.assertLess(abs(curve.slopes(V[i : i + 1], rpm[i : i + 1], x[i : i + 1]).P_x[0]), 1e-8)

    def testEfficiencyMap(self):
        """The efficiency at each wind speed is that of the generator at the speed and the power of the rotor there."""
        prob = self.powercurve(loss=1.0)
        s, eff = prob["Omega"] / prob["lss_rpm"][-1], prob["P"] / prob["P_aero"]
        rated = np.argmax(prob["P_aero"])
        load = prob["P_aero"] / prob["P_aero"][rated]
        self.assertLess(load[0], 0.5 * s[0] ** 3)  # the smallest rotor speed takes much more power away than the wind has
        expected = 0.94 - (0.005 * s**2 / load + 0.03 * load / s**2)
        inside = (load > prob["map_load"][0]) & (s < 1.0)
        self.assertGreater(np.sum(inside), 5)
        npt.assert_allclose(eff[inside] / prob["gearbox_efficiency"], expected[inside], atol=2e-3)
        npt.assert_allclose(prob["P"][prob["V"] >= prob["rated_V"]], 5e6, rtol=1e-8)
        # Without an effect of the power it is the table by speed
        prob, table = self.powercurve(loss=0.0), self.powercurve(generator_efficiency=np.full(20, 0.94))
        for k in ("P", "pitch", "rated_V", "Omega"):
            npt.assert_allclose(prob[k], table[k], rtol=1e-8, atol=1e-8, err_msg=k)

    def testPitchLimit(self):
        """The limit of the pitch angle has no effect in region 2, and bounds the pitch angle where it is searched for."""
        for limit in (-6.0, 3.0):
            prob = self.powercurve(control_pitch=5.0, min_pitch_limit=limit)
            kind = prob.model.c._solution[1]["kind"]
            self.assertIn("fixed", kind)
            npt.assert_array_equal(prob["pitch"][kind == "fixed"], 5.0)
            self.assertIn("best" if limit < 0.0 else "lowest", kind)
            npt.assert_array_equal(prob["pitch"][kind == "lowest"], limit)
            self.assertLess(np.min(prob["pitch"]), 5.0)
            npt.assert_array_less(limit - 1e-12, prob["pitch"])
        # a limit above the pitch angle of region 2 has no effect
        low, high = (self.powercurve(control_pitch=-3.0, min_pitch_limit=x) for x in (-3.0, 0.0))
        npt.assert_array_equal(low["pitch"], high["pitch"])

    def testThrustLimitIsContinuous(self):
        """The thrust limit has no step where rated power moves from below to above the wind speed of the tip speed limit."""
        # The pitch angle of region 2 is far from the best one, so that the blades start to pitch once the rotor speed is limited
        tips = np.linspace(80.0, 95.0, 31)
        limit, limited = [], []
        for tip in tips:
            prob = self.powercurve(peak_thrust_shaving=0.8, control_pitch=-3.0, max_allowable_blade_tip_speed=tip)
            limit.append(prob.model.c._solution[1]["max_T"])
            limited.append(prob["rated_Omega"][0] * np.pi / 30 * prob["Rtip"][0] > tip * (1 - 1e-6))
        self.assertEqual(set(limited), {True, False})
        self.assertLess(np.max(np.abs(np.diff(limit))) / np.mean(limit), 0.01)

    def testDerivatives(self):
        for shaving in (1.0, 0.8):
            with self.subTest(shaving=shaving):
                prob = self.powercurve(peak_thrust_shaving=shaving)
                n = len(prob["chord"])
                change = {"chord": 0.3 * prob["chord"], "theta": np.linspace(2.0, 1.0, n), "rated_power": 0.1 * prob["rated_power"]}
                comp = prob.model.c
                x = {k: comp._inputs[k].copy() for k in comp._inputs}
                d = comp.directional_derivative(x, change)
                out = []
                for h in (1e-5, -1e-5):
                    for k in change:
                        prob[k] = x[k] + h * change[k]
                    prob.run_model()
                    out.append({k: prob[k].copy() for k in d})
                for k in ("V", "Omega", "pitch", "P", "T", "Q", "rated_V", "rated_pitch", "rated_T", "Cp_regII", "ax_induct_rotor"):
                    fd = (out[0][k] - out[1][k]) / 2e-5
                    npt.assert_allclose(d[k], fd, atol=1e-4 * max(np.max(np.abs(fd)), 1e-3 * np.max(np.abs(out[0][k]))), err_msg=k)

    def testPartialsPowerCurve(self):
        """Derivatives for all inputs, with the pitch angles and rated conditions from each kind of equation."""
        cases = {
            "region 3": {},
            "no region 3": dict(region3=False),
            "thrust limit": dict(peak_thrust_shaving=0.8),
            "smallest pitch angle": dict(control_pitch=5.0, min_pitch_limit=3.0),
            "table of efficiency from the power": dict(lss_rpm=np.zeros(20)),
            "no limit on the tip speed": dict(max_allowable_blade_tip_speed=0.0, omega_max=11.0),
            "efficiency by speed and power": dict(loss=1.0),
            "efficiency by speed and power, thrust limit": dict(loss=1.0, peak_thrust_shaving=0.8),
        }
        for name, values in cases.items():
            with self.subTest(name):
                # errors are relative to the change of an output, and solutions are exact to about 1e-9 of their values
                assert_partials(self.powercurve(**values).model.c, tol=1e-5)

    def testPartialsNotRated(self):
        comp = self.powercurve(rated_power=1e12).model.c
        x = {k: comp._inputs[k].copy() for k in comp._inputs}
        # not rated_power: it has no effect, except for noise
        assert_partials(comp, [{k: 0.1 * x[k]} for k in ("chord", "theta", "Rtip", "v_max", "airfoils_cl", "airfoils_cd")], tol=1e-5)

    def testPartialsSplines(self):
        curve = self.powercurve().model.c
        options = {"WISDEM": {"RotorSE": dict(n_pc=20, n_pc_spline=200)}}
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("c", rp.ComputeSplines(modeling_options=options), promotes=["*"])
        prob.setup(force_alloc_complex=True)
        prob["v_min"], prob["v_max"] = 4.0, 25.0
        for k in ("V", "P", "Omega"):
            prob[k] = curve._outputs[k]
        prob.run_model()
        # the splines have kinks where the data is flat, so use changes of the power curve that a design can have
        x = {k: curve._inputs[k].copy() for k in curve._inputs}
        directions = [{"v_min": np.ones(1)}, {"v_max": np.ones(1)}]
        for k in ("rated_power", "chord", "max_allowable_blade_tip_speed", "omega_min"):
            d = curve.directional_derivative(x, {k: 0.1 * x[k]})
            directions.append({k: d[k] for k in ("V", "P", "Omega")})
        assert_partials(prob.model.c, directions)

    def testPartialsStall(self):
        (n_span, n_aoa, n_Re) = NPZFILE["airfoils_cl"].shape
        options = {"WISDEM": {"RotorSE": dict(n_span=n_span, n_aoa=n_aoa, n_Re=n_Re)}}
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("c", rp.NoStallConstraint(modeling_options=options), promotes=["*"])
        prob.setup(force_alloc_complex=True)
        for k in ("airfoils_cl", "airfoils_cd", "airfoils_cm", "airfoils_aoa"):
            prob[k] = NPZFILE[k]
        prob["s"], prob["aoa_along_span"] = np.linspace(0.0, 1.0, n_span), np.linspace(9.0, 5.0, n_span)
        prob.run_model()
        assert_partials(prob.model.c)

    def testPartialsGustAEP(self):
        prob = om.Problem(reports=False)
        prob.model.add_subsystem("gust", rp.GustETM(std=2.5))
        prob.model.add_subsystem("aep", rp.AEP(nspline=30))
        prob.setup(force_alloc_complex=True)
        prob["gust.V_mean"], prob["gust.V_hub"], prob["gust.turbulence_class"] = 10.0, 15.0, "b"
        v = np.linspace(0.0, 1.0, 30)
        prob["aep.CDF_V"], prob["aep.P"], prob["aep.lossFactor"] = v**2, 5e6 * np.minimum(1.0, 2 * v) ** 3, 0.85
        prob.run_model()
        assert_partials(prob.model.gust)
        assert_partials(prob.model.aep)

    def testFinePitch(self):
        """The rotor reaches rated power at the rated wind speed with a pitch angle of region 2 that is not zero."""
        prob = self.powercurve(
            control_pitch=3.0,
            min_pitch_limit=3.0,
            peak_thrust_shaving=1.0,
            max_allowable_blade_tip_speed=200.0,
        )
        i = np.argmin(np.abs(prob["V"] - prob["rated_V"]))
        self.assertEqual(prob["pitch"][i], 3.0)
        npt.assert_allclose(prob["P"][i], prob["rated_power"][0], rtol=1e-4)
        self.assertAlmostEqual(prob["P"][-1] / prob["rated_power"][0], 1.0, 4)

    def testRegulationTrajectory_reindex(self):
        prob = om.Problem(reports=False)

        debug_archive = os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "debug.npz"
        debug_npz = np.load(debug_archive)

        (n_span, n_aoa, n_Re) = debug_npz["airfoils_cl"].shape
        n_pc = 20

        modeling_options = {}
        modeling_options["WISDEM"] = {}
        modeling_options["WISDEM"]["RotorSE"] = {}
        modeling_options["WISDEM"]["RotorSE"]["n_span"] = n_span
        modeling_options["WISDEM"]["RotorSE"]["n_aoa"] = n_aoa
        modeling_options["WISDEM"]["RotorSE"]["n_Re"] = n_Re
        modeling_options["WISDEM"]["RotorSE"]["regulation_reg_III"] = True
        modeling_options["WISDEM"]["RotorSE"]["fix_pitch_regI12"] = False
        modeling_options["WISDEM"]["RotorSE"]["n_pc"] = n_pc
        modeling_options["WISDEM"]["RotorSE"]["n_pc_spline"] = n_pc

        prob.model.add_subsystem(
            "powercurve", rp.RegulatedPowerCurve(modeling_options=modeling_options), promotes=["*"]
        )
        prob.setup()
        for k in debug_npz.files:
            prob[k] = debug_npz[k]

        prob.run_model()
        grid0 = np.cumsum(np.abs(np.diff(np.cos(np.linspace(-np.pi / 4.0, np.pi / 2.0, n_pc)))))
        grid1 = (grid0 - grid0[0]) / (grid0[-1] - grid0[0])
        V_expect0 = grid1 * (prob["v_max"] - prob["v_min"]) + prob["v_min"]
        V_spline = np.linspace(prob["v_min"], prob["v_max"], n_pc)

        V_expect1 = np.sort(np.r_[V_expect0, prob["rated_V"]])
        npt.assert_equal(prob["V"], V_expect1)
        npt.assert_equal(prob["V_spline"], V_spline.flatten())


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestServo),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
