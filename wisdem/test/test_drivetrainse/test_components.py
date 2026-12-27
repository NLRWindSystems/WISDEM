import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.drivetrainse.drive_components as dc
from wisdem.commonse import gravity


class TestComponents(unittest.TestCase):
    def testBearing(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.MainBearing()

        discrete_inputs["bearing_type"] = "carb"
        inputs["D_bearing"] = np.array([ 2.0 ])
        inputs["D_shaft"] = np.array([ 3.0 ])
        inputs["mb_mass_user"] = np.array([ 0.0 ])
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(
            outputs["mb_I"] / outputs["mb_mass"], 0.125 * np.r_[2 * (4 * 1.5**2 + 3), (4 * 1.5**2 + 5) * np.ones(2)]
        )
        npt.assert_almost_equal(outputs["mb_mass"], (1 + 80 / 27) * 1561.4 * 3**2.6007)
        npt.assert_almost_equal(outputs["mb_max_defl_ang"], 0.5 * np.pi / 180)

        # Other valid types
        discrete_inputs["bearing_type"] = "crb"
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        discrete_inputs["bearing_type"] = "srb"
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        discrete_inputs["bearing_type"] = "trb"
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        # Invalid type
        try:
            discrete_inputs["bearing_type"] = 1
            myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        except ValueError:
            self.assertTrue(True)
        # Unknown type
        try:
            discrete_inputs["bearing_type"] = "trb1"
            myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        except ValueError:
            self.assertTrue(True)

        # User override
        discrete_inputs["bearing_type"] = "carb"
        inputs["mb_mass_user"] = np.array([ 100.0 ])
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_almost_equal(outputs["mb_mass"], 100.0)

    def testBrake(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.Brake(direct_drive=True)

        discrete_inputs["direct_drive"] = True
        inputs["rotor_diameter"] = 200.0
        inputs["rated_torque"] = 10e6
        inputs["s_rotor"] = 3.0
        inputs["s_gearbox"] = 0.0
        inputs["brake_mass_user"] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["brake_mass"], 12200)
        npt.assert_equal(outputs["brake_cm"], 3)
        npt.assert_equal(outputs["brake_I"], 12200 * np.r_[0.5, 0.25, 0.25])

        discrete_inputs["direct_drive"] = False
        inputs["s_gearbox"] = np.array([ 5.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["brake_mass"], 12200)
        npt.assert_equal(outputs["brake_cm"], 3)
        npt.assert_equal(outputs["brake_I"], 12200 * np.r_[0.5, 0.25, 0.25])

        inputs["brake_mass_user"] = np.array([ 42.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["brake_mass"], 42.0)
        npt.assert_equal(outputs["brake_cm"], 3)
        npt.assert_equal(outputs["brake_I"], 42.0 * np.r_[0.5, 0.25, 0.25])

    def testRPM_In(self):
        inputs = {}
        outputs = {}
        myobj = dc.RPM_Input(n_pc=20)

        inputs["minimum_rpm"] = 2.0
        inputs["rated_rpm"] = 10.0
        inputs["gear_ratio"] = 100.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        myobj.compute(inputs, outputs)

        x = np.linspace(2, 10, 20)
        npt.assert_equal(outputs["lss_rpm"], x)
        npt.assert_equal(outputs["hss_rpm"], 100 * x)

    def testGeneratorSimple(self):
        inputs = {}
        outputs = {}
        myobj = dc.GeneratorSimple(direct_drive=True, n_pc=20)

        inputs["rotor_diameter"] = 200.0
        inputs["machine_rating"] = 10e3
        inputs["rated_torque"] = 10e6
        inputs["L_generator"] = 3.6 * 1.5
        inputs["generator_mass_user"] = 0.0
        inputs["generator_radius_user"] = 0.0
        inputs["generator_efficiency_user"] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["lss_rpm"] = x = np.linspace(0.1, 10.0, 20)
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["R_generator"], 1.5)
        m = 37.68 * 10e3
        npt.assert_equal(outputs["generator_mass"], m)
        npt.assert_equal(outputs["generator_rotor_mass"], 0.5 * m)
        npt.assert_equal(outputs["generator_stator_mass"], 0.5 * m)
        npt.assert_equal(
            outputs["generator_I"], m * np.r_[0.5 * 1.5**2, (3 * 1.5**2 + (3.6 * 1.5) ** 2) / 12 * np.ones(2)]
        )
        npt.assert_equal(outputs["generator_rotor_I"], 0.5 * outputs["generator_I"])
        npt.assert_equal(outputs["generator_stator_I"], 0.5 * outputs["generator_I"])

        eff = 1.0 - (0.01007 / x * x[-1] + 0.02 + 0.06899 * x / x[-1])
        eff = np.maximum(1e-3, eff)
        npt.assert_almost_equal(outputs["generator_efficiency"], eff)

        myobj = dc.GeneratorSimple(direct_drive=False)
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["R_generator"], 1.5)
        m = np.mean([6.4737, 10.51, 5.34]) * 10e3**0.9223
        npt.assert_equal(outputs["generator_mass"], m)
        npt.assert_equal(outputs["generator_rotor_mass"], 0.5 * m)
        npt.assert_equal(outputs["generator_stator_mass"], 0.5 * m)
        npt.assert_equal(
            outputs["generator_I"], m * np.r_[0.5 * 1.5**2, (3 * 1.5**2 + (3.6 * 1.5) ** 2) / 12 * np.ones(2)]
        )
        npt.assert_equal(outputs["generator_rotor_I"], 0.5 * outputs["generator_I"])
        npt.assert_equal(outputs["generator_stator_I"], 0.5 * outputs["generator_I"])

        eff = 1.0 - (0.01289 / x * x[-1] + 0.0851 + 0.0 * x / x[-1])
        eff = np.maximum(1e-3, eff)
        npt.assert_almost_equal(outputs["generator_efficiency"], eff)

        eff = np.linspace(0.5, 1.0, 20)
        inputs["generator_efficiency_user"] = np.c_[x, eff]
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["generator_efficiency"], eff)

        inputs["generator_mass_user"] = np.array([ 2.0 ])
        inputs["generator_radius_user"] = np.array([ 3.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["R_generator"], 3.0)
        npt.assert_equal(outputs["generator_mass"], 2.0)
        npt.assert_equal(outputs["generator_rotor_mass"], 1.0)
        npt.assert_equal(outputs["generator_stator_mass"], 1.0)
        npt.assert_equal(outputs["generator_rotor_I"], 0.5 * outputs["generator_I"])
        npt.assert_equal(outputs["generator_stator_I"], 0.5 * outputs["generator_I"])

    def testElectronics(self):
        inputs = {}
        outputs = {}
        myobj = dc.Electronics()

        inputs["rotor_diameter"] = 200.0
        inputs["machine_rating"] = 10e3
        inputs["D_top"] = 5.0
        inputs["converter_mass_user"] = 0.0
        inputs["transformer_mass_user"] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        myobj.compute(inputs, outputs)
        s = 0.015 * 200
        m = np.mean([740.0, 817.5]) * 10 + np.mean([101.37, 503.83])
        npt.assert_almost_equal(outputs["converter_mass"], m)
        npt.assert_equal(outputs["converter_cm"], np.r_[0.0, -(2.5 + 0.5 * s), 0.5 * s])
        npt.assert_almost_equal(outputs["converter_I"], (1.0 / 6.0) * m * s**2)

        m = 1915 * 10 + 1910.0
        npt.assert_equal(outputs["transformer_mass"], m)
        npt.assert_equal(outputs["transformer_cm"], np.r_[0.0, -(2.5 + 0.5 * s), 0.5 * s])
        npt.assert_almost_equal(outputs["transformer_I"], (1.0 / 6.0) * m * s**2)

        inputs["converter_mass_user"] = np.array([ 42.0 ])
        inputs["transformer_mass_user"] = np.array([ 420.0 ])
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["converter_mass"], 42.0)
        npt.assert_equal(outputs["converter_cm"], np.r_[0.0, -(2.5 + 0.5 * s), 0.5 * s])
        npt.assert_almost_equal(outputs["converter_I"], (1.0 / 6.0) * 42 * s**2)
        npt.assert_equal(outputs["transformer_mass"], 420.0)
        npt.assert_equal(outputs["transformer_cm"], np.r_[0.0, -(2.5 + 0.5 * s), 0.5 * s])
        npt.assert_almost_equal(outputs["transformer_I"], (1.0 / 6.0) * 420 * s**2)

    def testYaw(self):
        inputs = {}
        outputs = {}
        myobj = dc.YawSystem()

        inputs["rotor_diameter"] = 200.0
        inputs["machine_rating"] = 10e3
        inputs["D_top"] = 5.0
        inputs["rho"] = 5e3
        inputs["yaw_system_mass_user"] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["yaw_mass"], 5e3 * np.pi * 0.1 * 5**2 * 0.2 + 190 * 12)
        npt.assert_equal(outputs["yaw_cm"], 0.0)
        npt.assert_equal(outputs["yaw_I"], 0.0)

        inputs["yaw_system_mass_user"] = np.array([1e5])
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["yaw_mass"], 1e5)
        
    def testMiscDirect(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.MiscNacelleComponents(direct_drive=True)

        discrete_inputs["upwind"] = False
        inputs["machine_rating"] = 10e3
        inputs["L_bedplate"] = 5.0
        inputs["H_bedplate"] = 4.0
        inputs["D_top"] = 6.0
        inputs["R_generator"] = 2.0
        inputs["overhang"] = 10.0
        inputs["hub_diameter"] = 2.0
        inputs["tilt"] = 0.0
        inputs["generator_cm"] = 6.0
        inputs["rho_fiberglass"] = 2e3
        inputs["rho_castiron"] = 3e3
        inputs["hvac_mass_coeff"] = 0.1
        inputs['platform_mass_user'] = 0.0
        inputs['cover_mass_user'] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)

        L = 1.1 * (0.5 * 6.0 + 10.0 - 0.5 * 2.0)  # from the back of the tower top to the hub flange
        x = 0.5 * (9.0 - 3.0)
        W = 1.1 * 2 * 2
        H = 1.1 * (2 + 4)
        npt.assert_equal(outputs["cover_mass"], 0.02 * 2e3 * 2 * (L * W + L * H + W * H))
        npt.assert_equal(outputs["cover_cm"], np.array([x, 0.0, 0.5 * H]))

        npt.assert_equal(outputs["hvac_mass"], 0.1 * 10e3 * 2 * np.pi * 0.75 * 2)
        npt.assert_equal(outputs["hvac_cm"], 6.0)
        npt.assert_equal(outputs["hvac_I"], outputs["hvac_mass"] * 1.5**2 * np.r_[1.0, 0.5, 0.5])

        t = 0.04
        npt.assert_equal(outputs["platform_mass"], t * 3e3 * 12**2)
        npt.assert_equal(outputs["platform_cm"], 0.0)
        npt.assert_equal(
            outputs["platform_I"],
            outputs["platform_mass"] * np.array([t**2 + 12**2, t**2 + 12**2, 2 * 12**2]) / 12.0,
        )

        discrete_inputs["upwind"] = True
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["cover_mass"], 0.02 * 2e3 * 2 * (L * W + L * H + W * H))
        npt.assert_equal(outputs["cover_cm"], np.array([-x, 0.0, 0.5 * H]))

        npt.assert_equal(outputs["hvac_mass"], 0.1 * 10e3 * 2 * np.pi * 0.75 * 2)
        npt.assert_equal(outputs["hvac_cm"], 6.0)
        npt.assert_equal(outputs["hvac_I"], outputs["hvac_mass"] * 1.5**2 * np.r_[1.0, 0.5, 0.5])

        npt.assert_equal(outputs["platform_mass"], t * 3e3 * 12**2)
        npt.assert_equal(outputs["platform_cm"], 0.0)
        npt.assert_equal(
            outputs["platform_I"],
            outputs["platform_mass"] * np.array([t**2 + 12**2, t**2 + 12**2, 2 * 12**2]) / 12.0,
        )

    def testMiscGeared(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.MiscNacelleComponents(direct_drive=False)

        discrete_inputs["upwind"] = False
        inputs["machine_rating"] = 10e3
        inputs["L_bedplate"] = 5.0
        inputs["H_bedplate"] = 4.0
        inputs["D_top"] = 6.0
        inputs["R_generator"] = 2.0
        inputs["overhang"] = 10.0
        inputs["hub_diameter"] = 2.0
        inputs["tilt"] = 0.0
        inputs["generator_cm"] = 6.0
        inputs["rho_fiberglass"] = 2e3
        inputs["rho_castiron"] = 3e3
        inputs["hvac_mass_coeff"] = 0.1
        inputs['platform_mass_user'] = 0.0
        inputs['cover_mass_user'] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["bedplate_cm"] = np.array([1.5, 0.0, 2.0])
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)

        L = 1.1 * (10 + 6.0)
        W = 1.1 * 2 * 2
        H = 1.1 * (2 * 2 + 4)
        npt.assert_allclose(outputs["cover_mass"], 0.02 * 2e3 * 2 * (L * W + L * H + W * H))
        x = 1.5 + 0.5 * (L - 5)  # the rear ends of the cover and of the bedplate are at the same place
        npt.assert_allclose(outputs["cover_cm"], np.array([x, 0.0, 0.5 * H]))

        npt.assert_equal(outputs["hvac_mass"], 0.1 * 10e3 * 2 * np.pi * 0.75 * 2)
        npt.assert_equal(outputs["hvac_cm"], 6.0)
        npt.assert_equal(outputs["hvac_I"], outputs["hvac_mass"] * 1.5**2 * np.r_[1.0, 0.5, 0.5])

        t = 0.04
        npt.assert_equal(outputs["platform_mass"], t * 3e3 * L * W)
        npt.assert_allclose(outputs["platform_cm"], np.array([x, 0.0, 4.0]))
        npt.assert_equal(
            outputs["platform_I"],
            outputs["platform_mass"] * np.array([t**2 + W**2, t**2 + L**2, L**2 + W**2]) / 12.0,
        )

        discrete_inputs["upwind"] = True
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_allclose(outputs["cover_mass"], 0.02 * 2e3 * 2 * (L * W + L * H + W * H))
        x = 1.5 - 0.5 * (L - 5)  # the rear ends of the cover and of the bedplate are at the same place
        npt.assert_allclose(outputs["cover_cm"], np.array([x, 0.0, 0.5 * H]))

        npt.assert_equal(outputs["hvac_mass"], 0.1 * 10e3 * 2 * np.pi * 0.75 * 2)
        npt.assert_equal(outputs["hvac_cm"], 6.0)
        npt.assert_equal(outputs["hvac_I"], outputs["hvac_mass"] * 1.5**2 * np.r_[1.0, 0.5, 0.5])

        npt.assert_equal(outputs["platform_mass"], t * 3e3 * L * W)
        npt.assert_allclose(outputs["platform_cm"], np.array([x, 0.0, 4.0]))
        npt.assert_equal(
            outputs["platform_I"],
            outputs["platform_mass"] * np.array([t**2 + W**2, t**2 + L**2, L**2 + W**2]) / 12.0,
        )

    def testNacelle_noTilt(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.NacelleSystemAdder()

        discrete_inputs["upwind"] = True
        discrete_inputs["uptower"] = True
        inputs["tilt"] = 0.0
        inputs["shaft_height"] = 2.0
        inputs["above_yaw_mass_user"] = 0.0
        inputs["above_yaw_cm_user"] = np.zeros(3)
        inputs["above_yaw_I_user"] = np.zeros(6)
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["x_bedplate"] = -2 * np.ones(5)
        components = [
            "mb1",
            "mb2",
            "lss",
            "hss",
            "gearbox",
            "generator",
            "generator_stator",
            "generator_rotor",
            "hvac",
            "brake",
            "nose",
            "bedplate",
            "platform",
            "yaw",
            "cover",
            "transformer",
            "converter",
        ]
        cm3 = ["gearbox", "transformer", "converter", "yaw", "bedplate", "platform", "cover"]
        for k in components:
            inputs[k + "_mass"] = np.array([ 1e3 ])
            inputs[k + "_I"] = 1e3 * np.array([1, 2, 3])
            if k in cm3:
                inputs[k + "_cm"] = np.array([-5.0, 0.0, 2.0])
            else:
                inputs[k + "_cm"] = np.array([ 3.0 ])

        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 6)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 2))  # gen stator / rotor duplication
        npt.assert_equal(outputs["nacelle_cm"], np.r_[-5.0, 0.0, 2.0])
        npt.assert_equal(outputs["nacelle_I"], 1e3 * (len(components) - 2) * np.r_[1.0, 2.0, 3.0, np.zeros(3)])

        discrete_inputs["upwind"] = False
        for k in cm3:
            inputs[k + "_cm"][0] *= -1.0
        inputs["x_bedplate"] *= -1.0
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 6)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 2))
        npt.assert_equal(outputs["nacelle_cm"], np.r_[5.0, 0.0, 2.0])
        npt.assert_equal(outputs["nacelle_I"], 1e3 * (len(components) - 2) * np.r_[1.0, 2.0, 3.0, np.zeros(3)])

        discrete_inputs["uptower"] = False
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 4)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 4))
        npt.assert_equal(outputs["nacelle_cm"], np.r_[5.0, 0.0, 2.0])
        npt.assert_equal(outputs["nacelle_I"], 1e3 * (len(components) - 4) * np.r_[1.0, 2.0, 3.0, np.zeros(3)])

        inputs["above_yaw_mass_user"] = np.array([1e5])
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["nacelle_mass"], 1e5+1e3)
        
    def testNacelle_withTilt(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.NacelleSystemAdder()

        discrete_inputs["upwind"] = True
        discrete_inputs["uptower"] = True
        inputs["tilt"] = 5.0
        tr = 5 * np.pi / 180.0
        inputs["shaft_height"] = 2.0
        inputs["above_yaw_mass_user"] = 0.0
        inputs["above_yaw_cm_user"] = np.zeros(3)
        inputs["above_yaw_I_user"] = np.zeros(6)
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["x_bedplate"] = -2 * np.ones(5)
        components = [
            "mb1",
            "mb2",
            "lss",
            "hss",
            "gearbox",
            "generator",
            "generator_stator",
            "generator_rotor",
            "hvac",
            "brake",
            "nose",
            "bedplate",
            "platform",
            "yaw",
            "cover",
            "transformer",
            "converter",
        ]
        cm3 = ["gearbox", "transformer", "converter", "yaw", "bedplate", "platform", "cover"]
        for k in components:
            inputs[k + "_mass"] = np.array([ 1e3 ])
            inputs[k + "_I"] = 1e3 * np.array([1, 2, 3])
            if k in cm3:
                inputs[k + "_cm"] = np.array([-3.0 * np.cos(tr) - 2, 0.0, 2 + 3.0 * np.sin(tr)])
            else:
                inputs[k + "_cm"] = np.array([ 3.0 ])

        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 6)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 2))  # gen stator / rotor duplication
        npt.assert_almost_equal(outputs["nacelle_cm"], np.r_[-3.0 * np.cos(tr) - 2, 0.0, 2 + 3.0 * np.sin(tr)])
        # npt.assert_equal(outputs['nacelle_I'], 1e3*len(components)*np.r_[1.0, 2.0, 3.0, np.zeros(3)])

        discrete_inputs["upwind"] = False
        for k in cm3:
            inputs[k + "_cm"][0] *= -1.0
        inputs["x_bedplate"] *= -1.0
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 6)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 2))
        npt.assert_almost_equal(outputs["nacelle_cm"], np.r_[3.0 * np.cos(tr) + 2, 0.0, 2 + 3.0 * np.sin(tr)])
        # npt.assert_equal(outputs['nacelle_I'], 1e3*len(components)*np.r_[1.0, 2.0, 3.0, np.zeros(3)])

        discrete_inputs["uptower"] = False
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["other_mass"], 1e3 * 4)
        npt.assert_equal(outputs["nacelle_mass"], 1e3 * (len(components) - 4))
        npt.assert_almost_equal(outputs["nacelle_cm"], np.r_[3.0 * np.cos(tr) + 2, 0.0, 2 + 3.0 * np.sin(tr)])

    def testRNA(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}
        myobj = dc.RNA_Adder()

        discrete_inputs["upwind"] = True
        inputs["tilt"] = 0.0
        inputs["s_hub"] = 10.0
        inputs["hub_diameter"] = 4.0
        inputs["blades_mass"] = 100e3
        inputs["nacelle_mass"] = 200e3
        inputs["hub_system_mass"] = 25e3
        inputs["hub_system_cm"] = 2.0
        inputs["blades_cm"] = 0.0
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["shaft_start"] = np.zeros(3)
        inputs["blades_I"] = 100e3 * np.arange(1, 7)
        inputs["nacelle_I_TT"] = 200e3 * np.arange(1, 7)
        inputs["nacelle_cm"] = np.array([-5.0, 0.0, 0.0])
        inputs["hub_system_I"] = 25e3 * np.arange(1, 7)

        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["rotor_mass"], 125e3)
        npt.assert_equal(outputs["rna_mass"], 325e3)
        npt.assert_equal(outputs["rna_cm"], np.r_[(-125 * 12 - 200 * 5) / 325, 0.0, 0.0])
        I0 = 325e3 * np.arange(1, 7)
        I0[1:3] += 125e3 * 12**2
        npt.assert_equal(outputs["rna_I_TT"], I0)

        discrete_inputs["upwind"] = False
        inputs["nacelle_cm"] = np.array([5.0, 0.0, 0.0])
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["rotor_mass"], 125e3)
        npt.assert_equal(outputs["rna_mass"], 325e3)
        npt.assert_equal(outputs["rna_cm"], np.r_[(125 * 12 + 200 * 5) / 325, 0.0, 0.0])
        npt.assert_equal(outputs["rna_I_TT"], I0)

        inputs["tilt"] = np.array([ 5.0 ])
        tr = 5 * np.pi / 180.0
        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["rotor_mass"], 125e3)
        npt.assert_equal(outputs["rna_mass"], 325e3)
        npt.assert_almost_equal(
            outputs["rna_cm"], np.r_[(125 * 12 * np.cos(tr) + 200 * 5) / 325, 0.0, 125 * 12 * np.sin(tr) / 325]
        )

    def testDynamics(self):
        inputs = {}
        outputs = {}
        myobj = dc.DriveDynamics()

        inputs["lss_spring_constant"] = 2.0
        inputs["hss_spring_constant"] = 3.0
        inputs["gear_ratio"] = 1.0
        inputs["damping_ratio"] = 0.5
        for k in inputs:
            inputs[k] = np.array( [inputs[k]] )
        inputs["blades_I"] = 30 * np.ones(6)
        inputs["hub_system_I"] = 20 * np.ones(6)
        inputs["drivetrain_spring_constant_user"] = 0.0
        inputs["drivetrain_damping_coefficient_user"] = 0.0
        
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["drivetrain_spring_constant"], 2.0)
        npt.assert_equal(outputs["drivetrain_damping_coefficient"], 10)

        inputs["gear_ratio"] = 5.0
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["drivetrain_spring_constant"], 150.0 / (2 + 75))
        npt.assert_almost_equal(outputs["drivetrain_damping_coefficient"], np.sqrt(50 * 150.0 / (2 + 75)))

        inputs["drivetrain_spring_constant_user"] = 1e2
        inputs["drivetrain_damping_coefficient_user"] = 2e2
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["drivetrain_spring_constant"], 1e2)
        npt.assert_almost_equal(outputs["drivetrain_damping_coefficient"], 2e2)


def check_partials(component, values, tol=1e-9, seed=0):
    """Compare the partial derivatives with the complex step of compute, for all pairs, also those not declared."""
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("c", component, promotes=["*"])
    prob.setup(force_alloc_complex=True)
    for k, v in values.items():
        prob[k] = v
    prob.run_model()
    component.run_linearize()
    rng = np.random.default_rng(seed)
    inputs = {k: component._inputs[k].copy() for k in component._inputs}
    for wrt, x in inputs.items():
        d = rng.uniform(-1.0, 1.0, x.shape) * np.maximum(np.abs(x), 1e-3)
        exact = component.directional_derivative(inputs, {wrt: d})
        component._dinputs.set_val(0.0)
        component._dresiduals.set_val(0.0)
        component._dinputs[wrt] = d
        component.run_apply_linear("fwd")
        for of, dy in exact.items():
            scale = np.abs(dy).max() + 1e-6 * np.abs(prob[of]).max() + 1e-14
            npt.assert_allclose(component._dresiduals[of] / scale, dy / scale, atol=tol, err_msg=of + " wrt " + wrt)
    return prob


class TestPartials(unittest.TestCase):
    def testSmall(self):
        for D, mass in ((0.0, 0.0), (2.0, 0.0), (0.0, 50.0), (2.0, 50.0)):
            for kind in ("CARB", "crb", "SRB", "TRB"):
                values = {"bearing_type": kind, "D_bearing": D, "D_shaft": 3.0, "mb_mass_user": mass}
                check_partials(dc.MainBearing(), values)

        for direct in (True, False):
            for user in (0.0, 1e4):
                values = {"rotor_diameter": 200.0, "rated_torque": 1e7, "s_rotor": 3.0, "s_gearbox": 5.0, "brake_mass_user": user}
                check_partials(dc.Brake(direct_drive=direct), values)

        for low in (0.05, 0.1, 2.0):
            check_partials(dc.RPM_Input(n_pc=20), {"minimum_rpm": low, "rated_rpm": 10.0, "gear_ratio": 90.0})

        for user in (0.0, 1e5):
            values = {"rotor_diameter": 200.0, "D_top": 5.0, "rho": 5e3, "yaw_system_mass_user": user}
            check_partials(dc.YawSystem(), values)

        values = {"rotor_diameter": 200.0, "machine_rating": 1e4, "D_top": 5.0}
        for user in ({}, {"converter_mass_user": 1e3}, {"transformer_mass_user": 2e3}):
            check_partials(dc.Electronics(), {**values, **user})

    def testGeneratorSimple(self):
        rpm = np.linspace(0.05, 10.0, 20)
        table = np.c_[np.linspace(1.0, 9.0, 20), np.linspace(0.5, 0.9, 20) ** 2]
        values = {"rotor_diameter": 200.0, "machine_rating": 1e4, "rated_torque": 1e7, "L_generator": 3.0, "lss_rpm": rpm}
        for direct in (True, False):
            for user in ({}, {"generator_mass_user": 2e5}, {"generator_radius_user": 3.0}, {"generator_efficiency_user": table}):
                check_partials(dc.GeneratorSimple(direct_drive=direct), {**values, **user})

    def testMisc(self):
        values = dict(machine_rating=1e4, hvac_mass_coeff=0.1, D_top=6.0, L_bedplate=5.0, R_generator=2.0, overhang=10.0)
        values.update(generator_cm=6.0, rho_fiberglass=2e3, rho_castiron=3e3, bedplate_cm=[1.5, 0.0, 2.0], hub_diameter=4.0, tilt=5.0)
        for direct in (True, False):
            for upwind in (True, False):
                for H_bedplate in (1.0, 2.0, 4.0):  # lower, the same and higher than the generator
                    for user in ({}, {"platform_mass_user": 1e3}, {"cover_mass_user": 2e3}):
                        values.update(upwind=upwind, H_bedplate=H_bedplate)
                        check_partials(dc.MiscNacelleComponents(direct_drive=direct), {**values, **user})

    def nacelle(self):
        rng = np.random.default_rng(1)
        values = {"tilt": 5.0, "shaft_height": 4.0, "x_bedplate": np.linspace(0.0, -5.0, 12), "yaw_mass": 3e4}
        values["yaw_cm"], values["yaw_I"] = np.array([0.1, -0.2, 0.3]), 1e4 * np.array([1.0, 2.0, 3.0])
        for k in dc.NacelleSystemAdder.PARTS + ["generator_rotor", "generator_stator"]:
            values[k + "_mass"] = rng.uniform(1e3, 1e5)
            values[k + "_I"] = rng.uniform(1e4, 1e6, 6 if k == "bedplate" else 3)
            if k not in ["generator_rotor", "generator_stator"]:
                size = 3 if k in ["bedplate", "platform", "cover", "transformer", "converter"] else 1
                values[k + "_cm"] = rng.uniform(-5.0, 5.0, size)
        return values

    def testNacelle(self):
        users = [{}, {"above_yaw_mass_user": 5e5}, {"above_yaw_cm_user": np.array([-4.0, 0.1, 3.0])}]
        users.append({"above_yaw_I_user": 1e6 * np.array([5.0, 6.0, 7.0, 0.1, 0.2, 0.3])})
        users.append({k: v for user in users for k, v in user.items()})
        for user in users:
            for direct, upwind, uptower in ((True, True, True), (True, False, False), (False, True, False), (False, False, True)):
                values = {**self.nacelle(), **user, "upwind": upwind, "uptower": uptower}
                check_partials(dc.NacelleSystemAdder(direct_drive=direct), values)

    def testBoxInertia(self):
        solid = lambda L, W, H: L * W * H * np.array([W**2 + H**2, L**2 + H**2, L**2 + W**2]) / 12.0
        size, t = np.array([5.0, 3.0, 2.0]), 1e-5
        hollow = (solid(*size) - solid(*(size - 2 * t))) / (np.prod(size) - np.prod(size - 2 * t))
        I, dI = dc.box_inertia(*size)
        npt.assert_allclose(I, hollow, rtol=1e-4)
        for k in range(3):
            npt.assert_allclose(dI[:, k], dc.box_inertia(*(size + 1e-30j * np.eye(3)[k]))[0].imag / 1e-30, rtol=1e-12)

    def testNacelleInertia(self):
        cross = lambda r: np.r_[r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2, -r[0] * r[1], -r[0] * r[2], -r[1] * r[2]]
        user_I = 1e6 * np.array([5.0, 6.0, 7.0, 0.1, 0.2, 0.3])
        user_cm = np.array([-4.0, 0.1, 3.0])
        for user in ({}, {"above_yaw_cm_user": user_cm}, {"above_yaw_cm_user": user_cm, "above_yaw_I_user": user_I}):
            values = {**self.nacelle(), **user}
            prob = check_partials(dc.NacelleSystemAdder(), values)
            above = prob["above_yaw_I"] + prob["above_yaw_mass"] * cross(prob["above_yaw_cm"])
            yaw = np.r_[values["yaw_I"], np.zeros(3)] + values["yaw_mass"] * cross(values["yaw_cm"])
            npt.assert_allclose(prob["above_yaw_I_TT"], above)
            npt.assert_allclose(prob["nacelle_I_TT"], above + yaw)
            npt.assert_allclose(prob["nacelle_I"], above + yaw - prob["nacelle_mass"] * cross(prob["nacelle_cm"]))
            npt.assert_equal(prob["above_yaw_I_user"], user.get("above_yaw_I_user", np.zeros(6)))  # not changed in place

    def testRNA(self):
        values = {"tilt": 5.0, "s_hub": 10.0, "hub_diameter": 5.0, "blades_mass": 1e5, "nacelle_mass": 2e5, "hub_system_mass": 25e3}
        values.update(hub_system_cm=2.0, blades_cm=0.5, shaft_start=np.array([-1.0, 0.1, 4.0]))
        values.update(blades_I=1e5 * np.arange(1, 7), hub_system_I=3e4 * np.arange(7, 1, -1), nacelle_I_TT=2e5 * np.arange(1, 7))
        values.update(nacelle_cm=np.array([-5.0, 0.2, 1.0]))
        for upwind in (True, False):
            check_partials(dc.RNA_Adder(), {**values, "upwind": upwind})

    def testTowerTopLoads(self):
        rng = np.random.default_rng(2)
        F, M = 1e6 * rng.uniform(-1.0, 1.0, (3, 2)), 1e7 * rng.uniform(-1.0, 1.0, (3, 2))
        cm, tilt = np.array([-4.0, 0.2, 3.0]), np.deg2rad(6.0)
        values = dict(tilt=6.0, s_hub=10.0, hub_diameter=6.0, shaft_start=[-1.0, 0.0, 4.0], rna_mass=5e5, rna_cm=cm)
        for upwind, Cup in ((True, -1.0), (False, 1.0)):
            prob = check_partials(dc.TowerTopLoads(n_dlcs=2), {**values, "upwind": upwind, "F_aero_hub": F, "M_aero_hub": M})
            hub = np.array([-1.0, 0.0, 4.0]) + 13.0 * np.array([Cup * np.cos(tilt), 0.0, np.sin(tilt)])
            x = np.array([np.cos(tilt), 0.0, Cup * np.sin(tilt)])  # downwind along the shaft
            y = np.array([0.0, 1.0, 0.0])
            R = np.c_[x, y, np.cross(x, y)]
            W = np.array([0.0, 0.0, -5e5 * gravity])
            for k in range(2):
                npt.assert_allclose(prob["base_F"][:, k], R @ F[:, k] + W)
                npt.assert_allclose(prob["base_M"][:, k], R @ M[:, k] + np.cross(hub, R @ F[:, k]) + np.cross(cm, W))

    def testElastic(self):
        """The mass properties of the hub and the nacelle from the user, for a rotor on both sides of the tower."""
        nacelle_I, nacelle_cm = 1e6 * np.arange(1.0, 7.0), np.array([-4.0, 0.1, 3.0])
        values = dict(tilt=6.0, overhang=12.0, drive_height=5.6, hub_diameter=8.0, hub_system_cm=0.5, yaw_mass=1e5)
        values.update(above_yaw_mass=6e5, above_yaw_cm=nacelle_cm, above_yaw_I=nacelle_I)
        for upwind, Cup in ((True, -1.0), (False, 1.0)):
            check_partials(dc.ElasticNacelle(), {**values, "upwind": upwind})
            p = om.Problem(reports=False)
            p.model.add_subsystem("rna", dc.ElasticRNA(n_dlcs=1), promotes=["*"])
            p.setup()
            for k, v in {**values, "upwind": upwind, "blades_mass": 2e5, "hub_system_mass": 7e4}.items():
                p[k] = v
            p["F_aero_hub"] = [[2e6], [0.0], [0.0]]
            p.run_model()
            tilt = np.deg2rad(6.0)
            center = np.array([Cup * 12.0, 0.0, 5.6])
            hub = center + 0.5 * np.array([np.cos(tilt), 0.0, Cup * np.sin(tilt)])
            total = 6e5 + 1e5 + 2e5 + 7e4
            npt.assert_allclose(p["rna_mass"], total)
            npt.assert_allclose(p["rna_cm"], (6e5 * nacelle_cm + 2e5 * center + 7e4 * hub) / total)
            I = nacelle_I + sum(m * dc.point_inertia(r)[0] for m, r in ((6e5, nacelle_cm), (2e5, center), (7e4, hub)))
            npt.assert_allclose(p["rna_I_TT"], I)
            thrust = 2e6 * np.array([np.cos(tilt), 0.0, Cup * np.sin(tilt)])
            W = np.array([0.0, 0.0, -total * gravity])
            npt.assert_allclose(p["base_F"][:, 0], thrust + W)
            npt.assert_allclose(p["base_M"][:, 0], np.cross(center, thrust) + np.cross(p["rna_cm"], W), atol=1e-6)

    def testDynamics(self):
        values = {"lss_spring_constant": 2e9, "hss_spring_constant": 3e7, "damping_ratio": 0.05}
        values.update(blades_I=1e7 * np.arange(1, 7), hub_system_I=1e6 * np.arange(1, 7))
        for ratio in (1.0, 90.0):
            for user in ({}, {"drivetrain_spring_constant_user": 1e9}, {"drivetrain_damping_coefficient_user": 1e7}):
                check_partials(dc.DriveDynamics(), {**values, "gear_ratio": ratio, **user})


if __name__ == "__main__":
    unittest.main()
