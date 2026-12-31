import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.drivetrainse.layout as lay
from wisdem.test.test_drivetrainse.test_hub import check_partials

npts = 12
ct = np.cos(np.deg2rad(5))
st = np.sin(np.deg2rad(5))


class TestDirectLayout(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        self.inputs["L_12"] = 2.0
        self.inputs["L_h1"] = 1.0
        self.inputs["L_generator"] = 3.25
        # self.inputs['L_2n'] = 1.5
        # self.inputs['L_grs'] = 1.1
        # self.inputs['L_gsn'] = 1.1
        self.inputs["overhang"] = 6.25 + 0.5 * 6.5 + 2
        self.inputs["drive_height"] = 4.875
        self.inputs["tilt"] = 5.0
        self.inputs["access_diameter"] = 0.9
        self.inputs["D_top"] = 6.5
        self.inputs["hub_diameter"] = 4.0

        self.inputs["lss_rho"] = self.inputs["bedplate_rho"] = 7850.0
        self.inputs["lss_mass_user"] = 0.

        for k in self.inputs:
            self.inputs[k] = np.array( [self.inputs[k]] )

        myones = np.ones(2)
        self.inputs["lss_diameter"] = 2.3 * myones
        self.inputs["nose_diameter"] = 1.33 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        self.inputs["nose_wall_thickness"] = 0.04 * myones

        self.inputs["bedplate_wall_thickness"] = 0.06 * np.ones(4)
        self.inputs["bedplate_mass_user"] = [0.]

        self.discrete_inputs["upwind"] = True

    def testBedplateLengthHeight(self):
        self.inputs["tilt"] = np.zeros(1)
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], 5.0)
        npt.assert_almost_equal(self.outputs["H_bedplate"], 4.875)
        npt.assert_almost_equal(self.outputs["constr_length"], 5 - 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["constr_height"], 4.875)

        self.inputs["overhang"] = np.array([ 2.0 + 0.5 * 6.5 + 2 ])
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["H_bedplate"], 4.875)
        npt.assert_almost_equal(self.outputs["constr_length"], -2.5)
        npt.assert_almost_equal(self.outputs["constr_height"], 4.875)

    def testNoTiltUpwind(self):
        self.inputs["tilt"] = np.zeros(1)
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], self.inputs["overhang"] - self.outputs["L_drive"] - 2)
        npt.assert_almost_equal(self.outputs["H_bedplate"], self.inputs["drive_height"])
        npt.assert_almost_equal(self.outputs["D_bearing1"], 0.5*2.3 - 0.05 - 0.5*1.33)
        npt.assert_almost_equal(self.outputs["D_bearing2"], 0.5*2.3 - 0.05 - 0.5*1.33)

        npt.assert_equal(self.outputs["constr_access"][:, -1], 1.33 - 0.08 - 0.9)
        npt.assert_equal(self.outputs["constr_access"][:, 0], 2.3 - 0.1 - 1.33 - 0.25 * 0.9)
        npt.assert_almost_equal(self.outputs["constr_length"], 5 - 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["constr_height"], self.outputs["H_bedplate"])

        npt.assert_almost_equal(self.outputs["s_rotor"], 2 + 1.5 + 0.5)
        npt.assert_almost_equal(self.outputs["s_stator"], 0.75)
        npt.assert_almost_equal(self.outputs["s_mb1"], 1.5 + 2.0)
        npt.assert_almost_equal(self.outputs["s_mb2"], 1.5)

        npt.assert_almost_equal(self.outputs["x_bedplate"][-1], -5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][-1], -5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][-1], -5.0)

        npt.assert_almost_equal(self.outputs["x_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][0], -0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][0], 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["D_bedplate"][0], 6.5)

        npt.assert_almost_equal(self.outputs["z_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][0], 0.0)

        npt.assert_almost_equal(self.outputs["z_bedplate"][-1], 4.875)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][-1], 4.875 - 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][-1], 4.875 + 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["D_bedplate"][-1], 1.33)

    def testTiltUpwind(self):
        self.inputs["tilt"] = np.array([ 5.0 ])
        self.inputs["overhang"] = np.array([ 5 + (2 + 4.5) * ct ])
        self.inputs["drive_height"] = np.array([ 4.875 + (2 + 4.5) * st ])
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], self.inputs["overhang"] - (2 + self.outputs["L_drive"]) * ct)
        npt.assert_almost_equal(
            self.outputs["H_bedplate"], self.inputs["drive_height"] - (2 + self.outputs["L_drive"]) * st
        )
        npt.assert_almost_equal(self.outputs["D_bearing1"], 0.5*2.3 - 0.05 - 0.5*1.33)
        npt.assert_almost_equal(self.outputs["D_bearing2"], 0.5*2.3 - 0.05 - 0.5*1.33)

        npt.assert_equal(self.outputs["constr_access"][:, -1], 1.33 - 0.08 - 0.9)
        npt.assert_equal(self.outputs["constr_access"][:, 0], 2.3 - 0.1 - 1.33 - 0.25 * 0.9)
        npt.assert_almost_equal(
            self.outputs["constr_length"],
            self.inputs["overhang"] - (2 + self.outputs["L_drive"]) * ct - 0.5 * self.inputs["D_top"],
        )
        npt.assert_almost_equal(self.outputs["constr_height"], self.outputs["H_bedplate"])

        npt.assert_almost_equal(self.outputs["s_rotor"], 2 + 1.5 + 0.5)
        npt.assert_almost_equal(self.outputs["s_stator"], 0.75)
        npt.assert_almost_equal(self.outputs["s_mb1"], 1.5 + 2.0)
        npt.assert_almost_equal(self.outputs["s_mb2"], 1.5)

        npt.assert_almost_equal(self.outputs["x_bedplate"][-1], -5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][-1], -5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][-1], -5.0)

        npt.assert_almost_equal(self.outputs["x_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][0], -0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][0], 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["D_bedplate"][0], 6.5)

        npt.assert_almost_equal(self.outputs["z_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][0], 0.0)

        npt.assert_almost_equal(self.outputs["z_bedplate"][-1], 4.875)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][-1], 4.875 - 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][-1], 4.875 + 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["D_bedplate"][-1], 1.33)

    def testNoTiltDownwind(self):
        self.discrete_inputs["upwind"] = False
        self.inputs["tilt"] = np.zeros(1)
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], self.inputs["overhang"] - self.outputs["L_drive"] - 2)
        npt.assert_almost_equal(self.outputs["H_bedplate"], self.inputs["drive_height"])
        npt.assert_almost_equal(self.outputs["D_bearing1"], 0.5*2.3 - 0.05 - 0.5*1.33)
        npt.assert_almost_equal(self.outputs["D_bearing2"], 0.5*2.3 - 0.05 - 0.5*1.33)

        npt.assert_equal(self.outputs["constr_access"][:, -1], 1.33 - 0.08 - 0.9)
        npt.assert_equal(self.outputs["constr_access"][:, 0], 2.3 - 0.1 - 1.33 - 0.25 * 0.9)
        npt.assert_almost_equal(self.outputs["constr_length"], 5 - 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["constr_height"], self.outputs["H_bedplate"])

        npt.assert_almost_equal(self.outputs["s_rotor"], 2 + 1.5 + 0.5)
        npt.assert_almost_equal(self.outputs["s_stator"], 0.75)
        npt.assert_almost_equal(self.outputs["s_mb1"], 1.5 + 2.0)
        npt.assert_almost_equal(self.outputs["s_mb2"], 1.5)

        npt.assert_almost_equal(self.outputs["x_bedplate"][-1], 5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][-1], 5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][-1], 5.0)

        npt.assert_almost_equal(self.outputs["x_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][0], 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][0], -0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["D_bedplate"][0], 6.5)

        npt.assert_almost_equal(self.outputs["z_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][0], 0.0)

        npt.assert_almost_equal(self.outputs["z_bedplate"][-1], 4.875)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][-1], 4.875 - 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][-1], 4.875 + 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["D_bedplate"][-1], 1.33)

    def testTiltDownwind(self):
        self.discrete_inputs["upwind"] = False
        self.inputs["tilt"] = np.array([ 5.0 ])
        self.inputs["overhang"] = np.array([ 5 + (2 + 4.5) * ct ])
        self.inputs["drive_height"] = np.array([ 4.875 + (2 + 4.5) * st ])
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_almost_equal(self.outputs["L_nose"], 3.5)
        npt.assert_almost_equal(self.outputs["L_lss"], 3.0)
        npt.assert_almost_equal(self.outputs["L_drive"], 4.5)
        npt.assert_almost_equal(self.outputs["L_bedplate"], self.inputs["overhang"] - (2 + self.outputs["L_drive"]) * ct)
        npt.assert_almost_equal(
            self.outputs["H_bedplate"], self.inputs["drive_height"] - (2 + self.outputs["L_drive"]) * st
        )
        npt.assert_almost_equal(self.outputs["D_bearing1"], 0.5*2.3 - 0.05 - 0.5*1.33)
        npt.assert_almost_equal(self.outputs["D_bearing2"], 0.5*2.3 - 0.05 - 0.5*1.33)

        npt.assert_equal(self.outputs["constr_access"][:, -1], 1.33 - 0.08 - 0.9)
        npt.assert_equal(self.outputs["constr_access"][:, 0], 2.3 - 0.1 - 1.33 - 0.25 * 0.9)
        npt.assert_almost_equal(
            self.outputs["constr_length"],
            self.inputs["overhang"] - (2 + self.outputs["L_drive"]) * ct - 0.5 * self.inputs["D_top"],
        )
        npt.assert_almost_equal(self.outputs["constr_height"], self.outputs["H_bedplate"])

        npt.assert_almost_equal(self.outputs["s_rotor"], 2 + 1.5 + 0.5)
        npt.assert_almost_equal(self.outputs["s_stator"], 0.75)
        npt.assert_almost_equal(self.outputs["s_mb1"], 1.5 + 2.0)
        npt.assert_almost_equal(self.outputs["s_mb2"], 1.5)

        npt.assert_almost_equal(self.outputs["x_bedplate"][-1], 5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][-1], 5.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][-1], 5.0)

        npt.assert_almost_equal(self.outputs["x_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["x_bedplate_inner"][0], 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["x_bedplate_outer"][0], -0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["D_bedplate"][0], 6.5)

        npt.assert_almost_equal(self.outputs["z_bedplate"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][0], 0.0)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][0], 0.0)

        npt.assert_almost_equal(self.outputs["z_bedplate"][-1], 4.875)
        npt.assert_almost_equal(self.outputs["z_bedplate_inner"][-1], 4.875 - 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["z_bedplate_outer"][-1], 4.875 + 0.5 * 1.33)
        npt.assert_almost_equal(self.outputs["D_bedplate"][-1], 1.33)

    def testMassValues(self):
        self.discrete_inputs["upwind"] = True
        self.inputs["tilt"] = np.zeros(1)
        self.inputs["drive_height"] = np.array([ 5.0 ])
        self.inputs["D_top"] = np.array([ 3.0 ])
        self.inputs["overhang"] = np.array([ 4.5 + 3.5 + 0.5 * 3.0 + 2 ])
        myones = np.ones(5)
        self.inputs["lss_diameter"] = 2.0 * myones
        self.inputs["nose_diameter"] = 3.0 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        self.inputs["nose_wall_thickness"] = 0.05 * myones
        self.inputs["bedplate_wall_thickness"] = 0.05 * np.ones(npts)
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        rho = self.inputs["lss_rho"]
        m_bedplate = 5 * 0.5 * np.pi * np.pi * (1.5**2 - (1.5 - 0.05) ** 2) * rho
        npt.assert_almost_equal(self.outputs["bedplate_mass"], m_bedplate)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][0], np.mean(self.outputs["x_bedplate"]), 0)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][1], 0.0)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][2], np.mean(self.outputs["z_bedplate"]), 0)

        m_lss = rho * np.pi * (1**2 - 0.95**2) * self.outputs["L_lss"]
        npt.assert_almost_equal(self.outputs["lss_mass"], m_lss)
        npt.assert_almost_equal(self.outputs["lss_cm"], 0.5 * (self.outputs["s_lss"][0] + self.outputs["s_lss"][-1]))
        npt.assert_almost_equal(self.outputs["lss_I"][0], 0.5 * m_lss * (1**2 + 0.95**2))
        npt.assert_almost_equal(
            self.outputs["lss_I"][1], (1 / 12) * m_lss * (3 * (1**2 + 0.95**2) + self.outputs["L_lss"] ** 2)
        )

        m_nose = rho * np.pi * (1.5**2 - 1.45**2) * self.outputs["L_nose"]
        npt.assert_almost_equal(self.outputs["nose_mass"], m_nose)
        npt.assert_almost_equal(self.outputs["nose_cm"], 0.5 * (self.outputs["s_nose"][0] + self.outputs["s_nose"][-1]))
        npt.assert_almost_equal(self.outputs["nose_I"][0], 0.5 * m_nose * (1.5**2 + 1.45**2))
        npt.assert_almost_equal(
            self.outputs["nose_I"][1], (1 / 12) * m_nose * (3 * (1.5**2 + 1.45**2) + self.outputs["L_nose"] ** 2)
        )

    def testMassValues_Override(self):
        self.discrete_inputs["upwind"] = True
        self.inputs["tilt"] = np.zeros(1)
        self.inputs["drive_height"] = np.array([ 5.0 ])
        self.inputs["D_top"] = np.array([ 3.0 ])
        self.inputs["overhang"] = np.array([ 4.5 + 3.5 + 0.5 * 3.0 + 2 ])
        myones = np.ones(5)
        self.inputs["lss_diameter"] = 2.0 * myones
        self.inputs["nose_diameter"] = 3.0 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        self.inputs["nose_wall_thickness"] = 0.05 * myones
        self.inputs["bedplate_wall_thickness"] = 0.05 * np.ones(npts)
        self.inputs["bedplate_mass_user"] = [1.e4]
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        #rho = self.inputs["lss_rho"]
        m_bedplate = 1e4 #5 * 0.5 * np.pi * np.pi * (1.5**2 - (1.5 - 0.05) ** 2) * rho
        npt.assert_almost_equal(self.outputs["bedplate_mass"], m_bedplate)

    def testMassValuesDownwind(self):
        self.discrete_inputs["upwind"] = False
        self.inputs["tilt"] = np.zeros(1)
        self.inputs["drive_height"] = np.array([ 5.0 ])
        self.inputs["D_top"] = np.array([ 3.0 ])
        self.inputs["overhang"] = np.array([ 4.5 + 3.5 + 0.5 * 3.0 + 2 ])
        myones = np.ones(5)
        self.inputs["lss_diameter"] = 2.0 * myones
        self.inputs["nose_diameter"] = 3.0 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        self.inputs["nose_wall_thickness"] = 0.05 * myones
        self.inputs["bedplate_wall_thickness"] = 0.05 * np.ones(npts)
        myobj = lay.DirectLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        rho = self.inputs["lss_rho"]
        m_bedplate = 5 * 0.5 * np.pi * np.pi * (1.5**2 - (1.5 - 0.05) ** 2) * rho
        npt.assert_almost_equal(self.outputs["bedplate_mass"], m_bedplate)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][0], np.mean(self.outputs["x_bedplate"]), 0)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][1], 0.0)
        npt.assert_almost_equal(self.outputs["bedplate_cm"][2], np.mean(self.outputs["z_bedplate"]), 0)

        m_lss = rho * np.pi * (1**2 - 0.95**2) * self.outputs["L_lss"]
        npt.assert_almost_equal(self.outputs["lss_mass"], m_lss)
        npt.assert_almost_equal(self.outputs["lss_cm"], 0.5 * (self.outputs["s_lss"][0] + self.outputs["s_lss"][-1]))
        npt.assert_almost_equal(self.outputs["lss_I"][0], 0.5 * m_lss * (1**2 + 0.95**2))
        npt.assert_almost_equal(
            self.outputs["lss_I"][1], (1 / 12) * m_lss * (3 * (1**2 + 0.95**2) + self.outputs["L_lss"] ** 2)
        )

        m_nose = rho * np.pi * (1.5**2 - 1.45**2) * self.outputs["L_nose"]
        npt.assert_almost_equal(self.outputs["nose_mass"], m_nose)
        npt.assert_almost_equal(self.outputs["nose_cm"], 0.5 * (self.outputs["s_nose"][0] + self.outputs["s_nose"][-1]))
        npt.assert_almost_equal(self.outputs["nose_I"][0], 0.5 * m_nose * (1.5**2 + 1.45**2))
        npt.assert_almost_equal(
            self.outputs["nose_I"][1], (1 / 12) * m_nose * (3 * (1.5**2 + 1.45**2) + self.outputs["L_nose"] ** 2)
        )


class TestBedplateArc(unittest.TestCase):
    def testMass(self):
        """The mass of the curved bedplate is that of straight pieces between many points of the ellipse."""
        for L_bedplate, H_bedplate in ((5.0, 3.0), (3.0, 5.0), (4.0, 4.0)):
            p = om.Problem(reports=False)
            p.model.add_subsystem("layout", lay.DirectLayout(), promotes=["*"])
            p.setup()
            p["L_12"], p["L_h1"], p["L_generator"], p["D_top"], p["tilt"] = 2.0, 1.0, 3.25, 6.0, 0.0
            p["nose_diameter"], p["lss_diameter"] = 2.0, 3.0
            p["nose_wall_thickness"] = p["lss_wall_thickness"] = p["bedplate_wall_thickness"] = 0.05
            p["bedplate_rho"], p["lss_rho"], p["access_diameter"] = 7800.0, 7800.0, 1.0
            p["drive_height"] = H_bedplate
            p.run_model()
            p["overhang"] = L_bedplate + p["L_drive"]
            p.run_model()
            npt.assert_allclose([p["L_bedplate"][0], p["H_bedplate"][0]], [L_bedplate, H_bedplate])
            rad = np.linspace(0.0, 0.5 * np.pi, 11001)
            arc = np.hypot(np.diff(L_bedplate * np.cos(rad)), np.diff(H_bedplate * np.sin(rad))).reshape((11, -1)).sum(axis=1)
            area = np.pi * (p["D_bedplate"] - p["t_bedplate"]) * p["t_bedplate"]
            npt.assert_allclose(p["bedplate_mass"], 7800.0 * np.sum(arc * 0.5 * (area[1:] + area[:-1])), rtol=1e-6)


class TestGearedLayout(unittest.TestCase):
    def setUp(self):
        self.inputs = {}
        self.outputs = {}
        self.discrete_inputs = {}
        self.discrete_outputs = {}

        self.inputs["L_12"] = 2.0
        self.inputs["L_h1"] = 1.0
        self.inputs["overhang"] = 2.0 + 2.0
        self.inputs["drive_height"] = 4.875
        self.inputs["L_hss"] = 1.5
        self.inputs["L_generator"] = 1.25
        self.inputs["L_gearbox"] = 1.1
        self.inputs["tilt"] = 5.0

        self.inputs["bedplate_flange_width"] = 1.5
        self.inputs["bedplate_flange_thickness"] = 0.05
        # self.inputs['bedplate_web_height'] = 1.0
        self.inputs["bedplate_web_thickness"] = 0.05
        self.inputs["bedplate_mass_user"] = 0.
        self.inputs["D_gearbox"] = 0.0
        self.inputs["R_generator"] = 0.0

        self.inputs["D_top"] = 6.5
        self.inputs["hub_diameter"] = 4.0

        self.inputs["lss_rho"] = self.inputs["hss_rho"] = self.inputs["bedplate_rho"] = 7850.0
        self.inputs["lss_mass_user"] = 0.
        self.inputs["hss_mass_user"] = 0.
        for k in self.inputs:
            self.inputs[k] = np.array( [self.inputs[k]] )

        myones = np.ones(2)
        self.inputs["lss_diameter"] = 2.3 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        self.inputs["hss_diameter"] = 2.0 * myones
        self.inputs["hss_wall_thickness"] = 0.05 * myones

        self.discrete_inputs["upwind"] = True

    def testNoTilt(self):
        self.inputs["tilt"] = np.zeros(1)
        myobj = lay.GearedLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        ds = 6.95 - 2
        npt.assert_almost_equal(self.outputs["L_lss"], 3.1)
        npt.assert_almost_equal(self.outputs["L_drive"], 6.95)
        npt.assert_almost_equal(
            self.outputs["s_drive"],
            np.array([0.0, 0.625, 1.25, 2.0, 2.75, 3.3, 3.85, 3.95, 4.95, 5.95, 6.45, 6.95]) - ds,
        )
        npt.assert_almost_equal(self.outputs["s_stator"], 0.0 - ds)
        npt.assert_almost_equal(self.outputs["s_rotor"], 0.625 - ds)
        npt.assert_almost_equal(self.outputs["s_generator"], 0.625 - ds)
        npt.assert_almost_equal(self.outputs["s_gearbox"], 3.3 - ds)
        npt.assert_almost_equal(self.outputs["s_mb1"], 5.95 - ds)
        npt.assert_almost_equal(self.outputs["s_mb2"], 3.95 - ds)
        npt.assert_almost_equal(self.outputs["L_bedplate"], 6.95)
        npt.assert_almost_equal(self.outputs["H_bedplate"], 4.875)
        npt.assert_almost_equal(self.outputs["bedplate_web_height"], 4.725)
        npt.assert_almost_equal(self.outputs["constr_length"], 6.95 - 2 - 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["constr_height"], 4.725)

    def testTilt(self):
        myobj = lay.GearedLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        ds = 6.95 + 2 - 4 / ct
        npt.assert_almost_equal(self.outputs["L_lss"], 3.1)
        npt.assert_almost_equal(self.outputs["L_drive"], 6.95)
        npt.assert_almost_equal(
            self.outputs["s_drive"],
            np.array([0.0, 0.625, 1.25, 2.0, 2.75, 3.3, 3.85, 3.95, 4.95, 5.95, 6.45, 6.95]) - ds,
        )
        npt.assert_almost_equal(self.outputs["s_stator"], 0.0 - ds)
        npt.assert_almost_equal(self.outputs["s_rotor"], 0.625 - ds)
        npt.assert_almost_equal(self.outputs["s_generator"], 0.625 - ds)
        npt.assert_almost_equal(self.outputs["s_gearbox"], 3.3 - ds)
        npt.assert_almost_equal(self.outputs["s_mb1"], 5.95 - ds)
        npt.assert_almost_equal(self.outputs["s_mb2"], 3.95 - ds)
        npt.assert_almost_equal(self.outputs["L_bedplate"], 6.95 * ct)
        npt.assert_almost_equal(self.outputs["H_bedplate"], 4.875 - (2 + 6.95) * st)
        npt.assert_almost_equal(self.outputs["bedplate_web_height"], 4.725 - (2 + 6.95) * st)
        npt.assert_almost_equal(self.outputs["constr_length"], (2 + 6.95) * ct - 2 - 2 - 0.5 * 6.5)
        npt.assert_almost_equal(self.outputs["constr_height"], 4.725 - (2 + 6.95) * st)

    def testClearance(self):
        """The bedplate is below the lowest points of the gearbox and the generator."""
        gearbox = 4.875 - (2 + 3.1 + 1.1) * st  # height of the shaft at the rear ends
        generator = 4.875 - (2 + 6.95) * st
        for D_gearbox, R_generator, H in (
            (2.0, 1.4, generator - 1.4 * ct), (4.0, 1.0, gearbox - 2.0 * ct), (2.0, 4.0, generator - 4.0 * ct)
        ):  # fmt: skip
            self.inputs["D_gearbox"], self.inputs["R_generator"] = np.array([D_gearbox]), np.array([R_generator])
            lay.GearedLayout().compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
            npt.assert_almost_equal(self.outputs["H_bedplate"], H)
            npt.assert_almost_equal(self.outputs["constr_height"], H - 0.15)
            # There is no room for the web below the largest generator
            npt.assert_almost_equal(self.outputs["bedplate_web_height"], max(H - 0.15, lay.WEB_MIN))

    def testMassValues(self):
        self.inputs["tilt"] = np.zeros(1)
        self.discrete_inputs["upwind"] = True
        myones = np.ones(5)
        self.inputs["lss_diameter"] = 2.0 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        myones = np.ones(3)
        self.inputs["hss_diameter"] = 1.5 * myones
        self.inputs["hss_wall_thickness"] = 0.04 * myones
        myobj = lay.GearedLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        rho = self.inputs["lss_rho"]
        m_bedplate = 2 * rho * (2 * 1.5 * 0.05 + 4.725 * 0.05) * 6.95
        npt.assert_almost_equal(self.outputs["bedplate_mass"], m_bedplate)
        npt.assert_almost_equal(self.outputs["bedplate_cm"], np.r_[0.5 * 6.95 - 2.0, 0.0, 0.5 * 4.725 + 0.05])

        # Bedplate inertia from its six plates, as boxes [width, height, y, z] around the center of mass
        L = 6.95
        I = np.zeros(3)
        for y in (-0.25 * 6.5, 0.25 * 6.5):
            for b, h, z in ((1.5, 0.05, 2.3875), (1.5, 0.05, -2.3875), (0.05, 4.725, 0.0)):
                m = rho * L * b * h
                I += m * np.r_[(b**2 + h**2) / 12 + y**2 + z**2, (L**2 + h**2) / 12 + z**2, (L**2 + b**2) / 12 + y**2]
        npt.assert_allclose(self.outputs["bedplate_I"], np.r_[I, np.zeros(3)], rtol=1e-12)

        m_lss = rho * np.pi * (1**2 - 0.95**2) * self.outputs["L_lss"]
        npt.assert_almost_equal(self.outputs["lss_mass"], m_lss)
        npt.assert_almost_equal(self.outputs["lss_cm"], 0.5 * (self.outputs["s_lss"][0] + self.outputs["s_lss"][-1]))
        npt.assert_almost_equal(self.outputs["lss_I"][0], 0.5 * m_lss * (1**2 + 0.95**2))
        npt.assert_almost_equal(
            self.outputs["lss_I"][1], (1 / 12) * m_lss * (3 * (1**2 + 0.95**2) + self.outputs["L_lss"] ** 2)
        )

        m_hss = rho * np.pi * (0.75**2 - 0.71**2) * self.inputs["L_hss"]
        npt.assert_almost_equal(self.outputs["hss_mass"], m_hss)
        npt.assert_almost_equal(self.outputs["hss_cm"], 0.5 * (self.outputs["s_hss"][0] + self.outputs["s_hss"][-1]))
        npt.assert_almost_equal(self.outputs["hss_I"][0], 0.5 * m_hss * (0.75**2 + 0.71**2))
        npt.assert_almost_equal(
            self.outputs["hss_I"][1], (1 / 12) * m_hss * (3 * (0.75**2 + 0.71**2) + self.inputs["L_hss"] ** 2)
        )

        self.discrete_inputs["upwind"] = False
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
        npt.assert_almost_equal(self.outputs["bedplate_cm"], np.r_[2 - 0.5 * 6.95, 0.0, 0.5 * 4.725 + 0.05])
        npt.assert_almost_equal(self.outputs["lss_cm"], 0.5 * (self.outputs["s_lss"][0] + self.outputs["s_lss"][-1]))
        npt.assert_almost_equal(self.outputs["hss_cm"], 0.5 * (self.outputs["s_hss"][0] + self.outputs["s_hss"][-1]))

    def testMassValues_Override(self):
        self.inputs["tilt"] = np.zeros(1)
        self.discrete_inputs["upwind"] = True
        myones = np.ones(5)
        self.inputs["lss_diameter"] = 2.0 * myones
        self.inputs["lss_wall_thickness"] = 0.05 * myones
        myones = np.ones(3)
        self.inputs["hss_diameter"] = 1.5 * myones
        self.inputs["hss_wall_thickness"] = 0.04 * myones
        self.inputs["bedplate_mass_user"] = [1.e4]
        myobj = lay.GearedLayout()
        myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        #rho = self.inputs["lss_rho"]
        m_bedplate = 1e4 #2 * rho * (2 * 1.5 * 0.05 + 4.725 * 0.05) * 6.95
        npt.assert_almost_equal(self.outputs["bedplate_mass"], m_bedplate)
        npt.assert_almost_equal(self.outputs["bedplate_cm"], np.r_[0.5 * 6.95 - 2.0, 0.0, 0.5 * 4.725 + 0.05])


def layout_problem(component, **changes):
    values = {
        "L_12": 2.0, "L_h1": 1.0, "L_generator": 3.25, "L_hss": 0.75, "L_gearbox": 1.2, "overhang": 11.5, "drive_height": 4.875,
        "tilt": 5.0, "access_diameter": 0.9, "D_top": 6.5, "hub_diameter": 4.0, "lss_rho": 7850.0, "hss_rho": 7800.0,
        "bedplate_rho": 7700.0, "lss_diameter": [2.3, 2.6], "nose_diameter": [1.33, 1.5], "lss_wall_thickness": [0.05, 0.06],
        "nose_wall_thickness": [0.04, 0.05], "bedplate_wall_thickness": [0.06, 0.05, 0.07, 0.04], "hss_diameter": [0.5, 0.6],
        "hss_wall_thickness": [0.05, 0.06], "bedplate_flange_width": 1.5, "bedplate_flange_thickness": 0.05,
        "bedplate_web_thickness": 0.04, "D_gearbox": 1.5, "R_generator": 1.0,
    }  # fmt: skip
    values.update(changes)
    p = om.Problem(reports=False)
    comp = p.model.add_subsystem("comp", component())
    p.setup(force_alloc_complex=True)
    for k in list(comp._var_rel_names["input"]) + list(comp._discrete_inputs):
        if k in values:
            p["comp." + k] = values[k]
    p.run_model()
    return p


class TestPartials(unittest.TestCase):
    def testPartials(self):
        users = {"lss_mass_user": 1e4, "hss_mass_user": 1e3, "bedplate_mass_user": 5e4}
        for component in (lay.DirectLayout, lay.GearedLayout):
            for changes in ({}, {"upwind": False}, {"overhang": 7.0}, {"tilt": 0.0}, {"D_gearbox": 3.0}, {"R_generator": 5.0}, users):
                p = layout_problem(component, **changes)
                check_partials(self, p.model.comp)


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestDirectLayout),
        unittest.TestLoader().loadTestsFromTestCase(TestGearedLayout),
        unittest.TestLoader().loadTestsFromTestCase(TestPartials),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
