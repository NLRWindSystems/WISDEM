import unittest
import os

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.rotorse.rotor_elasticity as rel
from wisdem.commonse.cross_sections import Tube
from wisdem.rotorse.rotor_elasticity import generate_KI, KI_to_Elastic
import wisdem.precomp.properties as prop
import wisdem.precomp.precomp_to_beamdyn as pc2bd
from wisdem.precomp.corrections import NEW_OUTPUTS
from wisdem.precomp.shear_flow import SHEAR_OUTPUTS
from wisdem.test.test_rotorse.test_rotor_structure import assert_partials

try:
   import cPickle as pickle
except Exception:
   import pickle

mydir = os.path.dirname(os.path.realpath(__file__))  # get path to this file
# https://stackoverflow.com/questions/20716812/saving-and-loading-multiple-objects-in-pickle-file
def loadall(filename):
    with open(os.path.join(mydir, filename), "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                break

class TestRE(unittest.TestCase):
    def setUp(self):
        self.discrete_inputs = {}
        self.discrete_outputs = {}
        self.inputs = {}
        self.outputs = {}
        self.options = {}
        self.options = {}
        self.options["WISDEM"] = {}
        self.options["WISDEM"]["RotorSE"] = {}
        self.options["WISDEM"]["RotorSE"]["n_xy"] = npts = 101
        self.options["WISDEM"]["RotorSE"]["n_span"] = nspan = 31
        self.options["WISDEM"]["RotorSE"]["n_webs"] = nweb = 0
        self.options["WISDEM"]["RotorSE"]["n_layers"] = nlay = 1
        self.options["WISDEM"]["RotorSE"]["te_ss"] = "none"
        self.options["WISDEM"]["RotorSE"]["te_ps"] = "none"
        self.options["WISDEM"]["RotorSE"]["spar_cap_ss"] = "none"
        self.options["WISDEM"]["RotorSE"]["spar_cap_ps"] = "none"
        self.options["WISDEM"]["RotorSE"]["layer_name"] = ["mylayer"]
        self.options["WISDEM"]["RotorSE"]["layer_mat"] = ["mymat"]
        self.options["materials"] = {}
        self.options["materials"]["n_mat"] = nmat = 1
        self.options["General"] = {}
        self.options["General"]["verbosity"] = False

        # Use a tubular blade
        self.inputs["r"] = np.linspace(0.0, 10.0, nspan)
        self.inputs["theta"] = np.zeros(nspan)
        self.inputs["chord"] = 2 * np.ones(nspan)
        self.inputs["section_offset_y"] = 1. * np.ones(nspan) # 0=LE, 1=TE
        self.inputs["precurve"] = np.zeros(nspan)
        self.inputs["presweep"] = np.zeros(nspan)
        self.inputs["coord_xy_interp"] = np.zeros( (nspan, npts, 2) )
        angle = np.linspace(0, 2*np.pi, npts)
        for k in range(nspan):
            self.inputs["coord_xy_interp"][k,:,0] = 0.5 * np.cos(angle) + 0.5
            self.inputs["coord_xy_interp"][k,:,1] = 0.5 * np.sin(angle)
        self.inputs["coord_xy_interp"][:,0,1] = 0.0
        self.inputs["coord_xy_interp"][:,-1,1] = 0.0
        self.inputs["uptilt"] = np.zeros(1)
        self.discrete_inputs["n_blades"] = 3
        self.inputs["web_start_nd"] = self.inputs["web_end_nd"] = np.zeros((nweb, nspan))
        self.discrete_inputs["build_layer"] = np.zeros(nlay)
        self.inputs["layer_thickness"] = 0.01 * np.ones((nlay, nspan))
        self.inputs["layer_start_nd"] = np.zeros((nlay, nspan))
        self.inputs["layer_end_nd"] = np.ones((nlay, nspan))
        self.inputs["fiber_orientation"] = 90 * np.ones((nlay, nspan))

        self.discrete_inputs["mat_name"] = ["mymat"]
        self.discrete_inputs["orth"] = np.zeros(nmat)
        self.inputs["E"] = 1e10 * np.ones((nmat,3))
        self.inputs["G"] = 1e8 * np.ones((nmat,3))
        self.inputs["nu"] = 0.33 * np.ones((nmat,3))
        self.inputs["rho"] = 1e3 * np.ones(nmat)
        self.inputs["joint_position"] = self.inputs["joint_mass"] = 0.0

        self.mytube = Tube(self.inputs["chord"][0], self.inputs["layer_thickness"][0,0])

    def run_precomp(self):

        self.myobj = rel.RunPreComp(modeling_options=self.options, opt_options={})
        rotorse_options = self.options["WISDEM"]["RotorSE"]
        self.myobj.n_span = rotorse_options["n_span"]
        self.myobj.n_webs = rotorse_options["n_webs"]
        self.myobj.n_layers = rotorse_options["n_layers"]
        self.myobj.n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry
        mat_init_options = self.options["materials"]
        self.myobj.n_mat = mat_init_options["n_mat"]
        self.myobj.verbosity = self.options["General"]["verbosity"]

        self.myobj.te_ss_var = rotorse_options["te_ss"]
        self.myobj.te_ps_var = rotorse_options["te_ps"]
        self.myobj.spar_cap_ss_var = rotorse_options["spar_cap_ss"]
        self.myobj.spar_cap_ps_var = rotorse_options["spar_cap_ps"]
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)
        for k in self.outputs.keys():
            if type(self.outputs[k]) == type(np.array([])):
                self.inputs[k] = self.outputs[k]
            else:
                self.inputs[k] = np.array([ self.outputs[k] ])
        self.myobj = rel.TotalBladeProperties(modeling_options=self.options, opt_options={})

    def test_input_is_kept(self):
        # The airfoils do not start at x=0. RunPreComp moves them for its own use only
        self.inputs["coord_xy_interp"][:, :, 0] += 0.25
        before = self.inputs["coord_xy_interp"].copy()
        self.run_precomp()
        npt.assert_array_equal(self.inputs["coord_xy_interp"], before)

    def test_twist_is_connected(self):
        # The twist of the blade has to reach the component with the matrices K and I too
        self.options["WISDEM"]["RotorSE"]["n_webs"] = 1
        self.options["user_elastic"] = {"blade": False}
        prob = om.Problem(rel.RotorElasticity(modeling_options=self.options, opt_options={}), reports=False)
        prob.setup()
        prob.final_setup()
        names = [m["prom_name"] for _, m in prob.model.list_inputs(prom_name=True, out_stream=None)]
        self.assertNotIn("generate_KI.theta", names)
        self.assertEqual(names.count("theta"), 2)

    def test_no_pitch(self):
        self.run_precomp()
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(self.outputs["z"], self.inputs["r"])
        npt.assert_almost_equal(self.outputs["x_cg"], 0.0)
        npt.assert_almost_equal(self.outputs["x_tc"], 0.0)
        npt.assert_almost_equal(self.outputs["x_sc"], 0.0)
        npt.assert_almost_equal(self.outputs["y_cg"], 0.0)
        npt.assert_almost_equal(self.outputs["y_tc"], 0.0)
        npt.assert_almost_equal(self.outputs["y_sc"], 0.0)
        npt.assert_almost_equal(self.outputs["EIxy"], 0.0, decimal=6)
        npt.assert_almost_equal(self.outputs["A"], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["EIxx"]/self.inputs["E"][0,0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["EIyy"]/self.inputs["E"][0,0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["GJ"]/self.inputs["G"][0,0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["EA"]/self.inputs["E"][0,0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoA"]/self.inputs["rho"][0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoJ"]/self.inputs["rho"][0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["Tw_iner"], 0.0)
        npt.assert_almost_equal(self.outputs["flap_iner"]/self.inputs["rho"][0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["edge_iner"]/self.inputs["rho"][0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["blade_mass"], self.mytube.Area*self.inputs["rho"][0]*self.inputs["r"][-1], decimal=-1)
        npt.assert_almost_equal(self.outputs["mass_all_blades"], 3*self.outputs["blade_mass"], decimal=3)
        idx = np.int_(np.floor(0.5*self.inputs["r"].size))
        npt.assert_almost_equal(self.outputs["blade_cg_hubcs"], self.inputs["r"][idx], decimal=1)
        npt.assert_almost_equal(self.outputs["blade_moment_of_inertia"], self.outputs["blade_mass"]*self.inputs["r"][-1]**2/3.0, decimal=-1)

        '''
        self.outputs["xu_spar"]
        self.outputs["xl_spar"]
        self.outputs["yu_spar"]
        self.outputs["yl_spar"]
        self.outputs["xu_te"]
        self.outputs["xl_te"]
        self.outputs["yu_te"]
        self.outputs["yl_te"]
        self.outputs["I_all_blades"]
        '''
        
    def test_with_pitch(self):
        self.inputs["theta"] = 45 * np.ones(self.inputs["theta"].shape)
        
        self.run_precomp()
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(self.outputs["z"], self.inputs["r"])
        npt.assert_almost_equal(self.outputs["x_cg"], 0.0)
        npt.assert_almost_equal(self.outputs["x_tc"], 0.0)
        npt.assert_almost_equal(self.outputs["x_sc"], 0.0)
        npt.assert_almost_equal(self.outputs["y_cg"], 0.0)
        npt.assert_almost_equal(self.outputs["y_tc"], 0.0)
        npt.assert_almost_equal(self.outputs["y_sc"], 0.0)
        npt.assert_almost_equal(self.outputs["EIxy"], 0.0, decimal=6)
        npt.assert_almost_equal(self.outputs["A"], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["EIxx"]/self.inputs["E"][0,0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["EIyy"]/self.inputs["E"][0,0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["GJ"]/self.inputs["G"][0,0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["EA"]/self.inputs["E"][0,0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoA"]/self.inputs["rho"][0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoJ"]/self.inputs["rho"][0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["Tw_iner"], 45.0)
        npt.assert_almost_equal(self.outputs["flap_iner"]/self.inputs["rho"][0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["edge_iner"]/self.inputs["rho"][0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["blade_mass"], self.mytube.Area*self.inputs["rho"][0]*self.inputs["r"][-1], decimal=-1)
        npt.assert_almost_equal(self.outputs["mass_all_blades"], 3*self.outputs["blade_mass"], decimal=3)
        idx = np.int_(np.floor(0.5*self.inputs["r"].size))
        npt.assert_almost_equal(self.outputs["blade_cg_hubcs"], self.inputs["r"][idx], decimal=1)
        npt.assert_almost_equal(self.outputs["blade_moment_of_inertia"], self.outputs["blade_mass"]*self.inputs["r"][-1]**2/3.0, decimal=-1)
        
        
    def test_with_le_pitch_axis(self):
        self.inputs["section_offset_y"] = np.zeros(self.inputs["section_offset_y"].shape)
        
        self.run_precomp()
        self.myobj.compute(self.inputs, self.outputs, self.discrete_inputs, self.discrete_outputs)

        npt.assert_equal(self.outputs["z"], self.inputs["r"])
        npt.assert_almost_equal(self.outputs["x_cg"], 0.0)
        npt.assert_almost_equal(self.outputs["x_tc"], 0.0)
        npt.assert_almost_equal(self.outputs["x_sc"], 0.0)
        npt.assert_almost_equal(self.outputs["y_cg"], 1.0)
        npt.assert_almost_equal(self.outputs["y_tc"], 1.0)
        npt.assert_almost_equal(self.outputs["y_sc"], 1.0)
        npt.assert_almost_equal(self.outputs["EIxy"], 0.0, decimal=6)
        npt.assert_almost_equal(self.outputs["A"], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["EIxx"]/self.inputs["E"][0,0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["EIyy"]/self.inputs["E"][0,0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["GJ"]/self.inputs["G"][0,0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["EA"]/self.inputs["E"][0,0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoA"]/self.inputs["rho"][0], self.mytube.Area, decimal=3)
        npt.assert_almost_equal(self.outputs["rhoJ"]/self.inputs["rho"][0], self.mytube.J0, decimal=3)
        npt.assert_almost_equal(self.outputs["Tw_iner"], 0.0)
        npt.assert_almost_equal(self.outputs["flap_iner"]/self.inputs["rho"][0], self.mytube.Iyy, decimal=3)
        npt.assert_almost_equal(self.outputs["edge_iner"]/self.inputs["rho"][0], self.mytube.Ixx, decimal=3)
        npt.assert_almost_equal(self.outputs["blade_mass"], self.mytube.Area*self.inputs["rho"][0]*self.inputs["r"][-1], decimal=-1)
        npt.assert_almost_equal(self.outputs["mass_all_blades"], 3*self.outputs["blade_mass"], decimal=3)
        idx = np.int_(np.floor(0.5*self.inputs["r"].size))
        npt.assert_almost_equal(self.outputs["blade_cg_hubcs"], self.inputs["r"][idx], decimal=1)
        npt.assert_almost_equal(self.outputs["blade_moment_of_inertia"], self.outputs["blade_mass"]*self.inputs["r"][-1]**2/3.0, decimal=-1)

    def test_KI_to_Elastic(self):

        fnames = ['../test_precomp/section_dump_iea15mw.pkl']
        
        for f in fnames:
            with self.subTest(f=f):
                myitems = loadall(f)
                nsec = myitems.__next__()
                for k in range(nsec):
                    with self.subTest(i=k):
                        chord = myitems.__next__()
                        theta = myitems.__next__()
                        th_prime = myitems.__next__()
                        le_loc = myitems.__next__()
                        xnode = myitems.__next__()
                        ynode = myitems.__next__()
                        E1 = myitems.__next__()
                        E2 = myitems.__next__()
                        G12 = myitems.__next__()
                        nu12 = myitems.__next__()
                        rho = myitems.__next__()
                        locU = myitems.__next__()
                        n_laminaU = myitems.__next__()
                        n_pliesU = myitems.__next__()
                        tU = myitems.__next__()
                        thetaU = myitems.__next__()
                        mat_idxU = myitems.__next__()
                        locL = myitems.__next__()
                        n_laminaL = myitems.__next__()
                        n_pliesL = myitems.__next__()
                        tL = myitems.__next__()
                        thetaL = myitems.__next__()
                        mat_idxL = myitems.__next__()
                        nwebs = myitems.__next__()
                        locW = myitems.__next__()
                        n_laminaW = myitems.__next__()
                        n_pliesW = myitems.__next__()
                        tW = myitems.__next__()
                        thetaW = myitems.__next__()
                        mat_idxW = myitems.__next__()

                        results_fort = myitems.__next__()
                        results_py = prop.properties(chord,
                                                     theta,
                                                     th_prime,
                                                     le_loc,
                                                     xnode,
                                                     ynode,
                                                     E1,
                                                     E2,
                                                     G12,
                                                     nu12,
                                                     rho,
                                                     locU,
                                                     n_laminaU,
                                                     n_pliesU,
                                                     tU,
                                                     thetaU,
                                                     mat_idxU,
                                                     locL,
                                                     n_laminaL,
                                                     n_pliesL,
                                                     tL,
                                                     thetaL,
                                                     mat_idxL,
                                                     nwebs,
                                                     locW,
                                                     n_laminaW,
                                                     n_pliesW,
                                                     tW,
                                                     thetaW,
                                                     mat_idxW,
                                                     )

                    if k==15:
                        (eifbar,eilbar,gjbar,eabar,eiflbar,
                        sfbar,slbar,sftbar,sltbar,satbar,
                        z_sc,y_sc,ztc_ref,ytc_ref,
                        mass,area,iflap_eta,ilag_zeta,tw_iner,
                        zcm_ref,ycm_ref) = results_py

                        EIxx  = eilbar
                        EIyy  = eifbar
                        GJ  = gjbar
                        EA  = eabar
                        EIxy  = eiflbar
                        EA_EIxx  = slbar
                        EA_EIyy  = sfbar
                        EIxx_GJ  = sltbar
                        EIyy_GJ  = sftbar
                        EA_GJ  = satbar
                        x_sc  = z_sc
                        y_sc  = y_sc
                        x_tc  = ztc_ref
                        y_tc  = ytc_ref
                        rhoA  = mass
                        A  = area
                        flap_iner  = iflap_eta
                        edge_iner  = ilag_zeta
                        Tw_iner  = tw_iner
                        x_cg  = zcm_ref
                        y_cg  = ycm_ref


                        # Build stiffness matrix at the reference axis
                        K_precomp = pc2bd.pc2bd_K(
                            EA,
                            EIxx,
                            EIyy,
                            EIxy,
                            EA_EIxx,
                            EA_EIyy,
                            EIxx_GJ,
                            EIyy_GJ,
                            EA_GJ,
                            GJ,
                            flap_iner+edge_iner,
                            edge_iner,
                            flap_iner,
                            x_sc,
                            y_sc,
                            )
                        # Build inertia matrix at the reference axis
                        I_precomp = pc2bd.pc2bd_I(
                            rhoA,
                            edge_iner,
                            flap_iner,
                            edge_iner+flap_iner,
                            x_cg,
                            y_cg,
                            np.deg2rad(Tw_iner),
                            np.deg2rad(theta),
                            )
                        

                        dummy_options = {}
                        dummy_options['WISDEM'] = {}
                        dummy_options['WISDEM']['RotorSE'] = {}
                        dummy_options['WISDEM']['RotorSE']["n_span"] = 1

                        prob = om.Problem()
                        prob.model.add_subsystem("KI_reverse", KI_to_Elastic(modeling_options=dummy_options), promotes=["*"])
                        prob.setup()

                        prob.set_val("K", K_precomp)
                        prob.set_val("I", I_precomp)
                        prob.set_val("theta", theta)

                        prob.run_model()
                        Tw_iner_back = prob.get_val("Tw_iner")
                        x_cg_back = prob.get_val("x_cg")
                        y_cg_back = prob.get_val("y_cg")
                        edge_iner_back = prob.get_val("edge_iner")
                        flap_iner_back = prob.get_val("flap_iner")
                        EIxx_back = prob.get_val("EIxx")
                        EIyy_back = prob.get_val("EIyy")
                        x_tc_back = prob.get_val("x_tc")
                        y_tc_back = prob.get_val("y_tc")
                        x_sc_back = prob.get_val("x_sc")
                        y_sc_back = prob.get_val("y_sc")
                        GJ_back = prob.get_val("GJ")
                        npt.assert_allclose(prob.get_val("EIxy"), EIxy, rtol=1e-6)
                        npt.assert_almost_equal(Tw_iner, Tw_iner_back, decimal=6)
                        npt.assert_almost_equal(x_cg, x_cg_back, decimal=6)
                        npt.assert_almost_equal(np.abs(edge_iner-edge_iner_back)/edge_iner, 0.0, decimal=6)
                        npt.assert_almost_equal(np.abs(flap_iner-flap_iner_back)/flap_iner, 0.0, decimal=6)
                        npt.assert_almost_equal(y_cg, y_cg_back, decimal=6)
                        npt.assert_almost_equal(x_tc, x_tc_back, decimal=2)
                        npt.assert_almost_equal(y_tc, y_tc_back, decimal=2)
                        npt.assert_almost_equal(x_sc, x_sc_back, decimal=2)
                        npt.assert_almost_equal(y_sc, y_sc_back, decimal=2)
                        npt.assert_almost_equal(np.abs(EIxx-EIxx_back)/EIxx, 0.0, decimal=6)
                        npt.assert_almost_equal(np.abs(EIyy-EIyy_back)/EIyy, 0.0, decimal=6)
                        npt.assert_almost_equal(np.abs(GJ-GJ_back)/GJ, 0.0, decimal=6)

        

    def airfoil(self, thickness, camber, te_gap, n_xy):
        """Coordinates from the trailing edge along the suction side to the leading edge and back"""
        half = n_xy // 2
        x = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, half + 1)))
        shape = 5 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
        middle = 4 * camber * x * (1 - x)
        y = [middle + sign * (thickness * shape + 0.5 * te_gap * x) for sign in (1, -1)]
        return np.c_[np.r_[x, x[-2::-1]], np.r_[y[0], y[1][-2::-1]]]

    def precomp(self, te_gap, corrections=False):
        """RunPreComp for a small blade with skin, spar caps, cores, reinforcement and two webs, and its inputs"""
        n, n_xy = 5, 61
        names = ["skin", "cap_ss", "cap_ps", "te_ss", "te_ps", "core_ss", "core_ps", "web1", "web2"]
        mats = ["triax", "uni", "uni", "uni", "uni", "foam", "foam", "biax", "biax"]
        rotorse = dict(n_span=n, n_webs=2, n_layers=len(names), n_xy=n_xy, te_ss="te_ss", te_ps="te_ps", spar_cap_ss="cap_ss",
                       spar_cap_ps="cap_ps", layer_name=names, layer_mat=mats, precomp_corrections=corrections)  # fmt: skip
        options = {"WISDEM": {"RotorSE": rotorse}, "materials": {"n_mat": 4}, "General": {"verbosity": False}}
        s = np.linspace(0, 1, n)
        rows = lambda *values: np.array([v * np.ones(n) for v in values])
        start = rows(0.0, 0.25, 0.65, 0.0, 0.93, 0.08, 0.76, 0.0, 0.0)
        end = rows(1.0, 0.35, 0.75, 0.07, 1.0, 0.24, 0.92, 0.0, 0.0)
        inputs = dict(
            r=2.0 + 58 * s + s * (1 - s), theta=15 * (1 - s) ** 2, chord=4.0 - 3 * s, section_offset_y=1.4 - s,
            coord_xy_interp=np.array([self.airfoil(0.4 - 0.2 * v, 0.02 + 0.01 * v, te_gap, n_xy) for v in s]),
            web_start_nd=rows(0.26, 0.34), web_end_nd=rows(0.74, 0.66), layer_start_nd=start, layer_end_nd=end,
            layer_thickness=np.outer([0.004, 0.05, 0.045, 0.01, 0.012, 0.03, 0.025, 0.006, 0.005], 1.2 - 0.7 * s),
            fiber_orientation=np.outer([5.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0], np.ones(n)),
            E=np.array([[2.9e10, 1.4e10, 1.4e10], [4.5e10, 1.6e10, 1.6e10], [1.2e8, 1.1e8, 1.2e8], [1.1e10, 1.2e10, 1.1e10]]),
            G=np.array([[9.4e9] * 3, [3.3e9] * 3, [4.9e7] * 3, [1.3e10] * 3]),
            nu=np.array([[0.5] * 3, [0.26] * 3, [0.18] * 3, [0.5] * 3]), rho=np.array([1940.0, 1940.0, 130.0, 1940.0]),
            joint_position=0.5, joint_mass=1000.0,
        )  # fmt: skip
        discrete = dict(build_layer=np.array([0, 1, 1, 1, 1, 1, 1, -1, -2]), mat_name=["triax", "uni", "foam", "biax"])
        return rel.RunPreComp(modeling_options=options, opt_options={}), inputs, discrete

    def test_layer_names_for_strains(self):
        """Upper and lower case do not matter for the layers with the strains, and a missing layer gives a warning"""
        places = []
        for change in (str, str.upper, lambda name: "missing"):
            comp, inputs, discrete = self.precomp(0.0)
            rotorse = comp.options["modeling_options"]["WISDEM"]["RotorSE"]
            rotorse.update({k: change(rotorse[k]) for k in ("spar_cap_ss", "spar_cap_ps", "te_ss", "te_ps")})
            prob = om.Problem(reports=False)
            prob.model.add_subsystem("c", comp)
            if change("a") == "missing":
                with self.assertLogs("wisdem/weis", "WARNING") as log:
                    prob.setup()
                self.assertEqual(len(log.output), 4)
            else:
                prob.setup()
            for k, v in {**inputs, **discrete}.items():
                prob["c." + k] = v
            prob.run_model()
            places.append(np.array([prob["c." + k] for k in ("xu_spar", "yu_spar", "xl_spar", "yl_spar", "xu_te", "yl_te")]))
        npt.assert_array_equal(places[0], places[1])
        self.assertGreater(np.abs(places[0] - places[2]).max(), 0.1)

    def test_partials_precomp(self):
        for te_gap in (0.0, 0.01):  # sharp trailing edge, and flatback with a web there
            with self.subTest(te_gap=te_gap):
                comp, inputs, discrete = self.precomp(te_gap)
                prob = assert_partials(comp, inputs, discrete)

                # and with finite differences of real numbers, for chord and thickness together with the airfoils
                change = {k: 0.1 * inputs[k] for k in ("chord", "layer_thickness")}
                change["coord_xy_interp"] = inputs["coord_xy_interp"] * [0.0, 0.1]
                d = comp.directional_derivative({k: comp._inputs[k].copy() for k in comp._inputs}, change)
                results = []
                for h in (1e-4, -1e-4):
                    for k, v in change.items():
                        prob["c." + k] = inputs[k] + h * v
                    prob.run_model()
                    results.append({k: comp._outputs[k].copy() for k in d})
                for k in ("EA", "EIxx", "EIyy", "GJ", "rhoA", "A", "xu_spar", "yl_te"):
                    fd = (results[0][k] - results[1][k]) / 2e-4
                    npt.assert_allclose(d[k], fd, rtol=1e-4, atol=1e-6 * np.abs(results[0][k]).max())

    def test_shear_flow(self):
        """Shear center and torsional stiffness for the deflected shape, and their place in the stiffness matrices"""
        for te_gap in (0.0, 0.01):
            with self.subTest(te_gap=te_gap):
                comp, inputs, discrete = self.precomp(te_gap)
                comp.options["modeling_options"]["WISDEM"]["RotorSE"]["aeroelastic_deflection"] = True
                prob = assert_partials(comp, inputs, discrete, floor=1e-4)
                values = {k: prob["c." + k].copy() for k in rel.generate_KI.STIFFNESS + rel.generate_KI.INERTIA + list(SHEAR_OUTPUTS)}

                # the shear center moves with the section, and has no influence on the results of PreComp
                prob["c.section_offset_y"] = inputs["section_offset_y"] + 0.3
                prob.run_model()
                npt.assert_allclose(prob["c.y_shear"], values["y_shear"] - 0.3, rtol=1e-9)
                npt.assert_allclose(prob["c.x_shear"], values["x_shear"], rtol=1e-9)
                npt.assert_allclose(prob["c.GJ_cells"], values["GJ_cells"], rtol=1e-9)
                plain, *_ = self.precomp(te_gap)
                other = om.Problem(reports=False)
                other.model.add_subsystem("c", plain)
                other.setup()
                for k, v in {**inputs, **discrete}.items():
                    other["c." + k] = v
                other.run_model()
                for k in ("GJ", "EA", "y_tc", "rhoA"):
                    npt.assert_array_equal(other["c." + k], values[k])

                options = {"WISDEM": {"RotorSE": {"n_span": 5, "aeroelastic_deflection": True, "precomp_corrections": False}}}
                prob = assert_partials(generate_KI(modeling_options=options), values)
                S = np.linalg.inv(prob["c.K"])
                npt.assert_allclose(1.0 / S[:, 5, 5], values["GJ_cells"], rtol=2e-3)  # but for couplings with bending
                # a force at the shear center does not twist the section
                y = S[:, 5, 0] / S[:, 5, 5]
                npt.assert_allclose(y, values["y_shear"], atol=1e-3)

    def test_corrections(self):
        """Derivatives with the corrections of PreComp, and the same centers and stiffnesses in the 6x6 matrices"""
        options = {"WISDEM": {"RotorSE": {"n_span": 5}}}  # the corrections are the default
        for te_gap in (0.0, 0.01):
            with self.subTest(te_gap=te_gap):
                comp, inputs, discrete = self.precomp(te_gap, corrections=True)
                prob = assert_partials(comp, inputs, discrete, tol=1e-5, floor=1e-4)
                matrix = generate_KI(modeling_options=options)
                names = [k for k in rel.generate_KI.STIFFNESS + rel.generate_KI.INERTIA if k != "theta"] + ["x_sc", "y_sc"]
                v = {k: prob["c." + k].copy() for k in names + list(NEW_OUTPUTS)}
                other = om.Problem(reports=False)
                other.model.add_subsystem("c", self.precomp(te_gap)[0])
                other.setup()
                for k, value in {**inputs, **discrete}.items():
                    other["c." + k] = value
                other.run_model()
                for k in ("EA", "EIxx", "EIyy", "rhoA"):  # counting material twice made all of them too large
                    self.assertTrue(np.all(v[k] < other["c." + k]))
                    npt.assert_allclose(v[k], other["c." + k], rtol=0.15)
                npt.assert_allclose(v["EA_EIxx"], 0.0, atol=1e-9 * v["EA"].max())  # about the tension center

                used = {k: v[k] for k in v if k not in ("rhoJ", "edge_iner", "flap_iner")}
                K = assert_partials(matrix, {**used, "theta": inputs["theta"]})["c.K"]
                S = np.linalg.inv(K)
                stretch = np.linalg.inv(S[:, 2:5, 2:5])  # without shear forces and torsional moment
                npt.assert_allclose(stretch[:, 0, 0], v["EA"], rtol=1e-3)
                npt.assert_allclose(stretch[:, 0, 1] / stretch[:, 0, 0], v["y_tc"], atol=1e-3)
                npt.assert_allclose(-stretch[:, 0, 2] / stretch[:, 0, 0], v["x_tc"], atol=1e-3)
                npt.assert_allclose(1.0 / S[:, 5, 5], v["GJ"], rtol=2e-3)
                npt.assert_allclose(S[:, 5, 0] / S[:, 5, 5], v["y_sc"], atol=2e-3)

    def test_sign_of_flap_edge_coupling(self):
        """In a section of one material the bending stiffness and the inertia have the same distribution, with their coupling"""
        E, rho = 2e10, 1.5e3
        for corrections in (True, False):
            comp, inputs, discrete = self.precomp(0.01 if corrections else 0.0, corrections)
            inputs.update(E=np.full((4, 3), E), G=np.full((4, 3), 0.5 * E), nu=np.zeros((4, 3)), rho=np.full(4, rho), joint_mass=0.0)
            if not corrections:  # only without webs, also at the trailing edge, do the results of PreComp refer to the tension center
                inputs["layer_thickness"][-2:] = 1e-9
            prob = om.Problem(reports=False)
            prob.model.add_subsystem("c", comp)
            options = comp.options["modeling_options"]
            matrix = generate_KI(modeling_options=options)
            prob.model.add_subsystem("m", matrix)
            prob.setup()
            for k, v in {**inputs, **discrete}.items():
                prob["c." + k] = v
            prob.run_model()
            for k in matrix._var_rel_names["input"]:
                prob["m." + k] = inputs["theta"] if k == "theta" else prob["c." + k]
            prob.run_model()
            # about the tension center, which is the center of mass
            x, y = prob["c.x_tc"], prob["c.y_tc"]
            bending = prob["m.K"][:, 3, 4] / E + prob["c.rhoA"] / rho * x * y
            inertia = prob["m.I"][:, 3, 4] / rho + prob["c.rhoA"] / rho * x * y
            self.assertGreater(np.abs(inertia).min(), 0.0)
            npt.assert_allclose(bending, inertia, rtol=1e-2, atol=1e-2 * np.abs(inertia).max(), err_msg=str(corrections))

    def test_corrected_tube(self):
        """A thick tube, whose properties are known.  Those of PreComp contain too much material."""
        D, t, E, G, rho = 2.0, 0.08, 1e10, 1e8, 1e3
        n_xy = 201
        angle = np.linspace(0, 2 * np.pi, n_xy)
        xy = np.c_[0.5 * np.cos(angle) + 0.5, 0.5 * np.sin(angle)]
        xy[[0, -1], 1] = 0.0
        tube = Tube(D, t)
        r = 0.5 * (D - t)
        for corrections in (True, False):
            rotorse = dict(n_span=3, n_webs=0, n_layers=1, n_xy=n_xy, te_ss="none", te_ps="none", spar_cap_ss="none", spar_cap_ps="none",
                           layer_name=["skin"], layer_mat=["m"], precomp_corrections=corrections)  # fmt: skip
            options = {"WISDEM": {"RotorSE": rotorse}, "materials": {"n_mat": 1}, "General": {"verbosity": False}}
            prob = om.Problem(reports=False)
            prob.model.add_subsystem("c", rel.RunPreComp(modeling_options=options, opt_options={}), promotes=["*"])
            prob.setup()
            for k, v in dict(
                r=[0.0, 5.0, 10.0], chord=D, section_offset_y=0.5 * D, coord_xy_interp=np.array([xy] * 3), layer_thickness=t,
                layer_start_nd=0.0, layer_end_nd=1.0, E=E, G=G, nu=0.0, rho=rho, build_layer=np.zeros(1), mat_name=["m"],
            ).items():  # fmt: skip
                prob[k] = v
            prob.run_model()
            exact = dict(rhoA=rho * tube.Area, EA=E * tube.Area, EIxx=E * tube.Ixx, EIyy=E * tube.Iyy, flap_iner=rho * tube.Iyy)
            exact["GJ"] = G * 2 * np.pi * r**3 * t  # of a thin wall
            if corrections:
                for k, v in exact.items():
                    npt.assert_allclose(prob[k], v, rtol=7e-3 if k == "GJ" else 2e-3, err_msg=k)
                # a force is carried by half of the area of a thin tube
                for k in ("GA_flap", "GA_edge"):
                    npt.assert_allclose(prob[k], 0.5 * G * tube.Area, rtol=5e-3, err_msg=k)
                npt.assert_allclose(prob["GA_flap_edge"], 0.0, atol=1e-6 * G)
                for k in ("x_sc", "y_sc", "x_tc", "y_tc"):
                    npt.assert_allclose(prob[k], 0.0, atol=1e-4)
            else:
                for k in ("rhoA", "EA", "EIxx"):
                    self.assertGreater(prob[k][1], 1.03 * exact[k])

    def test_partials_matrices(self):
        n = 5
        options = {"WISDEM": {"RotorSE": {"n_span": n, "precomp_corrections": False}}}
        comp, inputs, discrete = self.precomp(0.01)
        prob = assert_partials(comp, inputs, discrete)
        values = {k: prob["c." + k] for k in rel.generate_KI.STIFFNESS + rel.generate_KI.INERTIA}
        prob = assert_partials(generate_KI(modeling_options=options), values)
        matrices = dict(K=prob["c.K"], I=prob["c.I"], theta=values["theta"])

        # Back to the inertia of the section, whatever the orientation of the principal axes
        back = om.Problem(reports=False)
        back.model.add_subsystem("c", KI_to_Elastic(modeling_options=options))
        back.setup()
        for angle in (-40.0, -5.0, 0.0, 5.0, 40.0):
            prob["c.Tw_iner"] = values["theta"] + angle
            prob.run_model()
            back["c.K"], back["c.I"], back["c.theta"] = prob["c.K"], prob["c.I"], values["theta"]
            back.run_model()
            for k in ("rhoA", "edge_iner", "flap_iner", "x_cg", "y_cg"):
                npt.assert_allclose(back["c." + k], values[k], rtol=1e-6, atol=1e-9 * np.abs(values[k]).max(), err_msg=k)
            npt.assert_allclose(back["c.Tw_iner"], values["theta"] + angle, atol=1e-6)

        rng = np.random.default_rng(0)
        noise = lambda: rng.uniform(-1, 1, (n, 6, 6))
        matrices["K"] = matrices["K"] + 1e-2 * np.abs(matrices["K"]).max() * noise()
        matrices["I"] = matrices["I"] + 1e-2 * np.abs(matrices["I"]).max() * noise()
        assert_partials(KI_to_Elastic(modeling_options=options), matrices)

        comp = rel.assemble_KI(modeling_options=options)
        names = ["K%d%d" % (i, j) for i in range(1, 7) for j in range(i, 7)]
        names += ["mass", "cm_x", "cm_y", "i_edge", "i_flap", "i_plr", "i_cp"]
        assert_partials(comp, {k: rng.uniform(1, 2, n) for k in names})

        comp = rel.TotalBladeProperties(modeling_options=options, opt_options={})
        assert_partials(comp, dict(r=inputs["r"], rhoA=values["rhoA"]))


if __name__ == "__main__":
    unittest.main()
