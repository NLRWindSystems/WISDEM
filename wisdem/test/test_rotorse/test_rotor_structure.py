import os
import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.rotorse.parametrize_rotor as pr
import wisdem.rotorse.rotor_structure as rs
from wisdem.rotorse.rotor import RotorAngles
from wisdem.commonse import gravity

ARCHIVE1 = os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "nrel5mw_test.npz"
ARCHIVE2 = os.path.dirname(os.path.abspath(__file__)) + os.path.sep + "nrel5mw_test2.npz"


def assert_partials(comp, inputs, discrete=None, tol=1e-6, floor=1e-6, seed=0):
    """Compare the partials of a component with directional complex steps of compute, for every output and input.

    All inputs are checked, so that a dependency that is not declared is found too.  Errors are relative to the derivative, or to
    the output times floor if that is larger.
    """
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("c", comp)
    prob.setup(force_alloc_complex=True)
    for k, v in {**inputs, **(discrete or {})}.items():
        prob["c." + k] = v
    prob.run_model()
    comp.run_linearize()
    rng = np.random.default_rng(seed)
    point = {k: comp._inputs[k].copy() for k in comp._inputs}
    for wrt, v in point.items():
        if v.size == 0:
            continue
        size = np.maximum(np.abs(v), 1e-3 * max(np.abs(v).max(), 1e-6))
        d = rng.uniform(-1.0, 1.0, v.shape) * size
        ref = comp.directional_derivative(point, {wrt: d})
        for vector in (comp._dinputs, comp._doutputs, comp._dresiduals):
            vector.set_val(0.0)
        comp._dinputs[wrt] = d
        comp.run_apply_linear("fwd")
        for of in ref:
            scale = max(np.abs(ref[of]).max(), floor * np.abs(comp._outputs[of]).max(), 1e-14)
            npt.assert_allclose(comp._dresiduals[of] / scale, ref[of] / scale, atol=tol, err_msg="{} wrt {}".format(of, wrt))
    return prob


class TestRS(unittest.TestCase):
    def testBladeCurvature(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {"upwind": True}
        npts = 101
        myzero = np.zeros(npts)
        myone = np.ones(npts)
        options = {}
        options["WISDEM"] = {}
        options["WISDEM"]["RotorSE"] = {}
        options["WISDEM"]["RotorSE"]["n_span"] = npts

        myobj = rs.BladeCurvature(modeling_options=options)

        # Straight blade: Z is 'r'
        inputs["r"] = np.linspace(1, 101, npts) # assumes rhub=1
        inputs["precurve"] = myzero
        inputs["presweep"] = myzero
        inputs["precone"] = 0.0
        inputs["blade_cg_hubcs"] = inputs["r"].mean()
        myobj.compute(inputs, outputs, discrete_inputs, {})
        npt.assert_equal(outputs["3d_curv"], myzero)
        npt.assert_equal(outputs["x_az"], myzero)
        npt.assert_equal(outputs["y_az"], myzero)
        npt.assert_equal(outputs["z_az"], inputs["r"])
        npt.assert_equal(outputs["blades_cg_hubcc"], 0.0)

        # Some coning: Z is 'r'
        inputs["precone"] = 3.0
        myobj.compute(inputs, outputs, discrete_inputs, {})
        npt.assert_equal(outputs["3d_curv"], 3 * myone)
        npt.assert_equal(outputs["x_az"], myzero)
        npt.assert_equal(outputs["y_az"], myzero)
        npt.assert_equal(outputs["z_az"], inputs["r"])
        npt.assert_equal(outputs["blades_cg_hubcc"], 51*np.sin(np.deg2rad(3)))

        # Some curve: X is 'flap'
        inputs["precurve"] = np.linspace(0, 1, npts)
        inputs["precone"] = 0.0
        myobj.compute(inputs, outputs, discrete_inputs, {})
        cone = -np.rad2deg(np.arctan(inputs["precurve"] / (inputs["r"] - 1.0 + 1e-20)))
        cone[0] = cone[1]
        npt.assert_almost_equal(outputs["3d_curv"], cone)
        npt.assert_equal(outputs["x_az"], inputs["precurve"])
        npt.assert_equal(outputs["y_az"], myzero)
        npt.assert_equal(outputs["z_az"], inputs["r"])
        npt.assert_almost_equal(outputs["blades_cg_hubcc"], 51*np.sin(np.deg2rad(cone[50])))

        # Some curve: Y is 'edge'
        inputs["precurve"] = myzero
        inputs["presweep"] = np.linspace(0, 1, npts)
        myobj.compute(inputs, outputs, discrete_inputs, {})
        npt.assert_almost_equal(outputs["3d_curv"], myzero)
        npt.assert_equal(outputs["x_az"], myzero)
        npt.assert_equal(outputs["y_az"], inputs["presweep"])
        npt.assert_equal(outputs["z_az"], inputs["r"])
        npt.assert_equal(outputs["blades_cg_hubcc"], np.zeros(3))

        # Some curve and sweep
        inputs["precurve"] = np.linspace(0, 2, npts)
        inputs["presweep"] = np.linspace(0, 1, npts)
        inputs["precone"] = 0.0
        myobj.compute(inputs, outputs, discrete_inputs, {})
        cone = -np.rad2deg(np.arctan(inputs["precurve"] / (inputs["r"] - 1.0 + 1e-20)))
        cone[0] = cone[1]
        npt.assert_almost_equal(outputs["3d_curv"], cone)
        npt.assert_equal(outputs["x_az"], inputs["precurve"])
        npt.assert_equal(outputs["y_az"], inputs["presweep"])
        npt.assert_equal(outputs["z_az"], inputs["r"])
        npt.assert_almost_equal(outputs["blades_cg_hubcc"], 51*np.sin(np.deg2rad(cone[50])))

        # The rotor on the other side of the tower: only the direction away from the nacelle changes
        upwind = {k: np.array(v) for k, v in outputs.items()}
        discrete_inputs["upwind"] = False
        myobj.compute(inputs, outputs, discrete_inputs, {})
        npt.assert_equal(outputs["blades_cg_hubcc"], -upwind["blades_cg_hubcc"])
        npt.assert_equal(outputs["3d_curv"], upwind["3d_curv"])

    def testTotalBladeLoads(self):
        inputs = {}
        outputs = {}
        npts = 101
        myzero = np.zeros(npts)
        myone = np.ones(npts)
        options = {}
        options["WISDEM"] = {}
        options["WISDEM"]["RotorSE"] = {}
        options["WISDEM"]["RotorSE"]["n_span"] = npts

        myobj = rs.TotalBladeLoads(modeling_options=options)

        # Pass through
        inputs["r"] = np.linspace(0, 100, npts)
        inputs["aeroloads_Px"] = 10.0 * myone
        inputs["aeroloads_Py"] = 5.0 * myone
        inputs["aeroloads_Pz"] = 1.0 * myone
        inputs["aeroloads_Omega"] = 0.0
        inputs["aeroloads_pitch"] = 0.0
        inputs["aeroloads_azimuth"] = 0.0
        inputs["theta"] = myzero
        inputs["tilt"] = 0.0
        inputs["3d_curv"] = myzero
        inputs["z_az"] = inputs["r"]
        inputs["rhoA"] = myzero  # 20.0*myone
        inputs["dynamicFactor"] = 1.0
        myobj.compute(inputs, outputs)
        npt.assert_equal(outputs["Px_af"], inputs["aeroloads_Px"])
        npt.assert_equal(outputs["Py_af"], inputs["aeroloads_Py"])
        npt.assert_equal(outputs["Pz_af"], inputs["aeroloads_Pz"])

        # With theta and pitch
        inputs["aeroloads_pitch"] = 20.0
        inputs["theta"] = 70 * myone
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px_af"], -inputs["aeroloads_Py"])
        npt.assert_almost_equal(outputs["Py_af"], inputs["aeroloads_Px"])
        npt.assert_equal(outputs["Pz_af"], inputs["aeroloads_Pz"])

        # With gravity
        inputs["aeroloads_pitch"] = 0.0
        inputs["theta"] = myzero
        inputs["rhoA"] = 20.0 * myone
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px_af"], inputs["aeroloads_Px"])
        npt.assert_almost_equal(outputs["Py_af"], inputs["aeroloads_Py"])
        npt.assert_equal(outputs["Pz_af"], inputs["aeroloads_Pz"] - 20 * gravity)

        # With gravity, az 180
        inputs["aeroloads_azimuth"] = 180.0
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px_af"], inputs["aeroloads_Px"])
        npt.assert_almost_equal(outputs["Py_af"], inputs["aeroloads_Py"])
        npt.assert_equal(outputs["Pz_af"], inputs["aeroloads_Pz"] + 20 * gravity)

        # With gravity, az 90
        inputs["aeroloads_azimuth"] = 90.0
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px_af"], inputs["aeroloads_Px"])
        npt.assert_almost_equal(outputs["Py_af"], inputs["aeroloads_Py"] - 20 * gravity)
        npt.assert_almost_equal(outputs["Pz_af"], inputs["aeroloads_Pz"])

        # With centrifical
        inputs["aeroloads_Omega"] = 5.0
        myobj.compute(inputs, outputs)
        npt.assert_almost_equal(outputs["Px_af"], inputs["aeroloads_Px"])
        npt.assert_almost_equal(outputs["Py_af"], inputs["aeroloads_Py"] - 20 * gravity)
        npt.assert_almost_equal(outputs["Pz_af"], inputs["aeroloads_Pz"] + 20 * inputs["r"] * (5 * 2 * np.pi / 60) ** 2)

    def testRunFrame3DD(self):
        inputs = {}
        outputs = {}

        nrel5mw = np.load(ARCHIVE1)
        for k in nrel5mw.files:
            inputs[k] = nrel5mw[k]

        npts = len(inputs["r"])
        nfreq = 10
        options = {}
        options["WISDEM"] = {}
        options["WISDEM"]["RotorSE"] = {}
        options["WISDEM"]["RotorSE"]["n_span"] = npts
        options["WISDEM"]["RotorSE"]["n_freq"] = nfreq

        myobj = rs.RunFrame3DD(modeling_options=options)
        myobj.n_span = npts
        myobj.n_freq = nfreq
        myobj.compute(inputs, outputs)

        # Truth values
        dx = [
            -0.00000000e+00, 1.64596088e-03, 6.79478246e-03, 1.57050445e-02, 2.91458090e-02,
            4.91275268e-02, 7.77399704e-02, 1.16074484e-01, 1.64635116e-01, 2.23954333e-01,
            2.94567635e-01, 3.76925433e-01, 4.71554748e-01, 5.79407516e-01, 7.01733095e-01,
            8.39734430e-01, 9.94561283e-01, 1.16733969e+00, 1.35922393e+00, 1.57121156e+00,
            1.80456672e+00, 2.06000352e+00, 2.33653339e+00, 2.63228860e+00, 2.94515676e+00,
            3.27275682e+00, 3.61241925e+00, 3.96129797e+00, 4.31631992e+00, 4.67526454e+00,
        ]
        dy = [
            0.00000000e+00, -3.75768410e-04, -1.88460739e-03, -5.73869974e-03, -1.40629990e-02,
            -2.92396124e-02, -5.26547944e-02, -8.43675260e-02, -1.23948829e-01, -1.71132057e-01,
            -2.25722031e-01, -2.87451613e-01, -3.56021439e-01, -4.31232353e-01, -5.12923207e-01,
            -6.00854329e-01, -6.94740631e-01, -7.94257649e-01, -8.99034350e-01, -1.00858800e+00,
            -1.12244417e+00, -1.24010609e+00, -1.36093795e+00, -1.48428781e+00, -1.60954694e+00,
            -1.73615874e+00, -1.86363642e+00, -1.99159068e+00, -2.11975494e+00, -2.24798809e+00,
        ]
        dz = [
            -0.00000000e+00, -6.08049847e-05, -1.38295835e-04, -2.02262885e-04, -2.31911125e-04,
            -1.77048030e-04, 5.21830486e-05, 5.44937884e-04, 1.38198533e-03, 2.65105310e-03,
            4.44721467e-03, 6.86689766e-03, 1.00135809e-02, 1.40208633e-02, 1.90585145e-02,
            2.53139608e-02, 3.29938612e-02, 4.23266994e-02, 5.35680630e-02, 6.69821497e-02,
            8.28868733e-02, 1.01569133e-01, 1.23103856e-01, 1.47409385e-01, 1.74316122e-01,
            2.03561608e-01, 2.34788840e-01, 2.67570065e-01, 3.01409745e-01, 3.35932106e-01,
        ]

        freqs = [
            8.35911726e-01, 1.21882866e+00, 2.95745762e+00, 4.05358756e+00, 6.84096926e+00,
            9.40411433e+00, 1.23059152e+01, 1.26463223e+01, 1.64867868e+01, 1.91801296e+01,
        ]

        npt.assert_almost_equal(outputs["dx"], dx, decimal=2)
        npt.assert_almost_equal(outputs["dy"], dy, decimal=2)
        npt.assert_almost_equal(outputs["dz"], dz, decimal=3)
        npt.assert_almost_equal(outputs["freqs"], freqs, decimal=3)

    def testComputeStrains(self):
        inputs = {}
        outputs = {}

        nrel5mw = np.load(ARCHIVE1)
        for k in nrel5mw.files:
            inputs[k.replace("_strain_", "_")] = nrel5mw[k]

        nrel5mw = np.load(ARCHIVE2)
        for k in nrel5mw.files:
            inputs[k.replace("_strain_", "_")] = nrel5mw[k]

        npts = len(inputs["EA"])
        inputs["chord"] = np.ones(npts)

        options = {}
        options["WISDEM"] = {}
        options["WISDEM"]["RotorSE"] = {}
        options["WISDEM"]["RotorSE"]["n_span"] = npts

        myobj = rs.ComputeStrains(modeling_options=options)
        myobj.n_span = npts
        myobj.compute(inputs, outputs)

        # Truth values
        strainU_spar = [
            -9.60168580e-04,
            -1.36569964e-03,
            -1.24469019e-03,
            -1.28357551e-03,
            -1.66756907e-03,
            -1.93501003e-03,
            -1.96953848e-03,
            -1.93469820e-03,
            -1.91977182e-03,
            -1.87978271e-03,
            -1.82931324e-03,
            -1.79372052e-03,
            -1.79979393e-03,
            -1.81043159e-03,
            -1.80173183e-03,
            -1.77805206e-03,
            -1.74193967e-03,
            -1.69332271e-03,
            -1.63809273e-03,
            -1.57934205e-03,
            -1.51158159e-03,
            -1.38263396e-03,
            -1.23607178e-03,
            -1.07654944e-03,
            -9.03175151e-04,
            -7.15939331e-04,
            -5.20175274e-04,
            -3.25702417e-04,
            -1.74039663e-04,
            1.74416274e-08,
        ]
        strainL_spar = [
            9.15570014e-04,
            1.29000729e-03,
            1.16792215e-03,
            1.12951553e-03,
            1.39061424e-03,
            1.59834244e-03,
            1.63691918e-03,
            1.61549834e-03,
            1.60998340e-03,
            1.58649770e-03,
            1.55285394e-03,
            1.53887355e-03,
            1.57102695e-03,
            1.60654520e-03,
            1.61866703e-03,
            1.60814193e-03,
            1.57992027e-03,
            1.53608654e-03,
            1.48582402e-03,
            1.43671112e-03,
            1.37668380e-03,
            1.25754211e-03,
            1.12136865e-03,
            9.72322322e-04,
            8.10394743e-04,
            6.36106067e-04,
            4.55315076e-04,
            2.78529226e-04,
            1.43294401e-04,
            -1.50254249e-08,
        ]
        strainU_te = [-1.13026497e-04, -2.92410541e-04,  6.98603371e-05,  7.83552246e-04,
        1.03320930e-03,  1.11029244e-03,  1.07605717e-03,  1.00197550e-03,
        9.79127686e-04,  9.35549026e-04,  8.73496045e-04,  8.04623727e-04,
        7.46684889e-04,  7.13059487e-04,  6.92932872e-04,  6.66579608e-04,
        6.39927843e-04,  6.11292545e-04,  5.76948672e-04,  5.47664578e-04,
        5.09787645e-04,  4.35963414e-04,  3.45126223e-04,  2.70740910e-04,
        2.09983984e-04,  1.56888815e-04,  1.08873980e-04,  6.50476231e-05,
        3.44554780e-05, -3.57317878e-09]
        strainL_te = [-1.13026497e-04,  3.26449732e-04,  5.89457792e-04,  1.10079177e-03,
        1.24723249e-03,  1.26863500e-03,  1.21717638e-03,  1.13461525e-03,
        1.11141359e-03,  1.06753695e-03,  1.00345800e-03,  9.32406960e-04,
        8.77049612e-04,  8.49694704e-04,  8.40210719e-04,  8.34931478e-04,
        8.33043510e-04,  8.26570472e-04,  8.07511816e-04,  7.88325999e-04,
        7.48216769e-04,  6.60545168e-04,  5.48461897e-04,  4.40175017e-04,
        3.38218694e-04,  2.43921743e-04,  1.59467146e-04,  8.86770957e-05,
        4.62181259e-05, -3.57317878e-09]

        npt.assert_almost_equal(outputs["strainU_spar"], strainU_spar, decimal=3)
        npt.assert_almost_equal(outputs["strainL_spar"], strainL_spar, decimal=3)
        npt.assert_almost_equal(outputs["strainU_te"], strainU_te, decimal=3)
        npt.assert_almost_equal(outputs["strainL_te"], strainL_te, decimal=3)

        x_spar = inputs["xu_spar"][0]
        y_spar = inputs["yu_spar"][0]
        A = inputs["A"][0]
        E = inputs["EA"][0] / A
        npt.assert_almost_equal(outputs["axial_root_sparU_load2stress"][:2], 0.0)
        npt.assert_almost_equal(outputs["axial_root_sparU_load2stress"][5], 0.0)
        npt.assert_almost_equal(outputs["axial_root_sparU_load2stress"][2], -1.0 / A, decimal=3)
        npt.assert_almost_equal(outputs["axial_root_sparU_load2stress"][3], -E * y_spar / inputs["EI11"][0], decimal=2)
        npt.assert_almost_equal(outputs["axial_root_sparU_load2stress"][4], E * x_spar / inputs["EI22"][0], decimal=3)
        x_spar = inputs["xl_spar"][0]
        y_spar = inputs["yl_spar"][0]
        npt.assert_almost_equal(outputs["axial_root_sparL_load2stress"][:2], 0.0)
        npt.assert_almost_equal(outputs["axial_root_sparL_load2stress"][5], 0.0)
        npt.assert_almost_equal(outputs["axial_root_sparL_load2stress"][2], -1.0 / A, decimal=3)
        npt.assert_almost_equal(outputs["axial_root_sparL_load2stress"][3], -E * y_spar / inputs["EI11"][0], decimal=2)
        npt.assert_almost_equal(outputs["axial_root_sparL_load2stress"][4], E * x_spar / inputs["EI22"][0], decimal=3)

        k = np.argmax(inputs["chord"])
        x_te = inputs["xu_te"][k]
        y_te = inputs["yu_te"][k]
        A = inputs["A"][k]
        E = inputs["EA"][k] / A
        npt.assert_almost_equal(outputs["axial_maxc_teU_load2stress"][:2], 0.0)
        npt.assert_almost_equal(outputs["axial_maxc_teU_load2stress"][5], 0.0)
        npt.assert_almost_equal(outputs["axial_maxc_teU_load2stress"][2], -1.0 / A, decimal=3)
        npt.assert_almost_equal(outputs["axial_maxc_teU_load2stress"][3], -E * y_te / inputs["EI11"][k], decimal=2)
        npt.assert_almost_equal(outputs["axial_maxc_teU_load2stress"][4], E * x_te / inputs["EI22"][k], decimal=2)
        x_te = inputs["xl_te"][k]
        y_te = inputs["yl_te"][k]
        npt.assert_almost_equal(outputs["axial_maxc_teL_load2stress"][:2], 0.0)
        npt.assert_almost_equal(outputs["axial_maxc_teL_load2stress"][5], 0.0)
        npt.assert_almost_equal(outputs["axial_maxc_teL_load2stress"][2], -1.0 / A, decimal=3)
        npt.assert_almost_equal(outputs["axial_maxc_teL_load2stress"][3], -E * y_te / inputs["EI11"][k], decimal=2)
        npt.assert_almost_equal(outputs["axial_maxc_teL_load2stress"][4], E * x_te / inputs["EI22"][k], decimal=2)

    def testConstraints(self):
        inputs = {}
        outputs = {}
        discrete_inputs = {}
        discrete_outputs = {}

        npts = 101
        myzero = np.zeros(npts)
        myone = np.ones(npts)
        options = {}
        options["WISDEM"] = {}
        options["WISDEM"]["RotorSE"] = {}
        options["WISDEM"]["RotorSE"]["n_span"] = npts
        options["WISDEM"]["RotorSE"]["n_freq"] = 6
        options["WISDEM"]["RotorSE"]["gamma_freq"] = 1.1

        myopt = {}
        myopt["design_variables"] = {}
        myopt["design_variables"]["blade"] = {}
        myopt["design_variables"]["blade"]["structure"] = {}
        myopt["design_variables"]["blade"]["spar_cap_ss"] = {}
        myopt["design_variables"]["blade"]["spar_cap_ps"] = {}
        myopt["design_variables"]["blade"]["spar_cap_ss"]["n_opt"] = 3
        myopt["design_variables"]["blade"]["spar_cap_ps"]["n_opt"] = 3
        myopt["design_variables"]["blade"]["te_ss"] = {}
        myopt["design_variables"]["blade"]["te_ps"] = {}
        myopt["design_variables"]["blade"]["te_ss"]["n_opt"] = 3
        myopt["design_variables"]["blade"]["te_ps"]["n_opt"] = 3

        myobj = rs.DesignConstraints(modeling_options=options, opt_options=myopt)

        # Straight blade: Z is 'r'
        inputs["strainU_spar"] = np.linspace(0.4, 0.6, npts)
        inputs["strainL_spar"] = 0.6 * myone
        inputs["strainU_te"] = np.linspace(0.4, 0.6, npts)
        inputs["strainL_te"] = 0.6 * myone
        # inputs["min_strainU_spar"] = inputs["min_strainL_spar"] = 0.0
        inputs["max_strainU_spar"] = inputs["max_strainL_spar"] = 0.5
        inputs["max_strainU_te"] = inputs["max_strainL_te"] = 0.5
        inputs["s"] = np.linspace(0, 1, npts)
        inputs["s_opt_spar_cap_ss"] = inputs["s_opt_spar_cap_ps"] = np.array([0.0, 0.5, 1.0])
        inputs["s_opt_te_ss"] = inputs["s_opt_te_ps"] = np.array([0.0, 0.5, 1.0])
        inputs["rated_Omega"] = 10.0
        inputs["flap_mode_freqs"] = 0.6 * np.ones(3)
        inputs["edge_mode_freqs"] = 0.4 * np.ones(3)
        inputs["tors_mode_freqs"] = 5. * np.ones(3)
        discrete_inputs["blade_number"] = 3

        myobj.compute(inputs, outputs, discrete_inputs, discrete_outputs)
        npt.assert_equal(outputs["constr_max_strainU_spar"], np.array([0.8, 1.0, 1.2]))
        npt.assert_equal(outputs["constr_max_strainL_spar"], 1.2 * np.ones(3))
        npt.assert_equal(outputs["constr_max_strainU_te"], np.array([0.8, 1.0, 1.2]))
        npt.assert_equal(outputs["constr_max_strainL_te"], 1.2 * np.ones(3))
        npt.assert_almost_equal(outputs["constr_flap_f_margin"], 0.5 - 0.9 * 0.6)
        npt.assert_almost_equal(outputs["constr_edge_f_margin"], 1.1 * 0.4 - 0.5)


    def test_partials(self):
        rng = np.random.default_rng(1)
        n = 8
        rotorse = {"n_span": n, "n_freq": 6, "gamma_freq": 1.1, "n_layers": 3, "root_fastener_s_f": 2.5}
        rotorse["spars_tereinf"] = [0, 1, 2, 0]
        options = {"WISDEM": {"RotorSE": rotorse}}
        blade = {"n_opt_struct": [4, 5, 6], "aero_shape": {"twist": {"n_opt": 5}, "chord": {"n_opt": 6}}}
        opt = {"design_variables": {"blade": blade}, "constraints": {"blade": {"chord": {"max": 5.0}}}}
        r = np.linspace(2.0, 60.0, n) + rng.uniform(-1, 1, n)
        s = (r - r[0]) / (r[-1] - r[0])
        some = lambda low, high, shape=n: rng.uniform(low, high, shape)

        inputs = dict(r=r, precurve=-3 * s**2, presweep=s**2, precone=3.0, blade_cg_hubcs=20.0)
        for upwind in (True, False):
            assert_partials(rs.BladeCurvature(modeling_options=options), {**inputs, "upwind": upwind})
            assert_partials(RotorAngles(), {"cone": 4.0, "uptilt": 6.0, "upwind": upwind})

        inputs = {k: some(-1e3, 5e3) for k in ("aeroloads_Px", "aeroloads_Py", "aeroloads_Pz")}
        inputs.update(aeroloads_Omega=9.0, aeroloads_pitch=4.0, aeroloads_azimuth=50.0, tilt=5.0, dynamicFactor=1.2)
        inputs.update({"theta": some(0, 15), "3d_curv": some(-3, 3), "z_az": r, "rhoA": some(50, 500)})
        assert_partials(rs.TotalBladeLoads(modeling_options=options), inputs)

        inputs = {k: some(-0.5, 0.5) for k in ("xu_spar", "xl_spar", "yu_spar", "yl_spar", "xu_te", "xl_te", "yu_te", "yl_te")}
        inputs.update(chord=some(1, 5), EA=some(1e9, 1e10), A=some(0.1, 1), EI11=some(1e8, 1e9), EI22=some(1e9, 1e10))
        inputs.update(alpha=some(-20, 20), M1=some(-1e7, 1e7), M2=some(-1e7, 1e7), F3=some(0, 1e6))
        for pbeam in (False, True):
            assert_partials(rs.ComputeStrains(modeling_options=options, pbeam=pbeam), inputs)

        inputs = {"dx_tip": 5.0, "dy_tip": -1.0, "dz_tip": 0.3, "pitch_load": 3.0, "tilt": 6.0, "3d_curv_tip": 4.0, "dynamicFactor": 1.1}
        assert_partials(rs.TipDeflection(), inputs)

        inputs = {k: some(-5e-3, 5e-3) for k in ("strainU_spar", "strainL_spar", "strainU_te", "strainL_te")}
        inputs.update({"max_" + k: 3.5e-3 for k in list(inputs)})
        inputs.update(s=s, s_opt_spar_cap_ss=np.linspace(0, 1, 4), s_opt_spar_cap_ps=np.linspace(0, 1, 5))
        inputs.update(s_opt_te_ss=np.linspace(0, 1, 6), s_opt_te_ps=np.linspace(0, 1, 4), rated_Omega=10.0)
        inputs.update(flap_mode_freqs=np.array([0.4, 0.7, 1.5]), edge_mode_freqs=np.array([0.6, 1.0, 0.45]))
        assert_partials(rs.DesignConstraints(modeling_options=options, opt_options=opt), inputs)

        inputs = dict(rootD=4.0, root_M=np.array([1e7, 5e6, 1e5]), s_f=2.5, d_f=0.035, sigma_max=235e6)
        inputs.update(layer_thickness=some(0.01, 0.03, (3, n)), layer_start_nd=np.zeros((3, n)), layer_end_nd=np.ones((3, n)))
        inputs["layer_start_nd"][1] = 0.2
        assert_partials(rs.BladeRootSizing(rotorse_options=rotorse), inputs)

        inputs = dict(s=s, s_opt_twist=np.linspace(0, 1, 5), twist_opt=np.array([0.3, 0.2, 0.05, -0.02, 0.01]))
        inputs.update(s_opt_chord=np.linspace(0, 1, 6), chord_opt=np.array([3.0, 4.0, 4.6, 3.5, 2.0, 0.5]))
        inputs.update(chord_original=some(1, 5), section_offset_y=some(0.3, 2))
        assert_partials(pr.ParametrizeBladeAero(rotorse_options=rotorse, opt_options=opt), inputs)

        inputs = {"s": s}
        for i, m in enumerate(blade["n_opt_struct"]):
            inputs.update({"s_opt_layer_%d" % i: np.linspace(0, 1, m), "layer_%d_opt" % i: some(0.01, 0.05, m)})
        assert_partials(pr.ParametrizeBladeStruct(rotorse_options=rotorse, opt_options=opt), inputs)

        inputs = dict(rho=1.2, mu=1.8e-5, chord=some(1, 5), r_blade=r, maxOmega=1.2, V_out=25.0)
        assert_partials(pr.ComputeReynolds(n_span=n), inputs)

    def test_strains_where_principal_axes_turn(self):
        """Where the flapwise and the edgewise stiffness cross, the principal axes turn by 90 degrees.  The strains have to follow
        the exact solution of a cantilever with loads in two directions, also for few elements."""
        n = 11
        r = np.linspace(2.0, 62.0, n)
        x = (r - 2.0) / 60.0
        theta = np.deg2rad(20.0 * (1.0 - x) ** 2)
        c, s = np.cos(theta), np.sin(theta)
        flap, edge, both = 1e10 * (1.6 - 1.3 * x) * np.exp(-x), 1e10 * (1.1 - 0.4 * x) * np.exp(-x), 3e8 * np.exp(-x)
        self.assertTrue(flap[0] > edge[0] and flap[-1] < edge[-1])
        loads = 100.0 * (1.0 + x), 60.0 * (2.0 - x)  # in the blade c.s., too small to matter for the stiffness
        every = lambda v: np.full(n, v)

        options = {"WISDEM": {"RotorSE": {"n_span": n, "n_freq": 10}}}
        frame = rs.RunFrame3DD(modeling_options=options)
        frame.n_span, frame.n_freq = n, 10
        inputs = dict(r=r, x_az=0 * r, y_az=0 * r, z_az=r, theta=np.rad2deg(theta), A=every(0.5), EA=every(1e10), GJ=every(1e9))
        inputs.update(EIxx=edge, EIyy=flap, EIxy=both, rhoA=every(500.0), rhoJ=every(500.0))
        inputs.update(Px_af=loads[0] * c - loads[1] * s, Py_af=loads[1] * c + loads[0] * s, Pz_af=every(0.0))
        outputs = {}
        frame.compute(inputs, outputs)

        # Moments of the loads, which are linear along the blade, about all stations
        fine = np.linspace(r[0], r[-1], 6001)
        moment = [[np.trapezoid(np.interp(fine, r, p) * np.maximum(fine - z, 0.0), fine) for z in r] for p in loads]
        Mx, My = moment[0] * c - moment[1] * s, moment[1] * c + moment[0] * s
        det = flap * edge - both**2
        kx, ky = (edge * Mx - both * My) / det, (flap * My - both * Mx) / det

        strains = rs.ComputeStrains(modeling_options=options)
        for x_spar, y_spar in ((1.0, 0.0), (0.0, 1.0), (0.6, -0.4)):
            inputs = {k: outputs[k] for k in ("EI11", "EI22", "alpha", "M1", "M2")}
            inputs.update(chord=every(3.0), EA=every(1e10), A=every(0.5), F3=every(0.0))
            for k in ("u_spar", "l_spar", "u_te", "l_te"):
                inputs["x" + k], inputs["y" + k] = every(x_spar), every(y_spar)
            result = {}
            strains.compute(inputs, result)
            expected = -kx * x_spar - ky * y_spar
            npt.assert_allclose(result["strainU_spar"], expected, atol=2e-4 * np.abs(expected).max())

    def test_partials_frame(self):
        nrel5mw = np.load(ARCHIVE1)
        n = len(nrel5mw["r"])
        options = {"WISDEM": {"RotorSE": {"n_span": n, "n_freq": 10}}}
        for pbeam in (False, True):
            comp = rs.RunFrame3DD(modeling_options=options, pbeam=pbeam)
            inputs = {k: nrel5mw[k] for k in nrel5mw.files if k not in ("x_ec", "y_ec")}
            # EA changes the shear force by 2e-7 of its value only, which has rounding errors of 1e-12: hence the larger floor
            assert_partials(comp, inputs, tol=2e-6, floor=1e-5)


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(TestRS),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
