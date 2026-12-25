#!/usr/bin/env python
# encoding: utf-8
"""
untitled.py

Created by Andrew Ning on 2013-11-04.
Copyright (c) NREL. All rights reserved.
"""

import unittest
from io import StringIO

import numpy as np
import numpy.testing as npt

from wisdem.pyframe3dd import Frame, Options, NodeData, ElementData, ReactionData, StaticLoadCase
import wisdem.pyframe3dd.pyframe3dd as pyframe3dd


class FrameTestEXA(unittest.TestCase):
    def testFixedFree_FreeFree(self):
        # nodes
        nn = 11
        node = np.arange(1, nn + 1, dtype=np.int_)
        x = y = r = np.zeros(nn)
        z = np.linspace(0, 100, nn)
        nodes = NodeData(node, x, y, z, r)

        # reactions
        rnode = np.array([1], dtype=np.int_)
        Kx = Ky = Kz = Ktx = Kty = Ktz = np.ones(1)
        rigid = 1
        reactions = ReactionData(rnode, Kx, Ky, Kz, Ktx, Kty, Ktz, rigid)

        # reactions
        rnode = np.array([], dtype=np.int_)
        Kx = Ky = Kz = Ktx = Kty = Ktz = rnode  # np.zeros(1)
        reactions0 = ReactionData(rnode, Kx, Ky, Kz, Ktx, Kty, Ktz, rigid)

        # elements
        ne = nn - 1
        EL = np.arange(1, ne + 1, dtype=np.int_)
        N1 = np.arange(1, nn, dtype=np.int_)
        N2 = np.arange(2, nn + 1, dtype=np.int_)
        Ax = Jx = Iy = Iz = 10 * np.ones(ne)
        Asy = Asz = 8 * np.ones(ne)
        E = 2e6 * np.ones(ne)
        G = 1e6 * np.ones(ne)
        roll = np.zeros(ne)
        rho = 1e-5 * np.ones(ne)
        elements = ElementData(EL, N1, N2, Ax, Asy, Asz, Jx, Iy, Iz, E, G, roll, rho)

        # parameters
        shear = False  # 1: include shear deformation
        geom = False  # 1: include geometric stiffness
        dx = -1.0  # x-axis increment for internal forces
        options = Options(shear, geom, dx)

        #### Fixed-free
        frame = Frame(nodes, reactions, elements, options)

        # dynamics
        nM = 15  # number of desired dynamic modes of vibration
        Mmethod = 1  # 1: subspace Jacobi     2: Stodola (causes some segfaults on CI runners?)
        lump = 0  # 0: consistent mass ... 1: lumped mass matrix
        tol = 1e-7  # mode shape tolerance
        shift = 0.0  # shift value ... for unrestrained structures
        frame.enableDynamics(nM, Mmethod, lump, tol, shift)

        # load cases 1
        gx = 0.0
        gy = 0.0
        gz = -980.6

        load = StaticLoadCase(gx, gy, gz)

        frame.addLoadCase(load)

        displacements, forces, rxns, internalForces, mass, modal = frame.run()

        L = z.max() - z.min()
        beta = np.array([1.875194, 4.69361268, 7.85429819])
        anal = beta**2 / L**2 * np.sqrt(E[0] * Iy[0] / (rho[0] * Ax[0])) / np.pi / 2

        self.assertAlmostEqual(modal.freq[0], anal[0], 1)
        self.assertAlmostEqual(modal.freq[1], anal[0], 1)
        self.assertAlmostEqual(modal.freq[2], anal[1], 0)
        self.assertAlmostEqual(modal.freq[3], anal[1], 0)
        self.assertAlmostEqual(modal.freq[4], anal[2], -1)
        self.assertAlmostEqual(modal.freq[5], anal[2], -1)

        #### Free-free
        shift = 1e4  # shift value ... for unrestrained structures
        frame0 = Frame(nodes, reactions0, elements, options)
        frame0.enableDynamics(nM, Mmethod, lump, tol, shift)
        frame0.addLoadCase(load)
        displacements, forces, rxns, internalForces, mass, modal = frame0.run(nanokay=True)

        beta = np.array([4.72969344, 7.85302489, 10.99545361])
        anal = beta**2 / L**2 * np.sqrt(E[0] * Iy[0] / (rho[0] * Ax[0])) / np.pi / 2
        freq = modal.freq
        freq = freq[freq > 1e-1]
        self.assertAlmostEqual(freq[0], anal[0], -1)
        self.assertAlmostEqual(freq[1], anal[0], -1)
        self.assertAlmostEqual(freq[2], anal[1], -1)
        self.assertAlmostEqual(freq[3], anal[1], -1)
        self.assertAlmostEqual(freq[4], anal[2], -2)
        self.assertAlmostEqual(freq[5], anal[2], -2)

    def test_mpfs(self):
        node_raw = StringIO(
            """
            1	0.0	0.0	15.0	0.0
            2	0.0	0.0	24.485630720316095	0.0
            3	0.0	0.0	33.97126144063219	0.0
            4	0.0	0.0	43.456892160948286	0.0
            5	0.0	0.0	52.942522881264374	0.0
            6	0.0	0.0	62.42815360158047	0.0
            7	0.0	0.0	71.91378432189657	0.0
            8	0.0	0.0	81.39941504221267	0.0
            9	0.0	0.0	90.88504576252875	0.0
            10	0.0	0.0	100.37067648284484	0.0
            11	0.0	0.0	109.85630720316094	0.0
            12	0.0	0.0	113.30927648284484	0.0
            13	0.0	0.0	116.76224576252875	0.0
            14	0.0	0.0	120.21521504221265	0.0
            15	0.0	0.0	123.66818432189656	0.0
            16	0.0	0.0	127.12115360158046	0.0
            17	0.0	0.0	130.57412288126437	0.0
            18	0.0	0.0	134.02709216094826	0.0
            19	0.0	0.0	137.4800614406322	0.0
            20	0.0	0.0	140.93303072031608	0.0
            21	0.0	0.0	144.386	0.0
            """
        )
        node_data = np.loadtxt(node_raw)

        element_raw = StringIO(
            """
            1	1	2	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            2	2	3	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            3	3	4	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            4	4	5	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            5	5	6	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            6	6	7	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            7	7	8	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            8	8	9	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            9	9	10	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            10	10	11	1.8877546659578743	1.073959738935436	1.073959738935436	46.66380368737871	23.331901843689355	23.331901843689355	200000000000.0	79300000000.0	0.0	7800.0
            11	11	12	0.8434632263529995	0.4791921604013138	0.4791921604013138	20.249187881226895	10.124593940613448	10.124593940613448	200000000000.0	79300000000.0	0.0	7800.0
            12	12	13	0.8133376783690309	0.4620970046088699	0.4620970046088699	18.156078445765353	9.078039222882676	9.078039222882676	200000000000.0	79300000000.0	0.0	7800.0
            13	13	14	0.7832121303850624	0.4450018640800275	0.4450018640800275	16.212419808704094	8.106209904352047	8.106209904352047	200000000000.0	79300000000.0	0.0	7800.0
            14	14	15	0.7530865824010938	0.4279067406303197	0.4279067406303197	14.412676400601093	7.2063382003005465	7.2063382003005465	200000000000.0	79300000000.0	0.0	7800.0
            15	15	16	0.7229610344171373	0.41081163637509993	0.41081163637509993	12.751312652014308	6.375656326007154	6.375656326007154	200000000000.0	79300000000.0	0.0	7800.0
            16	16	17	0.6928354864331688	0.3937165537940666	0.3937165537940666	11.222792993501606	5.611396496750803	5.611396496750803	200000000000.0	79300000000.0	0.0	7800.0
            17	17	18	0.6627099384492063	0.37662149581328724	0.37662149581328724	9.821581855621094	4.910790927810547	4.910790927810547	200000000000.0	79300000000.0	0.0	7800.0
            18	18	19	0.6325843904652436	0.3595264659103174	0.3595264659103174	8.542143668930589	4.271071834465294	4.271071834465294	200000000000.0	79300000000.0	0.0	7800.0
            19	19	20	0.6024588424812811	0.3424314682505728	0.3424314682505728	7.378942863988056	3.689471431994028	3.689471431994028	200000000000.0	79300000000.0	0.0	7800.0
            20	20	21	0.5723332944973126	0.3253365078662345	0.3253365078662345	6.326443871351455	3.1632219356757276	3.1632219356757276	200000000000.0	79300000000.0	0.0	7800.0
            """
        )
        element_data = np.loadtxt(element_raw)

        mass_raw = StringIO(
            """
            1	1556180638.0051677	1826303224093.325	1826303072282.6616	3209340708097.124
            20	957941.2855308752	384186621.1071053	259960402.33780164	241361567.37433502
            """
        )
        mass_data = np.loadtxt(mass_raw)

        # nodes
        nn = node_data.shape[0]
        node = np.arange(1, nn + 1, dtype=np.int_)
        x = y = r = np.zeros(nn)
        z = node_data[:, 3]
        nodes = NodeData(node, x, y, z, r)

        # reactions
        rnode = np.array([], dtype=np.int_)
        Kx = Ky = Kz = Ktx = Kty = Ktz = rnode
        rigid = 1
        reactions = ReactionData(rnode, Kx, Ky, Kz, Ktx, Kty, Ktz, rigid)

        # elements
        ne = element_data.shape[0]
        EL = np.arange(1, ne + 1, dtype=np.int_)
        N1 = np.arange(1, nn, dtype=np.int_)
        N2 = np.arange(2, nn + 1, dtype=np.int_)
        Ax = element_data[:, 3]
        Asy = element_data[:, 4]
        Asz = element_data[:, 5]
        Jx = element_data[:, 6]
        Iy = element_data[:, 7]
        Iz = element_data[:, 8]
        E = element_data[:, 9]
        G = element_data[:, 10]
        roll = element_data[:, 11]
        rho = element_data[:, 12]
        elements = ElementData(EL, N1, N2, Ax, Asy, Asz, Jx, Iy, Iz, E, G, roll, rho)

        # parameters
        shear = False  # 1: include shear deformation
        geom = False  # 1: include geometric stiffness
        dx = -1.0  # x-axis increment for internal forces
        options = Options(shear, geom, dx)

        #### Fixed-free
        frame = Frame(nodes, reactions, elements, options)

        # Extra mass
        nm = np.array(mass_data[:, 0], dtype=np.int_)
        EMs = mass_data[:, 1]
        EMxx = mass_data[:, 2]
        EMyy = mass_data[:, 3]
        EMzz = mass_data[:, 4]
        EMxy = EMxz = EMyz = np.array([0.0])
        rhox = rhoy = rhoz = np.array([0.0])
        addGravityLoad = False
        frame.changeExtraNodeMass(nm, EMs, EMxx, EMyy, EMzz, EMxy, EMxz, EMyz, rhox, rhoy, rhoz, addGravityLoad)

        # dynamics
        nM = 18  # number of desired dynamic modes of vibration
        Mmethod = 2  # 1: subspace Jacobi     2: Stodola
        lump = 0  # 0: consistent mass ... 1: lumped mass matrix
        tol = 1e-9  # mode shape tolerance
        shift = 10  # shift value ... for unrestrained structures
        frame.enableDynamics(nM, Mmethod, lump, tol, shift)

        # load cases 1
        gx = 0.0
        gy = 0.0
        gz = -9.80633

        load = StaticLoadCase(gx, gy, gz)

        frame.addLoadCase(load)

        _, _, _, _, _, modal = frame.run()

        # Six rigid-body modes.  The others have no total momentum, so that their mode participation factors are zero, and
        # their directions have to be found from the kinetic energy.
        npt.assert_array_less(modal.freq[:6], 0.05)
        mpfs = np.abs(np.c_[modal.xmpf, modal.ympf, modal.zmpf])
        npt.assert_array_less(mpfs[6:], 1e-6 * mpfs[:6].max())
        npt.assert_allclose(modal.energy.sum(axis=1), 1.0, rtol=1e-6)
        share = np.c_[modal.energy[:, [0, 4]].sum(axis=1), modal.energy[:, [1, 3]].sum(axis=1), modal.energy[:, 2], modal.energy[:, 5]]
        npt.assert_array_less(0.99, share[6:].max(axis=1))


class TestFoundation(unittest.TestCase):
    """Beam on springs along its length."""

    def deflection(self, n, k, L=40.0, EI=4e7, W=1e4):
        """Displacements of the end with a force W in the x-direction."""
        x, el, one = np.linspace(0.0, L, n + 1), np.arange(1, n + 1), np.ones(n)
        nodes = pyframe3dd.NodeData(np.arange(1, n + 2), 0 * x, 0 * x, x, 0 * x)
        support = pyframe3dd.ReactionData(np.array([1]), *np.array([0, 0, 1e30, 0, 0, 1e30])[:, np.newaxis], 1e30)
        elements = pyframe3dd.ElementData(el, el, el + 1, one, one, one, one, EI * one, EI * one, one, one, 0 * one, one)
        frame = pyframe3dd.Frame(nodes, support, elements, pyframe3dd.Options(False, False, -1.0))
        frame.changeFoundation(el, *k)
        load = pyframe3dd.StaticLoadCase(0.0, 0.0, 0.0)
        zero = np.zeros(1)
        load.changePointLoads(np.array([n + 1]), np.array([W]), zero, zero, zero, zero, zero)
        frame.addLoadCase(load)
        d = frame.run()[0]
        return d.dx[0, -1], d.dyrot[0, -1]

    def testUniform(self):
        """Long beam: Hetenyi, Beams on Elastic Foundation."""
        k, EI, W, n = 2e6, 4e7, 1e4, 60
        b = (k / (4 * EI)) ** 0.25
        for springs in (np.full(n, k), np.full((n, 2), k)):
            u, slope = self.deflection(n, (springs, springs, 0 * springs))
            npt.assert_allclose([u, slope], [2 * W * b / k, 2 * W * b**2 / k], rtol=2e-3)

    def testLinear(self):
        """Few elements with linear stiffness against many with constant stiffness."""
        ends = lambda n: np.linspace(4e6, 0.0, n + 1)
        fine = ends(600)
        fine = 0.5 * (fine[:-1] + fine[1:])
        coarse = np.c_[ends(10)[:-1], ends(10)[1:]]
        npt.assert_allclose(self.deflection(10, (coarse, coarse, 0 * coarse)), self.deflection(600, (fine, fine, 0 * fine)), rtol=5e-3)


class TestModeShapes(unittest.TestCase):
    """Uniform vertical beam of unit length and stiffness, slightly stiffer in the x-direction."""

    def frame(self, n, reactions=None, masses=None):
        z, el = np.linspace(0.0, 1.0, n), np.arange(1, n)
        one = np.ones(n - 1)
        nodes = pyframe3dd.NodeData(np.arange(1, n + 1), 0 * z, 0 * z, z, 0 * z)
        rigid = 1e30
        k = np.full(6, rigid) if reactions is None else reactions
        support = pyframe3dd.ReactionData(np.array([1]), *k[:, np.newaxis], rigid)
        # the x-direction bends about the local y-axis of vertical elements
        elements = pyframe3dd.ElementData(el, el, el + 1, 1e4 * one, one, one, 0.01 * one, 1.2 * one, one, one, one, 0 * one, 1e-4 * one)
        frame = pyframe3dd.Frame(nodes, support, elements, pyframe3dd.Options(False, False, -1.0))
        frame.addLoadCase(pyframe3dd.StaticLoadCase(0.0, 0.0, 0.0))
        frame.enableDynamics(12, 1, 0, 1e-9, 0.0)
        if masses is not None:
            zero = np.zeros(1)
            frame.changeExtraNodeMass(np.array([1]), masses[:1], *masses[1:, np.newaxis], *[zero] * 3, False)
        return frame.run()[-1]

    @staticmethod
    def exact(mode, s):
        """Cantilever with a displacement of 1 at the tip."""
        b = [1.8751040687, 4.6940911330][mode]
        c = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
        shape = lambda s: np.cosh(b * s) - np.cos(b * s) - c * (np.sinh(b * s) - np.sin(b * s))
        return shape(s) / shape(1.0), b**2 / (2 * np.pi)

    def testCantilever(self):
        s = np.linspace(0, 1, 21)
        x, y, torsion = pyframe3dd.mode_shapes(self.frame(31), 2)
        for shapes, EI in ((x, 1.2), (y, 1.0)):
            for i in range(2):
                y_exact, f = self.exact(i, s)
                npt.assert_allclose(shapes.freq[i], f * np.sqrt(EI), rtol=3e-3)  # the rotary inertia is not in the exact value
                npt.assert_allclose(s[:, np.newaxis] ** np.arange(2, 7) @ shapes.coeffs[i], y_exact, atol=5e-3)
                npt.assert_allclose(shapes.coeffs[i].sum(), 1.0)
        self.assertGreater(torsion.freq[0], 0.0)

    def testMovingBase(self):
        """The motion of a soft base is taken out of the shape: the base has no displacement and no slope."""
        k = np.array([50.0, 50.0, 1e30, 20.0, 20.0, 1e30])
        modal = self.frame(31, k)
        x, _, _ = pyframe3dd.mode_shapes(modal, 2)
        s = np.linspace(0, 1, 31)
        for i, m in enumerate(x.mode):
            bend = modal.xdsp[m] - modal.xdsp[m, 0] - modal.yrot[m, 0] * s
            npt.assert_allclose(s[:, np.newaxis] ** np.arange(2, 7) @ x.coeffs[i], bend / bend[-1], atol=5e-3 * np.max(np.abs(bend / bend[-1])))
        # part of the beam
        part, _, _ = pyframe3dd.mode_shapes(modal, 1, nodes=np.arange(10, 31))
        bend = modal.xdsp[x.mode[0], 10:] - modal.xdsp[x.mode[0], 10] - modal.yrot[x.mode[0], 10] * (s[10:] - s[10])
        s = np.linspace(0, 1, 21)
        npt.assert_allclose(s[:, np.newaxis] ** np.arange(2, 7) @ part.coeffs[0], bend / bend[-1], atol=5e-3)

    def testFloating(self):
        """Rigid-body modes are left out."""
        k = 1e-3 * np.ones(6)
        modal = self.frame(31, k, masses=np.array([100.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0]))
        self.assertEqual(np.count_nonzero(modal.result.is_rigid), 6)
        x, y, _ = pyframe3dd.mode_shapes(modal, 2, supports=False)
        npt.assert_array_less(5, np.r_[x.mode, y.mode])
        npt.assert_allclose(x.coeffs.sum(axis=1), 1.0)
        npt.assert_allclose(y.freq[0], self.exact(0, 1.0)[1], rtol=0.05)  # the heavy base hardly moves

    def testFew(self):
        x, y, torsion = pyframe3dd.mode_shapes(self.frame(31), 10)
        for q in (x, y, torsion):
            missing = q.mode < 0
            self.assertTrue(np.any(missing) and not np.all(missing))
            npt.assert_array_equal(q.freq[missing], 0.0)
            npt.assert_array_equal(q.coeffs[missing], 0.0)
        with self.assertLogs("wisdem/weis", level="WARNING"):  # not enough nodes for a polynomial
            x, _, _ = pyframe3dd.mode_shapes(self.frame(4), 1)
        self.assertGreater(x.freq[0], 0.0)
        npt.assert_array_equal(x.coeffs, 0.0)


if __name__ == "__main__":
    unittest.main()

