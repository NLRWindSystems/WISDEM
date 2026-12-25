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

from wisdem.pyframe3dd import Frame, Options, NodeData, ElementData, ReactionData, StaticLoadCase


class FrameTestEXA(unittest.TestCase):
    def setUp(self):
        # nodes
        node = np.arange(1, 13)
        x = np.array([0.0, 120.0, 240.0, 360.0, 480.0, 600.0, 720.0, 120.0, 240.0, 360.0, 480.0, 600.0])
        y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 120.0, 120.0, 120.0, 120.0, 120.0])
        z = np.zeros(12)
        r = np.zeros(12)
        nodes = NodeData(node, x, y, z, r)

        # reactions
        node = np.arange(1, 13)
        Kx = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
        Ky = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
        Kz = np.ones(12)
        Ktx = np.ones(12)
        Kty = np.ones(12)
        Ktz = np.zeros(12)
        rigid = 1
        reactions = ReactionData(node, Kx, Ky, Kz, Ktx, Kty, Ktz, rigid)

        # elements
        EL = np.arange(1, 22)
        N1 = np.array([1, 2, 3, 4, 5, 6, 1, 2, 2, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11])
        N2 = np.array([2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 9, 10, 11, 11, 11, 12, 12, 9, 10, 11, 12])
        Ax = 10.0 * np.ones(21)
        Asy = 1.0 * np.ones(21)
        Asz = 1.0 * np.ones(21)
        Jx = 1.0 * np.ones(21)
        Iy = 1.0 * np.ones(21)
        Iz = 0.01 * np.ones(21)
        E = 29000 * np.ones(21)
        G = 11500 * np.ones(21)
        roll = np.zeros(21)
        density = 7.33e-7 * np.ones(21)
        elements = ElementData(EL, N1, N2, Ax, Asy, Asz, Jx, Iy, Iz, E, G, roll, density)

        # parameters
        shear = False  # 1: include shear deformation
        geom = False  # 1: include geometric stiffness
        dx = 10.0  # x-axis increment for internal forces
        options = Options(shear, geom, dx)

        frame = Frame(nodes, reactions, elements, options)

        # load cases 1
        gx = 0.0
        gy = -386.4
        gz = 0.0

        load = StaticLoadCase(gx, gy, gz)

        nF = np.array([2, 3, 4, 5, 6])
        Fx = np.zeros(5)
        Fy = np.array([-10.0, -20.0, -20.0, -10.0, -20.0])
        Fz = np.zeros(5)
        Mxx = np.zeros(5)
        Myy = np.zeros(5)
        Mzz = np.zeros(5)

        load.changePointLoads(nF, Fx, Fy, Fz, Mxx, Myy, Mzz)

        nD = np.array([8])
        Dx = np.array([0.1])
        Dy = np.array([0.0])
        Dz = np.array([0.0])
        Dxx = np.array([0.0])
        Dyy = np.array([0.0])
        Dzz = np.array([0.0])

        load.changePrescribedDisplacements(nD, Dx, Dy, Dz, Dxx, Dyy, Dzz)

        frame.addLoadCase(load)

        # load cases
        gx = 0.0
        gy = -386.4
        gz = 0.0

        load = StaticLoadCase(gx, gy, gz)

        nF = np.array([3, 4, 5])
        Fx = np.array([20.0, 10.0, 20.0])
        Fy = np.zeros(3)
        Fz = np.zeros(3)
        Mxx = np.zeros(3)
        Myy = np.zeros(3)
        Mzz = np.zeros(3)

        load.changePointLoads(nF, Fx, Fy, Fz, Mxx, Myy, Mzz)

        EL = np.array([10, 13, 15])
        a = 6e-12 * np.ones(3)
        hy = 5.0 * np.ones(3)
        hz = 5.0 * np.ones(3)
        Typ = np.array([10.0, 15.0, 17.0])
        Tym = np.array([10.0, 15.0, 17.0])
        Tzp = np.array([10.0, 15.0, 17.0])
        Tzm = np.array([10.0, 15.0, 17.0])

        load.changeTemperatureLoads(EL, a, hy, hz, Typ, Tym, Tzp, Tzm)

        nD = np.array([1, 8])
        Dx = np.array([0.0, 0.1])
        Dy = np.array([-1.0, 0.0])
        Dz = np.array([0.0, 0.0])
        Dxx = np.array([0.0, 0.0])
        Dyy = np.array([0.0, 0.0])
        Dzz = np.array([0.0, 0.0])

        load.changePrescribedDisplacements(nD, Dx, Dy, Dz, Dxx, Dyy, Dzz)

        frame.addLoadCase(load)

        self.displacements, self.forces, self.reactions, self.internalForces, self.mass, self.modal = frame.run()

    def test_disp1(self):
        disp = self.displacements
        iCase = 0

        node = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.int_)
        dx = np.array(
            [
                0.0,
                0.010776,
                0.035528,
                0.060279,
                0.086295,
                0.112311,
                0.129754,
                0.100000,
                0.089226,
                0.059394,
                0.029563,
                0.012122,
            ]
        )
        dy = np.array(
            [
                0.0,
                -0.171344,
                -0.297816,
                -0.332643,
                -0.295487,
                -0.184135,
                0.0,
                -0.152896,
                -0.289325,
                -0.332855,
                -0.291133,
                -0.166951,
            ]
        )
        dz = np.zeros(12)
        dxrot = np.zeros(12)
        dyrot = np.zeros(12)
        dzrot = np.array(
            [
                -0.501728,
                -0.087383,
                0.015516,
                0.000017,
                -0.015556,
                0.087387,
                0.501896,
                0.136060,
                -0.011102,
                -0.000000,
                0.011062,
                -0.136029,
            ]
        )

        np.testing.assert_array_equal(disp.node[iCase, :], node)
        np.testing.assert_array_almost_equal(disp.dx[iCase, :], dx, decimal=6)
        np.testing.assert_array_almost_equal(disp.dy[iCase, :], dy, decimal=6)
        np.testing.assert_array_almost_equal(disp.dz[iCase, :], dz, decimal=6)
        np.testing.assert_array_almost_equal(disp.dxrot[iCase, :], dxrot, decimal=6)
        np.testing.assert_array_almost_equal(disp.dyrot[iCase, :], dyrot, decimal=6)
        np.testing.assert_array_almost_equal(disp.dzrot[iCase, :], dzrot, decimal=6)

    def test_disp2(self):
        disp = self.displacements
        iCase = 1

        node = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.int_)
        dx = np.array(
            [
                0.0,
                0.071965,
                0.134909,
                0.189577,
                0.220207,
                0.242560,
                0.254035,
                0.100000,
                0.048727,
                0.016113,
                -0.016502,
                -0.027973,
            ]
        )
        dy = np.array(
            [
                -1.000000,
                -1.067463,
                -1.018927,
                -0.850595,
                -0.615710,
                -0.325659,
                0.0,
                -1.076148,
                -1.018711,
                -0.850807,
                -0.615495,
                -0.314444,
            ]
        )
        dz = np.zeros(12)
        dxrot = np.zeros(12)
        dyrot = np.zeros(12)
        dzrot = np.array(
            [
                -0.501206,
                -0.086438,
                0.016991,
                0.001616,
                -0.013988,
                0.088765,
                0.503041,
                0.136834,
                -0.009551,
                0.001627,
                0.012588,
                -0.134603,
            ]
        )

        np.testing.assert_array_equal(disp.node[iCase, :], node)
        np.testing.assert_array_almost_equal(disp.dx[iCase, :], dx, decimal=6)
        np.testing.assert_array_almost_equal(disp.dy[iCase, :], dy, decimal=6)
        np.testing.assert_array_almost_equal(disp.dz[iCase, :], dz, decimal=6)
        np.testing.assert_array_almost_equal(disp.dxrot[iCase, :], dxrot, decimal=6)
        np.testing.assert_array_almost_equal(disp.dyrot[iCase, :], dyrot, decimal=6)
        np.testing.assert_array_almost_equal(disp.dzrot[iCase, :], dzrot, decimal=6)

    def test_force1(self):
        forces = self.forces
        iCase = 0

        output = StringIO(
            """
         1      1    -26.042      0.099      0.0        0.0        0.0       -1.853
         1      2     26.042      0.241      0.0        0.0        0.0       -6.648
         2      2    -59.816      0.162      0.0        0.0        0.0        2.644
         2      3     59.816      0.178      0.0        0.0        0.0       -3.656
         3      3    -59.815      0.172      0.0        0.0        0.0        3.553
         3      4     59.815      0.168      0.0        0.0        0.0       -3.319
         4      4    -62.872      0.168      0.0        0.0        0.0        3.319
         4      5     62.872      0.172      0.0        0.0        0.0       -3.554
         5      5    -62.872      0.178      0.0        0.0        0.0        3.657
         5      6     62.872      0.161      0.0        0.0        0.0       -2.643
         6      6    -42.155      0.241      0.0        0.0        0.0        6.647
         6      7     42.155      0.099      0.0        0.0        0.0        1.853
         7      1     64.086      0.148      0.0        0.0        0.0        1.853
         7      8    -63.746      0.192      0.0        0.0        0.0       -5.581
         8      2    -44.414      0.006      0.0        0.0        0.0       -0.176
         8      8     44.754     -0.006      0.0        0.0        0.0        0.904
         9      2     47.936      0.164      0.0        0.0        0.0        4.180
         9      9    -47.596      0.176      0.0        0.0        0.0       -5.173
        10      3    -20.350      0.001      0.0        0.0        0.0        0.103
        10      9     20.690     -0.001      0.0        0.0        0.0       -0.026
        11      4    -17.194     -0.171      0.0        0.0        0.0       -4.841
        11      9     17.534     -0.169      0.0        0.0        0.0        4.734
        12      4      0.682      0.0        0.0        0.0        0.0        0.0
        12     10     -0.342      0.0        0.0        0.0        0.0        0.0
        13      4    -12.872      0.171      0.0        0.0        0.0        4.841
        13     11     13.212      0.169      0.0        0.0        0.0       -4.734
        14      5    -10.350     -0.001      0.0        0.0        0.0       -0.104
        14     11     10.690      0.001      0.0        0.0        0.0        0.025
        15      6     29.472     -0.164      0.0        0.0        0.0       -4.180
        15     11    -29.132     -0.176      0.0        0.0        0.0        5.173
        16      6    -41.358     -0.006      0.0        0.0        0.0        0.175
        16     12     41.698      0.006      0.0        0.0        0.0       -0.905
        17      7     59.764     -0.148      0.0        0.0        0.0       -1.853
        17     12    -59.424     -0.192      0.0        0.0        0.0        5.580
        18      8     26.036      0.185      0.0        0.0        0.0        4.677
        18      9    -26.036      0.155      0.0        0.0        0.0       -2.832
        19      9     72.094      0.169      0.0        0.0        0.0        3.297
        19     10    -72.094      0.171      0.0        0.0        0.0       -3.447
        20     10     72.094      0.171      0.0        0.0        0.0        3.447
        20     11    -72.094      0.169      0.0        0.0        0.0       -3.297
        21     11     42.149      0.155      0.0        0.0        0.0        2.833
        21     12    -42.149      0.185      0.0        0.0        0.0       -4.675
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(forces.element[iCase, :], out[:, 0])
        np.testing.assert_array_equal(forces.node[iCase, :], out[:, 1])
        np.testing.assert_array_almost_equal(forces.Nx[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vy[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vz[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(forces.Txx[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(forces.Myy[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(forces.Mzz[iCase, :], out[:, 7], decimal=3)

    def test_force2(self):
        forces = self.forces
        iCase = 1

        output = StringIO(
            """
         1      1   -173.916      0.099      0.0        0.0        0.0       -1.856
         1      2    173.916      0.241      0.0        0.0        0.0       -6.649
         2      2   -152.115      0.161      0.0        0.0        0.0        2.639
         2      3    152.115      0.178      0.0        0.0        0.0       -3.658
         3      3   -132.114      0.172      0.0        0.0        0.0        3.550
         3      4    132.114      0.168      0.0        0.0        0.0       -3.321
         4      4    -74.021      0.168      0.0        0.0        0.0        3.318
         4      5     74.021      0.172      0.0        0.0        0.0       -3.555
         5      5    -54.022      0.178      0.0        0.0        0.0        3.658
         5      6     54.022      0.161      0.0        0.0        0.0       -2.643
         6      6    -27.729      0.241      0.0        0.0        0.0        6.649
         6      7     27.729      0.099      0.0        0.0        0.0        1.854
         7      1    -28.651      0.148      0.0        0.0        0.0        1.856
         7      8     28.991      0.192      0.0        0.0        0.0       -5.577
         8      2     21.160      0.006      0.0        0.0        0.0       -0.171
         8      8    -20.820     -0.006      0.0        0.0        0.0        0.908
         9      2    -30.658      0.164      0.0        0.0        0.0        4.180
         9      9     30.998      0.176      0.0        0.0        0.0       -5.170
        10      3     -0.350      0.001      0.0        0.0        0.0        0.108
        10      9      0.690     -0.001      0.0        0.0        0.0       -0.021
        11      4     33.116     -0.171      0.0        0.0        0.0       -4.841
        11      9    -32.776     -0.169      0.0        0.0        0.0        4.734
        12      4      0.682      0.0        0.0        0.0        0.0        0.003
        12     10     -0.342      0.0        0.0        0.0        0.0        0.003
        13      4    -34.898      0.171      0.0        0.0        0.0        4.842
        13     11     35.237      0.169      0.0        0.0        0.0       -4.734
        14      5     -0.350     -0.001      0.0        0.0        0.0       -0.103
        14     11      0.690      0.001      0.0        0.0        0.0        0.025
        15      6     37.356     -0.164      0.0        0.0        0.0       -4.180
        15     11    -37.016     -0.176      0.0        0.0        0.0        5.173
        16      6    -26.933     -0.006      0.0        0.0        0.0        0.175
        16     12     27.273      0.006      0.0        0.0        0.0       -0.905
        17      7     39.363     -0.148      0.0        0.0        0.0       -1.854
        17     12    -39.023     -0.192      0.0        0.0        0.0        5.580
        18      8    123.910      0.185      0.0        0.0        0.0        4.668
        18      9   -123.910      0.155      0.0        0.0        0.0       -2.837
        19      9     78.818      0.169      0.0        0.0        0.0        3.294
        19     10    -78.818      0.171      0.0        0.0        0.0       -3.449
        20     10     78.818      0.171      0.0        0.0        0.0        3.447
        20     11    -78.818      0.169      0.0        0.0        0.0       -3.298
        21     11     27.723      0.155      0.0        0.0        0.0        2.834
        21     12    -27.723      0.185      0.0        0.0        0.0       -4.675
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(forces.element[iCase, :], out[:, 0])
        np.testing.assert_array_equal(forces.node[iCase, :], out[:, 1])
        np.testing.assert_array_almost_equal(forces.Nx[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vy[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vz[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(forces.Txx[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(forces.Myy[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(forces.Mzz[iCase, :], out[:, 7], decimal=3)

    def test_reactions1(self):
        reactions = self.reactions
        iCase = 0

        output = StringIO(
            """
             1      19.168      45.519       0.0         0.0         0.0         0.0
             2       0.0         0.0         0.0         0.0         0.0         0.0
             3       0.0         0.0         0.0         0.0         0.0         0.0
             4       0.0         0.0         0.0         0.0         0.0         0.0
             5       0.0         0.0         0.0         0.0         0.0         0.0
             6       0.0         0.0         0.0         0.0         0.0         0.0
             7       0.0        42.463       0.0         0.0         0.0         0.0
             8     -19.168       0.0         0.0         0.0         0.0         0.0
             9       0.0         0.0         0.0         0.0         0.0         0.0
            10       0.0         0.0         0.0         0.0         0.0         0.0
            11       0.0         0.0         0.0         0.0         0.0         0.0
            12       0.0         0.0         0.0         0.0         0.0         0.0
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(reactions.node[iCase, :], out[:, 0])
        np.testing.assert_array_almost_equal(reactions.Fx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mxx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Myy[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mzz[iCase, :], out[:, 6], decimal=3)

    def test_reactions2(self):
        reactions = self.reactions
        iCase = 1

        output = StringIO(
            """
         1    -194.280     -20.056       0.0         0.0         0.0         0.0
         2       0.0         0.0         0.0         0.0         0.0         0.0
         3       0.0         0.0         0.0         0.0         0.0         0.0
         4       0.0         0.0         0.0         0.0         0.0         0.0
         5       0.0         0.0         0.0         0.0         0.0         0.0
         6       0.0         0.0         0.0         0.0         0.0         0.0
         7       0.0        28.038       0.0         0.0         0.0         0.0
         8     144.280       0.0         0.0         0.0         0.0         0.0
         9       0.0         0.0         0.0         0.0         0.0         0.0
        10       0.0         0.0         0.0         0.0         0.0         0.0
        11       0.0         0.0         0.0         0.0         0.0         0.0
        12       0.0         0.0         0.0         0.0         0.0         0.0
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(reactions.node[iCase, :], out[:, 0])
        np.testing.assert_array_almost_equal(reactions.Fx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mxx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Myy[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mzz[iCase, :], out[:, 6], decimal=3)

    def test_if1(self):
        intF = self.internalForces
        iE = 3
        iCase = 0

        output = StringIO(
            """
            0.000000e+00  6.287160e+01  -1.679863e-01  0.000000e+00  0.000000e+00  0.000000e+00  -3.319261e+00  6.027882e-02  -3.326427e-01  0.000000e+00  0.000000e+00
            1.000000e+01  6.287160e+01  -1.396631e-01  0.000000e+00  0.000000e+00  0.000000e+00  -1.781014e+00  6.244680e-02  -8.122866e-01  0.000000e+00  0.000000e+00
            2.000000e+01  6.287160e+01  -1.113400e-01  0.000000e+00  0.000000e+00  0.000000e+00  -5.259980e-01  6.461479e-02  -1.914212e+00  0.000000e+00  0.000000e+00
            3.000000e+01  6.287160e+01  -8.301690e-02  0.000000e+00  0.000000e+00  0.000000e+00  4.457867e-01  6.678277e-02  -3.205655e+00  0.000000e+00  0.000000e+00
            4.000000e+01  6.287160e+01  -5.469378e-02  0.000000e+00  0.000000e+00  0.000000e+00  1.134340e+00  6.895076e-02  -4.351517e+00  0.000000e+00  0.000000e+00
            5.000000e+01  6.287160e+01  -2.637066e-02  0.000000e+00  0.000000e+00  0.000000e+00  1.539662e+00  7.111875e-02  -5.114366e+00  0.000000e+00  0.000000e+00
            6.000000e+01  6.287160e+01  1.952455e-03  0.000000e+00  0.000000e+00  0.000000e+00  1.661753e+00  7.328673e-02  -5.354436e+00  0.000000e+00  0.000000e+00
            7.000000e+01  6.287160e+01  3.027558e-02  0.000000e+00  0.000000e+00  0.000000e+00  1.500613e+00  7.545472e-02  -5.029626e+00  0.000000e+00  0.000000e+00
            8.000000e+01  6.287160e+01  5.859870e-02  0.000000e+00  0.000000e+00  0.000000e+00  1.056242e+00  7.762271e-02  -4.195503e+00  0.000000e+00  0.000000e+00
            9.000000e+01  6.287160e+01  8.692182e-02  0.000000e+00  0.000000e+00  0.000000e+00  3.286394e-01  7.979069e-02  -3.005296e+00  0.000000e+00  0.000000e+00
            1.000000e+02  6.287160e+01  1.152449e-01  0.000000e+00  0.000000e+00  0.000000e+00  -6.821944e-01  8.195868e-02  -1.709905e+00  0.000000e+00  0.000000e+00
            1.100000e+02  6.287160e+01  1.435681e-01  0.000000e+00  0.000000e+00  0.000000e+00  -1.976259e+00  8.412667e-02  -6.578920e-01  0.000000e+00  0.000000e+00
            1.200000e+02  6.287160e+01  1.718912e-01  0.000000e+00  0.000000e+00  0.000000e+00  -3.553555e+00  8.629465e-02  -2.954865e-01  0.000000e+00  0.000000e+00
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_almost_equal(intF[iE].x[iCase, :], out[:, 0], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Nx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Tx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].My[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Mz[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dx[iCase, :], out[:, 7], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dy[iCase, :], out[:, 8], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dz[iCase, :], out[:, 9], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Rx[iCase, :], out[:, 10], decimal=3)

    def test_if2(self):
        intF = self.internalForces
        iE = 7
        iCase = 1

        output = StringIO(
            """
          0.000000e+00   -2.116037e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    1.708194e-01   -1.067463e+00   -7.196515e-02    0.000000e+00    0.000000e+00
          1.000000e+01   -2.113205e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    2.322784e-01   -1.068192e+00   -9.033631e-01    0.000000e+00    0.000000e+00
          2.000000e+01   -2.110372e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    2.937373e-01   -1.068920e+00   -1.654665e+00    0.000000e+00    0.000000e+00
          3.000000e+01   -2.107540e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    3.551963e-01   -1.069647e+00   -2.304678e+00    0.000000e+00    0.000000e+00
          4.000000e+01   -2.104708e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    4.166553e-01   -1.070373e+00   -2.832210e+00    0.000000e+00    0.000000e+00
          5.000000e+01   -2.101876e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    4.781142e-01   -1.071099e+00   -3.216067e+00    0.000000e+00    0.000000e+00
          6.000000e+01   -2.099043e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    5.395732e-01   -1.071823e+00   -3.435058e+00    0.000000e+00    0.000000e+00
          7.000000e+01   -2.096211e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    6.010322e-01   -1.072546e+00   -3.467988e+00    0.000000e+00    0.000000e+00
          8.000000e+01   -2.093379e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    6.624911e-01   -1.073269e+00   -3.293667e+00    0.000000e+00    0.000000e+00
          9.000000e+01   -2.090546e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    7.239501e-01   -1.073990e+00   -2.890900e+00    0.000000e+00    0.000000e+00
          1.000000e+02   -2.087714e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    7.854091e-01   -1.074710e+00   -2.238495e+00    0.000000e+00    0.000000e+00
          1.100000e+02   -2.084882e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    8.468680e-01   -1.075430e+00   -1.315259e+00    0.000000e+00    0.000000e+00
          1.200000e+02   -2.082049e+01   -6.145897e-03    0.000000e+00    0.000000e+00    0.000000e+00    9.083270e-01   -1.076148e+00   -1.000000e-01    0.000000e+00    0.000000e+00
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_almost_equal(intF[iE].x[iCase, :], out[:, 0], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Nx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Tx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].My[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Mz[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dx[iCase, :], out[:, 7], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dy[iCase, :], out[:, 8], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dz[iCase, :], out[:, 9], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Rx[iCase, :], out[:, 10], decimal=3)


class FrameTestEXB(unittest.TestCase):
    # The reference values are not those of Frame3DD, which leaves out the shortening of elements due to bending.  In load
    # case 2 that shortening dominates, and one element per member is far too coarse: GXBeam and gradframe with 60 elements
    # per member agree on a deflection of 177 mm.  The values only guard against changes.
    def setUp(self):
        # nodes
        string = StringIO(
            """
        1   0.0 0.0 1000    0.0
        2   -1200   -900    0.0 0.0
        3    1200   -900    0.0 0.0
        4    1200    900    0.0 0.0
        5   -1200    900    0.0 0.0
        """
        )
        out = np.loadtxt(string)

        nodes = NodeData(out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4])

        # reactions
        string = StringIO(
            """
          2 1  1  1  1  1  1
          3 1  1  1  1  1  1
          4 1  1  1  1  1  1
          5 1  1  1  1  1  1
        """
        )
        out = np.loadtxt(string, dtype=np.int_)
        rigid = 1

        reactions = ReactionData(out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4], out[:, 5], out[:, 6], rigid)

        # elements

        string = StringIO(
            """
        1 2 1   36.0    20.0    20.0    1000    492     492 200000  79300  0 7.85e-9
        2 1 3   36.0    20.0    20.0    1000    492     492 200000  79300  0 7.85e-9
        3 1 4   36.0    20.0    20.0    1000    492     492 200000  79300  0 7.85e-9
        4 5 1   36.0    20.0    20.0    1000    492     492 200000  79300  0 7.85e-9
        """
        )
        out = np.loadtxt(string)

        elements = ElementData(
            out[:, 0],
            out[:, 1],
            out[:, 2],
            out[:, 3],
            out[:, 4],
            out[:, 5],
            out[:, 6],
            out[:, 7],
            out[:, 8],
            out[:, 9],
            out[:, 10],
            out[:, 11],
            out[:, 12],
        )

        # parameters
        shear = True  # 1: include shear deformation
        geom = True  # 1: include geometric stiffness
        dx = 20.0  # x-axis increment for internal forces
        options = Options(shear, geom, dx)

        frame = Frame(nodes, reactions, elements, options)

        # dynamics
        nM = 6  # number of desired dynamic modes of vibration
        Mmethod = 1  # 1: subspace Jacobi     2: Stodola
        lump = 0  # 0: consistent mass ... 1: lumped mass matrix
        tol = 1e-9  # mode shape tolerance
        shift = 0.0  # shift value ... for unrestrained structures
        frame.enableDynamics(nM, Mmethod, lump, tol, shift)

        # load cases 1
        gx = 0.0
        gy = 0.0
        gz = -9806.33

        load = StaticLoadCase(gx, gy, gz)

        nF = np.array([1])
        Fx = np.array([100.0])
        Fy = np.array([-200.0])
        Fz = np.array([-100.0])
        Mxx = np.array([0.0])
        Myy = np.array([0.0])
        Mzz = np.array([0.0])

        load.changePointLoads(nF, Fx, Fy, Fz, Mxx, Myy, Mzz)

        frame.addLoadCase(load)

        gx = 0.0
        gy = 0.0
        gz = -9806.33

        load = StaticLoadCase(gx, gy, gz)

        EL = np.array([1, 2])
        Px = np.array([0.0, 0.0])
        Py = np.array([100.0, -200.0])
        Pz = np.array([-900.0, 200.0])
        x = np.array([600.0, 800.0])
        load.changeElementLoads(EL, Px, Py, Pz, x)

        frame.addLoadCase(load)

        N = np.array([1])
        EMs = np.array([0.1])
        EMx = np.array([0.0])
        EMy = np.array([0.0])
        EMz = np.array([0.0])
        EMxy = np.array([0.0])
        EMxz = np.array([0.0])
        EMyz = np.array([0.0])
        rhox = np.array([0.0])
        rhoy = np.array([0.0])
        rhoz = np.array([0.0])
        addGravityLoad = False
        frame.changeExtraNodeMass(N, EMs, EMx, EMy, EMz, EMxy, EMxz, EMyz, rhox, rhoy, rhoz, addGravityLoad)

        self.displacements, self.forces, self.reactions, self.internalForces, self.mass, self.modal = frame.run()

    def test_disp1(self):
        disp = self.displacements
        iCase = 0

        node = np.array([1, 2, 3, 4, 5])
        dx = np.array([0.014127, 0.0, 0.0, 0.0, 0.0])
        dy = np.array([-0.050229, 0.0, 0.0, 0.0, 0.0])
        dz = np.array([-0.022374, 0.0, 0.0, 0.0, 0.0])
        dxrot = np.array([0.000037, 0.0, 0.0, 0.0, 0.0])
        dyrot = np.array([0.000009, 0.0, 0.0, 0.0, 0.0])
        dzrot = np.array([0.000000, 0.0, 0.0, 0.0, 0.0])

        np.testing.assert_equal(disp.node[iCase, :], node)
        np.testing.assert_almost_equal(disp.dx[iCase, :], dx, decimal=6)
        np.testing.assert_almost_equal(disp.dy[iCase, :], dy, decimal=6)
        np.testing.assert_almost_equal(disp.dz[iCase, :], dz, decimal=6)
        np.testing.assert_almost_equal(disp.dxrot[iCase, :], dxrot, decimal=6)
        np.testing.assert_almost_equal(disp.dyrot[iCase, :], dyrot, decimal=6)
        np.testing.assert_almost_equal(disp.dzrot[iCase, :], dzrot, decimal=6)

    def test_force1(self):
        forces = self.forces
        iCase = 0

        output = StringIO(
            """
            1  2  1.135428e+02  4.008502e-03  2.081243e+00  -1.281902e+00  -6.276724e+02  6.067748e+00
            1  1  -1.107715e+02  -3.921011e-03  2.075639e+00  1.293995e+00  6.201348e+02  4.571366e+00
            2  1  1.858861e+02  -1.459031e-03  2.076742e+00  9.073117e-01  -6.201108e+02  -2.774121e+00
            2  3  -1.886574e+02  1.520613e-03  2.080121e+00  -8.987322e-01  6.272951e+02  -3.524679e+00
            3  1  -1.441084e+01  -6.496896e-03  2.075282e+00  1.290464e+00  -6.226124e+02  -4.569671e+00
            3  4  1.163960e+01  6.584386e-03  2.081643e+00  -1.278292e+00  6.281431e+02  -6.808585e+00
            4  5  -8.675216e+01  5.091908e-03  2.082430e+00  -9.026319e-01  -6.293913e+02  4.637887e+00
            4  1  8.952337e+01  -5.030325e-03  2.074514e+00  9.111325e-01  6.236079e+02  2.767524e+00
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(forces.element[iCase, :], out[:, 0])
        np.testing.assert_array_equal(forces.node[iCase, :], out[:, 1])
        np.testing.assert_array_almost_equal(forces.Nx[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vy[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(forces.Vz[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(forces.Txx[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(forces.Myy[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(forces.Mzz[iCase, :], out[:, 7], decimal=3)

    def test_reactions1(self):
        reactions = self.reactions
        iCase = 0

        output = StringIO(
            """
            2  7.465293e+01  5.599329e+01  6.471461e+01  3.730575e+02  -5.047974e+02  4.326545e+00
            3  -1.246535e+02  9.349039e+01  1.063813e+02  3.742146e+02  5.034578e+02  -2.426375e+00
            4  8.667566e+00  6.509009e+00  -4.724373e+00  -3.807582e+02  4.996104e+02  -4.945049e+00
            5  -5.866697e+01  4.400731e+01  -4.638768e+01  -3.802937e+02  -5.015189e+02  3.350547e+00
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_equal(reactions.node[iCase, :], out[:, 0])
        np.testing.assert_array_almost_equal(reactions.Fx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Fz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mxx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Myy[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(reactions.Mzz[iCase, :], out[:, 6], decimal=3)

    def test_if1(self):
        intF = self.internalForces
        iE = 1
        iCase = 0

        output = StringIO(
            """
            0.000000e+00  -1.858861e+02  1.459031e-03  -2.076742e+00  -9.073117e-01  -6.201108e+02  2.774121e+00  4.689054e-02  -3.170625e-02  4.368783e-03  2.047060e-05
            2.000000e+01  -1.859168e+02  1.459714e-03  -2.030626e+00  -9.070196e-01  -5.789859e+02  2.718355e+00  4.637411e-02  -3.142588e-02  2.527092e-03  2.024309e-05
            4.000000e+01  -1.859476e+02  1.460397e-03  -1.984509e+00  -9.067121e-01  -5.387874e+02  2.660544e+00  4.585757e-02  -3.113458e-02  -1.663423e-03  2.001560e-05
            6.000000e+01  -1.859783e+02  1.461080e-03  -1.938393e+00  -9.063910e-01  -4.995153e+02  2.600745e+00  4.534091e-02  -3.083267e-02  -8.039768e-03  1.978814e-05
            8.000000e+01  -1.860091e+02  1.461763e-03  -1.892277e+00  -9.060576e-01  -4.611695e+02  2.539019e+00  4.482413e-02  -3.052048e-02  -1.644270e-02  1.956071e-05
            1.000000e+02  -1.860398e+02  1.462447e-03  -1.846161e+00  -9.057137e-01  -4.237500e+02  2.475422e+00  4.430725e-02  -3.019831e-02  -2.671671e-02  1.933331e-05
            1.200000e+02  -1.860705e+02  1.463130e-03  -1.800044e+00  -9.053607e-01  -3.872567e+02  2.410012e+00  4.379025e-02  -2.986649e-02  -3.871007e-02  1.910593e-05
            1.400000e+02  -1.861013e+02  1.463813e-03  -1.753928e+00  -9.050000e-01  -3.516895e+02  2.342849e+00  4.327314e-02  -2.952533e-02  -5.227477e-02  1.887857e-05
            1.600000e+02  -1.861320e+02  1.464496e-03  -1.707812e+00  -9.046330e-01  -3.170484e+02  2.273991e+00  4.275592e-02  -2.917516e-02  -6.726657e-02  1.865124e-05
            1.800000e+02  -1.861628e+02  1.465179e-03  -1.661696e+00  -9.042612e-01  -2.833333e+02  2.203495e+00  4.223861e-02  -2.881628e-02  -8.354496e-02  1.842393e-05
            2.000000e+02  -1.861935e+02  1.465863e-03  -1.615579e+00  -9.038858e-01  -2.505441e+02  2.131421e+00  4.172119e-02  -2.844903e-02  -1.009732e-01  1.819665e-05
            2.200000e+02  -1.862243e+02  1.466546e-03  -1.569463e+00  -9.035082e-01  -2.186807e+02  2.057827e+00  4.120366e-02  -2.807371e-02  -1.194183e-01  1.796939e-05
            2.400000e+02  -1.862550e+02  1.467229e-03  -1.523347e+00  -9.031295e-01  -1.877432e+02  1.982771e+00  4.068604e-02  -2.769065e-02  -1.387510e-01  1.774215e-05
            2.600000e+02  -1.862858e+02  1.467912e-03  -1.477231e+00  -9.027509e-01  -1.577314e+02  1.906311e+00  4.016833e-02  -2.730016e-02  -1.588457e-01  1.751493e-05
            2.800000e+02  -1.863165e+02  1.468595e-03  -1.431114e+00  -9.023736e-01  -1.286453e+02  1.828507e+00  3.965052e-02  -2.690256e-02  -1.795809e-01  1.728773e-05
            3.000000e+02  -1.863473e+02  1.469279e-03  -1.384998e+00  -9.019987e-01  -1.004848e+02  1.749416e+00  3.913261e-02  -2.649817e-02  -2.008383e-01  1.706055e-05
            3.200000e+02  -1.863780e+02  1.469962e-03  -1.338882e+00  -9.016272e-01  -7.324976e+01  1.669098e+00  3.861462e-02  -2.608730e-02  -2.225039e-01  1.683339e-05
            3.400000e+02  -1.864087e+02  1.470645e-03  -1.292766e+00  -9.012602e-01  -4.694024e+01  1.587610e+00  3.809653e-02  -2.567028e-02  -2.444670e-01  1.660625e-05
            3.600000e+02  -1.864395e+02  1.471328e-03  -1.246649e+00  -9.008986e-01  -2.155612e+01  1.505013e+00  3.757836e-02  -2.524741e-02  -2.666209e-01  1.637913e-05
            3.800000e+02  -1.864702e+02  1.472011e-03  -1.200533e+00  -9.005433e-01  2.902662e+00  1.421363e+00  3.706010e-02  -2.481903e-02  -2.888627e-01  1.615202e-05
            4.000000e+02  -1.865010e+02  1.472695e-03  -1.154417e+00  -9.001953e-01  2.643618e+01  1.336721e+00  3.654175e-02  -2.438544e-02  -3.110930e-01  1.592493e-05
            4.200000e+02  -1.865317e+02  1.473378e-03  -1.108301e+00  -8.998554e-01  4.904449e+01  1.251144e+00  3.602332e-02  -2.394697e-02  -3.332164e-01  1.569786e-05
            4.400000e+02  -1.865625e+02  1.474061e-03  -1.062184e+00  -8.995243e-01  7.072766e+01  1.164691e+00  3.550481e-02  -2.350392e-02  -3.551411e-01  1.547080e-05
            4.600000e+02  -1.865932e+02  1.474744e-03  -1.016068e+00  -8.992029e-01  9.148576e+01  1.077422e+00  3.498622e-02  -2.305663e-02  -3.767791e-01  1.524376e-05
            4.800000e+02  -1.866240e+02  1.475427e-03  -9.699519e-01  -8.988917e-01  1.113189e+02  9.893941e-01  3.446754e-02  -2.260540e-02  -3.980461e-01  1.501673e-05
            5.000000e+02  -1.866547e+02  1.476111e-03  -9.238357e-01  -8.985916e-01  1.302270e+02  9.006675e-01  3.394879e-02  -2.215056e-02  -4.188616e-01  1.478972e-05
            5.200000e+02  -1.866855e+02  1.476794e-03  -8.777194e-01  -8.983031e-01  1.482103e+02  8.113006e-01  3.342996e-02  -2.169241e-02  -4.391489e-01  1.456271e-05
            5.400000e+02  -1.867162e+02  1.477477e-03  -8.316032e-01  -8.980267e-01  1.652688e+02  7.213523e-01  3.291106e-02  -2.123128e-02  -4.588350e-01  1.433572e-05
            5.600000e+02  -1.867469e+02  1.478160e-03  -7.854869e-01  -8.977631e-01  1.814025e+02  6.308814e-01  3.239207e-02  -2.076749e-02  -4.778505e-01  1.410874e-05
            5.800000e+02  -1.867777e+02  1.478843e-03  -7.393707e-01  -8.975127e-01  1.966116e+02  5.399470e-01  3.187302e-02  -2.030135e-02  -4.961300e-01  1.388178e-05
            6.000000e+02  -1.868084e+02  1.479527e-03  -6.932544e-01  -8.972759e-01  2.108961e+02  4.486081e-01  3.135389e-02  -1.983318e-02  -5.136117e-01  1.365482e-05
            6.200000e+02  -1.868392e+02  1.480210e-03  -6.471382e-01  -8.970532e-01  2.242560e+02  3.569236e-01  3.083468e-02  -1.936330e-02  -5.302377e-01  1.342787e-05
            6.400000e+02  -1.868699e+02  1.480893e-03  -6.010219e-01  -8.968448e-01  2.366915e+02  2.649527e-01  3.031541e-02  -1.889202e-02  -5.459535e-01  1.320093e-05
            6.600000e+02  -1.869007e+02  1.481576e-03  -5.549057e-01  -8.966512e-01  2.482025e+02  1.727543e-01  2.979606e-02  -1.841966e-02  -5.607088e-01  1.297400e-05
            6.800000e+02  -1.869314e+02  1.482259e-03  -5.087894e-01  -8.964726e-01  2.587892e+02  8.038752e-02  2.927665e-02  -1.794654e-02  -5.744567e-01  1.274707e-05
            7.000000e+02  -1.869622e+02  1.482942e-03  -4.626732e-01  -8.963092e-01  2.684517e+02  -1.208841e-02  2.875716e-02  -1.747298e-02  -5.871543e-01  1.252016e-05
            7.200000e+02  -1.869929e+02  1.483626e-03  -4.165569e-01  -8.961612e-01  2.771899e+02  -1.046144e-01  2.823760e-02  -1.699928e-02  -5.987622e-01  1.229325e-05
            7.400000e+02  -1.870236e+02  1.484309e-03  -3.704407e-01  -8.960288e-01  2.850040e+02  -1.971312e-01  2.771798e-02  -1.652578e-02  -6.092450e-01  1.206634e-05
            7.600000e+02  -1.870544e+02  1.484992e-03  -3.243244e-01  -8.959119e-01  2.918941e+02  -2.895797e-01  2.719828e-02  -1.605278e-02  -6.185709e-01  1.183944e-05
            7.800000e+02  -1.870851e+02  1.485675e-03  -2.782082e-01  -8.958108e-01  2.978601e+02  -3.819005e-01  2.667852e-02  -1.558060e-02  -6.267119e-01  1.161254e-05
            8.000000e+02  -1.871159e+02  1.486358e-03  -2.320919e-01  -8.957253e-01  3.029022e+02  -4.740345e-01  2.615869e-02  -1.510957e-02  -6.336436e-01  1.138565e-05
            8.200000e+02  -1.871466e+02  1.487042e-03  -1.859757e-01  -8.956555e-01  3.070204e+02  -5.659222e-01  2.563879e-02  -1.463999e-02  -6.393456e-01  1.115876e-05
            8.400000e+02  -1.871774e+02  1.487725e-03  -1.398594e-01  -8.956012e-01  3.102148e+02  -6.575045e-01  2.511883e-02  -1.417218e-02  -6.438011e-01  1.093188e-05
            8.600000e+02  -1.872081e+02  1.488408e-03  -9.374316e-02  -8.955624e-01  3.124855e+02  -7.487218e-01  2.459880e-02  -1.370646e-02  -6.469971e-01  1.070499e-05
            8.800000e+02  -1.872389e+02  1.489091e-03  -4.762691e-02  -8.955389e-01  3.138325e+02  -8.395149e-01  2.407870e-02  -1.324315e-02  -6.489244e-01  1.047811e-05
            9.000000e+02  -1.872696e+02  1.489774e-03  -1.510657e-03  -8.955304e-01  3.142559e+02  -9.298243e-01  2.355853e-02  -1.278255e-02  -6.495773e-01  1.025123e-05
            9.200000e+02  -1.873004e+02  1.490458e-03  4.460559e-02  -8.955368e-01  3.137558e+02  -1.019591e+00  2.303830e-02  -1.232500e-02  -6.489541e-01  1.002434e-05
            9.400000e+02  -1.873311e+02  1.491141e-03  9.072184e-02  -8.955576e-01  3.123322e+02  -1.108754e+00  2.251800e-02  -1.187081e-02  -6.470568e-01  9.797458e-06
            9.600000e+02  -1.873618e+02  1.491824e-03  1.368381e-01  -8.955926e-01  3.099852e+02  -1.197256e+00  2.199764e-02  -1.142029e-02  -6.438911e-01  9.570573e-06
            9.800000e+02  -1.873926e+02  1.492507e-03  1.829543e-01  -8.956414e-01  3.067149e+02  -1.285035e+00  2.147721e-02  -1.097375e-02  -6.394665e-01  9.343686e-06
            1.000000e+03  -1.874233e+02  1.493190e-03  2.290706e-01  -8.957035e-01  3.025213e+02  -1.372034e+00  2.095671e-02  -1.053152e-02  -6.337962e-01  9.116796e-06
            1.020000e+03  -1.874541e+02  1.493874e-03  2.751868e-01  -8.957784e-01  2.974045e+02  -1.458191e+00  2.043614e-02  -1.009391e-02  -6.268972e-01  8.889902e-06
            1.040000e+03  -1.874848e+02  1.494557e-03  3.213031e-01  -8.958658e-01  2.913646e+02  -1.543449e+00  1.991551e-02  -9.661243e-03  -6.187902e-01  8.663005e-06
            1.060000e+03  -1.875156e+02  1.495240e-03  3.674194e-01  -8.959649e-01  2.844017e+02  -1.627746e+00  1.939481e-02  -9.233827e-03  -6.094996e-01  8.436103e-06
            1.080000e+03  -1.875463e+02  1.495923e-03  4.135356e-01  -8.960752e-01  2.765157e+02  -1.711023e+00  1.887404e-02  -8.811981e-03  -5.990538e-01  8.209195e-06
            1.100000e+03  -1.875771e+02  1.496606e-03  4.596519e-01  -8.961960e-01  2.677068e+02  -1.793221e+00  1.835320e-02  -8.396022e-03  -5.874846e-01  7.982282e-06
            1.120000e+03  -1.876078e+02  1.497290e-03  5.057681e-01  -8.963267e-01  2.579750e+02  -1.874279e+00  1.783229e-02  -7.986266e-03  -5.748279e-01  7.755362e-06
            1.140000e+03  -1.876386e+02  1.497973e-03  5.518844e-01  -8.964664e-01  2.473205e+02  -1.954139e+00  1.731131e-02  -7.583028e-03  -5.611229e-01  7.528435e-06
            1.160000e+03  -1.876693e+02  1.498656e-03  5.980006e-01  -8.966145e-01  2.357432e+02  -2.032739e+00  1.679026e-02  -7.186626e-03  -5.464131e-01  7.301500e-06
            1.180000e+03  -1.877000e+02  1.499339e-03  6.441169e-01  -8.967700e-01  2.232433e+02  -2.110021e+00  1.626914e-02  -6.797374e-03  -5.307453e-01  7.074556e-06
            1.200000e+03  -1.877308e+02  1.500022e-03  6.902331e-01  -8.969322e-01  2.098207e+02  -2.185924e+00  1.574794e-02  -6.415590e-03  -5.141702e-01  6.847604e-06
            1.220000e+03  -1.877615e+02  1.500706e-03  7.363494e-01  -8.971001e-01  1.954757e+02  -2.260389e+00  1.522668e-02  -6.041589e-03  -4.967424e-01  6.620641e-06
            1.240000e+03  -1.877923e+02  1.501389e-03  7.824656e-01  -8.972727e-01  1.802082e+02  -2.333356e+00  1.470534e-02  -5.675686e-03  -4.785200e-01  6.393669e-06
            1.260000e+03  -1.878230e+02  1.502072e-03  8.285819e-01  -8.974491e-01  1.640183e+02  -2.404764e+00  1.418393e-02  -5.318199e-03  -4.595650e-01  6.166685e-06
            1.280000e+03  -1.878538e+02  1.502755e-03  8.746981e-01  -8.976282e-01  1.469061e+02  -2.474554e+00  1.366244e-02  -4.969443e-03  -4.399432e-01  5.939689e-06
            1.300000e+03  -1.878845e+02  1.503438e-03  9.208144e-01  -8.978089e-01  1.288716e+02  -2.542666e+00  1.314087e-02  -4.629733e-03  -4.197239e-01  5.712681e-06
            1.320000e+03  -1.879153e+02  1.504122e-03  9.669306e-01  -8.979901e-01  1.099150e+02  -2.609040e+00  1.261923e-02  -4.299385e-03  -3.989804e-01  5.485660e-06
            1.340000e+03  -1.879460e+02  1.504805e-03  1.013047e+00  -8.981706e-01  9.003621e+01  -2.673615e+00  1.209750e-02  -3.978716e-03  -3.777897e-01  5.258625e-06
            1.360000e+03  -1.879767e+02  1.505488e-03  1.059163e+00  -8.983492e-01  6.923540e+01  -2.736331e+00  1.157570e-02  -3.668041e-03  -3.562324e-01  5.031576e-06
            1.380000e+03  -1.880075e+02  1.506171e-03  1.105279e+00  -8.985246e-01  4.751261e+01  -2.797130e+00  1.105382e-02  -3.367675e-03  -3.343930e-01  4.804513e-06
            1.400000e+03  -1.880382e+02  1.506854e-03  1.151396e+00  -8.986955e-01  2.486791e+01  -2.855949e+00  1.053185e-02  -3.077934e-03  -3.123598e-01  4.577433e-06
            1.420000e+03  -1.880690e+02  1.507538e-03  1.197512e+00  -8.988606e-01  1.301369e+00  -2.912729e+00  1.000980e-02  -2.799134e-03  -2.902247e-01  4.350337e-06
            1.440000e+03  -1.880997e+02  1.508221e-03  1.243628e+00  -8.990185e-01  -2.318695e+01  -2.967411e+00  9.487664e-03  -2.531591e-03  -2.680834e-01  4.123225e-06
            1.460000e+03  -1.881305e+02  1.508904e-03  1.289744e+00  -8.991677e-01  -4.859698e+01  -3.019933e+00  8.965442e-03  -2.275620e-03  -2.460354e-01  3.896095e-06
            1.480000e+03  -1.881612e+02  1.509587e-03  1.335861e+00  -8.993068e-01  -7.492865e+01  -3.070235e+00  8.443132e-03  -2.031536e-03  -2.241838e-01  3.668946e-06
            1.500000e+03  -1.881920e+02  1.510270e-03  1.381977e+00  -8.994341e-01  -1.021819e+02  -3.118257e+00  7.920732e-03  -1.799655e-03  -2.026357e-01  3.441779e-06
            1.520000e+03  -1.882227e+02  1.510954e-03  1.428093e+00  -8.995483e-01  -1.303566e+02  -3.163940e+00  7.398240e-03  -1.580292e-03  -1.815017e-01  3.214593e-06
            1.540000e+03  -1.882535e+02  1.511637e-03  1.474209e+00  -8.996476e-01  -1.594528e+02  -3.207221e+00  6.875656e-03  -1.373763e-03  -1.608962e-01  2.987386e-06
            1.560000e+03  -1.882842e+02  1.512320e-03  1.520326e+00  -8.997303e-01  -1.894703e+02  -3.248042e+00  6.352977e-03  -1.180383e-03  -1.409376e-01  2.760159e-06
            1.580000e+03  -1.883149e+02  1.513003e-03  1.566442e+00  -8.997949e-01  -2.204092e+02  -3.286341e+00  5.830201e-03  -1.000467e-03  -1.217477e-01  2.532910e-06
            1.600000e+03  -1.883457e+02  1.513686e-03  1.612558e+00  -8.998394e-01  -2.522693e+02  -3.322058e+00  5.307326e-03  -8.343306e-04  -1.034523e-01  2.305639e-06
            1.620000e+03  -1.883764e+02  1.514370e-03  1.658674e+00  -8.998623e-01  -2.850505e+02  -3.355133e+00  4.784352e-03  -6.822891e-04  -8.618074e-02  2.078346e-06
            1.640000e+03  -1.884072e+02  1.515053e-03  1.704791e+00  -8.998615e-01  -3.187528e+02  -3.385505e+00  4.261275e-03  -5.446575e-04  -7.006631e-02  1.851029e-06
            1.660000e+03  -1.884379e+02  1.515736e-03  1.750907e+00  -8.998353e-01  -3.533762e+02  -3.413114e+00  3.738094e-03  -4.217510e-04  -5.524594e-02  1.623688e-06
            1.680000e+03  -1.884687e+02  1.516419e-03  1.797023e+00  -8.997817e-01  -3.889205e+02  -3.437899e+00  3.214806e-03  -3.138848e-04  -4.186032e-02  1.396323e-06
            1.700000e+03  -1.884994e+02  1.517102e-03  1.843139e+00  -8.996987e-01  -4.253857e+02  -3.459799e+00  2.691411e-03  -2.213738e-04  -3.005390e-02  1.168933e-06
            1.720000e+03  -1.885302e+02  1.517786e-03  1.889256e+00  -8.995844e-01  -4.627717e+02  -3.478754e+00  2.167904e-03  -1.445331e-04  -1.997489e-02  9.415162e-07
            1.740000e+03  -1.885609e+02  1.518469e-03  1.935372e+00  -8.994367e-01  -5.010785e+02  -3.494704e+00  1.644285e-03  -8.367763e-05  -1.177524e-02  7.140733e-07
            1.760000e+03  -1.885916e+02  1.519152e-03  1.981488e+00  -8.992535e-01  -5.403059e+02  -3.507587e+00  1.120551e-03  -3.912245e-05  -5.610630e-03  4.866032e-07
            1.780000e+03  -1.886224e+02  1.519835e-03  2.027604e+00  -8.990327e-01  -5.804540e+02  -3.517343e+00  5.966989e-04  -1.118242e-05  -1.640521e-03  2.591052e-07
            1.802776e+03  -1.886574e+02  1.520613e-03  2.080121e+00  -8.987326e-01  -6.272949e+02  -3.524567e+00  -8.538185e-18  -3.469447e-18  -1.904553e-14  3.388132e-21
        """
        )

        out = np.loadtxt(output)

        np.testing.assert_array_almost_equal(intF[iE].x[iCase, :], out[:, 0], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Nx[iCase, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vy[iCase, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Vz[iCase, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Tx[iCase, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].My[iCase, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Mz[iCase, :], out[:, 6], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dx[iCase, :], out[:, 7], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dy[iCase, :], out[:, 8], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Dz[iCase, :], out[:, 9], decimal=3)
        np.testing.assert_array_almost_equal(intF[iE].Rx[iCase, :], out[:, 10], decimal=3)

    def test_mass(self):
        mass = self.mass

        string = StringIO(
            """
            1  1.007225e-01  1.007376e-01  1.007330e-01  3.513707e+01  4.736063e+01  4.367416e+01
            2  1.806290e-04  1.843907e-04  1.832562e-04  8.784267e+00  1.184016e+01  1.091854e+01
            3  1.806290e-04  1.843907e-04  1.832562e-04  8.784267e+00  1.184016e+01  1.091854e+01
            4  1.806290e-04  1.843907e-04  1.832562e-04  8.784267e+00  1.184016e+01  1.091854e+01
            5  1.806290e-04  1.843907e-04  1.832562e-04  8.784267e+00  1.184016e+01  1.091854e+01
        """
        )
        out = np.loadtxt(string)

        np.testing.assert_almost_equal(mass.total_mass, 1.020379e-01, decimal=6)
        np.testing.assert_almost_equal(mass.struct_mass, 2.037858e-03, decimal=6)
        np.testing.assert_array_equal(mass.node, out[:, 0])
        np.testing.assert_array_almost_equal(mass.xmass, out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(mass.ymass, out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(mass.zmass, out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(mass.xinrta, out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(mass.yinrta, out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(mass.zinrta, out[:, 6], decimal=3)

    def test_modal(self):
        modal = self.modal
        iM = 0

        string = StringIO(
            """
            1  6.668518e-02  -9.617764e-01  2.826188e+00  3.166141e-03  4.126761e-02  2.362747e-02
            2  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00
            3  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00
            4  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00
            5  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00  -0.000000e+00
        """
        )
        out = np.loadtxt(string)

        np.testing.assert_almost_equal(modal.freq[iM], 6.465681, decimal=5)
        np.testing.assert_almost_equal(modal.xmpf[iM], -0.0002215045, decimal=6)
        np.testing.assert_almost_equal(modal.ympf[iM], -0.09634277, decimal=6)
        np.testing.assert_almost_equal(modal.zmpf[iM], 0.2849253, decimal=6)
        np.testing.assert_array_equal(modal.node[iM, :], out[:, 0])
        np.testing.assert_array_almost_equal(modal.xdsp[iM, :], out[:, 1], decimal=3)
        np.testing.assert_array_almost_equal(modal.ydsp[iM, :], out[:, 2], decimal=3)
        np.testing.assert_array_almost_equal(modal.zdsp[iM, :], out[:, 3], decimal=3)
        np.testing.assert_array_almost_equal(modal.xrot[iM, :], out[:, 4], decimal=3)
        np.testing.assert_array_almost_equal(modal.yrot[iM, :], out[:, 5], decimal=3)
        np.testing.assert_array_almost_equal(modal.zrot[iM, :], out[:, 6], decimal=3)


class GravityAdd(unittest.TestCase):
    def test_addgrav_working(self):
        # nodes
        nnode = 3
        node = np.arange(1, 1 + nnode)
        x = np.zeros(nnode)
        y = np.zeros(nnode)
        z = 10.0 * np.arange(nnode)
        r = np.zeros(nnode)
        nodes = NodeData(node, x, y, z, r)

        # reactions
        rigid = 1e16
        node = np.array([1])
        Kx = Ky = Kz = Ktx = Kty = Ktz = np.array([rigid])
        reactions = ReactionData(node, Kx, Ky, Kz, Ktx, Kty, Ktz, rigid)

        # elements
        EL = np.arange(1, nnode)
        N1 = np.arange(1, nnode)
        N2 = np.arange(2, nnode + 1)
        Ax = 5.0 * np.ones(nnode - 1)
        Asy = 1.0 * np.ones(nnode - 1)
        Asz = 1.0 * np.ones(nnode - 1)
        Jx = 1.0 * np.ones(nnode - 1)
        Iy = 1.0 * np.ones(nnode - 1)
        Iz = 0.5 * np.ones(nnode - 1)
        E = 1e5 * np.ones(nnode - 1)
        G = 1e4 * np.ones(nnode - 1)
        roll = np.zeros(nnode - 1)
        density = 0.25 * np.ones(nnode - 1)
        elements = ElementData(EL, N1, N2, Ax, Asy, Asz, Jx, Iy, Iz, E, G, roll, density)
        mymass = np.sum(density * Ax * np.diff(z))

        # parameters
        shear = False  # 1: include shear deformation
        geom = False  # 1: include geometric stiffness
        dx = 1.0  # x-axis increment for internal forces
        options = Options(shear, geom, dx)

        frame = Frame(nodes, reactions, elements, options)

        N = np.array([nnode])
        EMs = np.array([1e3])
        EMxx = EMyy = EMzz = EMxy = EMxz = EMyz = np.array([0.0])
        rhox = rhoy = rhoz = np.array([0.0])
        addGravityLoad = True
        frame.changeExtraNodeMass(N, EMs, EMxx, EMyy, EMzz, EMxy, EMxz, EMyz, rhox, rhoy, rhoz, addGravityLoad)

        # dynamics
        nM = 1  # number of desired dynamic modes of vibration
        Mmethod = 1  # 1: subspace Jacobi     2: Stodola
        lump = 0  # 0: consistent mass ... 1: lumped mass matrix
        tol = 1e-9  # mode shape tolerance
        shift = 0.0  # shift value ... for unrestrained structures
        frame.enableDynamics(nM, Mmethod, lump, tol, shift)

        # Load case 1: Added mass with    gravity field and NO point loading
        # Load case 2: Added mass with NO gravity field and    point loading
        # Load case 3: Added mass with    gravity field and    point loading
        gx = gy = 0.0
        gz = -10.0
        load1 = StaticLoadCase(gx, gy, gz)
        load2 = StaticLoadCase(gx, gy, 0.0)
        load3 = StaticLoadCase(gx, gy, gz)

        nF = np.array([nnode])
        Fx = Fy = Mxx = Myy = Mzz = np.array([0.0])
        Fz = np.array([gz * (mymass + EMs)])
        load2.changePointLoads(nF, Fx, Fy, Fz, Mxx, Myy, Mzz)
        load3.changePointLoads(nF, Fx, Fy, Fz, Mxx, Myy, Mzz)

        frame.addLoadCase(load1)
        frame.addLoadCase(load2)
        frame.addLoadCase(load3)

        displacements, forces, reactions, internalForces, mass, modal = frame.run()

        # Check that the mass was added
        self.assertEqual(mass.struct_mass, mymass)
        self.assertEqual(mass.total_mass, mymass + EMs)

        # Check that the load cases are equivalent
        self.assertEqual(reactions.Fz[0, 0], reactions.Fz[1, 0])
        self.assertAlmostEqual(2 * reactions.Fz[0, 0], reactions.Fz[2, 0])


def suite():
    suite = [
        unittest.TestLoader().loadTestsFromTestCase(FrameTestEXA),
        unittest.TestLoader().loadTestsFromTestCase(FrameTestEXB),
        unittest.TestLoader().loadTestsFromTestCase(GravityAdd),
    ]
    return unittest.TestSuite(suite)


if __name__ == "__main__":
    result = unittest.TextTestRunner().run(suite())

    if result.wasSuccessful():
        exit(0)
    else:
        exit(1)
