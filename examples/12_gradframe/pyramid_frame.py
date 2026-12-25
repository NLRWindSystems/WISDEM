#!/usr/bin/env python
"""Pyramid frame, example B of Frame3DD, with the beam solver of WISDEM"""

import numpy as np

from wisdem.gradframe import Frame

# 0 ------- nodes and elements ----------------
# Nodes and elements are numbered from 0
xyz = np.array(
    [
        [0.0, 0.0, 1000.0],
        [-1200.0, -900.0, 0.0],
        [1200.0, -900.0, 0.0],
        [1200.0, 900.0, 0.0],
        [-1200.0, 900.0, 0.0],
    ]
)
conn = np.array([[1, 0], [0, 2], [0, 3], [4, 0]])  # first and second node of each element
frame = Frame(xyz, conn, shear=True)
# 0 -----------------------------------

# 1 ------ supports ------------
for node in [1, 2, 3, 4]:
    frame.fix(node)  # all degrees of freedom, or for example frame.fix(node, ["x", "y", "z"])
# 1 -----------------------------------

# 2 ------ cross sections ------------
frame.set_sections(A=36.0, Asy=20.0, Asz=20.0, J=1000.0, Iy=492.0, Iz=492.0, E=200000.0, G=79300.0, rho=7.85e-9)
# 2 -----------------------------------

# 3 ------ extra mass at a node ------------
frame.add_mass(0, 0.1)
# 3 -----------------------------------

# 4 ------ load case 1 ------------
gravity = [0.0, 0.0, -9806.33]
case = frame.add_case(gravity=gravity)
case.add_node_force(0, [100.0, -200.0, -100.0])
# 4 -----------------------------------

# 5 ------ load case 2 ------------
case = frame.add_case(gravity=gravity)

# uniform loads
case.add_dist_load(1, [0.0, 0.1, 0.0], frame="local")
case.add_dist_load(0, [0.0, 0.0, 0.1], frame="local")

# loads that vary linearly between two positions, as fractions of the length of the element
length = np.linalg.norm(xyz[conn[:, 1]] - xyz[conn[:, 0]], axis=1)
case.add_dist_load(2, [0.01, 0.0, 0.0], [0.05, 0.0, 0.0], 20.0 / length[2], 80.0 / length[2], frame="local")
case.add_dist_load(2, [0.0, 0.0, -0.05], [0.0, 0.0, 0.07], 80.0 / length[2], 830.0 / length[2], frame="local")
case.add_dist_load(3, [0.0, 0.05, 0.0], [0.0, 0.0, 0.0], 68.0 / length[3], 330.0 / length[3], frame="local")
case.add_dist_load(3, [0.0, 0.0, -0.05], [0.0, 0.0, 0.07], 80.0 / length[3], 830.0 / length[3], frame="local")

# temperature: mean rise, and differences between opposite faces with distances hy and hz
case.add_temperature(0, alpha=12e-6, dT=7.5, dTy=10.0, dTz=20.0, hy=10.0, hz=10.0)
# 5 -----------------------------------

# 6 ------ load case 3 ------------
case = frame.add_case(gravity=gravity)
case.add_point_load(0, 600.0 / length[0], [0.0, 100.0, -900.0], frame="local")
case.add_point_load(1, 800.0 / length[1], [0.0, -200.0, 200.0], frame="local")
# 6 -----------------------------------

# 7 ------ analysis ------------
model = frame.build(stations=np.linspace(0.0, 1.0, 11))  # stations for the forces along the elements
static = [model.static(i) for i in range(3)]
modes = model.modes(6)
# 7 -----------------------------------

# 8 ------ results ------------
print("total mass =", model.mass)
print("centre of mass =", model.cg)

for i, s in enumerate(static):
    print("\nload case", i + 1)
    print("displacements and rotations of the nodes:\n", s.disp)
    print("forces and moments at the ends of the elements:\n", s.end_forces)
    print("reactions:\n", s.reactions[1:])
    print("forces and moments along the last element:\n", s.section_forces[3])

print("\nfrequencies (Hz) =", modes.freq)
print("displacements of node 0 in the modes:\n", modes.shapes[:, 0, :3])
# 8 -----------------------------------

# 9 ------ derivatives ------------
# Exact derivatives of any result with respect to any input, here of the frequencies and of the displacements in load case 1
J = model.jacobian(["freq", "case0.disp"], ["section", "xyz"])
dfreq_dE = J["freq", "section"].reshape(6, len(conn), 9)[:, :, 6]  # columns A, Asy, Asz, J, Iy, Iz, E, G, rho
print("\nderivatives of the frequencies by the modulus of elasticity of each element:\n", dfreq_dE)
ddisp_dxyz = J["case0.disp", "xyz"].reshape(5, 6, 5, 3)
print("derivative of the vertical displacement of node 0 by its height =", ddisp_dxyz[0, 2, 0, 2])
# 9 -----------------------------------
