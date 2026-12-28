import unittest

import numpy as np
import numpy.testing as npt
import openmdao.api as om

import wisdem.drivetrainse.generator_equations as eq
import wisdem.drivetrainse.generator_models as gm
from wisdem.commonse import gravity
from wisdem.commonse.forward import EquationComponent
from wisdem.drivetrainse.generator import Generator

E, NU, G = 2e11, 0.3, 2e11 / 2.6
MU_0 = np.pi * 4e-7

COMMON = {"E": 2e11, "G": 79.3e9, "C_Cu": 4.786, "C_Fe": 0.556, "C_Fes": 0.50139, "C_PM": 95.0}
DIRECT_5MW = {
    **COMMON,
    "machine_rating": 5e6,
    "rated_torque": 4.143289e6,
    "shaft_rpm": np.linspace(4.0, 12.1, 5),
    "shear_stress_allow": 48.373e3,
    "D_shaft": 0.86,
    "n_arms_stator": 5.0,
    "arm_width_stator": 0.48,
    "arm_depth_stator": 0.35,
    "arm_thickness_stator": 0.06,
    "slots_per_pole_phase_stator": 1,
}
ARMS_ROTOR = {"n_arms_rotor": 5.0, "arm_width_rotor": 0.53, "arm_depth_rotor": 0.7, "arm_thickness_rotor": 0.06}
MAGNETS = {"rad_ag": 3.26, "len_s": 1.6, "h_s": 0.07, "pole_pairs": 128.0, "h_m": 0.009, "h_ys": 0.075, "h_yr": 0.075}
GEARED_5MW = {
    **COMMON,
    "machine_rating": 5e6,
    "shaft_rpm": np.linspace(400.0, 1180.0, 5),
    "k_fills": 0.4,
    "pole_pairs": 3.0,
}
VALUES = {
    "pmsg_arms": {**DIRECT_5MW, **MAGNETS, **ARMS_ROTOR},
    "pmsg_disc": {**DIRECT_5MW, **MAGNETS, "disc_thickness_rotor": 0.1},
    "eesg": {
        **DIRECT_5MW, **ARMS_ROTOR, "rad_ag": 3.2, "len_s": 1.4, "h_s": 0.06, "pole_pairs": 59.0, "field_current": 69.0,
        "field_turns": 100.0, "h_ys": 0.13, "h_yr": 0.12, "slots_per_pole_phase_stator": 2,
    },
    "ms_pmsg": {
        **COMMON, "machine_rating": 15e6, "shaft_rpm": np.linspace(600.0, 898.8, 5), "rad_ag": 0.9, "len_s": 0.74, "len_ag": 0.006,
        "h_s": 0.05, "slot_width_ratio_stator": 0.375, "slots_per_pole_phase_stator": 2, "coil_span_stator": 5.0 / 6.0,
        "turns_per_coil": 2.0, "parallel_paths": 4, "pole_pairs": 10.0, "h_m": 0.017, "B_r": 1.279, "k_fes": 0.95, "h_yr": 0.07,
        "h_ys": 0.07, "D_shaft": 0.6, "cylinder_thickness_rotor": 0.045, "cylinder_thickness_stator": 0.045,
        "n_arms_rotor": 6.0, "arm_width_rotor": 0.2, "arm_depth_rotor": 0.4, "arm_thickness_rotor": 0.02, "n_arms_stator": 5.0,
        "arm_width_stator": 0.2, "arm_depth_stator": 0.3, "arm_thickness_stator": 0.02, "radial_allow_percent": 10.0,
        "axial_allow_percent": 2.0, "shear_stress_allow": 50e3,
    },
    "dfig": {
        **GEARED_5MW, "rad_ag": 0.61, "len_s": 0.49, "h_s": 0.08, "slot_height_rotor": 0.1, "magnetizing_current": 40.0,
        "B_symax": 1.3, "slip_max": -0.2, "slots_per_pole_phase_stator": 5, "slots_per_pole_phase_rotor": 4,
    },
    "scig": {
        **GEARED_5MW, "rad_ag": 0.55, "len_s": 1.3, "h_s": 0.09, "slot_height_rotor": 0.05, "magnetizing_current": 140.0,
        "B_symax": 1.4, "slots_per_pole_phase_stator": 6,
    },
    "pmsg_outer": {
        **COMMON, "machine_rating": 15e6, "rated_torque": 21.03e6, "shaft_rpm": np.linspace(5.0, 7.56, 5),
        "D_shaft": 3.0, "D_nose": 2.2, "B_r": 1.279, "B_tmax": 1.884, "turns_per_coil": 2.0, "current_density_design": 3.39, "h_m": 0.0995, "h_s": 0.377,
        "cylinder_thickness_rotor": 0.047, "cylinder_thickness_stator": 0.047, "h_yr": 0.05, "h_ys": 0.05, "k_fes": 0.8,
        "len_s": 2.24, "pole_pairs": 100.0, "rad_ag": 5.126, "ratio_mw2pp": 0.8, "shear_stress_allow": 60e3,
        "disc_thickness_rotor": 0.061, "disc_thickness_stator": 0.061, "radial_allow_percent": 8.5,
        "axial_allow_percent": 1.0, "shaft_deflection": 1e-4, "shaft_angle": 1e-4, "bedplate_deflection": 1e-4,
        "bedplate_angle": 1e-4,
    },
}  # fmt: skip


def run(design, **changes):
    prob = om.Problem(Generator(design=design, n_pc=5), reports=False)
    prob.setup(force_alloc_complex=True)
    for name, value in {**VALUES[design], **changes}.items():
        prob[name] = value
    prob.run_model()
    return prob


# ---- Finite elements to check the structural formulas --------------------------------------------------------------------
GAUSS = np.polynomial.legendre.leggauss(4)


def shape(s, h):
    """Cubic functions of a beam element, their slopes and curvatures."""
    w = [1 - 3 * s**2 + 2 * s**3, h * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, h * (s**3 - s**2)]
    d1 = [(6 * s**2 - 6 * s) / h, 1 - 4 * s + 3 * s**2, (6 * s - 6 * s**2) / h, 3 * s**2 - 2 * s]
    d2 = [(12 * s - 6) / h**2, (6 * s - 4) / h, (6 - 12 * s) / h**2, (6 * s - 2) / h]
    return np.array(w), np.array(d1), np.array(d2)


def shell(R, t, length, pressure, x_disc, stiffness, n=300):
    """Radial deflection of a cylinder that a disc holds at x_disc."""
    D, h = E * t**3 / 12 / (1 - NU**2), length / n
    K, F = np.zeros((2 * n + 2, 2 * n + 2)), np.zeros(2 * n + 2)
    for e in range(n):
        i = slice(2 * e, 2 * e + 4)
        for g, weight in zip(*GAUSS):
            w, _, d2 = shape((g + 1) / 2, h)
            K[i, i] += weight * h / 2 * (D * np.outer(d2, d2) + E * t / R**2 * np.outer(w, w))
            F[i] += weight * h / 2 * pressure * w
    j = 2 * int(round(x_disc / h))
    K[j, j] += stiffness
    return np.linalg.solve(K, F)[::2]


def plate(a, b, t, loads, pressure, edge_stiffness, n=300):
    """Deflection of the edge of an annular plate that is clamped at the inside."""
    D, r = E * t**3 / 12 / (1 - NU**2), np.linspace(b, a, n + 1)
    h = r[1] - r[0]
    K, F = np.zeros((2 * n + 2, 2 * n + 2)), np.zeros(2 * n + 2)
    for e in range(n):
        i = slice(2 * e, 2 * e + 4)
        for g, weight in zip(*GAUSS):
            w, d1, d2 = shape((g + 1) / 2, h)
            x = r[e] + (g + 1) / 2 * h
            bending = np.outer(d2, d2) + np.outer(d1, d1) / x**2 + NU / x * (np.outer(d1, d2) + np.outer(d2, d1))
            K[i, i] += weight * h / 2 * x * D * bending
            F[i] += weight * h / 2 * x * pressure * w
    for r0, load in loads:
        e = min(int((r0 - b) / h), n - 1)
        F[2 * e : 2 * e + 4] += r0 * load * shape((r0 - r[e]) / h, h)[0]
    K[-1, -1] += a * edge_stiffness
    return np.linalg.solve(K[2:, 2:], F[2:])[-2]


def ring_on_arms(R, A, I, n_arms, l_arm, A_arm, load, n=60):
    """Largest radial deflection of a ring of beams on arms, one half of the part between two arms."""
    angle = np.pi / n_arms / n
    K, F = np.zeros((3 * n + 3, 3 * n + 3)), np.zeros(3 * n + 3)
    L = 2 * R * np.sin(angle / 2)
    k = np.zeros((6, 6))
    k[np.ix_([0, 3], [0, 3])] = E * A / L * np.array([[1, -1], [-1, 1]])
    k[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = (
        E * I / L**3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                                 [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
    )  # fmt: skip
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    # From the tangential and radial deflections and the rotations of the nodes to those along and across the element
    T = np.zeros((6, 6))
    T[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    T[3:, 3:] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    for e in range(n):
        i = slice(3 * e, 3 * e + 6)
        K[i, i] += T.T @ k @ T
        F[i] += T.T @ (load * L / 2 * np.array([0, 1, L / 6, 0, 1, -L / 6]))
    K[1, 1] += 0.5 * E * A_arm / l_arm  # half of the arm
    free = np.setdiff1d(np.arange(3 * n + 3), [0, 2, 3 * n, 3 * n + 2])  # symmetry at both ends
    u = np.zeros(3 * n + 3)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return np.abs(u[1::3]).max()


class TestStructures(unittest.TestCase):
    def testCylinder(self):
        R, b, pressure = 5.2, 1.5, 6e5
        for t, length, t_disc in ((0.083, 2.4, 0.061), (0.2, 1.5, 0.1), (0.05, 2.4, 0.3)):
            stiffness = eq.disc_radial_stiffness(R, b, t_disc, E, NU)
            for central in (False, True):
                expected = np.abs(shell(R, t, length, pressure, 0.5 * length if central else 0.0, stiffness)).max()
                result = eq.cylinder_deflection(R, t, length, pressure, stiffness, E, NU, central)
                npt.assert_allclose(result, expected, rtol=2e-3)

        # Without a disc and with a disc that does not move
        npt.assert_allclose(eq.cylinder_deflection(R, t, length, pressure, 1.0, E, NU), pressure * R**2 / E / t, rtol=1e-6)

    def testDiscRadial(self):
        # Lame's solution with sigma_r = A - B / r^2, no deflection at the inside and the load at the outside
        R, b, t = 5.0, 1.5, 0.06
        A, B = np.linalg.solve([[(1 - NU) * b, (1 + NU) / b], [1.0, -1 / R**2]], [0.0, 1.0])
        npt.assert_allclose(eq.disc_radial_stiffness(R, b, t, E, NU), t / (((1 - NU) * R * A + (1 + NU) * B / R) / E))

    def testDiscAxial(self):
        a, b, t = 5.3, 1.5, 0.061
        loads = [(5.2, 2e4), (4.1, 1e4)]
        for edge in (1e-6, eq.cylinder_edge_stiffness(5.2, 0.083, E, NU), 1e14):
            result = eq.disc_axial_deflection(a, b, t, loads, 7850 * gravity * t, edge, E, NU)
            npt.assert_allclose(result, plate(a, b, t, loads, 7850 * gravity * t, edge), rtol=2e-3)

    def testTwist(self):
        torque, a, b, t = 2e7, 5.0, 1.5, 0.06
        r = np.linspace(b, a, 20001)
        shear_angle = torque / (2 * np.pi * r**2 * t * G)
        npt.assert_allclose(eq.disc_twist(torque, a, b, t, G), np.trapezoid(shear_angle / r, r), rtol=1e-6)

    def testArms(self):
        R, h, length, pressure = 3.2, 0.075, 1.6, 2.3e5
        for n_arms in (5, 8):
            radial, axial, tangential, mass = eq.arm_structure(
                R, h, length, n_arms, 0.5, 0.6, 0.05, 0.43, 1, pressure, 3e5, 4e6, np.pi / 2, 7850.0, E
            )
            A_arm, l_arm = 0.5 * 0.6 - 0.4 * 0.5, R - 0.5 * h - 0.43
            expected = ring_on_arms(R, length * h, length * h**3 / 12, n_arms, l_arm, A_arm, pressure * length)
            npt.assert_allclose(radial, expected, rtol=0.02)
            npt.assert_allclose(mass, n_arms * l_arm * A_arm * 7850.0)
            # Beams: one with a force at the end that does not turn, and one with a force at the free end
            I = (0.5 * 0.6**3 - 0.4 * 0.5**3) / 12
            own = 7850.0 * gravity * A_arm
            npt.assert_allclose(axial, (3e5 / n_arms * l_arm**3 / 12 + own * l_arm**4 / 24) / E / I)
            I = (0.6 * 0.5**3 - 0.5 * 0.4**3) / 12
            npt.assert_allclose(tangential, 4e6 / R / n_arms * l_arm**3 / 3 / E / I)


class TestElectromagnetics(unittest.TestCase):
    def testWindings(self):
        # The sum of the voltages of the coils in the q slots of a pole and phase
        for q in (1, 2, 5):
            angles = np.pi / 3 / q * np.arange(q)
            npt.assert_allclose(eq.zone_factor(q), np.abs(np.exp(1j * angles).sum()) / q)
        npt.assert_allclose(eq.pitch_factor(5.0 / 6.0), np.sin(np.deg2rad(75)))
        # Textbook value of the winding with 12 slots and 10 poles
        npt.assert_allclose(eq.tooth_coil_winding_factor(2.0, 5.0, 3), 0.933, atol=1e-3)

    def testCurrent(self):
        # Voltage, EMF and reactance must give the power
        E_p, X, P = 2000.0, 1.5, 5e6
        current, ratio = eq.stator_current(P, 3, E_p, X)
        delta = np.arcsin(ratio)
        npt.assert_allclose(3 * E_p**2 / X * np.sin(delta), P)
        npt.assert_allclose(current, 2 * E_p * np.sin(delta / 2) / X)

    def testEnergyBalance(self):
        for design in VALUES:
            prob = run(design)
            loss, eff = prob["Losses"], prob["eandm_efficiency"]
            power = prob["machine_rating"] * prob["load_fraction"]
            npt.assert_allclose(eff, power / (power + loss))
            npt.assert_array_less(0.9, eff[-1])
            npt.assert_array_less(eff, 1.0)
            npt.assert_allclose(prob["load_fraction"], (prob["shaft_rpm"] / prob["shaft_rpm"][-1]) ** 3)

            # The copper loss is part of the losses
            copper = 3 * prob["stator_current"] ** 2 * prob["stator_resistance"]
            npt.assert_array_less(copper, loss)

    def testMasses(self):
        for design in VALUES:
            prob = run(design)
            total = prob["Copper"] + prob["Iron"] + prob["mass_PM"] + prob["Structural_mass"]
            npt.assert_allclose(prob["generator_mass"], total)
            npt.assert_allclose(prob["rotor_mass"] + prob["stator_mass"], total)
            npt.assert_array_less(prob["gyration_rotor"], prob["R_out"])
            npt.assert_array_less(prob["gyration_stator"], prob["R_out"])

            # Copper of the stator from its resistance: mass = rho m l A, and resistance = resistivity l / A
            area = prob["conductor_area_stator"] * 1e-6
            stator_copper = 8900.0 * 3 * prob["stator_resistance"] * area**2 / prob["resist_Cu"]
            if "pmsg" in design:
                npt.assert_allclose(prob["Copper"], stator_copper)
            else:
                npt.assert_array_less(stator_copper, prob["Copper"])

            user = run(design, generator_mass_user=2e5)
            npt.assert_allclose(user["generator_mass"], 2e5)
            npt.assert_allclose(user["rotor_mass"] + user["stator_mass"], 2e5)
            npt.assert_allclose(user["gyration_rotor"], prob["gyration_rotor"])

    def testPMSG(self):
        prob = run("pmsg_arms")
        r, gap, h_m = 3.26, 0.002 * 3.26, 0.009
        turns = 2 * 128  # one slot per pole and phase, two layers
        npt.assert_equal(prob["turns_per_phase_stator"], turns)
        npt.assert_equal(prob["n_slots_stator"], 768)
        # Magnetic circuit without the effect of the slots
        B_pm1 = 1.2 * h_m / 1.06 / (gap + h_m / 1.06)
        npt.assert_allclose(prob["B_pm1"], B_pm1, rtol=0.03)
        npt.assert_array_less(prob["B_pm1"], B_pm1)
        # Faraday's law
        omega = 12.1 * np.pi / 30
        npt.assert_allclose(prob["E_p"][-1], np.sqrt(2) * turns * 1.6 * r * omega * prob["B_g"][0])
        npt.assert_allclose(prob["electrical_frequency"][-1], 128 * 12.1 / 60)
        npt.assert_allclose(prob["torque_volume"], r**2 * 1.6)
        npt.assert_allclose(prob["torque_volume_required"], 4.143289e6 / (2 * np.pi * 48.373e3))
        # The current and the field give the torque: P = 3 E I_q
        npt.assert_array_less(5e6 / 3 / prob["E_p"][-1], prob["stator_current"][-1])

    def testMediumSpeed(self):
        prob = run("ms_pmsg")
        omega = 898.8 * np.pi / 30
        turns = 2 * 10 * 2 * 2 / 4  # in series, with 40 coils of 2 turns for each phase in 4 paths
        npt.assert_allclose(prob["turns_per_phase_stator"], turns)
        k_w = np.sin(np.deg2rad(75)) * np.cos(np.deg2rad(15))
        npt.assert_allclose(prob["E_p"][-1], np.sqrt(2) * turns * k_w * 0.74 * 0.9 * omega * prob["B_g"][0])
        # The torque by the shear stress in the air gap is that of the shaft, for the part of the current in phase with E
        active = 15e6 / 3 / prob["E_p"][-1]
        loading = active / prob["stator_current"][-1] * prob["electrical_loading"][-1]
        shear = k_w * prob["B_g"][0] * loading / np.sqrt(2)
        npt.assert_allclose(2 * np.pi * 0.9**2 * 0.74 * shear, 15e6 / omega)

        # Twice the paths with twice the turns are the same machine
        same = run("ms_pmsg", parallel_paths=8, turns_per_coil=4.0)
        for name in ("E_p", "stator_current", "current_density_stator", "Losses", "generator_mass", "stator_inductance"):
            npt.assert_allclose(prob[name], same[name], err_msg=name)

        # The cylinders, of which that of the stator covers the end windings
        thin = run("ms_pmsg", cylinder_thickness_stator=1e-9)
        r = 0.9 + 0.05 + 0.07
        frame = 7850 * np.pi * ((r + 0.045) ** 2 - r**2) * (0.74 + 2 * np.pi * 0.9 / 10)
        npt.assert_allclose(prob["stator_mass"] - thin["stator_mass"], frame, rtol=5e-3)
        npt.assert_allclose(prob["R_out"], r + 0.045)
        npt.assert_allclose(prob["radial_allow_rotor"], 0.0006)

    def testMediumSpeedLimits(self):
        """The limits show that a very small machine with a very high current is not possible."""
        prob = run("ms_pmsg")
        for name in ("con_current_density", "con_electrical_loading", "con_torque", "con_Bsmax", "con_radial_rotor",
                     "con_radial_stator", "con_tangential_rotor", "con_tangential_stator"):  # fmt: skip
            npt.assert_array_less(0.0, prob[name], err_msg=name)
        npt.assert_allclose(prob["con_current_density"], 6.0 - prob["current_density_stator"][-1])
        npt.assert_allclose(prob["con_electrical_loading"], 65e3 - prob["electrical_loading"][-1])
        npt.assert_array_less(prob["reactance_ratio"], 0.6)
        npt.assert_array_less(prob["B_tmax"], 1.8)
        npt.assert_array_less(prob["B_symax"], 1.7)

        # Main dimensions for 15 MW in table 9 of Barter et al., Applied Energy 344 (2023) 121272
        small = run(
            "ms_pmsg", rad_ag=0.5, len_s=0.585, len_ag=0.00894, h_s=0.025, h_m=0.0122, h_ys=0.0263, h_yr=0.0962,
            slots_per_pole_phase_stator=1, coil_span_stator=1.0, parallel_paths=1, slot_width_ratio_stator=0.45,
            ratio_mw2pp=0.831,
        )  # fmt: skip
        for name in ("con_current_density", "con_electrical_loading", "con_torque"):
            npt.assert_array_less(small[name], 0.0, err_msg=name)
        npt.assert_array_less(40.0, small["current_density_stator"][-1])
        npt.assert_array_less(1.0, small["reactance_ratio"][-1])

    def testPMSGOuter(self):
        prob = run("pmsg_outer")
        # 2/5 slots per pole and phase
        npt.assert_equal(prob["n_slots_stator"], 240)
        omega = 7.56 * np.pi / 30
        voltage = 15e6 / 3 / prob["stator_current"][-1]
        r_s = 5.126 * 0.998
        npt.assert_allclose(
            voltage, np.sqrt(2) * prob["turns_per_phase_stator"][0] * 2.24 * r_s * omega * 0.933 * prob["B_g"][0], rtol=1e-3
        )
        npt.assert_allclose(voltage, prob["E_p"][-1])
        # Values of the reference turbine, Table 5.3 of NREL/TP-5000-75698
        npt.assert_equal(prob["turns_per_phase_stator"], 160.0)
        npt.assert_allclose(voltage, 4770 / np.sqrt(3), rtol=0.05)
        npt.assert_allclose(prob["current_density_stator"][-1], 3.39)
        # Voltage triangle with the current in phase with the no-load voltage
        X = 2 * np.pi * prob["electrical_frequency"] * prob["stator_inductance"]
        no_load = 15e6 * prob["load_fraction"] / 3 / prob["stator_current"]
        npt.assert_allclose(prob["terminal_voltage"], np.hypot(no_load, X * prob["stator_current"]))
        # The flux of half a pole goes through the yoke
        npt.assert_allclose(
            prob["B_symax"] * 0.05 * 0.8, prob["B_pm1"] * 0.8 * np.pi * 5.126 / 100 / 2, rtol=1e-6
        )

    def testEESG(self):
        prob = run("eesg")
        # More excitation current gives a higher flux density, and its losses grow with the square of the current
        more = run("eesg", field_current=2 * 69.0)
        npt.assert_array_less(prob["B_g"], more["B_g"])
        npt.assert_array_less(3.5 * prob["Power_ratio"], more["Power_ratio"])
        npt.assert_array_less(3 * 5e6 / 9 / prob["E_p"][-1], prob["stator_current"][-1])

    def testInduction(self):
        # The grid sets the voltage of the DFIG, and the slip is that between the speed and that of the field
        prob = run("dfig")
        npt.assert_allclose(prob["electrical_frequency"], 60.0)
        npt.assert_allclose(prob["slip"], 1 - prob["shaft_rpm"] / 1200.0, atol=1e-12)
        npt.assert_allclose(prob["E_p"], prob["E_p"][0])

        # The SCIG runs a bit faster than its field, by the losses in the rotor
        prob = run("scig")
        npt.assert_array_less(prob["slip"], 0.0)
        npt.assert_array_less(-0.02, prob["slip"])
        npt.assert_allclose(prob["electrical_frequency"], 3 * prob["shaft_rpm"] / 60, rtol=0.02)

    def testNames(self):
        self.assertIs(Generator.find_design("PMSG_Disk"), gm.DESIGNS["pmsg_disc"])
        with self.assertRaises(ValueError):
            Generator.find_design("pmsg")
        # Each design finds all of its inputs in the geometry file, with different keys
        for design in VALUES:
            keys = [key for key, *_ in Generator.file_inputs(design).values()]
            self.assertEqual(len(keys), len(set(keys)))


class TestOffRated(unittest.TestCase):
    """The finished generator at other speeds and powers."""

    def testConstantTorque(self):
        """At rated torque the current stays, and the iron losses follow the frequency, as in the sweeps of GeneratorSE."""
        prob = run("pmsg_outer")
        speed = prob["shaft_rpm"] / prob["shaft_rpm"][-1]
        model = gm.PMSG_Outer_Performance(n_pc=5)
        single = om.Problem(reports=False)
        single.model.add_subsystem("c", model, promotes=["*"])
        single.setup()
        for name in model.INPUTS:
            single[name] = prob[name]
        single["load_fraction"] = speed
        single.run_model()
        npt.assert_allclose(single["stator_current"], prob["stator_current"][-1])
        npt.assert_allclose(single["copper_losses"], prob["copper_losses"][-1])
        npt.assert_allclose(
            single["iron_losses"], prob["hysteresis_loss_rated"] * speed + prob["eddy_loss_rated"] * speed**2
        )
        npt.assert_allclose(single["Losses"][-1], prob["Losses"][-1])

    def testMap(self):
        for design in VALUES:
            prob = run(design)
            load, eff = prob["map_load"], prob["generator_efficiency_map"].reshape(5, -1)
            npt.assert_equal(load[-1], 1.0)
            npt.assert_allclose(eff[-1, -1], prob["generator_efficiency"][-1])
            # The curve for the best tip speed ratio lies on the map
            for i, x in enumerate(prob["load_fraction"]):
                j = min(np.searchsorted(load, x), len(load) - 1)
                near = eff[i, max(j - 1, 0) : j + 1]
                self.assertGreaterEqual(prob["generator_efficiency"][i], near.min() - 1e-12)
                self.assertLessEqual(prob["generator_efficiency"][i], near.max() + 1e-3)
            # The rated point does not depend on where else the generator is evaluated
            other = run(design, shaft_rpm=prob["shaft_rpm"] * np.linspace(0.5, 1.0, 5))
            for name in ("generator_mass", "stator_resistance", "generator_cost", "R_out"):
                npt.assert_allclose(other[name], prob[name])


class TestPartials(unittest.TestCase):
    def testPartials(self):
        for design in VALUES:
            prob = run(design)
            for comp in prob.model.system_iter(recurse=True, typ=EquationComponent):
                self.assertTrue(comp.matrix_free is False and not comp._approx_schemes, comp.pathname)  # no approximations
            check = prob.check_partials(out_stream=None, method="fd", form="central", step=1e-6, step_calc="rel_avg")
            for comp, pairs in check.items():
                for (of, wrt), data in pairs.items():
                    forward, fd = data["J_fwd"], data["J_fd"]
                    value = np.abs(prob[comp + "." + of])
                    x = np.abs(prob[comp + "." + wrt])
                    # Finite differences cannot resolve changes below the rounding of the output
                    noise = 1e-8 * np.max(value) / np.maximum(1e-6 * np.max(x), 1e-12) * 1e-2 + 1e-9
                    error = np.max(np.abs(forward - fd), initial=0.0)
                    limit = 2e-4 * np.max(np.abs(fd), initial=0.0) + noise
                    self.assertLessEqual(error, limit, "{} {}: {} to {}".format(design, comp, of, wrt))


if __name__ == "__main__":
    unittest.main()
