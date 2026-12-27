"""Equations of the generator models: windings, magnetic circuit and structures.

They follow L. Sethuraman, K. Dykes, "GeneratorSE: A Sizing Tool for Variable-Speed Wind Turbine Generators",
NREL/TP-5000-66462 (2017), with corrections that the documentation of DrivetrainSE lists, and A. S. McDonald, "Structural
analysis of low speed, high torque electrical generators for direct drive renewable energy converters" (2008).

All voltages and currents are root mean square values of one phase.  All flux densities are peak values.  The functions only
use operations that also work with the `Forward` numbers of ``wisdem.commonse.forward``, for exact derivatives.
"""

import wisdem.commonse.cnumpy as np
from wisdem.commonse import gravity


# ---- Windings and magnetic circuit ---------------------------------------------------------------------------------------
def zone_factor(q):
    """Distribution factor of a three-phase winding with q slots per pole and phase."""
    return np.sin(np.pi / 6) / (q * np.sin(np.pi / (6 * q)))


def pitch_factor(coil_span):
    """Winding factor for coils that span only a part of the pole pitch."""
    return np.sin(np.pi / 2 * coil_span)


def tooth_coil_winding_factor(numerator, denominator, n_phases):
    """Winding factor of two layers of coils around single teeth, with numerator/denominator slots per pole and phase."""
    z = numerator / np.gcd(int(np.real(numerator)), int(np.real(denominator)))
    slots_per_pole = n_phases * numerator / denominator
    return zone_factor(z) * np.sin(np.pi / 2 / slots_per_pole)


def carter_factor(gap, opening, pitch):
    """Carter factor from the conformal mapping of a simplified slot, eq. B.3-5 of McDonald's thesis."""
    b = opening / (2 * gap)
    gamma = 4 / np.pi * (b * np.arctan(b) - np.log(np.sqrt(1 + b**2)))
    return pitch / (pitch - gamma * gap)


def carter_factor_empirical(gap, opening, pitch):
    """Carter factor of Langsdorff, page 3-13 of Boldea, Induction Machines."""
    gamma = (2 * opening / gap) ** 2 / (5 + 2 * opening / gap)
    return pitch / (pitch - gap * gamma * 0.5)


def carter_factor_salient(gap, slot_width, pitch):
    """Carter factor for the stator slots opposite of salient poles."""
    return (pitch + 10 * gap) / (pitch - slot_width + 10 * gap)


def no_load_voltage(turns, length, radius, k_w, omega_m, B_g):
    """Voltage of a phase with the given turns in series, by the fundamental of the air gap flux density."""
    return np.sqrt(2) * turns * length * radius * k_w * omega_m * B_g


def conductor_length(turns, length, overhang):
    """Length of the wire of a phase; overhang is the end connection on one side of the machine."""
    return 2 * turns * (length + overhang)


def end_connection(coil_width, slot_height):
    """End connections of diamond coils on one side of the machine, Boldea, Induction Machines."""
    return 2 * (0.015 + coil_width / (2 * np.cos(np.deg2rad(40)))) + np.pi * slot_height


def leakage_inductance(mu_0, turns, pole_pairs, q, length, h_s, h_w, b_s, b_so, gap, overhang, coil_width):
    """Leakage inductance of a phase: slots, end windings and tooth tips."""
    slot = (h_s - h_w) / (3 * b_s) + h_w / b_so
    end = 0.34 * q * (overhang - 0.64 * coil_width) / length
    tip = 5 * (gap / b_so) / (5 + 4 * (gap / b_so))
    return 2 * mu_0 * turns**2 / (pole_pairs * q) * length * (slot + end + tip)


def main_inductance(mu_0, turns, pole_pairs, k_w, length, radius, gap):
    """Inductance of a three-phase winding by the fundamental of its field in the air gap."""
    return 6 * mu_0 * length * radius * (k_w * turns) ** 2 / (np.pi * pole_pairs**2 * gap)


def armature_field(mu_0, current, turns, pole_pairs, k_w, gap):
    """Peak flux density in the air gap by the currents in a three-phase stator."""
    return 3 * np.sqrt(2) * mu_0 * k_w * turns * current / (np.pi * pole_pairs * gap)


def stator_current(power, n_phases, voltage, reactance):
    """Current of a synchronous machine with a terminal voltage as high as the no-load voltage, and power * X / (m E^2).

    The machine cannot give the power if the second result is above 1.
    """
    active = power / (n_phases * voltage)
    ratio = active * reactance / voltage
    reactive = voltage / reactance * (1 - np.sqrt(np.maximum(0.0, 1 - ratio**2)))
    return np.sqrt(active**2 + reactive**2), ratio


# ---- Losses --------------------------------------------------------------------------------------------------------------
MAGNET_LOSS = 300.0  # eddy currents in the magnets at the rated speed [W/m^2]


def specific_iron_loss(B):
    """Factor on the specific losses at 1.5 T for another flux density."""
    return (B / 1.5) ** 2


# ---- Structures ----------------------------------------------------------------------------------------------------------
def cylinder_deflection(R, t, length, pressure, stiffness, E, nu, central=False):
    """Largest radial deflection of a cylinder under radial pressure that a disc holds.

    The disc is at one end, or in the middle if central.  The equation of the cylindrical shell, D w'''' + E t / R^2 w = p, is
    solved for the part on one side of the disc.

    Parameters
    ----------
    stiffness : float, [N/m**2]
        Radial force of the disc per length of its circumference and per deflection
    """
    D = E * t**3 / (12 * (1 - nu**2))
    lam = (3 * (1 - nu**2) / (R * t) ** 2) ** 0.25
    free = pressure * R**2 / (E * t)
    a = 0.5 * length if central else length
    k = 0.5 * stiffness if central else stiffness

    # w = free + c0 cosh cos + c1 cosh sin + c2 sinh cos + c3 sinh sin, all of (lam * x)
    def functions(x):
        ch, sh, c, s = np.cosh(x), np.sinh(x), np.cos(x), np.sin(x)
        return ch * c, ch * s, sh * c, sh * s

    # At the disc there is no slope in the middle, c2 = -c1, or no moment at an end, c3 = 0.  The shear force is that of the
    # disc: c0 = -free - f (c1 - c2).  No moment and no shear force at the other end give the other two constants from
    # p + r (first unknown) + s (second unknown) = 0, for the moment and for the shear force.
    f = 2 * D * lam**3 / k
    cc, cs, sc, ss = functions(lam * a)
    moment = [-ss, sc, -cs, cc]
    shear = [-(cs + sc), cc - ss, -(cc + ss), sc - cs]
    if central:
        (p1, r1, s1), (p2, r2, s2) = ((-free * m[0], m[1] - m[2] - 2 * f * m[0], m[3]) for m in (moment, shear))
    else:
        (p1, r1, s1), (p2, r2, s2) = ((-free * m[0], m[1] - f * m[0], m[2] + f * m[0]) for m in (moment, shear))
    det = r1 * s2 - r2 * s1
    first, second = (s1 * p2 - s2 * p1) / det, (r2 * p1 - r1 * p2) / det
    c = [-free - 2 * f * first, first, -first, second] if central else [-free - f * (first - second), first, second, 0.0]
    w = np.abs(free + sum(ci * wi for ci, wi in zip(c, functions(lam * a * np.linspace(0.0, 1.0, 101)))))
    return w[np.argmax(w)]


def disc_radial_stiffness(R, b, t, E, nu):
    """Radial force per length of the edge and per deflection of a disc with the radius R, held at the radius b."""
    return E * t * ((1 + nu) * R**2 + (1 - nu) * b**2) / ((1 - nu**2) * R * (R**2 - b**2))


def cylinder_edge_stiffness(R, t, E, nu):
    """Moment per length of the edge and per rotation of the edge of a long cylinder, whose edge cannot move radially."""
    D = E * t**3 / (12 * (1 - nu**2))
    return 2 * D * (3 * (1 - nu**2) / (R * t) ** 2) ** 0.25


def disc_axial_deflection(a, b, t, line_loads, pressure, edge_stiffness, E, nu):
    """Axial deflection of the edge of a disc that is clamped at the radius b.

    From table 11.2 of Roark's Formulas for Stress and Strain, cases 1L and 2L, and an edge moment by the cylinder at the
    outer edge that turns with it.

    Parameters
    ----------
    line_loads : list of tuples of floats, [m, N/m]
        Radius of each load and its size per length of the circumference
    pressure : float, [Pa]
        Weight of the disc per area
    edge_stiffness : float, [N]
        Moment per length and rotation at the outer edge
    """
    D = E * t**3 / (12 * (1 - nu**2))
    log = np.log(a / b)
    s = b / a
    C2 = 0.25 * (1 - s**2 * (1 + 2 * log))
    C3 = 0.25 * s * ((s**2 + 1) * log + s**2 - 1)
    C5 = 0.5 * (1 - s**2)
    C6 = 0.25 * s * (s**2 - 1 + 2 * log)
    C8 = 0.5 * (1 + nu + (1 - nu) * s**2)
    C9 = s * (0.5 * (1 + nu) * log + 0.25 * (1 - nu) * (1 - s**2))

    # Deflection and slope at the outer edge, down and positive, without the cylinder
    deflection = slope = 0.0
    for r, w in line_loads:
        x = r / a
        ln = np.log(1 / x)
        L3 = 0.25 * x * ((x**2 + 1) * ln + x**2 - 1)
        L6 = 0.25 * x * (x**2 - 1 + 2 * ln)
        L9 = x * (0.5 * (1 + nu) * ln + 0.25 * (1 - nu) * (1 - x**2))
        M = w * a / C8 * (r / b * C9 - L9)
        Q = w * r / b
        deflection = deflection + (M * a**2 * C2 - Q * a**3 * C3 + w * a**3 * L3) / D
        slope = slope + (M * a * C5 - Q * a**2 * C6 + w * a**2 * L6) / D
    L11 = (1 + 4 * s**2 - 5 * s**4 - 4 * s**2 * (2 + s**2) * log) / 64
    L14 = (1 - s**4 - 4 * s**2 * log) / 16
    L17 = 0.25 * (1 - 0.25 * (1 - nu) * (1 - s**4) - s**2 * (1 + (1 + nu) * log))
    M = pressure * a**2 / C8 * (C9 * (a**2 - b**2) / (2 * a * b) - L17)
    Q = pressure * (a**2 - b**2) / (2 * b)
    deflection = deflection + (M * a**2 * C2 - Q * a**3 * C3 + pressure * a**4 * L11) / D
    slope = slope + (M * a * C5 - Q * a**2 * C6 + pressure * a**3 * L14) / D

    # The moment of the cylinder turns the edge back
    moment = slope / (1 / edge_stiffness + a * C5 / (D * C8))
    return deflection - moment * a**2 * C2 / (D * C8)


def disc_twist(torque, a, b, t, G):
    """Angle [rad] between the edges of a disc under torque."""
    return torque / (4 * np.pi * G * t) * (1 / b**2 - 1 / a**2)


def cylinder_twist(torque, r_out, r_in, length, G):
    """Angle [rad] between the ends of a hollow shaft, with the torque of the air gap spread along its length."""
    return 0.5 * torque * length / (G * 0.5 * np.pi * (r_out**4 - r_in**4))


def arm_structure(R, h, length, n_arms, width, depth, wall, R_shaft, planes, pressure, weight, torque, tilt, rho, E):
    """Ring on hollow arms, with the equations of McDonald.

    Parameters
    ----------
    R : float, [m]
        Mean radius of the ring
    h : float, [m]
        Thickness of the ring
    n_arms : float
        Number of arms in one plane
    planes : int
        Number of planes with arms
    pressure : float, [Pa]
        Radial pressure on the ring
    weight : float, [N]
        Weight of the ring and of everything on it
    torque : float, [N*m]
        Torque that the arms carry

    Returns
    -------
    radial, axial, tangential : float, [m]
        Deflections: radial between the arms, and those of the ends of the arms
    mass : float, [kg]
        Mass of the arms
    """
    area = width * depth - (width - 2 * wall) * (depth - 2 * wall)
    I_axial = (width * depth**3 - (width - 2 * wall) * (depth - 2 * wall) ** 3) / 12
    I_tangential = (depth * width**3 - (depth - 2 * wall) * (width - 2 * wall) ** 3) / 12
    l_arm = R - 0.5 * h - R_shaft

    # Radial deflection of the ring
    A_ring, I_ring = length * h, length * h**3 / 12
    angle = np.pi / n_arms
    sin, cos = np.sin(angle), np.cos(angle)
    numerator = R**3 * (0.25 * (sin - angle * cos) / sin**2 - 0.5 / sin + 0.5 / angle)
    bending = (angle / sin**2 + cos / sin) * 0.25 * (R / A_ring + R**3 / I_ring)
    rim = R**3 / (2 * I_ring * angle * (I_ring / A_ring / R**2 + 1))
    radial = pressure * R**2 / (E * h) * (1 + numerator / (I_ring * (bending - rim + l_arm / area / planes)))

    # The ring keeps the ends of the arms from turning
    n = n_arms * planes
    own = rho * gravity * np.sin(tilt) * area
    axial = (weight / n * l_arm**3 / 12 + own * l_arm**4 / 24) / (E * I_axial)
    tangential = torque / R / n * l_arm**3 / (3 * E * I_tangential)
    return radial, axial, tangential, n * l_arm * area * rho


def ring_gyration(r_in, r_out):
    """Square of the radius of gyration of a ring about its axis."""
    return 0.5 * (r_in**2 + r_out**2)
