#!/usr/bin/env python
# encoding: utf-8

import wisdem.commonse.cnumpy as np
import openmdao.api as om

from wisdem.commonse import gravity
from wisdem.commonse.frame import SECTION, Links, frame_model
from wisdem.commonse.utilities import find_nearest, nodal2sectional
from wisdem.commonse.cross_sections import Tube, IBeam
from wisdem.commonse.utilization_constraints import TubevonMisesStressUtilization
from wisdem.commonse.component import STEP, ExplicitComponent

# Properties of the cross sections in the columns of the section array of gradframe, where the local y-axes are horizontal
TUBE = {"A": "Area", "Asy": "Asx", "Asz": "Asx", "J": "J0", "Iy": "Ixx", "Iz": "Ixx"}
IBEAM = {"A": "Area", "Asy": "Asx", "Asz": "Asy", "J": "J0", "Iy": "Ixx", "Iz": "Iyy"}
PROPERTIES = ("Area", "Asx", "Asy", "Ixx", "Iyy", "J0", "Sx", "Sy", "C")

# The four frames below are static models.  The moments of inertia of the masses have no effect on them, so that these inputs
# are not used and no output depends on them.  The positions of bearings, generator and gearbox only select the nearest
# node: what moves the attachments, and has derivatives, are the coordinates of the nodes.


def tube_prop(s, Di, ti):
    L = s.max() - s.min()

    def equal_pts(xi):
        if len(xi) < len(s) and len(xi) == 2:
            x = np.interp((s - s.min()) / L, [0, 1], xi)
        elif len(xi) == len(s):
            x = xi
        else:
            raise ValueError("Unknown grid of input", str(xi))
        return x

    D = equal_pts(Di)
    t = equal_pts(ti)
    return Tube(nodal2sectional(D)[0], nodal2sectional(t)[0])


def section_derivatives(shape, *sizes):
    """Derivatives of the properties of a Tube or an IBeam, {property: [with respect to each of the sizes]}.

    They are from the complex step method, which costs little for these formulas and follows changes of the cross sections.
    """
    out = {name: [] for name in PROPERTIES}
    for i in range(len(sizes)):
        section = shape(*(x + 1j * STEP if i == j else x for j, x in enumerate(sizes)))
        for name in PROPERTIES:
            out[name].append(np.imag(getattr(section, name)) / STEP)
    return out


def tube_derivatives(s, Di, ti, names, flip=False):
    """Derivatives of the properties of tube_prop(s, Di, ti), {input: {property: array (elements, size of the input)}}.

    names has the inputs for s, Di and ti.  With flip Di and ti are the inputs in reverse order.
    """
    n = len(s)
    unit = np.eye(n)
    mean = 0.5 * (unit[:-1] + unit[1:])
    if len(Di) == n:
        weight, dx = unit, np.zeros((n, n))
    else:
        first, last = unit[np.argmin(s)], unit[np.argmax(s)]
        L = s.max() - s.min()
        x = (s - s.min()) / L
        weight, dx = np.c_[1.0 - x, x], (unit - first - np.outer(x, last - first)) / L
    d = section_derivatives(Tube, mean @ weight @ Di, mean @ weight @ ti)
    dsize = mean @ (weight[:, ::-1] if flip else weight)
    out = {name: {} for name in names}
    for k, (by_D, by_t) in d.items():
        by_D, by_t = by_D[:, np.newaxis], by_t[:, np.newaxis]
        out[names[0]][k] = (by_D * (Di[-1] - Di[0]) + by_t * (ti[-1] - ti[0])) * (mean @ dx)
        out[names[1]][k], out[names[2]][k] = by_D * dsize, by_t * dsize
    return out


def section_array(section, columns, n, E, G, rho):
    """Section array of gradframe for n elements."""
    ones = np.ones(n)
    return np.stack([getattr(section, v) * ones for v in columns.values()] + [E * ones, G * ones, rho * ones], axis=1)


def link_sections(links, elements, columns, dsection, material):
    """Dependence of the sections of some elements on the inputs of dsection, and on those for E, G and density."""
    for wrt, d in dsection.items():
        for column, name in columns.items():
            links.add("section", (elements[:, np.newaxis], SECTION[column]), wrt, np.arange(d[name].shape[1]), d[name])
    for column, wrt in zip(("E", "G", "rho"), material):
        links.add("section", (elements, SECTION[column]), wrt, 0)


def tilt_gravity(tilt, upwind):
    """Gravity in the axes of a shaft whose hub end is raised by an angle in degrees, and its derivative."""
    R, dR = tilt_rotation(tilt, upwind)
    down = np.array([0.0, 0.0, -gravity])
    return down @ R, down @ dR


def tilt_rotation(tilt, upwind):
    """Matrix that rotates vectors from the axes of the tilted shaft to those of the tower top, and its derivative.

    The x-axis of the shaft points downwind, as that of the hub loads of CCBlade.  The hub is at the high end of the shaft, so
    the x-axis goes down for an upwind rotor, and up for a downwind rotor.
    """
    sign = -1.0 if upwind else 1.0
    angle = np.deg2rad(tilt)
    c, s = np.cos(angle), sign * np.sin(angle)
    R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    dc, ds = -np.sin(angle), sign * np.cos(angle)
    return R, np.deg2rad(np.array([[dc, 0.0, -ds], [0.0, 0.0, 0.0], [ds, 0.0, dc]]))


def safety_factor(modeling_options):
    return np.prod([np.scalar(modeling_options[k]) for k in ("gamma_f", "gamma_m", "gamma_n")])


class FrameDerivatives:
    """Derivatives of the displacements, reactions and forces at the element ends, zero for inputs that do not act on them."""

    def __init__(self, links, inputs, n_dlcs):
        self.size = {k: inputs[k].size for k in inputs}
        self.shape = {"disp": links.model.n_nodes, "reactions": links.model.n_nodes, "end_forces": links.model.n_elem}
        self.J = links.jacobian(["case{}.{}".format(k, v) for k in range(n_dlcs) for v in self.shape], self.size)

    def __call__(self, case, wrt):
        out = []
        for name, n in self.shape.items():
            J = self.J.get(("case{}.{}".format(case, name), wrt), np.zeros((n * (12 if name == "end_forces" else 6), self.size[wrt])))
            out.append(J.reshape(n, -1, self.size[wrt]))
        return out


def length_derivative(v, dv):
    """Derivative of the length of vectors v, with shape (..., 2 or 3), from those of their components (..., 2 or 3, size)."""
    length = np.sqrt(np.sum(v**2, axis=-1, keepdims=True))
    return np.einsum("...i,...ij->...j", v / np.where(length > 0.0, length, 1.0), dv)


def axis_angle(disp, axis=(1.0, 0.0, 0.0)):
    """Angle by which the axis of the shaft tilts, from displacements (..., 6): the rotation without that about the axis."""
    turn, axis = disp[..., 3:], np.asarray(axis)
    return np.sqrt(np.sum((turn - (turn @ axis)[..., np.newaxis] * axis) ** 2, axis=-1))


def axis_angle_derivative(disp, ddisp, axis=(1.0, 0.0, 0.0), daxis=None):
    """Derivative of axis_angle for one node, from those of its displacements (6, size) and of the axis (3,)."""
    turn, axis = disp[3:], np.asarray(axis)
    across = turn - (turn @ axis) * axis
    length = np.sqrt(np.sum(across**2))
    unit = across / (length if length > 0.0 else 1.0)
    d = unit @ ddisp[3:]
    return d if daxis is None else d - (turn @ axis) * (unit @ daxis)


def tube_stress(forces, tube):
    """Axial and shear stress, and bending moment, at the second ends of tubes from the end forces of gradframe."""
    f = forces[:, 6:]
    F = np.sqrt(f[:, 1] ** 2 + f[:, 2] ** 2)
    M = np.sqrt(f[:, 4] ** 2 + f[:, 5] ** 2)
    return np.abs(f[:, 0]) / tube.Area + M / tube.S, 2.0 * F / tube.Asx + np.abs(f[:, 3]) / tube.C, M


def tube_stress_derivatives(forces, dforces, tube, dtube):
    """Derivatives of tube_stress; dtube has those of the properties for one input, or is empty."""
    f, df = forces[:, 6:], dforces[:, 6:]
    dF, dM = length_derivative(f[:, 1:3], df[:, 1:3]), length_derivative(f[:, 4:], df[:, 4:])
    A, As, S, C = (v[:, np.newaxis] for v in (tube.Area, tube.Asx, tube.S, tube.C))
    dA, dAs, dS, dC = (dtube.get(k, 0.0) for k in ("Area", "Asx", "Sx", "C"))
    F, M = (np.sqrt(np.sum(v**2, axis=1, keepdims=True)) for v in (f[:, 1:3], f[:, 4:]))
    N, T = f[:, 0:1], f[:, 3:4]
    axial = np.sign(N) * df[:, 0] / A + dM / S - np.abs(N) / A**2 * dA - M / S**2 * dS
    shear = 2.0 * dF / As + np.sign(T) * df[:, 3] / C - 2.0 * F / As**2 * dAs - np.abs(T) / C**2 * dC
    return axial, shear, dM


def von_mises_derivative(utilization, axial, hoop, shear, daxial, dhoop, dshear, gamma, sigma_y):
    """Derivative of TubevonMisesStressUtilization from those of the stresses, arrays (elements, size)."""
    factor = (gamma / sigma_y) ** 2 / np.where(utilization > 0.0, 2.0 * utilization, 1.0)
    a, h, s = (v[:, np.newaxis] for v in (factor * (2 * axial - hoop), factor * (2 * hoop - axial), factor * 6 * shear))
    return a * daxial + h * dhoop + s * dshear


def torsion_spring(s, tube, G):
    """Stiffness of a shaft in torsion."""
    return 1.0 / np.sum(np.diff(s) / (G * tube.J0))


def torsion_spring_partials(partials, shaft, inputs, tube, dtube):
    """Derivatives of torsion_spring for the shaft lss or hss."""
    of, s, G = shaft + "_spring_constant", inputs["s_" + shaft], inputs[shaft + "_G"][0]
    k = torsion_spring(s, tube, G)
    for wrt, d in dtube.items():
        dk = k**2 / G * (np.diff(s) / tube.J0**2) @ d["J0"]
        if wrt == "s_" + shaft:
            dk = dk - k**2 / G * (1.0 / tube.J0) @ np.diff(np.eye(len(s)), axis=0)
        partials[of, wrt] = dk
    partials[of, shaft + "_G"] = k / G


class Hub_Rotor_LSS_Frame(ExplicitComponent):
    """
    Run structural analysis of hub system with the generator rotor and main (LSS) shaft.

    Parameters
    ----------
    tilt : float, [deg]
        Shaft tilt
    s_lss : numpy array[5], [m]
        Discretized s-coordinates along drivetrain, measured from bedplate (direct) or tower center (geared)
    lss_diameter : numpy array[2], [m]
        LSS outer diameter from hub to bearing 2
    lss_wall_thickness : numpy array[2], [m]
        LSS wall thickness
    hub_system_mass : float, [kg]
        Hub system mass
    hub_system_cm : float, [m]
        Hub system center of mass distance from hub flange
    hub_system_I : numpy array[6], [kg*m**2]
        Hub system moment of inertia
    F_aero_hub : numpy array[3, n_dlcs], [N]
        Aero-only force vector applied to the hub
    M_aero_hub : numpy array[3, n_dlcs], [N*m]
        Aero-only moment vector applied to the hub
    blades_mass : float, [kg]
        Mass of all blades
    blades_cm : float, [m]
        Center of mass of all blades along the shaft, from the hub center
    hub_diameter : float, [m]
        Hub diameter; its center is where the aero loads act
    s_mb1 : float, [m]
        Bearing 1 s-coordinate along drivetrain, measured from bedplate (direct) or tower center (geared)
    s_mb2 : float, [m]
        Bearing 2 s-coordinate along drivetrain, measured from bedplate (direct) or tower center (geared)
    s_rotor : float, [m]
        Generator rotor attachment to lss s-coordinate measured from bedplate (direct) or tower center (geared)
    generator_rotor_mass : float, [kg]
        Generator rotor mass
    generator_rotor_I : numpy array[3], [kg*m**2]
        Generator rotor moment of inertia (measured about its cm)
    gearbox_mass : float, [kg]
        Gearbox rotor mass
    gearbox_I : numpy array[3], [kg*m**2]
        Gearbox moment of inertia (measured about its cm)
    lss_E : float, [Pa]
        modulus of elasticity
    lss_G : float, [Pa]
        shear modulus
    lss_rho : float, [kg/m**3]
        material density
    lss_Xy : float, [Pa]
        yield stress

    Returns
    -------
    lss_spring_constant : float, [N*m/rad]
        Equivalent spring constant for the low speed shaft froom T=(G*J/L)*theta
    torq_deflection : float, [m]
        Maximum deflection distance at rotor (direct) or gearbox (geared) attachment
    torq_angle : float, [rad]
        Maximum angle by which the axis of the shaft tilts at the rotor (direct) or gearbox (geared) attachment
    torq_axial_stress : numpy array[5, n_dlcs], [Pa]
        Axial stress in Curved_beam structure
    torq_shear_stress : numpy array[5, n_dlcs], [Pa]
        Shear stress in Curved_beam structure
    torq_bending_stress : numpy array[5, n_dlcs], [Pa]
        Hoop stress in Curved_beam structure calculated with Roarks formulae
    constr_lss_vonmises : numpy array[5, n_dlcs]
        Sigma_y/Von_Mises
    F_mb1 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 1 in hub c.s.
    F_mb2 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 2 in hub c.s.
    F_torq : numpy array[3, n_dlcs], [N]
        Force vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.
    M_mb1 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 1 in hub c.s.
    M_mb2 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 2 in hub c.s.
    M_torq : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.
    lss_axial_load2stress : numpy array[nFull-1,6], [m**2]
        Linear conversion factors between loads [Fx-z; Mx-z] and axial stress
    lss_shear_load2stress : numpy array[nFull-1,6], [m**2]
        Linear conversion factors between loads [Fx-z; Mx-z] and shear stress

    """

    def initialize(self):
        self.options.declare("n_dlcs")
        self.options.declare("direct_drive", default=True)
        self.options.declare("modeling_options")

    def setup(self):
        n_dlcs = self.options["n_dlcs"]

        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("s_lss", val=np.zeros(5), units="m")
        self.add_input("lss_diameter", val=np.zeros(2), units="m")
        self.add_input("lss_wall_thickness", val=np.zeros(2), units="m")
        self.add_input("hub_system_mass", 0.0, units="kg")
        self.add_input("hub_system_cm", 0.0, units="m")
        self.add_input("hub_system_I", np.zeros(6), units="kg*m**2")
        self.add_input("F_aero_hub", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("M_aero_hub", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("blades_mass", 0.0, units="kg")
        self.add_input("blades_cm", 0.0, units="m")
        self.add_input("hub_diameter", 0.0, units="m")
        self.add_input("blades_I", np.zeros(6), units="kg*m**2")
        self.add_input("s_mb1", val=0.0, units="m")
        self.add_input("s_mb2", val=0.0, units="m")
        self.add_input("s_rotor", val=0.0, units="m")
        self.add_input("generator_rotor_mass", val=0.0, units="kg")
        self.add_input("generator_rotor_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("gearbox_mass", val=0.0, units="kg")
        self.add_input("gearbox_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("brake_mass", val=0.0, units="kg")
        self.add_input("brake_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("carrier_mass", val=0.0, units="kg")
        self.add_input("carrier_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("lss_E", val=0.0, units="Pa")
        self.add_input("lss_G", val=0.0, units="Pa")
        self.add_input("lss_rho", val=0.0, units="kg/m**3")
        self.add_input("lss_Xy", val=0.0, units="Pa")

        self.add_input("shaft_deflection_allowable", val=1.0, units="m")
        self.add_input("shaft_angle_allowable", val=1.0, units="rad")

        self.add_output("lss_spring_constant", 0.0, units="N*m/rad")
        self.add_output("torq_deflection", val=0.0, units="m")
        self.add_output("torq_angle", val=0.0, units="rad")
        self.add_output("lss_axial_stress", np.zeros((4, n_dlcs)), units="Pa")
        self.add_output("lss_shear_stress", np.zeros((4, n_dlcs)), units="Pa")
        self.add_output("constr_lss_vonmises", np.zeros((4, n_dlcs)))
        self.add_output("F_mb1", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("F_mb2", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("F_torq", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("M_mb1", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_output("M_mb2", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_output("M_torq", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_output("lss_axial_load2stress", val=np.zeros(6), units="m**2")
        self.add_output("lss_shear_load2stress", val=np.zeros(6), units="m**2")
        self.add_output("constr_shaft_deflection", 0.0)
        self.add_output("constr_shaft_angle", 0.0)

    def setup_partials(self):
        direct = self.options["direct_drive"]
        shaft = ["s_lss", "lss_diameter", "lss_wall_thickness"]
        self.masses = ["generator_rotor_mass", "brake_mass"] if direct else ["gearbox_mass", "carrier_mass"]
        self.frame_inputs = shaft + self.masses + [
            "tilt", "hub_system_mass", "hub_system_cm", "blades_mass", "blades_cm", "hub_diameter", "F_aero_hub", "M_aero_hub",
            "lss_E", "lss_G", "lss_rho",
        ]  # fmt: skip
        frame_outputs = [
            "torq_deflection", "torq_angle", "constr_shaft_deflection", "constr_shaft_angle", "lss_axial_stress",
            "lss_shear_stress", "constr_lss_vonmises", "F_mb1", "F_mb2", "F_torq", "M_mb1", "M_mb2", "M_torq",
        ]  # fmt: skip
        self.declare_partials(frame_outputs, self.frame_inputs)
        self.declare_partials("constr_lss_vonmises", "lss_Xy")
        self.declare_partials("constr_shaft_deflection", "shaft_deflection_allowable")
        self.declare_partials("constr_shaft_angle", "shaft_angle_allowable")
        self.declare_partials("lss_spring_constant", shaft + ["lss_G"])
        self.declare_partials(["lss_axial_load2stress", "lss_shear_load2stress"], shaft)

    def model(self, inputs, upwind):
        """The model of gradframe, the cross sections, and the nodes of the bearings, torque reaction and brake or carrier."""
        Cup = -1.0 if upwind else 1.0
        n_dlcs = self.options["n_dlcs"]
        s_lss = inputs["s_lss"]
        n = len(s_lss)
        xyz = np.zeros((n, 3))
        xyz[:, 0] = Cup * s_lss
        i1 = find_nearest(s_lss, inputs["s_mb1"][0])
        i2 = find_nearest(s_lss, inputs["s_mb2"][0])
        iadd = 1

        # Differences between direct and geared
        if self.options["direct_drive"]:
            itorq = find_nearest(s_lss, inputs["s_rotor"][0])
            m_torq = inputs["generator_rotor_mass"][0]
            m_add = inputs["brake_mass"][0]
        else:
            itorq = 0
            m_add = inputs["carrier_mass"][0]
            m_torq = inputs["gearbox_mass"][0] - m_add

        # s_lss goes from gearbox/tower to hub, lss_diameter and lss_wall_thickness start at hub and go to gearbox
        tube = tube_prop(s_lss, np.flip(inputs["lss_diameter"]), np.flip(inputs["lss_wall_thickness"]))
        section = section_array(tube, TUBE, n - 1, *(inputs[k][0] for k in ("lss_E", "lss_G", "lss_rho")))

        m_hub, m_blades = inputs["hub_system_mass"][0], inputs["blades_mass"][0]
        m_blades_hub = m_blades + m_hub + 1e-10
        masses = np.zeros((3, 10))
        masses[:, 0] = np.array([m_blades_hub, m_torq, m_add])
        # The last node is the hub flange, and the blades and the aero loads are relative to the hub center
        r_hub = 0.5 * inputs["hub_diameter"][0]
        masses[0, 1] = Cup * (m_blades * (r_hub + inputs["blades_cm"][0]) + m_hub * inputs["hub_system_cm"][0]) / m_blades_hub

        cases = []
        for k in range(n_dlcs):
            force = np.zeros((n, 6))
            F = inputs["F_aero_hub"][:, k]
            force[-1, :3], force[-1, 3:] = F, inputs["M_aero_hub"][:, k] + Cup * r_hub * np.array([0.0, -F[2], F[1]])
            cases.append(dict(gravity=tilt_gravity(inputs["tilt"][0], upwind)[0], node_force=force))

        # Upwind bearing restricts translation, downwind bearing carries moments, and the stator absorbs the torque
        model = frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, {i1: [0, 1, 2], i2: [4, 5], itorq: [3]},
            masses=([n - 1, itorq, iadd], masses), cases=cases, geometric=True,
        )  # fmt: skip
        return model, tube, (i1, i2, itorq)

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        model, tube, (i1, i2, itorq) = self.model(inputs, discrete_inputs["upwind"])
        states = [model.static(k) for k in range(n_dlcs)]

        outputs["lss_spring_constant"] = torsion_spring(inputs["s_lss"], tube, inputs["lss_G"][0])

        # Forces and moments in the attachments
        for name, node in (("mb1", i1), ("mb2", i2), ("torq", itorq)):
            outputs["F_" + name] = -np.stack([s.reactions[node, :3] for s in states], axis=1)
            outputs["M_" + name] = -np.stack([s.reactions[node, 3:] for s in states], axis=1)

        # Deflections and rotations at the torque attachment
        deflection = np.array([np.sqrt(np.sum(s.disp[itorq, :3] ** 2)) for s in states])
        angle = np.array([axis_angle(s.disp[itorq]) for s in states])
        outputs["torq_deflection"] = deflection.max()
        outputs["torq_angle"] = angle.max()
        outputs["constr_shaft_deflection"] = gamma * deflection.max() / inputs["shaft_deflection_allowable"][0]
        outputs["constr_shaft_angle"] = gamma * angle.max() / inputs["shaft_angle_allowable"][0]

        # Stresses, one per element
        axial, shear, _ = (np.stack(v, axis=1) for v in zip(*(tube_stress(s.end_forces, tube) for s in states)))
        outputs["lss_axial_stress"], outputs["lss_shear_stress"] = axial, shear
        outputs["constr_lss_vonmises"] = TubevonMisesStressUtilization(axial, 0.0, shear, gamma, inputs["lss_Xy"][0])

        # Load->stress conversion for fatigue
        try: # Numpy v1/2 clash
            cross_section_xy = 2.0 * np.trapezoid(inputs["lss_wall_thickness"], inputs["s_lss"])
        except AttributeError:
            cross_section_xy = 2.0 * np.trapz(inputs["lss_wall_thickness"], inputs["s_lss"])
        ax_load2stress = np.zeros(6)
        ax_load2stress[0] = 1.0 / tube.Area[0]
        ax_load2stress[1:3] = 1.0 / cross_section_xy
        ax_load2stress[4:] = 1.0 / tube.S[0]
        sh_load2stress = np.zeros(6)
        sh_load2stress[1:3] = 1.0 / tube.Asx[0]
        sh_load2stress[3] = 1.0 / tube.C[0]
        outputs["lss_axial_load2stress"] = ax_load2stress
        outputs["lss_shear_load2stress"] = sh_load2stress

    def links(self, model, inputs, upwind, dtube):
        """How the arrays of the model depend on the inputs."""
        Cup = -1.0 if upwind else 1.0
        n_dlcs = self.options["n_dlcs"]
        n = len(inputs["s_lss"])
        links = Links(model)
        links.add("xyz", (np.arange(n), 0), "s_lss", np.arange(n), Cup)
        link_sections(links, np.arange(n - 1), TUBE, dtube, ("lss_E", "lss_G", "lss_rho"))

        m_hub, m_blades = inputs["hub_system_mass"][0], inputs["blades_mass"][0]
        r_hub = 0.5 * inputs["hub_diameter"][0]
        cm_hub, cm_blades = Cup * inputs["hub_system_cm"][0], Cup * (r_hub + inputs["blades_cm"][0])
        m = m_blades + m_hub + 1e-10
        cm = (m_blades * cm_blades + m_hub * cm_hub) / m
        for name, mi, cmi in (("hub_system", m_hub, cm_hub), ("blades", m_blades, cm_blades)):
            links.add("point_mass", (0, np.arange(2)), name + "_mass", 0, np.array([1.0, (cmi - cm) / m]))
            links.add("point_mass", (0, 1), name + "_cm", 0, Cup * mi / m)
        links.add("point_mass", (0, 1), "hub_diameter", 0, 0.5 * Cup * m_blades / m)
        links.add("point_mass", (1, 0), self.masses[0], 0)
        links.add("point_mass", (2, 0), self.masses[1], 0)
        if not self.options["direct_drive"]:  # the mass of the carrier is a part of the gearbox mass
            links.add("point_mass", (1, 0), "carrier_mass", 0, -1.0)

        for k in range(n_dlcs):
            case = "case{}.".format(k)
            links.add(case + "gravity", (np.arange(3),), "tilt", 0, tilt_gravity(inputs["tilt"][0], upwind)[1])
            links.add(case + "node_force", (-1, np.arange(3)), "F_aero_hub", np.arange(3) * n_dlcs + k)
            links.add(case + "node_force", (-1, np.arange(3, 6)), "M_aero_hub", np.arange(3) * n_dlcs + k)
            lever, F = Cup * np.array([-1.0, 1.0]), inputs["F_aero_hub"][[2, 1], k]
            links.add(case + "node_force", (-1, np.array([4, 5])), "F_aero_hub", np.array([2, 1]) * n_dlcs + k, r_hub * lever)
            links.add(case + "node_force", (-1, np.array([4, 5])), "hub_diameter", 0, 0.5 * lever * F)
        return links

    def compute_partials(self, inputs, partials, discrete_inputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        upwind = discrete_inputs["upwind"]
        s, D, t = inputs["s_lss"], inputs["lss_diameter"], inputs["lss_wall_thickness"]
        sigma_y = inputs["lss_Xy"][0]
        limits = inputs["shaft_deflection_allowable"][0], inputs["shaft_angle_allowable"][0]

        model, tube, (i1, i2, itorq) = self.model(inputs, upwind)
        states = [model.static(k) for k in range(n_dlcs)]
        dtube = tube_derivatives(s, np.flip(D), np.flip(t), ("s_lss", "lss_diameter", "lss_wall_thickness"), flip=True)
        dframe = FrameDerivatives(self.links(model, inputs, upwind, dtube), inputs, n_dlcs)

        deflection = np.array([np.sqrt(np.sum(v.disp[itorq, :3] ** 2)) for v in states])
        angle = np.array([axis_angle(v.disp[itorq]) for v in states])
        for k, static in enumerate(states):
            axial, shear, _ = tube_stress(static.end_forces, tube)
            hoop = np.zeros(len(axial))
            utilization = TubevonMisesStressUtilization(axial, hoop, shear, gamma, sigma_y)
            partials["constr_lss_vonmises", "lss_Xy"][k::n_dlcs, 0] = -utilization / sigma_y
            for wrt in self.frame_inputs:
                du, dr, df = dframe(k, wrt)
                for name, node in (("mb1", i1), ("mb2", i2), ("torq", itorq)):
                    partials["F_" + name, wrt][k::n_dlcs] = -dr[node, :3]
                    partials["M_" + name, wrt][k::n_dlcs] = -dr[node, 3:]
                daxial, dshear, _ = tube_stress_derivatives(static.end_forces, df, tube, dtube.get(wrt, {}))
                partials["lss_axial_stress", wrt][k::n_dlcs] = daxial
                partials["lss_shear_stress", wrt][k::n_dlcs] = dshear
                partials["constr_lss_vonmises", wrt][k::n_dlcs] = von_mises_derivative(
                    utilization, axial, hoop, shear, daxial, 0.0, dshear, gamma, sigma_y
                )
                if k == np.argmax(deflection):
                    d = length_derivative(static.disp[itorq, :3], du[itorq, :3])
                    partials["torq_deflection", wrt], partials["constr_shaft_deflection", wrt] = d, gamma * d / limits[0]
                if k == np.argmax(angle):
                    d = axis_angle_derivative(static.disp[itorq], du[itorq])
                    partials["torq_angle", wrt], partials["constr_shaft_angle", wrt] = d, gamma * d / limits[1]
        partials["constr_shaft_deflection", "shaft_deflection_allowable"] = -gamma * deflection.max() / limits[0] ** 2
        partials["constr_shaft_angle", "shaft_angle_allowable"] = -gamma * angle.max() / limits[1] ** 2

        torsion_spring_partials(partials, "lss", inputs, tube, dtube)

        for wrt, d in dtube.items():
            ax, sh = np.zeros((6, inputs[wrt].size)), np.zeros((6, inputs[wrt].size))
            ax[0] = -d["Area"][0] / tube.Area[0] ** 2
            ax[4:] = -d["Sx"][0] / tube.S[0] ** 2
            sh[1:3] = -d["Asx"][0] / tube.Asx[0] ** 2
            sh[3] = -d["C"][0] / tube.C[0] ** 2
            partials["lss_axial_load2stress", wrt], partials["lss_shear_load2stress", wrt] = ax, sh
        area = np.sum(t) * (s[-1] - s[0])  # twice the integral of the thickness
        partials["lss_axial_load2stress", "lss_wall_thickness"][1:3] = -(s[-1] - s[0]) / area**2
        partials["lss_axial_load2stress", "s_lss"][1:3] = -np.sum(t) / area**2 * (np.eye(len(s))[-1] - np.eye(len(s))[0])


class HSS_Frame(ExplicitComponent):
    """
    Run structural analysis of high speed shaft (HSS) between gearbox and generator (only for geared configurations).

    Parameters
    ----------
    tilt : float, [deg]
        Shaft tilt
    s_hss : numpy array[3], [m]
        Discretized s-coordinates along drivetrain, measured from bedplate (direct) or tower center (geared)
    hss_diameter : numpy array[2], [m]
        Lss discretized diameter values at coordinates
    hss_wall_thickness : numpy array[2], [m]
        Lss discretized thickness values at coordinates
    M_aero_hub : numpy array[3, n_dlcs], [N*m]
        Aero-only moment vector applied to the hub
    m_generator : float, [kg]
        Gearbox rotor mass
    cm_generator : float, [kg]
        Gearbox center of mass (measured from tower center)
    I_generator : numpy array[3], [kg*m**2]
        Gearbox moment of inertia (measured about its cm)
    hss_E : float, [Pa]
        modulus of elasticity
    hss_G : float, [Pa]
        shear modulus
    hss_rho : float, [kg/m**3]
        material density
    hss_Xy : float, [Pa]
        yield stress

    Returns
    -------
    hss_spring_constant : float, [N*m/rad]
        Equivalent spring constant for the high speed shaft froom T=(G*J/L)*theta
    hss_axial_stress : numpy array[5, n_dlcs], [Pa]
        Axial stress in Curved_beam structure
    hss_shear_stress : numpy array[5, n_dlcs], [Pa]
        Shear stress in Curved_beam structure
    hss_bending_stress : numpy array[5, n_dlcs], [Pa]
        Hoop stress in Curved_beam structure calculated with Roarks formulae
    constr_hss_vonmises : numpy array[5, n_dlcs]
        Sigma_y/Von_Mises
    F_generator : numpy array[3, n_dlcs], [N]
        Force vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.
    M_generator : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.

    """

    def initialize(self):
        self.options.declare("n_dlcs")
        self.options.declare("modeling_options")

    def setup(self):
        n_dlcs = self.options["n_dlcs"]

        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("s_hss", val=np.zeros(3), units="m")
        self.add_input("hss_diameter", val=np.zeros(2), units="m")
        self.add_input("hss_wall_thickness", val=np.zeros(2), units="m")
        self.add_input("M_aero_hub", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("gear_ratio", val=1.0)
        self.add_input("s_generator", val=0.0, units="m")
        self.add_input("generator_mass", val=0.0, units="kg")
        self.add_input("generator_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("brake_mass", val=0.0, units="kg")
        self.add_input("brake_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("hss_E", val=0.0, units="Pa")
        self.add_input("hss_G", val=0.0, units="Pa")
        self.add_input("hss_rho", val=0.0, units="kg/m**3")
        self.add_input("hss_Xy", val=0.0, units="Pa")

        self.add_output("hss_spring_constant", 0.0, units="N*m/rad")
        self.add_output("hss_axial_stress", np.zeros((2, n_dlcs)), units="Pa")
        self.add_output("hss_shear_stress", np.zeros((2, n_dlcs)), units="Pa")
        self.add_output("hss_bending_stress", np.zeros((2, n_dlcs)), units="Pa")
        self.add_output("constr_hss_vonmises", np.zeros((2, n_dlcs)))
        self.add_output("F_generator", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("M_generator", val=np.zeros((3, n_dlcs)), units="N*m")

    def setup_partials(self):
        shaft = ["s_hss", "hss_diameter", "hss_wall_thickness"]
        self.frame_inputs = shaft + [
            "tilt", "M_aero_hub", "gear_ratio", "s_generator", "generator_mass", "brake_mass", "hss_E", "hss_G", "hss_rho",
        ]  # fmt: skip
        frame_outputs = ["hss_axial_stress", "hss_shear_stress", "constr_hss_vonmises", "F_generator", "M_generator"]
        self.declare_partials(frame_outputs, self.frame_inputs)
        self.declare_partials("constr_hss_vonmises", "hss_Xy")
        self.declare_partials("hss_spring_constant", shaft + ["hss_G"])

    def model(self, inputs, upwind):
        """The model of gradframe and the cross sections."""
        s_hss = inputs["s_hss"]
        n = len(s_hss)
        xyz = np.zeros((n, 3))
        Cup = -1.0 if upwind else 1.0
        xyz[:, 0] = Cup * s_hss

        tube = tube_prop(s_hss, np.flip(inputs["hss_diameter"]), np.flip(inputs["hss_wall_thickness"]))
        section = section_array(tube, TUBE, n - 1, *(inputs[k][0] for k in ("hss_E", "hss_G", "hss_rho")))

        # Brake and generator
        masses = np.zeros((2, 10))
        masses[:, 0] = np.array([inputs["brake_mass"][0], inputs["generator_mass"][0]])
        masses[1, 1] = Cup * (inputs["s_generator"][0] - s_hss[0])

        cases = []
        for k in range(self.options["n_dlcs"]):
            force = np.zeros((n, 6))
            force[-1, 3] = inputs["M_aero_hub"][0, k] / inputs["gear_ratio"][0]
            cases.append(dict(gravity=tilt_gravity(inputs["tilt"][0], upwind)[0], node_force=force))

        # Fixed at the generator attachment
        model = frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, {0: "all"}, masses=([1, 0], masses),
            cases=cases, geometric=True,
        )  # fmt: skip
        return model, tube

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        model, tube = self.model(inputs, discrete_inputs["upwind"])
        states = [model.static(k) for k in range(n_dlcs)]

        outputs["hss_spring_constant"] = torsion_spring(inputs["s_hss"], tube, inputs["hss_G"][0])
        outputs["F_generator"] = -np.stack([s.reactions[0, :3] for s in states], axis=1)
        outputs["M_generator"] = -np.stack([s.reactions[0, 3:] for s in states], axis=1)

        # Stresses, one per element
        axial, shear, _ = (np.stack(v, axis=1) for v in zip(*(tube_stress(s.end_forces, tube) for s in states)))
        outputs["hss_axial_stress"], outputs["hss_shear_stress"] = axial, shear
        outputs["hss_bending_stress"] = np.zeros(axial.shape)
        outputs["constr_hss_vonmises"] = TubevonMisesStressUtilization(axial, 0.0, shear, gamma, inputs["hss_Xy"][0])

    def links(self, model, inputs, upwind, dtube):
        """How the arrays of the model depend on the inputs."""
        n_dlcs = self.options["n_dlcs"]
        n = len(inputs["s_hss"])
        Cup = -1.0 if upwind else 1.0
        links = Links(model)
        links.add("xyz", (np.arange(n), 0), "s_hss", np.arange(n), Cup)
        link_sections(links, np.arange(n - 1), TUBE, dtube, ("hss_E", "hss_G", "hss_rho"))
        links.add("point_mass", (0, 0), "brake_mass", 0)
        links.add("point_mass", (1, 0), "generator_mass", 0)
        links.add("point_mass", (1, 1), "s_generator", 0, Cup)
        links.add("point_mass", (1, 1), "s_hss", 0, -Cup)
        ratio = inputs["gear_ratio"][0]
        for k in range(n_dlcs):
            case = "case{}.".format(k)
            links.add(case + "gravity", (np.arange(3),), "tilt", 0, tilt_gravity(inputs["tilt"][0], upwind)[1])
            links.add(case + "node_force", (-1, 3), "M_aero_hub", k, 1.0 / ratio)
            links.add(case + "node_force", (-1, 3), "gear_ratio", 0, -inputs["M_aero_hub"][0, k] / ratio**2)
        return links

    def compute_partials(self, inputs, partials, discrete_inputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        sigma_y = inputs["hss_Xy"][0]

        model, tube = self.model(inputs, discrete_inputs["upwind"])
        states = [model.static(k) for k in range(n_dlcs)]
        dtube = tube_derivatives(
            inputs["s_hss"], np.flip(inputs["hss_diameter"]), np.flip(inputs["hss_wall_thickness"]),
            ("s_hss", "hss_diameter", "hss_wall_thickness"), flip=True,
        )  # fmt: skip
        dframe = FrameDerivatives(self.links(model, inputs, discrete_inputs["upwind"], dtube), inputs, n_dlcs)

        for k, static in enumerate(states):
            axial, shear, _ = tube_stress(static.end_forces, tube)
            hoop = np.zeros(len(axial))
            utilization = TubevonMisesStressUtilization(axial, hoop, shear, gamma, sigma_y)
            partials["constr_hss_vonmises", "hss_Xy"][k::n_dlcs, 0] = -utilization / sigma_y
            for wrt in self.frame_inputs:
                _, dr, df = dframe(k, wrt)
                partials["F_generator", wrt][k::n_dlcs] = -dr[0, :3]
                partials["M_generator", wrt][k::n_dlcs] = -dr[0, 3:]
                daxial, dshear, _ = tube_stress_derivatives(static.end_forces, df, tube, dtube.get(wrt, {}))
                partials["hss_axial_stress", wrt][k::n_dlcs] = daxial
                partials["hss_shear_stress", wrt][k::n_dlcs] = dshear
                partials["constr_hss_vonmises", wrt][k::n_dlcs] = von_mises_derivative(
                    utilization, axial, hoop, shear, daxial, 0.0, dshear, gamma, sigma_y
                )

        torsion_spring_partials(partials, "hss", inputs, tube, dtube)


class Nose_Stator_Bedplate_Frame(ExplicitComponent):
    """
    Run structural analysis of nose/turret with the generator stator and bedplate

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    tilt : float, [deg]
        Lss tilt
    s_nose : numpy array[5], [m]
        Discretized s-coordinates along drivetrain, measured from bedplate
    nose_diameter : numpy array[2], [m]
        Nose outer diameter from bearing 1 to bedplate
    nose_wall_thickness : numpy array[2], [m]
        Nose wall thickness
    x_bedplate : numpy array[12], [m]
        Bedplate centerline x-coordinates
    z_bedplate : numpy array[12], [m]
        Bedplate centerline z-coordinates
    x_bedplate_inner : numpy array[12], [m]
        Bedplate lower curve x-coordinates
    z_bedplate_inner : numpy array[12], [m]
        Bedplate lower curve z-coordinates
    x_bedplate_outer : numpy array[12], [m]
        Bedplate outer curve x-coordinates
    z_bedplate_outer : numpy array[12], [m]
        Bedplate outer curve z-coordinates
    D_bedplate : numpy array[12], [m]
        Bedplate diameters
    t_bedplate : numpy array[12], [m]
        Bedplate wall thickness (mirrors input)
    s_mb1 : float, [m]
        Bearing 1 s-coordinate along drivetrain, measured from bedplate
    s_mb2 : float, [m]
        Bearing 2 s-coordinate along drivetrain, measured from bedplate
    mb1_mass : float, [kg]
        component mass
    mb1_I : numpy array[3], [kg*m**2]
        component I
    mb1_max_defl_ang : float, [rad]
        Maximum allowable deflection angle
    mb2_mass : float, [kg]
        component mass
    mb2_I : numpy array[3], [kg*m**2]
        component I
    mb2_max_defl_ang : float, [rad]
        Maximum allowable deflection angle
    s_stator : float, [m]
        Generator stator attachment to lss s-coordinate measured from bedplate
    generator_stator_mass : float, [kg]
        Generator stator mass
    generator_stator_I : numpy array[3], [kg*m**2]
        Generator stator moment of inertia (measured about cm)
    F_mb1 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 1 in hub c.s.
    F_mb2 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 2 in hub c.s.
    F_torq : numpy array[3, n_dlcs], [N]
        Force vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.
    M_mb1 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 1 in hub c.s.
    M_mb2 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 2 in hub c.s.
    M_torq : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to generator rotor (direct) or gearbox (geared) in hub c.s.
    other_mass : float, [kg]
        Mass of other nacelle components that rest on mainplate
    bedplate_E : float, [Pa]
        modulus of elasticity
    bedplate_G : float, [Pa]
        shear modulus
    bedplate_rho : float, [kg/m**3]
        material density
    bedplate_Xy : float, [Pa]
        yield stress

    Returns
    -------
    mb1_deflection : numpy array[n_dlcs], [m]
        Total deflection distance of bearing 1
    mb2_deflection : numpy array[n_dlcs], [m]
        Total deflection distance of bearing 2
    stator_deflection : float, [m]
        Maximum deflection distance at stator attachment
    mb1_angle : numpy array[n_dlcs], [rad]
        Angle by which the axis of the shaft tilts at bearing 1
    mb2_angle : numpy array[n_dlcs], [rad]
        Angle by which the axis of the shaft tilts at bearing 2
    stator_angle : float, [rad]
        Maximum angle by which the axis of the nose tilts at the stator attachment
    base_F : numpy array[3, n_dlcs], [N]
        Total reaction force at bedplate base in tower top coordinate system
    base_M : numpy array[3, n_dlcs], [N*m]
        Total reaction moment at bedplate base in tower top coordinate system
    bedplate_nose_axial_stress : numpy array[12+3, n_dlcs], [Pa]
        Axial stress in Curved_beam structure
    bedplate_nose_shear_stress : numpy array[12+3, n_dlcs], [Pa]
        Shear stress in Curved_beam structure
    bedplate_nose_bending_stress : numpy array[12+3, n_dlcs], [Pa]
        Hoop stress in Curved_beam structure calculated with Roarks formulae
    constr_bedplate_vonmises : numpy array[12+3, n_dlcs]
        Sigma_y/Von_Mises
    constr_mb1_defl : numpy array[n_dlcs]
        Angular deflection relative to limit of bearing 1 (should be <1)
    constr_mb2_defl : numpy array[n_dlcs]
        Angular deflection relative to limit of bearing 2 (should be <1)

    """

    def initialize(self):
        self.options.declare("n_dlcs")
        self.options.declare("modeling_options")

    def setup(self):
        n_dlcs = self.options["n_dlcs"]

        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("s_nose", val=np.zeros(5), units="m")
        self.add_input("nose_diameter", np.zeros(2), units="m")
        self.add_input("nose_wall_thickness", np.zeros(2), units="m")
        self.add_input("x_bedplate", val=np.zeros(12), units="m")
        self.add_input("z_bedplate", val=np.zeros(12), units="m")
        self.add_input("x_bedplate_inner", val=np.zeros(12), units="m")
        self.add_input("z_bedplate_inner", val=np.zeros(12), units="m")
        self.add_input("x_bedplate_outer", val=np.zeros(12), units="m")
        self.add_input("z_bedplate_outer", val=np.zeros(12), units="m")
        self.add_input("D_bedplate", val=np.zeros(12), units="m")
        self.add_input("t_bedplate", val=np.zeros(12), units="m")
        self.add_input("s_mb1", val=0.0, units="m")
        self.add_input("s_mb2", val=0.0, units="m")
        self.add_input("mb1_mass", 0.0, units="kg")
        self.add_input("mb1_I", np.zeros(3), units="kg*m**2")
        self.add_input("mb1_max_defl_ang", 0.0, units="rad")
        self.add_input("mb2_mass", 0.0, units="kg")
        self.add_input("mb2_I", np.zeros(3), units="kg*m**2")
        self.add_input("mb2_max_defl_ang", 0.0, units="rad")
        self.add_input("s_stator", val=0.0, units="m")
        self.add_input("generator_stator_mass", val=0.0, units="kg")
        self.add_input("generator_stator_I", val=np.zeros(3), units="kg*m**2")
        self.add_input("F_mb1", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("F_mb2", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("F_torq", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("M_mb1", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("M_mb2", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("M_torq", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("other_mass", val=0.0, units="kg")
        self.add_input("bedplate_E", val=0.0, units="Pa")
        self.add_input("bedplate_G", val=0.0, units="Pa")
        self.add_input("bedplate_rho", val=0.0, units="kg/m**3")
        self.add_input("bedplate_Xy", val=0.0, units="Pa")

        self.add_input("stator_deflection_allowable", val=1.0, units="m")
        self.add_input("stator_angle_allowable", val=1.0, units="rad")

        self.add_output("mb1_deflection", val=np.zeros(n_dlcs), units="m")
        self.add_output("mb2_deflection", val=np.zeros(n_dlcs), units="m")
        self.add_output("stator_deflection", val=0.0, units="m")
        self.add_output("mb1_angle", val=np.zeros(n_dlcs), units="rad")
        self.add_output("mb2_angle", val=np.zeros(n_dlcs), units="rad")
        self.add_output("stator_angle", val=0.0, units="rad")
        self.add_output("base_F", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("base_M", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_output("bedplate_nose_axial_stress", np.zeros((12 + 3, n_dlcs)), units="Pa")
        self.add_output("bedplate_nose_shear_stress", np.zeros((12 + 3, n_dlcs)), units="Pa")
        self.add_output("bedplate_nose_bending_stress", np.zeros((12 + 3, n_dlcs)), units="Pa")
        self.add_output("constr_bedplate_vonmises", np.zeros((12 + 3, n_dlcs)))
        self.add_output("constr_mb1_defl", val=np.zeros(n_dlcs))
        self.add_output("constr_mb2_defl", val=np.zeros(n_dlcs))
        self.add_output("constr_stator_deflection", 0.0)
        self.add_output("constr_stator_angle", 0.0)

    def setup_partials(self):
        sections = ["D_bedplate", "t_bedplate", "s_nose", "nose_diameter", "nose_wall_thickness"]
        self.frame_inputs = sections + [
            "tilt", "x_bedplate", "z_bedplate", "other_mass", "generator_stator_mass", "mb1_mass", "mb2_mass",
            "F_mb1", "F_mb2", "F_torq", "M_mb1", "M_mb2", "M_torq", "bedplate_E", "bedplate_G", "bedplate_rho",
        ]  # fmt: skip
        self.curve_inputs = ["x_bedplate_outer", "z_bedplate_outer"]  # only for the stress in the curved beam
        frame_outputs = [
            "mb1_deflection", "mb2_deflection", "stator_deflection", "mb1_angle", "mb2_angle", "stator_angle", "base_F", "base_M",
            "constr_mb1_defl", "constr_mb2_defl", "constr_stator_deflection", "constr_stator_angle",
            "bedplate_nose_axial_stress", "bedplate_nose_shear_stress",
        ]  # fmt: skip
        self.declare_partials(frame_outputs, self.frame_inputs)
        self.declare_partials(["bedplate_nose_bending_stress", "constr_bedplate_vonmises"], self.frame_inputs + self.curve_inputs)
        self.declare_partials("constr_bedplate_vonmises", "bedplate_Xy")
        n_dlcs = self.options["n_dlcs"]
        for i in "12":
            self.declare_partials(
                "constr_mb{}_defl".format(i), "mb{}_max_defl_ang".format(i), rows=np.arange(n_dlcs), cols=np.zeros(n_dlcs, dtype=int)
            )
        self.declare_partials("constr_stator_deflection", "stator_deflection_allowable")
        self.declare_partials("constr_stator_angle", "stator_angle_allowable")

    def model(self, inputs, upwind):
        """The model of gradframe, the cross sections, and the nodes of stator and bearings."""
        Cup = -1.0 if upwind else 1.0
        x_c, z_c, s_nose = inputs["x_bedplate"], inputs["z_bedplate"], inputs["s_nose"]
        tilt = np.deg2rad(inputs["tilt"][0])
        R = tilt_rotation(inputs["tilt"][0], upwind)[0]

        # All in the axes of the tower top, with the nose along the tilted shaft
        n = len(x_c) + len(s_nose) - 1  # First point duplicated with bedplate
        xyz = np.zeros((n, 3))
        xyz[:, 0] = np.r_[x_c, x_c[-1] + Cup * np.cos(tilt) * s_nose[1:]]
        xyz[:, 2] = np.r_[z_c, z_c[-1] + np.sin(tilt) * s_nose[1:]]
        istator, i1, i2 = (len(x_c) - 1 + find_nearest(s_nose, inputs[k][0]) for k in ("s_stator", "s_mb1", "s_mb2"))

        bed = tube_prop(x_c, inputs["D_bedplate"], inputs["t_bedplate"])
        nose = tube_prop(inputs["s_nose"], np.flip(inputs["nose_diameter"]), np.flip(inputs["nose_wall_thickness"]))
        tube = Tube(np.r_[bed.D, nose.D], np.r_[bed.t, nose.t])
        section = section_array(tube, TUBE, n - 1, *(inputs[k][0] for k in ("bedplate_E", "bedplate_G", "bedplate_rho")))

        # Misc nacelle components at the base, stator and bearings
        masses = np.zeros((4, 10))
        masses[:, 0] = np.array([inputs[k][0] for k in ("other_mass", "generator_stator_mass", "mb1_mass", "mb2_mass")])

        cases = []
        for k in range(self.options["n_dlcs"]):
            force = np.zeros((n, 6))
            for node, name in ((istator, "torq"), (i2, "mb2"), (i1, "mb1")):
                force[node, :3] += R @ inputs["F_" + name][:, k]
                force[node, 3:] += R @ inputs["M_" + name][:, k]
            cases.append(dict(gravity=np.array([0.0, 0.0, -gravity]), node_force=force))

        # Rigid base
        model = frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, {0: "all"}, masses=([0, istator, i1, i2], masses),
            cases=cases, geometric=True,
        )  # fmt: skip
        return model, tube, (istator, i1, i2)

    @staticmethod
    def tangent(R_c, r_bed_o):
        """Nodes where the outside of the tube touches the centre of curvature.

        This is the base if the layout limits the length of the bedplate to half of the tower diameter.  Both radii change
        together then, and the square root of the difference of their squares stays zero.
        """
        return np.abs(R_c**2 - r_bed_o**2) <= 1e-12 * r_bed_o**2

    def curved_beam(self, inputs):
        """Bending stress for a unit moment at the outside of the nodes of the bedplate, which is a curved beam."""
        # Need to compute neutral axis, so shift points such that bedplate top is at x=0
        x_c = inputs["x_bedplate"]
        R_c = np.sqrt((x_c - x_c[-1]) ** 2 + inputs["z_bedplate"] ** 2)
        Ro = np.sqrt((inputs["x_bedplate_outer"] - x_c[-1]) ** 2 + inputs["z_bedplate_outer"] ** 2)
        r_bed_o = 0.5 * inputs["D_bedplate"]
        r_bed_i = r_bed_o - inputs["t_bedplate"]
        A_bed = np.pi * (r_bed_o**2 - r_bed_i**2)

        # Radius of the neutral axis
        # http://faculty.fairfield.edu/wdornfeld/ME311/BasicStressEqns-DBWallace.pdf
        root_o = np.sqrt(np.where(self.tangent(R_c, r_bed_o), 0.0, R_c**2 - r_bed_o**2))
        R_n = A_bed / (2 * np.pi * (np.sqrt(R_c**2 - r_bed_i**2) - root_o))
        e_cn = R_c - R_n
        return (Ro - R_n) / (A_bed * e_cn * Ro)

    def curved_beam_derivatives(self, inputs):
        """Derivatives of curved_beam, {input: array (nodes, nodes)}."""
        x_c, z_c = inputs["x_bedplate"], inputs["z_bedplate"]
        x_o, z_o = inputs["x_bedplate_outer"] - x_c[-1], inputs["z_bedplate_outer"]
        x = x_c - x_c[-1]
        R_c, Ro = np.sqrt(x**2 + z_c**2), np.sqrt(x_o**2 + z_o**2)
        ro = 0.5 * inputs["D_bedplate"]
        ri = ro - inputs["t_bedplate"]
        A = np.pi * (ro**2 - ri**2)
        tangent = self.tangent(R_c, ro)
        a, b = np.sqrt(R_c**2 - ri**2), np.sqrt(np.where(tangent, 0.0, R_c**2 - ro**2))
        by_b = np.where(tangent, 0.0, 1.0 / np.where(tangent, 1.0, b))
        R_n = A / (2 * np.pi * (a - b))
        e = R_c - R_n
        g = (Ro - R_n) / (A * e * Ro)

        by_Rn = -1.0 / (Ro * A * e) + g / e
        by_A = by_Rn * R_n / A - g / A
        by_roots = -by_Rn * R_n / (a - b)  # with respect to a - b
        by_Rc = by_roots * R_c * (1.0 / a - by_b) - g / e
        by_Ro = R_n / (Ro**2 * A * e)
        by_ro = by_A * 2 * np.pi * ro + by_roots * ro * by_b
        by_ri = -by_A * 2 * np.pi * ri - by_roots * ri / a
        out = {
            "x_bedplate": np.diag(by_Rc * x / R_c),
            "z_bedplate": np.diag(by_Rc * z_c / R_c),
            "x_bedplate_outer": np.diag(by_Ro * x_o / Ro),
            "z_bedplate_outer": np.diag(by_Ro * z_o / Ro),
            "D_bedplate": np.diag(0.5 * (by_ro + by_ri)),
            "t_bedplate": np.diag(-by_ri),
        }
        out["x_bedplate"][:, -1] -= by_Rc * x / R_c + by_Ro * x_o / Ro
        return out

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        model, tube, (istator, i1, i2) = self.model(inputs, discrete_inputs["upwind"])
        states = [model.static(k) for k in range(n_dlcs)]

        # Deflections, and angles by which the axis tilts, at the bearings and the stator
        axis = tilt_rotation(inputs["tilt"][0], discrete_inputs["upwind"])[0][:, 0]
        deflection = {k: np.array([np.sqrt(np.sum(s.disp[i, :3] ** 2)) for s in states]) for k, i in (("1", i1), ("2", i2), ("s", istator))}
        angle = {k: np.array([axis_angle(s.disp[i], axis) for s in states]) for k, i in (("1", i1), ("2", i2), ("s", istator))}
        for k in "12":
            outputs["mb{}_deflection".format(k)] = deflection[k]
            outputs["mb{}_angle".format(k)] = angle[k]
            outputs["constr_mb{}_defl".format(k)] = angle[k] / inputs["mb{}_max_defl_ang".format(k)]
        outputs["stator_deflection"] = deflection["s"].max()
        outputs["stator_angle"] = angle["s"].max()
        outputs["constr_stator_deflection"] = gamma * deflection["s"].max() / inputs["stator_deflection_allowable"][0]
        outputs["constr_stator_angle"] = gamma * angle["s"].max() / inputs["stator_angle_allowable"][0]

        # Total forces and moments
        outputs["base_F"] = np.stack([-s.reactions[0, :3] for s in states], axis=1)
        outputs["base_M"] = np.stack([-s.reactions[0, 3:] for s in states], axis=1)

        # Stresses, one per element
        axial, shear, M = (np.stack(v, axis=1) for v in zip(*(tube_stress(s.end_forces, tube) for s in states)))
        factor = nodal2sectional(self.curved_beam(inputs))[0]
        bending = np.zeros(axial.shape)
        bending[: len(factor), :] = M[: len(factor), :] * factor[:, np.newaxis]
        outputs["bedplate_nose_axial_stress"], outputs["bedplate_nose_shear_stress"] = axial, shear
        outputs["bedplate_nose_bending_stress"] = bending
        outputs["constr_bedplate_vonmises"] = TubevonMisesStressUtilization(axial, bending, shear, gamma, inputs["bedplate_Xy"][0])

    def links(self, model, inputs, upwind, nodes, dtube):
        """How the arrays of the model depend on the inputs."""
        Cup = -1.0 if upwind else 1.0
        n_dlcs = self.options["n_dlcs"]
        istator, i1, i2 = nodes
        n_bed, n = len(inputs["x_bedplate"]), model.n_nodes
        bed, nose = np.arange(n_bed), np.arange(n_bed, n)
        links = Links(model)
        for i, name in ((0, "x_bedplate"), (2, "z_bedplate")):
            links.add("xyz", (bed, i), name, bed)
            links.add("xyz", (nose, i), name, n_bed - 1)
        tilt, s_nose = np.deg2rad(inputs["tilt"][0]), inputs["s_nose"][1:]
        R, dR = tilt_rotation(inputs["tilt"][0], upwind)
        for i, rate, by_tilt in ((0, Cup * np.cos(tilt), -Cup * np.sin(tilt)), (2, np.sin(tilt), np.cos(tilt))):
            links.add("xyz", (nose, i), "s_nose", np.arange(1, n - n_bed + 1), rate)
            links.add("xyz", (nose, i), "tilt", 0, np.deg2rad(by_tilt) * s_nose)
        link_sections(links, np.arange(n - 1), TUBE, dtube, ("bedplate_E", "bedplate_G", "bedplate_rho"))
        for i, name in enumerate(("other_mass", "generator_stator_mass", "mb1_mass", "mb2_mass")):
            links.add("point_mass", (i, 0), name, 0)
        for k in range(n_dlcs):
            case = "case{}.".format(k)
            for node, name in ((istator, "torq"), (i2, "mb2"), (i1, "mb1")):
                for load, rows in (("F_" + name, np.arange(3)), ("M_" + name, np.arange(3, 6))):
                    links.add(case + "node_force", (node, rows[:, np.newaxis]), load, np.arange(3) * n_dlcs + k, R)
                    links.add(case + "node_force", (node, rows), "tilt", 0, dR @ inputs[load][:, k])
        return links

    def compute_partials(self, inputs, partials, discrete_inputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        upwind = discrete_inputs["upwind"]
        sigma_y = inputs["bedplate_Xy"][0]
        limits = inputs["stator_deflection_allowable"][0], inputs["stator_angle_allowable"][0]

        model, tube, nodes = self.model(inputs, upwind)
        istator, i1, i2 = nodes
        states = [model.static(k) for k in range(n_dlcs)]

        # The elements of the bedplate are before those of the nose
        n_nose = len(inputs["s_nose"]) - 1
        n_bed = model.n_elem - n_nose
        dtube = tube_derivatives(
            inputs["x_bedplate"], inputs["D_bedplate"], inputs["t_bedplate"], ("x_bedplate", "D_bedplate", "t_bedplate")
        )
        dtube = {w: {k: np.pad(v, ((0, n_nose), (0, 0))) for k, v in d.items()} for w, d in dtube.items() if w != "x_bedplate"}
        dnose = tube_derivatives(
            inputs["s_nose"], np.flip(inputs["nose_diameter"]), np.flip(inputs["nose_wall_thickness"]),
            ("s_nose", "nose_diameter", "nose_wall_thickness"), flip=True,
        )  # fmt: skip
        dtube.update({w: {k: np.pad(v, ((n_bed, 0), (0, 0))) for k, v in d.items()} for w, d in dnose.items()})
        dframe = FrameDerivatives(self.links(model, inputs, upwind, nodes, dtube), inputs, n_dlcs)

        factor = nodal2sectional(self.curved_beam(inputs))[0]
        dfactor = {k: nodal2sectional(v)[0] for k, v in self.curved_beam_derivatives(inputs).items()}
        deflection = np.array([np.sqrt(np.sum(s.disp[istator, :3] ** 2)) for s in states])
        axis, daxis = (v[:, 0] for v in tilt_rotation(inputs["tilt"][0], upwind))
        angle = np.array([axis_angle(s.disp[istator], axis) for s in states])

        for k, static in enumerate(states):
            axial, shear, M = tube_stress(static.end_forces, tube)
            hoop = np.zeros(len(axial))
            hoop[:n_bed] = M[:n_bed] * factor
            utilization = TubevonMisesStressUtilization(axial, hoop, shear, gamma, sigma_y)
            partials["constr_bedplate_vonmises", "bedplate_Xy"][k::n_dlcs, 0] = -utilization / sigma_y
            for wrt in self.frame_inputs + self.curve_inputs:
                du, dr, df = dframe(k, wrt)
                daxial, dshear, dM = tube_stress_derivatives(static.end_forces, df, tube, dtube.get(wrt, {}))
                dhoop = np.zeros(daxial.shape)
                dhoop[:n_bed] = dM[:n_bed] * factor[:, np.newaxis]
                if wrt in dfactor:
                    dhoop[:n_bed] += M[:n_bed, np.newaxis] * dfactor[wrt]
                partials["bedplate_nose_bending_stress", wrt][k::n_dlcs] = dhoop
                partials["constr_bedplate_vonmises", wrt][k::n_dlcs] = von_mises_derivative(
                    utilization, axial, hoop, shear, daxial, dhoop, dshear, gamma, sigma_y
                )
                if wrt in self.curve_inputs:
                    continue
                partials["bedplate_nose_axial_stress", wrt][k::n_dlcs] = daxial
                partials["bedplate_nose_shear_stress", wrt][k::n_dlcs] = dshear

                partials["base_F", wrt][k::n_dlcs], partials["base_M", wrt][k::n_dlcs] = -dr[0, :3], -dr[0, 3:]

                for name, i in (("mb1", i1), ("mb2", i2)):
                    d = axis_angle_derivative(static.disp[i], du[i], axis, daxis if wrt == "tilt" else None)
                    partials[name + "_deflection", wrt][k] = length_derivative(static.disp[i, :3], du[i, :3])
                    partials[name + "_angle", wrt][k] = d
                    partials["constr_" + name + "_defl", wrt][k] = d / inputs[name + "_max_defl_ang"][0]
                if k == np.argmax(deflection):
                    d = length_derivative(static.disp[istator, :3], du[istator, :3])
                    partials["stator_deflection", wrt], partials["constr_stator_deflection", wrt] = d, gamma * d / limits[0]
                if k == np.argmax(angle):
                    d = axis_angle_derivative(static.disp[istator], du[istator], axis, daxis if wrt == "tilt" else None)
                    partials["stator_angle", wrt], partials["constr_stator_angle", wrt] = d, gamma * d / limits[1]

        for name, i in (("mb1", i1), ("mb2", i2)):
            limit = inputs[name + "_max_defl_ang"][0]
            partials["constr_" + name + "_defl", name + "_max_defl_ang"] = [-axis_angle(s.disp[i], axis) / limit**2 for s in states]
        partials["constr_stator_deflection", "stator_deflection_allowable"] = -gamma * deflection.max() / limits[0] ** 2
        partials["constr_stator_angle", "stator_angle_allowable"] = -gamma * angle.max() / limits[1] ** 2


class Bedplate_IBeam_Frame(ExplicitComponent):
    """
    Run structural analysis of bedplate in geared configuration with 2 X 2 parallel I beams providing support

    Parameters
    ----------
    upwind : boolean
        Flag whether the design is upwind or downwind
    tilt : float, [deg]
        Lss tilt
    bedplate_flange_width : float, [m]
        Bedplate is two parallel I beams, this is the flange width
    bedplate_flange_thickness : float, [m]
        Bedplate is two parallel I beams, this is the flange thickness
    bedplate_web_thickness : float, [m]
        Bedplate is two parallel I beams, this is the web thickness
    bedplate_web_height : float, [m]
        Bedplate is two parallel I beams, this is the web height
    s_mb1 : float, [m]
        Bearing 1 s-coordinate along drivetrain, measured from bedplate
    s_mb2 : float, [m]
        Bearing 2 s-coordinate along drivetrain, measured from bedplate
    mb1_mass : float, [kg]
        component mass
    mb1_I : numpy array[3], [kg*m**2]
        component I
    mb1_max_defl_ang : float, [rad]
        Maximum allowable deflection angle
    mb2_mass : float, [kg]
        component mass
    mb2_I : numpy array[3], [kg*m**2]
        component I
    mb2_max_defl_ang : float, [rad]
        Maximum allowable deflection angle
    F_mb1 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 1 in hub c.s.
    F_mb2 : numpy array[3, n_dlcs], [N]
        Force vector applied to bearing 2 in hub c.s.
    M_mb1 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 1 in hub c.s.
    M_mb2 : numpy array[3, n_dlcs], [N*m]
        Moment vector applied to bearing 2 in hub c.s.
    other_mass : float, [kg]
        Mass of other nacelle components that rest on mainplate
    E : float, [Pa]
        modulus of elasticity
    G : float, [Pa]
        shear modulus
    rho : float, [kg/m**3]
        material density
    sigma_y : float, [Pa]
        yield stress

    Returns
    -------
    mb1_deflection : numpy array[n_dlcs], [m]
        Total deflection distance of bearing 1
    mb2_deflection : numpy array[n_dlcs], [m]
        Total deflection distance of bearing 2
    bedplate_deflection : float, [m]
        Maximum deflection distance at bedplate I-beam tip
    mb1_angle : numpy array[n_dlcs], [rad]
        Angle by which the axis of the shaft tilts at bearing 1
    mb2_angle : numpy array[n_dlcs], [rad]
        Angle by which the axis of the shaft tilts at bearing 2
    bedplate_angle : float, [rad]
        Maximum rotation angle at bedplate I-beam tip
    base_F : numpy array[3, n_dlcs], [N]
        Total force at the center of the tower top in tower top coordinate system
    base_M : numpy array[3, n_dlcs], [N*m]
        Total moment at the center of the tower top in tower top coordinate system
    bedplate_axial_stress : numpy array[22, n_dlcs], [Pa]
        Axial stress in Curved_beam structure
    bedplate_shear_stress : numpy array[22, n_dlcs], [Pa]
        Shear stress in Curved_beam structure
    bedplate_bending_stress : numpy array[22, n_dlcs], [Pa]
        Hoop stress in Curved_beam structure calculated with Roarks formulae
    constr_bedplate_vonmises : numpy array[22, n_dlcs]
        Sigma_y/Von_Mises
    constr_mb1_defl : numpy array[n_dlcs]
        Angular deflection relative to limit of bearing 1 (should be <1)
    constr_mb2_defl : numpy array[n_dlcs]
        Angular deflection relative to limit of bearing 2 (should be <1)

    """

    sizes = ("bedplate_flange_width", "bedplate_flange_thickness", "bedplate_web_height", "bedplate_web_thickness")

    def initialize(self):
        self.options.declare("n_dlcs")
        self.options.declare("modeling_options")

    def setup(self):
        n_dlcs = self.options["n_dlcs"]

        self.add_discrete_input("upwind", True)
        self.add_input("tilt", 0.0, units="deg")
        self.add_input("D_top", 0.0, units="m")
        self.add_input("s_drive", val=np.zeros(12), units="m")
        self.add_input("shaft_start", val=np.zeros(3), units="m")
        self.add_input("bedplate_flange_width", val=0.0, units="m")
        self.add_input("bedplate_flange_thickness", val=0.0, units="m")
        self.add_input("bedplate_web_height", val=0.0, units="m")
        self.add_input("bedplate_web_thickness", val=0.0, units="m")
        self.add_input("s_mb1", val=0.0, units="m")
        self.add_input("s_mb2", val=0.0, units="m")
        self.add_input("mb1_mass", 0.0, units="kg")
        self.add_input("mb1_I", np.zeros(3), units="kg*m**2")
        self.add_input("mb1_max_defl_ang", 0.0, units="rad")
        self.add_input("mb2_mass", 0.0, units="kg")
        self.add_input("mb2_I", np.zeros(3), units="kg*m**2")
        self.add_input("mb2_max_defl_ang", 0.0, units="rad")
        self.add_input("s_gearbox", val=0.0, units="m")
        self.add_input("F_mb1", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("F_mb2", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("F_torq", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("F_generator", val=np.zeros((3, n_dlcs)), units="N")
        self.add_input("M_mb1", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("M_mb2", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("M_torq", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("M_generator", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_input("other_mass", val=0.0, units="kg")
        self.add_input("bedplate_E", val=0.0, units="Pa")
        self.add_input("bedplate_G", val=0.0, units="Pa")
        self.add_input("bedplate_rho", val=0.0, units="kg/m**3")
        self.add_input("bedplate_Xy", val=0.0, units="Pa")

        self.add_input("stator_deflection_allowable", val=1.0, units="m")
        self.add_input("stator_angle_allowable", val=1.0, units="rad")

        self.add_output("mb1_deflection", val=np.zeros(n_dlcs), units="m")
        self.add_output("mb2_deflection", val=np.zeros(n_dlcs), units="m")
        self.add_output("stator_deflection", val=0.0, units="m")
        self.add_output("mb1_angle", val=np.zeros(n_dlcs), units="rad")
        self.add_output("mb2_angle", val=np.zeros(n_dlcs), units="rad")
        self.add_output("stator_angle", val=0.0, units="rad")
        self.add_output("base_F", val=np.zeros((3, n_dlcs)), units="N")
        self.add_output("base_M", val=np.zeros((3, n_dlcs)), units="N*m")
        self.add_output("bedplate_axial_stress", np.zeros((22, n_dlcs)), units="Pa")
        self.add_output("bedplate_shear_stress", np.zeros((22, n_dlcs)), units="Pa")
        self.add_output("bedplate_bending_stress", np.zeros((22, n_dlcs)), units="Pa")
        self.add_output("constr_bedplate_vonmises", np.zeros((22, n_dlcs)))
        self.add_output("constr_mb1_defl", val=np.zeros(n_dlcs))
        self.add_output("constr_mb2_defl", val=np.zeros(n_dlcs))
        self.add_output("constr_stator_deflection", 0.0)
        self.add_output("constr_stator_angle", 0.0)

    def setup_partials(self):
        self.frame_inputs = list(self.sizes) + [
            "tilt", "D_top", "s_drive", "shaft_start", "mb1_mass", "mb2_mass", "other_mass", "F_mb1", "F_mb2", "F_torq", "F_generator",
            "M_mb1", "M_mb2", "M_torq", "M_generator", "bedplate_E", "bedplate_G", "bedplate_rho",
        ]  # fmt: skip
        frame_outputs = [
            "mb1_deflection", "mb2_deflection", "stator_deflection", "mb1_angle", "mb2_angle", "stator_angle", "base_F", "base_M",
            "constr_mb1_defl", "constr_mb2_defl", "constr_stator_deflection", "constr_stator_angle",
            "bedplate_axial_stress", "bedplate_shear_stress", "constr_bedplate_vonmises",
        ]  # fmt: skip
        self.declare_partials(frame_outputs, self.frame_inputs)
        self.declare_partials("constr_bedplate_vonmises", "bedplate_Xy")
        n_dlcs = self.options["n_dlcs"]
        for i in "12":
            self.declare_partials(
                "constr_mb{}_defl".format(i), "mb{}_max_defl_ang".format(i), rows=np.arange(n_dlcs), cols=np.zeros(n_dlcs, dtype=int)
            )
        self.declare_partials("constr_stator_deflection", "stator_deflection_allowable")
        self.declare_partials("constr_stator_angle", "stator_angle_allowable")

    @staticmethod
    def loads(inputs):
        """Nodes of the loads, and the names of their forces and moments."""
        at = {"mb2": "s_mb2", "mb1": "s_mb1", "torq": "s_gearbox"}
        # Those of the generator are at the end of the high speed shaft, where its frame is fixed
        return [(find_nearest(inputs["s_drive"], inputs[s][0]), name) for name, s in at.items()] + [(2, "generator")]

    @staticmethod
    def shaft_height(inputs, i):
        """Height of the shaft at node i above the beams, whose nodes are at the height of the tower top."""
        return inputs["shaft_start"][2] + inputs["s_drive"][i] * np.sin(np.deg2rad(inputs["tilt"][0]))

    @staticmethod
    def positions(inputs, upwind):
        """Nodes on the tower axis line and on the two beams."""
        s_drive = inputs["s_drive"]
        n = len(s_drive)
        xyz = np.zeros((3 * n, 3))
        xyz[:, 0] = np.tile((-1.0 if upwind else 1.0) * s_drive * np.cos(np.deg2rad(inputs["tilt"][0])), 3)
        xyz[:, 1] = 0.25 * inputs["D_top"][0] * np.repeat([0.0, 1.0, -1.0], n)
        return xyz

    def model(self, inputs, upwind):
        """The model of gradframe, the cross section of the beams, and the supported nodes."""
        R = tilt_rotation(inputs["tilt"][0], upwind)[0]
        s_drive = inputs["s_drive"]
        n = len(s_drive)
        node = np.arange(n)

        # 2 parallel I-beams, with inner line of points to receive loads & distribute
        # No connections on ghost nodes, just connections to I-beams at same xval
        # Elements connect the lines, then connect the I-beams to the center nodes
        xyz = self.positions(inputs, upwind)
        beams = np.r_[np.c_[node[:-1], node[1:]] + n, np.c_[node[:-1], node[1:]] + 2 * n]
        plates = np.r_[np.c_[node + n, node], np.c_[node + 2 * n, node]]

        beam = IBeam(*(inputs[k][0] for k in self.sizes))
        section = np.zeros((len(beams) + len(plates), len(SECTION)))
        section[: len(beams)] = section_array(
            beam, IBEAM, len(beams), *(inputs[k][0] for k in ("bedplate_E", "bedplate_G", "bedplate_rho"))
        )
        # With the large section 1e4 times stiffer than the beams; more only adds rounding errors
        section[len(beams) :] = np.r_[1e3 * np.ones(6), 1e12, 1e12, 1e-6]

        itower, i1, i2 = (find_nearest(s_drive, s) for s in (0.0, inputs["s_mb1"][0], inputs["s_mb2"][0]))
        masses = np.zeros((3, 10))
        masses[:, 0] = np.array([inputs[k][0] for k in ("other_mass", "mb1_mass", "mb2_mass")])
        masses[0, 1] = -xyz[itower, 0]  # at the tower axis, which can be between two nodes

        cases = []
        for k in range(self.options["n_dlcs"]):
            force = np.zeros((3 * n, 6))
            for i, name in self.loads(inputs):
                F = R @ inputs["F_" + name][:, k]
                force[i, :3] += F
                force[i, 3:] += R @ inputs["M_" + name][:, k] + self.shaft_height(inputs, i) * np.array([-F[1], F[0], 0.0])
            # The high speed shaft gets its torque from the gearbox, which feels the opposite
            force[self.loads(inputs)[2][0], 3:] -= R[:, 0] * inputs["M_generator"][0, k]
            cases.append(dict(gravity=np.array([0.0, 0.0, -gravity]), node_force=force))

        base = [itower + n, itower + 2 * n]
        model = frame_model(
            xyz, np.r_[beams, plates], section, dict.fromkeys(base, "all"), masses=([itower, i1, i2], masses),
            cases=cases, geometric=True,
        )  # fmt: skip
        return model, beam, base

    @staticmethod
    def stress(forces, beam):
        """Axial and shear stress at the second ends of I-beams from the end forces of gradframe."""
        N, Vy, Vz, T, My, Mz = np.abs(forces[:, 6:]).T
        return N / beam.Area + My / beam.Sx + Mz / beam.Sy, 2.0 * (Vy / beam.Asx + Vz / beam.Asy) + T / beam.C

    @staticmethod
    def stress_derivatives(forces, dforces, beam, dbeam):
        """Derivatives of stress; dbeam has those of the properties for one input, or is empty."""
        f = np.abs(forces[:, 6:])
        df = np.sign(forces[:, 6:, np.newaxis]) * dforces[:, 6:]
        out = []
        for terms in (((0, 1.0, "Area"), (4, 1.0, "Sx"), (5, 1.0, "Sy")), ((1, 2.0, "Asx"), (2, 2.0, "Asy"), (3, 1.0, "C"))):
            d = 0.0
            for i, factor, name in terms:
                p = getattr(beam, name)
                d = d + factor * (df[:, i] / p - f[:, i : i + 1] / p**2 * dbeam.get(name, 0.0))
            out.append(d)
        return out

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        n = len(inputs["s_drive"])
        model, beam, base = self.model(inputs, discrete_inputs["upwind"])
        states = [model.static(k) for k in range(n_dlcs)]

        # Deflections, and angles by which the axis of the shaft tilts, at the bearings
        axis = tilt_rotation(inputs["tilt"][0], discrete_inputs["upwind"])[0][:, 0]
        for k in "12":
            i = find_nearest(inputs["s_drive"], inputs["s_mb" + k][0])
            angle = np.array([axis_angle(s.disp[i], axis) for s in states])
            outputs["mb{}_deflection".format(k)] = np.array([np.sqrt(np.sum(s.disp[i, :3] ** 2)) for s in states])
            outputs["mb{}_angle".format(k)] = angle
            outputs["constr_mb{}_defl".format(k)] = angle / inputs["mb{}_max_defl_ang".format(k)]

        # Largest at the ends of the beams
        deflection = np.array([np.sqrt(np.sum(s.disp[i, :3] ** 2)) for s in states for i in (n, -1)]).max()
        angle = np.array([axis_angle(s.disp[i], axis) for s in states for i in (n, -1)]).max()
        outputs["stator_deflection"], outputs["stator_angle"] = deflection, angle
        outputs["constr_stator_deflection"] = gamma * deflection / inputs["stator_deflection_allowable"][0]
        outputs["constr_stator_angle"] = gamma * angle / inputs["stator_angle_allowable"][0]

        # Total forces and moments at the center of the tower top, with the moment of the forces in the two beams
        outputs["base_F"] = -np.stack([np.sum(s.reactions[base, :3], axis=0) for s in states], axis=1)
        arm = self.positions(inputs, discrete_inputs["upwind"])[base]
        outputs["base_M"] = -np.stack(
            [np.sum(s.reactions[base, 3:] + np.cross(arm, s.reactions[base, :3]), axis=0) for s in states], axis=1
        )

        # Stresses, one per element of the beams
        axial, shear = (np.stack(v, axis=1) for v in zip(*(self.stress(s.end_forces[: 2 * n - 2], beam) for s in states)))
        outputs["bedplate_axial_stress"], outputs["bedplate_shear_stress"] = axial, shear
        outputs["bedplate_bending_stress"] = np.zeros(axial.shape)
        outputs["constr_bedplate_vonmises"] = TubevonMisesStressUtilization(axial, 0.0, shear, gamma, inputs["bedplate_Xy"][0])

    def links(self, model, inputs, upwind, dbeam):
        """How the arrays of the model depend on the inputs."""
        Cup = -1.0 if upwind else 1.0
        n_dlcs = self.options["n_dlcs"]
        s_drive = inputs["s_drive"]
        n = len(s_drive)
        tilt = np.deg2rad(inputs["tilt"][0])
        R, dR = tilt_rotation(inputs["tilt"][0], upwind)
        nodes, three = np.arange(3 * n), np.arange(3)[:, np.newaxis]
        links = Links(model)
        links.add("xyz", (nodes, 0), "s_drive", np.tile(np.arange(n), 3), Cup * np.cos(tilt))
        links.add("xyz", (nodes, 0), "tilt", 0, np.tile(-Cup * s_drive * np.deg2rad(np.sin(tilt)), 3))
        links.add("xyz", (nodes, 1), "D_top", 0, 0.25 * np.repeat([0.0, 1.0, -1.0], n))
        dbeam = {w: {k: np.full((2 * n - 2, 1), v) for k, v in d.items()} for w, d in dbeam.items()}
        link_sections(links, np.arange(2 * n - 2), IBEAM, dbeam, ("bedplate_E", "bedplate_G", "bedplate_rho"))
        for i, name in enumerate(("other_mass", "mb1_mass", "mb2_mass")):
            links.add("point_mass", (i, 0), name, 0)
        itower = find_nearest(s_drive, 0.0)
        links.add("point_mass", (0, 1), "s_drive", itower, -Cup * np.cos(tilt))
        links.add("point_mass", (0, 1), "tilt", 0, Cup * s_drive[itower] * np.deg2rad(np.sin(tilt)))
        igear = self.loads(inputs)[2][0]
        for k in range(n_dlcs):
            force = "case{}.node_force".format(k)
            links.add(force, (igear, three[:, 0] + 3), "M_generator", k, -R[:, 0])
            links.add(force, (igear, three[:, 0] + 3), "tilt", 0, -dR[:, 0] * inputs["M_generator"][0, k])
            for i, name in self.loads(inputs):
                for load, first in (("F_" + name, 0), ("M_" + name, 3)):
                    links.add(force, (i, first + three), load, np.arange(3) * n_dlcs + k, R)
                    links.add(force, (i, first + three[:, 0]), "tilt", 0, dR @ inputs[load][:, k])
                h, F = self.shaft_height(inputs, i), inputs["F_" + name][:, k]
                about, dh = np.array([3, 4]), np.deg2rad(s_drive[i] * np.cos(tilt))
                turned, dturned = (np.array([-m[1], m[0]]) for m in (R, dR))
                links.add(force, (i, about[:, np.newaxis]), "F_" + name, np.arange(3) * n_dlcs + k, h * turned)
                links.add(force, (i, about), "tilt", 0, (h * dturned + dh * turned) @ F)
                links.add(force, (i, about), "shaft_start", 2, turned @ F)
                links.add(force, (i, about), "s_drive", i, np.sin(tilt) * turned @ F)
        return links

    def compute_partials(self, inputs, partials, discrete_inputs):
        n_dlcs = self.options["n_dlcs"]
        gamma = safety_factor(self.options["modeling_options"])
        upwind = discrete_inputs["upwind"]
        n = len(inputs["s_drive"])
        sigma_y = inputs["bedplate_Xy"][0]
        limits = inputs["stator_deflection_allowable"][0], inputs["stator_angle_allowable"][0]

        model, beam, base = self.model(inputs, upwind)
        states = [model.static(k) for k in range(n_dlcs)]
        d = section_derivatives(IBeam, *(inputs[k][0] for k in self.sizes))
        dbeam = {wrt: {name: v[i] for name, v in d.items()} for i, wrt in enumerate(self.sizes)}
        dframe = FrameDerivatives(self.links(model, inputs, upwind, dbeam), inputs, n_dlcs)

        # Derivatives of the positions of the two supports
        Cup, tilt = -1.0 if upwind else 1.0, np.deg2rad(inputs["tilt"][0])
        itower = base[0] - n
        darm = {"s_drive": np.zeros((2, 3, n)), "tilt": np.zeros((2, 3, 1)), "D_top": np.zeros((2, 3, 1))}
        darm["s_drive"][:, 0, itower] = Cup * np.cos(tilt)
        darm["tilt"][:, 0, 0] = -Cup * inputs["s_drive"][itower] * np.deg2rad(np.sin(tilt))
        darm["D_top"][:, 1, 0] = 0.25, -0.25
        xyz = self.positions(inputs, upwind)

        bearings = [("mb" + k, find_nearest(inputs["s_drive"], inputs["s_mb" + k][0])) for k in "12"]
        ends = [(k, i) for k in range(n_dlcs) for i in (n, -1)]
        deflection = np.array([np.sqrt(np.sum(states[k].disp[i, :3] ** 2)) for k, i in ends])
        axis, daxis = (v[:, 0] for v in tilt_rotation(inputs["tilt"][0], upwind))
        angle = np.array([axis_angle(states[k].disp[i], axis) for k, i in ends])

        for k, static in enumerate(states):
            forces = static.end_forces[: 2 * n - 2]
            axial, shear = self.stress(forces, beam)
            hoop = np.zeros(len(axial))
            utilization = TubevonMisesStressUtilization(axial, hoop, shear, gamma, sigma_y)
            partials["constr_bedplate_vonmises", "bedplate_Xy"][k::n_dlcs, 0] = -utilization / sigma_y
            for name, i in bearings:
                limit = inputs[name + "_max_defl_ang"][0]
                partials["constr_" + name + "_defl", name + "_max_defl_ang"][k] = -axis_angle(static.disp[i], axis) / limit**2
            for wrt in self.frame_inputs:
                du, dr, df = dframe(k, wrt)
                daxial, dshear = self.stress_derivatives(forces, df[: 2 * n - 2], beam, dbeam.get(wrt, {}))
                partials["bedplate_axial_stress", wrt][k::n_dlcs] = daxial
                partials["bedplate_shear_stress", wrt][k::n_dlcs] = dshear
                partials["constr_bedplate_vonmises", wrt][k::n_dlcs] = von_mises_derivative(
                    utilization, axial, hoop, shear, daxial, 0.0, dshear, gamma, sigma_y
                )
                # Moments of the forces in the beams, for which also the positions of the supports can change
                arm, force = xyz[base], static.reactions[base, :3]
                moment = np.cross(arm[:, :, np.newaxis], dr[base, :3], axis=1)
                if wrt in darm:
                    moment = moment + np.cross(darm[wrt], force[:, :, np.newaxis], axis=1)
                dr = np.sum(dr[base], axis=0)
                dr[3:] += np.sum(moment, axis=0)
                partials["base_F", wrt][k::n_dlcs], partials["base_M", wrt][k::n_dlcs] = -dr[:3], -dr[3:]

                for name, i in bearings:
                    d = axis_angle_derivative(static.disp[i], du[i], axis, daxis if wrt == "tilt" else None)
                    partials[name + "_deflection", wrt][k] = length_derivative(static.disp[i, :3], du[i, :3])
                    partials[name + "_angle", wrt][k] = d
                    partials["constr_" + name + "_defl", wrt][k] = d / inputs[name + "_max_defl_ang"][0]
                case, i = ends[np.argmax(deflection)]
                if k == case:
                    d = length_derivative(static.disp[i, :3], du[i, :3])
                    partials["stator_deflection", wrt], partials["constr_stator_deflection", wrt] = d, gamma * d / limits[0]
                case, i = ends[np.argmax(angle)]
                if k == case:
                    d = axis_angle_derivative(static.disp[i], du[i], axis, daxis if wrt == "tilt" else None)
                    partials["stator_angle", wrt], partials["constr_stator_angle", wrt] = d, gamma * d / limits[1]

        partials["constr_stator_deflection", "stator_deflection_allowable"] = -gamma * deflection.max() / limits[0] ** 2
        partials["constr_stator_angle", "stator_angle_allowable"] = -gamma * angle.max() / limits[1] ** 2
