import copy

import wisdem.commonse.cnumpy as np
import openmdao.api as om
from sortedcontainers import SortedDict

import wisdem.commonse.frustum as frustum
import wisdem.commonse.utilities as util
import wisdem.commonse.manufacturing as manufacture
import wisdem.commonse.cross_sections as cs
import wisdem.commonse.utilization_dnvgl as util_dnvgl
import wisdem.commonse.utilization_eurocode as util_euro
import wisdem.commonse.utilization_constraints as util_con
from wisdem.commonse import eps, gravity
from wisdem.commonse.wind_wave_drag import CylinderEnvironment
from wisdem.commonse.akima import Akima
from wisdem.commonse.component import STEP, ExplicitComponent, MatrixFreeComponent

NULL = -9999
NREFINE_DEFAULT = 1
GHOST_SIZE = 1e-2  # diameter or side length (m) of the stiff connections inside of joints, which are not real structure

# For rectangular
# This assumes that the Ca only depends on the aspect ratio
# Reference Brennen An internet bool on fluid dynamics
AR_pt = [
    0,
    0.025,
    0.111,
    0.298,
    0.676,
    1.478,
    3.555,
    9.007,
    40.03
]

ca_AR_pt = [
    1.0,
    1.05,
    1.16,
    1.29,
    1.42,
    1.65,
    2.0,
    2.5,
    3.5
]

ca_AR_spline = Akima(AR_pt, ca_AR_pt, delta_x=0.0)  # exact akima because control points do not change


def rectangular_Ca(AR):
    """Drag coefficient for a rectangular cylinder.

    Parameters
    ----------
    AR : array_like
        Aspect ratio

    Returns
    -------
    ca : array_like
        drag coefficient (normalized by frontal project area)

    """

    ca = np.zeros_like(AR)
    dca_dAR = np.zeros_like(AR)
    idx = AR > 0
    ca[idx], dca_dAR[idx], _, _ = ca_AR_spline.interp(AR)

    return ca, dca_dAR

def make_float(x):
    #return x if isinstance(x, float) else np.scalar(x[0])
    return np.scalar(x[0]) if type(x) in [np.ndarray, list] else np.scalar(x)

class CrossSection(object):
    def __init__(
        self, t=0.0, A=0.0, Asx=0.0, Asy=0.0, Ixx=0.0, Iyy=0.0, J0=0.0, E=0.0, G=0.0, rho=0.0, TorsC=0.0, sigy=0.0
    ):
        self.t = t  # Needed for OpenFAST
        self.A, self.Asx, self.Asy = A, Asx, Asy
        self.Ixx, self.Iyy, self.J0, self.TorsC = Ixx, Iyy, J0, TorsC
        self.E, self.G, self.rho, self.sigy = E, G, rho, sigy

    def make_ghost(self):
        self.t = 1e-2
        self.A, self.Asx, self.Asy = 1e-2, 1e-2, 1e-2
        self.Ixx, self.Iyy, self.J0 = 1e-2, 1e-2, 1e-2
        self.rho = 1e-2
        self.E, self.G, self.sigy = 1e2 * self.E, 1e2 * self.G, 1e2 * self.sigy

    def make_float(self):
        self.t = make_float(self.t)
        self.A = make_float(self.A)
        self.Asx = make_float(self.Asx)
        self.Asy = make_float(self.Asy)
        self.Ixx = make_float(self.Ixx)
        self.Iyy = make_float(self.Iyy)
        self.J0 = make_float(self.J0)
        self.E = make_float(self.E)
        self.G = make_float(self.G)
        self.rho = make_float(self.rho)
        self.TorsC = make_float(self.TorsC)
        self.sigy = make_float(self.sigy)

class CircCrossSection(CrossSection):
    def __init__(
        self, D=0.0, t=0.0, A=0.0, Asx=0.0, Asy=0.0, Ixx=0.0, Iyy=0.0, J0=0.0, E=0.0, G=0.0, rho=0.0, TorsC=0.0, sigy=0.0
    ):
        super().__init__(t, A, Asx, Asy, Ixx, Iyy, J0, E, G, rho, TorsC, sigy)
        self.D = D  # Needed for OpenFAST

    def make_ghost(self):
        super().make_ghost()
        self.D = GHOST_SIZE

    def make_float(self):
        super().make_float()
        self.D = make_float(self.D)

class RectCrossSection(CrossSection):
    def __init__(
        self, a=0.0, b=0.0, t=0.0, A=0.0, Asx=0.0, Asy=0.0, Ixx=0.0, Iyy=0.0, J0=0.0, E=0.0, G=0.0, rho=0.0, TorsC=0.0, sigy=0.0
    ):
        self.a, self.b = a, b  # Needed for OpenFAST , TODO: what does openfast need from rectangular member?
        super().__init__(t, A, Asx, Asy, Ixx, Iyy, J0, E, G, rho, TorsC, sigy)

    def make_ghost(self):
        super().make_ghost()
        self.a = GHOST_SIZE
        self.b = GHOST_SIZE

    def make_float(self):
        super().make_float()
        self.a = make_float(self.a)
        self.b = make_float(self.b)


def get_nfull(npts, nref=NREFINE_DEFAULT):
    n_full = int(1 + nref * (npts - 1))
    return n_full


def get_nmax(options, idx, nref=NREFINE_DEFAULT):
    """Size of the arrays with all nodes of a member of MemberComplex.

    Its nodes are those of the shell, the ends of the ghost regions, both faces of the bulkheads, and the joints along the
    axis.  Nodes at the same place become one, so that this is an upper bound for every design.  There is one more entry, so
    that the arrays always end with NULL.
    """
    return get_nfull(options["n_height"][idx], nref=nref) + 2 + 2 * options["n_bulkheads"][idx] + options["n_axial_joints"][idx] + 1


def I_cyl(r_i, r_o, h, m):
    if type(r_i) == type(np.array([])):
        n = r_i.size
        r_i = r_i.flatten()
        r_o = r_o.flatten()
    else:
        n = 1
    Ixx = Iyy = (m / 12.0) * (3.0 * (r_i**2.0 + r_o**2.0) + h**2.0)
    J0 = 0.5 * m * (r_i**2.0 + r_o**2.0)
    return np.c_[Ixx, Iyy, J0, np.zeros((n, 3))]


def section_partials(section, x, properties):
    """Properties of cross sections, and a list with their derivatives with respect to each of the arrays x."""

    def evaluate(x):
        geometry = section(*x)
        return {k: getattr(geometry, k) for k in properties}

    derivatives = []
    with np.complex_step():
        for k in range(len(x)):
            y = evaluate([v + 1j * STEP * (i == k) for i, v in enumerate(x)])
            derivatives.append({name: np.imag(v) / STEP for name, v in y.items()})
    return evaluate(x), derivatives


class DiscretizationYAML(ExplicitComponent):

    """
    Convert the YAML inputs into more native and easy to use variables.

    Parameters
    ----------
    s : numpy array[n_height_tow]
        1D array of the non-dimensional grid defined along the member axis (0-member base,
        1-member top)
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    layer_materials : list of strings
        1D array of the names of the materials of each layer modeled in the member
        structure.
    layer_thickness : numpy array[n_layers, n_height], [m]
        2D array of the thickness of the layers of the member structure. The first
        dimension represents each layer, the second dimension represents each piecewise-
        constant entry of the member sections.
    outer_diameter_in : numpy array[n_height_tow], [m]
        cylinder diameter at corresponding locations
    side_length_a_in : numpy array[n_height], [m]
        side length a for rectangular members at corresponding locations
    side_length_b_in : numpy array[n_height], [m]
        side length b for rectangular members at corresponding locations
    material_names : list of strings
        1D array of names of materials.
    E_mat : numpy array[n_mat, 3], [Pa]
        2D array of the Youngs moduli of the materials. Each row represents a material,
        the three members represent E11, E22 and E33.
    E_user : float, [Pa]
        Override value for the Youngs modulus of the materials. Used for DOE linearization studies within WEIS.
    G_mat : numpy array[n_mat, 3], [Pa]
        2D array of the shear moduli of the materials. Each row represents a material,
        the three members represent G12, G13 and G23.
    sigma_y_mat : numpy array[n_mat], [Pa]
        yield strength of the materials.
    sigma_ult_mat : numpy array[n_mat, 3], [Pa]
        2D array of the ultimate strength of the materials. Each row represents a material,
        the three members represent Xt12, Xt13 and Xt23.
    wohler_exp_mat : numpy array[n_mat], [Pa]
        Exponent, m, in the S-N fatigue curve S = A*N^-(1/m)
    wohler_A_mat : numpy array[n_mat], [Pa]
        Coefficient, A, in the S-N fatigue curve S = A*N^-(1/m)
    rho_mat : numpy array[n_mat], [kg/m**3]
        1D array of the density of the materials. For composites, this is the density of
        the laminate.
    unit_cost_mat : numpy array[n_mat], [USD/kg]
        1D array of the unit costs of the materials.
    outfitting_factor_in : float
        Multiplier that accounts for secondary structure mass inside of member
    rho_water : float, [kg/m**3]
        density of water

    Returns
    -------
    height : float, [m]
        Scalar of the member height computed along the local z axis.
    section_height : numpy array[n_height-1], [m]
        parameterized section heights along cylinder
    outer_diameter : numpy array[n_height], [m]
        cylinder diameter at corresponding locations
    side_length_a : numpy array[n_height], [m]
        side length a for rectangular members at corresponding locations
    side_length_b : numpy array[n_height], [m]
        side length b for rectangular members at corresponding locations
    wall_thickness : numpy array[n_height-1], [m]
        shell thickness at corresponding locations
    E : numpy array[n_height-1], [Pa]
        Isotropic Youngs modulus of the materials along the member sections.
    G : numpy array[n_height-1], [Pa]
        Isotropic shear modulus of the materials along the member sections.
    sigma_y : numpy array[n_height-1], [Pa]
        Isotropic yield strength of the materials along the member sections.
    sigma_ult : numpy array[n_height-1], [Pa]
        Isotropic ultimate strength of the materials along the member sections.
    wohler_exp : numpy array[n_height-1], [Pa]
        Exponent, m, in the S-N fatigue curve S = A*N^-(1/m) of the materials along the member sections.
    wohler_A : numpy array[n_height-1], [Pa]
        Coefficient, A, in the S-N fatigue curve S = A*N^-(1/m) of the materials along the member sections.
    rho : numpy array[n_height-1], [kg/m**3]
        Density of the materials along the member sections.
    unit_cost : numpy array[n_height-1], [USD/kg]
        Unit costs of the materials along the member sections.
    outfitting_factor : numpy array[n_height-1]
        Additional outfitting multiplier in each section
    axial_load2stress : numpy array[n_height-1, 6], [m**2]
        Linear conversion factors between loads [Fx-z; Mx-z] and axial stress
    shear_load2stress : numpy array[n_height-1, 6], [m**2]
        Linear conversion factors between loads [Fx-z; Mx-z] and shear stress

    """

    def initialize(self):
        self.options.declare("options")
        self.options.declare("idx")
        self.options.declare("n_mat")
        self.options.declare("shape")

    def setup(self):
        n_mat = self.options["n_mat"]
        opt = self.options["options"]
        idx = self.options["idx"]
        n_height = opt["n_height"][idx]
        n_layers = opt["n_layers"][idx]
        n_ballast = opt["n_ballasts"][idx]
        shape = self.options["shape"]

        # TODO: Use reference axis and curvature, s, instead of assuming everything is vertical on z
        self.add_input("s_in", val=np.zeros(n_height))
        self.add_input("s_const1", val=0.0)
        self.add_input("s_const2", val=0.0)
        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_discrete_input("layer_materials", val=n_layers * [""])
        self.add_discrete_input("ballast_materials", val=n_ballast * [""])
        self.add_input("layer_thickness", val=np.zeros((n_layers, n_height)), units="m")
        if shape == "circular":
            self.add_input("outer_diameter_in", np.zeros(n_height), units="m")
        elif shape == "rectangular":
            self.add_input("side_length_a_in", np.zeros(n_height), units="m")
            self.add_input("side_length_b_in", np.zeros(n_height), units="m")
        else:
            raise Exception("Only circular and rectangular members are implemented.")
        self.add_discrete_input("material_names", val=n_mat * [""])
        self.add_input("E_mat", val=np.zeros([n_mat, 3]), units="Pa")
        self.add_input("E_user", val=0.0, units="Pa")
        self.add_input("G_mat", val=np.zeros([n_mat, 3]), units="Pa")
        self.add_input("sigma_y_mat", val=np.zeros(n_mat), units="Pa")
        self.add_input("sigma_ult_mat", val=np.zeros([n_mat, 3]), units="Pa")
        self.add_input("wohler_exp_mat", val=np.zeros(n_mat))
        self.add_input("wohler_A_mat", val=np.zeros(n_mat))
        self.add_input("rho_mat", val=np.zeros(n_mat), units="kg/m**3")
        self.add_input("unit_cost_mat", val=np.zeros(n_mat), units="USD/kg")
        self.add_input("outfitting_factor_in", val=1.0)
        self.add_input("rho_water", 0.0, units="kg/m**3")

        self.add_output("s", val=np.zeros(n_height))
        self.add_output("height", val=0.0, units="m")
        self.add_output("section_height", val=np.zeros(n_height - 1), units="m")
        if shape == "circular":
            self.add_output("outer_diameter", val=np.zeros(n_height), units="m")
        elif shape == "rectangular":
            self.add_output("side_length_a", val=np.zeros(n_height), units="m")
            self.add_output("side_length_b", val=np.zeros(n_height), units="m")
        self.add_output("wall_thickness", val=np.zeros(n_height - 1), units="m")
        self.add_output("E", val=np.zeros(n_height - 1), units="Pa")
        self.add_output("G", val=np.zeros(n_height - 1), units="Pa")
        self.add_output("sigma_y", val=np.zeros(n_height - 1), units="Pa")
        self.add_output("sigma_ult", val=np.zeros(n_height - 1), units="Pa")
        self.add_output("wohler_exp", val=np.zeros(n_height - 1))
        self.add_output("wohler_A", val=np.zeros(n_height - 1))
        self.add_output("rho", val=np.zeros(n_height - 1), units="kg/m**3")
        self.add_output("unit_cost", val=np.zeros(n_height - 1), units="USD/kg")
        self.add_output("outfitting_factor", val=np.ones(n_height - 1))
        self.add_output("ballast_density", val=np.zeros(n_ballast), units="kg/m**3")
        self.add_output("ballast_unit_cost", val=np.zeros(n_ballast), units="USD/kg")

        # Distributed Beam Properties (properties needed for ElastoDyn (OpenFAST) inputs or BModes inputs for verification purposes)
        self.add_output("z_param", np.zeros(n_height), units="m")
        self.add_output("sec_loc", np.zeros(n_height - 1), desc="normalized sectional location")
        self.add_output("str_tw", np.zeros(n_height - 1), units="deg", desc="structural twist of section")
        self.add_output("tw_iner", np.zeros(n_height - 1), units="deg", desc="inertial twist of section")
        self.add_output("mass_den", np.zeros(n_height - 1), units="kg/m", desc="sectional mass per unit length")
        self.add_output(
            "foreaft_iner",
            np.zeros(n_height - 1),
            units="kg*m",
            desc="sectional fore-aft intertia per unit length about the Y_G inertia axis",
        )
        self.add_output(
            "sideside_iner",
            np.zeros(n_height - 1),
            units="kg*m",
            desc="sectional side-side intertia per unit length about the Y_G inertia axis",
        )
        self.add_output(
            "foreaft_stff",
            np.zeros(n_height - 1),
            units="N*m**2",
            desc="sectional fore-aft bending stiffness per unit length about the Y_E elastic axis",
        )
        self.add_output(
            "sideside_stff",
            np.zeros(n_height - 1),
            units="N*m**2",
            desc="sectional side-side bending stiffness per unit length about the Y_E elastic axis",
        )
        self.add_output("tor_stff", np.zeros(n_height - 1), units="N*m**2", desc="sectional torsional stiffness")
        self.add_output("axial_stff", np.zeros(n_height - 1), units="N", desc="sectional axial stiffness")
        self.add_output("cg_offst", np.zeros(n_height - 1), units="m", desc="offset from the sectional center of mass")
        self.add_output("sc_offst", np.zeros(n_height - 1), units="m", desc="offset from the sectional shear center")
        self.add_output("tc_offst", np.zeros(n_height - 1), units="m", desc="offset from the sectional tension center")

        self.add_output("axial_load2stress", val=np.zeros([n_height - 1, 6]), units="m**2")
        self.add_output("shear_load2stress", val=np.zeros([n_height - 1, 6]), units="m**2")

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Unpack dimensions
        opt = self.options["options"]
        idx = self.options["idx"]
        n_height = opt["n_height"][idx]
        n_ballast = opt["n_ballasts"][idx]
        shape = self.options["shape"]

        # Unpack values
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0
        h_col = np.sqrt(np.sum(dxyz**2))
        lthick = inputs["layer_thickness"]
        lthick = 0.5 * (lthick[:, :-1] + lthick[:, 1:])

        s_param = inputs["s_in"].flatten()
        s0 = make_float(inputs["s_const1"])  # If we need a constant section at beginning
        s1 = make_float(inputs["s_const2"])  # If we need a constant section at end
        if np.real(s0) > 0:
            icheck = np.where(s_param > s0 + 1e-3)[0][0]
            s_param = np.r_[0.0, np.linspace(s0, s_param[icheck], icheck), s_param[(icheck + 1) :]]
        if np.real(s1) > 0:
            icheck = np.where(s_param < s1 - 1e-3)[0][-1]
            s_param = np.r_[
                s_param[:icheck], np.flipud(np.linspace(s1, s_param[icheck], n_height - icheck - 1)), 1.0
            ]

        outputs["s"] = s_param
        outputs["height"] = h_col
        outputs["section_height"] = np.diff(h_col * s_param)
        outputs["wall_thickness"] = np.sum(lthick, axis=0)
        if shape == "circular":
            outputs["outer_diameter"] = inputs["outer_diameter_in"]
        elif shape == "rectangular":
            outputs["side_length_a"] = inputs["side_length_a_in"]
            outputs["side_length_b"] = inputs["side_length_b_in"]
        outputs["outfitting_factor"] = f_outfit = inputs["outfitting_factor_in"] * np.ones(n_height - 1)
        twall = lthick

        # Check to make sure we have good values
        if np.any(outputs["section_height"] <= 0.0):
            raise ValueError("Section height values must be greater than zero, " + str(outputs["section_height"]))
        if np.any(outputs["wall_thickness"] <= 0.0):
            raise ValueError("Wall thickness values must be greater than zero, " + str(outputs["wall_thickness"]))
        if (shape == "circular") and np.any(outputs["outer_diameter"] <= 0.0):
            raise ValueError("Diameter values must be greater than zero, " + str(outputs["outer_diameter"]))
        if (shape == "rectangular") and (np.any(outputs["side_length_a"] <= 0.0) or np.any(outputs["side_length_b"] <= 0.0)):
            raise ValueError("Rectangular lengths must be greater than zero, length a {}, length b{}".format(outputs["side_length_a"], outputs["side_length_b"]))

        # DETERMINE MATERIAL PROPERTIES IN EACH SECTION
        # Convert to isotropic material
        E = np.mean(inputs["E_mat"], axis=1)
        G = np.mean(inputs["G_mat"], axis=1)
        sigy = inputs["sigma_y_mat"]
        sigu = self.weakest(inputs["sigma_ult_mat"])
        m = inputs["wohler_exp_mat"]
        A = inputs["wohler_A_mat"]
        rho = inputs["rho_mat"]
        cost = inputs["unit_cost_mat"]
        mat_names = discrete_inputs["material_names"]

        # Initialize sectional data
        E_param = np.zeros(twall.shape)
        G_param = np.zeros(twall.shape)
        sigy_param = np.zeros(twall.shape)
        sigu_param = np.zeros(twall.shape)
        m_param = np.zeros(twall.shape)
        A_param = np.zeros(twall.shape)
        rho_param = np.zeros(n_height - 1)
        cost_param = np.zeros(n_height - 1)

        # Loop over materials and associate it with its thickness
        layer_mat = discrete_inputs["layer_materials"]
        for k in range(len(layer_mat)):
            # Get the material name for this layer
            iname = layer_mat[k]

            # Get the index into the material list
            imat = mat_names.index(iname)

            imass = rho[imat] * twall[k, :]

            # For density, take mass weighted layer
            rho_param += imass

            # For cost, take mass weighted layer
            cost_param += imass * cost[imat]

            # Store the value associated with this thickness
            if inputs["E_user"] > 1.0:
                E_param[k, :] = inputs["E_user"]
            else:
                E_param[k, :] = E[imat]

            G_param[k, :] = G[imat]
            sigy_param[k, :] = sigy[imat]
            sigu_param[k, :] = sigu[imat]
            m_param[k, :] = m[imat]
            A_param[k, :] = A[imat]

        # Mass weighted cost (should really weight by radius too)
        cost_param /= rho_param

        # Thickness weighted density (should really weight by radius too)
        rho_param /= twall.sum(axis=0)

        # Mixtures of material properties: https://en.wikipedia.org/wiki/Rule_of_mixtures

        # Volume fraction
        vol_frac = twall / twall.sum(axis=0)[np.newaxis, :]

        # Average of upper and lower bounds
        E_param = self._mixture(E_param, vol_frac)
        G_param = self._mixture(G_param, vol_frac)
        sigy_param = self._mixture(sigy_param, vol_frac)
        sigu_param = self._mixture(sigu_param, vol_frac)
        m_param = self._mixture(m_param, vol_frac)
        A_param = self._mixture(A_param, vol_frac)

        # Store values
        outputs["E"] = E_param
        outputs["G"] = G_param
        outputs["rho"] = rho_param
        outputs["sigma_y"] = sigy_param
        outputs["sigma_ult"] = sigu_param
        outputs["wohler_exp"] = m_param
        outputs["wohler_A"] = A_param
        outputs["unit_cost"] = cost_param

        # Unpack for Elastodyn
        z_param = np.minimum(xyz0[2], xyz1[2]) + (h_col * s_param)
        z = 0.5 * (z_param[:-1] + z_param[1:])
        if shape == "circular":
            D, _ = util.nodal2sectional(outputs["outer_diameter"])
            isection = cs.Tube(D, outputs["wall_thickness"])
        elif shape == "rectangular":
            a, _ = util.nodal2sectional(outputs["side_length_a"])
            b, _ = util.nodal2sectional(outputs["side_length_b"])
            isection = cs.Rectangle(a, b, outputs["wall_thickness"])
        Az, Ixx, Iyy, Jz = isection.Area, isection.Ixx, isection.Iyy, isection.J0
        outputs["z_param"] = z_param
        outputs["sec_loc"] = 0.0 if len(z) == 1 else (z - z[0]) / (z[-1] - z[0])
        # Add outfitting mass to mass density and MofI, but not stiffness
        outputs["mass_den"] = f_outfit * rho_param * Az
        outputs["foreaft_iner"] = f_outfit * rho_param * Ixx
        outputs["sideside_iner"] = f_outfit * rho_param * Iyy
        outputs["foreaft_stff"] = E_param * Ixx
        outputs["sideside_stff"] = E_param * Iyy
        outputs["tor_stff"] = G_param * Jz
        outputs["axial_stff"] = E_param * Az

        # While the sections are simple, store cross section info for fatigue
        if len(z) == 1:
            try:
                # Numpy v1/2 clash
                cross_section_xz = 2.0 * np.trapezoid(outputs["wall_thickness"]*np.ones(z_param.shape), z_param)
            except AttributeError:
                cross_section_xz = 2.0 * np.trapz(outputs["wall_thickness"]*np.ones(z_param.shape), z_param)
        else:
            try:
                cross_section_xz = 2.0 * np.trapezoid(outputs["wall_thickness"], z)
            except AttributeError:
                cross_section_xz = 2.0 * np.trapz(outputs["wall_thickness"], z)
            
        ax_load2stress = np.zeros([n_height - 1, 6])
        sh_load2stress = np.zeros([n_height - 1, 6])
        if cross_section_xz == 0.0:
            raise ValueError("The member has no wall thickness")
        ax_load2stress[:, 0] = 1.0 / cross_section_xz
        ax_load2stress[:, 1] = 1.0 / cross_section_xz
        ax_load2stress[:, 2] = 1.0 / isection.Area
        ax_load2stress[:, 3] = 1.0 / isection.Sx
        ax_load2stress[:, 4] = 1.0 / isection.Sy
        sh_load2stress[:, 0] = 1.0 / isection.Asx
        sh_load2stress[:, 1] = 1.0 / isection.Asy
        sh_load2stress[:, 5] = 1.0 / isection.C
        outputs["axial_load2stress"] = ax_load2stress
        outputs["shear_load2stress"] = sh_load2stress

        # Loop over materials and associate it with its thickness
        rho_ballast = np.zeros(n_ballast)
        cost_ballast = np.zeros(n_ballast)
        ballast_mat = discrete_inputs["ballast_materials"]
        for k in range(n_ballast):
            # Get the material name for this layer
            iname = ballast_mat[k]

            if iname.find("water") >= 0 or iname == "":
                rho_ballast[k] = make_float(inputs["rho_water"])
                continue

            # Get the index into the material list
            imat = mat_names.index(iname)

            # Store values
            rho_ballast[k] = rho[imat]
            cost_ballast[k] = cost[imat]

        outputs["ballast_density"] = rho_ballast
        outputs["ballast_unit_cost"] = cost_ballast

    @staticmethod
    def weakest(sigma):
        """Smallest strength of the three directions of each material."""
        return -np.array([util.largest(-v) for v in sigma])

    def setup_partials(self):
        opt, idx = self.options["options"], self.options["idx"]
        n_height = opt["n_height"][idx]
        nodes, sections = np.arange(n_height), np.arange(n_height - 1)
        circular = self.options["shape"] == "circular"
        diameters = ["outer_diameter"] if circular else ["side_length_a", "side_length_b"]
        lengths = [k + "_in" for k in diameters]
        joints = ["joint1", "joint2"]
        grid = ["s_in", "s_const1", "s_const2"]

        self.declare_partials(["s", "sec_loc"], grid)
        self.declare_partials("height", joints)
        self.declare_partials(["section_height", "z_param"], grid + joints)
        for k in diameters:
            self.declare_partials(k, k + "_in", rows=nodes, cols=nodes, val=1.0)
        self.declare_partials("wall_thickness", "layer_thickness")
        self.declare_partials("outfitting_factor", "outfitting_factor_in", val=1.0)

        for of, wrt in self.MIXTURES.items():
            self.declare_partials(of, ["layer_thickness", wrt])
        self.declare_partials("E", "E_user")
        self.declare_partials("unit_cost", ["layer_thickness", "unit_cost_mat", "rho_mat"])
        for of, (factor, _) in self.DISTRIBUTED.items():
            self.declare_partials(of, ["layer_thickness"] + lengths)
            self.declare_partials(of, {"rho": ["rho_mat", "outfitting_factor_in"], "E": ["E_mat", "E_user"], "G": "G_mat"}[factor])
        self.declare_partials("axial_load2stress", ["layer_thickness"] + lengths + grid + joints)
        self.declare_partials("shear_load2stress", ["layer_thickness"] + lengths)
        if opt["n_ballasts"][idx] > 0:
            self.declare_partials("ballast_density", ["rho_mat", "rho_water"])
            self.declare_partials("ballast_unit_cost", "unit_cost_mat")

    # Outputs that are a mixture of the properties of the layers, and the properties of the materials
    MIXTURES = {
        "E": "E_mat",
        "G": "G_mat",
        "sigma_y": "sigma_y_mat",
        "sigma_ult": "sigma_ult_mat",
        "wohler_exp": "wohler_exp_mat",
        "wohler_A": "wohler_A_mat",
        "rho": "rho_mat",
    }
    # Outputs that are the product of a material property and a property of the cross section
    DISTRIBUTED = {
        "mass_den": ("rho", "Area"),
        "foreaft_iner": ("rho", "Ixx"),
        "sideside_iner": ("rho", "Iyy"),
        "foreaft_stff": ("E", "Ixx"),
        "sideside_stff": ("E", "Iyy"),
        "tor_stff": ("G", "J0"),
        "axial_stff": ("E", "Area"),
    }

    def _grid_partials(self, inputs):
        """The output s and its Jacobian with respect to s_in, s_const1 and s_const2 (last two columns), as in compute."""
        n = inputs["s_in"].size
        s, J = inputs["s_in"], np.eye(n, n + 2)
        s0, s1 = inputs["s_const1"][0], inputs["s_const2"][0]
        e0, e1 = np.eye(n + 2)[-2:]
        if s0 > 0:
            i = np.where(s > s0 + 1e-3)[0][0]
            J = np.r_[np.zeros((1, n + 2)), np.linspace(e0, J[i], i), J[(i + 1) :]]
            s = np.r_[0.0, np.linspace(s0, s[i], i), s[(i + 1) :]]
        if s1 > 0:
            i = np.where(s < s1 - 1e-3)[0][-1]
            J = np.r_[J[:i], np.linspace(e1, J[i], n - i - 1)[::-1], np.zeros((1, n + 2))]
            s = np.r_[s[:i], np.linspace(s1, s[i], n - i - 1)[::-1], 1.0]
        return s, J

    @staticmethod
    def _mixture(x, f):
        """Mean of the upper and lower bound of a mixture with the volume fractions f.  The lower bound is zero if a layer is."""
        zero = x == 0.0
        lower = np.where(np.any(zero, axis=0), 0.0, 1.0 / np.sum(f / np.where(zero, 1.0, x), axis=0))
        return 0.5 * (np.sum(f * x, axis=0) + lower)

    def _mixture_partials(self, x, twall):
        """Mean of the upper and lower bound of a mixture, and its derivatives with respect to x and the thickness of the layers."""
        total = twall.sum(axis=0)
        f = twall / total
        zero = x == 0.0
        upper = np.sum(f * x, axis=0)
        ratio = 1.0 / np.where(zero, 1.0, x)  # of the lower bound and x
        if np.any(zero):
            ratio, inverse = np.where(zero, 1.0, 0.0), 0.0
            ratio = ratio / np.maximum(np.sum(f * ratio, axis=0), 1e-300)
            lower = np.zeros(total.size)
        else:
            inverse = ratio
            lower = 1.0 / np.sum(f * ratio, axis=0)
            ratio = lower * ratio
        dx = 0.5 * f * (1.0 + ratio**2)
        dt = 0.5 * (x - upper - lower * (lower * inverse - 1.0)) / total
        return 0.5 * (upper + lower), dx, dt

    def compute_partials(self, inputs, partials, discrete_inputs):
        opt, idx = self.options["options"], self.options["idx"]
        n_height, n_layers = opt["n_height"][idx], opt["n_layers"][idx]
        n, n_mat = n_height - 1, self.options["n_mat"]
        circular = self.options["shape"] == "circular"
        sections = np.arange(n)

        # Grid and position
        dxyz = inputs["joint2"] - inputs["joint1"]
        h = np.sqrt(np.sum(dxyz**2))
        s, ds = self._grid_partials(inputs)
        dh = {"joint1": -dxyz / h, "joint2": dxyz / h}
        z0, z1 = inputs["joint1"][2], inputs["joint2"][2]
        dbase = {"joint1": 0.5 if z0 == z1 else float(z0 < z1), "joint2": 0.5 if z0 == z1 else float(z1 < z0)}
        grid = {"s_in": slice(0, n_height), "s_const1": slice(n_height, n_height + 1), "s_const2": slice(n_height + 1, None)}
        mid, dmid = 0.5 * (s[:-1] + s[1:]), 0.5 * (ds[:-1] + ds[1:])
        span = mid[-1] - mid[0]
        for wrt, columns in grid.items():
            partials["s", wrt] = ds[:, columns]
            partials["section_height", wrt] = h * np.diff(ds[:, columns], axis=0)
            partials["z_param", wrt] = h * ds[:, columns]
            if n > 1:
                loc = (mid - mid[0]) / span
                dloc = (dmid - dmid[0] - np.outer(loc, dmid[-1] - dmid[0])) / span
                partials["sec_loc", wrt] = dloc[:, columns]
        for wrt, v in dh.items():
            partials["height", wrt] = v
            partials["section_height", wrt] = np.outer(np.diff(s), v)
            partials["z_param", wrt] = np.outer(s, v) + dbase[wrt] * np.array([0.0, 0.0, 1.0])

        # Thickness of the layers in the sections, from the values at the nodes
        twall = 0.5 * (inputs["layer_thickness"][:, :-1] + inputs["layer_thickness"][:, 1:])
        wall = twall.sum(axis=0)

        def by_layer(dt):
            """Derivatives with respect to layer_thickness from those with respect to the layers in the sections, (n_layers, n)."""
            J = np.zeros((n, n_layers, n_height))
            J[sections, :, sections] = J[sections, :, sections + 1] = 0.5 * np.broadcast_to(dt, (n_layers, n)).T
            return J.reshape(n, -1)

        partials["wall_thickness", "layer_thickness"] = dwall = by_layer(1.0)

        # Material properties.  Layers are rows of dx, and columns of J are materials
        names = discrete_inputs["material_names"]
        imat = [names.index(k) for k in discrete_inputs["layer_materials"]]

        def by_material(dx):
            J = np.zeros((n, n_mat))
            for k, i in enumerate(imat):
                J[:, i] += dx[k]
            return J

        E_user = inputs["E_user"][0]
        sigma = inputs["sigma_ult_mat"]
        weakest = sigma <= sigma.min(axis=1, keepdims=True) * (1.0 + 1e-14)
        weakest = weakest / weakest.sum(axis=1, keepdims=True)  # equal strengths share the derivative
        thirds = np.full((n_mat, 3), 1.0 / 3.0)
        values = {k: inputs[wrt] for k, wrt in self.MIXTURES.items()}
        values.update(E=inputs["E_mat"].mean(axis=1), G=inputs["G_mat"].mean(axis=1), sigma_ult=self.weakest(sigma))
        directions = {"E": thirds, "G": thirds, "sigma_ult": weakest}

        y, dmaterial, dthickness = {}, {}, {}
        for of, wrt in self.MIXTURES.items():
            x = values[of][imat][:, np.newaxis] * np.ones(n)
            if of == "rho":  # mean weighted by thickness
                y[of], dx = np.sum(x * twall, axis=0) / wall, twall / wall
                dt = (x - y[of]) / wall
            else:
                if of == "E" and E_user > 1.0:
                    x = np.full((n_layers, n), E_user)
                y[of], dx, dt = self._mixture_partials(x, twall)
            J = by_material(dx)
            if of == "E":
                partials["E", "E_user"] = dE_user = np.full((n, 1), float(E_user > 1.0))
                J = J * (E_user <= 1.0)
            if of in directions:
                J = (J[:, :, np.newaxis] * directions[of]).reshape(n, -1)
            partials[of, wrt] = dmaterial[of] = J
            partials[of, "layer_thickness"] = dthickness[of] = by_layer(dt)

        rho, cost = (inputs[k][imat][:, np.newaxis] for k in ("rho_mat", "unit_cost_mat"))
        mass = np.sum(rho * twall, axis=0)
        mean_cost = np.sum(rho * cost * twall, axis=0) / mass
        partials["unit_cost", "unit_cost_mat"] = by_material(rho * twall / mass)
        partials["unit_cost", "rho_mat"] = by_material((cost - mean_cost) * twall / mass)
        partials["unit_cost", "layer_thickness"] = by_layer(rho * (cost - mean_cost) / mass)

        # Cross sections
        lengths = ["outer_diameter_in"] if circular else ["side_length_a_in", "side_length_b_in"]
        x = [0.5 * (inputs[k][:-1] + inputs[k][1:]) for k in lengths] + [wall]
        properties = ("Area", "Ixx", "Iyy", "J0", "Sx", "Sy", "Asx", "Asy", "C")
        section, dsection = section_partials(cs.Tube if circular else cs.Rectangle, x, properties)
        dnodes = np.zeros((n, n_height))
        dnodes[sections, sections] = dnodes[sections, sections + 1] = 0.5
        dX = {}
        for name in properties:
            for k, wrt in enumerate(lengths):
                dX[name, wrt] = dsection[k][name][:, np.newaxis] * dnodes
            dX[name, "layer_thickness"] = dsection[-1][name][:, np.newaxis] * dwall

        outfit = inputs["outfitting_factor_in"][0]
        for of, (factor, name) in self.DISTRIBUTED.items():
            scale = outfit if factor == "rho" else 1.0
            f, X = scale * y[factor][:, np.newaxis], section[name][:, np.newaxis]
            for wrt in lengths:
                partials[of, wrt] = f * dX[name, wrt]
            partials[of, "layer_thickness"] = f * dX[name, "layer_thickness"] + scale * X * dthickness[factor]
            partials[of, self.MIXTURES[factor]] = scale * X * dmaterial[factor]
            if factor == "rho":
                partials[of, "outfitting_factor_in"] = y["rho"] * section[name]
            elif factor == "E":
                partials[of, "E_user"] = X * dE_user

        # Conversion of loads to stresses
        for of, columns in (("axial_load2stress", {2: "Area", 3: "Sx", 4: "Sy"}), ("shear_load2stress", {0: "Asx", 1: "Asy", 5: "C"})):
            for wrt in lengths + ["layer_thickness"]:
                J = np.zeros((n, 6, inputs[wrt].size))
                for k, name in columns.items():
                    J[:, k] = -dX[name, wrt] / section[name][:, np.newaxis] ** 2
                partials[of, wrt] = J.reshape(6 * n, -1)

        # The first two columns have the area of the wall in a side view
        if n > 1:
            side, step, dstep = wall[:-1] + wall[1:], np.diff(mid), np.diff(dmid, axis=0)
            dside = dwall[:-1] + dwall[1:]
        else:
            side, step, dstep, dside = 2.0 * wall, np.diff(s), np.diff(ds, axis=0), 2.0 * dwall
        area = h * side @ step
        darea = {wrt: h * side @ dstep[:, columns] for wrt, columns in grid.items()}
        darea.update({wrt: side @ step * v for wrt, v in dh.items()})
        darea["layer_thickness"] = h * step @ dside
        for wrt, v in darea.items():
            J = np.zeros((n, 6, v.size)) if wrt != "layer_thickness" else partials["axial_load2stress", wrt].reshape(n, 6, -1).copy()
            J[:, :2] = -v / area**2
            partials["axial_load2stress", wrt] = J.reshape(6 * n, -1)

        for k, name in enumerate(discrete_inputs["ballast_materials"][: opt["n_ballasts"][idx]]):
            water = name.find("water") >= 0 or name == ""
            row = np.zeros(n_mat) if water else np.eye(n_mat)[names.index(name)]
            partials["ballast_density", "rho_mat"][k, :] = row
            partials["ballast_density", "rho_water"][k, :] = float(water)
            partials["ballast_unit_cost", "unit_cost_mat"][k, :] = row


class MemberDiscretization(ExplicitComponent):
    """
    Discretize geometry into finite element nodes

    Parameters
    ----------
    s : numpy array[n_height_tow]
        1D array of the non-dimensional grid defined along the member axis (0-member base,
        1-member top)
    member_shape_variables : list
        A list of shape variables to discretize, can be
        outer_diameter : numpy array[n_height], [m]
            cylinder diameter at corresponding locations
        side_length_a, b : numpy array[n_height], [m]
            side lengths for rectangle shape at corresponding locations
    wall_thickness : numpy array[n_height-1], [m]
        shell thickness at corresponding locations
    E : numpy array[n_height-1], [Pa]
        Isotropic Youngs modulus of the materials along the member sections.
    G : numpy array[n_height-1], [Pa]
        Isotropic shear modulus of the materials along the member sections.
    sigma_y : numpy array[n_height-1], [Pa]
        Isotropic yield strength of the materials along the member sections.
    rho : numpy array[n_height-1], [kg/m**3]
        Density of the materials along the member sections.
    unit_cost : numpy array[n_height-1], [USD/kg]
        Unit costs of the materials along the member sections.
    outfitting_factor : numpy array[n_height-1]
        Additional outfitting multiplier in each section

    Returns
    -------
    s_full : numpy array[n_full]
        non-dimensional locations along member
    z_full : numpy array[n_full], [m]
        dimensional locations along member axis
    Depending on the input
    outer_diameter_full : numpy array[n_full], [m]
        cylinder diameter at corresponding locations
    OR
    side_length_a/b_full : numpy array[n_full], [m]
        cylinder diameter at corresponding locations
    t_full : numpy array[n_full-1], [m]
        shell thickness at corresponding locations
    E_full : numpy array[n_full-1], [Pa]
        Isotropic Youngs modulus of the materials along the member sections.
    G_full : numpy array[n_full-1], [Pa]
        Isotropic shear modulus of the materials along the member sections.
    sigma_y_full : numpy array[n_full-1], [Pa]
        Isotropic yield strength of the materials along the member sections.
    rho_full : numpy array[n_full-1], [kg/m**3]
        Density of the materials along the member sections.
    unit_cost_full : numpy array[n_full-1], [USD/kg]
        Unit costs of the materials along the member sections.
    nu_full : numpy array[n_full-1]
        Poisson's ratio assuming isotropic material
    outfitting_full : numpy array[n_full-1]
        Additional outfitting multiplier in each section

    """

    """discretize geometry into finite element nodes"""

    def initialize(self):
        self.options.declare("n_height")
        self.options.declare("n_refine", default=NREFINE_DEFAULT)
        self.options.declare("member_shape_variables")

    def setup(self):
        n_height = self.options["n_height"]
        n_full = get_nfull(n_height, nref=self.options["n_refine"])
        member_shape_variables = self.options["member_shape_variables"]

        self.add_input("s", val=np.zeros(n_height))
        self.add_input("height", val=0.0, units="m")
        for dv in member_shape_variables:
            if "diameter" in dv or "length" in dv:
                self.add_input(dv, np.zeros(n_height), units="m")
            else:
                self.add_input(dv, np.zeros(n_height))
        self.add_input("wall_thickness", np.zeros(n_height - 1), units="m")
        self.add_input("E", val=np.zeros(n_height - 1), units="Pa")
        self.add_input("G", val=np.zeros(n_height - 1), units="Pa")
        self.add_input("sigma_y", val=np.zeros(n_height - 1), units="Pa")
        self.add_input("rho", val=np.zeros(n_height - 1), units="kg/m**3")
        self.add_input("unit_cost", val=np.zeros(n_height - 1), units="USD/kg")
        self.add_input("outfitting_factor", val=np.ones(n_height - 1))
        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")

        self.add_output("s_full", np.zeros(n_full), units="m")
        self.add_output("z_full", np.zeros(n_full), units="m")
        # self.add_output("d_full", np.zeros(n_full), units="m")
        for dv in member_shape_variables:
            if "diameter" in dv or "length" in dv:
                self.add_output(dv+"_full", np.zeros(n_full), units="m")
            else:
                self.add_output(dv+"_full", np.zeros(n_full))
        self.add_output("t_full", np.zeros(n_full - 1), units="m")
        self.add_output("E_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_output("G_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_output("nu_full", val=np.zeros(n_full - 1))
        self.add_output("sigma_y_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_output("rho_full", val=np.zeros(n_full - 1), units="kg/m**3")
        self.add_output("unit_cost_full", val=np.zeros(n_full - 1), units="USD/kg")
        self.add_output("outfitting_full", val=np.ones(n_full - 1))
        self.add_output("nodes_r", np.zeros(n_full), units="m")
        self.add_output("nodes_xyz", np.zeros((n_full, 3)), units="m")
        self.add_output("z_global", np.zeros(n_full), units="m")


    def compute(self, inputs, outputs):
        # Unpack inputs
        s_param = inputs["s"]
        n_refine = int(np.round(self.options["n_refine"]))
        member_shape_variables = self.options["member_shape_variables"]

        # TODO: Put these somewhere
        # Create constraint output that draft is less than water depth
        # outputs["draft_margin"] = draft / inputs["max_draft"]

        # Make sure freeboard is more than 20% of Hsig_wave (DNV-OS-J101)
        # outputs["wave_height_freeboard_ratio"] = inputs["Hsig_wave"] / (np.abs(freeboard) + eps)

        # Have to regine each element one at a time so that we preserve input nodes
        s_full = np.array([])
        for k in range(s_param.size - 1):
            sref = np.linspace(s_param[k], s_param[k + 1], n_refine + 1)
            s_full = np.append(s_full, sref)
        s_full = np.unique(s_full)
        s_section = 0.5 * (s_full[:-1] + s_full[1:])

        # Assuming straight (non-curved) members, set dimensional z along the axis
        outputs["s_full"] = s_full
        outputs["z_full"] = s_full * inputs["height"]

        # Account for intersections with ghost values

        # All other parameters
        for dv in member_shape_variables:
            outputs[dv+"_full"] = np.interp(s_full, s_param, inputs[dv])
        outputs["t_full"] = util.sectionalInterp(s_section, s_param, inputs["wall_thickness"])
        outputs["rho_full"] = util.sectionalInterp(s_section, s_param, inputs["rho"])
        outputs["E_full"] = util.sectionalInterp(s_section, s_param, inputs["E"])
        outputs["G_full"] = util.sectionalInterp(s_section, s_param, inputs["G"])
        outputs["sigma_y_full"] = util.sectionalInterp(s_section, s_param, inputs["sigma_y"])
        outputs["unit_cost_full"] = util.sectionalInterp(s_section, s_param, inputs["unit_cost"])
        outputs["outfitting_full"] = util.sectionalInterp(s_section, s_param, inputs["outfitting_factor"])
        outputs["nu_full"] = 0.5 * outputs["E_full"] / outputs["G_full"] - 1.0

        # Nodal output
        # TODO: this nodes_r really should belong somewhere else, it does not fit into discretization purpose.
        if "outer_diameter" in member_shape_variables:
            outputs["nodes_r"] = 0.5 * outputs["outer_diameter_full"]
        else:
            # TODO: double check if using the longer side for rectangular is reasonble, although this likely is only used by tower and monopile so unlikely to be called
            outputs["nodes_r"] = 0.5 * np.maximum(outputs["side_length_a_full"], outputs["side_length_b_full"])
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0
        outputs["nodes_xyz"] = xyz = np.outer(s_full, dxyz) + xyz0[np.newaxis, :]
        outputs["z_global"] = xyz[:, -1]

    def setup_partials(self):
        n_height = self.options["n_height"]
        n_refine = int(np.round(self.options["n_refine"]))
        n_full = get_nfull(n_height, nref=n_refine)
        nodes = np.arange(n_full)

        # Nodes are at fixed fractions of the intervals of s, so that values in between do not change with s
        lower = np.minimum(nodes // n_refine, n_height - 2)
        upper = nodes / n_refine - lower
        self.lower, self.fraction = lower, np.r_[1.0 - upper, upper]
        between = dict(rows=np.r_[nodes, nodes], cols=np.r_[lower, lower + 1])
        self.declare_partials("s_full", "s", val=self.fraction, **between)
        self.declare_partials("z_full", "s", **between)
        self.declare_partials("z_full", "height")
        shapes = self.options["member_shape_variables"]
        for dv in shapes:
            self.declare_partials(dv + "_full", dv, val=self.fraction, **between)
        if "outer_diameter" in shapes:
            self.declare_partials("nodes_r", "outer_diameter", val=0.5 * self.fraction, **between)
        else:
            self.declare_partials("nodes_r", ["side_length_a", "side_length_b"], **between)

        section = dict(rows=nodes[:-1], cols=nodes[:-1] // n_refine)
        self.declare_partials("t_full", "wall_thickness", val=1.0, **section)
        self.declare_partials("outfitting_full", "outfitting_factor", val=1.0, **section)
        for k in ("rho", "E", "G", "sigma_y", "unit_cost"):
            self.declare_partials(k + "_full", k, val=1.0, **section)
        self.declare_partials("nu_full", ["E", "G"], **section)

        self.declare_partials("nodes_xyz", "s", rows=(3 * between["rows"][:, np.newaxis] + np.arange(3)).ravel(), cols=np.repeat(between["cols"], 3))
        self.declare_partials("z_global", "s", **between)
        self.declare_partials("nodes_xyz", ["joint1", "joint2"], rows=np.arange(3 * n_full), cols=np.tile(np.arange(3), n_full))
        self.declare_partials("z_global", ["joint1", "joint2"], rows=nodes, cols=np.full(n_full, 2))

    def compute_partials(self, inputs, partials):
        fraction, lower = self.fraction, self.lower
        n_refine = int(np.round(self.options["n_refine"]))
        n_full = lower.size

        def full(x):
            return fraction[:n_full] * x[lower] + fraction[n_full:] * x[lower + 1]

        s_full = full(inputs["s"])
        partials["z_full", "s"] = fraction * inputs["height"]
        partials["z_full", "height"] = s_full
        if "outer_diameter" not in self.options["member_shape_variables"]:
            a, b = full(inputs["side_length_a"]), full(inputs["side_length_b"])
            a_side = np.where(np.isclose(a, b, rtol=1e-14, atol=0.0), 0.5, np.where(a > b, 1.0, 0.0))
            partials["nodes_r", "side_length_a"] = 0.5 * np.tile(a_side, 2) * fraction
            partials["nodes_r", "side_length_b"] = 0.5 * np.tile(1.0 - a_side, 2) * fraction

        section = np.arange(n_full - 1) // n_refine
        E, G = inputs["E"][section], inputs["G"][section]
        partials["nu_full", "E"] = 0.5 / G
        partials["nu_full", "G"] = -0.5 * E / G**2

        dxyz = inputs["joint2"] - inputs["joint1"]
        partials["nodes_xyz", "s"] = np.outer(fraction, dxyz).ravel()
        partials["z_global", "s"] = fraction * dxyz[2]
        for wrt, v in (("joint1", 1.0 - s_full), ("joint2", s_full)):
            partials["nodes_xyz", wrt] = np.repeat(v, 3)
            partials["z_global", wrt] = v


def can_fabrication(Rb, Rt, H):
    """Length of the plasma cuts and difficulty of rolling the plates for conical cans with the radii Rb and Rt and the height H."""
    taper = np.minimum(Rb / Rt, Rt / Rb)
    cutLengths = 2.0 * np.sqrt((Rt - Rb) ** 2.0 + H**2.0)  # Factor of 2 for both sides
    # Difficulty factor based on tapering with logistic function
    theta_F = 4.0 - 3.0 / (1 + np.exp(-5.0 * (taper - 0.75)))
    return cutLengths, theta_F


class ShellMassCost(ExplicitComponent):
    """
    Compute cylinder cost and mass properties

    Parameters
    ----------
    outer_diameter_full : numpy array[n_full], [m]
        cylinder diameter at corresponding locations
    t_full : numpy array[n_full-1], [m]
        shell thickness at corresponding locations
    z_full : numpy array[n_full], [m]
        parameterized locations along cylinder, linear lofting between
    E_full : numpy array[n_full-1], [Pa]
        Isotropic Youngs modulus of the materials along the member sections.
    G_full : numpy array[n_full-1], [Pa]
        Isotropic shear modulus of the materials along the member sections.
    sigma_y_full : numpy array[n_full-1], [Pa]
        Isotropic yield strength of the materials along the member sections.
    rho_full : numpy array[n_full-1], [kg/m**3]
        Density of the materials along the member sections.
    rho : numpy array[n_full-1], [kg/m**3]
        material density
    outfitting_full : numpy array[n_full-1]
        Multiplier that accounts for secondary structure mass inside of cylinder
    material_cost_rate : numpy array[n_full-1], [USD/kg]
        Raw material cost rate: steel $1.1/kg, aluminum $3.5/kg
    labor_cost_rate : float, [USD/min]
        Labor cost rate
    painting_cost_rate : float, [USD/m/m]
        Painting / surface finishing cost rate
    shell_mass_user : float [kg]
        User override of total cylinder mass

    Returns
    -------
    shell_cost : float, [USD]
        Total cylinder cost
    shell_mass : numpy array[n_full-1], [kg]
        Total cylinder mass
    shell_z_cg : float, [m]
        z-position of center of mass of cylinder
    shell_I_base : numpy array[6], [kg*m**2]
        mass moment of inertia of cylinder about base [xx yy zz xy xz yz]

    """

    def initialize(self):
        self.options.declare("n_full")

    def setup(self):
        n_full = self.options["n_full"]

        self.add_input("s_full", np.zeros(n_full), units="m")
        self.add_input("s_ghost1", 0.0)
        self.add_input("s_ghost2", 1.0)
        self.add_input("outer_diameter_full", val=np.zeros(n_full), units="m")
        self.add_input("t_full", val=np.zeros(n_full - 1), units="m")
        self.add_input("z_full", val=np.zeros(n_full), units="m")
        self.add_input("E_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("G_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("sigma_y_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("rho_full", val=np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("outfitting_full", val=np.ones(n_full - 1))
        self.add_input("unit_cost_full", val=np.zeros(n_full - 1), units="USD/kg")
        self.add_input("labor_cost_rate", 0.0, units="USD/min")
        self.add_input("painting_cost_rate", 0.0, units="USD/m/m")
        self.add_input("shell_mass_user", val=0.0, units="kg")        

        self.add_output("labor_hours", val=0.0, units="h")
        self.add_output("shell_cost", val=0.0, units="USD")
        self.add_output("shell_mass", val=0.0, units="kg")
        self.add_output("shell_z_cg", val=0.0, units="m")
        self.add_output("shell_I_base", np.zeros(6), units="kg*m**2")
        self.add_output("section_D", np.zeros(n_full - 1), units="m")
        self.add_output("section_t", np.zeros(n_full - 1), units="m")
        self.add_output("section_A", np.zeros(n_full - 1), units="m**2")
        self.add_output("section_Asx", np.zeros(n_full - 1), units="m**2")
        self.add_output("section_Asy", np.zeros(n_full - 1), units="m**2")
        self.add_output("section_Ixx", np.zeros(n_full - 1), units="kg*m**2")
        self.add_output("section_Iyy", np.zeros(n_full - 1), units="kg*m**2")
        self.add_output("section_J0", np.zeros(n_full - 1), units="kg*m**2")
        self.add_output("section_rho", np.zeros(n_full - 1), units="kg/m**3")
        self.add_output("section_E", np.zeros(n_full - 1), units="Pa")
        self.add_output("section_G", np.zeros(n_full - 1), units="Pa")
        self.add_output("section_sigma_y", np.zeros(n_full - 1), units="Pa")

    def compute(self, inputs, outputs):
        # Unpack inputs
        s_full = inputs["s_full"]
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])
        outer_diameter_full = inputs["outer_diameter_full"]
        t_full = inputs["t_full"]
        rho = inputs["rho_full"]
        Emat = inputs["E_full"]
        Gmat = inputs["G_full"]
        sigymat = inputs["sigma_y_full"]
        coeff = inputs["outfitting_full"]
        d_sec, _ = util.nodal2sectional(outer_diameter_full)
        mass_user = make_float(inputs["shell_mass_user"])

        mysections = []
        itube = cs.Tube(d_sec, t_full)
        for k in range(d_sec.size):
            iprop = CircCrossSection(
                D=d_sec[k],
                t= t_full[k],
                A= itube.Area[k],
                Ixx= itube.Ixx[k],
                Iyy= itube.Iyy[k],
                J0= itube.J0[k],
                Asx=itube.Asx[k],
                Asy=itube.Asy[k],
                rho=coeff[k] * rho[k],
                E=Emat[k],
                G=Gmat[k],
                sigy=sigymat[k],
            )
            mysections.append(iprop)

        # Adjust for ghost sections
        if s_ghost1 > 0.0:
            for s in range(d_sec.size):
                if s_full[s + 1] < s_ghost1:
                    mysections[s].make_ghost()

        if s_ghost2 < 1.0:
            for s in range(d_sec.size):
                if s_full[s] > s_ghost2:
                    mysections[s].make_ghost()

        # Store sectional output
        outputs["section_D"] = np.array([m.D for m in mysections])
        outputs["section_t"] = np.array([m.t for m in mysections])
        outputs["section_A"] = np.array([m.A for m in mysections])
        outputs["section_Asx"] = np.array([m.Asx for m in mysections])
        outputs["section_Asy"] = np.array([m.Asy for m in mysections])
        outputs["section_Ixx"] = np.array([m.Ixx for m in mysections])
        outputs["section_Iyy"] = np.array([m.Iyy for m in mysections])
        outputs["section_J0"] = np.array([m.J0 for m in mysections])
        outputs["section_rho"] = np.array([m.rho for m in mysections])
        outputs["section_E"] = np.array([m.E for m in mysections])
        outputs["section_G"] = np.array([m.G for m in mysections])
        outputs["section_sigma_y"] = np.array([m.sigy for m in mysections])

        # Shell mass properties with new interpolation in case ghost nodes were added
        s_grid = np.unique(np.r_[s_ghost1, s_full, s_ghost2])
        s_section = 0.5 * (s_grid[:-1] + s_grid[1:])
        R = np.interp(s_grid, s_full, 0.5 * outer_diameter_full)
        Rb = R[:-1]
        Rt = R[1:]
        zz = np.interp(s_grid, s_full, inputs["z_full"])
        H = np.diff(zz)
        t_full = util.sectionalInterp(s_section, s_full, inputs["t_full"])
        rho = util.sectionalInterp(s_section, s_full, inputs["rho_full"])
        rho[s_section < s_ghost1] = 0.0
        rho[s_section > s_ghost2] = 0.0
        coeff = util.sectionalInterp(s_section, s_full, coeff)
        k_m = util.sectionalInterp(s_section, s_full, inputs["unit_cost_full"])

        # Total mass of cylinder
        V_shell = frustum.frustumShellVol(Rb, Rt, t_full, H)
        mass = coeff * rho * V_shell
        coeff_user = 1.0 if np.real(mass_user) == 0.0 else mass_user/mass.sum()
        mass *= coeff_user
        outputs["shell_mass"] = mass.sum()

        # Center of mass
        cm_section = zz[:-1] + frustum.frustumShellCG(Rb, Rt, t_full, H)
        outputs["shell_z_cg"] = np.dot(cm_section, mass) / mass.sum()

        # Moments of inertia
        J0_section = coeff_user * coeff * rho * frustum.frustumShellIzz(Rb, Rt, t_full, H)
        Ixx_section = Iyy_section = coeff_user * coeff * rho * frustum.frustumShellIxx(Rb, Rt, t_full, H)

        # Sum up each cylinder section using parallel axis theorem
        I_base = np.zeros((3, 3))
        for k in range(J0_section.size):
            R = np.array([0.0, 0.0, cm_section[k] - zz[0]])
            Icg = util.assembleI([Ixx_section[k], Iyy_section[k], J0_section[k], 0.0, 0.0, 0.0])

            I_base += Icg + mass[k] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        outputs["shell_I_base"] = util.unassembleI(I_base)

        # Compute costs based on "Optimum Design of Steel Structures" by Farkas and Jarmai
        R_ave = 0.5 * (Rb + Rt)
        nsec = t_full.size
        mshell = rho * V_shell
        mshell_tot = np.sum(rho * V_shell)
        # k_m = inputs["unit_cost_full"]  # 1.1 # USD / kg carbon steel plate
        k_f = inputs["labor_cost_rate"]  # 1.0 # USD / min labor
        k_p = inputs["painting_cost_rate"]  # USD / m^2 painting
        k_e = 0.064  # Industrial electricity rate $/kWh https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a
        e_f = 15.9  # Electricity usage kWh/kg for steel
        e_fo = 26.9  # Electricity usage kWh/kg for stainless steel

        # Cost Step 1) Cutting flat plates for taper using plasma cutter
        # Cost Step 2) Rolling plates
        # Cost Step 3) Welding rolled plates into shells
        cutLengths, theta_F = can_fabrication(Rb, Rt, H)
        # Cost Step 4) Circumferential welds to join cans together
        theta_A = 2.0

        # Labor hours
        labor_minutes = (
            manufacture.steel_cutting_plasma_time(cutLengths, t_full)
            + manufacture.steel_rolling_time(theta_F, R_ave, t_full)
            + manufacture.steel_butt_welding_time(theta_A, nsec, mshell_tot, cutLengths, t_full)
            + manufacture.steel_butt_welding_time(theta_A, nsec, mshell_tot, 2 * np.pi * Rb[1:], t_full[1:])
        )
        outputs["labor_hours"] = labor_minutes / 60.0
        
        # Labor-based expenses
        K_f = k_f * labor_minutes
        
        # Cost step 5) Painting- outside and inside
        theta_p = 2
        K_p = k_p * theta_p * 2 * (2 * np.pi * R_ave * H).sum()

        # Cost step 6) Outfitting with electricity usage
        K_o = np.sum(1.5 * k_m * (coeff - 1.0) * mshell)

        # Material cost with waste fraction, but without outfitting,
        K_m = 1.21 * np.sum(k_m * mshell)

        # Electricity usage
        K_e = np.sum(k_e * (e_f * mshell + e_fo * (coeff - 1.0) * mshell))

        # Assemble all costs for now
        tempSum = K_m + K_e + K_o + K_p + K_f

        # Capital cost share from BLS MFP by NAICS
        K_c = 0.118 * tempSum / (1.0 - 0.118)

        outputs["shell_cost"] = tempSum + K_c

    # Outputs of each section and the names of the properties of the cross section or the inputs that they are equal to
    SECTION = {"section_A": "Area", **{"section_" + k: k for k in ("Asx", "Asy", "Ixx", "Iyy", "J0")}}
    MATERIAL = {"section_E": "E_full", "section_G": "G_full", "section_sigma_y": "sigma_y_full"}

    def setup_partials(self):
        n = self.options["n_full"] - 1
        section = np.arange(n)
        diagonal = dict(rows=section, cols=section)
        nodes = dict(rows=np.r_[section, section], cols=np.r_[section, section + 1])
        self.declare_partials(["section_D"] + list(self.SECTION), "outer_diameter_full", **nodes)
        self.declare_partials(["section_t"] + list(self.SECTION), "t_full", **diagonal)
        self.declare_partials("section_rho", ["rho_full", "outfitting_full"], **diagonal)
        for of, wrt in self.MATERIAL.items():
            self.declare_partials(of, wrt, **diagonal)

        geometry = ["s_full", "s_ghost1", "s_ghost2", "outer_diameter_full", "t_full", "z_full", "rho_full"]
        self.declare_partials(["shell_mass", "shell_z_cg", "shell_cost"], geometry + ["outfitting_full"])
        self.declare_partials("labor_hours", geometry)
        self.declare_partials("shell_cost", ["unit_cost_full", "labor_cost_rate", "painting_cost_rate"])
        self.declare_partials("shell_mass", "shell_mass_user")
        for wrt in geometry + ["outfitting_full", "shell_mass_user"]:  # the products of inertia are zero
            size = self._var_rel2meta[wrt]["size"]
            self.declare_partials("shell_I_base", wrt, rows=np.repeat(np.arange(3), size), cols=np.tile(np.arange(size), 3))

    @staticmethod
    def _by_section(Rb, Rt, t, H):
        """Properties of each section, and its labor time except for the part that depends on the total mass."""
        cutLengths, theta_F = can_fabrication(Rb, Rt, H)
        R_ave = 0.5 * (Rb + Rt)
        seam = 2 * np.pi * Rb * (np.arange(Rb.size) > 0)  # weld to the section below
        cut, theta_F, R, seam, thick = (v[:, np.newaxis] for v in (cutLengths, theta_F, R_ave, seam, t))
        nothing = np.zeros(thick.shape)
        return {
            "V": frustum.frustumShellVol(Rb, Rt, t, H),
            "cg": frustum.frustumShellCG(Rb, Rt, t, H),
            "Izz": frustum.frustumShellIzz(Rb, Rt, t, H),
            "Ixx": frustum.frustumShellIxx(Rb, Rt, t, H),
            "area": 2 * np.pi * R_ave * H,
            "labor": manufacture.steel_cutting_plasma_time(cut, thick, axis=1)
            + manufacture.steel_rolling_time(theta_F, R, thick, axis=1)
            + manufacture.steel_butt_welding_time(0.0, 1, nothing, cut, thick, axis=1)
            + manufacture.steel_butt_welding_time(0.0, 1, nothing, seam, thick, axis=1),
        }

    def compute_partials(self, inputs, partials):
        s_full, d, z = inputs["s_full"], inputs["outer_diameter_full"], inputs["z_full"]
        s_ghost1, s_ghost2 = inputs["s_ghost1"][0], inputs["s_ghost2"][0]
        n = d.size - 1

        # Cross sections.  Ghost sections have fixed properties, and a multiple of the stiffness of the material
        x = [0.5 * (d[:-1] + d[1:]), inputs["t_full"]]
        _, (dD, dt) = section_partials(cs.Tube, x, self.SECTION.values())
        real = ~((s_full[1:] < s_ghost1) & (s_ghost1 > 0.0) | (s_full[:-1] > s_ghost2) & (s_ghost2 < 1.0))
        partials["section_D", "outer_diameter_full"] = 0.5 * np.tile(real, 2)
        partials["section_t", "t_full"] = real
        for of, name in self.SECTION.items():
            partials[of, "outer_diameter_full"] = 0.5 * np.tile(real * dD[name], 2)
            partials[of, "t_full"] = real * dt[name]
        partials["section_rho", "rho_full"] = real * inputs["outfitting_full"]
        partials["section_rho", "outfitting_full"] = real * inputs["rho_full"]
        for of, wrt in self.MATERIAL.items():
            partials[of, wrt] = np.where(real, 1.0, 1e2)

        # Grid with the ends of the ghost sections, as in compute
        s_grid, source = np.unique(np.r_[s_ghost1, s_full, s_ghost2], return_index=True)
        s_section = 0.5 * (s_grid[:-1] + s_grid[1:])
        W, D = util.interp_weights(s_grid, s_full)
        R, zz = W @ (0.5 * d), W @ z
        geometry = [R[:-1], R[1:], None, np.diff(zz)]
        pick = np.clip(np.searchsorted(s_full, s_section, side="right") - 1, 0, n - 1)  # section of each interval
        solid = (s_section >= s_ghost1) & (s_section <= s_ghost2)
        t, coeff, k_m = (inputs[k][pick] for k in ("t_full", "outfitting_full", "unit_cost_full"))
        rho = inputs["rho_full"][pick] * solid
        geometry[2] = t

        y = self._by_section(*geometry)
        dy = []
        with np.complex_step():
            for i in range(4):
                v = self._by_section(*[g + 1j * STEP * (i == k) for k, g in enumerate(geometry)])
                dy.append({k: v[k].imag / STEP for k in v})

        k_f, k_p = inputs["labor_cost_rate"][0], inputs["painting_cost_rate"][0]
        k_e, e_f, e_fo, waste, theta_A, theta_p = 0.064, 15.9, 26.9, 1.21, 2.0, 2.0
        share = 1.0 + 0.118 / (1.0 - 0.118)
        nsec = t.size
        mass, mshell = coeff * rho * y["V"], rho * y["V"]
        total, total_shell = mass.sum(), mshell.sum()
        cm = zz[:-1] + y["cg"]
        z_cg = cm @ mass / total
        arm = cm - zz[0]
        Ixx, Izz = np.sum(coeff * rho * y["Ixx"] + mass * arm**2), np.sum(coeff * rho * y["Izz"])
        user = inputs["shell_mass_user"][0]
        scale = 1.0 if user == 0.0 else user / total
        per_mass = k_m * (waste + 1.5 * (coeff - 1.0)) + k_e * (e_f + e_fo * (coeff - 1.0))
        weld = theta_A * np.sqrt(nsec / total_shell)

        def gradient(dm=0.0, dcm=0.0, dIxx=0.0, dIzz=0.0, dmshell=0.0, dlabor=0.0, dcost=0.0):
            """Rows with derivatives of mass, z_cg, Ixx, Izz, labor time and cost for changes in each section."""
            dscale = 0.0 if user == 0.0 else -scale / total * dm
            dlabor = dlabor + weld * dmshell
            rows = (
                dm if user == 0.0 else 0.0,
                ((cm - z_cg) * dm + mass * dcm) / total,
                scale * (dIxx + arm**2 * dm + 2.0 * mass * arm * dcm) + dscale * Ixx,
                scale * dIzz + dscale * Izz,
                dlabor,
                share * (per_mass * dmshell + dcost + k_f * dlabor),
            )
            return np.array([v * np.ones(nsec) for v in rows])

        geo = [
            gradient(
                dm=coeff * rho * v["V"], dcm=v["cg"], dIxx=coeff * rho * v["Ixx"], dIzz=coeff * rho * v["Izz"],
                dmshell=rho * v["V"], dlabor=v["labor"], dcost=2.0 * theta_p * k_p * v["area"],
            )  # fmt: skip
            for v in dy
        ]
        by_section = {
            "t_full": geo[2],
            "rho_full": solid * gradient(dm=coeff * y["V"], dIxx=coeff * y["Ixx"], dIzz=coeff * y["Izz"], dmshell=y["V"]),
            "outfitting_full": gradient(dm=mshell, dIxx=rho * y["Ixx"], dIzz=rho * y["Izz"], dcost=(1.5 * k_m + k_e * e_fo) * mshell),
            "unit_cost_full": gradient(dcost=(waste + 1.5 * (coeff - 1.0)) * mshell),
        }
        J = {}
        for wrt, v in by_section.items():
            J[wrt] = np.zeros((6, n))
            np.add.at(J[wrt].T, pick, v.T)

        # Radius and height at the points of the grid
        dR, dz = np.zeros((6, s_grid.size)), np.zeros((6, s_grid.size))
        dR[:, :-1], dz[:, :-1] = geo[0], gradient(dcm=1.0) - geo[3]
        dR[:, 1:] += geo[1]
        dz[:, 1:] += geo[3]
        dz[2, 0] -= 2.0 * scale * mass @ arm
        J["outer_diameter_full"] = 0.5 * dR @ W
        J["z_full"] = dz @ W
        ds = dR * (D @ (0.5 * d)) + dz * (D @ z)
        by_source = np.zeros((6, n + 3))
        by_source[:, source] = ds
        J["s_full"] = by_source[:, 1:-1] - ds @ W
        J["s_ghost1"], J["s_ghost2"] = by_source[:, :1], by_source[:, -1:]

        for wrt, v in J.items():
            partials["shell_cost", wrt] = v[5]
            if wrt == "unit_cost_full":
                continue
            partials["shell_mass", wrt], partials["shell_z_cg", wrt] = v[0], v[1]
            partials["shell_I_base", wrt] = v[[2, 2, 3]].ravel()
            if wrt != "outfitting_full":
                partials["labor_hours", wrt] = v[4] / 60.0
        labor = y["labor"].sum() + 2.0 * theta_A * np.sqrt(nsec * total_shell)
        partials["shell_cost", "labor_cost_rate"] = share * labor
        partials["shell_cost", "painting_cost_rate"] = share * 2.0 * theta_p * y["area"].sum()
        partials["shell_mass", "shell_mass_user"] = 0.0 if user == 0.0 else 1.0
        partials["shell_I_base", "shell_mass_user"] = 0.0 if user == 0.0 else np.r_[Ixx, Ixx, Izz] / total


class MemberComplex(MatrixFreeComponent):
    """
    Convert the YAML inputs into more native and easy to use variables.

    Parameters
    ----------
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    grid_axial_joints : numpy array[n_axial]
        non-dimensional locations along member for named axial joints
    height : float, [m]
        Scalar of the member height computed along the z axis.
    s_full : numpy array[n_full]
        non-dimensional locations along member
    z_full : numpy array[n_full], [m]
        dimensional locations along member axis
    outer_diameter_full : numpy array[n_full], [m]
        cylinder diameter at corresponding locations
    t_full : numpy array[n_full-1], [m]
        shell thickness at corresponding locations
    E_full : numpy array[n_full-1], [Pa]
        Isotropic Youngs modulus of the materials along the member sections.
    G_full : numpy array[n_full-1], [Pa]
        Isotropic shear modulus of the materials along the member sections.
    rho_full : numpy array[n_full-1], [kg/m**3]
        Density of the materials along the member sections.
    unit_cost_full : numpy array[n_full-1], [USD/kg]
        Unit costs of the materials along the member sections.
    outfitting_full : numpy array[n_full-1]
        Additional outfitting multiplier in each section
    labor_cost_rate : float, [USD/min]
        Labor cost rate
    painting_cost_rate : float, [USD/m/m]
        Painting / surface finishing cost rate
    bulkhead_grid : numpy array[n_bulk]
        Non-dimensional locations of the bulkheads
    bulkhead_thickness : numpy array[n_bulk], [m]
        Thickness of the bulkheads at the gridded locations
    ring_stiffener_web_height : float, [m]
        height of stiffener web (base of T)
    ring_stiffener_web_thickness : float, [m]
        thickness of stiffener web (base of T)
    ring_stiffener_flange_width : float, [m]
        height of stiffener flange (top of T)
    ring_stiffener_flange_thickness : float, [m]
        thickness of stiffener flange (top of T)
    ring_stiffener_spacing : float
        non-dimensional distance from one ring stiffener to another
    axial_stiffener_web_height : float, [m]
        height of stiffener web (base of T)
    axial_stiffener_web_thickness : float, [m]
        thickness of stiffener web (base of T)
    axial_stiffener_flange_width : float, [m]
        height of stiffener flange (top of T)
    axial_stiffener_flange_thickness : float, [m]
        thickness of stiffener flange (top of T)
    axial_stiffener_spacing : float, [rad]
        Angular distance from one axial stiffener to another
    ballast_grid : numpy array[n_ballast,2]
        Non-dimensional start and end points for each ballast segment
    ballast_density : numpy array[n_ballast], [kg/m**3]
        density of ballast material
    ballast_volume : numpy array[n_ballast], [m**3]
        Volume of ballast segments.  Should be non-zero for permanent ballast, zero for variable ballast
    ballast_unit_cost : numpy array[n_ballast], [USD/kg]
        Cost per unit mass of ballast
    total_mass_user : float [kg]
        User override of total cylinder mass

    Returns
    -------
    shell_cost : float, [USD]
        Outer shell cost
    shell_mass : float, [kg]
        Outer shell mass
    shell_z_cg : float, [m]
        z-position of center of mass of member shell
    shell_I_base : numpy array[6], [kg*m**2]
        mass moment of inertia of shell about base [xx yy zz xy xz yz]
    bulkhead_mass : float, [kg]
        mass of column bulkheads
    bulkhead_z_cg : float, [m]
        z-coordinate of center of gravity for all bulkheads
    bulkhead_cost : float, [USD]
        cost of column bulkheads
    bulkhead_I_base : numpy array[6], [kg*m**2]
        Moments of inertia of bulkheads relative to keel point
    stiffener_mass : float, [kg]
        mass of column stiffeners
    stiffener_cost : float, [USD]
        cost of column stiffeners
    stiffener_z_cg : float, [m]
        z-coordinate of center of gravity for all ring stiffeners
    stiffener_I_base : numpy array[6], [kg*m**2]
        Moments of inertia of stiffeners relative to base point
    flange_spacing_ratio : float
        ratio between flange and stiffener spacing
    stiffener_radius_ratio : numpy array[n_full-1]
        ratio between stiffener height and radius
    constr_flange_compactness : float
        Standard check on ring stiffener flange geometry and material properties from API (<1)
    constr_web_compactness : float
        Standard check on ring stiffener web geometry and material properties from API (<1)
    ballast_cost : float, [USD]
        cost of permanent ballast
    ballast_mass : float, [kg]
        mass of permanent ballast
    ballast_z_cg : float, [m]
        z-coordinate or permanent ballast center of gravity
    ballast_height : numpy array[n_ballast]
        Non-dimensional s-coordinate height of each ballast section. Only non-zero here for permanent ballast.
    ballast_I_base : numpy array[6], [kg*m**2]
        Moments of inertia of permanent ballast relative to bottom point
    variable_ballast_capacity : float, [m**3]
        Volume of all spaces for variable ballast
    variable_ballast_Vpts, variable_ballast_spts : numpy array[10 * n_ballast], [m**3]
        Volume of the variable ballast and the non-dimensional position of its surface.  Several spaces fill up one after the
        other, from the first joint on
    constr_ballast_capacity : numpy array[n_ballast]
        Used ballast volume relative to total capacity, must be <= 1.0
    total_mass : float, [kg]
        Total mass of member, including permanent ballast, but without variable ballast
    total_cost : float, [USD]
        Total cost of member, including permanent ballast
    structural_mass : float, [kg]
        Total structural mass of member, which does NOT include ballast
    structural_cost : float, [USD]
        Total structural cost of member, which does NOT include ballast
    z_cg : float, [m]
        z-coordinate of center of gravity for the complete member, including permanent ballast but not variable ballast
    I_total : numpy array[6], [kg*m**2]
        Moments of inertia of member at the center of mass
    s_all : numpy array[npts]
        Final non-dimensional points of all internal member nodes
    center_of_mass : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for member center of mass / gravity
    nodes_xyz : numpy array[npts,3], [m]
        Global dimensional coordinates (x-y-z) for all member nodes in s_all output
    section_D : numpy array[npts-1], [m]
        Cross-sectional diameter of all member segments
    section_t : numpy array[npts-1], [m]
        Cross-sectional effective thickness of all member segments
    section_A : numpy array[npts-1], [m**2]
        Cross-sectional area of all member segments
    section_Asx : numpy array[npts-1], [m**2]
        Cross-sectional shear area in x-direction (member c.s.) of all member segments
    section_Asy : numpy array[npts-1], [m**2]
        Cross-sectional shear area in y-direction (member c.s.) of all member segments
    section_Ixx : numpy array[npts-1], [kg*m**2]
        Cross-sectional moment of inertia about x-axis in member c.s. of all member segments
    section_Iyy : numpy array[npts-1], [kg*m**2]
        Cross-sectional moment of inertia about y-axis in member c.s. of all member segments
    section_J0 : numpy array[npts-1], [kg*m**2]
        Cross-sectional moment of inertia about z-axis in member c.s. of all member segments
    section_rho : numpy array[npts-1], [kg/m**3]
        Cross-sectional density of all member segments
    section_E : numpy array[npts-1], [Pa]
        Cross-sectional Young's modulus (of elasticity) of all member segments
    section_G : numpy array[npts-1], [Pa]
        Cross-sectional shear modulus all member segments
    section_sigma_y : numpy array[npts-1], [Pa]
        Cross-sectional yield stress of all member segments
    section_TorsC : numpy array[npts-1]
        Cross-sectional Torsion constant
    section_L_bay : numpy array[npts-1], [m]
        Distance between ring stiffeners, or the length of the member without them, for the buckling of the shell between them

    """

    def initialize(self):
        self.options.declare("options")
        self.options.declare("idx")
        self.options.declare("n_refine", default=NREFINE_DEFAULT)

    def setup(self):
        opt = self.options["options"]
        idx = self.options["idx"]
        n_height = opt["n_height"][idx]
        n_full = get_nfull(n_height, nref=self.options["n_refine"])
        n_axial = opt["n_axial_joints"][idx]
        n_bulk = opt["n_bulkheads"][idx]
        n_ball = opt["n_ballasts"][idx]
        self.n_max = n_max = get_nmax(opt, idx, nref=self.options["n_refine"])

        # Inputs
        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_input("height", val=0.0, units="m")
        self.add_input("s_full", np.zeros(n_full), units="m")
        self.add_input("z_full", np.zeros(n_full), units="m")
        self.shape = opt["outer_shape"][idx]
        if self.shape == "circular":
            self.add_input("outer_diameter_full", np.zeros(n_full), units="m")
        elif self.shape == "rectangular":
            self.add_input("side_length_a_full", np.zeros(n_full), units="m")
            self.add_input("side_length_b_full", np.zeros(n_full), units="m")
        self.add_input("t_full", np.zeros(n_full - 1), units="m")
        self.add_input("E_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("G_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("rho_full", val=np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("sigma_y_full", val=np.zeros(n_full - 1), units="Pa")
        self.add_input("unit_cost_full", val=np.zeros(n_full - 1), units="USD/kg")
        self.add_input("outfitting_full", val=np.ones(n_full - 1))
        self.add_input("labor_cost_rate", 0.0, units="USD/min")
        self.add_input("painting_cost_rate", 0.0, units="USD/m/m")

        self.add_input("grid_axial_joints", np.zeros(n_axial))

        self.add_input("bulkhead_grid", np.zeros(n_bulk))
        self.add_input("bulkhead_thickness", np.zeros(n_bulk), units="m")

        self.add_input("ring_stiffener_web_height", 0.0, units="m")
        self.add_input("ring_stiffener_web_thickness", 0.0, units="m")
        self.add_input("ring_stiffener_flange_width", 1e-6, units="m")
        self.add_input("ring_stiffener_flange_thickness", 0.0, units="m")
        self.add_input("ring_stiffener_spacing", 0.0)

        self.add_input("axial_stiffener_web_height", 0.0, units="m")
        self.add_input("axial_stiffener_web_thickness", 0.0, units="m")
        self.add_input("axial_stiffener_flange_width", 1e-6, units="m")
        self.add_input("axial_stiffener_flange_thickness", 0.0, units="m")
        self.add_input("axial_stiffener_spacing", 0.0, units="rad")

        self.add_input("ballast_grid", np.zeros((n_ball, 2)))
        self.add_input("ballast_density", np.zeros(n_ball), units="kg/m**3")
        self.add_input("ballast_volume", np.zeros(n_ball), units="m**3")
        self.add_input("ballast_unit_cost", np.zeros(n_ball), units="USD/kg")

        self.add_input("s_ghost1", 0.0)
        self.add_input("s_ghost2", 1.0)

        self.add_input("total_mass_user", val=0.0, units="kg")        
        
        # Outputs
        self.add_output("shell_cost", val=0.0, units="USD")
        self.add_output("shell_mass", val=0.0, units="kg")
        self.add_output("shell_z_cg", val=0.0, units="m")
        self.add_output("shell_I_base", np.zeros(6), units="kg*m**2")

        self.add_output("bulkhead_mass", 0.0, units="kg")
        self.add_output("bulkhead_z_cg", 0.0, units="m")
        self.add_output("bulkhead_cost", 0.0, units="USD")
        self.add_output("bulkhead_I_base", np.zeros(6), units="kg*m**2")

        self.add_output("stiffener_mass", 0.0, units="kg")
        self.add_output("stiffener_z_cg", 0.0, units="m")
        self.add_output("stiffener_cost", 0.0, units="USD")
        self.add_output("stiffener_I_base", np.zeros(6), units="kg*m**2")
        self.add_output("flange_spacing_ratio", 0.0)
        self.add_output("stiffener_radius_ratio", np.zeros(n_full - 1))
        self.add_output("constr_flange_compactness", 0.0)
        self.add_output("constr_web_compactness", 0.0)

        self.add_output("ballast_cost", 0.0, units="USD")
        self.add_output("ballast_mass", 0.0, units="kg")
        self.add_output("ballast_height", np.zeros(n_ball))
        self.add_output("ballast_z_cg", 0.0, units="m")
        self.add_output("ballast_I_base", np.zeros(6), units="kg*m**2")
        self.add_output("variable_ballast_capacity", 0.0, units="m**3")
        self.add_output("variable_ballast_Vpts", val=np.zeros(10 * max(n_ball, 1)), units="m**3")
        self.add_output("variable_ballast_spts", val=np.zeros(10 * max(n_ball, 1)))
        self.add_output("constr_ballast_capacity", np.zeros(n_ball))

        self.add_output("total_mass", 0.0, units="kg")
        self.add_output("total_cost", 0.0, units="USD")
        self.add_output("structural_mass", 0.0, units="kg")
        self.add_output("structural_cost", 0.0, units="USD")
        self.add_output("z_cg", 0.0, units="m")
        self.add_output("I_total", np.zeros(6), units="kg*m**2")

        self.add_output("s_all", NULL * np.ones(n_max))
        self.add_output("center_of_mass", np.zeros(3), units="m")
        self.add_output("nodes_xyz_all", NULL * np.ones((n_max, 3)), units="m")
        if self.shape == "circular":
            self.add_output("section_D", NULL * np.ones(n_max), units="m")
        elif self.shape == "rectangular":
            self.add_output("section_a", NULL * np.ones(n_max), units="m")
            self.add_output("section_b", NULL * np.ones(n_max), units="m")
        self.add_output("nodes_r_all", np.zeros(n_max), units="m")
        self.add_output("section_t", NULL * np.ones(n_max), units="m")
        self.add_output("section_A", NULL * np.ones(n_max), units="m**2")
        self.add_output("section_Asx", NULL * np.ones(n_max), units="m**2")
        self.add_output("section_Asy", NULL * np.ones(n_max), units="m**2")
        self.add_output("section_Ixx", NULL * np.ones(n_max), units="kg*m**2")
        self.add_output("section_Iyy", NULL * np.ones(n_max), units="kg*m**2")
        self.add_output("section_J0", NULL * np.ones(n_max), units="kg*m**2")
        self.add_output("section_rho", NULL * np.ones(n_max), units="kg/m**3")
        self.add_output("section_E", NULL * np.ones(n_max), units="Pa")
        self.add_output("section_G", NULL * np.ones(n_max), units="Pa")
        self.add_output("section_TorsC", NULL * np.ones(n_max), units="m**3")
        self.add_output("section_sigma_y", NULL * np.ones(n_max), units="Pa")
        self.add_output("section_L_bay", NULL * np.ones(n_max), units="m")

    def setup_partials(self):
        size = self._var_rel2meta
        inputs, outputs = ([k for k in self._var_rel_names[io] if size[k]["size"] > 0] for io in ("input", "output"))
        material = {"E_full": "section_E", "G_full": "section_G", "sigma_y_full": "section_sigma_y"}
        cost = [k for k in outputs if k.endswith("_cost")]
        mass = [k for k in outputs if k.endswith(("_mass", "_I_base"))] + ["I_total"]
        special = {k: [v] for k, v in material.items()}
        for k in ("E_full", "sigma_y_full"):
            special[k] += ["constr_flange_compactness", "constr_web_compactness"]
        for k in ("unit_cost_full", "labor_cost_rate", "painting_cost_rate", "ballast_unit_cost"):
            special[k] = cost
        for k in ("joint1", "joint2"):
            special[k] = ["center_of_mass", "nodes_xyz_all"]
        special["total_mass_user"] = mass

        # The other inputs change the geometry or the mass.  The number and the order of the nodes depend on their values
        others = [k for k in outputs if k not in material.values()]
        for wrt in inputs:
            self.declare_partials(special.get(wrt, others), wrt)  # by complex steps, see MatrixFreeComponent

    def node(self, s):
        """The key of the node at s if there is one.  The imaginary part of the complex step does not make another node."""
        if np.iscomplexobj(s):
            idx = self.sections.bisect_left(np.complex128(complex(np.real(s), -np.inf)))
            if idx < len(self.sections) and np.real(self.sections.keys()[idx]) == np.real(s):
                return self.sections.keys()[idx]
        return s

    def add_node(self, s_new):
        s_new = self.node(s_new)

        # Quit if node already exists
        if s_new in self.sections:
            # print('Node already exists,',s_new)
            return

        # Find section we will be interrupting
        idx = self.sections.bisect_left(s_new) - 1
        if idx < 0:
            raise ValueError("Cannot insert node before start of list")

        keys_orig = self.sections.keys()
        self.sections[s_new] = copy.copy(self.sections[keys_orig[idx]])

    def insert_section(self, s0, s1, cross_section0):
        s0, s1 = self.node(s0), self.node(s1)
        idx0 = self.sections.bisect_left(s0)
        idx1 = self.sections.bisect_left(s1)
        keys_orig = self.sections.keys()

        # Be sure to add new node with old section before adding new section
        self.add_node(s1)

        # If we are straddling an old point, have to convert that to the new section
        if idx0 != idx1:
            self.sections[keys_orig[idx0]] = cross_section0

        # Add new section
        # if s0 in self.sections:
        #    print('Node already exists,',s0)
        self.sections[s0] = cross_section0

    def add_section(self, s0, s1, cross_section0):
        self.sections[s0] = cross_section0
        self.sections[s1] = None

    def compute(self, inputs, outputs):
        # Initialize dictionary that will keep our member nodes so we can convert to OpenFAST format
        self.sections = SortedDict()

        self.add_main_sections(inputs, outputs)
        if self.shape == "circular":
            self.add_bulkhead_sections(inputs, outputs)
            self.add_ring_stiffener_sections(inputs, outputs)
            self.add_circular_ballast_sections(inputs, outputs)
        elif self.shape == "rectangular":
            self.add_bulkhead_sections(inputs, outputs)
            self.add_rectangular_ballast_sections(inputs, outputs)
        self.compute_mass_properties(inputs, outputs)
        self.nodal_discretization(inputs, outputs)

    def add_main_sections(self, inputs, outputs):
        self.L_bay = make_float(inputs["height"])  # distance between the rings, and without them the whole member

        # Unpack inputs
        s_full = inputs["s_full"]
        t_full = inputs["t_full"]
        if self.shape == "circular":
            outer_diameter_full = inputs["outer_diameter_full"]
        elif self.shape == "rectangular":
            side_length_a_full = inputs["side_length_a_full"]
            side_length_b_full = inputs["side_length_b_full"]
        rho = inputs["rho_full"]
        Emat = inputs["E_full"]
        Gmat = inputs["G_full"]
        sigymat = inputs["sigma_y_full"]
        coeff = inputs["outfitting_full"]
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])

        t_web = make_float(inputs["axial_stiffener_web_thickness"])
        t_flange = make_float(inputs["axial_stiffener_flange_thickness"])
        h_web = make_float(inputs["axial_stiffener_web_height"])
        w_flange = make_float(inputs["axial_stiffener_flange_width"])
        th_stiffener = make_float(inputs["axial_stiffener_spacing"])

        # Number of axial stiffeners
        n_stiff = 0 if np.real(th_stiffener) == 0.0 else 2 * np.pi / th_stiffener

        # Outer and inner radius of web by section
        if self.shape == "circular":
            d_sec, _ = util.nodal2sectional(outer_diameter_full)
            R_wo = 0.5 * d_sec - t_full
            R_wi = R_wo - h_web
            R_w = 0.5 * (R_wo + R_wi)

            # Outer and inner radius of flange by section
            R_fo = R_wi
            R_fi = R_fo - t_flange
            R_f = 0.5 * (R_fo + R_fi)

            A_web = h_web * t_web
            A_flange = w_flange * t_flange
            A_stiff = n_stiff * (A_web + A_flange)
            Ix_stiff = 0.5 * n_stiff * (A_web * R_w**2 + A_flange * R_f**2)
            Iz_stiff = 2 * Ix_stiff
            t_eff = A_stiff / (2 * np.pi * R_w)
        elif self.shape == "rectangular":
            a_sec, _ = util.nodal2sectional(side_length_a_full)
            b_sec, _ = util.nodal2sectional(side_length_b_full)
            # NO Stiffeners for rectangular members for now
            A_web = np.zeros_like(t_web)
            A_flange = np.zeros_like(t_flange)
            A_stiff = np.zeros_like(A_web)
            Ix_stiff = np.zeros_like(a_sec)
            Iy_stiff = np.zeros_like(a_sec)
            Iz_stiff = np.zeros_like(a_sec)
            t_eff = np.zeros_like(a_sec)

        # Add sections for structural analysis
        if self.shape == "circular":
            tube = {name: getattr(cs.Tube(d_sec, t_full), name) for name in ("Area", "Ixx", "J0", "Asx", "TorsConst")}
            for k in range(len(s_full) - 1):
                iprop = CircCrossSection(
                    D=d_sec[k],
                    t= t_full[k] + t_eff[k],
                    A= tube["Area"][k] + A_stiff,
                    Ixx= tube["Ixx"][k] + Ix_stiff[k],
                    Iyy= tube["Ixx"][k] + Ix_stiff[k],
                    J0= tube["J0"][k] + Iz_stiff[k],
                    Asx=tube["Asx"][k],
                    Asy=tube["Asx"][k],
                    rho= coeff[k] * rho[k],
                    E=Emat[k],
                    G=Gmat[k],
                    TorsC=tube["TorsConst"][k],
                    sigy=sigymat[k],
                )
                self.add_section(s_full[k], s_full[k + 1], iprop)

        elif self.shape == "rectangular":
            for k in range(len(s_full) - 1):
                irect = cs.Rectangle(a_sec[k], b_sec[k], t_full[k])
                iprop = RectCrossSection(
                    a=a_sec[k],
                    b=b_sec[k],
                    t=t_full[k] + t_eff[k],
                    A=irect.Area + A_stiff,
                    Ixx=irect.Ixx + Ix_stiff[k],
                    Iyy=irect.Iyy + Ix_stiff[k],
                    J0=irect.J0 + Iz_stiff[k],
                    Asx=irect.Asx,
                    Asy=irect.Asy,
                    rho=coeff[k] * rho[k],
                    E=Emat[k],
                    G=Gmat[k],
                    TorsC=irect.TorsConst,
                    sigy=sigymat[k],
                )
                self.add_section(s_full[k], s_full[k + 1], iprop)

        # Adjust for ghost sections
        if np.real(s_ghost1) > 0.0:
            self.add_node(s_ghost1)
            for s in self.sections:
                if np.real(s) >= np.real(s_ghost1):
                    break
                self.sections[s].make_ghost()

        if np.real(s_ghost2) < 1.0:
            self.add_node(s_ghost2)
            for s in self.sections:
                if np.real(s) < np.real(s_ghost2) or np.real(s) == 1.0:
                    continue
                self.sections[s].make_ghost()

        # These are commonly used for circular and rectangular
        s_grid = np.array(list(self.sections.keys()))
        s_section = 0.5 * (s_grid[:-1] + s_grid[1:])
        zz = np.interp(s_grid, s_full, inputs["z_full"])
        H = np.diff(zz)
        t_full = util.sectionalInterp(s_section, s_full, inputs["t_full"])
        rho = util.sectionalInterp(s_section, s_full, inputs["rho_full"])
        coeff = util.sectionalInterp(s_section, s_full, coeff)
        k_m = util.sectionalInterp(s_section, s_full, inputs["unit_cost_full"])

        # Shell mass properties with new interpolation in case ghost nodes were added
        # Only limited to circular member for now.
        if self.shape == "circular":

            R = np.interp(s_grid, s_full, 0.5 * outer_diameter_full)
            Rb = R[:-1]
            Rt = R[1:]

            R_ave = 0.5 * (Rb + Rt)
            taper = np.minimum(Rb / Rt, Rt / Rb)

            rho[s_section < s_ghost1] = 0.0
            rho[s_section > s_ghost2] = 0.0

            R_w = 0.5 * (Rb + Rt) - t_full - 0.5 * h_web
            R_f = 0.5 * (Rb + Rt) - t_full - h_web - 0.5 * t_flange
            Ix_stiff = 0.5 * n_stiff * (A_web * R_w**2 + A_flange * R_f**2)
            Iz_stiff = 2 * Ix_stiff

            # Total mass of cylinder
            V_shell = frustum.frustumShellVol(Rb, Rt, t_full, H) # Why is H discretized?
            mass = coeff * rho * (V_shell + A_stiff * H)
            outputs["shell_mass"] = mass.sum()

            # Center of mass
            cm_section = zz[:-1] + frustum.frustumShellCG(Rb, Rt, t_full, H)
            outputs["shell_z_cg"] = np.dot(cm_section, mass) / mass.sum()

            # Moments of inertia
            J0_section = coeff * rho * (frustum.frustumShellIzz(Rb, Rt, t_full, H) + H * Iz_stiff)
            Ixx_section = Iyy_section = coeff * rho * (frustum.frustumShellIxx(Rb, Rt, t_full, H) + H * Ix_stiff)

            # Soem manufacture parameter
            # Cost Step 1) Cutting flat plates for taper using plasma cutter
            cutLengths = 2.0 * np.sqrt((Rt - Rb) ** 2.0 + H**2.0)  # Factor of 2 for both sides
            # Cost Step 2) Rolling plates
            # Cost Step 3) Welding rolled plates into shells (set difficulty factor based on tapering with logistic function)
            theta_F = 4.0 - 3.0 / (1 + np.exp(-5.0 * (taper - 0.75)))
            # Cost Step 4) Circumferential welds to join cans together
            theta_A = 2.0

            # Surface area for calculating painting
            A_paint = 2 * np.pi * R_ave * H

        elif self.shape == "rectangular":
            side_length_a = np.interp(s_grid, s_full, side_length_a_full)
            side_length_b = np.interp(s_grid, s_full, side_length_b_full)
            ab = side_length_a[:-1]
            at = side_length_a[1:]
            bb = side_length_b[:-1]
            bt = side_length_b[1:]
            V_shell = frustum.RectangularFrustumShellVol(ab, bb, at, bt, t_full, H)
            mass = coeff * rho * (V_shell + A_stiff * H)
            outputs["shell_mass"] = mass.sum()

            # Center of mass
            cm_section = zz[:-1] + frustum.RectangularFrustumShellCG(ab, bb, at, bt, t_full, H)
            outputs["shell_z_cg"] = np.dot(cm_section, mass) / mass.sum()

            Ix_stiff = np.zeros_like(ab)
            Iy_stiff = np.zeros_like(ab)
            Iz_stiff = np.zeros_like(ab)

            # Moments of inertia
            J0_section = coeff * rho * (frustum.RectangularFrustumShellIzz(ab, bb, at, bt, t_full, H) + H * Iz_stiff)
            Ixx_section = coeff * rho * (frustum.RectangularFrustumShellIxx(ab, bb, at, bt, t_full, H) + H * Ix_stiff)
            Iyy_section = coeff * rho * (frustum.RectangularFrustumShellIyy(ab, bb, at, bt, t_full, H) + H * Iy_stiff)

            # Cost Step 1) Cutting flat plates for taper using plasma cutter
            cutLengths = 8.0 * np.sqrt(((ab-at)/2)**2+((bb-bt)/2)**2+H**2)  # Factor of 8 for both sides on four faces
            # Cost Step 2) Welding plates into shells
            # Cost Step 3) Circumferential welds to join cans together
            theta_A = 2.0
            theta_F = 0.0 # no rolling time
            theta_fl = 3.0 # reference value from p208 in the book

            # Surface area for calculating painting, approximate
            A_paint = (at+ab+bt+bb) * np.sqrt(((ab-at)/2)**2+((bb-bt)/2)**2+H**2)

        # Sum up each cylinder section using parallel axis theorem
        I_base = np.zeros((3, 3))
        for k in range(J0_section.size):
            dist = np.array([0.0, 0.0, cm_section[k] - zz[0]])
            Icg = util.assembleI([Ixx_section[k], Iyy_section[k], J0_section[k], 0.0, 0.0, 0.0])

            I_base += Icg + mass[k] * (np.dot(dist, dist) * np.eye(3) - np.outer(dist, dist))

        outputs["shell_I_base"] = util.unassembleI(I_base)

        # Compute costs based on "Optimum Design of Steel Structures" by Farkas and Jarmai

        nsec = t_full.size
        mshell = rho * V_shell
        mshell_tot = np.sum(rho * V_shell)
        # k_m = inputs["unit_cost_full"]  # 1.1 # USD / kg carbon steel plate
        k_f = inputs["labor_cost_rate"]  # 1.0 # USD / min labor
        k_p = inputs["painting_cost_rate"]  # USD / m^2 painting
        k_e = 0.064  # Industrial electricity rate $/kWh https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a
        e_f = 15.9  # Electricity usage kWh/kg for steel
        e_fo = 26.9  # Electricity usage kWh/kg for stainless steel


        # Labor-based expenses
        if self.shape == "circular":
            K_f = k_f * (
                manufacture.steel_cutting_plasma_time(cutLengths, t_full)
                + manufacture.steel_rolling_time(theta_F, R_ave, t_full)
                # weld the rolled plate for circular
                + manufacture.steel_butt_welding_time(theta_A, nsec, mshell_tot, cutLengths, t_full)
                # weld frustum sections together
                + manufacture.steel_butt_welding_time(theta_A, nsec, mshell_tot, 2 * np.pi * Rb[1:], t_full[1:])
            )
        elif self.shape == "rectangular":
            K_f = k_f * (
                manufacture.steel_cutting_plasma_time(cutLengths, t_full)
                # weld plates for rectangular
                # factor of 2 for cutlengths because welding two sides
                + manufacture.steel_fillet_welding_time(theta_fl, nsec, mshell_tot, 2*cutLengths, t_full)
                # weld frustum sections together
                + manufacture.steel_butt_welding_time(theta_A, nsec, mshell_tot, 2*(ab[1:]+bb[1:]) , t_full[1:])
            )

        # Cost step 5) Painting- outside and inside
        theta_p = 2
        K_p = k_p * theta_p * 2 * A_paint.sum()

        # Cost step 6) Outfitting with electricity usage
        K_o = np.sum(1.5 * k_m * (coeff - 1.0) * mshell)

        # Material cost with waste fraction, but without outfitting,
        K_m = 1.21 * np.sum(k_m * mshell)

        # Electricity usage
        K_e = np.sum(k_e * (e_f * mshell + e_fo * (coeff - 1.0) * mshell))

        # Assemble all costs for now
        tempSum = K_m + K_e + K_o + K_p + K_f

        # Capital cost share from BLS MFP by NAICS
        K_c = 0.118 * tempSum / (1.0 - 0.118)

        outputs["shell_cost"] = tempSum + K_c

    def add_bulkhead_sections(self, inputs, outputs):
        # Unpack variables
        s_full = inputs["s_full"]
        z_full = inputs["z_full"]
        if self.shape == "circular":
            R_od = 0.5 * inputs["outer_diameter_full"]
        elif self.shape == "rectangular":
            a = inputs["side_length_a_full"]
            b = inputs["side_length_b_full"]
        twall = inputs["t_full"]
        rho = inputs["rho_full"]
        E = inputs["E_full"]
        G = inputs["G_full"]
        sigy = inputs["sigma_y_full"]
        s_bulk = inputs["bulkhead_grid"]
        t_bulk = inputs["bulkhead_thickness"]
        coeff = inputs["outfitting_full"]
        L = make_float(inputs["height"])
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])
        nbulk = s_bulk.size
        if nbulk == 0:
            return

        # Make sure we are not working in ghost regions
        s_bulk = np.unique(np.minimum(np.maximum(s_bulk, s_ghost1), s_ghost2))

        # Get z and R_id values of bulkhead locations
        z_bulk = np.interp(s_bulk, s_full, z_full)
        twall_bulk = util.sectionalInterp(s_bulk, s_full, twall)
        rho_bulk = util.sectionalInterp(s_bulk, s_full, rho)
        E_bulk = util.sectionalInterp(s_bulk, s_full, E)
        G_bulk = util.sectionalInterp(s_bulk, s_full, G)
        sigy_bulk = util.sectionalInterp(s_bulk, s_full, sigy)
        coeff_bulk = util.sectionalInterp(s_bulk, s_full, coeff)
        if self.shape == "circular":
            R_od_bulk = np.interp(s_bulk, s_full, R_od)
            R_id_bulk = R_od_bulk - twall_bulk
        elif self.shape == "rectangular":
            a_bulk = np.interp(s_bulk, s_full, a)
            b_bulk = np.interp(s_bulk, s_full, b)
            a_in_bulk = a_bulk-2*twall_bulk
            b_in_bulk = b_bulk-2*twall_bulk

        # Add bulkhead sections: assumes bulkhead and shell are made of same material!
        s0 = s_bulk - 0.5 * t_bulk / L
        s1 = s_bulk + 0.5 * t_bulk / L
        if s0[0] < s_ghost1:
            s0[0] = s_ghost1
            s1[0] = s_ghost1 + t_bulk[0] / L
        if s1[-1] > s_ghost2:
            s0[-1] = s_ghost2 - t_bulk[-1] / L
            s1[-1] = s_ghost2

        if self.shape == "circular":
            for k in range(nbulk):
                itube = cs.Tube(2 * R_od_bulk[k], R_od_bulk[k])  # thickness=radius for solid disk
                iprop = CircCrossSection(
                    D=2 * R_od_bulk[k],
                    t=R_od_bulk[k],
                    A=itube.Area,
                    Ixx=itube.Ixx,
                    Iyy=itube.Iyy,
                    J0=itube.J0,
                    Asx=itube.Asx,
                    Asy=itube.Asy,
                    rho=coeff_bulk[k] * rho_bulk[k],
                    E=E_bulk[k],
                    G=G_bulk[k],
                    sigy=sigy_bulk[k],
                )
                self.insert_section(s0[k], s1[k], iprop)
        elif self.shape == "rectangular":
            for k in range(nbulk):
                irect = cs.Rectangle(a_bulk[k], b_bulk[k], 0.5*np.minimum(a_bulk[k], b_bulk[k])) 
                iprop = RectCrossSection(
                    a=a_bulk[k],
                    b=b_bulk[k],
                    t=np.minimum(a_bulk[k], b_bulk[k]), # This value does not make sense for filled rectangular disk
                    A=irect.Area,
                    Ixx=irect.Ixx,
                    Iyy=irect.Iyy,
                    J0=irect.J0,
                    Asx=irect.Asx,
                    Asy=irect.Asy,
                    rho=coeff_bulk[k] * rho[k],
                    E=E_bulk[k],
                    G=G_bulk[k],
                    TorsC=irect.TorsConst,
                    sigy=sigy_bulk[k],
                )
                self.insert_section(s0[k], s1[k], iprop)

        # Compute bulkhead mass independent of shell
        if self.shape == "circular":
            A_bulk = np.pi * R_id_bulk**2
        elif self.shape == "rectangular":
            A_bulk = a_in_bulk * b_in_bulk 
        m_bulk = coeff_bulk * rho_bulk * A_bulk * t_bulk
        outputs["bulkhead_mass"] = m_bulk.sum()

        z_cg = 0.0 if outputs["bulkhead_mass"] == 0.0 else np.dot(z_bulk, m_bulk) / m_bulk.sum()
        outputs["bulkhead_z_cg"] = z_cg

        # Compute moments of inertia at keel
        # Assume bulkheads are just simple thin discs with radius R_od-t_wall and mass already computed
        if self.shape == "circular":
            J0 = 0.5 * m_bulk * R_id_bulk**2
            Ixx = Iyy = 0.5 * J0
        elif self.shape == "rectangular":
            Ixx = m_bulk/12*a_in_bulk**2
            Iyy = m_bulk/12*b_in_bulk**2
            J0 = Ixx+Iyy
        dz = z_bulk - z_full[0]
        I_keel = np.zeros((3, 3))
        for k in range(nbulk):
            R = np.array([0.0, 0.0, dz[k]])
            Icg = util.assembleI([Ixx[k], Iyy[k], J0[k], 0.0, 0.0, 0.0])
            I_keel += Icg + m_bulk[k] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        outputs["bulkhead_I_base"] = util.unassembleI(I_keel)

        # Compute costs based on "Optimum Design of Steel Structures" by Farkas and Jarmai
        k_m = util.sectionalInterp(s_bulk, s_full, inputs["unit_cost_full"])
        k_f = inputs["labor_cost_rate"]  # 1.0 # USD / min labor
        k_p = inputs["painting_cost_rate"]  # USD / m^2 painting
        m_shell = outputs["shell_mass"]

        # Cost Step 1) Cutting flat plates using plasma cutter
        if self.shape == "circular":
            cutLengths = 2.0 * np.pi * R_id_bulk
        elif self.shape == "rectangular":
            cutLengths = 2 * (a_in_bulk+b_in_bulk)
        # Cost Step 2) Fillet welds with GMAW-C (gas metal arc welding with CO2) of bulkheads to shell
        theta_w = 3.0  # Difficulty factor

        # Labor-based expenses
        K_f = k_f * (
            manufacture.steel_cutting_plasma_time(cutLengths, t_bulk)
            + manufacture.steel_fillet_welding_time(theta_w, nbulk, m_bulk + m_shell, cutLengths, t_bulk)
        )

        # Cost Step 3) Painting (two sided)
        theta_p = 1.0
        K_p = k_p * theta_p * 2 * A_bulk.sum()

        # Material cost, without outfitting
        K_m = np.sum(k_m * m_bulk)

        # Total cost
        c_bulk = K_m + K_f + K_p
        outputs["bulkhead_cost"] = c_bulk

    def add_ring_stiffener_sections(self, inputs, outputs):
        """Ring stiffeners, spread evenly over the member.

        There are 1 / ring_stiffener_spacing rings in the length of a member, which does not have to be a whole number: with
        whole rings the mass would jump where another one fits, and would not change with the spacing in between.  Rings do
        not carry forces along the member, so that they add their mass to the sections but no stiffness.  They support the
        shell against buckling, for which section_L_bay has the distance between them.
        """
        # Unpack variables
        s_full = inputs["s_full"]
        z_full = inputs["z_full"]
        L = make_float(inputs["height"])
        R_od = 0.5 * inputs["outer_diameter_full"]
        twall = inputs["t_full"]
        rho = inputs["rho_full"]
        E = inputs["E_full"]
        sigma_y = inputs["sigma_y_full"]
        coeff = inputs["outfitting_full"]
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])

        t_web = make_float(inputs["ring_stiffener_web_thickness"])
        t_flange = make_float(inputs["ring_stiffener_flange_thickness"])
        h_web = make_float(inputs["ring_stiffener_web_height"])
        w_flange = make_float(inputs["ring_stiffener_flange_width"])
        spacing = make_float(inputs["ring_stiffener_spacing"])

        # Not those of an earlier design
        names = ["mass", "z_cg", "cost", "I_base", "radius_ratio"]
        for name in ["stiffener_" + k for k in names] + ["flange_spacing_ratio", "constr_flange_compactness", "constr_web_compactness"]:
            outputs[name] = np.zeros(np.shape(outputs[name])) if name in outputs else 0.0
        if np.real(spacing) == 0.0 or np.real(w_flange) == 0.0 or np.real(h_web) == 0.0:
            return
        self.L_bay = spacing * L

        # Two points in each section outside of the ghost regions, with a number of rings at each of them.  Radii are linear
        # along a section, so that these points give the exact integrals of mass and inertia
        keys = [s for s in self.sections if np.real(s_ghost1) <= np.real(s) <= np.real(s_ghost2)]
        lower, ds = np.array(keys[:-1]), np.diff(np.array(keys))
        s_ring = np.concatenate([lower + 0.5 * (1.0 + sign / np.sqrt(3.0)) * ds for sign in (-1.0, 1.0)])
        n_ring = 0.5 * np.concatenate([ds, ds]) / spacing

        z_ring = np.interp(s_ring, s_full, z_full)
        twall_ring = util.sectionalInterp(s_ring, s_full, twall)
        rho_ring = util.sectionalInterp(s_ring, s_full, rho)
        coeff_ring = util.sectionalInterp(s_ring, s_full, coeff)

        # Create some constraints for reasonable stiffener designs for an optimizer
        outputs["flange_spacing_ratio"] = w_flange / (0.5 * spacing * L)
        outputs["stiffener_radius_ratio"] = (h_web + t_flange + twall) / np.minimum(R_od[:-1], R_od[1:])
        # "compactness" check on stiffener geometry (must be >= 1)
        fact = -util.largest(-np.sqrt(E / sigma_y))
        outputs["constr_flange_compactness"] = 0.375 * (t_flange / (0.5 * w_flange)) * fact
        outputs["constr_web_compactness"] = 1.0 * (t_web / h_web) * fact

        # Outer and inner radius of web by section
        R_wo = np.interp(s_ring, s_full, R_od) - twall_ring
        R_wi = R_wo - h_web
        # Outer and inner radius of flange by section
        R_fo = R_wi
        R_fi = R_fo - t_flange

        # Material volumes of one ring
        V_web = np.pi * (R_wo**2 - R_wi**2) * t_web
        V_flange = np.pi * (R_fo**2 - R_fi**2) * w_flange

        # Masses of one ring, and of the rings at each point
        m_web = rho_ring * V_web
        m_flange = rho_ring * V_flange
        m_ring = m_web + m_flange
        mass = n_ring * m_ring
        outputs["stiffener_mass"] = mass.sum()
        outputs["stiffener_z_cg"] = np.dot(z_ring, mass) / mass.sum()

        # The density of the sections takes up the mass.  Sections can share their properties, so that they get their own
        added = (coeff_ring * mass).reshape((2, -1)).sum(axis=0) / (ds * L)
        for s, mass_per_length in zip(keys[:-1], added):
            section = copy.copy(self.sections[s])
            section.rho = section.rho + mass_per_length / section.A
            self.sections[s] = section

        # Compute moments of inertia for stiffeners (lumped by section for simplicity) at keel
        I_ring = I_cyl(R_wi, R_wo, t_web, m_web) + I_cyl(R_fi, R_fo, w_flange, m_flange)
        I_keel = np.sum(n_ring[:, np.newaxis] * I_ring, axis=0)
        outputs["stiffener_I_base"] = I_keel + np.dot(mass, (z_ring - z_full[0]) ** 2) * np.r_[1.0, 1.0, np.zeros(4)]

        # Compute costs based on "Optimum Design of Steel Structures" by Farkas and Jarmai
        k_m = util.sectionalInterp(s_ring, s_full, inputs["unit_cost_full"])
        k_f = inputs["labor_cost_rate"]  # 1.0 # USD / min labor
        k_p = inputs["painting_cost_rate"]  # USD / m^2 painting
        m_shell = outputs["shell_mass"]

        # Cost Step 1) Cutting stiffener strips from flat plates using plasma cutter
        cutLengths_w = 2.0 * np.pi * 0.5 * (R_wo + R_wi)
        cutLengths_f = 2.0 * np.pi * R_fo
        # Cost Step 2) Welding T-stiffeners together GMAW-C (gas metal arc welding with CO2) fillet welds
        theta_w = 3.0  # Difficulty factor
        # Cost Step 3) Welding stiffeners to shell GMAW-C (gas metal arc welding with CO2) fillet welds
        # Will likely fillet weld twice (top & bottom), so factor of 2 on second welding terms

        # Labor-based expenses.  The time to weld one ring has the square root of the number of pieces and of the mass
        K_f = k_f * (
            manufacture.steel_cutting_plasma_time(np.dot(n_ring, cutLengths_w), t_web)
            + manufacture.steel_cutting_plasma_time(np.dot(n_ring, cutLengths_f), t_flange)
            + manufacture.steel_fillet_welding_time(theta_w, n_ring**2, m_ring, n_ring * 2 * np.pi * R_fo, t_web)
            + manufacture.steel_fillet_welding_time(theta_w, n_ring**2, m_ring + m_shell, n_ring * 2 * np.pi * R_wo, t_web)
        )

        # Cost Step 4) Painting
        theta_p = 2.0
        K_p = (
            k_p
            * theta_p
            * 2
            * np.pi
            * np.dot(n_ring, R_wo**2.0 - R_wi**2.0 + 0.5 * (R_fo + R_fi) * (2 * w_flange + 2 * t_flange) - R_fo * t_web)
        )

        # Material cost, without outfitting
        K_m = np.dot(k_m, mass)

        # Total cost
        c_ring = K_m + K_f + K_p
        outputs["stiffener_cost"] = c_ring

    def add_circular_ballast_sections(self, inputs, outputs):
        # Unpack variables
        s_full = inputs["s_full"]
        z_full = inputs["z_full"]
        R_od = 0.5 * inputs["outer_diameter_full"]
        twall = inputs["t_full"]
        s_ballast = inputs["ballast_grid"]
        rho_ballast = inputs["ballast_density"]
        V_ballast = inputs["ballast_volume"]
        km_ballast = inputs["ballast_unit_cost"]
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])
        n_ballast = len(V_ballast)
        if n_ballast == 0:
            return

        # Move away from ghost regions
        s_ballast = s_ballast + s_ghost1
        s_ballast = np.minimum(s_ballast, s_ghost2) # TODO: what if s_ghost2 is smaller than s_ballat? Does it mean that we fill the whole member? Should raise warning or error?

        # Number of points for volume integration
        npts = 10
        m_ballast = rho_ballast * V_ballast
        I_ballast = np.zeros(6)
        s_end = s_ballast[:, 0].copy()
        z_cg = np.zeros(n_ballast)
        V_avail = np.zeros(n_ballast)
        variable = []
        for k in range(n_ballast):
            # Find geometry of the ballast space
            sinterp = np.linspace(s_ballast[k, 0], s_ballast[k, 1], npts)
            zpts = np.interp(sinterp, s_full, z_full)
            H = zpts[-1] - zpts[0]
            R_od_pts = np.interp(sinterp, s_full, R_od)
            twall_pts = util.sectionalInterp(sinterp, s_full, twall)
            R_id_pts = R_od_pts - twall_pts

            # Available volume in this ballast space
            V_pts = frustum.frustumVol(R_id_pts[:-1], R_id_pts[1:], np.diff(zpts))
            V_avail[k] = V_pts.sum()

            # Augment density for these sections (should already be bulkheads at boundaries)
            for s in self.sections:
                if np.real(s) >= np.real(s_ballast[k, 0]) and np.real(s) < np.real(s_ballast[k, 1]):
                    self.sections[s].rho += m_ballast[k] / self.sections[s].A / H

            # If permanent ballast, compute mass properties, but have to find where ballast extends to in cavity
            if np.real(V_ballast[k]) > 0.0:
                s_end[k] = np.interp(V_ballast[k], np.cumsum(np.r_[0, V_pts]), sinterp)
                z_end = np.interp(V_ballast[k], np.cumsum(np.r_[0, V_pts]), zpts)
                zpts = np.linspace(zpts[0], z_end, npts)
                H = np.diff(zpts)

                R_od_pts = np.interp(zpts, z_full, R_od)
                twall_pts = util.sectionalInterp(zpts, z_full, twall)
                R_id_pts = R_od_pts - twall_pts

                V_pts = frustum.frustumVol(R_id_pts[:-1], R_id_pts[1:], H)
                cg_pts = frustum.frustumCG(R_id_pts[:-1], R_id_pts[1:], H) + zpts[:-1]
                z_cg[k] = np.dot(cg_pts, V_pts) / V_pts.sum()

                Ixx = Iyy = frustum.frustumIxx(R_id_pts[:-1], R_id_pts[1:], H)
                J0 = frustum.frustumIzz(R_id_pts[:-1], R_id_pts[1:], H)
                I_temp = np.zeros((3, 3))
                for ii in range(npts - 1):
                    R = np.array([0.0, 0.0, cg_pts[ii]])
                    Icg = util.assembleI([Ixx[ii], Iyy[ii], J0[ii], 0.0, 0.0, 0.0]) # TODO: does it assemble to a matrix for py3Dframe?
                    I_temp += Icg + V_pts[ii] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
                I_ballast += rho_ballast[k] * util.unassembleI(I_temp)
            else:
                variable.append((sinterp, V_pts))

        if variable:
            self.join_variable_ballast(variable, outputs)

        # Save permanent ballast mass and variable height
        outputs["ballast_mass"] = m_ballast.sum()
        outputs["ballast_I_base"] = I_ballast
        outputs["ballast_z_cg"] = np.dot(z_cg, m_ballast) / (m_ballast.sum() + eps)
        outputs["ballast_cost"] = np.dot(km_ballast, m_ballast)
        outputs["ballast_height"] = s_end - s_ballast[:, 0]
        outputs["constr_ballast_capacity"] = V_ballast / V_avail

    def join_variable_ballast(self, spaces, outputs):
        """One curve of the volume along the member for all spaces with variable ballast.  They fill up one after the other,
        from the first joint on.  The curve ends with repeated points if there are also spaces with permanent ballast."""
        spaces = sorted(spaces, key=lambda space: np.real(space[0][0]))
        full, s_pts, V_pts = 0.0, [], []
        for s_space, V_space in spaces:
            s_pts.append(s_space)
            V_pts.append(full + np.cumsum(np.r_[0, V_space]))
            full = V_pts[-1][-1]
        n_more = outputs["variable_ballast_spts"].size - 10 * len(spaces) if "variable_ballast_spts" in outputs else 0
        outputs["variable_ballast_capacity"] = full
        outputs["variable_ballast_Vpts"] = np.concatenate(V_pts + [np.full(n_more, full)])
        outputs["variable_ballast_spts"] = np.concatenate(s_pts + [np.full(n_more, s_pts[-1][-1])])

    def add_rectangular_ballast_sections(self, inputs, outputs):
        # TODO: we might need to consider ballast along the member in the future when the rectangular member is placed horizontally, which is most common case
        # Unpack variables
        s_full = inputs["s_full"]
        z_full = inputs["z_full"]
        a_out = inputs["side_length_a_full"]
        b_out = inputs["side_length_b_full"]
        twall = inputs["t_full"]
        s_ballast = inputs["ballast_grid"]
        rho_ballast = inputs["ballast_density"]
        V_ballast = inputs["ballast_volume"]
        km_ballast = inputs["ballast_unit_cost"]
        s_ghost1 = inputs["s_ghost1"][0]
        s_ghost2 = inputs["s_ghost2"][0]
        n_ballast = len(V_ballast)
        if n_ballast == 0:
            return

        # Move away from ghost regions
        s_ballast = s_ballast + s_ghost1
        s_ballast = np.minimum(s_ballast, s_ghost2) # TODO: what if s_ghost2 is smaller than s_ballat? Does it mean that we fill the whole member? Should raise warning or error?

        # Number of points for volume integration
        npts = 10
        m_ballast = rho_ballast * V_ballast
        I_ballast = np.zeros(6)
        s_end = s_ballast[:, 0].copy()
        z_cg = np.zeros(n_ballast)
        V_avail = np.zeros(n_ballast)
        variable = []
        for k in range(n_ballast):
            # Find geometry of the ballast space
            sinterp = np.linspace(s_ballast[k, 0], s_ballast[k, 1], npts)
            zpts = np.interp(sinterp, s_full, z_full)
            H = zpts[-1] - zpts[0]
            a_out_pts = np.interp(sinterp, s_full, a_out)
            b_out_pts = np.interp(sinterp, s_full, b_out)
            twall_pts = util.sectionalInterp(sinterp, s_full, twall)
            a_in_pts = a_out_pts - twall_pts
            b_in_pts = b_out_pts - twall_pts

            # Available volume in this ballast space
            V_pts = frustum.RectangularFrustumVol(a_in_pts[:-1],b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], np.diff(zpts))
            V_avail[k] = V_pts.sum()

            # Augment density for these sections (should already be bulkheads at boundaries)
            for s in self.sections:
                if np.real(s) >= np.real(s_ballast[k, 0]) and np.real(s) < np.real(s_ballast[k, 1]):
                    self.sections[s].rho += m_ballast[k] / self.sections[s].A / H

            # If permanent ballast, compute mass properties, but have to find where ballast extends to in cavity
            if np.real(V_ballast[k]) > 0.0:
                s_end[k] = np.interp(V_ballast[k], np.cumsum(np.r_[0, V_pts]), sinterp)
                z_end = np.interp(V_ballast[k], np.cumsum(np.r_[0, V_pts]), zpts)
                zpts = np.linspace(zpts[0], z_end, npts)
                H = np.diff(zpts)

                a_out_pts = np.interp(zpts, z_full, a_out)
                b_out_pts = np.interp(zpts, z_full, b_out)
                twall_pts = util.sectionalInterp(zpts, z_full, twall)
                a_in_pts = a_out_pts - twall_pts
                b_in_pts = b_out_pts - twall_pts

                twall_sec, _ = util.nodal2sectional(twall_pts)

                V_pts = frustum.RectangularFrustumShellVol(a_in_pts[:-1], b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], twall_sec, H)
                cg_pts = frustum.RectangularFrustumCG(a_in_pts[:-1], b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], H) + zpts[:-1]
                z_cg[k] = np.dot(cg_pts, V_pts) / V_pts.sum()

                Ixx = frustum.RectangularFrustumIxx(a_in_pts[:-1], b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], H)
                Iyy = frustum.RectangularFrustumIyy(a_in_pts[:-1], b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], H)
                J0 = frustum.RectangularFrustumIzz(a_in_pts[:-1], b_in_pts[:-1], a_in_pts[1:], b_in_pts[1:], H)
                I_temp = np.zeros((3, 3))
                for ii in range(npts - 1):
                    R = np.array([0.0, 0.0, cg_pts[ii]])
                    Icg = util.assembleI([Ixx[ii], Iyy[ii], J0[ii], 0.0, 0.0, 0.0]) # TODO: does it assemble to a matrix for py3Dframe?
                    I_temp += Icg + V_pts[ii] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
                I_ballast += rho_ballast[k] * util.unassembleI(I_temp)
            else:
                variable.append((sinterp, V_pts))

        if variable:
            self.join_variable_ballast(variable, outputs)

        # Save permanent ballast mass and variable height
        outputs["ballast_mass"] = m_ballast.sum()
        outputs["ballast_I_base"] = I_ballast
        outputs["ballast_z_cg"] = np.dot(z_cg, m_ballast) / (m_ballast.sum() + eps)
        outputs["ballast_cost"] = np.dot(km_ballast, m_ballast)
        outputs["ballast_height"] = s_end - s_ballast[:, 0]
        outputs["constr_ballast_capacity"] = V_ballast / V_avail

    def compute_mass_properties(self, inputs, outputs):
        # Unpack variables
        z_full = inputs["z_full"]

        z_shell = outputs["shell_z_cg"]
        z_ballast = outputs["ballast_z_cg"]
        z_bulkhead = outputs["bulkhead_z_cg"]
        z_stiffener = outputs["stiffener_z_cg"]

        m_shell = outputs["shell_mass"]
        m_ballast = outputs["ballast_mass"]
        m_bulkhead = outputs["bulkhead_mass"]
        m_stiffener = outputs["stiffener_mass"]

        c_shell = outputs["shell_cost"]
        c_ballast = outputs["ballast_cost"]
        c_bulkhead = outputs["bulkhead_cost"]
        c_stiffener = outputs["stiffener_cost"]

        I_shell = outputs["shell_I_base"]
        I_ballast = outputs["ballast_I_base"]
        I_bulkhead = outputs["bulkhead_I_base"]
        I_stiffener = outputs["stiffener_I_base"]

        # Find mass of all of the sub-components of the member
        m_total = m_shell + m_ballast + m_bulkhead + m_stiffener
        c_total = c_shell + c_ballast + c_bulkhead + c_stiffener

        # Masses assumed to be focused at section centroids
        z_cg = (
            m_shell * z_shell + m_ballast * z_ballast + m_bulkhead * z_bulkhead + m_stiffener * z_stiffener
        ) / m_total

        # Add up moments of inertia at keel, make sure to scale mass appropriately
        I_total = I_shell + I_ballast + I_bulkhead + I_stiffener

        # Move moments of inertia from keel to cg
        I_total -= m_total * ((z_cg - z_full[0]) ** 2.0) * np.r_[1.0, 1.0, np.zeros(4)]

        # User override options
        mass_user = make_float(inputs["total_mass_user"])
        coeff_user = 1.0 if np.real(mass_user) == 0.0 else mass_user/m_total
        m_total *= coeff_user
        I_total *= coeff_user
        m_ballast *= coeff_user

        outputs["shell_mass"] *= coeff_user
        outputs["ballast_mass"] *= coeff_user
        outputs["bulkhead_mass"] *= coeff_user
        outputs["stiffener_mass"] *= coeff_user

        outputs["shell_I_base"] *= coeff_user
        outputs["ballast_I_base"] *= coeff_user
        outputs["bulkhead_I_base"] *= coeff_user
        outputs["stiffener_I_base"] *= coeff_user
        
        # Store outputs addressed so far
        outputs["total_mass"] = m_total
        outputs["structural_mass"] = m_total - m_ballast
        outputs["z_cg"] = z_cg
        outputs["I_total"] = I_total
        outputs["total_cost"] = c_total
        outputs["structural_cost"] = c_total - c_ballast
        # outputs["cost_rate"] = c_total / m_total

    def nodal_discretization(self, inputs, outputs):
        # This adds all nodal dicretization for all the added sections
        # Unpack inputs
        s_full = inputs["s_full"]
        if self.shape == "circular":
            outer_diameter_full = inputs["outer_diameter_full"]
        elif self.shape == "rectangular":
            side_length_a_full = inputs["side_length_a_full"]
            side_length_b_full = inputs["side_length_b_full"]
        z_full = inputs["z_full"]
        s_axial = inputs["grid_axial_joints"]
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0

        # Add in axial nodes
        for s in s_axial:
            self.add_node(s)

        # Convert non-dimensional to dimensional
        s_grid = np.array(list(self.sections.keys()))
        _, idx = np.unique(np.round(s_grid, 6), return_index=True)  # Ensure no duplicates
        s_grid = s_grid[idx]
        n_nodes = s_grid.size
        nodes = np.outer(s_grid, dxyz) + xyz0[np.newaxis, :]
  
        # Convert axial to absolute
        outputs["center_of_mass"] = (outputs["z_cg"] / z_full[-1]) * dxyz + xyz0

        # Store all nodes and sections
        outputs["s_all"] = NULL * np.ones(self.n_max)
        
        outputs["nodes_xyz_all"] = NULL * np.ones((self.n_max, 3))
        outputs["section_t"] = NULL * np.ones(self.n_max)
        outputs["section_A"] = NULL * np.ones(self.n_max)
        outputs["section_Asx"] = NULL * np.ones(self.n_max)
        outputs["section_Asy"] = NULL * np.ones(self.n_max)
        outputs["section_rho"] = NULL * np.ones(self.n_max)
        outputs["section_Ixx"] = NULL * np.ones(self.n_max)
        outputs["section_Iyy"] = NULL * np.ones(self.n_max)
        outputs["section_J0"] = NULL * np.ones(self.n_max)
        outputs["section_E"] = NULL * np.ones(self.n_max)
        outputs["section_G"] = NULL * np.ones(self.n_max)
        outputs["section_TorsC"] = NULL * np.ones(self.n_max)
        outputs["section_sigma_y"] = NULL * np.ones(self.n_max)
        outputs["s_all"][:n_nodes] = s_grid
        outputs["nodes_xyz_all"][:n_nodes, :] = nodes

        if self.shape == "circular":
            outputs["nodes_r_all"] = NULL * np.ones(self.n_max)
            outputs["section_D"] = NULL * np.ones(self.n_max)
            r_grid = 0.5 * np.interp(s_grid, s_full, outer_diameter_full)
            outputs["nodes_r_all"][:n_nodes] = r_grid # This nodes_r eventuallly passed to platformFrame
        elif self.shape == "rectangular":
            outputs["section_a"] = NULL * np.ones(self.n_max)
            outputs["section_b"] = NULL * np.ones(self.n_max)
            a_grid = np.interp(s_grid, s_full, side_length_a_full)
            b_grid = np.interp(s_grid, s_full, side_length_b_full)
            outputs["nodes_r_all"][:n_nodes] = 0.5 * np.maximum(a_grid, b_grid) # This theorectically is used as rigid radii in frame3DD, approx using max(a,b)

        sections = [self.sections[s] for s in s_grid[:-1]]
        for section in sections:
            section.make_float()
        names = {"section_" + k: k for k in ("t", "A", "Asx", "Asy", "rho", "Ixx", "Iyy", "J0", "E", "G", "TorsC")}
        names["section_sigma_y"] = "sigy"
        names.update({"section_D": "D"} if self.shape == "circular" else {"section_a": "a", "section_b": "b"})
        for name, attribute in names.items():
            outputs[name][: n_nodes - 1] = np.array([getattr(section, attribute) for section in sections])
        outputs["section_L_bay"] = NULL * np.ones(self.n_max)
        outputs["section_L_bay"][: n_nodes - 1] = self.L_bay


CA_END = 0.6  # added mass of an end face relative to the water in a half sphere on it, as in RAFT
_GAUSS = 0.5 + 0.5 * np.sqrt(0.6) * np.array([-1.0, 0.0, 1.0]), np.array([5.0, 8.0, 5.0]) / 18.0


def member_added_mass(xyz0, dxyz, s, dz, side, ends, spin=None):
    """Added mass of the submerged part of a member with strip theory, for motions of the origin.

    Parameters
    ----------
    xyz0, dxyz : arrays[3]
        first joint, and vector to the second one
    s, dz : arrays
        fractions of the length at the ends of the segments, and lengths of the segments
    side : function
        added masses per length for flow along the local y and z directions, at arrays of fractions of the length
    ends : list
        fraction of the length and added mass along the member, for its end faces and changes of diameter
    spin : function, optional
        added moment of inertia per length about the axis of the member
    """
    axes = util.member_axes(dxyz)
    points, weights = _GAUSS
    A = np.zeros((6, 6))
    for k in range(len(dz)):
        at = s[k] + points * (s[k + 1] - s[k])
        w = weights * dz[k]
        across = side(at)
        for i, si in enumerate(at):
            sides = across[0][i] * np.outer(axes[1], axes[1]) + across[1][i] * np.outer(axes[2], axes[2])
            A += w[i] * util.matrix_at_origin(sides, xyz0 + si * dxyz)
        if spin is not None:
            A[3:, 3:] += np.sum(w * spin(at)) * np.outer(axes[0], axes[0])
    for si, mass in ends:
        A += util.matrix_at_origin(mass * np.outer(axes[0], axes[0]), xyz0 + si * dxyz)
    return A


def end_masses(rho, s, D, s_ghost1, s_ghost2, waterline):
    """Added mass along the member at its end faces and where its diameter changes.  Ends inside of other members have none."""
    half_sphere = CA_END * rho * np.pi / 12.0
    ends = [(0.5 * (s[k] + s[k + 1]), half_sphere * np.abs(D[k + 1] ** 3 - D[k] ** 3)) for k in range(len(s) - 1)]
    if np.real(s_ghost1) <= 0.0:
        ends.append((s[0], half_sphere * D[0] ** 3))
    if np.real(s_ghost2) >= 1.0 and not waterline:
        ends.append((s[-1], half_sphere * D[-1] ** 3))
    return ends


def declare_hydro_partials(comp, lengths):
    """Partials of the outputs that MemberHydro and RectangularMemberHydro share, for the names of the inputs with side lengths."""
    n = comp.options["n_full"]
    nodes = np.arange(n)
    comp.declare_partials("z_dim", "s_full", rows=nodes, cols=nodes)
    comp.declare_partials("z_dim", ["joint1", "joint2"], rows=nodes, cols=np.full(n, 2))

    submerged = ["displacement", "buoyancy_force", "center_of_buoyancy", "Awater", "Iwaterx", "Iwatery", "added_mass"]
    comp.declare_partials(submerged, ["s_full", "z_full", "s_ghost1", "s_ghost2"] + lengths)
    comp.declare_partials("added_mass", comp.coefficients)
    comp.declare_partials(["buoyancy_force", "added_mass"], "rho_water")
    comp.declare_partials(["center_of_buoyancy", "waterline_centroid", "added_mass"], ["joint1", "joint2"])
    comp.declare_partials("waterline_centroid", "s_full")
    # Only the height of the nodes matters, and only close to the water surface
    for of in submerged + ["waterline_centroid"]:
        size = comp._var_rel2meta[of]["size"]
        comp.declare_partials(of, "nodes_xyz", rows=np.repeat(np.arange(size), n), cols=np.tile(3 * nodes + 2, size))


def hydro_partials(comp, inputs, partials, lengths):
    """Partials declared by declare_hydro_partials: complex steps for the submerged part, and none for members in the air."""
    s, dz = inputs["s_full"], inputs["joint2"][2] - inputs["joint1"][2]
    partials["z_dim", "s_full"] = dz
    partials["z_dim", "joint1"], partials["z_dim", "joint2"] = 1.0 - s, s

    z = inputs["nodes_xyz"][:, 2]
    wet = z.min() < 0.0
    crossing = np.where((z[:-1] < 0.0) != (z[1:] < 0.0))[0]
    for wrt in ["s_full", "z_full", "s_ghost1", "s_ghost2", "rho_water", "joint1", "joint2", "nodes_xyz"] + lengths + comp.coefficients:
        of = [k for k in comp._var_rel_names["output"] if (k, wrt) in partials and k not in ("z_dim", "d_eff")]
        size = inputs[wrt].size
        J = {k: np.zeros((comp._var_rel2meta[k]["size"], size)) for k in of}
        entries = range(size) if wrt != "nodes_xyz" else 3 * np.unique(np.r_[crossing, crossing + 1]) + 2
        for i in entries if wet else []:
            e = np.zeros(size)
            e[i] = 1.0
            dy = comp.directional_derivative(inputs, {wrt: e.reshape(inputs[wrt].shape)})
            for k in of:
                J[k][:, i] = dy[k].ravel()
        for k in of:
            partials[k, wrt] = J[k] if wrt != "nodes_xyz" else J[k][:, 2::3].ravel()


class MemberHydro(ExplicitComponent):
    """
    Compute member substructure elements in floating offshore wind turbines.

    Parameters
    ----------
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    rho_water : float, [kg/m**3]
        density of water
    s_full : numpy array[n_full], [m]
        non-dimensional coordinates of section nodes
    z_full : numpy array[n_full], [m]
        z-coordinates of section nodes
    outer_diameter_full : numpy array[n_full], [m]
        outer diameter at each section node bottom to top (length = nsection + 1)
    ca_usr_grid_full : numpy array[n_full]
        added mass coefficient of the sides, relative to the displaced water.  Negative for the default of 1


    Returns
    -------
    center_of_buoyancy : numpy array[3], [m]
        z-position CofB of member
    displacement : float, [m**3]
        Volume of water displaced by member
    buoyancy_force : float, [N]
        Net z-force from buoyancy on member
    idx_cb : int
        Index of closest node to center of buoyancy
    Awater : float, [m**2]
        Area of waterplace cross section
    Iwater : float, [m**4]
        Second moment of area of waterplane cross section
    added_mass : numpy array[6, 6], [kg]
        hydrodynamic added mass matrix for motions of the origin at the water surface
    waterline_centroid : numpy array[2], [m]
        x-y center of waterplane crossing for this member

    """

    coefficients = ["ca_usr_grid_full"]

    def initialize(self):
        self.options.declare("n_full")

    def setup(self):
        n_full = self.options["n_full"]

        # Variables local to the class and not OpenMDAO
        self.ibox = None

        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_input("nodes_xyz", np.zeros((n_full, 3)), units="m")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("s_full", np.zeros(n_full), units="m")
        self.add_input("z_full", np.zeros(n_full), units="m")
        self.add_input("outer_diameter_full", np.zeros(n_full), units="m")
        self.add_input("ca_usr_grid_full", -np.ones(n_full))
        self.add_input("s_ghost1", 0.0)
        self.add_input("s_ghost2", 1.0)

        self.add_output("center_of_buoyancy", np.zeros(3), units="m")
        self.add_output("displacement", 0.0, units="m**3")
        self.add_output("buoyancy_force", 0.0, units="N")
        self.add_output("idx_cb", 0)
        self.add_output("Awater", 0.0, units="m**2")
        self.add_output("Iwaterx", 0.0, units="m**4")
        self.add_output("Iwatery", 0.0, units="m**4")
        self.add_output("added_mass", np.zeros((6, 6)), units="kg")
        self.add_output("waterline_centroid", np.zeros(2), units="m")
        self.add_output("z_dim", np.zeros(n_full), units="m")
        self.add_output("d_eff", np.zeros(n_full), units="m")

    def compute(self, inputs, outputs):
        # Unpack variables
        s_full = inputs["s_full"]
        s_ghost1 = make_float(inputs["s_ghost1"])
        s_ghost2 = make_float(inputs["s_ghost2"])
        z_full = inputs["z_full"]
        R_od = 0.5 * inputs["outer_diameter_full"]
        rho_water = make_float(inputs["rho_water"])

        # Get coordinates at full nodes
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0
        xyz = inputs["nodes_xyz"]
        z_node = np.real(xyz[:, 2])

        if np.real(dxyz[2]) < 0:
            raise Exception(f'FloatingSE assumes members go from bottom to top, but joint1 (z = {xyz0[2]}) is above joint2 (z = {xyz1[2]}).')

        # Dimensions away from vertical
        tilt = np.arctan(dxyz[0] / (1e-8 + dxyz[2]))
        outputs["z_dim"] = xyz0[2] + s_full * dxyz[2]
        outputs["d_eff"] = inputs["outer_diameter_full"] / np.cos(tilt) # Is this d_eff used anywhere?

        # Compute volume of each section and mass of displaced water by section
        # Find the radius at the waterline so that we can compute the submerged volume as a sum of frustum sections
        if z_node.min() < 0.0 and z_node.max() > 0.0:
            # np.interp assumes that xyz[:, 2] is increasing, hence the exception above
            s_waterline = np.interp(0.0, xyz[:, 2], s_full)
            ind = np.where(z_node < 0.0)[0]
            s_under = np.r_[s_full[ind], s_waterline]
            waterline = True
            outputs["waterline_centroid"] = (xyz0 + s_waterline * dxyz)[:2]
        elif z_node.max() < 0.0:
            s_under = s_full
            waterline = False
            r_waterline = 0.0
            outputs["waterline_centroid"] = np.zeros(2)
        else:
            return

        # Make sure we account for overlaps
        if np.real(s_under[0]) < np.real(s_ghost1):
            s_under = np.unique(np.r_[s_ghost1, np.maximum(s_ghost1, s_under)])
        if np.real(s_under[-1]) > np.real(s_ghost2):
            s_under = np.unique(np.r_[np.minimum(s_ghost2, s_under), s_ghost2])

        # Get geometry of valid sections
        z_under = np.interp(s_under, s_full, z_full)
        r_under = np.interp(s_under, s_full, R_od)
        if waterline:
            r_waterline = r_under[-1]

        # Submerged volume (with zero-padding)
        dz = np.diff(z_under)
        V_under = frustum.frustumVol(r_under[:-1], r_under[1:], dz)
        V_under_tot = V_under.sum()
        outputs["displacement"] = V_under_tot
        outputs["buoyancy_force"] = rho_water * outputs["displacement"] * gravity

        # Compute Center of Buoyancy in z-coordinates (0=waterline)
        # First get z-coordinates of CG of all frustums
        z_cg_under = frustum.frustumCG(r_under[:-1], r_under[1:], dz) + z_under[:-1]
        z_cb = np.dot(z_cg_under, V_under) / V_under_tot
        s_cb = np.interp(z_cb, z_under, s_under)
        cb = xyz0 + s_cb * dxyz
        outputs["center_of_buoyancy"] = cb
        outputs["idx_cb"] = util.closest_node(xyz, cb)

        # 2nd moment of area for circular cross section
        # Note: Assuming Iwater here depends on "water displacement" cross-section
        # and not actual moment of inertia type of cross section (thin hoop)
        outputs["Iwaterx"] = 0.25 * np.pi * r_waterline**4.0
        outputs["Iwatery"] = 0.25 * np.pi * r_waterline**4.0
        outputs["Awater"] = np.pi * r_waterline**2.0

        # Added mass
        Ca = inputs["ca_usr_grid_full"]
        Ca = Ca if np.all(np.real(Ca) >= 0.0) else np.ones(len(s_full))

        def side(s):
            ma = rho_water * np.interp(s, s_full, Ca) * np.pi * np.interp(s, s_full, R_od) ** 2
            return ma, ma

        ends = end_masses(rho_water, s_under, 2.0 * r_under, s_ghost1, s_ghost2, waterline)
        outputs["added_mass"] = member_added_mass(xyz0, dxyz, s_under, dz, side, ends)

    def setup_partials(self):
        declare_hydro_partials(self, ["outer_diameter_full"])
        nodes = np.arange(self.options["n_full"])
        self.declare_partials("d_eff", "outer_diameter_full", rows=nodes, cols=nodes)
        self.declare_partials("d_eff", ["joint1", "joint2"])

    def compute_partials(self, inputs, partials):
        hydro_partials(self, inputs, partials, ["outer_diameter_full"])

        d, dxyz = inputs["outer_diameter_full"], inputs["joint2"] - inputs["joint1"]
        height = 1e-8 + dxyz[2]
        slope = dxyz[0] / height
        tilt = np.arctan(slope)
        partials["d_eff", "outer_diameter_full"] = 1.0 / np.cos(tilt)
        dtilt = np.array([1.0, 0.0, -slope]) / height / (1.0 + slope**2)
        J = np.outer(d, np.sin(tilt) / np.cos(tilt) ** 2 * dtilt)
        partials["d_eff", "joint2"], partials["d_eff", "joint1"] = J, -J


class RectangularMemberHydro(ExplicitComponent):
    """
    Compute rectangular member substructure elements in floating offshore wind turbines.

    Parameters
    ----------
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    rho_water : float, [kg/m**3]
        density of water
    s_full : numpy array[n_full], [m]
        non-dimensional coordinates of section nodes
    z_full : numpy array[n_full], [m]
        z-coordinates of section nodes
    side_length_a_full : numpy array[n_full], [m]
        side length a at each section node bottom to top (length = nsection + 1)
    side_length_b_full : numpy array[n_full], [m]
        side length b at each section node bottom to top (length = nsection + 1)
    ca_usr_grid_full, cay_usr_grid_full : numpy array[n_full]
        added mass coefficients for flow along sides a and b, relative to the displaced water.  Negative for values from the
        aspect ratio


    Returns
    -------
    center_of_buoyancy : numpy array[3], [m]
        z-position CofB of member
    displacement : float, [m**3]
        Volume of water displaced by member
    buoyancy_force : float, [N]
        Net z-force from buoyancy on member
    idx_cb : int
        Index of closest node to center of buoyancy
    Awater : float, [m**2]
        Area of waterplace cross section
    Iwaterx, Iwatery : float, [m**4]
        Second moment of area of waterplane cross section
    added_mass : numpy array[6, 6], [kg]
        hydrodynamic added mass matrix for motions of the origin at the water surface
    waterline_centroid : numpy array[2], [m]
        x-y center of waterplane crossing for this member

    """

    coefficients = ["ca_usr_grid_full", "cay_usr_grid_full"]

    def initialize(self):
        self.options.declare("n_full")

    def setup(self):
        n_full = self.options["n_full"]

        # Variables local to the class and not OpenMDAO
        self.ibox = None

        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_input("nodes_xyz", np.zeros((n_full, 3)), units="m")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("s_full", np.zeros(n_full), units="m")
        self.add_input("z_full", np.zeros(n_full), units="m")
        self.add_input("side_length_a_full", np.zeros(n_full), units="m")
        self.add_input("side_length_b_full", np.zeros(n_full), units="m")
        self.add_input("ca_usr_grid_full", -np.ones(n_full))
        self.add_input("cay_usr_grid_full", -np.ones(n_full))
        self.add_input("s_ghost1", 0.0)
        self.add_input("s_ghost2", 1.0)

        self.add_output("center_of_buoyancy", np.zeros(3), units="m")
        self.add_output("displacement", 0.0, units="m**3")
        self.add_output("buoyancy_force", 0.0, units="N")
        self.add_output("idx_cb", 0)
        self.add_output("Awater", 0.0, units="m**2")
        self.add_output("Iwaterx", 0.0, units="m**4")
        self.add_output("Iwatery", 0.0, units="m**4")
        self.add_output("added_mass", np.zeros((6, 6)), units="kg")
        self.add_output("waterline_centroid", np.zeros(2), units="m")
        self.add_output("z_dim", np.zeros(n_full), units="m")

    def compute(self, inputs, outputs):
        # Unpack variables
        s_full = inputs["s_full"]
        s_ghost1 = inputs["s_ghost1"][0]
        s_ghost2 = inputs["s_ghost2"][0]
        z_full = inputs["z_full"]
        a = inputs["side_length_a_full"]
        b = inputs["side_length_b_full"]
        rho_water = inputs["rho_water"]

        # Get coordinates at full nodes
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0
        xyz = inputs["nodes_xyz"]
        z_node = np.real(xyz[:, 2])

        # Dimensions away from vertical
        tilt = np.arctan(dxyz[0] / (1e-8 + dxyz[2]))
        outputs["z_dim"] = xyz0[2] + s_full * dxyz[2]
        # outputs["d_eff"] = inputs["outer_diameter_full"] / np.cos(tilt) # Is this d_eff used anywhere?

        # Compute volume of each section and mass of displaced water by section
        # Find the radius at the waterline so that we can compute the submerged volume as a sum of frustum sections
        if z_node.min() < 0.0 and z_node.max() > 0.0:
            s_waterline = np.interp(0.0, xyz[:, 2], s_full)
            ind = np.where(z_node < 0.0)[0]
            s_under = np.r_[s_full[ind], s_waterline]
            waterline = True
            outputs["waterline_centroid"] = (xyz0 + s_waterline * dxyz)[:2]
        elif z_node.max() < 0.0:
            s_under = s_full
            waterline = False
            a_waterline = 0.0
            b_waterline = 0.0
            outputs["waterline_centroid"] = np.zeros(2)
        else:
            return

        # Make sure we account for overlaps
        if np.real(s_under[0]) < np.real(s_ghost1):
            s_under = np.unique(np.r_[s_ghost1, np.maximum(s_ghost1, s_under)])
        if np.real(s_under[-1]) > np.real(s_ghost2):
            s_under = np.unique(np.r_[np.minimum(s_ghost2, s_under), s_ghost2])

        # Get geometry of valid sections
        z_under = np.interp(s_under, s_full, z_full)
        a_under = np.interp(s_under, s_full, a)
        b_under = np.interp(s_under, s_full, b)

        if waterline:
            a_waterline = a_under[-1]
            b_waterline = b_under[-1]

        # Submerged volume (with zero-padding)
        dz = np.diff(z_under)
        V_under = frustum.RectangularFrustumVol(a_under[:-1], b_under[:-1], a_under[1:], b_under[1:], dz)
        V_under_tot = V_under.sum()
        outputs["displacement"] = V_under_tot
        outputs["buoyancy_force"] = rho_water * outputs["displacement"] * gravity

        # Compute Center of Buoyancy in z-coordinates (0=waterline)
        # First get z-coordinates of CG of all frustums
        z_cg_under = frustum.RectangularFrustumCG(a_under[:-1], b_under[:-1], a_under[1:], b_under[1:], dz) + z_under[:-1]
        z_cb = np.dot(z_cg_under, V_under) / V_under_tot
        s_cb = np.interp(z_cb, z_under, s_under)
        cb = xyz0 + s_cb * dxyz
        outputs["center_of_buoyancy"] = cb
        outputs["idx_cb"] = util.closest_node(xyz, cb)

        # 2nd moment of area for rectangular cross section
        # Note: Assuming Iwater here depends on "water displacement" cross-section
        # and not actual moment of inertia type of cross section (thin hoop)
        outputs["Iwaterx"] =a_waterline*b_waterline**3/12
        outputs["Iwatery"] =b_waterline*a_waterline**3/12
        outputs["Awater"] = a_waterline * b_waterline

        # Added mass.  Side b is along the local y-axis, and flow along it meets side a
        def coefficient(name, s, AR, width, area):
            Ca = inputs[name]
            if np.all(np.real(Ca) >= 0.0):
                return np.interp(s, s_full, Ca) * area
            return rectangular_Ca(AR)[0] * 0.25 * np.pi * width**2

        def side(s):
            a_s, b_s = np.interp(s, s_full, a), np.interp(s, s_full, b)
            along_a = coefficient("ca_usr_grid_full", s, a_s / b_s, b_s, a_s * b_s)
            along_b = coefficient("cay_usr_grid_full", s, b_s / a_s, a_s, a_s * b_s)
            return rho_water * along_b, rho_water * along_a

        def spin(s):  # of an ellipse with these axes
            return rho_water * np.pi / 128.0 * (np.interp(s, s_full, a) ** 2 - np.interp(s, s_full, b) ** 2) ** 2

        D = 2.0 * np.sqrt(a_under * b_under / np.pi)  # circle with the same area
        ends = end_masses(rho_water, s_under, D, s_ghost1, s_ghost2, waterline)
        outputs["added_mass"] = member_added_mass(xyz0, dxyz, s_under, dz, side, ends, spin)

    def setup_partials(self):
        declare_hydro_partials(self, ["side_length_a_full", "side_length_b_full"])

    def compute_partials(self, inputs, partials):
        hydro_partials(self, inputs, partials, ["side_length_a_full", "side_length_b_full"])


class Global2MemberLoads(ExplicitComponent):
    """
    Converts the loading from the global c.s. to the member (element) c.s.

    Parameters
    ----------
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    s_full : numpy array[n_full], [m]
        non-dimensional coordinates of section nodes
    s_all : numpy array[npts]
        Final non-dimensional points of all internal member nodes
    Px_global : numpy array[npts], [N/m]
        x-Force density in global coordinates at member nodes
    Py_global : numpy array[npts], [N/m]
        y-Force density in global coordinates at member nodes
    Pz_global : numpy array[npts], [N/m]
        z-Force density in global coordinates at member nodes


    Returns
    -------
    Px : numpy array[npts], [N/m]
        x-Force density in element coordinates (x along axis) at member nodes
    Py : numpy array[npts], [N/m]
        y-Force density in element coordinates (x along axis) at member nodes
    Pz : numpy array[npts], [N/m]
        z-Force density in element coordinates (x along axis) at member nodes

    """

    def initialize(self):
        self.options.declare("n_full")
        self.options.declare("memmax", default=False)

    def setup(self):
        n_full = self.options["n_full"]

        # Variables local to the class and not OpenMDAO
        self.ibox = None

        initval = NULL * np.ones(self.options["memmax"]) if self.options["memmax"] else np.zeros(n_full)

        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_input("s_full", np.zeros(n_full), units="m")
        self.add_input("s_all", initval)
        self.add_input("Px_global", np.zeros(n_full), units="N/m")
        self.add_input("Py_global", np.zeros(n_full), units="N/m")
        self.add_input("Pz_global", np.zeros(n_full), units="N/m")
        self.add_input("qdyn_global", np.zeros(n_full), units="Pa")

        self.add_output("Px", initval, units="N/m")
        self.add_output("Py", initval, units="N/m")
        self.add_output("Pz", initval, units="N/m")
        self.add_output("qdyn", initval, units="Pa")

    def compute(self, inputs, outputs):
        memmax = self.options["memmax"]

        # Unpack variables
        s_full = inputs["s_full"]
        xyz0 = inputs["joint1"]
        xyz1 = inputs["joint2"]
        dxyz = xyz1 - xyz0
        if memmax:
            nnode = np.where(np.real(inputs["s_all"]) == NULL)[0][0]
            s_grid = inputs["s_all"][:nnode]

            # Put global loads on denser grid
            Px_g = np.interp(s_grid, s_full, inputs["Px_global"])
            Py_g = np.interp(s_grid, s_full, inputs["Py_global"])
            Pz_g = np.interp(s_grid, s_full, inputs["Pz_global"])
            qdyn_g = np.interp(s_grid, s_full, inputs["qdyn_global"])
        else:
            nnode = s_full.size
            s_grid = s_full
            Px_g, Py_g, Pz_g = inputs["Px_global"], inputs["Py_global"], inputs["Pz_global"]
            qdyn_g = inputs["qdyn_global"]

        # Directions of the member, the same as in the frame that takes these loads
        R = util.member_axes(dxyz)
        P_local = R @ np.c_[Px_g, Py_g, Pz_g].T

        # Store local loads
        if memmax:
            Px = NULL * np.ones(memmax)
            Py = NULL * np.ones(memmax)
            Pz = NULL * np.ones(memmax)
            qdyn = NULL * np.ones(memmax)
        else:
            Px = np.zeros(nnode)
            Py = np.zeros(nnode)
            Pz = np.zeros(nnode)
            qdyn = np.zeros(nnode)

        Px[:nnode] = P_local[0, :]
        Py[:nnode] = P_local[1, :]
        Pz[:nnode] = P_local[2, :]
        outputs["Px"] = Px
        outputs["Py"] = Py
        outputs["Pz"] = Pz

        qdyn[:nnode] = qdyn_g
        outputs["qdyn"] = qdyn

    def setup_partials(self):
        nodes = np.arange(self.options["n_full"])
        forces, loads = ["Px", "Py", "Pz"], ["Px_global", "Py_global", "Pz_global"]
        self.declare_partials(forces, ["joint1", "joint2"])
        if self.options["memmax"]:
            self.declare_partials(forces, loads + ["s_full"])
            self.declare_partials("qdyn", ["qdyn_global", "s_full"])
            self.declare_partials(forces + ["qdyn"], "s_all", rows=np.arange(self.options["memmax"]), cols=np.arange(self.options["memmax"]))
        else:
            self.declare_partials(forces, loads, rows=nodes, cols=nodes)
            self.declare_partials("qdyn", "qdyn_global", rows=nodes, cols=nodes, val=1.0)

    def compute_partials(self, inputs, partials):
        memmax = self.options["memmax"]
        P = np.c_[inputs["Px_global"], inputs["Py_global"], inputs["Pz_global"]]
        dxyz = inputs["joint2"] - inputs["joint1"]
        R = util.member_axes(dxyz)
        with np.complex_step():
            dR = [util.member_axes(dxyz + 1j * STEP * e).imag / STEP for e in np.eye(3)]

        # W puts the loads on the nodes of the member.  Its rows after the last node are zero
        if memmax:
            s_all, s_full = inputs["s_all"], inputs["s_full"]
            nnode = np.where(s_all == NULL)[0][0]
            W, D = np.zeros((memmax, s_full.size)), np.zeros((memmax, s_full.size))
            W[:nnode], D[:nnode] = util.interp_weights(s_all[:nnode], s_full)
            P_nodes, slopes = W @ P, D @ np.c_[P @ R.T, inputs["qdyn_global"]]
            partials["qdyn", "qdyn_global"] = W
            for k, of in enumerate(("Px", "Py", "Pz", "qdyn")):
                partials[of, "s_all"] = slopes[:, k]
                partials[of, "s_full"] = -slopes[:, [k]] * W
        else:
            P_nodes = P

        for k, of in enumerate(("Px", "Py", "Pz")):
            for j, wrt in enumerate(("Px_global", "Py_global", "Pz_global")):
                partials[of, wrt] = R[k, j] * W if memmax else R[k, j]
            partials[of, "joint2"] = J = np.stack([P_nodes @ v[k] for v in dR], axis=1)
            partials[of, "joint1"] = -J


class LoadMux(ExplicitComponent):
    """
    Muxes (concatenates) multiple loading cases into one input array

    Parameters
    ----------
    lc0:Px : numpy array[npts], [N/m]
        x-Force density in element coordinates (x along axis) at member nodes
    lc0:Py : numpy array[npts], [N/m]
        y-Force density in element coordinates (x along axis) at member nodes
    lc0:Pz : numpy array[npts], [N/m]
        z-Force density in element coordinates (x along axis) at member nodes


    Returns
    -------
    Px : numpy array[npts], [N/m]
        x-Force density in element coordinates (x along axis) at member nodes
    Py : numpy array[npts], [N/m]
        y-Force density in element coordinates (x along axis) at member nodes
    Pz : numpy array[npts], [N/m]
        z-Force density in element coordinates (x along axis) at member nodes

    """

    def initialize(self):
        self.options.declare("n_dlc")
        self.options.declare("n_full")
        self.options.declare("memmax", default=False)

    def setup(self):
        n_dlc = self.options["n_dlc"]
        n_full = self.options["n_full"]
        initval = NULL * np.ones(self.options["memmax"]) if self.options["memmax"] else np.zeros(n_full)
        outval = np.tile(initval, (n_dlc, 1)).T

        for k in range(n_dlc):
            lc = "" if n_dlc == 1 else str(k + 1)
            self.add_input(f"lc{lc}:Px", initval, units="N/m")
            self.add_input(f"lc{lc}:Py", initval, units="N/m")
            self.add_input(f"lc{lc}:Pz", initval, units="N/m")
            self.add_input(f"lc{lc}:qdyn", initval, units="Pa")

        self.add_output("Px", outval, units="N/m")
        self.add_output("Py", outval, units="N/m")
        self.add_output("Pz", outval, units="N/m")
        self.add_output("qdyn", outval, units="Pa")

    def compute(self, inputs, outputs):
        n_dlc = self.options["n_dlc"]

        Px, Py, Pz, qdyn = [], [], [], []
        for k in range(n_dlc):
            lc = "" if n_dlc == 1 else str(k + 1)

            Px = np.append(Px, inputs[f"lc{lc}:Px"])
            Py = np.append(Py, inputs[f"lc{lc}:Py"])
            Pz = np.append(Pz, inputs[f"lc{lc}:Pz"])
            qdyn = np.append(qdyn, inputs[f"lc{lc}:qdyn"])

        outputs["Px"] = Px.reshape((n_dlc, -1)).T
        outputs["Py"] = Py.reshape((n_dlc, -1)).T
        outputs["Pz"] = Pz.reshape((n_dlc, -1)).T
        outputs["qdyn"] = qdyn.reshape((n_dlc, -1)).T

    def setup_partials(self):
        n_dlc = self.options["n_dlc"]
        nodes = np.arange(self.options["memmax"] or self.options["n_full"])
        for k in range(n_dlc):
            lc = "" if n_dlc == 1 else str(k + 1)
            for load in ("Px", "Py", "Pz", "qdyn"):
                self.declare_partials(load, f"lc{lc}:{load}", rows=nodes * n_dlc + k, cols=nodes, val=1.0)


class CylinderPostFrame(ExplicitComponent):
    """
    Postprocess results from Frame3DD.

    Parameters
    ----------
    z_full : numpy array[n_full], [m]
        location along tower. start at bottom and go to top
    outer_diameter_full : numpy array[n_full], [m]
        effective tower diameter for section
    t_full : numpy array[n_full-1], [m]
        effective shell thickness for section
    bending_height : float, [m]
        Height beyond support to use as bending lever arm in Eurocode constraints
    E_full : numpy array[n_full-1], [Pa]
        Isotropic Youngs modulus of the materials along the tower sections.
    G_full : numpy array[n_full-1], [Pa]
        Isotropic shear modulus of the materials along the tower sections.
    rho_full : numpy array[n_full-1], [kg/m**3]
        Density of the materials along the tower sections.
    sigma_y_full : numpy array[n_full-1], [Pa]
        yield stress
    cylinder_Fz : numpy array[n_full-1], [N]
        Axial foce in vertical z-direction in cylinder structure.
    cylinder_Vx : numpy array[n_full-1], [N]
        Shear force in x-direction in cylinder structure.
    cylinder_Vy : numpy array[n_full-1], [N]
        Shear force in y-direction in cylinder structure.
    cylinder_Mxx : numpy array[n_full-1], [N*m]
        Moment about x-axis in cylinder structure.
    cylinder_Myy : numpy array[n_full-1], [N*m]
        Moment about y-axis in cylinder structure.
    cylinder_Mzz : numpy array[n_full-1], [N*m]
        Moment about z-axis in cylinder structure.
    qdyn : numpy array[n_full], [Pa]
        dynamic pressure

    Returns
    -------
    axial_stress : numpy array[n_full-1], [Pa]
        Axial stress in cylinder structure
    shear_stress : numpy array[n_full-1], [Pa]
        Shear stress in cylinder structure
    hoop_stress : numpy array[n_full-1], [Pa]
        Hoop stress in cylinder structure calculated with simple method used in API
        standards
    hoop_stress_euro : numpy array[n_full-1], [Pa]
        Hoop stress in cylinder structure calculated with Eurocode method
    stress : numpy array[n_full-1]
        Von Mises stress utilization along tower at specified locations. Includes safety
        factor.
    shell_buckling : numpy array[n_full-1]
        Shell buckling constraint. Should be < 1 for feasibility. Includes safety
        factors
    global_buckling : numpy array[n_full-1]
        Global buckling constraint. Should be < 1 for feasibility. Includes safety
        factors

    """

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("n_dlc")
        self.options.declare("n_full")

    def setup(self):
        n_dlc = self.options["n_dlc"]
        n_full = self.options["n_full"]

        # effective geometry -- used for handbook methods to estimate hoop stress, buckling, fatigue
        self.add_input("z_full", np.zeros(n_full), units="m")
        self.add_input("outer_diameter_full", np.zeros(n_full), units="m")
        self.add_input("t_full", np.zeros(n_full - 1), units="m")
        self.add_input("bending_height", 0.0, units="m")

        # Material properties
        self.add_input("E_full", np.zeros(n_full - 1), units="Pa")
        self.add_input("G_full", np.zeros(n_full - 1), units="Pa")
        self.add_input("rho_full", np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("sigma_y_full", np.zeros(n_full - 1), units="Pa")

        self.add_input("section_A", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Asx", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Asy", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Ixx", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_Iyy", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_J0", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_rho", np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("section_E", np.zeros(n_full - 1), units="Pa")
        self.add_input("section_G", np.zeros(n_full - 1), units="Pa")
        self.add_input("section_L", np.zeros(n_full - 1), units="m")

        # Processed Frame3DD/OpenFAST outputs
        self.add_input("cylinder_Fz", val=np.zeros((n_full - 1, n_dlc)), units="N")
        self.add_input("cylinder_Vx", val=np.zeros((n_full - 1, n_dlc)), units="N")
        self.add_input("cylinder_Vy", val=np.zeros((n_full - 1, n_dlc)), units="N")
        self.add_input("cylinder_Mxx", val=np.zeros((n_full - 1, n_dlc)), units="N*m")
        self.add_input("cylinder_Myy", val=np.zeros((n_full - 1, n_dlc)), units="N*m")
        self.add_input("cylinder_Mzz", val=np.zeros((n_full - 1, n_dlc)), units="N*m")
        self.add_input("qdyn", val=np.zeros((n_full, n_dlc)), units="Pa")

        # Load analysis
        self.add_output("axial_stress", val=np.zeros((n_full - 1, n_dlc)), units="Pa")
        self.add_output("shear_stress", val=np.zeros((n_full - 1, n_dlc)), units="Pa")
        self.add_output("hoop_stress", val=np.zeros((n_full - 1, n_dlc)), units="Pa")

        self.add_output("hoop_stress_euro", val=np.zeros((n_full - 1, n_dlc)), units="Pa")
        self.add_output("constr_stress", np.zeros((n_full - 1, n_dlc)))
        self.add_output("constr_shell_buckling", np.zeros((n_full - 1, n_dlc)))
        self.add_output("constr_global_buckling", np.zeros((n_full - 1, n_dlc)))

    def compute(self, inputs, outputs):
        for name, v in self.checks(inputs).items():
            outputs[name] = v

    def checks(self, inputs, column=None, shell=True):
        """All outputs, as a dictionary, without the shell buckling of the Eurocode if shell is False.

        In the DNV method the sections depend on each other through a few values of the whole column: its length, the
        mean stresses and the buckling limit.  For derivatives compute_partials gives them in column, a list with a
        dictionary for each load case.  Then each section only depends on its own inputs, and there are two more results:
        the "bending" stress, and the "margin" of each section at its buckling limit, which has to stay zero.
        """
        outputs = {}

        # Unpack some variables
        n_dlc = self.options["n_dlc"]
        sigma_y = np.tile(inputs["sigma_y_full"], (n_dlc, 1)).T
        E = np.tile(inputs["E_full"], (n_dlc, 1)).T
        G = np.tile(inputs["G_full"], (n_dlc, 1)).T
        z = np.tile(inputs["z_full"], (n_dlc, 1)).T
        t = np.tile(inputs["t_full"], (n_dlc, 1)).T
        d = np.tile(inputs["outer_diameter_full"], (n_dlc, 1)).T
        h = np.diff(z, axis=0)
        d_sec, _ = util.nodal2sectional(d)
        r_sec = 0.5 * d_sec

        # Geom properties
        #itube = cs.Tube(d_sec, t)
        Az = np.tile(inputs["section_A"], (n_dlc, 1)).T
        Asx = np.tile(inputs["section_Asx"], (n_dlc, 1)).T
        Asy = np.tile(inputs["section_Asy"], (n_dlc, 1)).T
        Jz = np.tile(inputs["section_J0"], (n_dlc, 1)).T
        Ixx = np.tile(inputs["section_Ixx"], (n_dlc, 1)).T
        Iyy = np.tile(inputs["section_Iyy"], (n_dlc, 1)).T

        L_buckling = self.options["modeling_options"]["buckling_length"]
        gamma_f = self.options["modeling_options"]["gamma_f"]
        gamma_m = self.options["modeling_options"]["gamma_m"]
        gamma_n = self.options["modeling_options"]["gamma_n"]
        gamma_b = self.options["modeling_options"]["gamma_b"]

        # axial and shear stress
        qdyn, _ = util.nodal2sectional(inputs["qdyn"])

        ##R = self.d/2.0
        ##x_stress = R*np.cos(self.theta_stress)
        ##y_stress = R*np.sin(self.theta_stress)
        ##axial_stress = Fz/self.Az + Mxx/self.Ixx*y_stress - Myy/Iyy*x_stress
        #        V = Vy*x_stress/R - Vx*y_stress/R  # shear stress orthogonal to direction x,y
        #        shear_stress = 2. * V / self.Az  # coefficient of 2 for a hollow circular section, but should be conservative for other shapes

        # Get loads from Framee3dd/OpenFAST
        Fz = inputs["cylinder_Fz"]
        Vx = inputs["cylinder_Vx"]
        Vy = inputs["cylinder_Vy"]
        Mxx = inputs["cylinder_Mxx"]
        Myy = inputs["cylinder_Myy"]
        Mzz = inputs["cylinder_Mzz"]

        M = np.sqrt(Mxx**2 + Myy**2)
        V = np.sqrt(Vx**2 + Vy**2)

        # See http://svn.code.sourceforge.net/p/frame3dd/code/trunk/doc/Frame3DD-manual.html#structuralmodeling
        outputs["axial_stress"] = axial_stress = np.abs(Fz) / Az + M * r_sec / Iyy
        outputs["shear_stress"] = shear_stress = np.abs(Mzz) / Jz * r_sec + V / Asx
        outputs["hoop_stress"] = hoop_stress = util_con.hoopStress(d_sec, t, qdyn)
        outputs["constr_stress"] = util_con.TubevonMisesStressUtilization(
            axial_stress, hoop_stress, shear_stress, gamma_f * gamma_m * gamma_n, sigma_y
        )

        shell_buckling = np.zeros(axial_stress.shape)
        global_buckling = np.zeros(axial_stress.shape)
        if self.eurocode:
            # Use Euro-code method
            L_buckling = L_buckling * np.ones(axial_stress.shape)
            hoop_euro = util_euro.hoopStressEurocode(d_sec, t, L_buckling, hoop_stress)
            outputs["hoop_stress_euro"] = hoop_euro

            if shell:
                shell_buckling = util_euro.shellBucklingEurocode(
                    d, t, axial_stress, hoop_euro, shear_stress, L_buckling, E, sigma_y, gamma_f, gamma_b
                )

            h_cyl = inputs["bending_height"]
            global_buckling = util_euro.bucklingGL(d_sec, t, Fz, M, h_cyl, E, sigma_y, gamma_f, gamma_b)

        else:
            # Use DNV-GL CP202 Method
            # Note that the buckling length here is the mesh element length, when it should probably be the plate height / section length.
            # This is a known compromise for consistency with OpenMDAO vector sizes with the Eurocode and other inputs/outputs
            check = util_dnvgl.CylinderBuckling(
                h[:, 0],
                d[:, 0],
                t[:, 0],
                E=E[:, 0],
                G=G[:, 0],
                sigma_y=sigma_y[:, 0],
                gamma=gamma_f * gamma_b,
                A=Az[:,0],
                I=Ixx[:,0],
            )

            if column is None:
                for k in range(n_dlc):
                    results = check.run_buckling_checks(
                        Fz[:, k], M[:, k], hoop_stress[:, k], shear_stress[:, k]
                    )
                    shell_buckling[:, k] = results["Shell"]
                    global_buckling[:, k] = results["Global"]
            else:
                outputs["bending"], outputs["margin"] = np.zeros(Fz.shape), np.zeros(Fz.shape)
                for k, c in enumerate(column):
                    check.length = c["length"]
                    sigma_a, sigma_m = check.axial_stresses(Fz[:, k], M[:, k])
                    shell_buckling[:, k] = check.utilization_shell(sigma_a, sigma_m, hoop_stress[:, k], shear_stress[:, k])
                    global_buckling[:, k] = check.utilization_global(sigma_a, sigma_m, c["fak"])
                    outputs["bending"][:, k] = sigma_m
                    outputs["margin"][:, k] = check.utilization_shell(c["limit"], *c["means"]) - 1.0

        outputs["constr_shell_buckling"] = shell_buckling
        outputs["constr_global_buckling"] = global_buckling
        return outputs

    @property
    def eurocode(self):
        return self.options["modeling_options"]["buckling_method"].lower().find("euro") >= 0

    def setup_partials(self):
        n_dlc, n = self.options["n_dlc"], self.options["n_full"] - 1
        axial = ["cylinder_Fz", "cylinder_Mxx", "cylinder_Myy", "section_A", "section_Iyy", "outer_diameter_full"]
        shear = ["cylinder_Vx", "cylinder_Vy", "cylinder_Mzz", "section_Asx", "section_J0", "outer_diameter_full"]
        hoop = ["qdyn", "outer_diameter_full", "t_full"]
        stresses = axial + shear + hoop
        self.depends = {"axial_stress": axial, "shear_stress": shear, "hoop_stress": hoop, "constr_stress": stresses + ["sigma_y_full"]}
        column = ["cylinder_Fz", "cylinder_Mxx", "cylinder_Myy", "outer_diameter_full", "t_full", "E_full", "sigma_y_full"]
        if self.eurocode:
            self.depends["hoop_stress_euro"] = hoop
            self.depends["constr_shell_buckling"] = stresses + ["E_full", "sigma_y_full"]
            self.depends["constr_global_buckling"] = column
            self.declare_partials("constr_global_buckling", "bending_height")
        else:
            shell = [k for k in shear + hoop if k not in column] + column + ["section_Ixx", "z_full", "G_full"]
            self.depends["constr_shell_buckling"] = shell
            self.depends["constr_global_buckling"] = shell + ["section_A"]

        # Rows are sections and load cases.  Columns are sections or nodes, and load cases for the loads
        section, case = (v.ravel() for v in np.mgrid[:n, :n_dlc])
        rows = np.arange(n * n_dlc)
        i, j, k = (v.ravel() for v in np.mgrid[:n, :n, :n_dlc])
        for of, inputs in self.depends.items():
            coupled = of == "constr_global_buckling" and not self.eurocode
            for wrt in dict.fromkeys(inputs):
                load = wrt == "qdyn" or wrt.startswith("cylinder")
                if coupled and not load:
                    self.declare_partials(of, wrt)
                elif coupled and wrt == "qdyn":
                    i2, j2, k2 = (v.ravel() for v in np.mgrid[:n, : n + 1, :n_dlc])
                    self.declare_partials(of, wrt, rows=i2 * n_dlc + k2, cols=j2 * n_dlc + k2)
                elif coupled:
                    self.declare_partials(of, wrt, rows=i * n_dlc + k, cols=j * n_dlc + k)
                elif wrt in self.NODAL:
                    lower, step = (rows, n_dlc) if load else (section, 1)
                    self.declare_partials(of, wrt, rows=np.r_[rows, rows], cols=np.r_[lower, lower + step])
                else:
                    self.declare_partials(of, wrt, rows=rows, cols=rows if load else section)

    NODAL = ("z_full", "outer_diameter_full", "qdyn")

    def _column(self, inputs):
        """The values that couple the sections in the DNV method, for each load case, and derivatives of them."""
        n_dlc, n = self.options["n_dlc"], self.options["n_full"] - 1
        y = self.checks(inputs)
        check = util_dnvgl.CylinderBuckling(
            np.diff(inputs["z_full"]),
            inputs["outer_diameter_full"],
            inputs["t_full"],
            E=inputs["E_full"],
            G=inputs["G_full"],
            sigma_y=inputs["sigma_y_full"],
            gamma=self.options["modeling_options"]["gamma_f"] * self.options["modeling_options"]["gamma_b"],
            A=inputs["section_A"],
            I=inputs["section_Ixx"],
        )
        length = check.length
        M = np.sqrt(inputs["cylinder_Mxx"] ** 2 + inputs["cylinder_Myy"] ** 2)
        column = []
        for k in range(n_dlc):
            sigma_a, sigma_m = check.axial_stresses(inputs["cylinder_Fz"][:, k], M[:, k])
            means = [np.mean(v) for v in (sigma_m, y["hoop_stress"][:, k], y["shear_stress"][:, k])]
            limit = check.axial_limit(*means)
            fak = check.mean_limit(limit)
            with np.complex_step():
                margins = []
                for i in range(4):
                    x = [v + 1j * STEP * (i == q) for q, v in enumerate([limit] + means)]
                    margins.append(np.imag(check.utilization_shell(*x)) / STEP)
                by_fak = np.imag(check.utilization_global(sigma_a, sigma_m, fak + 1j * STEP)) / STEP
                check.length = length + 1j * STEP
                by_length = np.imag(check.utilization_global(sigma_a, sigma_m, fak)) / STEP
                check.length = length

            # fak is the mean size of the limits, unless its lower bound is active.  Limits of zero are fixed
            bounded = np.abs(limit).mean() < 0.01 * np.mean(inputs["sigma_y_full"])
            free = (limit != 0.0) & (np.abs(check.utilization_shell(limit, *means) - 1.0) < 1e-6) & (not bounded)
            by_margin = np.zeros(n)
            by_margin[free] = -np.sign(limit[free]) / n / margins[0][free]
            column.append(
                dict(
                    length=length, means=means, limit=limit, fak=fak, by_fak=by_fak, by_length=by_length, by_margin=by_margin,
                    by_means=[by_margin @ v / n for v in margins[1:]], by_yield=0.01 / n if bounded else 0.0,
                )
            )  # fmt: skip
        return column

    def _shell_partials(self, inputs):
        """Derivatives of the shell buckling of the Eurocode with respect to the stresses and properties of each section."""
        opt = self.options["modeling_options"]
        y = self.checks(inputs, shell=False)
        d, t, E, sigma_y = (inputs[k][:, np.newaxis] for k in ("outer_diameter_full", "t_full", "E_full", "sigma_y_full"))
        return util_euro.shellBucklingEurocode_partials(
            d, t, y["axial_stress"], y["hoop_stress_euro"], y["shear_stress"], opt["buckling_length"], E, sigma_y,
            opt["gamma_f"], opt["gamma_b"],
        )  # fmt: skip

    def compute_partials(self, inputs, partials):
        """One complex step per input, or two for values at nodes, changes all sections at once, because each section only
        depends on its own values.  The coupling of the sections by the DNV method is added as a product of vectors.  The shell
        buckling of the Eurocode follows from the changes of the stresses and its derivatives, which are computed once."""
        n_dlc, n = self.options["n_dlc"], self.options["n_full"] - 1
        column = None if self.eurocode else self._column(inputs)
        x = {k: inputs[k].astype(complex) for k in inputs}
        shell = self._shell_partials(inputs) if self.eurocode else None
        direct = {"t_full": "t", "E_full": "E", "sigma_y_full": "sigma_y"}

        def change(wrt, direction):
            with np.complex_step():
                y = self.checks({**x, wrt: inputs[wrt] + 1j * STEP * direction}, column, shell=False)
            y = {k: np.imag(v) / STEP for k, v in y.items()}
            if shell is not None:
                stresses = (("sigma_z", "axial_stress"), ("sigma_t", "hoop_stress_euro"), ("tau_zt", "shear_stress"))
                dy = sum(shell[k] * y[stress] for k, stress in stresses)
                if wrt in direct:
                    dy = dy + shell[direct[wrt]] * direction
                elif wrt == "outer_diameter_full":
                    dy = dy + shell["d_lower"] * direction[:-1, np.newaxis] + shell["d_upper"] * direction[1:, np.newaxis]
                y["constr_shell_buckling"] = dy
            return y

        def coupled(wrt, dy, dh):
            """Derivatives of the global utilization in all sections, load cases last, for changes in one section."""
            J = np.zeros((n, n, n_dlc))
            J[np.arange(n), np.arange(n)] = dy["constr_global_buckling"]
            for k, c in enumerate(column):
                dfak = c["by_margin"] * dy["margin"][:, k]
                for v, name in zip(c["by_means"], ("bending", "hoop_stress", "shear_stress")):
                    dfak = dfak + v * dy[name][:, k]
                if wrt == "sigma_y_full":
                    dfak = dfak + c["by_yield"]
                J[:, :, k] += np.outer(c["by_fak"], dfak) + np.outer(c["by_length"], dh * np.ones(n))
            return J

        for wrt in dict.fromkeys(k for v in self.depends.values() for k in v):
            of = [k for k, v in self.depends.items() if wrt in v]
            if wrt in self.NODAL:
                # Even and odd nodes in turn, so that only one end of each section changes
                even = np.arange(n + 1) % 2 == 0
                shape = (-1,) + (1,) * (inputs[wrt].ndim - 1)
                dy = [change(wrt, v.reshape(shape)) for v in (even, ~even)]
                first = even[:-1, np.newaxis]
                lower = {k: np.where(first, dy[0][k], dy[1][k]) for k in dy[0]}
                upper = {k: np.where(first, dy[1][k], dy[0][k]) for k in dy[0]}
            else:
                lower, upper = change(wrt, 1.0), None

            for k in of:
                if k == "constr_global_buckling" and column is not None:
                    dh = 1.0 if wrt == "z_full" else 0.0
                    J = coupled(wrt, lower, -dh)
                    if upper is not None:
                        J = np.concatenate((J, np.zeros((n, 1, n_dlc))), axis=1)
                        J[:, 1:] += coupled(wrt, upper, dh)
                    load = wrt == "qdyn" or wrt.startswith("cylinder")
                    partials[k, wrt] = J.ravel() if load else J.transpose(0, 2, 1).reshape(n * n_dlc, -1)
                else:
                    partials[k, wrt] = lower[k].ravel() if upper is None else np.r_[lower[k].ravel(), upper[k].ravel()]

        if self.eurocode:
            partials["constr_global_buckling", "bending_height"] = change("bending_height", 1.0)["constr_global_buckling"].ravel()


class MemberBase(om.Group):
    def initialize(self):
        self.options.declare("column_options")
        self.options.declare("idx")
        self.options.declare("n_mat")
        self.options.declare("n_refine")
        self.options.declare("memmax", default=False)
        self.options.declare("member_shape", default="circular")

    def setup(self):
        opt = self.options["column_options"]
        idx = self.options["idx"]
        n_refine = self.options["n_refine"]
        member_shape = self.options["member_shape"]
        n_height = opt["n_height"][idx]
        n_full = get_nfull(n_height, nref=n_refine)

        # TODO: Use reference axis and curvature, s, instead of assuming everything is vertical on z
        self.add_subsystem(
            "yaml", DiscretizationYAML(options=opt, idx=idx, n_mat=self.options["n_mat"], shape = member_shape), promotes=["*"]
        )

        promlist = ["constr_taper", "constr_d_to_t", "slope"]
        if n_height > 2:
            promlist += ["thickness_slope"]


        if member_shape == "circular":
            self.add_subsystem(
            "gc",
            util_con.GeometricConstraints(nPoints=n_height, diamFlag=True),
            promotes=promlist,
        )
        
            self.connect("wall_thickness", "gc.t")
            member_shape_variables = ["outer_diameter", "ca_usr_grid", "cd_usr_grid"]
            self.connect("outer_diameter", "gc.d")
        elif member_shape == "rectangular":
            # TODO: geometricconstraint hasn't considered rectangular member yet, so no connection
            member_shape_variables = ["side_length_a", "side_length_b", "ca_usr_grid", "cd_usr_grid", "cay_usr_grid", "cdy_usr_grid"]

        self.add_subsystem("geom", MemberDiscretization(n_height=n_height, n_refine=n_refine, member_shape_variables = member_shape_variables), promotes=["*"])

        if member_shape == "circular":
            self.add_subsystem("hydro", MemberHydro(n_full=n_full), promotes=["*"])
        elif member_shape == "rectangular":
            self.add_subsystem("hydro", RectangularMemberHydro(n_full=n_full), promotes=["*"])     


class MemberStandard(om.Group):
    def initialize(self):
        self.options.declare("column_options")
        self.options.declare("idx")
        self.options.declare("n_mat")
        self.options.declare("n_refine", default=1)
        self.options.declare("member_shape", default="circular")

    def setup(self):
        opt = self.options["column_options"]
        idx = self.options["idx"]
        n_mat = self.options["n_mat"]
        n_refine = self.options["n_refine"]
        member_shape = self.options["member_shape"]
        n_height = opt["n_height"][idx]
        n_full = get_nfull(n_height, nref=n_refine)

        self.add_subsystem(
            "base",
            MemberBase(column_options=opt, idx=idx, n_mat=n_mat, n_refine=n_refine, memmax=False, member_shape = member_shape),
            promotes=["*"]
        )

        self.add_subsystem("comp", ShellMassCost(n_full=n_full), promotes=["*"])


class MemberDetailed(om.Group):
    def initialize(self):
        self.options.declare("column_options")
        self.options.declare("idx")
        self.options.declare("n_mat")
        self.options.declare("n_refine", default=1)
        self.options.declare("memmax", default=True)
        self.options.declare("member_shape", default="circular")

    def setup(self):
        opt = self.options["column_options"]
        idx = self.options["idx"]
        n_mat = self.options["n_mat"]
        n_refine = self.options["n_refine"]
        memmax = self.options["memmax"]
        member_shape = self.options["member_shape"]


        self.add_subsystem(
            "base",
            MemberBase(column_options=opt, idx=idx, n_mat=n_mat, n_refine=n_refine, memmax=memmax, member_shape=member_shape),
            promotes=["*"],
        )

        self.add_subsystem("comp", MemberComplex(options=opt, idx=idx, n_refine=n_refine), promotes=["*"])


class MemberLoads(om.Group):
    def initialize(self):
        self.options.declare("n_full")
        self.options.declare("n_lc", default=1)
        self.options.declare("wind", default="Power")
        self.options.declare("hydro", default=True)
        self.options.declare("memmax", default=False)
        self.options.declare("member_shape", default="circular")

    def setup(self):
        n_full = self.options["n_full"]
        nLC = self.options["n_lc"]
        hydro = self.options["hydro"]
        memmax = self.options["memmax"]
        member_shape = self.options["member_shape"]

        if member_shape == "circular":
            prom = [
                ("zref", "wind_reference_height"),
                "shearExp",
                "z0",
                "cd_usr",
                "beta_wind",
                "rho_air",
                "mu_air",
                "yaw",
                ("z", "z_global"),
                ("d", "outer_diameter_full"),
            ]
        elif member_shape == "rectangular":
            prom = [
                ("zref", "wind_reference_height"),
                "shearExp",
                "z0",
                "cd_usr",
                "cdy_usr",
                "beta_wind",
                "rho_air",
                "mu_air",
                "yaw",
                ("z", "z_global"),
                ("a", "side_length_a_full"),
                ("b", "side_length_b_full"),
            ]
        if hydro:
            prom += [
                "rho_water",
                "mu_water",
                "water_depth",
                "beta_wave",
                "Uc",
                "Hsig_wave",
                "Tsig_wave",
            ]
            if member_shape == "circular":
                prom += ["ca_usr"]
            elif member_shape == "rectangular":
                prom += ["ca_usr", "cay_usr"]
        for iLC in range(nLC):
            lc = "" if nLC == 1 else str(iLC + 1)

            self.add_subsystem(
                f"env{lc}",
                CylinderEnvironment(nPoints=n_full, water_flag=hydro, wind=self.options["wind"], member_shape=member_shape),
                promotes=prom,
            )
            # self.connect("z_dim", "z")
            # self.connect("d_eff", "d")

            self.add_subsystem(
                f"g2e{lc}",
                Global2MemberLoads(n_full=n_full, memmax=memmax),
                promotes=["joint1", "joint2", "s_full", "s_all"],
            )
            self.connect(f"env{lc}.Px", f"g2e{lc}.Px_global")
            self.connect(f"env{lc}.Py", f"g2e{lc}.Py_global")
            self.connect(f"env{lc}.Pz", f"g2e{lc}.Pz_global")
            self.connect(f"env{lc}.qdyn", f"g2e{lc}.qdyn_global")

        self.add_subsystem(
            "mux", LoadMux(n_full=n_full, memmax=memmax, n_dlc=nLC), promotes=["*"]
        )  # Px, Py, Pz, qdyn"])
        for iLC in range(nLC):
            lc = "" if nLC == 1 else str(iLC + 1)

            self.connect(f"g2e{lc}.Px", f"lc{lc}:Px")
            self.connect(f"g2e{lc}.Py", f"lc{lc}:Py")
            self.connect(f"g2e{lc}.Pz", f"lc{lc}:Pz")
            self.connect(f"g2e{lc}.qdyn", f"lc{lc}:qdyn")
