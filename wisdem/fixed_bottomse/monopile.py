import wisdem.commonse.cnumpy as np
import openmdao.api as om

import wisdem.commonse.utilities as util
import wisdem.commonse.cylinder_member as mem
from wisdem.commonse import NFREQ, gravity
from wisdem.commonse.environment import MonopileSoil
from wisdem.commonse.component import STEP, ExplicitComponent
from wisdem.commonse.frame import FrameComponent, Links, ModeShapes, frame_model, linear_loads, mass_about_node

# Columns of the forces at the upper end of the elements in gradframe, and their signs, for the outputs of the frames
FORCES = {"Fz": (6, 1.0), "Vx": (8, -1.0), "Vy": (7, 1.0), "Mxx": (11, -1.0), "Myy": (10, 1.0), "Mzz": (9, 1.0)}
# Inputs for the columns of the sections of gradframe.  Vertical elements have the global y-axis as their local y-axis: Iyy is
# for bending about it, and Asy for shear along it
SECTION_INPUTS = ("A", "Asy", "Asx", "J0", "Iyy", "Ixx", "E", "G", "rho")


def lateral_partials(disp, J):
    """Derivatives of the distance that nodes move sideways, from those of the displacements, J (6 * nodes, size)."""
    u = disp[:, :2]
    distance = np.sqrt(np.sum(u**2, axis=1))
    unit = u / np.where(distance > 0.0, distance, 1.0)[:, np.newaxis]  # supports do not move
    return np.einsum("ij,ijk->ik", unit, J.reshape(len(u), 6, -1)[:, :2])


class PreDiscretization(ExplicitComponent):
    """
    Process some of the tower YAML inputs.

    Parameters
    ----------
    tower_foundation_height : float, [m]
        Starting z-coordinate value of the tower with 0 at the water line
    monopile_foundation_height : float, [m]
        Starting z-coordinate value of the monopile with 0 at the water line
    monopile_height : float, [m]
        Scalar of the monopile height computed along the z axis.

    Returns
    -------
    transition_piece_height : float, [m]
        Point mass height of transition piece above water line
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member
    suctionpile_depth : float, [m]
        Depth of monopile below sea floor
    bending_height : float, [m]
        Length of monopile above mudline subject to bending

    """

    def setup(self):
        self.add_input("monopile_height", val=0.0, units="m")
        self.add_input("tower_foundation_height", val=0.0, units="m")
        self.add_input("monopile_foundation_height", val=0.0, units="m")
        self.add_input("tower_base_diameter", val=0.0, units="m")
        self.add_input("monopile_top_diameter", val=0.0, units="m")
        self.add_input("water_depth", val=0.0, units="m")

        self.add_output("transition_piece_height", 0.0, units="m")
        self.add_output("z_start", 0.0, units="m")
        self.add_output("suctionpile_depth", 0.0, units="m")
        self.add_output("bending_height", 0.0, units="m")
        self.add_output("s_const1", 0.0)
        self.add_output("joint1", val=np.zeros(3), units="m")
        self.add_output("joint2", val=np.zeros(3), units="m")
        self.add_output("constr_diam_consistency", val=0.0)

    def compute(self, inputs, outputs):
        # Unpack values
        h_mon = inputs["monopile_height"]
        fh_tow = inputs["tower_foundation_height"]
        fh_mon = inputs["monopile_foundation_height"]
        water_depth = inputs["water_depth"]

        outputs["transition_piece_height"] = fh_tow

        if np.abs(fh_tow - fh_mon - h_mon) > 1.0:
            print(
                "WARNING: Monopile length is not consistent with transition piece height and monopile base height\n",
                "         Determining new base height value . . .",
            )
        outputs["z_start"] = fh_tow - h_mon

        pile = h_mon - fh_tow - water_depth
        outputs["suctionpile_depth"] = pile
        outputs["bending_height"] = h_mon - pile
        outputs["s_const1"] = pile / h_mon  # Ensure that we have only one segment for pile, a current limitation
        outputs["joint1"] = np.r_[0.0, 0.0, fh_tow - h_mon]
        outputs["joint2"] = np.r_[0.0, 0.0, fh_tow]
        outputs["constr_diam_consistency"] = inputs["tower_base_diameter"] / inputs["monopile_top_diameter"]

    def setup_partials(self):
        self.declare_partials("transition_piece_height", "tower_foundation_height", val=1.0)
        self.declare_partials("z_start", "monopile_height", val=-1.0)
        self.declare_partials("suctionpile_depth", "monopile_height", val=1.0)
        self.declare_partials("z_start", "tower_foundation_height", val=1.0)
        self.declare_partials("suctionpile_depth", ["tower_foundation_height", "water_depth"], val=-1.0)
        self.declare_partials("bending_height", ["tower_foundation_height", "water_depth"], val=1.0)
        self.declare_partials("joint1", "tower_foundation_height", rows=[2], cols=[0], val=1.0)
        self.declare_partials("joint1", "monopile_height", rows=[2], cols=[0], val=-1.0)
        self.declare_partials("joint2", "tower_foundation_height", rows=[2], cols=[0], val=1.0)
        self.declare_partials("s_const1", ["monopile_height", "tower_foundation_height", "water_depth"])
        self.declare_partials("constr_diam_consistency", ["tower_base_diameter", "monopile_top_diameter"])

    def compute_partials(self, inputs, partials):
        h = inputs["monopile_height"]
        above = inputs["tower_foundation_height"] + inputs["water_depth"]
        partials["s_const1", "monopile_height"] = above / h**2
        partials["s_const1", "tower_foundation_height"] = partials["s_const1", "water_depth"] = -1.0 / h
        d = inputs["monopile_top_diameter"]
        partials["constr_diam_consistency", "tower_base_diameter"] = 1.0 / d
        partials["constr_diam_consistency", "monopile_top_diameter"] = -inputs["tower_base_diameter"] / d**2


class MonopileMass(ExplicitComponent):
    """
    Compute the tower and monopile masses, raw cost, and CG properties.

    Parameters
    ----------
    shell_mass : numpy array[nFull-1], [kg]
        Total cylinder mass
    shell_cost : float, [USD]
        Total cylinder cost
    shell_z_cg : float, [m]
        z position of center of mass of cylinder
    shell_I_base : numpy array[6], [kg*m**2]
        Mass moment of inertia of cylinder about base [xx yy zz xy xz yz]
    transition_piece_height : float, [m]
        Point mass height of transition piece above water line
    transition_piece_mass : float, [kg]
        Point mass of transition piece
    transition_piece_cost : float, [USD]
        Cost of transition piece
    gravity_foundation_mass : float, [kg]
        Extra mass of gravity foundation
    z_full : numpy array[nFull], [m]
        Parameterized locations along tower, linear lofting between
    outer_diameter_full : numpy array[nFull], [m]
        diameter along tower

    Returns
    -------
    structural_cost : float, [USD]
        Total structural cost (tower+monopile)
    structural_mass : float, [kg]
        Total structural mass (tower+monopile)
    monopile_mass : float, [kg]
        Mass of monopile from bottom of suction pile through transition piece
    monopile_cost : float, [USD]
        Total monopile cost

    """

    def initialize(self):
        self.options.declare("npts")

    def setup(self):
        npts = self.options["npts"]

        self.add_input("cylinder_mass", val=0.0, units="kg")
        self.add_input("cylinder_cost", val=0.0, units="USD")
        self.add_input("cylinder_z_cg", val=0.0, units="m")
        self.add_input("cylinder_I_base", np.zeros(6), units="kg*m**2")
        self.add_input("transition_piece_mass", 0.0, units="kg")
        self.add_input("transition_piece_cost", 0.0, units="USD")
        self.add_input("gravity_foundation_mass", 0.0, units="kg")
        self.add_input("z_full", val=np.zeros(npts), units="m")
        self.add_input("outer_diameter_full", val=np.zeros(npts), units="m")
        self.add_input("tower_mass", val=0.0, units="kg")
        self.add_input("tower_cost", val=0.0, units="USD")

        self.add_output("monopile_mass", val=0.0, units="kg")
        self.add_output("monopile_cost", val=0.0, units="USD")
        self.add_output("monopile_z_cg", val=0.0, units="m")
        self.add_output("monopile_I_base", np.zeros(6), units="kg*m**2")
        self.add_output("transition_piece_I", np.zeros(6), units="kg*m**2")
        self.add_output("gravity_foundation_I", np.zeros(6), units="kg*m**2")
        self.add_output("structural_mass", val=0.0, units="kg")
        self.add_output("structural_cost", val=0.0, units="USD")

    def compute(self, inputs, outputs):
        # Unpack inputs
        z = inputs["z_full"]
        d = inputs["outer_diameter_full"]
        m_trans = inputs["transition_piece_mass"]
        c_trans = inputs["transition_piece_cost"]
        m_grav = inputs["gravity_foundation_mass"]
        m_cyl = inputs["cylinder_mass"]
        c_cyl = inputs["cylinder_cost"]

        outputs["monopile_mass"] = m_mono = m_cyl + m_trans + m_grav
        outputs["monopile_cost"] = c_cyl + c_trans
        outputs["structural_mass"] = outputs["monopile_mass"] + inputs["tower_mass"]
        outputs["structural_cost"] = outputs["monopile_cost"] + inputs["tower_cost"]

        outputs["monopile_z_cg"] = (m_cyl * inputs["cylinder_z_cg"] + m_trans * z[-1] + m_grav * z[0]) / m_mono

        # Mass properties for transition piece and gravity foundation
        r_trans = 0.5 * d[-1]
        r_grav = 0.5 * d[0]
        I_trans = m_trans * r_trans**2.0 * np.r_[0.5, 0.5, 1.0, np.zeros(3)]  # shell
        I_grav = m_grav * r_grav**2.0 * np.r_[0.25, 0.25, 0.5, np.zeros(3)]  # disk
        outputs["transition_piece_I"] = I_trans
        outputs["gravity_foundation_I"] = I_grav

        I_mono = util.assembleI(inputs["cylinder_I_base"] + I_grav)
        R = np.array([0.0, 0.0, z[-1] - z[0]])
        I_mono += util.assembleI(I_trans) + m_trans * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        outputs["monopile_I_base"] = util.unassembleI(I_mono)

    def setup_partials(self):
        last = self.options["npts"] - 1
        masses = ["cylinder_mass", "transition_piece_mass", "gravity_foundation_mass"]
        self.declare_partials(["monopile_mass", "structural_mass"], masses, val=1.0)
        self.declare_partials("structural_mass", "tower_mass", val=1.0)
        self.declare_partials(["monopile_cost", "structural_cost"], ["cylinder_cost", "transition_piece_cost"], val=1.0)
        self.declare_partials("structural_cost", "tower_cost", val=1.0)
        self.declare_partials("monopile_z_cg", masses + ["cylinder_z_cg"])
        self.declare_partials("monopile_z_cg", "z_full", rows=[0, 0], cols=[0, last])
        self.declare_partials("transition_piece_I", "transition_piece_mass", rows=np.arange(3), cols=np.zeros(3, dtype=int))
        self.declare_partials("transition_piece_I", "outer_diameter_full", rows=np.arange(3), cols=np.full(3, last))
        self.declare_partials("gravity_foundation_I", "gravity_foundation_mass", rows=np.arange(3), cols=np.zeros(3, dtype=int))
        self.declare_partials("gravity_foundation_I", "outer_diameter_full", rows=np.arange(3), cols=np.zeros(3, dtype=int))
        self.declare_partials("monopile_I_base", "cylinder_I_base", rows=np.arange(6), cols=np.arange(6), val=1.0)
        for wrt in ("transition_piece_mass", "gravity_foundation_mass"):
            self.declare_partials("monopile_I_base", wrt, rows=np.arange(3), cols=np.zeros(3, dtype=int))
        self.declare_partials("monopile_I_base", "outer_diameter_full", rows=np.tile(np.arange(3), 2), cols=np.repeat([0, last], 3))
        self.declare_partials("monopile_I_base", "z_full", rows=[0, 1, 0, 1], cols=[0, 0, last, last])

    def compute_partials(self, inputs, partials):
        z, d = inputs["z_full"], inputs["outer_diameter_full"]
        m = {"cylinder": inputs["cylinder_mass"][0], "transition_piece": inputs["transition_piece_mass"][0],
             "gravity_foundation": inputs["gravity_foundation_mass"][0]}  # fmt: skip
        height = {"cylinder": inputs["cylinder_z_cg"][0], "transition_piece": z[-1], "gravity_foundation": z[0]}
        m_mono = sum(m.values())
        cg = sum(m[k] * height[k] for k in m) / m_mono
        for k in m:
            partials["monopile_z_cg", k + "_mass"] = (height[k] - cg) / m_mono
        partials["monopile_z_cg", "cylinder_z_cg"] = m["cylinder"] / m_mono
        partials["monopile_z_cg", "z_full"] = np.array([m["gravity_foundation"], m["transition_piece"]]) / m_mono

        shell, disk = np.array([0.125, 0.125, 0.25]), np.array([0.0625, 0.0625, 0.125])  # inertia over m d**2
        h = z[-1] - z[0]
        dI_shell, dI_disk = 2 * m["transition_piece"] * d[-1] * shell, 2 * m["gravity_foundation"] * d[0] * disk
        partials["transition_piece_I", "transition_piece_mass"] = d[-1] ** 2 * shell
        partials["transition_piece_I", "outer_diameter_full"] = dI_shell
        partials["gravity_foundation_I", "gravity_foundation_mass"] = d[0] ** 2 * disk
        partials["gravity_foundation_I", "outer_diameter_full"] = dI_disk
        partials["monopile_I_base", "transition_piece_mass"] = d[-1] ** 2 * shell + h**2 * np.array([1.0, 1.0, 0.0])
        partials["monopile_I_base", "gravity_foundation_mass"] = d[0] ** 2 * disk
        partials["monopile_I_base", "outer_diameter_full"] = np.r_[dI_disk, dI_shell]
        partials["monopile_I_base", "z_full"] = 2 * m["transition_piece"] * h * np.array([-1.0, -1.0, 1.0, 1.0])


class MonopileFrame(FrameComponent):
    """
    Static and modal analysis of the monopile, with the tower on top if there is one, with gradframe

    Parameters
    ----------
    z_full : numpy array[npts], [m]
        location along cylinder. start at bottom and go to top
    outer_diameter_full : numpy array[npts], [m]
        effective cylinder diameter for section
    t_full : numpy array[npts-1], [m]
        effective shell thickness for section
    E_full : numpy array[npts-1], [N/m**2]
        modulus of elasticity
    G_full : numpy array[npts-1], [N/m**2]
        shear modulus
    rho_full : numpy array[npts-1], [kg/m**3]
        material density
    turbine_F : numpy array[3], [N]
        Total turbine force at tower base / transition piece
    turbine_M : numpy array[3], [N*m]
        Total turbine moment at tower base / transition piece
    Px : numpy array[n_full], [N/m]
        x-force per unit length in member c.s. (x-direction along element length)
    Py : numpy array[n_full], [N/m]
        y-force per unit length in member c.s. (x-direction along element length)
    Pz : numpy array[n_full], [N/m]
        z-force per unit length in member c.s. (x-direction along element length)

    Returns
    -------
    f1 : float, [Hz]
        First natural frequency
    f2 : float, [Hz]
        Second natural frequency
    structural_frequencies : numpy array[NFREQ], [Hz]
        First and second natural frequency
    fore_aft_freqs : numpy array[NFREQ2]
        Frequencies associated with mode shapes in the tower fore-aft direction
    side_side_freqs : numpy array[NFREQ2]
        Frequencies associated with mode shapes in the tower side-side direction
    torsion_freqs : numpy array[NFREQ2]
        Frequencies associated with mode shapes in the tower torsion direction
    fore_aft_modes : numpy array[NFREQ2, 5]
        6-degree polynomial coefficients of mode shapes in the tower fore-aft direction
        (without constant term)
    side_side_modes : numpy array[NFREQ2, 5]
        6-degree polynomial coefficients of mode shapes in the tower side-side direction
        (without constant term)
    torsion_modes : numpy array[NFREQ2, 5]
        6-degree polynomial coefficients of mode shapes in the tower torsion direction
        (without constant term)
    monopile_deflection : numpy array[n_full], [m]
        Deflection of tower nodes in yaw-aligned +x direction
    top_deflection : float, [m]
        Deflection of tower top in yaw-aligned +x direction
    monopile_Fz : numpy array[n_full-1], [N]
        Axial foce in vertical z-direction in cylinder structure.
    monopile_Vx : numpy array[n_full-1], [N]
        Shear force in x-direction in cylinder structure.
    monopile_Vy : numpy array[n_full-1], [N]
        Shear force in y-direction in cylinder structure.
    monopile_Mxx : numpy array[n_full-1], [N*m]
        Moment about x-axis in cylinder structure.
    monopile_Myy : numpy array[n_full-1], [N*m]
        Moment about y-axis in cylinder structure.
    monopile_Mzz : numpy array[n_full-1], [N*m]
        Moment about z-axis in cylinder structure.
    base_F : numpy array[3], [N]
        Total force on cylinder
    base_M : numpy array[3], [N*m]
        Total moment on cylinder measured at base
    """

    def initialize(self):
        self.options.declare("n_refine", default=3)
        self.options.declare("n_full")
        self.options.declare("n_full_tow")
        self.options.declare("nLC")
        self.options.declare("frame3dd_opt")
        self.options.declare("soil_springs", default=False)
        self.options.declare("gravity_foundation", default=False)

    def setup(self):
        n_full = self.options["n_full"]
        n_full_tow = self.options["n_full_tow"]
        ntow_sec = max(n_full_tow - 1, 0)
        nLC = self.options["nLC"]
        self.frame = None

        # Monopile handling
        if self.options["soil_springs"]:
            self.add_input("k_soil_lateral", np.zeros((self.options["n_refine"], 2)), units="N/m**2")
            self.add_input("k_soil_z", 0.0, units="N/m")
            self.add_input("k_soil_phi", 0.0, units="N*m/rad")

        # cross-sectional data along monopile
        self.add_input("nodes_xyz", np.zeros((n_full, 3)), units="m")
        self.add_input("section_A", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Asx", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Asy", np.zeros(n_full - 1), units="m**2")
        self.add_input("section_Ixx", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_Iyy", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_J0", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("section_rho", np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("section_E", np.zeros(n_full - 1), units="Pa")
        self.add_input("section_G", np.zeros(n_full - 1), units="Pa")
        self.add_output("section_L", np.zeros(n_full - 1 + ntow_sec), units="m")
        self.add_input("outer_diameter_full", np.zeros(n_full), units="m")
        self.add_input("t_full", np.zeros(n_full - 1), units="m")
        self.add_input("sigma_y_full", np.zeros(n_full -1), units="Pa")
        self.add_input("qdyn", np.zeros((n_full,nLC)), units="Pa")
        self.add_input("bending_height", 0.0, units="m")

        # cross-sectional data along tower
        self.add_input("tower_xyz", np.zeros((n_full_tow, 3)), units="m")
        self.add_input("tower_A", np.zeros(ntow_sec), units="m**2")
        self.add_input("tower_Asx", np.zeros(ntow_sec), units="m**2")
        self.add_input("tower_Asy", np.zeros(ntow_sec), units="m**2")
        self.add_input("tower_Ixx", np.zeros(ntow_sec), units="kg*m**2")
        self.add_input("tower_Iyy", np.zeros(ntow_sec), units="kg*m**2")
        self.add_input("tower_J0", np.zeros(ntow_sec), units="kg*m**2")
        self.add_input("tower_rho", np.zeros(ntow_sec), units="kg/m**3")
        self.add_input("tower_E", np.zeros(ntow_sec), units="Pa")
        self.add_input("tower_G", np.zeros(ntow_sec), units="Pa")
        self.add_input("tower_outer_diameter_full", np.zeros(n_full_tow), units="m")
        self.add_input("tower_t_full", np.zeros(ntow_sec), units="m")
        self.add_input("tower_sigma_y_full", np.zeros(ntow_sec), units="Pa")
        self.add_input("tower_qdyn", np.zeros((n_full_tow,nLC)), units="Pa")
        self.add_input("tower_bending_height", 0.0, units="m")

        # point loads
        self.add_input("rna_F", np.zeros((3, nLC)), units="N")
        self.add_input("rna_M", np.zeros((3, nLC)), units="N*m")
        self.add_input("turbine_F", np.zeros((3, nLC)), units="N")
        self.add_input("turbine_M", np.zeros((3, nLC)), units="N*m")
        self.add_input("transition_piece_mass", 0.0, units="kg")
        self.add_input("transition_piece_I", np.zeros(6), units="kg*m**2")
        self.add_input("gravity_foundation_mass", 0.0, units="kg")
        self.add_input("gravity_foundation_I", np.zeros(6), units="kg*m**2")
        self.add_input("transition_piece_height", 0.0, units="m")
        self.add_input("suctionpile_depth", 0.0, units="m")
        self.add_input("water_depth", val=0.0, units="m")

        # For modal analysis only (loads captured in turbine_F & turbine_M)
        self.add_input("turbine_mass", val=0.0, units="kg")
        self.add_input("turbine_cg", val=np.zeros(3), units="m")
        self.add_input("turbine_I", np.zeros(6), units="kg*m**2")
        self.add_input("rna_mass", val=0.0, units="kg")
        self.add_input("rna_I", np.zeros(6), units="kg*m**2")
        self.add_input("rna_cg", np.zeros(3), units="m")

        # combined wind-water distributed loads
        self.add_input("Px", val=np.zeros((n_full, nLC)), units="N/m")
        self.add_input("Py", val=np.zeros((n_full, nLC)), units="N/m")
        self.add_input("Pz", val=np.zeros((n_full, nLC)), units="N/m")
        self.add_input("tower_Px", val=np.zeros((n_full_tow, nLC)), units="N/m")
        self.add_input("tower_Py", val=np.zeros((n_full_tow, nLC)), units="N/m")
        self.add_input("tower_Pz", val=np.zeros((n_full_tow, nLC)), units="N/m")

        # Frequencies
        NFREQ2 = int(NFREQ / 2)
        self.add_output("f1", val=0.0, units="Hz")
        self.add_output("f2", val=0.0, units="Hz")
        self.add_output("structural_frequencies", np.zeros(NFREQ), units="Hz")
        self.add_output("fore_aft_freqs", np.zeros(NFREQ2), units="Hz")
        self.add_output("side_side_freqs", np.zeros(NFREQ2), units="Hz")
        self.add_output("torsion_freqs", np.zeros(NFREQ2), units="Hz")

        self.add_output("fore_aft_modes", np.zeros((NFREQ2, 5)))
        self.add_output("side_side_modes", np.zeros((NFREQ2, 5)))
        self.add_output("torsion_modes", np.zeros((NFREQ2, 5)))
        self.add_output("tower_fore_aft_modes", np.zeros((NFREQ2, 5)))
        self.add_output("tower_side_side_modes", np.zeros((NFREQ2, 5)))
        self.add_output("tower_torsion_modes", np.zeros((NFREQ2, 5)))

        self.add_output("monopile_deflection", np.zeros((n_full + ntow_sec, nLC)), units="m")
        self.add_output("top_deflection", np.zeros(nLC), units="m")
        self.add_output("monopile_Fz", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("monopile_Vx", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("monopile_Vy", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("monopile_Mxx", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("monopile_Myy", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("monopile_Mzz", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("mudline_F", val=np.zeros((3, nLC)), units="N")
        self.add_output("mudline_M", val=np.zeros((3, nLC)), units="N*m")


        # Tower and monopile combined
        self.add_output("monopile_tower_z_full", val=np.zeros(n_full + n_full_tow - 1), units="m")
        self.add_output("monopile_tower_outer_diameter_full", val=np.zeros(n_full + n_full_tow - 1), units="m")
        self.add_output("monopile_tower_t_full", val=np.zeros(n_full + ntow_sec - 1), units="m")
        self.add_output("monopile_tower_rho_sec", val=np.zeros(n_full + ntow_sec -1), units="kg/m**3")
        self.add_output("monopile_tower_E_sec", val=np.zeros(n_full + ntow_sec -1), units="Pa")
        self.add_output("monopile_tower_G_sec", val=np.zeros(n_full + ntow_sec -1), units="Pa")
        self.add_output("monopile_tower_A_sec", val=np.zeros(n_full + ntow_sec -1), units="m*m")
        self.add_output("monopile_tower_Asx_sec", val=np.zeros(n_full + ntow_sec -1), units="m*m")
        self.add_output("monopile_tower_Asy_sec", val=np.zeros(n_full + ntow_sec -1), units="m*m")
        self.add_output("monopile_tower_J0_sec", val=np.zeros(n_full + ntow_sec -1), units="kg*m*m")
        self.add_output("monopile_tower_Ixx_sec", val=np.zeros(n_full + ntow_sec -1), units="kg*m*m")
        self.add_output("monopile_tower_Iyy_sec", val=np.zeros(n_full + ntow_sec -1), units="kg*m*m")
        self.add_output("monopile_tower_sigma_y_full", val=np.zeros(n_full + ntow_sec -1), units="Pa")
        self.add_output("monopile_tower_bending_height", val=0.0, units="m")
        self.add_output("monopile_tower_qdyn", val=np.zeros((n_full + n_full_tow - 1, nLC)), units="Pa")
        self.add_output("monopile_tower_Fz", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N")
        self.add_output("monopile_tower_Vx", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N")
        self.add_output("monopile_tower_Vy", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N")
        self.add_output("monopile_tower_Mxx", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N*m")
        self.add_output("monopile_tower_Myy", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N*m")
        self.add_output("monopile_tower_Mzz", val=np.zeros((n_full + ntow_sec -1, nLC)), units="N*m")

    def _members(self):
        """For the monopile and, if there is one, the tower: names of the positions, prefixes of the sections and loads, number
        of its first node in the frame, and number of nodes.  The tower stands on the last node of the monopile."""
        n_mono, n_tow = self.options["n_full"], self.options["n_full_tow"]
        members = [("nodes_xyz", "section_", "", 0, n_mono)]
        return members + [("tower_xyz", "tower_", "tower_", n_mono - 1, n_tow)] if n_tow > 0 else members

    def _joined(self):
        """Outputs that have the values of the monopile and the tower one after the other, with the names of the inputs."""
        pairs = {"t_full": ("t_full", "tower_t_full"), "sigma_y_full": ("sigma_y_full", "tower_sigma_y_full")}
        return pairs | {k + "_sec": ("section_" + k, "tower_" + k) for k in SECTION_INPUTS}

    def setup_partials(self):
        opt = self.options
        n_mono, n_tow, nLC = opt["n_full"], opt["n_full_tow"], opt["nLC"]
        members = self._members()
        top = "rna_" if n_tow > 0 else "turbine_"
        self._wrt = [m[0] for m in members]
        self._wrt += [m[1] + k for m in members for k in SECTION_INPUTS] + [m[2] + k for m in members for k in ("Px", "Py", "Pz")]
        self._wrt += [top + k for k in ("F", "M", "mass", "cg", "I")]
        self._wrt += ["transition_piece_mass", "transition_piece_I", "gravity_foundation_mass", "gravity_foundation_I"]
        if opt["soil_springs"] and not opt["gravity_foundation"]:
            self._wrt += ["k_soil_lateral", "k_soil_z", "k_soil_phi"]
        of = ["f1", "f2", "structural_frequencies", "monopile_deflection", "top_deflection", "mudline_F", "mudline_M"]
        of += [d + k for d in ("fore_aft", "side_side", "torsion") for k in ("_freqs", "_modes")]
        of += [k + name for k in ("monopile_", "monopile_tower_") for name in FORCES]
        if n_tow > 0:
            of += ["tower_" + d + "_modes" for d in ("fore_aft", "side_side", "torsion")]
        self.declare_partials(of, self._wrt)

        self.declare_partials("section_L", [m[0] for m in members])
        if n_tow > 0:
            for of, wrt in self._copied().items():
                self.declare_partials("monopile_tower_" + of, wrt)
            self.declare_partials("monopile_tower_z_full", ["nodes_xyz", "tower_xyz"])
            self.declare_partials("monopile_tower_bending_height", ["bending_height", "tower_bending_height"])

    def _copied(self):
        """Outputs that _joined has, and those at nodes, for which the shared node comes from the tower."""
        nodal = {k: (k, "tower_" + k) for k in ("outer_diameter_full", "qdyn")}
        return {**self._joined(), **nodal}

    def _positions(self, inputs):
        if self.options["n_full_tow"] > 0:
            return np.vstack((inputs["nodes_xyz"][:-1, :], inputs["tower_xyz"]))
        return inputs["nodes_xyz"]

    def _supports(self, inputs, xyz):
        """Fixed nodes, and the springs of the soil, for frame_model."""
        nref = self.options["n_refine"]
        if self.options["gravity_foundation"]:
            return dict(fixed={0: "all"})
        z = np.real(xyz[:, 2])
        depth = np.real(inputs["suctionpile_depth"][0])
        n_pile = np.count_nonzero(z <= z[0] + 1e-1 + depth)
        if n_pile != nref + 1:
            raise ValueError(
                "The pile below the sea floor needs one section with {} nodes, but there are {} nodes in {} m".format(
                    nref + 1, n_pile, depth
                )
            )
        if not self.options["soil_springs"]:
            return dict(fixed={i: "all" for i in range(nref + 1)})
        # The soil holds the pile sideways along its length, and vertically and against twist at its tip
        foundation = np.zeros((len(xyz) - 1, 2, 6))
        foundation[:nref, :, :2] = inputs["k_soil_lateral"][:, :, np.newaxis]
        K = np.zeros((6, 6))
        K[2, 2], K[5, 5] = inputs["k_soil_z"][0], inputs["k_soil_phi"][0]
        tip = np.concatenate((np.zeros(3), K.ravel(), np.zeros(36)))
        return dict(fixed={}, matrices=([0], tip[np.newaxis, :]), foundation=foundation)

    def model(self, inputs):
        """The model of gradframe: a chain of elements from the tip of the pile to the top."""
        members = self._members()
        xyz = self._positions(inputs)
        n, n_mono = len(xyz), self.options["n_full"]
        section = np.vstack([np.stack([inputs[m[1] + k] for k in SECTION_INPUTS], axis=1) for m in members])

        # The weight of the turbine or RNA is in the loads at the top.  The other masses have weight
        top = "rna_" if self.options["n_full_tow"] > 0 else "turbine_"
        mass, cg = inputs[top + "mass"][0], inputs[top + "cg"]
        masses = np.zeros((3, 10))
        masses[0, :], self._top_partials = mass_about_node(mass, cg, inputs[top + "I"])
        for i, name in ((1, "transition_piece_"), (2, "gravity_foundation_")):
            masses[i, 0], masses[i, 4:] = inputs[name + "mass"][0], inputs[name + "I"]
        weight = np.array([0.0, 0.0, gravity]) * mass

        cases = []
        for k in range(self.options["nLC"]):
            force = np.zeros((n, 6))
            force[-1, :3] = inputs[top + "F"][:, k] + weight
            force[-1, 3:] = inputs[top + "M"][:, k] + np.cross(cg, weight)
            loads = [linear_loads(np.stack([inputs[m[2] + "P" + d][:, k] for d in "xyz"], axis=1)) for m in members]
            cases.append(dict(gravity=np.array([0.0, 0.0, -gravity]), node_force=force, dist_load=(np.arange(n - 1), np.vstack(loads))))

        opt = self.options["frame3dd_opt"]
        return frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, masses=([n - 1, n_mono - 1, 0], masses), cases=cases,
            shear=opt["shear"], geometric=opt["geom"], **self._supports(inputs, xyz),
        )  # fmt: skip

    def modes(self, model):
        """Modes about the state of the last load case, with the shapes from the mudline to the top, relative to the motion at
        the mudline, and polynomials of the same modes for only the tower, relative to the motion of its base."""
        modes = model.modes(2 * NFREQ, case=self.options["nLC"] - 1)  # enough to find those of all directions
        n, n_tow = model.n_nodes, self.options["n_full_tow"]
        shapes, tower = {}, {}
        for i, name in enumerate(("fore_aft", "side_side", "torsion")):
            shapes[name] = v = ModeShapes(modes, i, NFREQ // 2, nodes=np.arange(self.options["n_refine"], n))
            if n_tow >= 5:
                tower[name] = [modes.polynomial(m, np.arange(n - n_tow, n), i) if m >= 0 else None for m in v.mode]
        return modes, shapes, tower

    def _mudline(self, static):
        """Element above the sea floor, or above the gravity foundation, its forces, moments and mean rotation at the mudline."""
        e = 0 if self.options["gravity_foundation"] else self.options["n_refine"]
        f = static.end_forces[e]
        return e, np.stack((-f[2], f[1], f[0])), np.stack((-f[5], f[4], f[3])), 0.5 * (static.disp[e, 3:] + static.disp[e + 1, 3:])

    def compute(self, inputs, outputs):
        nLC = self.options["nLC"]
        n_mono = self.options["n_full"]
        xyz = self._positions(inputs)
        outputs["section_L"] = np.sqrt(np.sum(np.diff(xyz, axis=0) ** 2, axis=1))
        if self.options["n_full_tow"] > 0:
            for name, (below, above) in self._joined().items():
                outputs["monopile_tower_" + name] = np.r_[inputs[below], inputs[above]]
            outputs["monopile_tower_z_full"] = xyz[:, 2]
            d = np.r_[inputs["outer_diameter_full"][:-1], inputs["tower_outer_diameter_full"]]
            outputs["monopile_tower_outer_diameter_full"] = d
            outputs["monopile_tower_qdyn"] = np.vstack((inputs["qdyn"][:-1, :], inputs["tower_qdyn"]))
            outputs["monopile_tower_bending_height"] = inputs["bending_height"] + inputs["tower_bending_height"]

        self.frame = model = self.model(inputs)
        for k in range(nLC):
            static = model.static(k)
            outputs["monopile_deflection"][:, k] = np.sqrt(static.disp[:, 0] ** 2 + static.disp[:, 1] ** 2)
            for name, (i, sign) in FORCES.items():
                outputs["monopile_tower_" + name][:, k] = sign * static.end_forces[:, i]
            # Element forces follow the bent pile (axes turned by the mean rotation of the two nodes); bring them to fixed axes
            _, F, M, turn = self._mudline(static)
            outputs["mudline_F"][:, k] = -util.rotate_by_vector(F, turn)
            outputs["mudline_M"][:, k] = -util.rotate_by_vector(M, turn)
        for name in FORCES:
            outputs["monopile_" + name] = outputs["monopile_tower_" + name][: n_mono - 1, :]
        outputs["top_deflection"] = outputs["monopile_deflection"][-1, :]

        modes, shapes, tower = self.modes(model)
        freq = np.zeros(NFREQ)
        freq[: len(modes.freq)] = modes.freq[:NFREQ]
        outputs["structural_frequencies"] = freq
        outputs["f1"], outputs["f2"] = freq[0], freq[1]
        for name, v in shapes.items():
            outputs[name + "_freqs"], outputs[name + "_modes"] = v.freq, v.coeffs
            outputs["tower_" + name + "_modes"] = 0.0
            for i, fit in enumerate(tower.get(name, [])):
                if fit is not None:
                    outputs["tower_" + name + "_modes"][i, :] = fit.coeffs

    def links(self, model, inputs):
        """How the arrays of the model depend on the inputs."""
        nLC = self.options["nLC"]
        members = self._members()
        links = Links(model)
        for xyz, section, _, first, n in members:
            nodes = np.arange(n if first + n == model.n_nodes else n - 1)  # the tower has the position of the shared node
            links.add("xyz", (first + nodes,), xyz, np.arange(3 * n).reshape(n, 3)[nodes])
            elem = np.arange(n - 1)
            for column, name in enumerate(SECTION_INPUTS):
                links.add("section", (first + elem, column), section + name, elem)

        top = "rna_" if self.options["n_full_tow"] > 0 else "turbine_"
        for name, first, size in (("mass", 0, 1), ("cg", 1, 3), ("I", 4, 6)):
            J = self._top_partials[:, first : first + size]
            links.add("point_mass", (0, np.arange(10)[:, np.newaxis]), top + name, np.arange(size), J)
        for i, name in ((1, "transition_piece_"), (2, "gravity_foundation_")):
            links.add("point_mass", (i, 0), name + "mass", 0)
            links.add("point_mass", (i, np.arange(4, 10)), name + "I", np.arange(6))

        if "k_soil_z" in self._wrt:
            nref = self.options["n_refine"]
            springs = np.arange(2 * nref).reshape(nref, 2, 1)
            links.add("foundation", (slice(nref), slice(None), slice(2)), "k_soil_lateral", springs)
            for i, name in ((2, "k_soil_z"), (5, "k_soil_phi")):
                links.add("node_matrix", (0, 3 + 7 * i), name, 0)

        weight, (x, y, _) = inputs[top + "mass"][0] * gravity, inputs[top + "cg"]
        for k in range(nLC):
            force, load = "case{}.node_force".format(k), "case{}.dist_load".format(k)
            links.add(force, (-1, np.arange(3)), top + "F", np.arange(3) * nLC + k)
            links.add(force, (-1, np.arange(3, 6)), top + "M", np.arange(3) * nLC + k)
            links.add(force, (-1, np.arange(2, 5)), top + "mass", 0, gravity * np.array([1.0, y, -x]))
            links.add(force, (-1, np.array([3, 4])), top + "cg", np.array([1, 0]), np.array([weight, -weight]))
            for _, _, prefix, first, n in members:
                elem = np.arange(n - 1)
                for i, name in enumerate(("Px", "Py", "Pz")):
                    links.add(load, (first + elem, 2 + i), prefix + name, elem * nLC + k)
                    links.add(load, (first + elem, 5 + i), prefix + name, (elem + 1) * nLC + k)
        return links

    def linearize(self, inputs):
        nLC = self.options["nLC"]
        model = self.model(inputs)
        states = [model.static(k) for k in range(nLC)]
        _, shapes, tower = self.modes(model)
        # Derivatives of the shapes are the most expensive part, so ask for no more modes than are used
        modes = model.modes(max(NFREQ, 1 + max(np.max(v.mode) for v in shapes.values())), case=nLC - 1)
        links = self.links(model, inputs)
        of = ["case{}.{}".format(k, v) for k in range(nLC) for v in ("disp", "end_forces")]
        links.linearize(of + ["freq", "shapes"], {k: inputs[k].size for k in inputs})

        # Rotation matrix of the mudline loads, and their derivatives with respect to the rotation, for each load case
        turned = []
        for static in states:
            e, F, M, turn = self._mudline(static)
            R = np.stack([util.rotate_by_vector(v, turn) for v in np.eye(3)], axis=1)
            by_turn = [
                np.stack([np.imag(util.rotate_by_vector(v, turn + 1j * STEP * t)) / STEP for t in np.eye(3)], axis=1) for v in (F, M)
            ]
            turned.append((e, R, by_turn))
        return links, states, modes, shapes, tower, turned

    def _copies(self, inputs, direction, size):
        """Derivatives of the outputs with the geometry of the monopile and the tower, which have values of the inputs."""
        n_mono, n_tow, nLC = self.options["n_full"], self.options["n_full_tow"], self.options["nLC"]
        change = lambda name: direction[name] if name in direction else np.zeros((inputs[name].size, size))
        out = {}
        dxyz = change("nodes_xyz").reshape(n_mono, 3, size)
        if n_tow > 0:
            for of, (below, above) in self._copied().items():
                if below in direction or above in direction:
                    last = {"outer_diameter_full": n_mono - 1, "qdyn": (n_mono - 1) * nLC}.get(of)
                    out["monopile_tower_" + of] = np.concatenate((change(below)[:last], change(above)))
            dxyz = np.concatenate((dxyz[:-1], change("tower_xyz").reshape(n_tow, 3, size)))
            out["monopile_tower_z_full"] = dxyz[:, 2]
            out["monopile_tower_bending_height"] = change("bending_height") + change("tower_bending_height")
        d = np.diff(self._positions(inputs), axis=0)
        d = d / np.sqrt(np.sum(d**2, axis=1))[:, np.newaxis]
        out["section_L"] = np.einsum("ij,ijk->ik", d, np.diff(dxyz, axis=0))
        return out

    def frame_product(self, state, inputs, direction):
        links, states, modes, shapes, tower, turned = state
        nLC, n_mono = self.options["nLC"], self.options["n_full"]
        size = next(iter(direction.values())).shape[1]
        out = self._copies(inputs, direction, size)
        if not any(k in direction for k in self._wrt):
            return out

        J = links.product(direction)
        n = len(states[0].disp)
        out.update({k: np.zeros((3 * nLC, size)) for k in ("mudline_F", "mudline_M")})
        for name in FORCES:
            out["monopile_tower_" + name] = np.zeros(((n - 1) * nLC, size))
        deflection = np.zeros((n, nLC, size))
        for k, static in enumerate(states):
            du, df = J["case{}.disp".format(k)], J["case{}.end_forces".format(k)]
            deflection[:, k, :] = lateral_partials(static.disp, du)
            for name, (i, sign) in FORCES.items():
                out["monopile_tower_" + name][k::nLC] = sign * df[i::12]

            e, R, (F_turn, M_turn) = turned[k]
            df = df[12 * e : 12 * e + 6]
            dturn = 0.5 * (du[6 * e + 3 : 6 * e + 6] + du[6 * e + 9 : 6 * e + 12])
            out["mudline_F"][k::nLC] = -(R @ np.stack((-df[2], df[1], df[0])) + F_turn @ dturn)
            out["mudline_M"][k::nLC] = -(R @ np.stack((-df[5], df[4], df[3])) + M_turn @ dturn)
        for name in FORCES:
            out["monopile_" + name] = out["monopile_tower_" + name][: (n_mono - 1) * nLC]
        out["monopile_deflection"] = deflection.reshape(-1, size)
        out["top_deflection"] = deflection[-1]

        freq = np.zeros((NFREQ, size))
        freq[: len(modes.freq)] = J["freq"][:NFREQ]
        out["structural_frequencies"] = freq
        out["f1"], out["f2"] = freq[:1], freq[1:2]
        for name, v in shapes.items():
            out[name + "_freqs"], out[name + "_modes"] = v.jacobian(links, J["freq"])
            if name in tower:
                out["tower_" + name + "_modes"] = np.vstack([np.zeros((5, size)) if fit is None else links.polynomial(fit) for fit in tower[name]])
        return out


class MonopileSEProp(om.Group):
    """
    This is the main MonopileSE group that performs analysis of the monopile.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        n_mat = self.options["modeling_options"]["materials"]["n_mat"]
        nref = mod_opt["n_refine"]
        
        if "n_height" in mod_opt:
            n_height = mod_opt["n_height"]
        else:
            n_height_mono = mod_opt["n_height_monopile"]
            n_height = mod_opt["n_height"] = n_height_mono
        n_full = mem.get_nfull(n_height, nref=nref)

        self.add_subsystem("predis", PreDiscretization(), promotes=["*"])

        promlist = [
            "E_mat",
            "G_mat",
            "sigma_y_mat",
            "sigma_ult_mat",
            "wohler_exp_mat",
            "wohler_A_mat",
            "rho_mat",
            "unit_cost_mat",
            "material_names",
            "painting_cost_rate",
            "labor_cost_rate",
            "z_global",
            "z_param",
            "z_full",
            "s_full",
            "outer_diameter_full",
            "t_full",
            "rho_full",
            "E_full",
            "G_full",
            "sigma_y_full",
            "outfitting_full",
            "s_const1",
            "s_const2",
            "joint1",
            "joint2",
            "outfitting_factor_in",
            "E_user",
            "constr_taper",
            "constr_d_to_t",
            "slope",
            "nodes_xyz",
            "section_A",
            "section_Asx",
            "section_Asy",
            "section_Ixx",
            "section_Iyy",
            "section_J0",
            "section_rho",
            "section_E",
            "section_G",
            "rho_water",
            ("s_in", "monopile_s"),
            ("layer_materials", "monopile_layer_materials"),
            ("layer_thickness", "monopile_layer_thickness"),
            ("section_height", "monopile_section_height"),
            ("outer_diameter_in", "monopile_outer_diameter_in"),
            ("outer_diameter", "monopile_outer_diameter"),
            ("wall_thickness", "monopile_wall_thickness"),
            ("shell_mass_user", "monopile_mass_user"),
        ]
        if n_height > 2:
            promlist += ["thickness_slope"]

        temp_opt = mod_opt.copy()
        temp_opt["n_height"] = [n_height]
        temp_opt["n_layers"] = [mod_opt["n_layers"]]
        temp_opt["n_ballasts"] = [0]
        self.add_subsystem(
            "member",
            mem.MemberStandard(column_options=temp_opt, idx=0, n_mat=n_mat, n_refine=nref, member_shape = "circular"),
            promotes=promlist,
        )

        self.add_subsystem(
            "mono",
            MonopileMass(npts=n_full),
            promotes=[
                "transition_piece_mass",
                "transition_piece_cost",
                "gravity_foundation_mass",
                "z_full",
                "outer_diameter_full",
                "tower_mass",
                "tower_cost",
                "monopile_mass",
                "monopile_cost",
                "monopile_z_cg",
                "monopile_I_base",
                "transition_piece_I",
                "gravity_foundation_I",
                "structural_mass",
                "structural_cost",
            ],
        )

        self.connect("member.shell_mass", "mono.cylinder_mass")
        self.connect("member.shell_cost", "mono.cylinder_cost")
        self.connect("member.shell_z_cg", "mono.cylinder_z_cg")
        self.connect("member.shell_I_base", "mono.cylinder_I_base")

        if mod_opt["soil_springs"]:
            self.add_subsystem(
                "soil",
                MonopileSoil(
                    n_elem=nref, profile=mod_opt.get("soil_profile", "uniform"), factor=mod_opt.get("soil_reaction_factor", 2.0)
                ),
                promotes=[("G", "G_soil"), ("nu", "nu_soil"), ("depth", "suctionpile_depth")],
            )
            self.connect("outer_diameter_full", "soil.d0", src_indices=[0])



class MonopileSEPerf(om.Group):
    """
    This is the main MonopileSE group that performs analysis of the monopile.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        nLC = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        wind = mod_opt["wind"]  # not yet supported
        frame3dd_opt = mod_opt["frame3dd"]
        if "n_height" in mod_opt:
            n_height = mod_opt["n_height"]
        else:
            n_height_mono = mod_opt["n_height_monopile"]
            n_height = mod_opt["n_height"] = n_height_mono
        nref = mod_opt["n_refine"]
        n_full = mem.get_nfull(n_height, nref=nref)

        self.add_subsystem("loads", mem.MemberLoads(n_full=n_full, n_lc=nLC, wind=wind, hydro=True), promotes=["*"])

        n_full_tow = 0
        if self.options["modeling_options"]["flags"]["tower"]:
            tow_opt = self.options["modeling_options"]["WISDEM"]["TowerSE"]
            n_height = tow_opt["n_height"]
            n_full_tow = mem.get_nfull(n_height, nref=tow_opt["n_refine"])

        self.add_subsystem(
            "monopile",
            MonopileFrame(
                n_refine=nref,
                n_full=n_full,
                n_full_tow=n_full_tow,
                frame3dd_opt=frame3dd_opt,
                soil_springs=mod_opt["soil_springs"],
                gravity_foundation=mod_opt["gravity_foundation"],
                nLC=nLC,
            ),
            promotes=[
                "nodes_xyz",
                "tower_xyz",
                "section_A",
                "section_Asx",
                "section_Asy",
                "section_Ixx",
                "section_Iyy",
                "section_J0",
                "section_rho",
                "section_E",
                "section_G",
                "outer_diameter_full",
                "t_full",
                "sigma_y_full",
                "tower_outer_diameter_full",
                "tower_t_full",
                "tower_sigma_y_full",
                "bending_height",
                "tower_bending_height",
                "qdyn",
                "tower_qdyn",
                "tower_A",
                "tower_Asx",
                "tower_Asy",
                "tower_Ixx",
                "tower_Iyy",
                "tower_J0",
                "tower_rho",
                "tower_E",
                "tower_G",
                "transition_piece_height",
                "transition_piece_mass",
                "transition_piece_I",
                "gravity_foundation_mass",
                "gravity_foundation_I",
                "suctionpile_depth",
                "Px",
                "Py",
                "Pz",
                "tower_Px",
                "tower_Py",
                "tower_Pz",
                "turbine_mass",
                "turbine_cg",
                "turbine_I",
                "turbine_F",
                "turbine_M",
                "rna_mass",
                "rna_cg",
                "rna_I",
                "structural_frequencies",
                "fore_aft_freqs",
                "side_side_freqs",
                "torsion_freqs",
                "fore_aft_modes",
                "side_side_modes",
                "torsion_modes",
                "tower_fore_aft_modes",
                "tower_side_side_modes",
                "tower_torsion_modes",
                "f1",
                "f2",
                "water_depth",
            ],
        )

        # Compute stress and buckling constraints for monopile alone
        self.add_subsystem(
            "post",
            mem.CylinderPostFrame(modeling_options=mod_opt, n_dlc=nLC, n_full = n_full),
            promotes=[
                "z_full",
                "outer_diameter_full",
                "t_full",
                "rho_full",
                "E_full",
                "G_full",
                "sigma_y_full",
                "bending_height",
                "section_A",
                "section_Asx",
                "section_Asy",
                "section_Ixx",
                "section_Iyy",
                "section_J0",
                "section_rho",
                "section_E",
                "section_G",
                "qdyn",
            ],
        )

        self.connect("monopile.monopile_Fz", "post.cylinder_Fz")
        self.connect("monopile.monopile_Vx", "post.cylinder_Vx")
        self.connect("monopile.monopile_Vy", "post.cylinder_Vy")
        self.connect("monopile.monopile_Mxx", "post.cylinder_Mxx")
        self.connect("monopile.monopile_Myy", "post.cylinder_Myy")
        self.connect("monopile.monopile_Mzz", "post.cylinder_Mzz")

        if self.options["modeling_options"]["flags"]["tower"]:
            # Compute stress and buckling constraints for monopile and tower combined
            self.add_subsystem(
                "post_monopile_tower",
                mem.CylinderPostFrame(modeling_options=mod_opt, n_dlc=nLC, n_full = n_full + n_full_tow - 1),
            )

            self.connect("monopile.monopile_tower_z_full", "post_monopile_tower.z_full")
            self.connect("monopile.monopile_tower_outer_diameter_full", "post_monopile_tower.outer_diameter_full")
            self.connect("monopile.monopile_tower_t_full", "post_monopile_tower.t_full")
            self.connect("monopile.monopile_tower_rho_sec", "post_monopile_tower.rho_full")
            self.connect("monopile.monopile_tower_E_sec", "post_monopile_tower.E_full")
            self.connect("monopile.monopile_tower_G_sec", "post_monopile_tower.G_full")
            self.connect("monopile.monopile_tower_sigma_y_full", "post_monopile_tower.sigma_y_full")
            self.connect("monopile.monopile_tower_A_sec", "post_monopile_tower.section_A")
            self.connect("monopile.monopile_tower_Asx_sec", "post_monopile_tower.section_Asx")
            self.connect("monopile.monopile_tower_Asy_sec", "post_monopile_tower.section_Asy")
            self.connect("monopile.monopile_tower_J0_sec", "post_monopile_tower.section_J0")
            self.connect("monopile.monopile_tower_Ixx_sec", "post_monopile_tower.section_Ixx")
            self.connect("monopile.monopile_tower_Iyy_sec", "post_monopile_tower.section_Iyy")
            self.connect("monopile.monopile_tower_bending_height", "post_monopile_tower.bending_height")
            self.connect("monopile.monopile_tower_qdyn", "post_monopile_tower.qdyn")
            self.connect("monopile.monopile_tower_Fz", "post_monopile_tower.cylinder_Fz")
            self.connect("monopile.monopile_tower_Vx", "post_monopile_tower.cylinder_Vx")
            self.connect("monopile.monopile_tower_Vy", "post_monopile_tower.cylinder_Vy")
            self.connect("monopile.monopile_tower_Mxx", "post_monopile_tower.cylinder_Mxx")
            self.connect("monopile.monopile_tower_Myy", "post_monopile_tower.cylinder_Myy")
            self.connect("monopile.monopile_tower_Mzz", "post_monopile_tower.cylinder_Mzz")



class MonopileSE(om.Group):
    """
    This is the main MonopileSE group that performs analysis of the monopile.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]

        self.add_subsystem("prop", MonopileSEProp(modeling_options=self.options["modeling_options"]), promotes=["*"])
        self.add_subsystem("perf", MonopileSEPerf(modeling_options=self.options["modeling_options"]), promotes=["*"])

        if mod_opt["soil_springs"]:
            for k in ("lateral", "z", "phi"):
                self.connect("soil.k_" + k, "monopile.k_soil_" + k)
            
        self.set_input_defaults("rho_water", 1025.0, units="kg/m**3")
