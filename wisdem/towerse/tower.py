import wisdem.commonse.cnumpy as np
import openmdao.api as om

import wisdem.commonse.utilities as util
import wisdem.commonse.cylinder_member as mem
from wisdem.commonse import NFREQ, gravity
from wisdem.commonse.cylinder_member import get_nfull
from wisdem.commonse.component import STEP, ExplicitComponent
from wisdem.commonse.frame import SECTION, FrameComponent, Links, ModeShapes, frame_model, linear_loads, mass_about_node

# Columns of the forces at the upper end of the elements in gradframe, and their signs, for the outputs of TowerFrame
FORCES = {"Fz": (6, 1.0), "Vx": (8, -1.0), "Vy": (7, 1.0), "Mxx": (11, -1.0), "Myy": (10, 1.0), "Mzz": (9, 1.0)}
# Columns are the local axes of vertical elements, which Px, Py and Pz belong to, in global directions
LOCAL = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

class PreDiscretization(ExplicitComponent):
    """
    Process some of the tower YAML inputs.

    Parameters
    ----------
    hub_height : float, [m]
        Scalar of the rotor apex height computed along the z axis.
    tower_height : float, [m]
        Scalar of the tower height computed along the z axis.
    foundation_height : float, [m]
        starting height of tower

    Returns
    -------
    height_constraint : float, [m]
        mismatch between tower height and desired hub_height
    transition_piece_height : float, [m]
        Point mass height of transition piece above water line
    joint1 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for bottom node of member
    joint2 : numpy array[3], [m]
        Global dimensional coordinates (x-y-z) for top node of member

    """

    def setup(self):
        self.add_input("hub_height", val=0.0, units="m")
        self.add_input("tower_height", val=0.0, units="m")
        self.add_input("foundation_height", val=0.0, units="m")

        self.add_output("height_constraint", val=0.0, units="m")
        self.add_output("transition_piece_height", 0.0, units="m")
        self.add_output("z_start", 0.0, units="m")
        self.add_output("joint1", val=np.zeros(3), units="m")
        self.add_output("joint2", val=np.zeros(3), units="m")

    def compute(self, inputs, outputs):
        # Unpack values
        h_tow = inputs["tower_height"]
        fh_tow = inputs["foundation_height"]

        outputs["transition_piece_height"] = outputs["z_start"] = fh_tow
        outputs["joint1"] = np.r_[0.0, 0.0, fh_tow]
        outputs["joint2"] = np.r_[0.0, 0.0, fh_tow + h_tow]
        outputs["height_constraint"] = inputs["hub_height"] - outputs["joint2"][-1]

    def setup_partials(self):
        self.declare_partials(["transition_piece_height", "z_start"], "foundation_height", val=1.0)
        self.declare_partials("joint1", "foundation_height", rows=[2], cols=[0], val=1.0)
        self.declare_partials("joint2", ["foundation_height", "tower_height"], rows=[2], cols=[0], val=1.0)
        self.declare_partials("height_constraint", "hub_height", val=1.0)
        self.declare_partials("height_constraint", ["foundation_height", "tower_height"], val=-1.0)



class TurbineMass(ExplicitComponent):
    """
    Compute the turbine mass, center of mass, and mass moment of inertia.

    Parameters
    ----------
    joint1 : numpy array[3], [m]
        Global position of the tower base
    joint2 : numpy array[3], [m]
        Global position of the tower top
    rna_mass : float, [kg]
        Total RNA mass
    rna_I : numpy array[6], [kg*m**2]
        Mass moment of inertia of RNA about tower top [xx yy zz xy xz yz]
    rna_cg : numpy array[3], [m]
        xyz-location of RNA cg relative to tower top
    tower_mass : float, [kg]
        Total tower mass
    tower_center_of_mass : float, [m]
        Height of the center of mass of the tower above its base
    tower_I_base : numpy array[6], [kg*m**2]
        Mass moment of inertia of tower about its base [xx yy zz xy xz yz]

    Returns
    -------
    turbine_mass : float, [kg]
        Total mass of tower+rna
    turbine_center_of_mass : numpy array[3], [m]
        Global position of the tower+rna center of mass
    turbine_cg_base : numpy array[3], [m]
        Position of the tower+rna center of mass relative to the tower base
    turbine_I_base : numpy array[6], [kg*m**2]
        Mass moment of inertia of tower+rna about the tower base [xx yy zz xy xz yz]

    """

    def setup(self):
        self.add_input("joint1", val=np.zeros(3), units="m")
        self.add_input("joint2", val=np.zeros(3), units="m")
        self.add_input("rna_mass", val=0.0, units="kg")
        self.add_input("rna_I", np.zeros(6), units="kg*m**2")
        self.add_input("rna_cg", np.zeros(3), units="m")
        self.add_input("tower_mass", val=0.0, units="kg")
        self.add_input("tower_center_of_mass", val=0.0, units="m")
        self.add_input("tower_I_base", np.zeros(6), units="kg*m**2")

        self.add_output("turbine_mass", val=0.0, units="kg")
        self.add_output("turbine_center_of_mass", val=np.zeros(3), units="m")
        self.add_output("turbine_cg_base", val=np.zeros(3), units="m")
        self.add_output("turbine_I_base", np.zeros(6), units="kg*m**2")

    def compute(self, inputs, outputs):
        # Unpack variables
        m_rna = inputs["rna_mass"]
        m_tow = inputs["tower_mass"]

        outputs["turbine_mass"] = m_turb = m_rna + m_tow

        # All positions relative to the tower base
        R = inputs["joint2"] - inputs["joint1"]  # rna_I is already at tower top, so R goes to tower top, not rna_cg
        cg_tower = np.r_[0.0, 0.0, inputs["tower_center_of_mass"]]
        outputs["turbine_cg_base"] = cg = (m_rna * (inputs["rna_cg"] + R) + m_tow * cg_tower) / m_turb
        outputs["turbine_center_of_mass"] = inputs["joint1"] + cg

        # The parallel axis theorem only holds from the center of mass: move the RNA there first, then to the tower base
        def offset(x):
            return np.dot(x, x) * np.eye(3) - np.outer(x, x)

        I_rna = util.assembleI(inputs["rna_I"]) + m_rna * (offset(inputs["rna_cg"] + R) - offset(inputs["rna_cg"]))
        outputs["turbine_I_base"] = util.unassembleI(util.assembleI(inputs["tower_I_base"]) + I_rna)

    def setup_partials(self):
        self.declare_partials("turbine_mass", ["rna_mass", "tower_mass"], val=1.0)
        c3 = np.arange(3)
        for of in ("turbine_center_of_mass", "turbine_cg_base"):
            self.declare_partials(of, ["rna_mass", "tower_mass"])
            self.declare_partials(of, ["rna_cg", "joint1", "joint2"], rows=c3, cols=c3)
            self.declare_partials(of, "tower_center_of_mass", rows=[2], cols=[0])
        self.declare_partials("turbine_I_base", ["tower_I_base", "rna_I"], rows=np.arange(6), cols=np.arange(6), val=1.0)
        self.declare_partials("turbine_I_base", ["rna_mass", "rna_cg", "joint1", "joint2"])

    def compute_partials(self, inputs, partials):
        m_rna, m_tow = inputs["rna_mass"][0], inputs["tower_mass"][0]
        m_turb = m_rna + m_tow
        R = inputs["joint2"] - inputs["joint1"]
        x_rna, x_tower = inputs["rna_cg"], np.r_[0.0, 0.0, inputs["tower_center_of_mass"]]
        cg = (m_rna * (x_rna + R) + m_tow * x_tower) / m_turb
        for of, moved in (("turbine_center_of_mass", 1.0), ("turbine_cg_base", 0.0)):
            partials[of, "rna_mass"] = (x_rna + R - cg) / m_turb
            partials[of, "tower_mass"] = (x_tower - cg) / m_turb
            partials[of, "rna_cg"] = partials[of, "joint2"] = m_rna / m_turb
            partials[of, "joint1"] = moved - m_rna / m_turb
            partials[of, "tower_center_of_mass"] = m_tow / m_turb

        def offset(x):
            return np.dot(x, x) * np.eye(3) - np.outer(x, x)

        def slopes(x):
            d = [2.0 * x[k] * np.eye(3) - np.outer(x, e) - np.outer(e, x) for k, e in enumerate(np.eye(3))]
            return np.stack([util.unassembleI(v) for v in d], axis=1)

        partials["turbine_I_base", "rna_mass"] = util.unassembleI(offset(x_rna + R) - offset(x_rna))
        partials["turbine_I_base", "joint2"] = J = m_rna * slopes(x_rna + R)
        partials["turbine_I_base", "joint1"] = -J
        partials["turbine_I_base", "rna_cg"] = J - m_rna * slopes(x_rna)


class TowerFrame(FrameComponent):
    """
    Static and modal analysis of the tower with gradframe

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
    rna_mass : float, [kg]
        Total tower mass
    rna_I : numpy array[6], [kg*m**2]
        Mass moment of inertia of RNA about tower top [xx yy zz xy xz yz]
    rna_cg : numpy array[3], [m]
        xyz-location of RNA cg relative to tower top
    rna_F : numpy array[3], [N]
        rna force at tower top from drivetrain analysis
    rna_M : numpy array[3], [N*m]
        rna moment at tower top from drivetrain analysis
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
    tower_deflection : numpy array[n_full], [m]
        Deflection of tower nodes in yaw-aligned +x direction
    top_deflection : float, [m]
        Deflection of tower top in yaw-aligned +x direction
    tower_Fz : numpy array[n_full-1], [N]
        Axial foce in vertical z-direction in cylinder structure.
    tower_Vx : numpy array[n_full-1], [N]
        Shear force in x-direction in cylinder structure.
    tower_Vy : numpy array[n_full-1], [N]
        Shear force in y-direction in cylinder structure.
    tower_Mxx : numpy array[n_full-1], [N*m]
        Moment about x-axis in cylinder structure.
    tower_Myy : numpy array[n_full-1], [N*m]
        Moment about y-axis in cylinder structure.
    tower_Mzz : numpy array[n_full-1], [N*m]
        Moment about z-axis in cylinder structure.
    base_F : numpy array[3], [N]
        Total force on cylinder
    base_M : numpy array[3], [N*m]
        Total moment on cylinder measured at base
    """

    def initialize(self):
        self.options.declare("n_full")
        self.options.declare("nLC")
        self.options.declare("frame3dd_opt")
        self.options.declare("heel", default=False, desc="the tower stands on a platform that has turned; without the modes")

    def setup(self):
        n_full = self.options["n_full"]
        nLC = self.options["nLC"]

        # cross-sectional data along cylinder.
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
        self.add_output("section_L", np.zeros(n_full - 1), units="m")

        # Add point masses
        self.add_input("lumped_mass", np.zeros(n_full), units="kg")

        # For modal analysis only
        self.add_input("rna_mass", val=0.0, units="kg")
        self.add_input("rna_I", np.zeros(6), units="kg*m**2")
        self.add_input("rna_cg", np.zeros(3), units="m")
        # point loads
        self.add_input("rna_F", np.zeros((3, nLC)), units="N")
        self.add_input("rna_M", np.zeros((3, nLC)), units="N*m")

        # combined wind-water distributed loads
        self.add_input("Px", val=np.zeros((n_full, nLC)), units="N/m")
        self.add_input("Py", val=np.zeros((n_full, nLC)), units="N/m")
        self.add_input("Pz", val=np.zeros((n_full, nLC)), units="N/m")

        if self.options["heel"]:
            self.add_input("platform_offset", np.zeros((6, nLC)))
        else:
            # Frequencies
            NFREQ2 = int(NFREQ / 2)
            self.add_output("f1", val=0.0, units="Hz")
            self.add_output("f2", val=0.0, units="Hz")
            self.add_output("structural_frequencies", np.zeros(NFREQ), units="Hz")
            self.add_output("fore_aft_modes", np.zeros((NFREQ2, 5)))
            self.add_output("side_side_modes", np.zeros((NFREQ2, 5)))
            self.add_output("torsion_modes", np.zeros((NFREQ2, 5)))
            self.add_output("fore_aft_freqs", np.zeros(NFREQ2), units="Hz")
            self.add_output("side_side_freqs", np.zeros(NFREQ2), units="Hz")
            self.add_output("torsion_freqs", np.zeros(NFREQ2), units="Hz")
        self.add_output("tower_deflection", np.zeros((n_full, nLC)), units="m")
        self.add_output("top_deflection", np.zeros(nLC), units="m")
        self.add_output("tower_Fz", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("tower_Vx", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("tower_Vy", val=np.zeros((n_full - 1, nLC)), units="N")
        self.add_output("tower_Mxx", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("tower_Myy", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("tower_Mzz", val=np.zeros((n_full - 1, nLC)), units="N*m")
        self.add_output("turbine_F", val=np.zeros((3, nLC)), units="N")
        self.add_output("turbine_M", val=np.zeros((3, nLC)), units="N*m")

    def setup_partials(self):
        self.declare_partials("*", "*")
        self.declare_partials("section_L", "*", dependent=False)
        self.declare_partials("section_L", "nodes_xyz")

    def _turn(self, inputs, k):
        """Matrix from global directions to those of the tower, and its derivatives with respect to the three rotations.

        The loads of the wind keep their directions, as in PlatformEquilibrium, and the weights point down.
        """
        if not self.options["heel"]:
            return np.eye(3), np.zeros((3, 3, 3))
        angles = inputs["platform_offset"][3:, k]
        slopes = [np.imag(util.rotation(np.real(angles) + 1j * STEP * e)).T / STEP for e in np.eye(3)]
        return util.rotation(angles).T, np.stack(slopes, axis=2)

    def model(self, inputs):
        """The model of gradframe: a chain of elements with a fixed base, in the directions of the tower."""
        nLC = self.options["nLC"]
        xyz = inputs["nodes_xyz"]
        n = len(xyz)
        # Vertical elements have the global y-axis as their local y-axis: Iyy is for bending about it, and Asy for shear along it
        section = np.stack([inputs["section_" + k] for k in ("A", "Asy", "Asx", "J0", "Iyy", "Ixx", "E", "G", "rho")], axis=1)

        # The RNA, whose weight is in rna_F and rna_M, and the masses along the tower
        rna, self._rna_partials = mass_about_node(inputs["rna_mass"][0], inputs["rna_cg"], inputs["rna_I"])
        masses = np.zeros((n + 1, 10))
        masses[0, :] = rna
        masses[1:, 0] = inputs["lumped_mass"]
        weight = np.array([0.0, 0.0, gravity]) * inputs["rna_mass"][0]

        cases = []
        for k in range(nLC):
            R = self._turn(inputs, k)[0]
            force = np.zeros((n, 6), dtype=R.dtype)
            force[-1, :3] = R @ (inputs["rna_F"][:, k] + weight)
            force[-1, 3:] = R @ (inputs["rna_M"][:, k] + np.cross(inputs["rna_cg"], weight))
            load = np.stack([inputs["P" + d][:, k] for d in "xyz"], axis=1) @ (LOCAL.T @ R @ LOCAL).T
            cases.append(dict(gravity=-gravity * R[:, 2], node_force=force, dist_load=(np.arange(n - 1), linear_loads(load))))

        opt = self.options["frame3dd_opt"]
        return frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, {0: "all"}, masses=(np.r_[n - 1, np.arange(n)], masses),
            cases=cases, shear=opt["shear"], geometric=opt["geom"],
        )  # fmt: skip

    def modes(self, model):
        """Modes about the state of the last load case, with enough of them to find those of all directions."""
        modes = model.modes(2 * NFREQ, case=self.options["nLC"] - 1)
        return modes, {name: ModeShapes(modes, i, NFREQ // 2) for i, name in enumerate(("fore_aft", "side_side", "torsion"))}

    def compute(self, inputs, outputs):
        nLC = self.options["nLC"]
        outputs["section_L"] = np.sqrt(np.sum(np.diff(inputs["nodes_xyz"], axis=0) ** 2, axis=1))

        self.frame = model = self.model(inputs)
        for k in range(nLC):
            static = model.static(k)
            outputs["tower_deflection"][:, k] = np.sqrt(static.disp[:, 0] ** 2 + static.disp[:, 1] ** 2)
            outputs["turbine_F"][:, k] = -static.reactions[0, :3]
            outputs["turbine_M"][:, k] = -static.reactions[0, 3:]
            for name, (i, sign) in FORCES.items():
                outputs["tower_" + name][:, k] = sign * static.end_forces[:, i]
        outputs["top_deflection"] = outputs["tower_deflection"][-1, :]
        if self.options["heel"]:
            return

        modes, shapes = self.modes(model)
        freq = np.zeros(NFREQ)
        freq[: len(modes.freq)] = modes.freq[:NFREQ]
        outputs["structural_frequencies"] = freq
        outputs["f1"], outputs["f2"] = freq[0], freq[1]
        for name, v in shapes.items():
            outputs[name + "_freqs"], outputs[name + "_modes"] = v.freq, v.coeffs

    def links(self, model, inputs):
        """How the arrays of the model depend on the inputs."""
        nLC = self.options["nLC"]
        n = len(inputs["nodes_xyz"])
        elem = np.arange(n - 1)
        links = Links(model)
        links.add("xyz", (), "nodes_xyz", np.arange(3 * n).reshape(n, 3))
        for name, column in (("A", "A"), ("Asx", "Asz"), ("Asy", "Asy"), ("J0", "J"), ("Ixx", "Iz"), ("Iyy", "Iy"),
                             ("E", "E"), ("G", "G"), ("rho", "rho")):  # fmt: skip
            links.add("section", (elem, SECTION[column]), "section_" + name, elem)
        for i, (wrt, size) in enumerate((("rna_mass", 1), ("rna_cg", 3), ("rna_I", 6))):
            first = (0, 1, 4)[i]
            links.add("point_mass", (0, np.arange(10)[:, np.newaxis]), wrt, np.arange(size), self._rna_partials[:, first : first + size])
        links.add("point_mass", (np.arange(1, n + 1), 0), "lumped_mass", np.arange(n))
        m, (x, y, _) = inputs["rna_mass"][0] * gravity, inputs["rna_cg"]
        for k in range(nLC):
            force, load = "case{}.node_force".format(k), "case{}.dist_load".format(k)
            R, dR = self._turn(inputs, k)
            i, j = np.arange(3)[:, np.newaxis], np.arange(3)
            links.add(force, (-1, i), "rna_F", j * nLC + k, R)
            links.add(force, (-1, 3 + i), "rna_M", j * nLC + k, R)
            links.add(force, (-1, j), "rna_mass", 0, gravity * R[:, 2])  # its weight is not a load
            links.add(force, (-1, 3 + j), "rna_mass", 0, gravity * R @ np.array([y, -x, 0.0]))
            links.add(force, (-1, 3 + i), "rna_cg", np.array([1, 0]), m * R[:, :2] * np.array([1.0, -1.0]))
            local = LOCAL.T @ R @ LOCAL
            for i, j in np.ndindex(3, 3):
                name = ("Px", "Py", "Pz")[j]
                links.add(load, (elem, 2 + i), name, elem * nLC + k, local[i, j])
                links.add(load, (elem, 5 + i), name, (elem + 1) * nLC + k, local[i, j])
            if self.options["heel"]:
                F = inputs["rna_F"][:, k] + np.array([0.0, 0.0, m])
                M = inputs["rna_M"][:, k] + m * np.array([y, -x, 0.0])
                P = np.stack([inputs[name][:, k] for name in ("Px", "Py", "Pz")], axis=1)
                for i in range(3):
                    col, turn = (3 + i) * nLC + k, dR[:, :, i]
                    links.add("case{}.gravity".format(k), (np.arange(3),), "platform_offset", col, -gravity * turn[:, 2])
                    links.add(force, (-1, np.arange(6)), "platform_offset", col, np.r_[turn @ F, turn @ M])
                    dP = P @ (LOCAL.T @ turn @ LOCAL).T
                    links.add(load, (elem, slice(2, 8)), "platform_offset", col, np.hstack((dP[:-1], dP[1:])))
        return links

    def linearize(self, inputs):
        nLC = self.options["nLC"]
        model = self.model(inputs)
        states = [model.static(k) for k in range(nLC)]
        of = ["case{}.{}".format(k, v) for k in range(nLC) for v in ("disp", "reactions", "end_forces")]
        modes, shapes = None, {}
        if not self.options["heel"]:
            _, shapes = self.modes(model)
            # Derivatives of the shapes are the most expensive part, so ask for no more modes than are used
            modes = model.modes(max(NFREQ, 1 + max(np.max(v.mode) for v in shapes.values())), case=nLC - 1)
            of += ["freq", "shapes"]
        links = self.links(model, inputs)
        links.linearize(of, {k: inputs[k].size for k in inputs})
        return links, states, modes, shapes

    def frame_product(self, state, inputs, direction):
        links, states, modes, shapes = state
        nLC = self.options["nLC"]
        J = links.product(direction)
        size = next(iter(direction.values())).shape[1]
        n = self.options["n_full"]
        out = {k: np.zeros((3 * nLC, size)) for k in ("turbine_F", "turbine_M")}
        out.update({"tower_" + k: np.zeros(((n - 1) * nLC, size)) for k in FORCES})

        out["section_L"] = np.zeros((n - 1, size))
        if "nodes_xyz" in direction:
            d = np.diff(inputs["nodes_xyz"], axis=0)
            d = d / np.sqrt(np.sum(d**2, axis=1))[:, np.newaxis]
            out["section_L"] = np.einsum("ij,ijk->ik", d, np.diff(direction["nodes_xyz"].reshape(n, 3, size), axis=0))

        deflection = np.zeros((n, nLC, size))
        for k, static in enumerate(states):
            case = "case{}.".format(k)
            u = static.disp[:, :2]
            size_u = np.sqrt(np.sum(u**2, axis=1))
            unit = u / np.where(size_u > 0.0, size_u, 1.0)[:, np.newaxis]  # the base does not move
            deflection[:, k, :] = np.einsum("ij,ijk->ik", unit, J[case + "disp"].reshape(-1, 6, size)[:, :2])
            out["turbine_F"][k::nLC] = -J[case + "reactions"][:3]
            out["turbine_M"][k::nLC] = -J[case + "reactions"][3:6]
            for name, (i, sign) in FORCES.items():
                out["tower_" + name][k::nLC] = sign * J[case + "end_forces"][i::12]
        out["tower_deflection"] = deflection.reshape(-1, size)
        out["top_deflection"] = deflection[-1]
        if modes is None:
            return out

        freq = np.zeros((NFREQ, size))
        freq[: len(modes.freq)] = J["freq"][:NFREQ]
        out["structural_frequencies"] = freq
        out["f1"], out["f2"] = freq[:1], freq[1:2]
        for name, v in shapes.items():
            out[name + "_freqs"], out[name + "_modes"] = v.jacobian(links, J["freq"])
        return out


class TowerSEProp(om.Group):
    """
    This is the main TowerSE group that performs analysis of the tower.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["TowerSE"]
        n_mat = self.options["modeling_options"]["materials"]["n_mat"]

        if "n_height" in mod_opt:
            n_height = mod_opt["n_height"]
        else:
            n_height_tow = mod_opt["n_height_tower"]
            n_height = mod_opt["n_height"] = n_height_tow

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
            ("s_in", "tower_s"),
            ("layer_materials", "tower_layer_materials"),
            ("layer_thickness", "tower_layer_thickness"),
            ("section_height", "tower_section_height"),
            ("outer_diameter_in", "tower_outer_diameter_in"),
            ("outer_diameter", "tower_outer_diameter"),
            ("wall_thickness", "tower_wall_thickness"),
            ("shell_mass_user", "tower_mass_user"),
            ("shell_mass", "tower_mass"),
            ("shell_cost", "tower_cost"),
            ("shell_z_cg", "tower_center_of_mass"),
            ("shell_I_base", "tower_I_base"),
        ]
        if n_height > 2:
            promlist += ["thickness_slope"]

        temp_opt = mod_opt.copy()
        temp_opt["n_height"] = [n_height]
        temp_opt["n_layers"] = [mod_opt["n_layers"]]
        temp_opt["n_ballasts"] = [0]

        self.add_subsystem(
            "refine_lumped_mass",
            RefineLumpedMass(modeling_options=mod_opt),
            promotes=["lumped_mass_in", "lumped_mass"],
        )

        self.add_subsystem(
            "refine_cd", RefineDrag(modeling_options=mod_opt), promotes=[("cd_in", "tower_cd_in"), "cd_usr"]
        )

        self.add_subsystem(
            "member",
            mem.MemberStandard(column_options=temp_opt, idx=0, n_mat=n_mat, n_refine=mod_opt["n_refine"], member_shape = "circular"),
            promotes=promlist
        )

        # Add lumped mass into mass_den
        self.add_subsystem(
            "distribute_lumped_mass",
            DistributeLumpedMass(modeling_options=mod_opt),
            promotes=["lumped_mass_in", "total_mass_den"],
        )
        self.connect("member.mass_den", "distribute_lumped_mass.mass_den")
        self.connect("tower_section_height", "distribute_lumped_mass.section_height")


class RefineLumpedMass(ExplicitComponent):
    """
    Put the lumped masses at the nodes of the refined tower
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        if "n_height" not in mod_opt:
            mod_opt["n_height"] = mod_opt["n_height_tower"]
        n_height = mod_opt["n_height"]

        self.add_input("lumped_mass_in", np.zeros(n_height), units="kg")
        self.add_output("lumped_mass", np.zeros(get_nfull(n_height, nref=mod_opt["n_refine"])), units="kg")

    def compute(self, inputs, outputs):
        outputs["lumped_mass"] = 0.0
        outputs["lumped_mass"][:: self.options["modeling_options"]["n_refine"]] = inputs["lumped_mass_in"]

    def setup_partials(self):
        mod_opt = self.options["modeling_options"]
        cols = np.arange(mod_opt["n_height"])
        self.declare_partials("lumped_mass", "lumped_mass_in", rows=mod_opt["n_refine"] * cols, cols=cols, val=1.0)


class RefineDrag(ExplicitComponent):
    """
    Interpolate the drag coefficients to the nodes of the refined tower.  Negative values, the default, stand for the
    coefficients of a cylinder that depend on the Reynolds number.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        if "n_height" not in mod_opt:
            mod_opt["n_height"] = mod_opt["n_height_tower"]
        n, n_full = mod_opt["n_height"], get_nfull(mod_opt["n_height"], nref=mod_opt["n_refine"])
        self.add_input("cd_in", -np.ones(n))
        self.add_output("cd_usr", -np.ones(n_full))
        x = np.arange(n_full) / mod_opt["n_refine"]
        self.weights = np.stack([np.interp(x, np.arange(n), unit) for unit in np.eye(n)], axis=1)

    def compute(self, inputs, outputs):
        outputs["cd_usr"] = self.weights @ inputs["cd_in"]

    def setup_partials(self):
        rows, cols = np.nonzero(self.weights)
        self.declare_partials("cd_usr", "cd_in", rows=rows, cols=cols, val=self.weights[rows, cols])


class DistributeLumpedMass(ExplicitComponent):
    """
    Spread the lumped masses over the mass density of the neighboring sections, in proportion to one over their lengths
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        if "n_height" not in mod_opt:
            mod_opt["n_height"] = mod_opt["n_height_tower"]
        n_height = mod_opt["n_height"]

        self.add_input("mass_den", np.zeros(n_height - 1), units="kg/m")
        self.add_input("section_height", np.zeros(n_height - 1), units="m")
        self.add_input("lumped_mass_in", np.zeros(n_height), units="kg")
        self.add_output("total_mass_den", np.zeros(n_height - 1), units="kg/m")

    def compute(self, inputs, outputs):
        m, h = inputs["lumped_mass_in"], inputs["section_height"]
        below, above = h[:-1], h[1:]  # sections on both sides of the inner nodes
        density = inputs["mass_den"].copy()
        density[0] += m[0] / h[0]
        density[-1] += m[-1] / h[-1]
        density[:-1] += m[1:-1] * above / (below * (below + above))
        density[1:] += m[1:-1] * below / (above * (below + above))
        outputs["total_mass_den"] = density

    def setup_partials(self):
        k = np.arange(self.options["modeling_options"]["n_height"] - 1)
        self.declare_partials("total_mass_den", "mass_den", rows=k, cols=k, val=1.0)
        self.declare_partials("total_mass_den", ["lumped_mass_in", "section_height"])

    def compute_partials(self, inputs, partials):
        m, h = inputs["lumped_mass_in"], inputs["section_height"]
        below, above = h[:-1], h[1:]
        total = below + above
        dm, dh = np.zeros((h.size, m.size)), np.zeros((h.size, h.size))
        dm[0, 0], dm[-1, -1] = 1.0 / h[0], 1.0 / h[-1]
        dh[0, 0] -= m[0] / h[0] ** 2
        dh[-1, -1] -= m[-1] / h[-1] ** 2
        i, m = np.arange(h.size - 1), m[1:-1]
        dm[i, i + 1] = above / (below * total)
        dm[i + 1, i + 1] = below / (above * total)
        dh[i, i] -= m * above * (below + total) / (below * total) ** 2
        dh[i, i + 1] += m / total**2
        dh[i + 1, i] += m / total**2
        dh[i + 1, i + 1] -= m * below * (above + total) / (above * total) ** 2
        partials["total_mass_den", "lumped_mass_in"], partials["total_mass_den", "section_height"] = dm, dh

class TowerSEPerf(om.Group):
    """
    This is the main TowerSE group that performs analysis of the tower.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["TowerSE"]
        nLC = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        wind = mod_opt["wind"]  # not yet supported
        frame3dd_opt = mod_opt["frame3dd"]
        if "n_height" in mod_opt:
            n_height = mod_opt["n_height"]
        else:
            n_height_tow = mod_opt["n_height_tower"]
            n_height = mod_opt["n_height"] = n_height_tow
        n_full = mem.get_nfull(n_height, nref=mod_opt["n_refine"])

        self.add_subsystem("turb", TurbineMass(), promotes=["*"])
        
        self.add_subsystem("loads", mem.MemberLoads(n_full=n_full, n_lc=nLC, wind=wind, hydro=False), promotes=["*"])

        self.add_subsystem(
            "tower",
            TowerFrame(n_full=n_full, frame3dd_opt=frame3dd_opt, nLC=nLC),
            promotes=[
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
                "section_L",
                "Px",
                "Py",
                "Pz",
                "rna_mass",
                "rna_cg",
                "rna_I",
                "lumped_mass",
            ],
        )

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
                ("bending_height", "tower_height"),
            ],
        )

        self.connect("tower.tower_Fz", "post.cylinder_Fz")
        self.connect("tower.tower_Vx", "post.cylinder_Vx")
        self.connect("tower.tower_Vy", "post.cylinder_Vy")
        self.connect("tower.tower_Mxx", "post.cylinder_Mxx")
        self.connect("tower.tower_Myy", "post.cylinder_Myy")
        self.connect("tower.tower_Mzz", "post.cylinder_Mzz")


class TowerHeel(om.Group):
    """
    Stresses and buckling of the tower of a floating turbine, which leans with its platform.

    The weights of the RNA and the tower then bend the tower.  This does not change the position of the platform, which
    PlatformEquilibrium finds from the wind loads and the weights in the turned position.  TowerSE has to run before it, with an
    upright tower, for these loads.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]["WISDEM"]["TowerSE"]
        nLC = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        n_full = mem.get_nfull(mod_opt["n_height"], nref=mod_opt["n_refine"])
        sections = ["section_" + k for k in ("A", "Asx", "Asy", "Ixx", "Iyy", "J0", "rho", "E", "G")]
        loads = ["Px", "Py", "Pz", "rna_F", "rna_M", "rna_mass", "rna_cg", "rna_I", "lumped_mass", "platform_offset"]
        self.add_subsystem(
            "tower",
            TowerFrame(n_full=n_full, frame3dd_opt=mod_opt["frame3dd"], nLC=nLC, heel=True),
            promotes=["nodes_xyz"] + sections + loads,
        )
        shell = ["z_full", "outer_diameter_full", "t_full", "rho_full", "E_full", "G_full", "sigma_y_full", "qdyn"]
        self.add_subsystem(
            "post",
            mem.CylinderPostFrame(modeling_options=mod_opt, n_dlc=nLC, n_full=n_full),
            promotes=shell + sections + [("bending_height", "tower_height")],
        )
        for k in FORCES:
            self.connect("tower.tower_" + k, "post.cylinder_" + k)


class TowerSE(om.Group):
    """
    This is the main TowerSE group that performs analysis of the tower.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        self.add_subsystem("props", TowerSEProp(modeling_options=self.options["modeling_options"]), promotes=["*"])
        self.add_subsystem("perf", TowerSEPerf(modeling_options=self.options["modeling_options"]), promotes=["*"])


        
        
        
