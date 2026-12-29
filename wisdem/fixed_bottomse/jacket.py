"""
This Jacket analysis and design module largely follows the work presented in:
"A systematic approach to offshore wind turbine jacket predesign and optimization:
geometry, cost, and surrogate structural code check models"
by Jan Häfele, Rick R. Damiani, Ryan N. King, Cristian G. Gebhardt, and Raimund Rolfes
Accessible via: https://wes.copernicus.org/articles/3/553/2018/
"""

import wisdem.commonse.cnumpy as np
import openmdao.api as om

import wisdem.commonse.manufacturing as manu
import wisdem.commonse.cross_sections as cs
import wisdem.commonse.cylinder_member as mem
import wisdem.commonse.utilization_dnvgl as util_dnvgl
import wisdem.commonse.utilization_constraints as util_con
from wisdem.commonse import NFREQ, gravity
from wisdem.commonse.component import STEP, ExplicitComponent
from wisdem.commonse.frame import SECTION, Links, ModeShapes, frame_model, linear_loads, mass_about_node
from wisdem.fixed_bottomse.monopile import FORCES, SECTION_INPUTS, lateral_partials


class PreDiscretization(ExplicitComponent):
    """
    Process some of the tower YAML inputs.

    Parameters
    ----------
    tower_foundation_height : float, [m]
        Starting z-coordinate value of the tower with 0 at the water line
    transition_piece_height : float, [m]
        Point mass height of transition piece above water line
    transition_piece_mass : float, [kg]
        Point mass of transition piece
    transition_piece_cost : float, [USD]
        Cost of transition piece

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
        self.add_input("tower_foundation_height", val=0.0, units="m")
        self.add_input("tower_base_diameter", val=0.0, units="m")
        self.add_input("transition_piece_mass", 0.0, units="kg")

        self.add_output("transition_piece_height", 0.0, units="m")
        self.add_output("transition_node", val=np.zeros(3), units="m")
        self.add_output("transition_piece_I", np.zeros(6), units="kg*m**2")

    def compute(self, inputs, outputs):
        # Unpack values
        fh_tow = inputs["tower_foundation_height"]
        m_trans = inputs["transition_piece_mass"]
        d_trans = inputs["tower_base_diameter"]

        outputs["transition_piece_height"] = fh_tow
        outputs["transition_node"] = np.r_[0.0, 0.0, fh_tow]

        # Mass properties for transition piece and gravity foundation
        r_trans = 0.5 * d_trans
        I_trans = m_trans * r_trans**2.0 * np.r_[0.5, 0.5, 1.0, np.zeros(3)]  # shell
        outputs["transition_piece_I"] = I_trans

    def setup_partials(self):
        self.declare_partials("transition_piece_height", "tower_foundation_height", val=1.0)
        self.declare_partials("transition_node", "tower_foundation_height", rows=[2], cols=[0], val=1.0)
        self.declare_partials("transition_piece_I", ["transition_piece_mass", "tower_base_diameter"], rows=[0, 1, 2], cols=[0, 0, 0])

    def compute_partials(self, inputs, partials):
        m, d = inputs["transition_piece_mass"], inputs["tower_base_diameter"]
        shell = np.array([0.125, 0.125, 0.25])  # inertia over m d**2
        partials["transition_piece_I", "transition_piece_mass"] = d**2 * shell
        partials["transition_piece_I", "tower_base_diameter"] = 2 * m * d * shell


class ComputeJacketNodes(ExplicitComponent):
    """"""

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]

        self.add_input("height", val=70.0, units="m")
        self.add_input("r_head", val=6.0, units="m")
        self.add_input("foot_head_ratio", val=1.5)
        self.add_input("bay_spacing", val=np.linspace(0.1, 0.9, n_bays + 1))
        self.add_input("tower_base_diameter", val=0.0, units="m")

        self.add_output("r_foot", val=10.0, units="m")
        self.add_output("leg_nodes", val=np.zeros((n_legs, n_bays + 2, 3)), units="m")
        self.add_output("bay_nodes", val=np.zeros((n_legs, n_bays + 1, 3)), units="m")
        self.add_output("constr_diam_consistency", val=0.0)

    def compute(self, inputs, outputs):
        mod_opt = self.options["modeling_options"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]

        ratio = inputs["foot_head_ratio"]
        r_head = inputs["r_head"]
        outputs["r_foot"] = r_foot = r_head * ratio
        height = inputs["height"]

        leg_spacing = np.linspace(0, 1.0, n_bays + 2)
        z_leg = leg_spacing * height
        x_leg = leg_spacing * (r_head - r_foot) + r_foot
        for i in range(n_legs):
            outputs["leg_nodes"][i, :, 0] = x_leg * np.cos(i / n_legs * 2 * np.pi)
            outputs["leg_nodes"][i, :, 1] = x_leg * np.sin(i / n_legs * 2 * np.pi)
            outputs["leg_nodes"][i, :, 2] = z_leg

        z_bay = inputs["bay_spacing"] * height
        x_bay = inputs["bay_spacing"] * (r_head - r_foot) + r_foot
        for i in range(n_legs):
            outputs["bay_nodes"][i, :, 0] = x_bay * np.cos(i / n_legs * 2 * np.pi)
            outputs["bay_nodes"][i, :, 1] = x_bay * np.sin(i / n_legs * 2 * np.pi)
            outputs["bay_nodes"][i, :, 2] = z_bay

        outputs["constr_diam_consistency"] = inputs["tower_base_diameter"] / r_head

    def setup_partials(self):
        mod_opt = self.options["modeling_options"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]
        self.declare_partials("r_foot", ["r_head", "foot_head_ratio"])
        self.declare_partials(["leg_nodes", "bay_nodes"], ["r_head", "foot_head_ratio", "height"])
        n = n_legs * (n_bays + 1)
        self.declare_partials("bay_nodes", "bay_spacing", rows=np.arange(3 * n), cols=np.tile(np.repeat(np.arange(n_bays + 1), 3), n_legs))
        self.declare_partials("constr_diam_consistency", ["tower_base_diameter", "r_head"])

    def compute_partials(self, inputs, partials):
        mod_opt = self.options["modeling_options"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]
        r_head, ratio, height = inputs["r_head"][0], inputs["foot_head_ratio"][0], inputs["height"][0]
        partials["r_foot", "r_head"], partials["r_foot", "foot_head_ratio"] = ratio, r_head

        # Nodes are at x_leg * outward + z_leg * up
        angle = 2 * np.pi * np.arange(n_legs) / n_legs
        outward = np.stack((np.cos(angle), np.sin(angle), np.zeros(n_legs)), axis=1)[:, np.newaxis, :]
        up = np.array([0.0, 0.0, 1.0])
        spacing = {"leg_nodes": np.linspace(0, 1.0, n_bays + 2), "bay_nodes": inputs["bay_spacing"]}
        for of, s in spacing.items():
            s = s[:, np.newaxis]
            partials[of, "r_head"] = ((s + (1.0 - s) * ratio) * outward).reshape(-1, 1)
            partials[of, "foot_head_ratio"] = ((1.0 - s) * r_head * outward).reshape(-1, 1)
            partials[of, "height"] = np.tile((s * up).ravel(), n_legs)[:, np.newaxis]
        along = np.broadcast_to(r_head * (1.0 - ratio) * outward + height * up, (n_legs, n_bays + 1, 3))
        partials["bay_nodes", "bay_spacing"] = along.ravel()

        partials["constr_diam_consistency", "tower_base_diameter"] = 1.0 / r_head
        partials["constr_diam_consistency", "r_head"] = -inputs["tower_base_diameter"] / r_head**2


def tower_nodes(modeling_options):
    """Number of nodes of the tower on the jacket, or 0 without a tower."""
    if not modeling_options.get("flags", {}).get("tower", False):
        return 0
    opt = modeling_options["WISDEM"]["TowerSE"]
    return mem.get_nfull(opt["n_height"], nref=opt["n_refine"])


class ComputeFrame3DD(ExplicitComponent):
    """
    Static and modal analysis of the jacket with gradframe, together with the tower if the model has one.

    The nodes of the frame are those of the legs, those of the bays, the crossings
    of the braces, and the ghost node, in this order.  The nodes of the tower above
    its base follow; its base is the ghost node.  The loads and the mass of the RNA
    then act at the top of the tower, and the turbine_ inputs are not used.  Without
    a tower, those act at the ghost node.  Outputs by node or element are for the
    jacket only.

    There are n_legs "ghost" members at the top of the jacket structure to connect
    to a ghost node that receives the turbine F and M values. These members are
    rigid and are needed to transmit the loads, but are not included in the mass,
    stress, and buckling calculations.
    """

    FAMILIES = ("fore_aft", "side_side", "torsion")
    GHOST = {"E": 1.0e8, "G": 1.0e8, "sigma_y": 1.0e6}  # factors on the material of the ghost members

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        n_dlc = mod_opt["WISDEM"]["n_dlc"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]
        x_mb = mod_opt["WISDEM"]["FixedBottomSE"]["mud_brace"]
        n_mat = mod_opt["materials"]["n_mat"]

        self.add_input("leg_nodes", val=np.zeros((n_legs, n_bays + 2, 3)), units="m")
        self.add_input("bay_nodes", val=np.zeros((n_legs, n_bays + 1, 3)), units="m")
        self.add_input("leg_diameter", val=1.4, units="m")
        self.add_input("leg_thickness", val=0.1, units="m")
        self.add_input("brace_diameters", val=np.ones((n_bays)), units="m")
        self.add_input("brace_thicknesses", val=np.ones((n_bays)) * 0.1, units="m")

        self.add_discrete_input("material_names", val=n_mat * [""])
        self.add_input("E_mat", val=np.zeros([n_mat, 3]), units="Pa")
        self.add_input("G_mat", val=np.zeros([n_mat, 3]), units="Pa")
        self.add_input("rho_mat", val=np.zeros(n_mat), units="kg/m**3")
        self.add_input("sigma_y_mat", val=np.zeros(n_mat), units="Pa")

        self.add_input("turbine_F", np.zeros((3, n_dlc)), units="N")
        self.add_input("turbine_M", np.zeros((3, n_dlc)), units="N*m")
        self.add_input("transition_piece_mass", 0.0, units="kg")
        self.add_input("transition_piece_I", np.zeros(6), units="kg*m**2")
        self.add_input("gravity_foundation_mass", 0.0, units="kg")
        self.add_input("gravity_foundation_I", np.zeros(6), units="kg*m**2")
        self.add_input("tower_mass", val=0.0, units="kg")
        self.add_input("jacket_mass_user", val=0.0, units="kg")

        # For modal analysis only (loads captured in turbine_F & turbine_M)
        self.add_input("turbine_mass", val=0.0, units="kg")
        self.add_input("turbine_cg", val=np.zeros(3), units="m")
        self.add_input("turbine_I", np.zeros(6), units="kg*m**2")

        # Tower, whose positions only matter relative to its base
        self._n_tow = n_tow = tower_nodes(mod_opt)
        if n_tow > 0:
            self.add_input("tower_xyz", np.zeros((n_tow, 3)), units="m")
            units = {"A": "m**2", "Asx": "m**2", "Asy": "m**2", "rho": "kg/m**3", "E": "Pa", "G": "Pa"}
            for k in SECTION_INPUTS:
                self.add_input("tower_" + k, np.zeros(n_tow - 1), units=units.get(k, "kg*m**2"))
            for k in ("Px", "Py", "Pz"):
                self.add_input("tower_" + k, np.zeros((n_tow, n_dlc)), units="N/m")
            self.add_input("rna_F", np.zeros((3, n_dlc)), units="N")
            self.add_input("rna_M", np.zeros((3, n_dlc)), units="N*m")
            self.add_input("rna_mass", val=0.0, units="kg")
            self.add_input("rna_cg", np.zeros(3), units="m")
            self.add_input("rna_I", np.zeros(6), units="kg*m**2")
            for k in ("fore_aft", "side_side", "torsion"):
                self.add_output(k + "_freqs", np.zeros(NFREQ // 2), units="Hz")
                self.add_output("tower_" + k + "_modes", np.zeros((NFREQ // 2, 5)))

        n_node = 3 * n_legs * (n_bays + 1) + 1
        self.add_output("jacket_nodes", np.zeros((n_node, 3)), units="m")
        self.add_output("leg_indices", np.zeros(n_legs))

        n_elem = 2 * (n_legs * (n_bays + 1)) + 4 * (n_legs * n_bays) + int(x_mb) * n_legs + n_legs

        self.add_output("jacket_elem_N", np.zeros((n_elem, 2)))
        self.add_output("jacket_elem_L", np.zeros(n_elem), units="m")
        self.add_output("jacket_elem_D", np.zeros(n_elem), units="m")
        self.add_output("jacket_elem_t", np.zeros(n_elem), units="m")
        self.add_output("jacket_elem_A", np.zeros(n_elem), units="m**2")
        self.add_output("jacket_elem_Asx", np.zeros(n_elem), units="m**2")
        self.add_output("jacket_elem_Asy", np.zeros(n_elem), units="m**2")
        self.add_output("jacket_elem_Ixx", np.zeros(n_elem), units="kg*m**2")
        self.add_output("jacket_elem_Iyy", np.zeros(n_elem), units="kg*m**2")
        self.add_output("jacket_elem_J0", np.zeros(n_elem), units="kg*m**2")
        self.add_output("jacket_elem_E", np.zeros(n_elem), units="Pa")
        self.add_output("jacket_elem_G", np.zeros(n_elem), units="Pa")
        self.add_output("jacket_elem_rho", np.zeros(n_elem), units="kg/m**3")
        self.add_output("jacket_elem_sigma_y", np.zeros(n_elem), units="Pa")
        self.add_output("jacket_elem_qdyn", np.zeros((n_elem, n_dlc)), units="Pa")
        self.add_output("jacket_mass", 0.0, units="kg")
        self.add_output("structural_mass", val=0.0, units="kg")

        self.add_output("jacket_base_F", np.zeros((3, n_dlc)), units="N")
        self.add_output("jacket_base_M", np.zeros((3, n_dlc)), units="N*m")
        self.add_output("jacket_Fz", np.zeros((n_elem, n_dlc)), units="N")
        self.add_output("jacket_Vx", np.zeros((n_elem, n_dlc)), units="N")
        self.add_output("jacket_Vy", np.zeros((n_elem, n_dlc)), units="N")
        self.add_output("jacket_Mxx", np.zeros((n_elem, n_dlc)), units="N*m")
        self.add_output("jacket_Myy", np.zeros((n_elem, n_dlc)), units="N*m")
        self.add_output("jacket_Mzz", np.zeros((n_elem, n_dlc)), units="N*m")

        # Frequencies
        self.add_output("f1", val=0.0, units="Hz")
        self.add_output("f2", val=0.0, units="Hz")
        self.add_output("structural_frequencies", np.zeros(NFREQ), units="Hz")

        self.add_output("jacket_deflection", np.zeros((n_node, n_dlc)), units="m")
        self.add_output("top_deflection", np.zeros(n_dlc), units="m")

        self.idx = 0
        self._connect(n_legs, n_bays, x_mb)

    def _connect(self, n_legs, n_bays, x_mb):
        """Nodes of the elements, counted from 0, and their tubes: 0 for the legs, then one for the braces of each bay, and the
        last one for the ghost members."""
        self._leg = leg = np.arange(n_legs * (n_bays + 2)).reshape(n_legs, n_bays + 2)
        self._bay = bay = leg.size + np.arange(n_legs * (n_bays + 1)).reshape(n_legs, n_bays + 1)
        cross = leg.size + bay.size + np.arange(n_legs * n_bays).reshape(n_legs, n_bays)
        ghost = leg.size + bay.size + cross.size
        conn, tube = [], []
        for j in range(n_bays + 1):
            for i in range(n_legs):
                conn += [(leg[i, j], bay[i, j]), (bay[i, j], leg[i, j + 1])]
                tube += 2 * [0]
        for j in range(n_bays):
            for i in range(n_legs):
                k = (i + 1) % n_legs
                conn += [(bay[i, j], cross[i, j]), (cross[i, j], bay[k, j + 1])]
                conn += [(bay[k, j], cross[i, j]), (cross[i, j], bay[i, j + 1])]
                tube += 4 * [j + 1]
        if x_mb:
            conn += [(bay[i, 0], bay[(i + 1) % n_legs, 0]) for i in range(n_legs)]
            tube += n_legs * [1]
        conn += [(leg[i, -1], ghost) for i in range(n_legs)]
        tube += n_legs * [n_bays + 1]
        self._conn, self._tube = np.array(conn), np.array(tube)

    def setup_partials(self):
        opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        n_legs, n_bays = opt["n_legs"], opt["n_bays"]
        n_node, n_elem = 3 * n_legs * (n_bays + 1) + 1, len(self._tube)
        nodes = ["leg_nodes", "bay_nodes"]

        # Nodes of legs and bays are copied, the ghost node is above the mean of the tops of the legs, and each crossing depends on
        # four nodes of the bays
        n_leg, n_bay = self._leg.size, self._bay.size
        top = 3 * self._leg[:, -1:] + np.arange(3)
        rows = np.r_[np.arange(3 * n_leg), np.tile(3 * (n_node - 1) + np.arange(3), n_legs)]
        val = np.r_[np.ones(3 * n_leg), np.full(3 * n_legs, 1.0 / n_legs)]
        self._leg_links = rows, np.r_[np.arange(3 * n_leg), top.ravel()], val
        self.declare_partials("jacket_nodes", "leg_nodes", rows=rows, cols=self._leg_links[1], val=val)
        cross = n_leg + n_bay + np.arange(n_legs * n_bays)
        near = self._around().transpose(1, 2, 0).reshape(-1, 4) - n_leg  # four nodes of the bays for each crossing
        rows, cols = np.broadcast_arrays(
            3 * cross[:, None, None, None] + np.arange(3)[:, None, None], 3 * near[:, None, :, None] + np.arange(3)
        )
        self._bay_links = np.r_[3 * n_leg + np.arange(3 * n_bay), rows.ravel()], np.r_[np.arange(3 * n_bay), cols.ravel()]
        self.declare_partials("jacket_nodes", "bay_nodes", rows=self._bay_links[0], cols=self._bay_links[1])

        # Elements that a diameter or thickness belongs to, and its position in the input
        braces = np.flatnonzero((self._tube > 0) & (self._tube <= n_bays))
        legs = np.flatnonzero(self._tube == 0)
        self._tubes = {"leg": (legs, np.zeros(legs.size, dtype=int)), "brace": (braces, self._tube[braces] - 1)}
        self._sizes = [("leg_diameter", "leg", "D"), ("leg_thickness", "leg", "t")]
        self._sizes += [("brace_diameters", "brace", "D"), ("brace_thicknesses", "brace", "t")]
        for wrt, member, x in self._sizes:
            rows, cols = self._tubes[member]
            self.declare_partials("jacket_elem_" + x, wrt, rows=rows, cols=cols, val=1.0)
            self.declare_partials(["jacket_elem_" + k for k in ("A", "Asx", "Asy", "Ixx", "Iyy", "J0")], wrt, rows=rows, cols=cols)
        materials = {"E": "E_mat", "G": "G_mat", "rho": "rho_mat", "sigma_y": "sigma_y_mat"}
        for of, wrt in materials.items():  # which material it is, is only known later
            self.declare_partials("jacket_elem_" + of, wrt)
        self.declare_partials("jacket_elem_L", nodes)
        sizes = [wrt for wrt, _, _ in self._sizes]
        self.declare_partials(["jacket_mass", "structural_mass"], nodes + sizes + ["rho_mat", "jacket_mass_user"])
        self.declare_partials("structural_mass", "tower_mass", val=1.0)

        self._wrt = nodes + sizes + ["E_mat", "G_mat", "rho_mat"]
        self._top = "rna_" if self._n_tow > 0 else "turbine_"
        self._wrt += [self._top + k for k in ("F", "M", "mass", "cg", "I")]
        self._wrt += ["transition_piece_mass", "transition_piece_I", "gravity_foundation_mass", "gravity_foundation_I"]
        of = ["f1", "f2", "structural_frequencies", "jacket_deflection", "top_deflection", "jacket_base_F", "jacket_base_M"]
        if self._n_tow > 0:
            self._wrt += ["tower_" + k for k in ("xyz", "Px", "Py", "Pz") + SECTION_INPUTS]
            of += [k for family in self.FAMILIES for k in (family + "_freqs", "tower_" + family + "_modes")]
        self.declare_partials(of + ["jacket_" + name for name in FORCES], self._wrt)

    def _around(self):
        """Nodes at the ends of the two braces of each crossing, (4, legs, bays): one brace from the first to the second, the
        other from the third to the fourth."""
        bay, after = self._bay, np.roll(self._bay, -1, axis=0)
        return np.stack((bay[:, :-1], after[:, 1:], after[:, :-1], bay[:, 1:]))

    def _crossings(self, bay_nodes):
        """Positions of the crossings (legs, bays, 3), and their derivatives with respect to the four nodes of _around, in an
        array (legs, bays, 3, 4, 3)."""
        n1, n2, n3, n4 = bay_nodes.reshape(-1, 3)[self._around() - self._leg.size]
        dot = lambda a, b: np.sum(a * b, axis=-1)[..., np.newaxis]
        # n4 + alpha * (n3 - n4) = n2 + alpha * (n1 - n2) in all three directions
        across = (n1 - n2) - (n3 - n4)
        size = dot(across, across)
        alpha = dot(n4 - n2, across) / size
        q, w = (n4 - n2 - 2 * alpha * across) / size, across / size
        slope = np.stack((q, -q - w, -q, q + w), axis=-2)  # of alpha
        share = np.stack((0 * alpha, 0 * alpha, alpha, 1 - alpha), axis=-2)
        J = (n3 - n4)[..., :, None, None] * slope[..., None, :, :] + np.eye(3)[:, None, :] * share[..., None, :, :]
        return n4 + alpha * (n3 - n4), J

    def _elements(self, inputs, discrete_inputs):
        """Positions of all nodes, and properties of all elements by name."""
        opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        n_legs = opt["n_legs"]
        leg_nodes, bay_nodes = inputs["leg_nodes"], inputs["bay_nodes"]
        ghost = np.mean(leg_nodes[:, -1, :], axis=0) + np.array([0.0, 0.0, 2.0])  # two meters above the legs
        cross = self._crossings(bay_nodes)[0]
        xyz = np.vstack((leg_nodes.reshape(-1, 3), bay_nodes.reshape(-1, 3), cross.reshape(-1, 3), ghost))

        D = np.r_[inputs["leg_diameter"], inputs["brace_diameters"], 1.0e-2][self._tube]
        t = np.r_[inputs["leg_thickness"], inputs["brace_thicknesses"], 1.0e-3][self._tube]
        tube = cs.Tube(D, t)
        e = {"D": D, "t": t, "A": tube.Area}
        e.update({k: getattr(tube, k) for k in ("Asx", "Asy", "Ixx", "Iyy", "J0")})
        e["L"] = np.sqrt(np.sum((xyz[self._conn[:, 1]] - xyz[self._conn[:, 0]]) ** 2, axis=1))

        # Grab material information; generally steel will be used.  The ghost members are rigid and light
        imat = discrete_inputs["material_names"].index(opt["material"])
        ones = np.ones(len(D))
        e["E"], e["G"] = np.mean(inputs["E_mat"][imat]) * ones, np.mean(inputs["G_mat"][imat]) * ones
        e["rho"], e["sigma_y"] = inputs["rho_mat"][imat] * ones, inputs["sigma_y_mat"][imat] * ones
        for k, factor in self.GHOST.items():
            e[k][-n_legs:] *= factor
        e["rho"][-n_legs:] = 1.0e-2
        return xyz, e

    def model(self, inputs, xyz, e):
        """The model of gradframe, with the feet of the legs fixed.  The nodes and elements of the tower come last."""
        opt = self.options["modeling_options"]["WISDEM"]
        n, n_tow, conn = len(xyz), self._n_tow, self._conn
        section = np.stack([e[k] for k in ("A", "Asy", "Asx", "J0", "Iyy", "Ixx", "E", "G", "rho")], axis=1)

        if n_tow > 0:
            tower = inputs["tower_xyz"]
            xyz = np.vstack((xyz, xyz[-1] + tower[1:] - tower[0]))
            conn = np.vstack((conn, n - 1 + np.c_[np.arange(n_tow - 1), np.arange(1, n_tow)]))
            section = np.vstack((section, np.stack([inputs["tower_" + k] for k in SECTION_INPUTS], axis=1)))

        # The weight of the turbine or RNA is in its loads.  The other masses have weight
        top = self._top
        mass, cg = inputs[top + "mass"][0], inputs[top + "cg"]
        masses = np.zeros((3, 10))
        masses[0, :], self._top_partials = mass_about_node(mass, cg, inputs[top + "I"])
        for i, name in ((1, "transition_piece_"), (2, "gravity_foundation_")):
            masses[i, 0], masses[i, 4:] = inputs[name + "mass"][0], inputs[name + "I"]
        weight = np.array([0.0, 0.0, gravity]) * mass

        cases = []
        for k in range(opt["n_dlc"]):
            force = np.zeros((len(xyz), 6))
            force[-1, :3] = inputs[top + "F"][:, k] + weight
            force[-1, 3:] = inputs[top + "M"][:, k] + np.cross(cg, weight)
            cases.append(dict(gravity=np.array([0.0, 0.0, -gravity]), node_force=force))
            if n_tow > 0:
                loads = linear_loads(np.stack([inputs["tower_P" + d][:, k] for d in "xyz"], axis=1))
                cases[-1]["dist_load"] = np.arange(len(self._conn), len(conn)), loads

        frame3dd_opt = opt["FixedBottomSE"]["frame3dd"]
        return frame_model(
            xyz, conn, section, {int(i): "all" for i in self._leg[:, 0]}, masses=([len(xyz) - 1, n - 1, 0], masses), cases=cases,
            shear=bool(frame3dd_opt["shear"]), geometric=bool(frame3dd_opt["geom"]),
        )  # fmt: skip

    def shapes(self, modes):
        """Modes of each family, with polynomials for the tower relative to the motion of its base."""
        n = modes.model.n_nodes
        nodes = np.arange(n - self._n_tow, n)
        return {k: ModeShapes(modes, i, NFREQ // 2, nodes=nodes) for i, k in enumerate(self.FAMILIES)} if self._n_tow > 0 else {}

    def draw(self, xyz):
        """Save a figure of the frame."""
        import matplotlib.pyplot as plt

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        for ends in xyz[self._conn]:
            ax.plot(*ends.T, "b-")
        ax.plot(*xyz.T, ".k", markersize=10)
        fig.savefig("frame3dd_{}.png".format(self.idx))
        plt.close(fig)
        self.idx += 1

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        opt = self.options["modeling_options"]["WISDEM"]
        n_legs = opt["FixedBottomSE"]["n_legs"]
        xyz, e = self._elements(inputs, discrete_inputs)
        outputs["jacket_nodes"] = xyz
        outputs["leg_indices"] = self._leg[:, 0] + 1  # counted from 1
        outputs["jacket_elem_N"] = self._conn  # counted from 0
        for k, v in e.items():
            outputs["jacket_elem_" + k] = v
        outputs["jacket_elem_qdyn"] = 1.0e2  # hardcoded value for now
        outputs["jacket_elem_qdyn"][-n_legs:] *= 1e4

        # Populate mass and cost outputs
        # TODO: Is there an "outfitting" factor for jackets.  Seems like it would be much smaller than monopiles
        m_user = inputs["jacket_mass_user"][0]
        m_jack = np.sum((e["A"] * e["rho"] * e["L"])[:-n_legs])
        outputs["jacket_mass"] = m_user if np.real(m_user) > 0.0 else m_jack
        outputs["structural_mass"] = outputs["jacket_mass"] + inputs["tower_mass"]

        if opt["FixedBottomSE"]["save_truss_figures"] and not self.under_approx and not np.iscomplexobj(xyz):
            self.draw(xyz)

        self.frame = model = self.model(inputs, xyz, e)
        for k in range(opt["n_dlc"]):
            static = model.static(k)
            disp = static.disp[: len(xyz)]
            # deflections due to loading (from cylinder top and wind/wave loads)
            outputs["jacket_deflection"][:, k] = np.sqrt(disp[:, 0] ** 2 + disp[:, 1] ** 2)
            base = -np.sum(static.reactions[self._leg[:, 0]], axis=0)
            outputs["jacket_base_F"][:, k], outputs["jacket_base_M"][:, k] = base[:3], base[3:]
            for name, (i, sign) in FORCES.items():
                outputs["jacket_" + name][:, k] = sign * static.end_forces[: len(self._conn), i]
        outputs["top_deflection"] = outputs["jacket_deflection"][-1, :]

        # Modes about the state of the last load case
        modes = model.modes(2 * NFREQ, case=opt["n_dlc"] - 1)  # enough to find those of all directions
        found = modes.freq[:NFREQ]
        freq = np.zeros(NFREQ)
        freq[: len(found)] = found
        outputs["structural_frequencies"] = freq
        outputs["f1"], outputs["f2"] = freq[0], freq[1]
        for name, v in self.shapes(modes).items():
            outputs[name + "_freqs"], outputs["tower_" + name + "_modes"] = v.freq, v.coeffs

    def links(self, model, inputs, imat, slopes, bay_values):
        """How the arrays of the model depend on the inputs."""
        n_dlc = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        n_legs, n_tow = len(self._leg), self._n_tow
        links = Links(model)
        rows, cols, val = self._leg_links
        links.add("xyz", (rows // 3, rows % 3), "leg_nodes", cols, val)
        if n_tow > 0:
            # The tower stands on the ghost node, which moves with the tops of the legs
            above = np.arange(-n_tow + 1, 0)[:, np.newaxis]
            i, val = rows >= 3 * self._leg.size, val[rows >= 3 * self._leg.size]
            links.add("xyz", (above, rows[i] % 3), "leg_nodes", cols[i], val)
            links.add("xyz", (above, np.arange(3)), "tower_xyz", 3 * (above + n_tow) + np.arange(3))
            links.add("xyz", (above, np.arange(3)), "tower_xyz", np.arange(3), -1.0)
            elem = np.arange(n_tow - 1)
            for column, name in enumerate(SECTION_INPUTS):
                links.add("section", (len(self._conn) + elem, column), "tower_" + name, elem)
            for k in range(n_dlc):
                for i, name in enumerate(("tower_Px", "tower_Py", "tower_Pz")):
                    links.add("case{}.dist_load".format(k), (elem, 2 + i), name, elem * n_dlc + k)
                    links.add("case{}.dist_load".format(k), (elem, 5 + i), name, (elem + 1) * n_dlc + k)
        rows, cols = self._bay_links
        links.add("xyz", (rows // 3, rows % 3), "bay_nodes", cols, bay_values)
        names = {"A": "A", "Asy": "Asy", "Asx": "Asz", "J0": "J", "Iyy": "Iy", "Ixx": "Iz"}
        for wrt, member, x in self._sizes:
            elem, cols = self._tubes[member]
            for name, column in names.items():
                links.add("section", (elem, SECTION[column]), wrt, cols, slopes[x][name][elem])
        elem = np.arange(len(self._conn))
        for name in ("E", "G"):  # the mean of three directions
            factor = np.where(elem < len(elem) - n_legs, 1.0, self.GHOST[name]) / 3
            links.add("section", (elem[:, np.newaxis], SECTION[name]), name + "_mat", 3 * imat + np.arange(3), factor[:, np.newaxis])
        links.add("section", (elem[:-n_legs], SECTION["rho"]), "rho_mat", imat)

        top = self._top
        for name, first, size in (("mass", 0, 1), ("cg", 1, 3), ("I", 4, 6)):
            J = self._top_partials[:, first : first + size]
            links.add("point_mass", (0, np.arange(10)[:, np.newaxis]), top + name, np.arange(size), J)
        for i, name in ((1, "transition_piece_"), (2, "gravity_foundation_")):
            links.add("point_mass", (i, 0), name + "mass", 0)
            links.add("point_mass", (i, np.arange(4, 10)), name + "I", np.arange(6))
        weight, (x, y, _) = inputs[top + "mass"][0] * gravity, inputs[top + "cg"]
        for k in range(n_dlc):
            force = "case{}.node_force".format(k)
            links.add(force, (-1, np.arange(3)), top + "F", np.arange(3) * n_dlc + k)
            links.add(force, (-1, np.arange(3, 6)), top + "M", np.arange(3) * n_dlc + k)
            links.add(force, (-1, np.arange(2, 5)), top + "mass", 0, gravity * np.array([1.0, y, -x]))
            links.add(force, (-1, np.array([3, 4])), top + "cg", np.array([1, 0]), np.array([weight, -weight]))
        return links

    def compute_partials(self, inputs, partials, discrete_inputs):
        opt = self.options["modeling_options"]["WISDEM"]
        n_legs, n_dlc = opt["FixedBottomSE"]["n_legs"], opt["n_dlc"]
        imat = discrete_inputs["material_names"].index(opt["FixedBottomSE"]["material"])
        xyz, e = self._elements(inputs, discrete_inputs)
        n, n_elem = len(xyz), len(self._conn)

        J = self._crossings(inputs["bay_nodes"])[1]
        bay_values = np.r_[np.ones(inputs["bay_nodes"].size), J.ravel()]
        partials["jacket_nodes", "bay_nodes"] = bay_values

        # Properties of the tubes, whose formulas have no other terms than powers and quotients
        slopes = {}
        for x, tube in (("D", cs.Tube(e["D"] + 1j * STEP, e["t"])), ("t", cs.Tube(e["D"], e["t"] + 1j * STEP))):
            slopes[x] = {k: np.imag(getattr(tube, k)) / STEP for k in ("Asx", "Asy", "Ixx", "Iyy", "J0")}
            slopes[x]["A"] = np.imag(tube.Area) / STEP
        for wrt, member, x in self._sizes:
            for k, v in slopes[x].items():
                partials["jacket_elem_" + k, wrt] = v[self._tubes[member][0]]

        for of, wrt in (("E", "E_mat"), ("G", "G_mat"), ("sigma_y", "sigma_y_mat"), ("rho", "rho_mat")):
            factor = np.ones(n_elem)
            factor[-n_legs:] = self.GHOST.get(of, 0.0)
            width = inputs[wrt].size // len(inputs["rho_mat"])
            v = np.zeros((n_elem, inputs[wrt].size))
            v[:, width * imat : width * (imat + 1)] = factor[:, np.newaxis] / width
            partials["jacket_elem_" + of, wrt] = v

        # Lengths, and mass
        elem = np.arange(n_elem)
        unit = (xyz[self._conn[:, 1]] - xyz[self._conn[:, 0]]) / e["L"][:, np.newaxis]
        dL = np.zeros((n_elem, n, 3))
        dL[elem, self._conn[:, 0]], dL[elem, self._conn[:, 1]] = -unit, unit
        dL = dL.reshape(n_elem, 3 * n)
        mass = {}
        for wrt, rows, cols, val in (("leg_nodes", *self._leg_links), ("bay_nodes", *self._bay_links, bay_values)):
            v = np.zeros((n_elem, inputs[wrt].size))
            np.add.at(v.T, cols, (dL[:, rows] * val).T)
            partials["jacket_elem_L", wrt] = v
            mass[wrt] = (e["A"] * e["rho"])[:-n_legs] @ v[:-n_legs]
        for wrt, member, x in self._sizes:
            rows, cols = self._tubes[member]
            mass[wrt] = np.zeros(inputs[wrt].size)
            np.add.at(mass[wrt], cols, (slopes[x]["A"] * e["rho"] * e["L"])[rows])
        mass["rho_mat"] = np.zeros(inputs["rho_mat"].size)
        mass["rho_mat"][imat] = np.sum((e["A"] * e["L"])[:-n_legs])
        user = inputs["jacket_mass_user"][0] > 0.0
        for wrt, v in mass.items():
            partials["jacket_mass", wrt] = partials["structural_mass", wrt] = 0.0 if user else v
        partials["jacket_mass", "jacket_mass_user"] = partials["structural_mass", "jacket_mass_user"] = float(user)

        model = self.model(inputs, xyz, e)
        states = [model.static(k) for k in range(n_dlc)]
        shapes = self.shapes(model.modes(2 * NFREQ, case=n_dlc - 1))
        # Derivatives of the shapes are the most expensive part, so ask for no more modes than are used
        n_modes = max([NFREQ] + [1 + max(v.mode) for v in shapes.values()])
        n_freq = min(NFREQ, len(model.modes(n_modes, case=n_dlc - 1).freq))
        of = ["case{}.{}".format(k, v) for k in range(n_dlc) for v in ("disp", "reactions", "end_forces")] + ["freq", "mass"]
        links = self.links(model, inputs, imat, slopes, bay_values)
        J = links.jacobian(of + ["shapes"] * bool(shapes), {k: inputs[k].size for k in inputs})
        along = ["tower_" + k for k in ("xyz", "Px", "Py", "Pz")]  # loads along the tower
        for wrt in self._wrt:
            size = inputs[wrt].size
            deflection = np.zeros((n, n_dlc, size))
            # The sum of the reactions is that of the loads and weights, without the rounding errors of the stiff ghost members
            dF = np.zeros((3, n_dlc, size))
            if wrt == self._top + "F":
                dF += np.eye(3 * n_dlc).reshape(dF.shape)
            elif wrt in along:
                for k in range(n_dlc):
                    reactions = J["case{}.reactions".format(k), wrt].reshape(-1, 6, size)[self._leg[:, 0]]
                    dF[:, k, :] = -np.sum(reactions[:, :3], axis=0)
            elif wrt != self._top + "mass":  # its weight is in the loads
                dF[2, :, :] = -gravity * J["mass", wrt]
            partials["jacket_base_F", wrt] = dF.reshape(-1, size)
            for k, static in enumerate(states):
                case = "case{}.".format(k)
                deflection[:, k, :] = lateral_partials(static.disp, J[case + "disp", wrt])[:n]
                reactions = J[case + "reactions", wrt].reshape(-1, 6, size)[self._leg[:, 0]]
                partials["jacket_base_M", wrt][k::n_dlc] = -np.sum(reactions[:, 3:], axis=0)
                for name, (i, sign) in FORCES.items():
                    partials["jacket_" + name, wrt][k::n_dlc] = sign * J[case + "end_forces", wrt][i::12][:n_elem]
            partials["jacket_deflection", wrt] = deflection.reshape(-1, size)
            partials["top_deflection", wrt] = deflection[-1]
            freq = np.zeros((NFREQ, size))
            freq[:n_freq] = J["freq", wrt][:n_freq]
            partials["structural_frequencies", wrt] = freq
            partials["f1", wrt], partials["f2", wrt] = freq[0], freq[1]
            for name, v in shapes.items():
                by_freq, by_shape = v.jacobian(links, J["freq", wrt], wrt)
                partials[name + "_freqs", wrt], partials["tower_" + name + "_modes", wrt] = by_freq, by_shape


class JacketPost(ExplicitComponent):
    """
    This component computes the stress and buckling utilization values
    for the jacket structure based on the loading computed by Frame3DD.
    """

    SECTION = ["jacket_elem_" + k for k in ("L", "D", "t", "A", "Asx", "Iyy", "J0", "E", "G", "sigma_y")]
    LOADS = ["jacket_elem_qdyn"] + ["jacket_" + k for k in ("Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz")]

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        n_dlc = mod_opt["WISDEM"]["n_dlc"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]
        x_mb = mod_opt["WISDEM"]["FixedBottomSE"]["mud_brace"]

        n_elem = 2 * (n_legs * (n_bays + 1)) + 4 * (n_legs * n_bays) + int(x_mb) * n_legs + n_legs

        self.add_input("jacket_elem_L", np.zeros(n_elem), units="m")
        self.add_input("jacket_elem_D", np.zeros(n_elem), units="m")
        self.add_input("jacket_elem_t", np.zeros(n_elem), units="m")
        self.add_input("jacket_elem_A", np.zeros(n_elem), units="m**2")
        self.add_input("jacket_elem_Asx", np.zeros(n_elem), units="m**2")
        self.add_input("jacket_elem_Asy", np.zeros(n_elem), units="m**2")
        self.add_input("jacket_elem_Ixx", np.zeros(n_elem), units="kg*m**2")
        self.add_input("jacket_elem_Iyy", np.zeros(n_elem), units="kg*m**2")
        self.add_input("jacket_elem_J0", np.zeros(n_elem), units="kg*m**2")
        self.add_input("jacket_elem_E", np.zeros(n_elem), units="Pa")
        self.add_input("jacket_elem_G", np.zeros(n_elem), units="Pa")
        self.add_input("jacket_elem_sigma_y", np.zeros(n_elem), units="Pa")
        self.add_input("jacket_elem_qdyn", np.zeros((n_elem, n_dlc)), units="Pa")

        # Processed Frame3DD/OpenFAST outputs
        self.add_input("jacket_Fz", np.ones((n_elem, n_dlc)), units="N")
        self.add_input("jacket_Vx", np.ones((n_elem, n_dlc)), units="N")
        self.add_input("jacket_Vy", np.ones((n_elem, n_dlc)), units="N")
        self.add_input("jacket_Mxx", np.ones((n_elem, n_dlc)), units="N*m")
        self.add_input("jacket_Myy", np.ones((n_elem, n_dlc)), units="N*m")
        self.add_input("jacket_Mzz", np.ones((n_elem, n_dlc)), units="N*m")

        # We don't care about the last n_leg members because they're connected
        # to the ghost node to transmit loads and masses.
        # Thus, the stress and buckling outputs are smaller dimensions
        # than the full n_elem.
        self.add_output("constr_stress", np.ones((n_elem - n_legs, n_dlc)))
        self.add_output("constr_shell_buckling", np.ones((n_elem - n_legs, n_dlc)))
        self.add_output("constr_global_buckling", np.ones((n_elem - n_legs, n_dlc)))

    def _checks(self, inputs):
        """Stress utilization, buckling check, and what it takes: axial force, bending moment, hoop stress and shear stress."""
        opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        d, t, h, Az, Asx, Jz, Iyy, sigy, E, G = (
            inputs["jacket_elem_" + k] for k in ("D", "t", "L", "A", "Asx", "J0", "Iyy", "sigma_y", "E", "G")
        )
        r = 0.5 * d

        # Get loads from Framee3dd/OpenFAST
        Fz, Vx, Vy, Mxx, Myy, Mzz = (inputs["jacket_" + k] for k in ("Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz"))
        M = np.sqrt(Mxx**2 + Myy**2)
        V = np.sqrt(Vx**2 + Vy**2)

        # See http://svn.code.sourceforge.net/p/frame3dd/code/trunk/doc/Frame3DD-manual.html#structuralmodeling
        axial_stress = np.abs(Fz) / Az[:, np.newaxis] + M * (r / Iyy)[:, np.newaxis]
        shear_stress = np.abs(Mzz) * (r / Jz)[:, np.newaxis] + V / Asx[:, np.newaxis]
        hoop_stress = -inputs["jacket_elem_qdyn"] * ((r - 0.5 * t) / t)[:, np.newaxis]  # util_con.hoopStress(d, t, qdyn)
        stress = util_con.TubevonMisesStressUtilization(
            axial_stress, hoop_stress, shear_stress, opt["gamma_f"] * opt["gamma_m"] * opt["gamma_n"], sigy.reshape((-1, 1))
        )

        # Use DNV-GL CP202 Method
        check = util_dnvgl.CylinderBuckling(h, d, t, E=E, G=G, sigma_y=sigy, gamma=opt["gamma_f"] * opt["gamma_b"])
        return stress, check, (Fz, M, hoop_stress, shear_stress)

    def compute(self, inputs, outputs):
        n_legs = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]["n_legs"]
        stress, check, loads = self._checks(inputs)
        outputs["constr_stress"] = stress[:-n_legs]
        for k in range(stress.shape[1]):
            results = check.run_buckling_checks(*(v[:, k] for v in loads))
            outputs["constr_shell_buckling"][:, k] = results["Shell"][:-n_legs]
            outputs["constr_global_buckling"][:, k] = results["Global"][:-n_legs]

    def setup_partials(self):
        opt = self.options["modeling_options"]["WISDEM"]
        n_dlc, n_legs = opt["n_dlc"], opt["FixedBottomSE"]["n_legs"]
        n_elem = self._var_rel2meta["jacket_elem_L"]["shape"][0]
        # Stress and shell buckling of an element depend on this element only.  Global buckling also depends on the length and
        # critical stress of all elements, but only in the same load case
        own, case = np.arange((n_elem - n_legs) * n_dlc), np.arange(n_dlc)
        elem = np.arange(n_elem)[:, np.newaxis]
        rows, cols = np.broadcast_arrays(n_dlc * elem[: n_elem - n_legs, :, np.newaxis] + case, n_dlc * elem + case)
        prefix = lambda names: ["jacket_elem_" + k for k in names]
        stress, shell = prefix(["D", "t", "A", "Asx", "Iyy", "J0", "sigma_y"]), prefix(["L", "D", "t", "Asx", "J0", "E", "G", "sigma_y"])
        self._pairs = {"constr_stress": stress + self.LOADS, "constr_shell_buckling": shell + self.LOADS}
        for of, wrt in self._pairs.items():
            self.declare_partials(of, [k for k in wrt if k in self.SECTION], rows=own, cols=own // n_dlc)
            self.declare_partials(of, self.LOADS, rows=own, cols=own)
        self.declare_partials("constr_global_buckling", shell)
        self.declare_partials("constr_global_buckling", self.LOADS, rows=rows.ravel(), cols=cols.ravel())

    def _critical_stress(self, check, sigma_m, hoop, shear):
        """The critical stress for the check of global buckling, and how it depends on the elements.

        It is the mean of the limits of all elements.  Each limit solves utilization_shell(limit, *means) = 1 with the properties of
        the element, and with the means of the bending, hoop and shear stresses over all elements.

        Returns
        -------
        fak : float
        means, limits : the three means, and the array of limits
        by_util, by_mean : derivatives of fak with respect to the shell utilizations at the limits, and to the means.  None if fak
            is at its lower bound, which only depends on the yield stress.
        """
        means = np.array([np.mean(v) for v in (sigma_m, hoop, shear)])
        limits = check.axial_limit(*means)
        fak = check.mean_limit(limits)
        if np.mean(np.abs(limits)) <= 0.01 * np.mean(check.sigma_y):
            return fak, means, limits, None, None
        util = lambda u, m: check.utilization_shell(u, *m)
        solved = (limits != 0.0) & (np.abs(util(limits, means) - 1.0) < 1e-6)
        slope = np.where(solved, np.imag(util(limits + 1j * STEP, means)) / STEP, 1.0)
        by_util = np.where(solved, -np.sign(limits) / slope, 0.0) / limits.size
        by_mean = [np.sum(by_util * np.imag(util(limits, means + 1j * STEP * e))) / STEP for e in np.eye(3)]
        return fak, means, limits, by_util, by_mean

    def compute_partials(self, inputs, partials):
        n_legs = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]["n_legs"]
        x = {k: np.array(inputs[k]) for k in self.SECTION + self.LOADS}
        _, check, loads = self._checks(x)
        n_elem, n_dlc = loads[0].shape
        n_out = n_elem - n_legs
        slope = lambda y: np.imag(y) / STEP
        length = check.length

        def stresses(check, loads, k):  # axial, bending, hoop and shear
            Fz, M, hoop, shear = (v[:, k] for v in loads)
            return *check.axial_stresses(Fz, M), hoop, shear

        cases = []
        for k in range(n_dlc):
            sigma = stresses(check, loads, k)
            critical = fak, *_ = self._critical_stress(check, *sigma[1:])
            by_fak = slope(check.utilization_global(*sigma[:2], fak + 1j * STEP))
            check.length = length + 1j * STEP
            by_length = slope(check.utilization_global(*sigma[:2], fak))
            check.length = length
            cases.append((critical, by_fak, by_length))

        # A small change of an input at all elements together gives the derivatives of each element with respect to its own
        # values, if the critical stress and the length of all elements stay the same.  The effect of these two comes on top
        for wrt in self.SECTION + self.LOADS:
            stress, moved, loads = self._checks({**x, wrt: x[wrt] + 1j * STEP})
            moved.length = length
            shell, dglobal = np.zeros((n_out, n_dlc)), np.zeros((n_out, n_elem, n_dlc))
            for k, ((fak, means, limits, by_util, by_mean), by_fak, by_length) in enumerate(cases):
                sigma = stresses(moved, loads, k)
                shell[:, k] = slope(moved.utilization_shell(*sigma))[:n_out]
                if by_util is None:
                    dfak = 0.01 * slope(moved.sigma_y) / n_elem
                else:
                    dfak = by_util * slope(moved.utilization_shell(limits, *means))
                    dfak = dfak + sum(d * slope(v) for d, v in zip(by_mean, sigma[1:])) / n_elem
                dglobal[:, :, k] = np.outer(by_fak[:n_out], dfak)
                if wrt == "jacket_elem_L":
                    dglobal[:, :, k] += by_length[:n_out, np.newaxis]
                dglobal[np.arange(n_out), np.arange(n_out), k] += slope(moved.utilization_global(*sigma[:2], fak))[:n_out]
            if wrt in self._pairs["constr_stress"]:
                partials["constr_stress", wrt] = slope(stress)[:n_out].ravel()
            if wrt in self._pairs["constr_shell_buckling"]:
                partials["constr_shell_buckling", wrt] = shell.ravel()
                sparse = wrt in self.LOADS
                partials["constr_global_buckling", wrt] = (
                    dglobal.ravel() if sparse else dglobal.transpose(0, 2, 1).reshape(-1, n_elem)
                )


class JacketCost(ExplicitComponent):
    """
    Compute the jacket costs using textbook relations, much like the monopile calcs.

    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        mod_opt = self.options["modeling_options"]
        n_legs = mod_opt["WISDEM"]["FixedBottomSE"]["n_legs"]
        n_bays = mod_opt["WISDEM"]["FixedBottomSE"]["n_bays"]
        x_mb = mod_opt["WISDEM"]["FixedBottomSE"]["mud_brace"]
        n_mat = mod_opt["materials"]["n_mat"]
        n_node = 3 * n_legs * (n_bays + 1) + 1
        n_elem = 2 * (n_legs * (n_bays + 1)) + 4 * (n_legs * n_bays) + int(x_mb) * n_legs + n_legs

        self.add_input("leg_nodes", val=np.zeros((n_legs, n_bays + 2, 3)), units="m")

        self.add_discrete_input("material_names", val=n_mat * [""])
        self.add_input("unit_cost_mat", val=np.zeros(n_mat), units="USD/kg")
        self.add_input("labor_cost_rate", 0.0, units="USD/min")
        self.add_input("painting_cost_rate", 0.0, units="USD/m/m")

        self.add_input("jacket_nodes", np.zeros((n_node, 3)), units="m")
        self.add_input("jacket_elem_N", np.zeros((n_elem, 2)))
        self.add_input("jacket_elem_L", np.zeros(n_elem), units="m")
        self.add_input("jacket_elem_D", np.zeros(n_elem), units="m")
        self.add_input("jacket_elem_t", np.zeros(n_elem), units="m")
        self.add_input("jacket_mass", 0.0, units="kg")

        self.add_input("tower_cost", val=0.0, units="USD")
        self.add_input("transition_piece_cost", 0.0, units="USD")

        self.add_output("labor_hours", 0.0, units="h")
        self.add_output("jacket_cost", 0.0, units="USD")
        self.add_output("structural_cost", val=0.0, units="USD")

    THETA = 3  # manufacturing difficulty factor
    E_COST = 0.064 * 15.9  # Industrial electricity rate $/kWh, times electricity usage kWh/kg for steel
    # https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a; 26.9 kWh/kg for stainless steel
    PAINT = 2 * np.pi  # area painted per diameter and length: difficulty factor times pi
    CAPITAL = 1.0 / (1.0 - 0.118)  # with the capital cost share from BLS MFP by NAICS

    def _angles(self, inputs):
        """Leg that each element meets or -1, the cosine of the angle between them, the vectors along elements and legs, and
        whether the element is part of a leg."""
        n_legs = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]["n_legs"]
        leg_nodes, xyz = inputs["leg_nodes"], inputs["jacket_nodes"]
        connect_mat = np.int_(np.real(inputs["jacket_elem_N"][:-n_legs, :]))
        start = xyz[connect_mat[:, 0], :]
        edge_vec = start - xyz[connect_mat[:, 1], :]
        leg_vec = leg_nodes[:, -1, :] - leg_nodes[:, 0, :]
        leg_L = np.linalg.norm(leg_vec, axis=1)

        # Get the angle of intersection between all edges (as vectors) and all legs (as vectors)
        cosine = np.dot(edge_vec, leg_vec.T) / np.outer(inputs["jacket_elem_L"][:-n_legs], leg_L)
        # If angle of intersection is close to 0 or 180, the edge is part of a leg
        is_leg = np.any(np.abs(np.real(cosine)) > np.cos(np.deg2rad(5)), axis=1)

        # Now determine which angle to use based on which leg a given edge node is on
        meets = np.full(len(edge_vec), -1)
        for k in range(n_legs):
            sec1 = np.linalg.norm(leg_nodes[k, -1, :] - start, axis=1)
            sec2 = np.linalg.norm(start - leg_nodes[k, 0, :], axis=1)
            meets[np.real(np.abs(leg_L[k] - sec1 - sec2)) < 1e-2 * np.real(leg_L[k])] = k
        cosine = np.where(meets >= 0, cosine[np.arange(len(meets)), meets], 0.0)
        return meets, np.minimum(np.maximum(cosine, -1.0), 1.0), edge_vec, leg_vec, is_leg

    def _labor(self, D, t, angle, n_pieces, m_total):
        """Minutes to cut and weld tubes, from "Optimum Design of Steel Structures" by Farkas and Jarmai."""
        weld_L = 2 * np.pi * D / np.sin(angle)  # Multiply by 2 for both ends
        t_cut = 2 * manu.steel_tube_cutgrind_time(self.THETA, 0.5 * D, t, angle)  # Multiply by 2 for both ends
        return t_cut + manu.steel_tube_welding_time(self.THETA, n_pieces, m_total, weld_L, t)

    def _tubes(self, inputs):
        """Arguments of _labor, and the results of _angles.  Ignores the ghost members."""
        n_legs = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]["n_legs"]
        geometry = _, cosine, _, _, is_leg = self._angles(inputs)
        angle = np.arccos(cosine)
        angle = np.minimum(angle, np.pi - angle) + 1e-8
        D = np.where(is_leg, 0.0, inputs["jacket_elem_D"][:-n_legs])  # No time for leg elements since single piece
        n_pieces = np.count_nonzero(np.real(D) == 0.0)
        return (D, inputs["jacket_elem_t"][:-n_legs], angle, n_pieces, inputs["jacket_mass"][0]), geometry

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        imat = discrete_inputs["material_names"].index(opt["material"])
        tubes, _ = self._tubes(inputs)
        D, m_total = tubes[0], inputs["jacket_mass"]
        t_manufacture = self._labor(*tubes)
        outputs["labor_hours"] = t_manufacture / 60.0

        K_f = inputs["labor_cost_rate"] * t_manufacture
        K_p = inputs["painting_cost_rate"] * self.PAINT * np.sum(D * inputs["jacket_elem_L"][: D.size])
        # Material cost with waste fraction, but without outfitting, and electricity
        K_m = 1.21 * inputs["unit_cost_mat"][imat] * m_total
        K_e = self.E_COST * m_total

        outputs["jacket_cost"] = self.CAPITAL * (K_m + K_e + K_p + K_f) + inputs["transition_piece_cost"]
        outputs["structural_cost"] = outputs["jacket_cost"] + inputs["tower_cost"]

    def setup_partials(self):
        tubes = ["leg_nodes", "jacket_nodes", "jacket_elem_L", "jacket_elem_D", "jacket_elem_t", "jacket_mass"]
        self.declare_partials("labor_hours", tubes)
        costs = ["jacket_cost", "structural_cost"]
        self.declare_partials(costs, tubes + ["unit_cost_mat", "labor_cost_rate", "painting_cost_rate"])
        self.declare_partials(costs, "transition_piece_cost", val=1.0)
        self.declare_partials("structural_cost", "tower_cost", val=1.0)

    def compute_partials(self, inputs, partials, discrete_inputs):
        opt = self.options["modeling_options"]["WISDEM"]["FixedBottomSE"]
        imat = discrete_inputs["material_names"].index(opt["material"])
        tubes, (meets, cosine, edge_vec, leg_vec, is_leg) = self._tubes(inputs)
        D, t, angle, n_pieces, m_total = tubes
        n = D.size
        L = inputs["jacket_elem_L"][:n]

        # Labor of each tube, which only depends on its own diameter, thickness and angle
        slope = lambda *args: np.imag(self._labor(*args)) / STEP
        h = 1j * STEP
        by_D, by_t, by_angle = np.zeros((3, n))
        for i in np.flatnonzero(~is_leg):
            by_D[i] = slope(D[i] + h, t[i], angle[i], 0, 0.0)
            by_t[i] = slope(D[i], t[i] + h, angle[i], 0, 0.0)
            by_angle[i] = slope(D[i], t[i], angle[i] + h, 0, 0.0)
        labor = {k: np.zeros(inputs[k].shape) for k in ("leg_nodes", "jacket_nodes", "jacket_elem_L", "jacket_elem_D", "jacket_elem_t")}
        labor["jacket_elem_D"][:n], labor["jacket_elem_t"][:n] = by_D, by_t
        labor["jacket_mass"] = slope(D, t, angle, n_pieces, m_total + h)

        # Angles between the tubes and the legs.  The smaller one of the two counts, which has a positive cosine
        i = np.flatnonzero((meets >= 0) & ~is_leg)
        k, c = meets[i], cosine[i]
        by_cosine = -by_angle[i] * np.sign(c) / np.sqrt(1.0 - c**2)
        leg_L = np.sqrt(np.sum(leg_vec[k] ** 2, axis=1))
        by_edge = (by_cosine / (L[i] * leg_L))[:, np.newaxis] * leg_vec[k]
        by_leg = by_cosine[:, np.newaxis] * (edge_vec[i] / (L[i] * leg_L)[:, np.newaxis] - (c / leg_L**2)[:, np.newaxis] * leg_vec[k])
        ends = np.int_(inputs["jacket_elem_N"][i])
        np.add.at(labor["jacket_nodes"], ends[:, 0], by_edge)
        np.add.at(labor["jacket_nodes"], ends[:, 1], -by_edge)
        np.add.at(labor["leg_nodes"], (k, -1), by_leg)
        np.add.at(labor["leg_nodes"], (k, 0), -by_leg)
        labor["jacket_elem_L"][i] = -by_cosine * c / L[i]

        rate, paint = inputs["labor_cost_rate"][0], inputs["painting_cost_rate"][0] * self.PAINT
        cost = {wrt: rate * v for wrt, v in labor.items()}
        cost["jacket_elem_D"][:n] += paint * L * ~is_leg
        cost["jacket_elem_L"][:n] += paint * D
        cost["jacket_mass"] = cost["jacket_mass"] + 1.21 * inputs["unit_cost_mat"][imat] + self.E_COST
        cost["unit_cost_mat"] = np.zeros(inputs["unit_cost_mat"].size)
        cost["unit_cost_mat"][imat] = 1.21 * m_total
        cost["labor_cost_rate"] = self._labor(*tubes)
        cost["painting_cost_rate"] = self.PAINT * np.sum(D * L)
        for wrt, v in labor.items():
            partials["labor_hours", wrt] = np.reshape(v, (1, -1)) / 60.0
        for wrt, v in cost.items():
            partials["jacket_cost", wrt] = partials["structural_cost", wrt] = self.CAPITAL * np.reshape(v, (1, -1))


# Assemble the system together in an OpenMDAO Group
class JacketSEProp(om.Group):
    """
    Group to contain all subsystems needed for jacket analysis and design.
    Can be used as a standalone or within the larger WISDEM stack.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem("pre", PreDiscretization(), promotes=["*"])
        self.add_subsystem("nodes", ComputeJacketNodes(modeling_options=modeling_options), promotes=["*"])


class JacketSEPerf(om.Group):
    """
    Group to contain all subsystems needed for jacket analysis and design.
    Can be used as a standalone or within the larger WISDEM stack.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem("frame3dd", ComputeFrame3DD(modeling_options=modeling_options), promotes=["*"])
        self.add_subsystem("post", JacketPost(modeling_options=modeling_options), promotes=["*"])
        self.add_subsystem("cost", JacketCost(modeling_options=modeling_options), promotes=["*"])


class JacketSE(om.Group):
    """
    Group to contain all subsystems needed for jacket analysis and design.
    Can be used as a standalone or within the larger WISDEM stack.
    """

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]

        self.add_subsystem("prop", JacketSEProp(modeling_options=modeling_options), promotes=["*"])
        self.add_subsystem("perf", JacketSEPerf(modeling_options=modeling_options), promotes=["*"])

