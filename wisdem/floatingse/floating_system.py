import wisdem.commonse.cnumpy as np
import openmdao.api as om
import scipy.sparse as sparse
import logging

import wisdem.commonse.utilities as util
from wisdem.commonse import gravity
from wisdem.commonse.cylinder_member import NULL, get_nmax
from wisdem.commonse.component import STEP, ExplicitComponent

EPS = 1e-6

logger = logging.getLogger("wisdem/weis")


class NumberedComponent(ExplicitComponent):
    """Component with arrays for all nodes or elements of the platform, which are filled from the front and end with NULL.

    The numbers of the nodes and elements follow from the geometry and can change during an optimization, while the rows
    and cols of declare_partials are fixed at setup.  Partials that are declared as a CSR matrix take a new matrix at every
    point, also with entries at other positions, so that they are sparse and right for every numbering.
    """

    def _size(self, name):
        return int(np.prod(self._var_rel2meta[name]["shape"]))

    def declare_numbered(self, of, wrt):
        """Declare partials that set_numbered fills."""
        self._numbered = getattr(self, "_numbered", {})
        for o in [of] if isinstance(of, str) else of:
            for w in [wrt] if isinstance(wrt, str) else wrt:
                self._numbered[o, w] = shape = (self._size(o), self._size(w))
                # OpenMDAO does not accept partials without any entry here
                self.declare_partials(o, w, val=sparse.csr_matrix(([1.0], ([0], [0])), shape=shape))

    def set_numbered(self, partials, entries):
        """Fill all partials from declare_numbered.

        entries has lists of (rows, cols, values) for each pair, which are broadcast.  Entries at the same place add up.
        """
        for pair, shape in self._numbered.items():
            parts = [[v.ravel() for v in np.broadcast_arrays(*p)] for p in entries.pop(pair, [])]
            if parts:
                rows, cols, values = (np.concatenate(v) for v in zip(*parts))
                partials[pair] = sparse.csr_matrix((values.astype(float), (rows, cols)), shape=shape)
            else:
                partials[pair] = sparse.csr_matrix(shape)
        if entries:
            raise KeyError("partials that were not declared: {}".format(sorted(entries)))


def platform_sizes(opt):
    """Sizes of the arrays for the nodes of each member, and for all nodes and all elements of the platform.

    They follow from the numbers in the modeling options and are enough for every design.  The arrays end with NULL.
    """
    members = opt["floating"]["members"]
    n_refine = opt["WISDEM"]["FloatingSE"].get("n_refine", 2)
    sizes = [get_nmax(members, k, nref=n_refine) for k in range(members["n_members"])]
    return sizes, sum(n - 1 for n in sizes) + 1, sum(n - 2 for n in sizes) + 1


class Entries(dict):
    """Entries of partials for NumberedComponent.set_numbered."""

    def add(self, of, wrt, rows, cols, values=1.0):
        self.setdefault((of, wrt), []).append((rows, cols, values))


def member_names(opt):
    """Names of the members as they are used in the inputs."""
    return [f"member{k}_{name}" for k, name in enumerate(opt["floating"]["members"]["name"])]


def parallel_axis(R):
    """Inertia of a unit mass at R, as [xx yy zz xy xz yz], and its derivatives with respect to R."""
    x, y, z = R
    P = np.array([y**2 + z**2, x**2 + z**2, x**2 + y**2, -x * y, -x * z, -y * z])
    dP = np.array([[0, 2 * y, 2 * z], [2 * x, 0, 2 * z], [2 * x, 2 * y, 0], [-y, -x, 0], [-z, 0, -x], [0, -z, -y]])
    return P, dP


def rotated_inertia(I, vec):
    """Inertia [xx yy zz xy xz yz] of a member along vec in global directions, and its derivatives with respect to I and vec."""
    unit_z, h = np.array([0.0, 0.0, 1.0]), 1e-30
    T = util.rotate_align_vectors(vec, unit_z)  # from global to member axes
    dI = np.stack([util.unassembleI(T.T @ util.assembleI(e) @ T) for e in np.eye(6)], axis=1)
    dvec = np.zeros((6, 3))
    for k, e in enumerate(np.eye(3)):
        dT = np.imag(util.rotate_align_vectors(vec + 1j * h * e, unit_z)) / h
        half = dT.T @ util.assembleI(I) @ T
        dvec[:, k] = util.unassembleI(half + half.T)
    return dI @ I, dI, dvec


def buoyancy_node(xyz, cb):
    """The segment of a member that has the center of buoyancy, and the share of the force on its second node.

    With shares for both nodes the force and its moments are those of a force at the center of buoyancy.
    """
    axis = xyz[-1] - xyz[0]
    s = (xyz - xyz[0]) @ axis
    at = np.dot(cb - xyz[0], axis)
    i = int(np.clip(np.searchsorted(np.real(s), np.real(at), side="right") - 1, 0, len(s) - 2))
    return i, (at - s[i]) / (s[i + 1] - s[i])


class PlatformFrame(NumberedComponent):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        n_member = opt["floating"]["members"]["n_members"]
        self.shape = opt["floating"]["members"]["outer_shape"]
        sizes, self.n_node, self.n_elem = platform_sizes(opt)

        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            self.add_input(f"member{k}_{kname}:nodes_xyz", NULL * np.ones((sizes[k], 3)), units="m")
            self.add_input(f"member{k}_{kname}:nodes_r", NULL * np.ones(sizes[k]), units="m")
            if self.shape[k] == "circular":
                self.add_input(f"member{k}_{kname}:section_D", NULL * np.ones(sizes[k]), units="m")
            elif self.shape[k] == "rectangular":
                self.add_input(f"member{k}_{kname}:section_a", NULL * np.ones(sizes[k]), units="m")
                self.add_input(f"member{k}_{kname}:section_b", NULL * np.ones(sizes[k]), units="m")
            self.add_input(f"member{k}_{kname}:Iwaterx", 0.0, units="m**4")
            self.add_input(f"member{k}_{kname}:Iwatery", 0.0, units="m**4")
            self.add_input(f"member{k}_{kname}:section_t", NULL * np.ones(sizes[k]), units="m")
            self.add_input(f"member{k}_{kname}:section_A", NULL * np.ones(sizes[k]), units="m**2")
            self.add_input(f"member{k}_{kname}:section_Asx", NULL * np.ones(sizes[k]), units="m**2")
            self.add_input(f"member{k}_{kname}:section_Asy", NULL * np.ones(sizes[k]), units="m**2")
            self.add_input(f"member{k}_{kname}:section_Ixx", NULL * np.ones(sizes[k]), units="kg*m**2")
            self.add_input(f"member{k}_{kname}:section_Iyy", NULL * np.ones(sizes[k]), units="kg*m**2")
            self.add_input(f"member{k}_{kname}:section_J0", NULL * np.ones(sizes[k]), units="kg*m**2")
            self.add_input(f"member{k}_{kname}:section_rho", NULL * np.ones(sizes[k]), units="kg/m**3")
            self.add_input(f"member{k}_{kname}:section_E", NULL * np.ones(sizes[k]), units="Pa")
            self.add_input(f"member{k}_{kname}:section_G", NULL * np.ones(sizes[k]), units="Pa")
            self.add_input(f"member{k}_{kname}:section_TorsC", NULL * np.ones(sizes[k]), units="m**3")
            self.add_input(f"member{k}_{kname}:section_sigma_y", NULL * np.ones(sizes[k]), units="Pa")
            self.add_input(f"member{k}_{kname}:section_L_bay", NULL * np.ones(sizes[k]), units="m")
            self.add_input(f"member{k}_{kname}:buoyancy_force", 0.0, units="N")
            self.add_input(f"member{k}_{kname}:displacement", 0.0, units="m**3")
            self.add_input(f"member{k}_{kname}:center_of_buoyancy", np.zeros(3), units="m")
            self.add_input(f"member{k}_{kname}:center_of_mass", np.zeros(3), units="m")
            self.add_input(f"member{k}_{kname}:ballast_mass", 0.0, units="kg")
            self.add_input(f"member{k}_{kname}:total_mass", 0.0, units="kg")
            self.add_input(f"member{k}_{kname}:total_cost", 0.0, units="USD")
            self.add_input(f"member{k}_{kname}:I_total", np.zeros(6), units="kg*m**2")
            self.add_input(f"member{k}_{kname}:Awater", 0.0, units="m**2")
            self.add_input(f"member{k}_{kname}:added_mass", np.zeros((6, 6)), units="kg")
            self.add_input(f"member{k}_{kname}:waterline_centroid", np.zeros(2), units="m")
            self.add_input(f"member{k}_{kname}:variable_ballast_capacity", val=0.0, units="m**3")

        self.add_input("transition_node", np.zeros(3), units="m")
        self.add_input("transition_piece_mass", 0.0, units="kg")
        self.add_input("transition_piece_cost", 0.0, units="USD")

        # Rigid bodies
        for k in range(opt['floating']['rigid_bodies']['n_bodies']):
            self.add_input(f"rigid_body_{k}_node", val=np.zeros(3), units="m", desc=f"location of rigid body {k}")
            self.add_input(f"rigid_body_{k}_mass", val=0.0, units="kg", desc=f"point mass of rigid body {k}")
            self.add_input(f"rigid_body_{k}_inertia", val=np.zeros(3), units="kg*m**2", desc=f"inertia of rigid body {k}")

        self.add_output("transition_piece_I", np.zeros(6), units="kg*m**2")

        self.add_output("platform_nodes", NULL * np.ones((self.n_node, 3)), units="m")
        self.add_output("platform_Fnode", NULL * np.ones((self.n_node, 3)), units="N")
        self.add_output(
            "platform_waterplane_node", NULL * np.ones((self.n_node, 3)),
            desc="Area (m**2) and own second moments about x and y (m**4) of the waterplanes, at the nodes with buoyancy",
        )  # fmt: skip
        self.add_output("platform_Rnode", NULL * np.ones(self.n_node), units="m")
        self.add_output("platform_elem_n1", NULL * np.ones(self.n_elem, dtype=np.int_))
        self.add_output("platform_elem_n2", NULL * np.ones(self.n_elem, dtype=np.int_))
        self.add_output("platform_elem_L", NULL * np.ones(self.n_elem), units="m")
        self.add_output("platform_elem_D", NULL * np.ones(self.n_elem), units="m") # elem_D, a, b are added for both circular and rectangular
        self.add_output("platform_elem_a", NULL * np.ones(self.n_elem), units="m") # zeros when not the corresponding type
        self.add_output("platform_elem_b", NULL * np.ones(self.n_elem), units="m")
        self.add_output("platform_elem_t", NULL * np.ones(self.n_elem), units="m")
        self.add_output("platform_elem_A", NULL * np.ones(self.n_elem), units="m**2")
        self.add_output("platform_elem_Asx", NULL * np.ones(self.n_elem), units="m**2")
        self.add_output("platform_elem_Asy", NULL * np.ones(self.n_elem), units="m**2")
        self.add_output("platform_elem_Ixx", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_output("platform_elem_Iyy", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_output("platform_elem_J0", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_output("platform_elem_rho", NULL * np.ones(self.n_elem), units="kg/m**3")
        self.add_output("platform_elem_E", NULL * np.ones(self.n_elem), units="Pa")
        self.add_output("platform_elem_G", NULL * np.ones(self.n_elem), units="Pa")
        self.add_output("platform_elem_TorsC", NULL * np.ones(self.n_elem), units="m**3")
        self.add_output("platform_elem_sigma_y", NULL * np.ones(self.n_elem), units="Pa")
        self.add_output("platform_elem_L_bay", NULL * np.ones(self.n_elem), units="m")  # between ring stiffeners
        self.add_discrete_output("platform_elem_memid", [-1] * self.n_elem)
        self.add_discrete_output("platform_elem_k_buckling", [2.0] * self.n_elem)
        self.add_output("platform_displacement", 0.0, units="m**3")
        self.add_output("platform_center_of_buoyancy", np.zeros(3), units="m")
        self.add_output("platform_hull_center_of_mass", np.zeros(3), units="m")
        self.add_output("platform_centroid", np.zeros(3), units="m")
        self.add_output("platform_ballast_mass", 0.0, units="kg")
        self.add_output("platform_hull_mass", 0.0, units="kg")
        self.add_output("platform_I_hull", np.zeros(6), units="kg*m**2")
        self.add_output("platform_cost", 0.0, units="USD")
        self.add_output("platform_Awater", 0.0, units="m**2")
        # self.add_output("platform_Iwater", 0.0, units="m**4")
        self.add_output("platform_Iwaterx", 0.0, units="m**4")
        self.add_output("platform_Iwatery", 0.0, units="m**4")
        self.add_output(
            "platform_waterplane", np.zeros(6),
            desc="Integrals of 1, x, y, x*x, y*y and x*y over the waterplane, with x and y from the origin (m**2 to m**4)",
        )  # fmt: skip
        self.add_output("platform_added_mass", np.zeros((6, 6)), units="kg", desc="For motions of the origin")
        self.add_output("platform_variable_capacity", np.zeros(n_member), units="m**3")

        self.node_mem2glob = {}

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Seems like we have to run this each time as numbering can change during optimization
        self.node_mem2glob = {}
        self.set_connectivity(inputs, outputs)

        self.set_node_props(inputs, outputs)
        self.set_element_props(inputs, outputs, discrete_inputs, discrete_outputs)

    def numbering(self, inputs):
        """Numbers of the nodes in the platform, where nodes of several members at the same place become one.

        Returns
        -------
        xyz : array[n, 3], nodes of all members one after the other
        first : for each node of the platform, the row in xyz that it is taken from
        number : for each row in xyz, the node of the platform
        start : first row in xyz of each member, and n
        """
        xyz = [inputs[f"{name}:nodes_xyz"] for name in member_names(self.options["options"])]
        xyz = [x[: np.where(x[:, 0] == NULL)[0][0], :] for x in xyz]
        start = np.cumsum([0] + [len(x) for x in xyz])
        xyz = np.concatenate(xyz)
        _, first, number = np.unique(np.round(xyz, 8), axis=0, return_index=True, return_inverse=True)
        return xyz, first, number.ravel(), start

    def set_connectivity(self, inputs, outputs):
        nodes_temp, idx, inv, start = self.numbering(inputs)
        for k in range(len(start) - 1):
            for ii in range(start[k + 1] - start[k]):
                self.node_mem2glob[(k, ii)] = inv[start[k] + ii]
        elem_n1 = np.concatenate([np.arange(i, j - 1) for i, j in zip(start[:-1], start[1:])])
        elem_n2 = elem_n1 + 1

        nodes = nodes_temp[idx, :]
        nnode = nodes.shape[0]
        outputs["platform_nodes"] = NULL * np.ones((self.n_node, 3))
        outputs["platform_nodes"][:nnode, :] = nodes
        outputs["platform_centroid"] = nodes.mean(axis=0)

        # Use mapping to set references to node joints
        nelem = elem_n1.size
        outputs["platform_elem_n1"] = NULL * np.ones(self.n_elem, dtype=np.int_)
        outputs["platform_elem_n2"] = NULL * np.ones(self.n_elem, dtype=np.int_)
        outputs["platform_elem_L"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_n1"][:nelem] = idx1 = np.int_(inv[elem_n1])
        outputs["platform_elem_n2"][:nelem] = idx2 = np.int_(inv[elem_n2])
        outputs["platform_elem_L"][:nelem] = np.sqrt(np.sum((nodes[idx2, :] - nodes[idx1, :]) ** 2, axis=1))

    def set_node_props(self, inputs, outputs):
        # Load in number of members
        opt = self.options["options"]
        n_member = opt["floating"]["members"]["n_members"]

        # Number of valid nodes
        node_platform = outputs["platform_nodes"]
        nnode = np.where(node_platform[:, 0] == NULL)[0][0]
        node_platform = node_platform[:nnode, :]

        # Find greatest radius of all members at node intersections
        Rnode = np.zeros(nnode)
        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            irnode = inputs[f"member{k}_{kname}:nodes_r"]
            n = np.where(irnode == NULL)[0][0]
            for ii in range(n):
                iglob = self.node_mem2glob[(k, ii)]
                Rnode[iglob] = np.maximum(Rnode[iglob], irnode[ii])

        # Find forces on nodes
        Fnode, waterplane = np.zeros((nnode, 3)), np.zeros((nnode, 3))
        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            xyz = inputs[f"member{k}_{kname}:nodes_xyz"]
            xyz = xyz[: np.where(xyz[:, 0] == NULL)[0][0], :]
            i, w = buoyancy_node(xyz, inputs[f"member{k}_{kname}:center_of_buoyancy"])
            if inputs[f"member{k}_{kname}:displacement"][0] == 0.0:  # in the air
                w = 0.0
            for ii, share in ((i, 1.0 - w), (i + 1, w)):
                iglob = self.node_mem2glob[(k, ii)]
                Fnode[iglob, 2] += share * inputs[f"member{k}_{kname}:buoyancy_force"][0]
                for j, name in enumerate(("Awater", "Iwaterx", "Iwatery")):
                    waterplane[iglob, j] += share * inputs[f"member{k}_{kname}:{name}"][0]

        # Get transition piece inertial properties
        itrans_platform = util.closest_node(node_platform, inputs["transition_node"])
        m_trans = np.scalar(inputs["transition_piece_mass"][0])
        r_trans = Rnode[itrans_platform]
        I_trans = m_trans * r_trans**2.0 * np.r_[0.5, 0.5, 1.0, np.zeros(3)]
        outputs["transition_piece_I"] = I_trans

        # Store outputs
        outputs["platform_Rnode"] = NULL * np.ones(self.n_node)
        outputs["platform_Rnode"][:nnode] = Rnode
        outputs["platform_Fnode"] = NULL * np.ones((self.n_node, 3))
        outputs["platform_Fnode"][:nnode, :] = Fnode
        outputs["platform_waterplane_node"] = NULL * np.ones((self.n_node, 3))
        outputs["platform_waterplane_node"][:nnode, :] = waterplane

    def set_element_props(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Load in number of members
        opt = self.options["options"]
        n_member = opt["floating"]["members"]["n_members"]
        self.shape = opt["floating"]["members"]["outer_shape"]

        # Initialize running lists across all members
        elem_D = np.array([])
        elem_a = np.array([])
        elem_b = np.array([])
        elem_t = np.array([])
        elem_A = np.array([])
        elem_Asx = np.array([])
        elem_Asy = np.array([])
        elem_Ixx = np.array([])
        elem_Iyy = np.array([])
        elem_J0 = np.array([])
        elem_rho = np.array([])
        elem_E = np.array([])
        elem_G = np.array([])
        elem_TorsC = np.array([])
        elem_sigy = np.array([])
        elem_L_bay = np.array([])
        elem_memid = np.array([], dtype=np.int_)

        mass = 0.0
        m_ball = 0.0
        cost = 0.0
        volume = 0.0
        waterplane = np.zeros(6)
        cg_plat = np.zeros(3)
        cb_plat = np.zeros(3)
        variable_capacity = np.zeros(n_member)

        # Append all member data
        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            n = np.where(inputs[f"member{k}_{kname}:section_A"] == NULL)[0][0]
            if self.shape[k] == "circular":
                elem_D = np.append(elem_D, inputs[f"member{k}_{kname}:section_D"][:n])
                elem_a = np.append(elem_a, np.zeros(n))
                elem_b = np.append(elem_b, np.zeros(n))
            elif self.shape[k] == "rectangular":
                elem_D = np.append(elem_D, np.zeros(n))
                elem_a = np.append(elem_a, inputs[f"member{k}_{kname}:section_a"][:n])
                elem_b = np.append(elem_b, inputs[f"member{k}_{kname}:section_b"][:n])
            elem_t = np.append(elem_t, inputs[f"member{k}_{kname}:section_t"][:n])
            elem_A = np.append(elem_A, inputs[f"member{k}_{kname}:section_A"][:n])
            elem_Asx = np.append(elem_Asx, inputs[f"member{k}_{kname}:section_Asx"][:n])
            elem_Asy = np.append(elem_Asy, inputs[f"member{k}_{kname}:section_Asy"][:n])
            elem_Ixx = np.append(elem_Ixx, inputs[f"member{k}_{kname}:section_Ixx"][:n])
            elem_Iyy = np.append(elem_Iyy, inputs[f"member{k}_{kname}:section_Iyy"][:n])
            elem_J0 = np.append(elem_J0, inputs[f"member{k}_{kname}:section_J0"][:n])
            elem_rho = np.append(elem_rho, inputs[f"member{k}_{kname}:section_rho"][:n])
            elem_E = np.append(elem_E, inputs[f"member{k}_{kname}:section_E"][:n])
            elem_G = np.append(elem_G, inputs[f"member{k}_{kname}:section_G"][:n])
            elem_TorsC = np.append(elem_TorsC, inputs[f"member{k}_{kname}:section_TorsC"][:n])
            elem_sigy = np.append(elem_sigy, inputs[f"member{k}_{kname}:section_sigma_y"][:n])
            elem_L_bay = np.append(elem_L_bay, inputs[f"member{k}_{kname}:section_L_bay"][:n])
            elem_memid = np.append(elem_memid, k * np.ones(n, dtype=np.int_))

            # Mass, volume, cost tallies
            imass = inputs[f"member{k}_{kname}:total_mass"]
            ivol = inputs[f"member{k}_{kname}:displacement"]

            mass += imass
            volume += ivol
            cost += inputs[f"member{k}_{kname}:total_cost"]
            m_ball += inputs[f"member{k}_{kname}:ballast_mass"]
            area = inputs[f"member{k}_{kname}:Awater"][0]
            x, y = inputs[f"member{k}_{kname}:waterline_centroid"]
            waterplane += area * np.array([1.0, x, y, x * x, y * y, x * y])
            waterplane[3] += inputs[f"member{k}_{kname}:Iwatery"][0]
            waterplane[4] += inputs[f"member{k}_{kname}:Iwaterx"][0]
            variable_capacity[k] = inputs[f"member{k}_{kname}:variable_ballast_capacity"][0]

            # Center of mass / buoyancy tallies
            cg_plat += imass * inputs[f"member{k}_{kname}:center_of_mass"]
            cb_plat += ivol * inputs[f"member{k}_{kname}:center_of_buoyancy"]


        # Add rigid bodies
        for k in range(opt['floating']['rigid_bodies']['n_bodies']):
            mass += inputs[f"rigid_body_{k}_mass"]
            cg_plat += inputs[f"rigid_body_{k}_mass"] * inputs[f"rigid_body_{k}_node"]
            
        
        # Add transition piece
        m_trans = inputs["transition_piece_mass"]
        cg_trans = inputs["transition_node"]
        I_trans = util.assembleI(outputs["transition_piece_I"])
        mass += m_trans
        cost += inputs["transition_piece_cost"]
        cg_plat += m_trans * cg_trans

        # Finalize outputs
        cg_plat /= mass
        cb_plat /= volume

        # With CG known, loop back through to compute platform I
        unit_z = np.array([0.0, 0.0, 1.0])
        I_hull = np.zeros((3, 3))
        m_added = np.zeros((6, 6))
        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            xyz_k = inputs[f"member{k}_{kname}:nodes_xyz"]
            inodes = np.where(xyz_k[:, 0] == NULL)[0][0]
            xyz_k = xyz_k[:inodes, :]

            imass = inputs[f"member{k}_{kname}:total_mass"]
            cg_k = inputs[f"member{k}_{kname}:center_of_mass"]
            R = cg_plat - cg_k

            # Figure out angle to make member parallel to global c.s.
            vec_k = xyz_k[-1, :] - xyz_k[0, :]
            T = util.rotate_align_vectors(vec_k, unit_z)

            # Rotate member inertia tensor
            I_k = util.assembleI(inputs[f"member{k}_{kname}:I_total"])
            I_k_rot = T.T @ I_k @ T

            # Now do parallel axis theorem
            I_hull += np.array(I_k_rot) + imass * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

            # Added mass
            m_added += inputs[f"member{k}_{kname}:added_mass"]

        
        # Add rigid bodies
        for k in range(opt['floating']['rigid_bodies']['n_bodies']):
            R = cg_plat - inputs[f"rigid_body_{k}_node"]
            I_rb = util.assembleI(np.r_[inputs[f"rigid_body_{k}_inertia"],0,0,0])
            I_hull += I_rb + inputs[f"rigid_body_{k}_mass"] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        
        # Add in transition piece
        R = cg_plat - cg_trans
        I_hull += I_trans + m_trans * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        # Store outputs
        nelem = elem_A.size
        outputs["platform_elem_D"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_a"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_b"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_t"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_A"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_Asx"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_Asy"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_Ixx"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_Iyy"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_J0"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_rho"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_E"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_G"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_TorsC"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_sigma_y"] = NULL * np.ones(self.n_elem)
        outputs["platform_elem_L_bay"] = NULL * np.ones(self.n_elem)

        outputs["platform_elem_D"][:nelem] = elem_D
        outputs["platform_elem_a"][:nelem] = elem_a
        outputs["platform_elem_b"][:nelem] = elem_b
        outputs["platform_elem_t"][:nelem] = elem_t
        outputs["platform_elem_A"][:nelem] = elem_A
        outputs["platform_elem_Asx"][:nelem] = elem_Asx
        outputs["platform_elem_Asy"][:nelem] = elem_Asy
        outputs["platform_elem_Ixx"][:nelem] = elem_Ixx
        outputs["platform_elem_Iyy"][:nelem] = elem_Iyy
        outputs["platform_elem_J0"][:nelem] = elem_J0
        outputs["platform_elem_rho"][:nelem] = elem_rho
        outputs["platform_elem_E"][:nelem] = elem_E
        outputs["platform_elem_G"][:nelem] = elem_G
        outputs["platform_elem_TorsC"][:nelem] = elem_TorsC
        outputs["platform_elem_sigma_y"][:nelem] = elem_sigy
        outputs["platform_elem_L_bay"][:nelem] = elem_L_bay
        opt['floating']['members']['platform_elem_memid'] = elem_memid  # also as modeling option
        discrete_outputs["platform_elem_memid"] = [int(k) for k in elem_memid] + [-1] * (self.n_elem - nelem)

        # Length for global buckling over the length of the member: 1 if other members hold both ends, and 2 if one end is free
        ends = [(self.node_mem2glob[(k, 0)], self.node_mem2glob[(k, max(i for m, i in self.node_mem2glob if m == k))]) for k in range(n_member)]
        others = [{v for (m, _), v in self.node_mem2glob.items() if m != k} for k in range(n_member)]
        held = [set(ends[k]) <= others[k] for k in range(n_member)]
        discrete_outputs["platform_elem_k_buckling"] = [1.0 if held[k] else 2.0 for k in elem_memid] + [2.0] * (self.n_elem - nelem)

        outputs["platform_ballast_mass"] = m_ball
        outputs["platform_hull_mass"] = mass - m_ball
        outputs["platform_cost"] = cost
        outputs["platform_displacement"] = volume
        outputs["platform_hull_center_of_mass"] = cg_plat
        outputs["platform_center_of_buoyancy"] = cb_plat
        outputs["platform_I_hull"] = util.unassembleI(I_hull)
        outputs["platform_waterplane"] = waterplane
        outputs["platform_Awater"] = area = waterplane[0]
        # Second moments for the metacentric heights, about the centroid of the waterplane
        x, y = waterplane[1:3] / area if area != 0.0 else np.zeros(2)
        outputs["platform_Iwaterx"] = waterplane[4] - area * y**2
        outputs["platform_Iwatery"] = waterplane[3] - area * x**2
        outputs["platform_added_mass"] = m_added
        outputs["platform_variable_capacity"] = variable_capacity

    def setup_partials(self):
        opt = self.options["options"]
        n_body = opt["floating"]["rigid_bodies"]["n_bodies"]
        c3 = np.arange(3)
        total_mass = ["platform_hull_mass", "platform_hull_center_of_mass", "platform_I_hull"]
        moved = ["platform_hull_center_of_mass", "platform_I_hull"]

        for k, name in enumerate(member_names(opt)):
            self.declare_numbered(
                ["platform_nodes", "platform_centroid", "platform_elem_L", "platform_I_hull"], f"{name}:nodes_xyz"
            )
            nodal = ["platform_Fnode", "platform_waterplane_node"]
            self.declare_numbered(nodal, [f"{name}:nodes_xyz", f"{name}:center_of_buoyancy"])
            self.declare_numbered("platform_waterplane_node", [f"{name}:Awater", f"{name}:Iwaterx", f"{name}:Iwatery"])
            self.declare_numbered(["platform_Rnode", "transition_piece_I", "platform_I_hull"], f"{name}:nodes_r")
            self.declare_numbered("platform_Fnode", f"{name}:buoyancy_force")
            for var in self.section_names(k):
                self.declare_numbered(f"platform_elem_{var}", f"{name}:section_{var}")

            self.declare_partials(total_mass, f"{name}:total_mass")
            self.declare_partials("platform_hull_mass", f"{name}:total_mass", val=1.0)
            self.declare_partials(moved, f"{name}:center_of_mass")
            self.declare_partials("platform_I_hull", f"{name}:I_total")
            self.declare_partials("platform_hull_mass", f"{name}:ballast_mass", val=-1.0)
            self.declare_partials("platform_ballast_mass", f"{name}:ballast_mass", val=1.0)
            self.declare_partials("platform_cost", f"{name}:total_cost", val=1.0)
            self.declare_partials("platform_displacement", f"{name}:displacement", val=1.0)
            self.declare_partials("platform_center_of_buoyancy", f"{name}:displacement")
            self.declare_partials("platform_center_of_buoyancy", f"{name}:center_of_buoyancy", rows=c3, cols=c3)
            self.declare_partials("platform_Awater", f"{name}:Awater", val=1.0)
            self.declare_partials(["platform_Iwaterx", "platform_Iwatery"], f"{name}:Awater")
            self.declare_partials("platform_Iwaterx", f"{name}:Iwaterx", val=1.0)
            self.declare_partials("platform_Iwatery", f"{name}:Iwatery", val=1.0)
            self.declare_partials("platform_Iwaterx", f"{name}:waterline_centroid", rows=[0], cols=[1])
            self.declare_partials("platform_Iwatery", f"{name}:waterline_centroid", rows=[0], cols=[0])
            self.declare_partials("platform_variable_capacity", f"{name}:variable_ballast_capacity", rows=[k], cols=[0], val=1.0)
            self.declare_partials("platform_added_mass", f"{name}:added_mass", rows=np.arange(36), cols=np.arange(36), val=1.0)
            self.declare_partials("platform_waterplane", [f"{name}:Awater", f"{name}:waterline_centroid"])
            self.declare_partials("platform_waterplane", f"{name}:Iwatery", rows=[3], cols=[0], val=1.0)
            self.declare_partials("platform_waterplane", f"{name}:Iwaterx", rows=[4], cols=[0], val=1.0)

        for k in range(n_body):
            self.declare_partials("platform_hull_mass", f"rigid_body_{k}_mass", val=1.0)
            self.declare_partials(moved, [f"rigid_body_{k}_mass", f"rigid_body_{k}_node"])
            self.declare_partials("platform_I_hull", f"rigid_body_{k}_inertia", rows=c3, cols=c3, val=1.0)

        self.declare_partials("platform_hull_mass", "transition_piece_mass", val=1.0)
        self.declare_partials(moved, ["transition_piece_mass", "transition_node"])
        self.declare_partials("transition_piece_I", "transition_piece_mass")
        self.declare_partials("platform_cost", "transition_piece_cost", val=1.0)

    def section_names(self, k):
        """Properties of the elements of a member that are copied to the platform."""
        size = ["D"] if self.shape[k] == "circular" else ["a", "b"]
        return size + ["t", "A", "Asx", "Asy", "Ixx", "Iyy", "J0", "rho", "E", "G", "TorsC", "sigma_y", "L_bay"]

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        opt = self.options["options"]
        names = member_names(opt)
        J = Entries()
        c3 = np.arange(3)
        column = lambda x: np.asarray(x)[:, np.newaxis]

        # Each node of the platform is taken from one member
        xyz, first, number, start = self.numbering(inputs)
        member = np.repeat(np.arange(len(names)), np.diff(start))
        local = np.arange(len(xyz)) - start[member]
        nnode = first.size
        centroid = xyz[first].mean(axis=0)
        for k, name in enumerate(names):
            i = np.flatnonzero(member[first] == k)
            cols = 3 * column(local[first[i]]) + c3
            J.add("platform_nodes", f"{name}:nodes_xyz", 3 * column(i) + c3, cols)
            J.add("platform_centroid", f"{name}:nodes_xyz", c3, cols, 1.0 / nnode)

        n1 = np.concatenate([np.arange(i, j - 1) for i, j in zip(start[:-1], start[1:])])
        ends = first[number[n1]], first[number[n1 + 1]]
        unit = xyz[ends[1]] - xyz[ends[0]]
        unit = unit / column(np.sqrt(np.sum(unit**2, axis=1)))
        for end, sign in zip(ends, (-1.0, 1.0)):
            for k, name in enumerate(names):
                e = np.flatnonzero(member[end] == k)
                J.add("platform_elem_L", f"{name}:nodes_xyz", column(e), 3 * column(local[end[e]]) + c3, sign * unit[e])

        # Largest radius of the members at a node; with equal radii each of them has a share
        Rnode, share = np.zeros(nnode), np.zeros((nnode, len(xyz)))
        for k, name in enumerate(names):
            r = inputs[f"{name}:nodes_r"]
            for ii in range(np.where(r == NULL)[0][0]):
                i, j = number[start[k] + ii], start[k] + ii
                new = 1.0 if r[ii] > Rnode[i] else 0.0
                if np.abs(r[ii] - Rnode[i]) <= 1e-14 * np.minimum(np.abs(r[ii]), np.abs(Rnode[i])):
                    new = 0.5
                share[i] *= 1.0 - new
                share[i, j] += new
                Rnode[i] = np.maximum(Rnode[i], r[ii])
        itrans = util.closest_node(xyz[first], inputs["transition_node"])
        m_trans = inputs["transition_piece_mass"][0]
        disk = np.array([0.5, 0.5, 1.0, 0.0, 0.0, 0.0])
        partials["transition_piece_I", "transition_piece_mass"] = disk * Rnode[itrans] ** 2
        for i, j in zip(*np.nonzero(share)):
            wrt = f"{names[member[j]]}:nodes_r"
            J.add("platform_Rnode", wrt, i, local[j], share[i, j])
            if i == itrans:
                for of in ("transition_piece_I", "platform_I_hull"):
                    J.add(of, wrt, c3, local[j], 2.0 * m_trans * Rnode[i] * disk[:3] * share[i, j])

        for k, name in enumerate(names):
            own, cb = xyz[start[k] : start[k + 1]], inputs[f"{name}:center_of_buoyancy"]
            wet = inputs[f"{name}:displacement"][0] != 0.0
            i, w = buoyancy_node(own, cb)
            w = w if wet else 0.0
            ends = number[start[k] + i], number[start[k] + i + 1]
            forces = [("platform_Fnode", 2, "buoyancy_force")]
            forces += [("platform_waterplane_node", j, v) for j, v in enumerate(("Awater", "Iwaterx", "Iwatery"))]
            for of, j, wrt in forces:
                for node, share in zip(ends, (1.0 - w, w)):
                    J.add(of, f"{name}:{wrt}", 3 * node + j, 0, share)
            if not wet:
                continue
            slopes = {}  # of the share w, with respect to the center of buoyancy and the nodes that matter
            with np.complex_step():
                for wrt, entries in ((f"{name}:center_of_buoyancy", c3), (f"{name}:nodes_xyz", 3 * column([0, i, i + 1, len(own) - 1]) + c3)):
                    for e in np.unique(entries):
                        x, c = own.astype(complex), cb.astype(complex)
                        (c if wrt.endswith("buoyancy") else x.ravel())[e] += 1j * STEP  # ravel gives a view
                        slopes[wrt, e] = buoyancy_node(x, c)[1].imag / STEP
            for (wrt, e), slope in slopes.items():
                for of, j, v in forces:
                    value = inputs[f"{name}:{v}"][0] * slope
                    for node, sign in zip(ends, (-1.0, 1.0)):
                        J.add(of, wrt, 3 * node + j, e, sign * value)

        # Properties of the elements
        nelem = 0
        for k, name in enumerate(names):
            i = np.arange(np.where(inputs[f"{name}:section_A"] == NULL)[0][0])
            for var in self.section_names(k):
                J.add(f"platform_elem_{var}", f"{name}:section_{var}", nelem + i, i)
            nelem += i.size

        # Waterplane
        area = np.array([inputs[f"{name}:Awater"][0] for name in names])
        position = np.array([inputs[f"{name}:waterline_centroid"] for name in names])
        arm = position - (area @ position / area.sum() if area.sum() != 0.0 else np.zeros(2))
        for k, name in enumerate(names):
            for of, c in (("platform_Iwaterx", 1), ("platform_Iwatery", 0)):
                partials[of, f"{name}:Awater"] = arm[k, c] ** 2
                partials[of, f"{name}:waterline_centroid"] = 2.0 * area[k] * arm[k, c]
            x, y = position[k]
            partials["platform_waterplane", f"{name}:Awater"] = np.array([1.0, x, y, x * x, y * y, x * y])
            d = np.array([[0, 0], [1, 0], [0, 1], [2 * x, 0], [0, 2 * y], [y, x]])
            partials["platform_waterplane", f"{name}:waterline_centroid"] = area[k] * d

        # Buoyancy
        volume = np.array([inputs[f"{name}:displacement"][0] for name in names])
        cb = np.array([inputs[f"{name}:center_of_buoyancy"] for name in names])
        for k, name in enumerate(names):
            partials["platform_center_of_buoyancy", f"{name}:displacement"] = (cb[k] - volume @ cb / volume.sum()) / volume.sum()
            partials["platform_center_of_buoyancy", f"{name}:center_of_buoyancy"] = volume[k] / volume.sum()

        # All masses, with the names of the inputs for mass and position
        bodies = [(f"{name}:total_mass", f"{name}:center_of_mass") for name in names]
        bodies += [(f"rigid_body_{k}_mass", f"rigid_body_{k}_node") for k in range(opt["floating"]["rigid_bodies"]["n_bodies"])]
        bodies += [("transition_piece_mass", "transition_node")]
        mass = np.array([inputs[m][0] for m, _ in bodies])
        position = np.array([inputs[x] for _, x in bodies])
        cg = mass @ position / mass.sum()
        axis = [parallel_axis(cg - x) for x in position]
        for (m, x), m_k, x_k, (P, dP) in zip(bodies, mass, position, axis):
            dcg_dm, dcg_dx = (x_k - cg) / mass.sum(), m_k / mass.sum() * np.eye(3)
            partials["platform_hull_center_of_mass", m] = dcg_dm
            partials["platform_hull_center_of_mass", x] = dcg_dx
            # A shift of the common mass center does not change the total inertia about it to first order
            partials["platform_I_hull", m] = P + (disk * Rnode[itrans] ** 2 if m == "transition_piece_mass" else 0.0)
            partials["platform_I_hull", x] = -m_k * dP

        for k, name in enumerate(names):
            last = start[k + 1] - 1
            _, dI, dvec = rotated_inertia(inputs[f"{name}:I_total"], xyz[last] - xyz[start[k]])
            partials["platform_I_hull", f"{name}:I_total"] = dI
            for i, sign in ((0, -1.0), (local[last], 1.0)):
                J.add("platform_I_hull", f"{name}:nodes_xyz", column(np.arange(6)), 3 * i + c3, sign * dvec)

        self.set_numbered(partials, J)


def interp_slopes(x, xp, fp):
    """np.interp for a number x, and its derivatives with respect to x, xp and fp."""
    dxp, dfp = np.zeros(len(xp)), np.zeros(len(xp))
    if x < xp[0] or x > xp[-1]:
        i = 0 if x < xp[0] else -1
        dfp[i] = 1.0
        return fp[i], 0.0, dxp, dfp
    k = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    dx = xp[k + 1] - xp[k]
    dx = 1.0 if dx == 0 else dx
    w, slope = (x - xp[k]) / dx, (fp[k + 1] - fp[k]) / dx
    dxp[k : k + 2] = slope * (w - 1.0), -slope * w
    dfp[k : k + 2] = 1.0 - w, w
    return fp[k] + slope * (x - xp[k]), slope, dxp, dfp


def fill_center(V, Vpts, spts):
    """Mean position of the volume V, where spts are the positions of the surface for the volumes Vpts."""
    if np.real(V) <= 0.0:
        return spts[0]
    moment = 0.0
    for k in range(len(Vpts) - 1):
        size, dV = Vpts[k + 1] - Vpts[k], V - Vpts[k]
        if np.real(size) <= 0.0 or np.real(dV) <= 0.0:
            continue
        part = size if np.real(dV) > np.real(size) else dV
        moment += part * (spts[k] + 0.5 * (spts[k + 1] - spts[k]) * part / size)
    if np.real(V) > np.real(Vpts[-1]):  # more than there is space for
        moment += (V - Vpts[-1]) * spts[-1]
    return moment / V


def fill_center_slopes(V, Vpts, spts):
    """fill_center and its derivatives with respect to V, Vpts and spts."""
    x = np.r_[V, Vpts, spts]
    n, m = len(x), 1 + len(Vpts)
    d = np.zeros(n)
    for i in range(n):
        dx = x.astype(complex)
        dx[i] += 1j * STEP
        d[i] = fill_center(dx[0], dx[1:m], dx[m:]).imag / STEP
    return fill_center(V, Vpts, spts), d[0], d[1:m], d[m:]


class PlatformTurbineSystem(NumberedComponent):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        n_member = opt["floating"]["members"]["n_members"]
        n_attach = opt["mooring"]["n_attach"]
        sizes, _, _ = platform_sizes(opt)

        self.add_input("platform_hull_center_of_mass", np.zeros(3), units="m")
        self.add_input("platform_ballast_mass", 0.0, units="kg")
        self.add_input("platform_hull_mass", 0.0, units="kg")
        self.add_input("platform_I_hull", np.zeros(6), units="kg*m**2")
        self.add_input("platform_displacement", 0.0, units="m**3")

        self.add_input("turbine_mass", 0.0, units="kg")
        self.add_input("turbine_cg", np.zeros(3), units="m")
        self.add_input("turbine_I", np.zeros(6), units="kg*m**2")
        self.add_input("transition_node", np.zeros(3), units="m")

        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("mooring_neutral_load", np.zeros((n_attach, 3)), units="N")
        self.add_input("platform_variable_capacity", np.zeros(n_member), units="m**3")

        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            self.add_input(f"member{k}_{kname}:nodes_xyz", NULL * np.ones((sizes[k], 3)), units="m")
            n_pts = 10 * max(opt["floating"]["members"]["n_ballasts"][k], 1)
            self.add_input(f"member{k}_{kname}:variable_ballast_Vpts", val=np.zeros(n_pts), units="m**3")
            self.add_input(f"member{k}_{kname}:variable_ballast_spts", val=np.zeros(n_pts))

        self.add_output("system_structural_center_of_mass", np.zeros(3), units="m")
        self.add_output("system_structural_mass", 0.0, units="kg")
        self.add_output("system_center_of_mass", np.zeros(3), units="m")
        self.add_output("system_mass", 0.0, units="kg")
        self.add_output("system_I", np.zeros(6), units="kg*m**2")
        self.add_output("variable_ballast_mass", 0.0, units="kg")
        self.add_output("variable_center_of_mass", val=np.zeros(3), units="m")
        self.add_output("variable_I", np.zeros(6), units="kg*m**2")
        self.add_output("constr_variable_margin", val=0.0)
        self.add_output("member_variable_volume", val=np.zeros(n_member), units="m**3")
        self.add_output("member_variable_height", val=np.zeros(n_member))
        self.add_output("platform_mass", 0.0, units="kg")
        self.add_output("platform_total_center_of_mass", np.zeros(3), units="m")
        self.add_output("platform_I_total", np.zeros(6), units="kg*m**2")

        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            self.add_output(f"member{k}_{kname}:variable_ballast_cg", val=np.zeros(3), units="m")
            self.add_output(f"member{k}_{kname}:variable_ballast_mass", val=0.0, units="kg")
            self.add_output(f"member{k}_{kname}:variable_ballast_I", val=np.zeros(6), units="kg*m**2")

    def compute(self, inputs, outputs):
        opt = self.options["options"]

        # Mass summaries
        m_platform = inputs["platform_hull_mass"] + inputs["platform_ballast_mass"]
        cg_platform = inputs["platform_hull_center_of_mass"]
        I_platform = util.assembleI(inputs["platform_I_hull"])
        m_turb = inputs["turbine_mass"]
        cg_turb = inputs["turbine_cg"]
        I_turb = util.assembleI(inputs["turbine_I"])
        m_sys = m_platform + m_turb
        outputs["system_structural_mass"] = m_sys

        outputs["system_structural_center_of_mass"] = (m_platform * cg_platform + m_turb * cg_turb) / m_sys

        # Balance out variable ballast
        mooringFz = inputs["mooring_neutral_load"][:, 2].sum()
        capacity = inputs["platform_variable_capacity"]
        capacity_sum = capacity.sum() + EPS  # Avoid divide by zeros
        rho_water = inputs["rho_water"]
        m_variable = inputs["platform_displacement"] * rho_water - m_sys + mooringFz / gravity
        V_variable = m_variable / rho_water
        outputs["variable_ballast_mass"] = m_variable
        outputs["constr_variable_margin"] = V_variable / capacity_sum
        V_variable_member = V_variable * capacity / capacity_sum
        outputs["member_variable_volume"] = V_variable_member
        m_variable_member = V_variable_member * rho_water

        # Now find the CG of the variable mass assigned to each member
        n_member = capacity.size
        outputs["member_variable_height"] = np.zeros(n_member)
        cg_variable_member = np.zeros((n_member, 3))
        for k in range(n_member):
            
            kname = opt['floating']['members']['name'][k]
            for var in ("cg", "mass", "I"):  # not those of an earlier design
                outputs[f"member{k}_{kname}:variable_ballast_{var}"] = np.zeros({"cg": 3, "mass": 1, "I": 6}[var])
            if V_variable_member[k] == 0.0:
                continue

            xyz = inputs[f"member{k}_{kname}:nodes_xyz"]
            inodes = np.where(xyz[:, 0] == NULL)[0][0]
            xyz = xyz[:inodes, :]
            dxyz = xyz[-1, :] - xyz[0, :]

            spts = inputs[f"member{k}_{kname}:variable_ballast_spts"]
            Vpts = inputs[f"member{k}_{kname}:variable_ballast_Vpts"]

            s_cg = fill_center(V_variable_member[k], Vpts, spts)
            cg_variable_member[k, :] = xyz[0, :] + s_cg * dxyz

            outputs[f"member{k}_{kname}:variable_ballast_cg"] = cg_variable_member[k, :]
            outputs[f"member{k}_{kname}:variable_ballast_mass"] = m_variable_member[k]

            s_end = np.interp(V_variable_member[k], Vpts, spts)
            outputs["member_variable_height"][k] = s_end - spts[0]

        cg_variable = np.dot(V_variable_member, cg_variable_member) / V_variable
        outputs["variable_center_of_mass"] = cg_variable

        # Now find total system mass
        if (np.sum(m_variable_member) == 0) and (m_variable != 0):
            logger.warning(f'A variable ballast mass of {m_variable[0]} kg was calculated, but there are no variable ballast chambers in the floating platform.\nNo variable ballast will be used. Please define at least one variable ballast chamber.')
        # The sums of masses and ballast, written so that the structural mass, which less ballast makes up for, does not cancel
        # with rounding errors: only the tiny part of the ballast that EPS takes away from the members is left of it
        buoyant = inputs["platform_displacement"] * rho_water + mooringFz / gravity
        outputs["system_mass"] = buoyant - EPS / capacity_sum * m_variable
        outputs["platform_mass"] = buoyant - m_turb - EPS / capacity_sum * m_variable
        m_variable = np.sum(m_variable_member)
        outputs["system_center_of_mass"] = cg_sys_total = (
            m_sys * outputs["system_structural_center_of_mass"] + m_variable * cg_variable
        ) / (m_sys + m_variable)

        # Compute the total cg for the platform and the variable ballast together using a weighted sum approach
        cg_plat_total = (m_variable * cg_variable + m_platform * cg_platform) / (m_variable + m_platform)
        outputs["platform_total_center_of_mass"] = cg_plat_total

        # Now loop again to compute variable I
        unit_z = np.array([0.0, 0.0, 1.0])
        I_variable = np.zeros((3, 3))
        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            if V_variable_member[k] == 0.0:
                continue

            xyz = inputs[f"member{k}_{kname}:nodes_xyz"]
            inodes = np.where(xyz[:, 0] == NULL)[0][0]
            xyz = xyz[:inodes, :]
            vec_k = xyz[-1, :] - xyz[0, :]

            ds = outputs["member_variable_height"][k]

            # Compute I aligned with member
            h_k = ds * np.sqrt(np.sum(vec_k**2))
            if h_k == 0.0:
                continue
            r_k = np.sqrt(V_variable_member[k] / h_k / np.pi)
            I_k = (
                m_variable_member[k] * np.r_[(3 * r_k**2 + h_k**2) / 12.0 * np.ones(2), 0.5 * r_k**2, np.zeros(3)]
            )

            # Rotate I to global c.s.
            T = util.rotate_align_vectors(vec_k, unit_z)
            I_k_rot = T.T @ util.assembleI(I_k) @ T

            # Now do parallel axis theorem
            R = cg_variable - cg_variable_member[k, :]
            I_variable_member = np.array(I_k_rot) + m_variable_member[k] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
            I_variable += I_variable_member
            outputs[f"member{k}_{kname}:variable_ballast_I"] = util.unassembleI(I_k_rot) # want I in local member coordinate system

        # Find platform I with variable contribution
        I_total = np.zeros((3, 3))

        # Compute the full moment of inertia for the platform and variable ballast
        R = cg_plat_total - cg_platform
        I_total += I_platform + m_platform * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        R = cg_plat_total - cg_variable
        I_total += I_variable + m_variable * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        outputs["platform_I_total"] = util.unassembleI(I_total)
        outputs["variable_I"] = util.unassembleI(I_variable)

        # Now full system moments of inertia
        I_sys = np.zeros((3, 3))

        R = cg_sys_total - cg_plat_total
        I_sys += I_total + outputs["platform_mass"] * (np.dot(R, R) * np.eye(3) - np.outer(R, R))

        # The turbine I is about the tower base.  The parallel axis theorem only holds from the center of mass
        for R, sign in ((cg_sys_total - cg_turb, 1.0), (inputs["transition_node"] - cg_turb, -1.0)):
            I_sys += sign * m_turb * (np.dot(R, R) * np.eye(3) - np.outer(R, R))
        I_sys += I_turb
        outputs["system_I"] = util.unassembleI(I_sys)

    def setup_partials(self):
        names = member_names(self.options["options"])
        platform = ["platform_hull_mass", "platform_ballast_mass"]
        structure = platform + ["turbine_mass"]
        ballast = structure + ["platform_displacement", "rho_water", "mooring_neutral_load"]
        volume = ballast + ["platform_variable_capacity"]
        curves = [f"{name}:variable_ballast_{var}" for name in names for var in ("Vpts", "spts")]
        nodes = [f"{name}:nodes_xyz" for name in names]

        # What each output depends on, besides the nodes
        depends = {k: volume for k in ("constr_variable_margin", "member_variable_volume", "platform_mass", "system_mass")}
        depends["system_structural_center_of_mass"] = structure + ["platform_hull_center_of_mass", "turbine_cg"]
        depends["variable_ballast_mass"] = ballast
        depends["member_variable_height"] = depends["variable_center_of_mass"] = depends["variable_I"] = volume + curves
        depends["platform_total_center_of_mass"] = volume + curves + ["platform_hull_center_of_mass"]
        depends["platform_I_total"] = depends["platform_total_center_of_mass"] + ["platform_I_hull"]
        depends["system_center_of_mass"] = depends["platform_total_center_of_mass"] + ["turbine_cg"]
        depends["system_I"] = depends["system_center_of_mass"] + ["platform_I_hull", "turbine_I", "transition_node"]
        moved = ["variable_center_of_mass", "variable_I", "platform_total_center_of_mass", "platform_I_total"]
        self.declare_numbered(moved + ["system_center_of_mass", "system_I"], nodes)
        for name in names:
            depends[f"{name}:variable_ballast_mass"] = volume
            for var in ("cg", "I"):
                own = [f"{name}:variable_ballast_{curve}" for curve in ("Vpts", "spts")]
                depends[f"{name}:variable_ballast_{var}"] = volume + own
                self.declare_numbered(f"{name}:variable_ballast_{var}", f"{name}:nodes_xyz")

        self.declare_partials("system_structural_mass", structure, val=1.0)
        for of, wrt in depends.items():
            self.declare_partials(of, wrt)
        self._depends = depends

    def compute_partials(self, inputs, partials):
        """The same steps as in compute, each with its derivatives along all inputs that matter, as rows of length n."""
        names = member_names(self.options["options"])
        capacity = inputs["platform_variable_capacity"]
        active = [k for k in range(len(names)) if capacity[k] != 0.0]

        # Positions of the inputs in these rows.  Of the nodes of a member only the first and the last matter
        at, n = {}, 0
        for k in inputs:
            member = k.split(":")[0]
            if member in names and names.index(member) not in active:
                continue
            size = 6 if k.endswith(":nodes_xyz") else inputs[k].size
            at[k], n = slice(n, n + size), n + size
        unit = np.eye(n)
        value = lambda k: (inputs[k], unit[at[k]]) if inputs[k].size > 1 else (inputs[k][0], unit[at[k]][0])

        def mean(m1, dm1, x1, dx1, m2, dm2, x2, dx2):  # of two positions, with masses as weights
            x = (m1 * x1 + m2 * x2) / (m1 + m2)
            return x, (np.outer(x1 - x, dm1) + np.outer(x2 - x, dm2) + m1 * dx1 + m2 * dx2) / (m1 + m2)

        def offset(m, dm, R, dR):  # inertia of a mass with an offset
            P, dP = parallel_axis(R)
            return m * P, np.outer(P, dm) + m * dP @ dR

        (hull, dhull), (ballast, dballast) = value("platform_hull_mass"), value("platform_ballast_mass")
        m_plat, dm_plat = hull + ballast, dhull + dballast
        (cg_plat, dcg_plat), (_, dI_plat) = value("platform_hull_center_of_mass"), value("platform_I_hull")
        (m_turb, dm_turb), (cg_turb, dcg_turb), (_, dI_turb) = (value("turbine_" + k) for k in ("mass", "cg", "I"))
        m_sys, dm_sys = m_plat + m_turb, dm_plat + dm_turb
        cg_sys, dcg_sys = mean(m_plat, dm_plat, cg_plat, dcg_plat, m_turb, dm_turb, cg_turb, dcg_turb)
        G = {"system_structural_center_of_mass": dcg_sys}

        # Volume of the variable ballast, and its share in each member
        (rho, drho), (displaced, ddisplaced) = value("rho_water"), value("platform_displacement")
        load, dload = value("mooring_neutral_load")
        dbuoyant = displaced * drho + rho * ddisplaced + dload[2::3].sum(axis=0) / gravity
        m_var, dm_var = displaced * rho - m_sys + load[:, 2].sum() / gravity, dbuoyant - dm_sys
        V, dV = m_var / rho, (dm_var - m_var / rho * drho) / rho
        total, dcapacity = capacity.sum() + EPS, unit[at["platform_variable_capacity"]]
        share, dshare = capacity / total, (dcapacity - np.outer(capacity / total, dcapacity.sum(axis=0))) / total
        V_mem, dV_mem = V * share, np.outer(share, dV) + V * dshare
        m_mem, dm_mem = rho * V_mem, rho * dV_mem + np.outer(V_mem, drho)
        G["variable_ballast_mass"] = dm_var
        G["system_mass"] = dbuoyant - EPS / total * (dm_var - m_var / total * dcapacity.sum(axis=0))
        G["platform_mass"] = G["system_mass"] - dm_turb
        G["constr_variable_margin"] = (dV - V / total * dcapacity.sum(axis=0)) / total
        G["member_variable_volume"] = dV_mem

        cg_mem, dcg_mem = np.zeros((len(names), 3)), np.zeros((len(names), 3, n))
        vec, dvec, height, dheight = cg_mem.copy(), dcg_mem.copy(), np.zeros(len(names)), np.zeros((len(names), n))
        last, rise = {}, np.zeros(len(names))  # the last nodes, and the slopes of the height at a volume of zero
        for k, name in enumerate(names):
            G[f"{name}:variable_ballast_mass"] = dm_mem[k]
            xyz = inputs[f"{name}:nodes_xyz"]
            end = np.where(xyz[:, 0] == NULL)[0][0] - 1
            vec[k] = xyz[end] - xyz[0]
            curve = [f"{name}:variable_ballast_{var}" for var in ("Vpts", "spts")]
            if V_mem[k] == 0.0:  # only its volume can change
                s_cg, rise[k] = interp_slopes(0.0, *(inputs[c] for c in curve))[:2]
                cg_mem[k], dheight[k] = xyz[0] + s_cg * vec[k], rise[k] * dV_mem[k]
                G[f"{name}:variable_ballast_cg"] = np.outer(vec[k], 0.5 * dheight[k])
                continue
            last[k], dxyz = end, unit[at[f"{name}:nodes_xyz"]]
            dvec[k] = dxyz[3:] - dxyz[:3]
            s, ds = np.zeros(2), np.zeros((2, n))  # at the mass center and the surface
            for i, slopes in enumerate((fill_center_slopes, interp_slopes)):
                s[i], dx, dxp, dfp = slopes(V_mem[k], *(inputs[c] for c in curve))
                ds[i] = dx * dV_mem[k] + dxp @ unit[at[curve[0]]] + dfp @ unit[at[curve[1]]]
            cg_mem[k], dcg_mem[k] = xyz[0] + s[0] * vec[k], dxyz[:3] + np.outer(vec[k], ds[0]) + s[0] * dvec[k]
            height[k], dheight[k] = s[1] - inputs[curve[1]][0], ds[1] - unit[at[curve[1]]][0]
            G[f"{name}:variable_ballast_cg"] = dcg_mem[k]
        G["member_variable_height"] = dheight
        cg_var = V_mem @ cg_mem / V
        dcg_var = (cg_mem.T @ dV_mem + np.einsum("i,ijk->jk", V_mem, dcg_mem) - np.outer(cg_var, dV)) / V
        G["variable_center_of_mass"] = dcg_var

        # Total masses and mass centers
        m_var, dm_var = m_mem.sum(), dm_mem.sum(axis=0)
        m_float, dm_float = m_plat + m_var, G["platform_mass"]
        cg_all, dcg_all = mean(m_sys, dm_sys, cg_sys, dcg_sys, m_var, dm_var, cg_var, dcg_var)
        cg_float, dcg_float = mean(m_var, dm_var, cg_var, dcg_var, m_plat, dm_plat, cg_plat, dcg_plat)
        G["system_center_of_mass"], G["platform_total_center_of_mass"] = dcg_all, dcg_float

        # Inertia of the variable ballast, a cylinder in each member
        dI_var = np.zeros((6, n))
        for k in range(len(names)):
            length = np.sqrt(np.sum(vec[k] ** 2))
            h, dh = height[k] * length, length * dheight[k] + height[k] * (vec[k] @ dvec[k]) / length
            if k in last and h != 0.0:
                r2, dr2 = V_mem[k] / h / np.pi, (dV_mem[k] / h - V_mem[k] / h**2 * dh) / np.pi
            elif rise[k] != 0.0:  # without a mass, only the limit of the shape for a small volume matters
                r2, dr2 = 1.0 / (rise[k] * length * np.pi), np.zeros(n)
            else:
                continue
            shape = np.r_[(3.0 * r2 + h**2) / 12.0 * np.ones(2), 0.5 * r2, np.zeros(3)]
            dshape = np.stack([(3.0 * dr2 + 2.0 * h * dh) / 12.0] * 2 + [0.5 * dr2] + [np.zeros(n)] * 3)
            _, dI, dI_dvec = rotated_inertia(m_mem[k] * shape, vec[k])
            dI_mem = dI @ (np.outer(shape, dm_mem[k]) + m_mem[k] * dshape) + dI_dvec @ dvec[k]
            G[f"{names[k]}:variable_ballast_I"] = dI_mem
            dI_var += dI_mem + offset(m_mem[k], dm_mem[k], cg_var - cg_mem[k], dcg_var - dcg_mem[k])[1]
        G["variable_I"] = dI_var

        # Inertia of the platform and of the whole system
        dI_float = dI_plat + dI_var + offset(m_plat, dm_plat, cg_float - cg_plat, dcg_float - dcg_plat)[1]
        dI_float += offset(m_var, dm_var, cg_float - cg_var, dcg_float - dcg_var)[1]
        G["platform_I_total"] = dI_float
        base, dbase = value("transition_node")
        G["system_I"] = dI_float + dI_turb + offset(m_float, dm_float, cg_all - cg_float, dcg_all - dcg_float)[1]
        G["system_I"] += offset(m_turb, dm_turb, cg_all - cg_turb, dcg_all - dcg_turb)[1]
        G["system_I"] -= offset(m_turb, dm_turb, base - cg_turb, dbase - dcg_turb)[1]

        for of, names_wrt in self._depends.items():
            for wrt in names_wrt:
                partials[of, wrt] = np.atleast_2d(G[of])[:, at[wrt]] if of in G and wrt in at else 0.0
        J = Entries()
        for of, wrt in self._numbered:
            k = names.index(wrt.split(":")[0])
            if of in G and k in last:
                d = np.atleast_2d(G[of])[:, at[wrt]]
                J.add(of, wrt, np.arange(len(d))[:, np.newaxis], np.r_[0:3, 3 * last[k] + np.arange(3)], d)
        self.set_numbered(partials, J)


class FloatingSystem(om.Group):
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt = self.options["modeling_options"]
        n_member = opt["floating"]["members"]["n_members"]

        self.add_subsystem("plat", PlatformFrame(options=opt), promotes=["*"])
        self.add_subsystem("mux", PlatformTurbineSystem(options=opt), promotes=["*"])

        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            self.set_input_defaults(f"member{k}_{kname}:nodes_xyz", val=NULL * np.ones((platform_sizes(opt)[0][k], 3)), units="m")
