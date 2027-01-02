import wisdem.commonse.cnumpy as np
import openmdao.api as om

import wisdem.commonse.utilities as util
import wisdem.commonse.utilization_dnvgl as util_dnvgl
import wisdem.commonse.utilization_constraints as util_con
import wisdem.commonse.utilization_eurocode as util_euro
from wisdem.commonse import NFREQ, gravity
from wisdem.commonse.cylinder_member import NULL, GHOST_SIZE, MemberLoads, get_nfull
from wisdem.commonse.component import STEP, ExplicitComponent, MatrixFreeComponent
from wisdem.commonse.utilities import rotation
from wisdem.commonse.frame import SECTION, Links, ModeShapes, frame_model, mass_about_node
from wisdem.floatingse.equilibrium import hydrostatic_stiffness, turbine_external, wrench
from wisdem.floatingse.floating_system import Entries, NumberedComponent, member_names, platform_sizes
from wisdem.floatingse.mooring import kinds

# Columns of the forces at the second end of the elements in gradframe, and their signs, for the outputs of FrameAnalysis
FORCES = {"Fz": (6, 1.0), "Vx": (8, -1.0), "Vy": (7, 1.0), "Mxx": (11, -1.0), "Myy": (10, 1.0), "Mzz": (9, 1.0)}
# Columns of the sections in gradframe.  Vertical elements have the global y-axis as their local y-axis: Iyy is for bending
# about it, and Asy for shear along it
COLUMNS = {"A": "A", "Asy": "Asy", "Asx": "Asz", "J0": "J", "Iyy": "Iy", "Ixx": "Iz", "E": "E", "G": "G", "rho": "rho"}


class PlatformLoads(NumberedComponent):
    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        sizes, _, self.n_elem = platform_sizes(opt)
        n_dlc = opt["WISDEM"]["n_dlc"]
        n_member = opt["floating"]["members"]["n_members"]

        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            self.add_input(f"member{k}_{kname}:Px", np.zeros((sizes[k], n_dlc)), units="N/m")
            self.add_input(f"member{k}_{kname}:Py", np.zeros((sizes[k], n_dlc)), units="N/m")
            self.add_input(f"member{k}_{kname}:Pz", np.zeros((sizes[k], n_dlc)), units="N/m")
            self.add_input(f"member{k}_{kname}:qdyn", np.zeros((sizes[k], n_dlc)), units="Pa")

        self.add_output("platform_elem_Px1", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_Px2", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_Py1", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_Py2", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_Pz1", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_Pz2", NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_output("platform_elem_qdyn", NULL * np.ones((self.n_elem, n_dlc)), units="Pa")

    def compute(self, inputs, outputs):
        # Load in number of members
        opt = self.options["options"]
        n_dlc = opt["WISDEM"]["n_dlc"]
        n_member = opt["floating"]["members"]["n_members"]

        # Initialize running lists across all members
        elem_Px1 = np.array([])
        elem_Px2 = np.array([])
        elem_Py1 = np.array([])
        elem_Py2 = np.array([])
        elem_Pz1 = np.array([])
        elem_Pz2 = np.array([])
        elem_qdyn = np.array([])

        # Append all member data
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            n = np.where(inputs[f"member{k}_{kname}:qdyn"][:, 0] == NULL)[0][0]
            mem_qdyn, _ = util.nodal2sectional(inputs[f"member{k}_{kname}:qdyn"][:n, :])

            # The loads should come in with length n+1
            if n > 0:
                # Avoid the case that has null starting from first element
                n -= 1
            if k == 0:
                elem_Px1 = inputs[f"member{k}_{kname}:Px"][:n, :]
                elem_Px2 = inputs[f"member{k}_{kname}:Px"][1 : (n + 1), :]
                elem_Py1 = inputs[f"member{k}_{kname}:Py"][:n, :]
                elem_Py2 = inputs[f"member{k}_{kname}:Py"][1 : (n + 1), :]
                elem_Pz1 = inputs[f"member{k}_{kname}:Pz"][:n, :]
                elem_Pz2 = inputs[f"member{k}_{kname}:Pz"][1 : (n + 1), :]
                elem_qdyn = mem_qdyn
            else:
                elem_Px1 = np.vstack((elem_Px1, inputs[f"member{k}_{kname}:Px"][:n, :]))
                elem_Px2 = np.vstack((elem_Px2, inputs[f"member{k}_{kname}:Px"][1 : (n + 1), :]))
                elem_Py1 = np.vstack((elem_Py1, inputs[f"member{k}_{kname}:Py"][:n, :]))
                elem_Py2 = np.vstack((elem_Py2, inputs[f"member{k}_{kname}:Py"][1 : (n + 1), :]))
                elem_Pz1 = np.vstack((elem_Pz1, inputs[f"member{k}_{kname}:Pz"][:n, :]))
                elem_Pz2 = np.vstack((elem_Pz2, inputs[f"member{k}_{kname}:Pz"][1 : (n + 1), :]))
                elem_qdyn = np.vstack((elem_qdyn, mem_qdyn))

        # Store outputs
        nelem = elem_qdyn.shape[0]
        outputs["platform_elem_Px1"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_Px2"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_Py1"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_Py2"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_Pz1"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_Pz2"] = NULL * np.ones((self.n_elem, n_dlc))
        outputs["platform_elem_qdyn"] = NULL * np.ones((self.n_elem, n_dlc))

        outputs["platform_elem_Px1"][:nelem, :] = elem_Px1
        outputs["platform_elem_Px2"][:nelem, :] = elem_Px2
        outputs["platform_elem_Py1"][:nelem, :] = elem_Py1
        outputs["platform_elem_Py2"][:nelem, :] = elem_Py2
        outputs["platform_elem_Pz1"][:nelem, :] = elem_Pz1
        outputs["platform_elem_Pz2"][:nelem, :] = elem_Pz2
        outputs["platform_elem_qdyn"][:nelem, :] = elem_qdyn

    def setup_partials(self):
        for name in member_names(self.options["options"]):
            for d in ("Px", "Py", "Pz"):
                self.declare_numbered([f"platform_elem_{d}1", f"platform_elem_{d}2"], f"{name}:{d}")
            self.declare_numbered("platform_elem_qdyn", f"{name}:qdyn")

    def compute_partials(self, inputs, partials):
        opt = self.options["options"]
        n_dlc = opt["WISDEM"]["n_dlc"]
        J, nelem = Entries(), 0
        for name in member_names(opt):
            n = np.maximum(np.where(inputs[f"{name}:qdyn"][:, 0] == NULL)[0][0] - 1, 0)
            first = np.arange(n * n_dlc)  # at the first node of each element, for all load cases
            rows, second = nelem * n_dlc + first, first + n_dlc
            for d in ("Px", "Py", "Pz"):
                J.add(f"platform_elem_{d}1", f"{name}:{d}", rows, first)
                J.add(f"platform_elem_{d}2", f"{name}:{d}", rows, second)
            J.add("platform_elem_qdyn", f"{name}:qdyn", rows, first, 0.5)
            J.add("platform_elem_qdyn", f"{name}:qdyn", rows, second, 0.5)
            nelem += n
        self.set_numbered(partials, J)


class PlatformMasses:
    """Masses at nodes of the platform, besides the elements: transition piece, rigid bodies, and variable ballast of each member.

    Each is attached to the closest node with the offset of its center of mass, so that the total mass, its center and its
    inertia are exact.
    """

    def __init__(self, opt):
        self.names = [("transition_piece_mass", "transition_node", "transition_piece_I")]
        n_bodies = opt["floating"]["rigid_bodies"]["n_bodies"]
        self.names += [(f"rigid_body_{k}_mass", f"rigid_body_{k}_node", f"rigid_body_{k}_inertia") for k in range(n_bodies)]
        self.names += [tuple(f"{name}:variable_ballast_{k}" for k in ("mass", "cg", "I")) for name in member_names(opt)]

    def add_inputs(self, comp):
        for mass, cg, inertia in self.names:
            comp.add_input(mass, 0.0, units="kg")
            comp.add_input(cg, np.zeros(3), units="m")
            comp.add_input(inertia, np.zeros(3 if inertia.startswith("rigid") else 6), units="kg*m**2")

    def rows(self, inputs, nodes):
        """Closest node of each mass, and rows with its mass, offset and inertia for gradframe."""
        at = [util.closest_node(np.real(nodes), np.real(inputs[cg])) for _, cg, _ in self.names]
        rows = np.zeros((len(at), 10))
        for i, (mass, cg, inertia) in enumerate(self.names):
            rows[i, 0], rows[i, 1:4] = inputs[mass][0], inputs[cg] - nodes[at[i]]
            rows[i, 4 : 4 + inputs[inertia].size] = inputs[inertia]
        return at, rows


def platform_topology(inputs):
    """Numbers of nodes and elements, and the nodes of each element."""
    nnode = np.where(inputs["platform_nodes"][:, 0] == NULL)[0][0]
    nelem = np.where(inputs["platform_elem_n1"] == NULL)[0][0]
    conn = np.stack([np.int_(np.real(inputs["platform_elem_" + k][:nelem])) for k in ("n1", "n2")], axis=1)
    return nnode, nelem, conn


class PlatformBalance(MatrixFreeComponent):
    """
    Forces at the nodes of the platform that are in balance, for the structural analysis of a platform without supports.

    All directions are those of the platform, which has moved to its equilibrium with the loads of the turbine (see
    PlatformEquilibrium): weight, buoyancy, the change of buoyancy at the waterplanes, the mooring lines at the fairleads, and the
    turbine at the tower base.  The wind and wave loads along the members are not in this equilibrium.  They accelerate the
    platform, and the inertia of all masses balances them (inertia relief).

    Returns
    -------
    platform_node_force : numpy array[n_node, 6, n_dlc]
        forces (N) and moments (N*m) at the nodes, without the weight of the platform and the loads along its members
    platform_gravity : numpy array[3, n_dlc], [m/s**2]
        gravity in the directions of the platform, minus the acceleration of the origin
    platform_acceleration : numpy array[6, n_dlc]
        translational (m/s**2) and rotational (rad/s**2) acceleration.  Without waves it is zero, except for small differences
        between the weights and volumes of the members and those of the elements and nodes
    """

    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        _, self.n_node, self.n_elem = platform_sizes(opt)
        n_attach = len(kinds(opt["mooring"])[0])
        n_dlc = opt["WISDEM"]["n_dlc"]
        self.masses = PlatformMasses(opt)
        self.masses.add_inputs(self)

        self.add_input("platform_nodes", NULL * np.ones((self.n_node, 3)), units="m")
        self.add_input("platform_Fnode", NULL * np.ones((self.n_node, 3)), units="N")
        self.add_input("platform_waterplane_node", NULL * np.ones((self.n_node, 3)))
        self.add_input("platform_elem_n1", NULL * np.ones(self.n_elem))
        self.add_input("platform_elem_n2", NULL * np.ones(self.n_elem))
        self.add_input("platform_elem_A", NULL * np.ones(self.n_elem), units="m**2")
        self.add_input("platform_elem_Ixx", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_input("platform_elem_Iyy", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_input("platform_elem_rho", NULL * np.ones(self.n_elem), units="kg/m**3")
        for k in ("Px1", "Px2", "Py1", "Py2", "Pz1", "Pz2"):
            self.add_input("platform_elem_" + k, NULL * np.ones((self.n_elem, n_dlc)), units="N/m")

        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("platform_offset", np.zeros((6, n_dlc)))
        self.add_input("mooring_load", np.zeros((n_attach, 3, n_dlc)), units="N")
        self.add_input("mooring_fairlead_joints", np.zeros((n_attach, 3)), units="m")
        self.add_input("turbine_F", np.zeros((3, n_dlc)), units="N")
        self.add_input("turbine_M", np.zeros((3, n_dlc)), units="N*m")
        self.add_input("turbine_mass", 0.0, units="kg")
        self.add_input("turbine_cg", np.zeros(3), units="m")
        self.add_input("turbine_I", np.zeros(6), units="kg*m**2")

        self.add_output("platform_node_force", np.zeros((self.n_node, 6, n_dlc)))
        self.add_output("platform_gravity", np.zeros((3, n_dlc)), units="m/s**2")
        self.add_output("platform_acceleration", np.zeros((6, n_dlc)))

    def compute(self, inputs, outputs):
        nnode, nelem, conn = platform_topology(inputs)
        xyz = inputs["platform_nodes"][:nnode]
        itrans = util.closest_node(np.real(xyz), np.real(inputs["transition_node"]))
        fairleads = [util.closest_node(np.real(xyz), np.real(x)) for x in inputs["mooring_fairlead_joints"]]
        ends = xyz[conn]  # (elements, 2, 3)
        d = ends[:, 1] - ends[:, 0]
        length = np.sqrt(np.sum(d**2, axis=1))
        axes = np.stack([util.member_axes(v) for v in d])

        # Masses: half of each element at its two nodes, the masses at nodes, and the turbine, whose inertia is about its base
        half = 0.5 * inputs["platform_elem_rho"][:nelem] * inputs["platform_elem_A"][:nelem] * length
        lumped = np.zeros(nnode)
        np.add.at(lumped, conn[:, 0], half)
        np.add.at(lumped, conn[:, 1], half)
        # The inertia of the elements about their axes, which is the only one that a single vertical member has in yaw
        # J0 is the torsion constant, which is smaller than this polar moment for rectangular members
        polar = inputs["platform_elem_Ixx"][:nelem] + inputs["platform_elem_Iyy"][:nelem]
        half = 0.5 * inputs["platform_elem_rho"][:nelem] * polar * length
        spin = np.zeros((nnode, 3, 3))
        for i in (0, 1):
            np.add.at(spin, conn[:, i], half[:, np.newaxis, np.newaxis] * axes[:, 0, :, np.newaxis] * axes[:, 0, np.newaxis, :])
        at, rows = self.masses.rows(inputs, xyz)
        m_turb, arm = inputs["turbine_mass"][0], inputs["turbine_cg"] - inputs["transition_node"]
        I_turb = inputs["turbine_I"] - m_turb * util.unassembleI(np.dot(arm, arm) * np.eye(3) - np.outer(arm, arm))
        at = at + [itrans]
        rows = np.concatenate((rows, np.concatenate((np.array([m_turb]), inputs["turbine_cg"] - xyz[itrans], I_turb))[np.newaxis]))
        center = xyz[at] + rows[:, 1:4]
        M = sum(util.matrix_at_origin(m * np.eye(3), x) for m, x in zip(lumped, xyz))
        M = M + sum(util.mass_matrix(r[0], x, r[4:]) for r, x in zip(rows, center))
        M[3:, 3:] = M[3:, 3:] + spin.sum(axis=0)
        platform = (M - util.mass_matrix(rows[-1, 0], center[-1], rows[-1, 4:]))[:, :3]  # force and moment of its weight

        rho = inputs["rho_water"][0]
        area, Ix, Iy = inputs["platform_waterplane_node"][:nnode].T
        buoyancy = inputs["platform_Fnode"][:nnode, 2]
        for k in range(inputs["platform_offset"].shape[1]):
            x = inputs["platform_offset"][:, k]
            R = rotation(x[3:])
            up = R[2]  # the global z-direction
            F = np.zeros((nnode, 6))

            # Buoyancy, which changes with the rise of the waterplanes
            rise = x[2] + xyz[:, 0] * up[0] + xyz[:, 1] * up[1]
            F[:, :3] = np.outer(buoyancy - rho * gravity * area * rise, up)
            tilt = np.stack((Iy * up[0], Ix * up[1], np.zeros(nnode)), axis=1)
            F[:, 3:] = -rho * gravity * np.cross(tilt, up)

            # Mooring lines
            for i, joint, load in zip(fairleads, inputs["mooring_fairlead_joints"], inputs["mooring_load"][:, :, k]):
                F[i] = F[i] + wrench(joint - xyz[i], R.T @ load)

            # Turbine
            down = -gravity * up
            Ft, Mt = turbine_external(inputs["turbine_F"][:, k], inputs["turbine_M"][:, k], m_turb, arm)
            Ft, base = R.T @ Ft, inputs["transition_node"] - xyz[itrans]
            F[itrans] = F[itrans] + wrench(base, Ft) + np.concatenate((np.zeros(3), R.T @ Mt)) + wrench(base + arm, m_turb * down)

            # Sum of all loads about the origin, with the ones along the elements
            total = np.concatenate((F[:, :3].sum(axis=0), F[:, 3:].sum(axis=0) + np.sum(np.cross(xyz, F[:, :3]), axis=0)))
            P = [np.stack([inputs[f"platform_elem_P{c}{i}"][:nelem, k] for c in "xyz"], axis=1) for i in (1, 2)]
            P = [np.einsum("ij,ijk->ik", p, axes) * length[:, np.newaxis] for p in P]  # global directions
            for p, near, far in ((P[0], 0, 1), (P[1], 1, 0)):  # a load that decreases to zero at the other end
                total = total + np.concatenate((0.5 * p.sum(axis=0), np.sum(np.cross(ends[:, near] / 3.0 + ends[:, far] / 6.0, p), axis=0)))
            total = total + platform @ down

            # The acceleration of the origin acts like gravity.  The rotational one gives forces at the masses
            a = np.linalg.solve(M, total)
            F[:, :3] = F[:, :3] - lumped[:, np.newaxis] * np.cross(a[3:], xyz)
            F[:, 3:] = F[:, 3:] - spin @ a[3:]
            for i, r, c in zip(at, rows, center):
                force = -r[0] * np.cross(a[3:], c)
                F[i] = F[i] + wrench(c - xyz[i], force) - np.concatenate((np.zeros(3), util.assembleI(r[4:]) @ a[3:]))
            F[itrans] = F[itrans] + wrench(center[-1] - xyz[itrans], -m_turb * a[:3])

            outputs["platform_node_force"][:, :, k] = 0.0
            outputs["platform_node_force"][:nnode, :, k] = F
            outputs["platform_gravity"][:, k] = down - a[:3]
            outputs["platform_acceleration"][:, k] = a

    def setup_partials(self):
        self.declare_partials("*", [k for k in self._var_rel_names["input"] if k not in ("platform_elem_n1", "platform_elem_n2")])


class FrameAnalysis(NumberedComponent):
    """
    Static analysis of the platform with gradframe, for all load cases.

    The platform floats: its loads from PlatformBalance are in balance, so that it needs no support.  One node is held, which
    only takes out the rigid motions, and its reaction is zero.
    """

    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        _, self.n_node, self.n_elem = platform_sizes(opt)
        n_dlc = opt["WISDEM"]["n_dlc"]
        self.masses = PlatformMasses(opt)
        self.masses.add_inputs(self)

        self.add_input("platform_nodes", NULL * np.ones((self.n_node, 3)), units="m")
        self.add_input("platform_elem_n1", NULL * np.ones(self.n_elem, dtype=np.int_))
        self.add_input("platform_elem_n2", NULL * np.ones(self.n_elem, dtype=np.int_))
        self.add_input("platform_elem_A", NULL * np.ones(self.n_elem), units="m**2")
        self.add_input("platform_elem_Asx", NULL * np.ones(self.n_elem), units="m**2")
        self.add_input("platform_elem_Asy", NULL * np.ones(self.n_elem), units="m**2")
        self.add_input("platform_elem_Ixx", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_input("platform_elem_Iyy", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_input("platform_elem_J0", NULL * np.ones(self.n_elem), units="kg*m**2")
        self.add_input("platform_elem_rho", NULL * np.ones(self.n_elem), units="kg/m**3")
        self.add_input("platform_elem_E", NULL * np.ones(self.n_elem), units="Pa")
        self.add_input("platform_elem_G", NULL * np.ones(self.n_elem), units="Pa")
        for k in ("Px1", "Px2", "Py1", "Py2", "Pz1", "Pz2"):
            self.add_input("platform_elem_" + k, NULL * np.ones((self.n_elem, n_dlc)), units="N/m")
        self.add_input("platform_node_force", np.zeros((self.n_node, 6, n_dlc)))
        self.add_input("platform_gravity", np.zeros((3, n_dlc)), units="m/s**2")

        for k in ("Fz", "Vx", "Vy"):
            self.add_output("platform_" + k, NULL * np.ones((self.n_elem, n_dlc)), units="N")
        for k in ("Mxx", "Myy", "Mzz"):
            self.add_output("platform_" + k, NULL * np.ones((self.n_elem, n_dlc)), units="N*m")

    def model(self, inputs):
        """The model of gradframe."""
        opt = self.options["options"]
        nnode, nelem, conn = platform_topology(inputs)
        xyz = inputs["platform_nodes"][:nnode]
        section = np.stack([inputs["platform_elem_" + k][:nelem] for k in COLUMNS], axis=1)
        section = section[:, np.argsort([SECTION[k] for k in COLUMNS.values()])]

        cases = []
        for k in range(opt["WISDEM"]["n_dlc"]):
            ends = [np.zeros((nelem, 1)), np.ones((nelem, 1))]
            loads = [np.stack([inputs[f"platform_elem_P{d}{i}"][:nelem, k] for d in "xyz"], axis=1) for i in (1, 2)]
            load = np.concatenate(ends + loads, axis=1)
            force = inputs["platform_node_force"][:nnode, :, k]
            cases.append(dict(gravity=inputs["platform_gravity"][:, k], node_force=force, dist_load=(np.arange(nelem), load)))

        frame3dd_opt = opt["WISDEM"]["FloatingSE"]["frame3dd"]
        itrans = util.closest_node(xyz, inputs["transition_node"])
        return frame_model(
            xyz, conn, section, {itrans: "all"}, masses=self.masses.rows(inputs, xyz), cases=cases,
            shear=frame3dd_opt["shear"], geometric=frame3dd_opt["geom"],
        )  # fmt: skip

    def compute(self, inputs, outputs):
        nelem = platform_topology(inputs)[1]
        model = self.model(inputs)
        for name in FORCES:
            outputs["platform_" + name] = NULL * np.ones(outputs["platform_" + name].shape)
        for k in range(self.options["options"]["WISDEM"]["n_dlc"]):
            static = model.static(k)
            for name, (i, sign) in FORCES.items():
                outputs["platform_" + name][:nelem, k] = sign * static.end_forces[:, i]

    def setup_partials(self):
        loads = [f"platform_elem_P{d}{i}" for d in "xyz" for i in (1, 2)]
        self.declare_numbered(
            ["platform_" + k for k in FORCES],
            ["platform_nodes", "platform_node_force", "platform_gravity"] + ["platform_elem_" + k for k in COLUMNS] + loads
            + [k for names in self.masses.names for k in names],
        )  # fmt: skip

    def compute_partials(self, inputs, partials):
        n_dlc = self.options["options"]["WISDEM"]["n_dlc"]
        nnode, nelem, _ = platform_topology(inputs)
        model = self.model(inputs)
        at_nodes, rows = self.masses.rows(inputs, inputs["platform_nodes"][:nnode])
        elem, c3, xyz = np.arange(nelem), np.arange(3), np.arange(3 * nnode).reshape(nnode, 3)
        J = Entries()
        for k in range(n_dlc):
            model.static(k)
            links = Links(model)
            used = {}  # positions in the inputs for the columns of links

            def link(array, index, wrt, cols, at, values=1.0):
                links.add(array, index, wrt, cols, values)
                used[wrt] = at

            case = "case{}.".format(k)
            link("xyz", (), "platform_nodes", xyz, np.arange(3 * nnode))
            for name, column in COLUMNS.items():
                link("section", (elem, SECTION[column]), "platform_elem_" + name, elem, elem)
            for i, (mass, cg, inertia) in enumerate(self.masses.names):
                if inputs[mass][0] == 0.0 and mass.endswith("ballast_mass"):  # members without a tank
                    continue
                n = inputs[inertia].size
                link("point_mass", (i, 0), mass, 0, np.arange(1))
                link("point_mass", (i, c3 + 1), cg, c3, c3)
                link("point_mass", (i, c3 + 1), "platform_nodes", xyz[at_nodes[i]], np.arange(3 * nnode), -1.0)
                link("point_mass", (i, np.arange(4, 4 + n)), inertia, np.arange(n), np.arange(n))
            cols = np.arange(6 * nnode)
            link(case + "node_force", (), "platform_node_force", cols.reshape(nnode, 6), cols * n_dlc + k)
            link(case + "gravity", (), "platform_gravity", c3, c3 * n_dlc + k)
            for i, name in enumerate([f"platform_elem_P{d}{end}" for end in (1, 2) for d in "xyz"]):
                link(case + "dist_load", (elem, 2 + i), name, elem, elem * n_dlc + k)

            forces = case + "end_forces"
            D = links.jacobian([forces], {wrt: at.size for wrt, at in used.items()})
            for wrt, at in used.items():
                for name, (i, sign) in FORCES.items():
                    J.add("platform_" + name, wrt, (elem * n_dlc + k)[:, np.newaxis], at, sign * D[forces, wrt][i::12])
        self.set_numbered(partials, J)


class TowerModal(ExplicitComponent):
    """
    Frequencies and mode shapes of the tower on a floating platform, with gradframe

    Parameters
    ----------
    z_full : numpy array[npts], [m]
        location along cylinder. start at bottom and go to top
    TODO: not needed?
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
    """

    def initialize(self):
        self.options.declare("n_full")
        self.options.declare("frame3dd_opt")

    def setup(self):
        n_full = self.options["n_full"]

        # cross-sectional data along cylinder.
        self.add_input("tower_xyz", np.zeros((n_full, 3)), units="m")
        self.add_input("tower_A", np.zeros(n_full - 1), units="m**2")
        self.add_input("tower_Asx", np.zeros(n_full - 1), units="m**2")
        self.add_input("tower_Asy", np.zeros(n_full - 1), units="m**2")
        self.add_input("tower_Ixx", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("tower_Iyy", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("tower_J0", np.zeros(n_full - 1), units="kg*m**2")
        self.add_input("tower_rho", np.zeros(n_full - 1), units="kg/m**3")
        self.add_input("tower_E", np.zeros(n_full - 1), units="Pa")
        self.add_input("tower_G", np.zeros(n_full - 1), units="Pa")
        self.add_output("tower_L", np.zeros(n_full - 1), units="m")

        self.add_input("rna_mass", val=0.0, units="kg")
        self.add_input("rna_I", np.zeros(6), units="kg*m**2")
        self.add_input("rna_cg", np.zeros(3), units="m")
        self.add_input("platform_mass", 0.0, units="kg")
        self.add_input("platform_added_mass", np.zeros((6, 6)), units="kg")
        self.add_input("platform_total_center_of_mass", np.zeros(3), units="m")
        self.add_input("platform_I_total", np.zeros(6), units="kg*m**2")
        self.add_input("mooring_stiffness", np.zeros((6, 6)), units="N/m")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("platform_displacement", 0.0, units="m**3")
        self.add_input("platform_center_of_buoyancy", np.zeros(3), units="m")
        self.add_input("platform_waterplane", np.zeros(6))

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

    def setup_partials(self):
        self.declare_partials("*", "*")
        n = self.options["n_full"] - 1
        rows, cols = np.repeat(np.arange(n), 6), (np.arange(6) + 3 * np.arange(n)[:, np.newaxis]).ravel()
        self.declare_partials("tower_L", "*", dependent=False)
        self.declare_partials("tower_L", "tower_xyz", rows=rows, cols=cols)

    water = ["rho_water", "platform_displacement", "platform_center_of_buoyancy", "platform_waterplane"]

    def model(self, inputs):
        """The model of gradframe: a chain of elements with the platform at its first node.

        The platform is a rigid mass, with the added mass and with the stiffness of buoyancy and mooring lines for motions of the
        origin, which moves with the node.
        """
        geom = self.options["frame3dd_opt"]["geom"]
        xyz = inputs["tower_xyz"]
        n = len(xyz)
        section = np.stack([inputs["tower_" + k] for k in COLUMNS], axis=1)
        section = section[:, np.argsort([SECTION[k] for k in COLUMNS.values()])]

        # The platform and the RNA, whose inertia is about the tower top
        rows = np.zeros((2, 10))
        rows[0, 0], rows[0, 4:] = inputs["platform_mass"][0], inputs["platform_I_total"]
        rows[0, 1:4] = inputs["platform_total_center_of_mass"] - xyz[0]
        rows[1], self._rna_partials = mass_about_node(inputs["rna_mass"][0], inputs["rna_cg"], inputs["rna_I"])

        # All masses, and their positions relative to the tower base
        L = np.sqrt(np.sum(np.diff(xyz, axis=0) ** 2, axis=1))
        m = np.concatenate((inputs["tower_rho"] * inputs["tower_A"] * L, rows[::-1, 0]))
        top, base = xyz[-1] - xyz[0] + rows[1, 1:4], rows[0, 1:4]
        arm = np.concatenate((0.5 * (xyz[1:] + xyz[:-1]) - xyz[0], np.stack((top, base))))
        moment = m @ arm

        # Buoyancy carries the weight, at the first node.  It only changes the modes with geometric stiffness (geom)
        force = np.zeros((n, 6))
        force[0, 2], force[0, 3], force[0, 4] = gravity * m.sum(), gravity * moment[1], -gravity * moment[0]

        matrix = np.zeros((1, 75))
        matrix[0, :3] = -xyz[0]
        K = self.support(*(inputs[k] for k in self.water + ["mooring_stiffness"]))
        # The weights tilt the platform with their heights above the origin.  With geometric stiffness the model has the part of
        # the heights above the first node
        K[[3, 4], [3, 4]] -= gravity * (m.sum() * xyz[0, 2] + (0.0 if geom else moment[2]))
        matrix[0, 3:39] = K.ravel()
        matrix[0, 39:] = inputs["platform_added_mass"].ravel()

        return frame_model(
            xyz, np.c_[np.arange(n - 1), np.arange(1, n)], section, {}, masses=([0, n - 1], rows), matrices=([0], matrix),
            cases=[dict(gravity=np.array([0.0, 0.0, -gravity]), node_force=force)],
            shear=self.options["frame3dd_opt"]["shear"], geometric=geom,
        )  # fmt: skip

    def support(self, rho, displacement, cb, waterplane, mooring):
        """Stiffness of buoyancy and mooring lines."""
        K = hydrostatic_stiffness(rho[0], displacement[0], cb, waterplane) + mooring
        return 0.5 * (K + K.T)

    def modes(self, model):
        """Modes, with enough of them to leave out 6 rigid-body modes, and the ones along x and y and about z."""
        modes = model.modes(3 * NFREQ)
        names = ("fore_aft", "side_side", "torsion")
        return modes, {name: ModeShapes(modes, i, NFREQ // 2, supports=False) for i, name in enumerate(names)}

    def compute(self, inputs, outputs):
        outputs["tower_L"] = np.sqrt(np.sum(np.diff(inputs["tower_xyz"], axis=0) ** 2, axis=1))
        modes, shapes = self.modes(self.model(inputs))
        freq = modes.freq[~modes.is_rigid]
        outputs["f1"], outputs["f2"] = freq[0], freq[1]
        outputs["structural_frequencies"] = freq[:NFREQ]
        # Mode shapes for ElastoDyn, relative to the motion of the tower base
        for name, v in shapes.items():
            outputs[name + "_freqs"], outputs[name + "_modes"] = v.freq, v.coeffs

    def links(self, model, inputs):
        """How the arrays of the model depend on the inputs."""
        geom = self.options["frame3dd_opt"]["geom"]
        xyz = inputs["tower_xyz"]
        n = len(xyz)
        elem, c3, c6 = np.arange(n - 1), np.arange(3), np.arange(6)
        links = Links(model)
        links.add("xyz", (), "tower_xyz", np.arange(3 * n).reshape(n, 3))
        for name, column in COLUMNS.items():
            links.add("section", (elem, SECTION[column]), "tower_" + name, elem)

        # The platform and the RNA as masses
        links.add("point_mass", (0, 0), "platform_mass", 0)
        links.add("point_mass", (0, c3 + 1), "platform_total_center_of_mass", c3)
        links.add("point_mass", (0, c3 + 1), "tower_xyz", c3, -1.0)  # the first node
        links.add("point_mass", (0, c6 + 4), "platform_I_total", c6)
        for i, (wrt, size) in enumerate((("rna_mass", 1), ("rna_cg", 3), ("rna_I", 6))):
            first = (0, 1, 4)[i]
            links.add("point_mass", (1, np.arange(10)[:, np.newaxis]), wrt, np.arange(size), self._rna_partials[:, first : first + size])

        # Added mass, buoyancy and mooring lines
        links.add("node_matrix", (0, c3), "tower_xyz", c3, -1.0)
        links.add("node_matrix", (0, np.arange(39, 75)), "platform_added_mass", np.arange(36))
        names = self.water + ["mooring_stiffness"]
        for j, wrt in enumerate(names):
            for i in range(inputs[wrt].size):
                x = [inputs[k].astype(complex) for k in names]
                x[j].flat[i] += 1j * STEP
                with np.complex_step():
                    dK = self.support(*x).imag / STEP
                links.add("node_matrix", (0, np.arange(3, 39)), wrt, np.full(36, i), dK.ravel())

        # The weight, with the derivatives of its sums over masses and masses times arms
        d = np.diff(xyz, axis=0)
        L = np.sqrt(np.sum(d**2, axis=1))
        rho, A, platform, rna = inputs["tower_rho"], inputs["tower_A"], inputs["platform_mass"][0], inputs["rna_mass"][0]
        arm = 0.5 * (xyz[1:] + xyz[:-1]) - xyz[0]
        m, top, base = rho * A * L, xyz[-1] - xyz[0] + inputs["rna_cg"], inputs["platform_total_center_of_mass"] - xyz[0]
        height = xyz[0, 2]

        def weight(wrt, cols, dm, dmoment):
            """dm : derivatives of the mass, and dmoment : (3, size) of the mass times its arm."""
            tilt = height * dm + (0.0 if geom else dmoment[2])
            links.add("node_matrix", (0, np.array([[24], [31]])), wrt, cols, -gravity * tilt)  # the rows of roll and pitch
            if geom:
                links.add("case0.node_force", (0, 2), wrt, cols, gravity * dm)
                links.add("case0.node_force", (0, 3), wrt, cols, gravity * dmoment[1])
                links.add("case0.node_force", (0, 4), wrt, cols, -gravity * dmoment[0])

        weight("tower_rho", elem, A * L, (A * L)[np.newaxis, :] * arm.T)
        weight("tower_A", elem, rho * L, (rho * L)[np.newaxis, :] * arm.T)
        dm, moment = np.zeros((n, 3)), np.zeros((3, n, 3))
        for i, sign in ((elem, -1.0), (elem + 1, 1.0)):
            change = sign * (rho * A / L)[:, np.newaxis] * d
            dm[i] += change
            moment[:, i] += arm.T[:, :, np.newaxis] * change
            moment[c3[:, np.newaxis], i, c3[:, np.newaxis]] += 0.5 * m
        moment[c3, 0, c3] -= m.sum() + rna + platform
        moment[c3, -1, c3] += rna
        weight("tower_xyz", np.arange(3 * n), dm.ravel(), moment.reshape(3, -1))
        links.add("node_matrix", (0, np.array([24, 31])), "tower_xyz", 2, -gravity * (m.sum() + rna + platform))
        weight("rna_mass", np.arange(1), np.ones(1), top[:, np.newaxis])
        weight("rna_cg", c3, np.zeros(3), rna * np.eye(3))
        weight("platform_mass", np.arange(1), np.ones(1), base[:, np.newaxis])
        weight("platform_total_center_of_mass", c3, np.zeros(3), platform * np.eye(3))
        return links

    def compute_partials(self, inputs, partials):
        d = np.diff(inputs["tower_xyz"], axis=0)
        d = d / np.sqrt(np.sum(d**2, axis=1))[:, np.newaxis]
        partials["tower_L", "tower_xyz"] = np.c_[-d, d].ravel()

        model = self.model(inputs)
        modes, shapes = self.modes(model)
        links = self.links(model, inputs)
        sizes = {k: inputs[k].size for k in inputs}
        J = links.jacobian(["freq", "shapes"], sizes)
        elastic = np.flatnonzero(~modes.is_rigid)[:NFREQ]
        for wrt in sizes:
            freq = J["freq", wrt][elastic]
            partials["structural_frequencies", wrt] = freq
            partials["f1", wrt], partials["f2", wrt] = freq[0], freq[1]
            for name, v in shapes.items():
                partials[name + "_freqs", wrt], partials[name + "_modes", wrt] = v.jacobian(links, J["freq", wrt], wrt)


def slopes(f, x):
    """Derivatives of f(x), whose numbers each depend on the numbers at the same place in the arrays of the dictionary x."""
    x = {k: v.astype(complex) for k, v in x.items()}  # all of them, because parts of arrays are replaced by others
    with np.complex_step():
        return {k: np.imag(f({**x, k: x[k] + 1j * STEP})) / STEP for k in x}


class FloatingPost(NumberedComponent):
    """
    Stress and buckling utilization of all elements of the platform.

    Circular members have a diameter and zeros for the side lengths, and rectangular members the other way around.  The
    stiff connections inside of joints are not real structure: they pass all checks with a utilization of zero.  Buckling
    is checked for each member with the sum of the lengths of its elements outside of joints, times `platform_elem_k_buckling`
    for circular members: 1 if other members hold both ends, and 2 if one end is free.  The shell of an element buckles
    over its length, or over the distance between ring stiffeners if that is shorter.
    """

    def initialize(self):
        self.options.declare("options")
        self.options.declare("shape", default=None)
        self.options.declare("n_dlc")
        self.options.declare("n_elem")

    def setup(self):
        n_dlc = self.options["n_dlc"]
        n_elem = self.options["n_elem"]

        self.add_input("platform_elem_L", NULL * np.ones(n_elem), units="m")
        self.add_input("platform_elem_D", NULL * np.ones(n_elem), units="m")
        self.add_input("platform_elem_a", NULL * np.ones(n_elem), units="m")
        self.add_input("platform_elem_b", NULL * np.ones(n_elem), units="m")
        self.add_input("platform_elem_t", NULL * np.ones(n_elem), units="m")
        self.add_input("platform_elem_A", NULL * np.ones(n_elem), units="m**2")
        self.add_input("platform_elem_Asx", NULL * np.ones(n_elem), units="m**2")
        self.add_input("platform_elem_Asy", NULL * np.ones(n_elem), units="m**2")
        self.add_input("platform_elem_Ixx", NULL * np.ones(n_elem), units="kg*m**2")
        self.add_input("platform_elem_Iyy", NULL * np.ones(n_elem), units="kg*m**2")
        self.add_input("platform_elem_J0", NULL * np.ones(n_elem), units="kg*m**2")
        self.add_input("platform_elem_E", NULL * np.ones(n_elem), units="Pa")
        self.add_input("platform_elem_G", NULL * np.ones(n_elem), units="Pa")
        self.add_input("platform_elem_TorsC", NULL * np.ones(n_elem), units="m**3")
        self.add_input("platform_elem_sigma_y", NULL * np.ones(n_elem), units="Pa")
        self.add_input("platform_elem_L_bay", NULL * np.ones(n_elem), units="m")
        self.add_discrete_input("platform_elem_memid", [-1] * n_elem)
        self.add_discrete_input("platform_elem_k_buckling", [2.0] * n_elem)
        self.add_input("platform_elem_qdyn", NULL * np.ones((n_elem, n_dlc)), units="Pa")

        # Processed Frame3DD/OpenFAST outputs
        self.add_input("platform_Fz", NULL * np.ones((n_elem, n_dlc)), units="N")
        self.add_input("platform_Vx", NULL * np.ones((n_elem, n_dlc)), units="N")
        self.add_input("platform_Vy", NULL * np.ones((n_elem, n_dlc)), units="N")
        self.add_input("platform_Mxx", NULL * np.ones((n_elem, n_dlc)), units="N*m")
        self.add_input("platform_Myy", NULL * np.ones((n_elem, n_dlc)), units="N*m")
        self.add_input("platform_Mzz", NULL * np.ones((n_elem, n_dlc)), units="N*m")

        self.add_output("constr_platform_stress", NULL * np.ones((n_elem, n_dlc)))
        self.add_output("constr_platform_shell_buckling", NULL * np.ones((n_elem, n_dlc)))
        self.add_output("constr_platform_global_buckling", NULL * np.ones((n_elem, n_dlc)))

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        opt = self.options["options"]
        n_dlc = self.options["n_dlc"]
        gamma_f, gamma_m, gamma_n, gamma_b = (opt["gamma_" + k] for k in "fmnb")
        gamma = gamma_f * gamma_m * gamma_n

        nelem = np.flatnonzero(inputs["platform_elem_D"] == NULL)[0]
        elem = lambda name: inputs["platform_elem_" + name][:nelem]
        load = lambda name: inputs["platform_" + name][:nelem, :]
        d, a, b, t = elem("D"), elem("a"), elem("b"), elem("t")
        L, A, Ixx, Iyy, sigma_y = elem("L"), elem("A"), elem("Ixx"), elem("Iyy"), elem("sigma_y")
        Fz, Vx, Vy, Mxx, Myy, Mzz = (load(k) for k in ("Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz"))
        qdyn = elem("qdyn")
        memid = np.asarray(discrete_inputs["platform_elem_memid"][:nelem])
        k_buckling = np.asarray(discrete_inputs["platform_elem_k_buckling"][:nelem])
        column = lambda x: x[:, np.newaxis]

        for k in ("stress", "shell_buckling", "global_buckling"):
            outputs["constr_platform_" + k] = NULL * np.ones((self.options["n_elem"], n_dlc))
            outputs["constr_platform_" + k][:nelem, :] = 0.0

        # Circular members
        i = np.flatnonzero(np.real(d) > 1.5 * GHOST_SIZE)
        if i.size > 0:
            r = 0.5 * d[i]
            M = np.sqrt(Mxx[i] ** 2 + Myy[i] ** 2)
            V = np.sqrt(Vx[i] ** 2 + Vy[i] ** 2)
            axial = np.abs(Fz[i]) / column(A[i]) + M * column(r / Iyy[i])
            shear = np.abs(Mzz[i]) * column(r / elem("J0")[i]) + V / column(elem("Asx")[i])
            hoop = util_con.hoopStress(column(d[i]), column(t[i]), qdyn[i])
            outputs["constr_platform_stress"][i, :] = util_con.TubevonMisesStressUtilization(
                axial, hoop, shear, gamma, column(sigma_y[i])
            )

            # DNV-GL CP202
            for m in np.unique(memid[i]):
                j = np.flatnonzero(memid[i] == m)
                e = i[j]
                bay = np.minimum(L[e], elem("L_bay")[e])
                check = util_dnvgl.CylinderBuckling(
                    bay, d[e], t[e], E=elem("E")[e], G=elem("G")[e], sigma_y=sigma_y[e], gamma=gamma_f * gamma_b, gamma_f=gamma_f,
                    mod_length=np.sum(bay) - np.sum(L[e]), A=A[e], I=Iyy[e], k=k_buckling[e],
                    ring_stiffeners=bool(np.any(bay < L[e])),
                )  # fmt: skip
                for k in range(n_dlc):
                    results = check.run_buckling_checks(Fz[e, k], M[j, k], hoop[j, k], shear[j, k])
                    outputs["constr_platform_shell_buckling"][e, k] = results["Shell"]
                    outputs["constr_platform_global_buckling"][e, k] = results["Global"]

        # Rectangular members: side a is along x and side b along y
        i = np.flatnonzero(np.real(a) > 1.5 * GHOST_SIZE)
        if i.size > 0:
            axial = (
                np.abs(Fz[i]) / column(A[i])
                + np.abs(Mxx[i]) * column(0.5 * b[i] / Ixx[i])
                + np.abs(Myy[i]) * column(0.5 * a[i] / Iyy[i])
            )
            torsion = np.abs(Mzz[i]) / column(elem("TorsC")[i])
            shear_x = torsion + np.abs(Vx[i]) / column(elem("Asx")[i])
            shear_y = torsion + np.abs(Vy[i]) / column(elem("Asy")[i])
            transverse = -qdyn[i] * column(0.5 * np.maximum(a[i], b[i]) / t[i])
            outputs["constr_platform_stress"][i, :] = util_euro.YieldCriterionEurocode(
                axial, transverse, np.sqrt(shear_x**2 + shear_y**2), gamma, column(sigma_y[i])
            )

            # Eurocode, without shell buckling
            for m in np.unique(memid[i]):
                e = i[memid[i] == m]
                check = util_euro.memberBuckling(
                    a[e], b[e], t[e], L[e].sum(), A[e], Ixx[e], Iyy[e], E=elem("E")[e], G=elem("G")[e], sigma_y=sigma_y[e], gamma_m=gamma_m
                )
                for k in range(n_dlc):
                    outputs["constr_platform_global_buckling"][e, k] = check.utilization(
                        gamma_f * Fz[e, k], gamma_f * Mxx[e, k], gamma_f * Myy[e, k]
                    )

    loads = ("qdyn", "Fz", "Vx", "Vy", "Mxx", "Myy", "Mzz")

    def setup_partials(self):
        shape = self.options["shape"] or ("circular", "rectangular")
        stress, shell, buckling = set(), set(), set()
        if "circular" in shape:
            stress |= {"D", "t", "A", "Asx", "Iyy", "J0", "sigma_y", *self.loads}
            shell |= {"L", "L_bay", "D", "t", "Asx", "Iyy", "J0", "E", "G", "sigma_y", *self.loads}
            buckling |= shell | {"A"}
        if "rectangular" in shape:
            stress |= {"a", "b", "t", "A", "Asx", "Asy", "Ixx", "Iyy", "TorsC", "sigma_y", *self.loads}
            buckling |= {"L", "a", "b", "t", "A", "Ixx", "Iyy", "E", "G", "sigma_y", "Fz", "Mxx", "Myy"}
        for of, wrt in (("stress", stress), ("shell_buckling", shell), ("global_buckling", buckling)):
            self.declare_numbered("constr_platform_" + of, [self.input_name(k) for k in sorted(wrt)])

    def input_name(self, k):
        return ("platform_" if k in self.loads and k != "qdyn" else "platform_elem_") + k

    def compute_partials(self, inputs, partials, discrete_inputs):
        n_dlc = self.options["n_dlc"]
        nelem = np.flatnonzero(inputs["platform_elem_D"] == NULL)[0]
        memid = np.asarray(discrete_inputs["platform_elem_memid"][:nelem])
        J = Entries()
        for size, partials_of in (("D", self.circular_partials), ("a", self.rectangular_partials)):
            i = np.flatnonzero(inputs["platform_elem_" + size][:nelem] > 1.5 * GHOST_SIZE)
            if i.size == 0:
                continue

            # One row for each element and load case
            elem, case = np.repeat(i, n_dlc), np.tile(np.arange(n_dlc), i.size)
            x = {}
            for k in ("L", "L_bay", "D", "a", "b", "t", "A", "Asx", "Asy", "Ixx", "Iyy", "J0", "TorsC", "E", "G", "sigma_y", *self.loads):
                v = inputs[self.input_name(k)]
                x[k] = v[elem, case] if k in self.loads else v[elem]
            x["k_buckling"] = np.asarray(discrete_inputs["platform_elem_k_buckling"])[elem]
            _, group = np.unique(memid[elem] * n_dlc + case, return_inverse=True)
            stress, shell, buckling, member = partials_of(x, group)

            rows = elem * n_dlc + case
            cols = lambda k: rows if k in self.loads else elem
            for of, d in (("stress", stress), ("shell_buckling", shell), ("global_buckling", buckling)):
                for k, v in d.items():
                    J.add("constr_platform_" + of, self.input_name(k), rows, cols(k), v)
            # Global buckling depends on all elements of a member
            same = [np.flatnonzero(group == g) for g in range(group.max() + 1)]
            p, q = (np.concatenate(v) for v in zip(*((np.repeat(g, g.size), np.tile(g, g.size)) for g in same)))
            for change, d in member:
                for k, v in d.items():
                    J.add("constr_platform_global_buckling", self.input_name(k), rows[p], cols(k)[q], change[p] * v[q])
        self.set_numbered(partials, J)

    def circular_partials(self, x, group):
        """Derivatives of the utilizations of circular elements.

        Parameters
        ----------
        x : dict, inputs with one value for each element and load case
        group : numbers for the member and load case of each of them

        Returns
        -------
        stress, shell, buckling : dict, derivatives with respect to the inputs of the same element
        member : list of pairs of the derivatives of global buckling with respect to a property of the member, and a
            dictionary with those of the property with respect to the inputs of each element
        """
        opt = self.options["options"]
        gamma = opt["gamma_f"] * opt["gamma_m"] * opt["gamma_n"]
        D, t, A, I, J0, As, sigma_y, q, F = (x[k] for k in ("D", "t", "A", "Iyy", "J0", "Asx", "sigma_y", "qdyn", "Fz"))
        M, V = np.sqrt(x["Mxx"] ** 2 + x["Myy"] ** 2), np.sqrt(x["Vx"] ** 2 + x["Vy"] ** 2)
        T, r = np.abs(x["Mzz"]), 0.5 * D
        over = lambda a, b: a / np.where(b == 0.0, 1.0, b)

        # Stresses, and their derivatives
        axial, shear, hoop = np.abs(F) / A + M * r / I, T * r / J0 + V / As, -q * (D - t) / (2.0 * t)
        dM = {"Mxx": over(x["Mxx"], M), "Myy": over(x["Myy"], M)}
        daxial = {"Fz": np.sign(F) / A, "A": -np.abs(F) / A**2, "D": 0.5 * M / I, "Iyy": -M * r / I**2}
        daxial.update({k: v * r / I for k, v in dM.items()})
        dshear = {"Mzz": np.sign(x["Mzz"]) * r / J0, "J0": -T * r / J0**2, "D": 0.5 * T / J0, "Asx": -V / As**2}
        dshear.update({k: over(x[k], V) / As for k in ("Vx", "Vy")})
        dhoop = {"qdyn": -(D - t) / (2.0 * t), "D": -q / (2.0 * t), "t": q * D / (2.0 * t**2)}

        def chain(*terms):
            """Sum of products of derivatives, as pairs of the outer one and a dictionary with the inner ones."""
            out = {}
            for outer, inner in terms:
                for k, v in inner.items():
                    out[k] = out.get(k, 0.0) + outer * v
            return out

        mises = np.sqrt(axial**2 - axial * hoop + hoop**2 + 3.0 * shear**2)
        c = over(gamma / sigma_y, mises)
        stress = chain((c * (axial - 0.5 * hoop), daxial), (c * (hoop - 0.5 * axial), dhoop), (3.0 * c * shear, dshear))
        stress["sigma_y"] = -gamma * mises / sigma_y**2

        # Buckling, with functions of the inputs and stresses of the same element
        count = np.bincount(group)
        mean = lambda v: (np.bincount(group, v) / count)[group]
        base = {k: x[k] for k in ("L", "D", "t", "E", "G", "sigma_y", "A", "Iyy", "Fz")}
        base.update(M=M, hoop=hoop, shear=shear)
        length = mean(x["L"]) * count[group]
        # The shell buckles over the length of the element or the distance between rings
        rings = 1.0 * (x["L_bay"] < x["L"])
        base["L"] = np.where(rings, x["L_bay"], x["L"])
        dbay = {"L": 1.0 - rings, "L_bay": rings}

        def cylinder(v, length=length):
            check = util_dnvgl.CylinderBuckling(
                v["L"], v["D"], v["t"], E=v["E"], G=v["G"], sigma_y=v["sigma_y"], gamma=opt["gamma_f"] * opt["gamma_b"],
                gamma_f=opt["gamma_f"], mod_length=np.sum(v["L"]) - length, A=v["A"], I=v["Iyy"], k=x["k_buckling"],
            )  # fmt: skip
            return check, v["Fz"] / (np.pi * v["D"] * v["t"]), 0.5 * v["M"] * v["D"] / v["Iyy"]

        def shell_utilization(v):
            check, axial, bending = cylinder(v)
            return check.utilization_shell(axial, bending, v["hoop"], v["shear"])

        def expand(d):
            """Derivatives with respect to the inputs from those with respect to base."""
            own = {k: v for k, v in d.items() if k not in ("L", "M", "hoop", "shear")}
            return chain((1.0, own), (d.get("L", 0.0), dbay), (d.get("M", 0.0), dM), (d.get("hoop", 0.0), dhoop), (d.get("shear", 0.0), dshear))

        shell = expand(slopes(shell_utilization, base))
        shell.pop("A")

        # Local strength: in a member without rings each element has its own.  Otherwise it is the mean of those in the general method, which is the
        # axial stress at which the shell of an element buckles together with the mean of the other stresses of the member,
        # and its derivatives from those of the utilization, which stays at one
        check, _, bending = cylinder(base)
        point = {k: base[k] for k in ("L", "D", "t", "E", "G", "sigma_y")}
        point.update(bending=mean(bending), hoop=mean(hoop), shear=mean(shear))

        def margin(v):
            check = cylinder({**base, **{k: v[k] for k in ("L", "D", "t", "E", "G", "sigma_y")}})[0]
            return check.utilization_shell(v["axial"], v["bending"], v["hoop"], v["shear"]) - 1.0

        fak = check.axial_limit(point["bending"], point["hoop"], point["shear"])
        point["axial"] = fak
        d = slopes(margin, point)
        solved = (fak != 0.0) & (np.abs(margin(point)) < 1e-6) & (d["axial"] != 0.0)
        change = np.where(solved, -np.sign(fak) / np.where(solved, d.pop("axial"), 1.0), 0.0)
        least = 0.01 * mean(sigma_y)
        above = mean(np.abs(fak)) > least
        fak = np.maximum(mean(np.abs(fak)), least)
        # Derivatives of the mean for all elements of the member
        dfak = {k: np.where(above, change * v, 0.0) / count[group] for k, v in d.items()}
        for k in ("bending", "hoop", "shear"):
            dfak[k] = mean(dfak[k])
        dfak["sigma_y"] = np.where(above, dfak["sigma_y"], 0.01 / count[group])
        dbending = dfak.pop("bending")
        dfak.update(M=dbending * 0.5 * D / I)
        dfak["D"], dfak["Iyy"] = dfak["D"] + dbending * 0.5 * M / I, -dbending * 0.5 * M * D / I**2

        ringed = mean(rings) > 0.0
        own = lambda v: cylinder(v)[0].unstiffened_limit(v["hoop"])
        down = slopes(own, {k: base[k] for k in base})
        fak = np.where(ringed, fak, own(base))

        def global_utilization(v):
            check, axial, bending = cylinder(v, v["length"])
            return check.utilization_global(axial, bending, v["fak"])

        d = slopes(global_utilization, {**base, "fak": fak, "length": length})
        by_fak = d.pop("fak")
        member = [(by_fak * ringed, expand(dfak)), (d.pop("length"), {"L": np.ones(len(D))})]
        d = {k: v + by_fak * ~ringed * down.get(k, 0.0) for k, v in d.items()}
        return stress, shell, expand(d), member

    def rectangular_partials(self, x, group):
        """Derivatives of the utilizations of rectangular elements, see circular_partials."""
        opt = self.options["options"]
        gamma_f, gamma_m = opt["gamma_f"], opt["gamma_m"]
        a, b, t, A, sigma_y, q = (x[k] for k in ("a", "b", "t", "A", "sigma_y", "qdyn"))
        N, Mx, My, T, Vx, Vy = (np.abs(x[k]) for k in ("Fz", "Mxx", "Myy", "Mzz", "Vx", "Vy"))

        axial = N / A + 0.5 * Mx * b / x["Ixx"] + 0.5 * My * a / x["Iyy"]
        shear_x, shear_y = T / x["TorsC"] + Vx / x["Asx"], T / x["TorsC"] + Vy / x["Asy"]
        side = np.where(np.abs(a - b) <= 1e-14 * np.minimum(a, b), 0.5, 1.0 * (a > b))  # share of a in the larger side
        transverse = -0.5 * q * np.maximum(a, b) / t
        c = (gamma_f * gamma_m * opt["gamma_n"] / sigma_y) ** 2
        utilization = c * (axial**2 + transverse**2 - axial * transverse + 3.0 * (shear_x**2 + shear_y**2))
        c_axial, c_transverse = c * (2.0 * axial - transverse), c * (2.0 * transverse - axial)
        c_x, c_y = 6.0 * c * shear_x, 6.0 * c * shear_y
        stress = {
            "Fz": c_axial * np.sign(x["Fz"]) / A,
            "A": -c_axial * N / A**2,
            "Mxx": c_axial * np.sign(x["Mxx"]) * 0.5 * b / x["Ixx"],
            "Ixx": -c_axial * 0.5 * Mx * b / x["Ixx"] ** 2,
            "Myy": c_axial * np.sign(x["Myy"]) * 0.5 * a / x["Iyy"],
            "Iyy": -c_axial * 0.5 * My * a / x["Iyy"] ** 2,
            "a": c_axial * 0.5 * My / x["Iyy"] - c_transverse * 0.5 * q / t * side,
            "b": c_axial * 0.5 * Mx / x["Ixx"] - c_transverse * 0.5 * q / t * (1.0 - side),
            "t": -c_transverse * transverse / t,
            "qdyn": -c_transverse * 0.5 * np.maximum(a, b) / t,
            "Mzz": (c_x + c_y) * np.sign(x["Mzz"]) / x["TorsC"],
            "TorsC": -(c_x + c_y) * T / x["TorsC"] ** 2,
            "Vx": c_x * np.sign(x["Vx"]) / x["Asx"],
            "Asx": -c_x * Vx / x["Asx"] ** 2,
            "Vy": c_y * np.sign(x["Vy"]) / x["Asy"],
            "Asy": -c_y * Vy / x["Asy"] ** 2,
            "sigma_y": -2.0 * utilization / sigma_y,
        }

        def buckling(v):
            check = util_euro.memberBuckling(
                v["a"], v["b"], v["t"], v["length"], v["A"], v["Ixx"], v["Iyy"], E=v["E"], G=v["G"], sigma_y=v["sigma_y"], gamma_m=gamma_m
            )
            return check.utilization(gamma_f * v["Fz"], gamma_f * v["Mxx"], gamma_f * v["Myy"])

        point = {k: x[k] for k in ("a", "b", "t", "A", "Ixx", "Iyy", "E", "G", "sigma_y", "Fz", "Mxx", "Myy")}
        d = slopes(buckling, {**point, "length": np.bincount(group, x["L"])[group]})
        member = [(d.pop("length"), {"L": np.ones(len(a))})]
        return stress, {}, d, member


class FloatingFrame(om.Group):
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt = self.options["modeling_options"]
        nLC = opt["WISDEM"]["n_dlc"]
        n_member = opt["floating"]["members"]["n_members"]
        frame3dd_opt = opt["WISDEM"]["FloatingSE"]["frame3dd"]

        mem_vars = ["Px", "Py", "Pz", "qdyn"]

        mem_prom_base = [
            "wind_reference_height",
            "z0",
            "shearExp",
            "rho_air",
            "rho_water",
            "mu_air",
            "mu_water",
            "beta_wind",
            "beta_wave",
            "Uc",
            "Hsig_wave",
            "Tsig_wave",
            "water_depth",
            "yaw",
        ]


        sizes, _, n_elem = platform_sizes(opt)
        U_prom = []
        for iLC in range(nLC):
            lc = "" if nLC == 1 else str(iLC + 1)
            U_prom.append(f"env{lc}.Uref")

        for k in range(n_member):
            n_full = get_nfull(opt["floating"]["members"]["n_height"][k], nref=opt["WISDEM"]["FloatingSE"].get("n_refine", 2))
            shape = opt["floating"]["members"]["outer_shape"][k]
            kname = opt['floating']['members']['name'][k]

            self.add_subsystem(
                f"memload{k}",
                MemberLoads(
                    n_full=n_full,
                    n_lc=nLC,
                    hydro=True,
                    memmax=sizes[k],
                    member_shape=shape,
                ),
                promotes= mem_prom_base + U_prom + [("joint1", f"member{k}_{kname}:joint1"), ("joint2", f"member{k}_{kname}:joint2")],
            )

        self.add_subsystem("loadsys", PlatformLoads(options=opt), promotes=["*"])

        self.add_subsystem("balance", PlatformBalance(options=opt), promotes=["*"])

        self.add_subsystem("frame", FrameAnalysis(options=opt), promotes=["*"])

        if self.options["modeling_options"]["flags"]["tower"]:
            tow_opt = self.options["modeling_options"]["WISDEM"]["TowerSE"]
            n_height = tow_opt["n_height"]
            n_full_tow = get_nfull(n_height, nref=tow_opt["n_refine"])
            self.add_subsystem(
                "tower",
                TowerModal(n_full=n_full_tow, frame3dd_opt=frame3dd_opt),
                promotes=["*"],
            )

        self.add_subsystem("post", FloatingPost(options=opt["WISDEM"]["FloatingSE"], shape = opt["floating"]["members"]["outer_shape"], n_dlc=nLC, n_elem=n_elem), promotes=["*"])

        for k in range(n_member):
            kname = opt['floating']['members']['name'][k]
            for var in mem_vars:
                self.connect(f"memload{k}.{var}", f"member{k}_{kname}:{var}")
